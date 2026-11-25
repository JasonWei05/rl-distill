"""Re-score saved RL validation checkpoints (fastrl --save-val-ckpts: <run>/ckpts/r<rollouts>/) on the run's validation set
with more samples per puzzle, on the fast sampler: per checkpoint <out>/<run>__r<rollouts>.json with every judge outcome's
mean and its per-puzzle pass rates (the validation prompts in order), the sample count and the seed. Checkpoints with a
result already in <out> are skipped (a restarted job resumes); <out>/DONE.json when all are scored.

    python rescore.py --data data/chess_rlb_b1full --out runs/rescore/50m/j0 --n 128 --mem-gb 30 \
        --ckpts runs/chess_rlb_b1full/rls/<run>/ckpts/r00065536 ...
"""

import argparse
import os
import time

import torch

from data import Dataset, same_build
from files import write_json
from model import Decoder, Qwen2, half, judged, load_model

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True, help="checkpoint dirs: <run>/ckpts/r<rollouts>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=128, help="samples per validation puzzle")
    ap.add_argument("--mem-gb", type=float, help="instead of decode.mem_gb: the sampler's KV-cache budget")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = Dataset(a.data)
    r = data.cfg["rl"]
    val = data.prompts(r.get("val_split", "dev"))[::r.get("val_stride", 1)][:r["val_prompts"]].cuda()
    task, decoder, model = data.task, None, None
    parsed = task.parse(val)
    for ck in a.ckpts:
        run, rollouts = ck.rstrip("/").split("/")[-3], int(ck.rstrip("/").split("/")[-1][1:])
        dst = os.path.join(a.out, f"{run}__r{rollouts:08d}.json")
        if os.path.exists(dst):
            continue
        hf, synth, weights = load_model(ck)
        assert same_build(synth["config"], data.cfg), (ck, "trained on another dataset config")
        if decoder is None:  # one model and sampler per process: every checkpoint of a job has one architecture
            model = Qwen2(hf)
            model.fast = True
            decoder = Decoder(model, **{**data.cfg["decode"], **({"mem_gb": a.mem_gb} if a.mem_gb else {}), "rows": True, "kernel": True})
        torch.manual_seed(a.seed)
        t = time.perf_counter()
        with torch.no_grad():
            out = judged(task, decoder, half({k: v.cuda() for k, v in weights.items()}), val, parsed, a.n)
        per = {k: v.float().view(len(val), a.n).mean(1) for k, v in out.items()}
        write_json(dst, {"ckpt": ck, "run": run, "rollouts": rollouts, "n": a.n, "puzzles": len(val), "seed": a.seed,
                         "seconds": round(time.perf_counter() - t, 1), "mean": {k: v.mean().item() for k, v in per.items()},
                         "per_puzzle": {k: [round(x, 5) for x in v.tolist()] for k, v in per.items()}})
        print(f"RESCORED {run} r{rollouts} score {per['score'].mean().item():.4f} in {time.perf_counter() - t:.0f}s", flush=True)
    write_json(os.path.join(a.out, "DONE.json"), {"ckpts": len(a.ckpts)})
