"""A model on each band's validation puzzles: --n samples of every rlval prompt (fp16, temperature 1, the dataset's
decode settings, the fast sampler layout), and per band
  pass@k for every k = 1..n (eval.pass_at, the unbiased estimator), the judge's other outcomes (sample means),
  entropy, nll  the mean entropy and negative log-prob of the sampled tokens (the policy's own-sample entropy and NLL),
  tokens        the mean sampled tokens per response.

    python fkl_eval.py --model <model dir> --data <b1 dir> <b2 dir> <b3 dir> --n 128 --out <json>
    python fkl_eval.py --run <fkl.py run dir> --step 500 ...     (a run's checkpoint)
"""

import argparse
import os
import time

import torch
from safetensors.torch import load_file

from data import Dataset
from eval import pass_at
from files import read_json, write_json
from model import Decoder, Qwen2, half, load_model
from tasks import ENV

ROWS = 16384  # samples per generate call


@torch.no_grad()
def band_stats(data, decoder, w, n):
    """pass@1..n, the judge's outcomes and the own-sample statistics of n samples of every rlval prompt."""
    prompts = data.prompts("rlval").cuda()
    parsed = data.task.parse(prompts)
    per_call = ROWS // n
    correct, outcomes, sums = [], {}, torch.zeros(3, device="cuda")
    for i in range(0, len(prompts), per_call):
        script = {k: v[i:i + per_call] for k, v in parsed["script"].items()}
        tok, logp, ent = decoder.generate(w, prompts[i:i + per_call], n, script=script)
        idx = torch.arange(i, i + len(tok) // n, device="cuda").repeat_interleave(n)
        out = data.task.judge(tok, parsed, idx)
        correct += out.pop("score").view(-1, n).sum(1).int().tolist()
        for k, v in out.items():
            outcomes[k] = outcomes.get(k, 0.0) + v.sum().item()
        sampled = ((tok != decoder.pad) & (tok < ENV)).float()
        sums += torch.stack([(ent * sampled).sum(), (-logp * sampled).sum(), sampled.sum()])
    return band_result(correct, outcomes, sums.tolist(), n)


def band_result(correct, outcomes, sums, n):
    """A band's result from each prompt's correct samples (out of n), the judge's other outcomes summed over the samples,
    and the sampled tokens' summed entropy, summed NLL and count."""
    entropy, nll, tokens = sums
    return {"prompts": len(correct), "pass@k": [sum(pass_at(c, n, k) for c in correct) / len(correct) for k in range(1, n + 1)],
            **{k: v / (n * len(correct)) for k, v in outcomes.items()},
            "entropy": entropy / tokens, "nll": nll / tokens, "tokens": tokens / (n * len(correct)), "correct": correct}


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="model dir")
    ap.add_argument("--run", help="fkl.py run dir (with --step)")
    ap.add_argument("--step", type=int)
    ap.add_argument("--data", nargs="+", required=True, help="one dataset dir per band")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem-gb", type=float, default=60.0, help="the sampler's KV-cache budget")
    ap.add_argument("--out", required=True, help="the result JSON")
    return ap


def main():
    a = parser().parse_args()
    assert bool(a.model) != bool(a.run) and (a.run is None) == (a.step is None), "--model, or --run and --step"
    if a.model:
        hf, _, w = load_model(a.model)
    else:
        hf = read_json(os.path.join(a.run, "run.json"))["hf"]
        w = load_file(os.path.join(a.run, "ckpt", f"{a.step}.safetensors"), device="cuda")
    datasets = [Dataset(d) for d in a.data]
    decoder = Decoder(Qwen2(hf), **{**datasets[0].cfg["decode"], "mem_gb": a.mem_gb, "rows": True, "kernel": True})
    torch.manual_seed(a.seed)
    t0 = time.time()
    bands = {d.meta["splits"]["rlval"]["band"]: band_stats(d, decoder, half(w), a.n) for d in datasets}
    write_json(a.out, {"model": a.model or f"{a.run}@{a.step}", "n": a.n, "seed": a.seed, "seconds": round(time.time() - t0),
                       "bands": bands})
    print({b: round(r["pass@k"][0], 4) for b, r in bands.items()}, flush=True)


if __name__ == "__main__":
    main()
