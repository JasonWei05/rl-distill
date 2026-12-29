"""Many checkpoints of one model size on each band's validation puzzles, in one process: fkl_eval.py's evaluation
(--n samples of every rlval prompt; per band pass@k for every k = 1..n, the judge's outcomes, entropy, NLL, tokens and
each prompt's correct samples) of every --ckpt, one result JSON a checkpoint in --out, named by the checkpoint's path
with / as __. A checkpoint whose result is in --out is skipped (a relaunched job resumes); COMPLETE.json is written
when every result is there.

    python ood_eval.py --ckpt runs/chess_rl5_b1/rls/<run>/ckpts/r00004096 ... --data data/chess_rl5_b1 data/chess_rl5_b2 \
        data/chess_rl5_b3 --n 32 --out runs/ood/t5/j000
"""

import argparse
import os
import time

import torch

from data import Dataset
from files import write_json
from fkl_eval import band_result, band_stats
from model import Decoder, Qwen2, half, load_model

SHAPE = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "intermediate_size", "vocab_size")


def out_name(ckpt):
    return ckpt.strip("/").replace("/", "__") + ".json"


STATS = ("prompts", "pass@k", "entropy", "nll", "tokens", "correct")


def merged(parts, ns):
    """One band result of sum(ns) samples a prompt from the results of passes of ns samples each."""
    samples = [n * r["prompts"] for r, n in zip(parts, ns)]
    tokens = [r["tokens"] * s for r, s in zip(parts, samples)]
    correct = [sum(c) for c in zip(*(r["correct"] for r in parts))]
    outcomes = {k: sum(r[k] * s for r, s in zip(parts, samples)) for k in parts[0] if k not in STATS}
    sums = [sum(r[k] * t for r, t in zip(parts, tokens)) for k in ("entropy", "nll")] + [sum(tokens)]
    return band_result(correct, outcomes, sums, sum(ns))


def stats(d, decoder, w, n, per_pass):
    ns = [min(per_pass, n - i) for i in range(0, n, per_pass)]
    parts = [band_stats(d, decoder, w, k) for k in ns]
    return parts[0] if len(parts) == 1 else merged(parts, ns)


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True, help="model dirs, all of one model size")
    ap.add_argument("--data", nargs="+", required=True, help="one dataset dir per band")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--per-pass", type=int, help="samples a prompt in one sampler pass (default: all --n; a large "
                    "model's attention kernel cannot hold 256 at once)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem-gb", type=float, default=60.0, help="the sampler's KV-cache budget")
    ap.add_argument("--out", required=True, help="the results' dir")
    return ap


def main():
    a = parser().parse_args()
    os.makedirs(a.out, exist_ok=True)
    datasets = [Dataset(d) for d in a.data]
    decoder, shape = None, None
    for ckpt in a.ckpt:
        out = os.path.join(a.out, out_name(ckpt))
        if os.path.exists(out):
            continue
        hf, _, w = load_model(ckpt)
        if decoder is None:
            shape = {k: hf[k] for k in SHAPE}
            decoder = Decoder(Qwen2(hf), **{**datasets[0].cfg["decode"], "mem_gb": a.mem_gb, "rows": True, "kernel": True})
        assert {k: hf[k] for k in SHAPE} == shape, f"{ckpt}: not the size of {a.ckpt[0]}"
        torch.manual_seed(a.seed)
        t0 = time.time()
        bands = {d.meta["splits"]["rlval"]["band"]: stats(d, decoder, half(w), a.n, a.per_pass or a.n) for d in datasets}
        write_json(out, {"model": ckpt, "n": a.n, "seed": a.seed, "seconds": round(time.time() - t0), "bands": bands})
        print(ckpt, {b: round(r["pass@k"][0], 4) for b, r in bands.items()}, round(time.time() - t0), flush=True)
        del w
    write_json(os.path.join(a.out, "COMPLETE.json"), {"ckpts": len(a.ckpt)})


if __name__ == "__main__":
    main()
