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
from fkl_eval import band_stats
from model import Decoder, Qwen2, half, load_model

SHAPE = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "intermediate_size", "vocab_size")


def out_name(ckpt):
    return ckpt.strip("/").replace("/", "__") + ".json"


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True, help="model dirs, all of one model size")
    ap.add_argument("--data", nargs="+", required=True, help="one dataset dir per band")
    ap.add_argument("--n", type=int, default=32)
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
        bands = {d.meta["splits"]["rlval"]["band"]: band_stats(d, decoder, half(w), a.n) for d in datasets}
        write_json(out, {"model": ckpt, "n": a.n, "seed": a.seed, "seconds": round(time.time() - t0), "bands": bands})
        print(ckpt, {b: round(r["pass@k"][0], 4) for b, r in bands.items()}, round(time.time() - t0), flush=True)
        del w
    write_json(os.path.join(a.out, "COMPLETE.json"), {"ckpts": len(a.ckpt)})


if __name__ == "__main__":
    main()
