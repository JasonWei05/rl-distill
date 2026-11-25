"""The decoder's chunked layout against continuous refill (model.Decoder refill) on the same RL prompts of a task: per
path, the wall time of one generate() of --prompts x --n rollouts from --base on one GPU, tokens per second (the
response tokens: sampled and environment-fed), the mean sampled length, the judge's mean outcomes (score, ...), the
peak memory, and the sampled tokens' log-probs against train_logprobs on the first 8 prompts. Each path first decodes
--warmup prompts (compiles and captures, untimed); the rows of each path are drawn with the same seed, so the paths'
lengths and scores differ only by the random draws (the z-scores against the chunked path: |z| < ~3 expected).

    python bench/bench_refill.py --base /tmp/synth/chess/bases/cot410noinj_50m_1B@1875 --data /tmp/synth/data/chess_rlb_b1full \
        --prompts 4096 --n 16 --mem-gb 60 --refill-rows 4 8 16
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

import model
from data import Dataset
from model import Decoder, Qwen2, half, load_model
from tasks import ENV

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--base", required=True, help="model dir (an HF-style dir: best_hf, a tune level, a chess base)")
ap.add_argument("--data", required=True, help="the dataset dir (its rl split, decode config and task)")
ap.add_argument("--prompts", type=int, default=4096)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--mem-gb", type=float, default=60.0)
ap.add_argument("--warmup", type=int, default=64, help="prompts decoded first per path, untimed")
ap.add_argument("--refill-rows", type=int, nargs="*", default=[4], help="a refill path per value (rows per group)")
ap.add_argument("--buckets", type=int, default=model.READ_BUCKETS, help="model.READ_BUCKETS")
ap.add_argument("--no-chunked", action="store_true", help="skip the chunked path")
a = ap.parse_args()
model.READ_BUCKETS = a.buckets
d = Dataset(a.data)
hf, _, weights = load_model(a.base)
w, rl = half({k: v.cuda() for k, v in weights.items()}), d.prompts(d.cfg["rl"]["split"])
prompts = rl[a.warmup:a.warmup + a.prompts].cuda().long()
parsed = d.task.parse(prompts)
script = parsed.get("script")
warm = rl[:a.warmup].cuda().long()
warm_script = d.task.parse(warm).get("script")
paths = ([("chunked", {})] if not a.no_chunked else []) + [(f"refill{k}", {"refill": True, "refill_rows": k}) for k in a.refill_rows]
base = None
print(f"BENCH_REFILL {os.path.basename(a.base.rstrip('/'))} {a.prompts}x{a.n} mem_gb {a.mem_gb} decode {d.cfg['decode']} "
      f"buckets {a.buckets}", flush=True)
for name, kw in paths:
    dec = Decoder(Qwen2(hf), **{**d.cfg["decode"], "mem_gb": a.mem_gb, **kw})
    torch.manual_seed(1)
    dec.generate(w, warm, a.n, warm_script)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    t = time.perf_counter()
    tok, logp, _ = dec.generate(w, prompts, a.n, script)
    torch.cuda.synchronize()
    secs = time.perf_counter() - t
    pad = hf["pad_token_id"]
    sampled = (tok != pad) & (tok < ENV) if script is not None else model.response_mask(tok)
    resp = (tok != pad) if script is not None else sampled
    out = d.task.judge(tok, parsed, torch.arange(len(prompts), device=prompts.device).repeat_interleave(a.n))
    k = 8 * a.n  # the first 8 prompts against the teacher-forced forward
    with torch.no_grad():
        ref = Qwen2(hf).train_logprobs(w, prompts[:8], tok[:k] % ENV, a.n, None if script is None else script["plen"][:8])
    diff = (logp[:k] - ref).abs() * sampled[:k]
    lens = sampled.sum(1).float()
    stats = {"len": lens, **out}
    z = "" if base is None else " z vs chunked: " + ", ".join(
        f"{key} {(stats[key].mean() - base[key].mean()) / (stats[key].var() / len(lens) + base[key].var() / len(lens)).sqrt():+.2f}"
        for key in stats)
    print(f"{name}: {secs:.1f} s, {resp.sum().item() / secs:,.0f} tokens/s ({sampled.sum().item() / secs:,.0f} sampled/s), "
          f"sampled length mean {lens.mean():.1f} max {lens.max():.0f}, response tokens {resp.sum().item():,}, "
          + ", ".join(f"{key} {v.mean():.4f}" for key, v in out.items())
          + f", peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB, |logp - ref| mean "
          f"{diff.sum() / sampled[:k].sum():.1e} max {diff.max():.2f}{z}", flush=True)
    base = base or stats
    del dec, tok, logp
    torch.cuda.empty_cache()
