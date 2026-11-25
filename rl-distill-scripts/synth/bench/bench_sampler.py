"""Where the sampler's time goes, per decoder setting: one generate() of --prompts x --n rollouts from --base on one
GPU (after --warmup prompts, untimed), with the seconds of each part (the prompt forward and the rest, compaction, cache
growth, moves to and from host memory, each segment's eager step and graph capture, the replayed steps), the cache
slots the replayed steps read against the slots of the rows' own tokens, and a least-squares fit of a replayed step's
time: fixed + per row + per slot read (the last as GB/s of KV cache). Scores, lengths and the sampled tokens' log-probs
against train_logprobs (first 8 prompts) check that the setting samples from the same policy.

A setting is a JSON object: {"name": ..., "dec": Decoder keyword arguments over the dataset's decode config, "mod":
model.py constants to set (COMPACT_KEEP_FRAC, GROW, SEG, ...)}.

    python bench/bench_sampler.py --base chess/bases/cot410noinj_50m_1B@1875 --data data/chess_rlb_b1full --prompts 64 256 \
        --cfg '{"name": "base"}' '{"name": "keep90", "mod": {"COMPACT_KEEP_FRAC": 0.9}}'
"""

import argparse
import collections
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

import model
from data import Dataset
from model import Decoder, Qwen2, half, load_model
from tasks import ENV


class Timed(Decoder):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.reset()

    def reset(self):
        self.T, self.segs, self.host = collections.defaultdict(float), [], 0

    def _replay(self, graph, st, t, stop):
        torch.cuda.synchronize()
        rows, live, t0 = st["done"].numel(), int((~st["done"]).sum()), time.perf_counter()
        end = super()._replay(graph, st, t, stop)
        torch.cuda.synchronize()
        self.T["replay"] += time.perf_counter() - t0
        # the slots a step reads: the kernel, the unfinished rows' own (about: those of the segment's start, at its
        # middle step); the tensor operations, every row's up to the segment's end
        slots = live * (t + end) // 2 if "lens" in st else rows * (-(-end // model.SEG) * model.SEG)
        self.segs.append((rows, slots, end - t, time.perf_counter() - t0))
        return end


def timed(name):
    f = getattr(Decoder, name)

    def g(self, *a, **k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = f(self, *a, **k)
        torch.cuda.synchronize()
        self.T[name[1:]] += time.perf_counter() - t
        if name == "_split":
            self.host += sum(x.numel() * x.element_size() for key in ("Kp", "Vp", "Kr", "Vr") for x in out[key])
        return out
    return g


for name in ("_compact", "_grow", "_split", "_to", "_capture"):
    if hasattr(Decoder, name):
        setattr(Timed, name, timed(name))


def fit(segs):
    """(ms per step fixed, microseconds per row, GB/s of cache read per layer pair) of the replayed steps."""
    x = torch.tensor([[1.0, rows, slots] for rows, slots, steps, _ in segs if steps > 8], dtype=torch.float64)
    y = torch.tensor([secs / steps for _, _, steps, secs in segs if steps > 8], dtype=torch.float64)
    if len(y) < 4:
        return None
    return torch.linalg.lstsq(x, y[:, None]).solution.squeeze(1).tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--prompts", type=int, nargs="+", default=[64])
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--mem-gb", type=float, default=60.0)
    ap.add_argument("--warmup", type=int, default=16, help="prompts decoded first per setting, untimed")
    ap.add_argument("--cfg", nargs="+", default=['{"name": "base"}'])
    ap.add_argument("--offset", type=int, default=0, help="the first RL prompt used")
    a = ap.parse_args()
    d = Dataset(a.data)
    hf, _, weights = load_model(a.base)
    w, rl = half({k: v.cuda() for k, v in weights.items()}), d.prompts(d.cfg["rl"]["split"])
    name = os.path.basename(a.base.rstrip("/"))
    defaults = {k: getattr(model, k) for k in dir(model) if k.isupper() and isinstance(getattr(model, k), (int, float))}
    for cfg in map(json.loads, a.cfg):
        for k, v in {**defaults, **cfg.get("mod", {})}.items():
            setattr(model, k, v)
        dec = Timed(Qwen2(hf), **{**d.cfg["decode"], "mem_gb": a.mem_gb, **cfg.get("dec", {})})
        warm = rl[a.offset:a.offset + a.warmup].cuda().long()
        torch.manual_seed(1)
        dec.generate(w, warm, a.n, d.task.parse(warm).get("script"))
        for P in a.prompts:
            prompts = rl[a.offset + a.warmup:a.offset + a.warmup + P].cuda().long()
            parsed = d.task.parse(prompts)
            script = parsed.get("script")
            dec.reset()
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
            out = d.task.judge(tok, parsed, torch.arange(P, device=prompts.device).repeat_interleave(a.n))
            k = 8 * a.n
            with torch.no_grad():
                ref = Qwen2(hf).train_logprobs(w, prompts[:8], tok[:k] % ENV, a.n, None if script is None else script["plen"][:8])
            diff = (logp[:k] - ref).abs() * sampled[:k]
            L = resp.sum(1).double()
            own = float((L * (L + 1) / 2).sum())  # slots of the rows' own tokens, over their steps
            read = float(sum(slots * steps for _, slots, steps, _ in dec.segs))
            f = fit(dec.segs)
            T = dict(dec.T)
            r = {"model": name, "cfg": cfg["name"], "prompts": P, "n": a.n, "mem_gb": a.mem_gb, "secs": round(secs, 2),
                 "tok_s": round(resp.sum().item() / secs), "rollouts_s": round(P * a.n / secs, 2),
                 "len_mean": round(sampled.sum(1).float().mean().item(), 1), "len_max": int(sampled.sum(1).max()),
                 "len_std": round(sampled.sum(1).float().std().item(), 1),
                 **{key: round(v.float().mean().item(), 4) for key, v in out.items()},
                 "parts_s": {key: round(v, 2) for key, v in T.items()}, "other_s": round(secs - sum(T.values()), 2),
                 "segments": len(dec.segs), "steps": sum(s for _, _, s, _ in dec.segs), "read_over_own": round(read / own, 3),
                 "reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 1),
                 "host_gb": round(dec.host / 2 ** 30, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1),
                 "logp_err_mean": float(diff.sum() / sampled[:k].sum()), "logp_err_max": float(diff.max())}
            if f:
                r.update(step_fixed_ms=round(1e3 * f[0], 3), row_us=round(1e6 * f[1], 3),
                         read_gb_s=round(dec.kv_bytes / f[2] / 1e9, 1) if f[2] > 0 else None)
            print("BENCH_SAMPLER " + json.dumps(r), flush=True)
            del tok, logp
            torch.cuda.empty_cache()
        del dec
        torch.cuda.empty_cache()
