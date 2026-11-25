"""Pretraining throughput on one GPU: tokens per second and peak memory of pretrain.py's training steps for a model size,
for each number of rows per forward (--chunks), alone or as --copies runs sharing the GPU. The copies warm
up (compile), then all time the same --seconds window, so every one of them is measured while the others run.

    python bench/bench_pretrain.py --data /tmp/synth/data/chess_pretrain --size 100m --chunks 16 32 64
    python bench/bench_pretrain.py --data /tmp/synth/data/chess_pretrain --size 50m --chunks 32 --copies 1 2 4
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
os.environ["WANDB_MODE"] = "disabled"


def copy(a):
    """One run: steps until the window opens (compilation), then times the steps it starts inside it."""
    import torch

    import pretrain
    out = tempfile.mkdtemp()
    t = pretrain.Pretrain(pretrain.parser().parse_args([
        "--data", a.data, "--size", a.size, "--tokens", str(a.tokens), "--lr", "1e-3", "--seed", "0", "--chunk", str(a.chunks[0]),
        "--out", out, "--wandb-project", "bench", "--wandb-id", "bench"]))
    batches, warm, steps, t0 = t.batches(1), 0, 0, None
    while time.time() < a.start + a.seconds:
        if t0 is None and time.time() >= a.start:
            t0 = time.time()
        t.train_step(batches.next())
        torch.cuda.synchronize()
        warm, steps, t1 = warm + (t0 is None), steps + (t0 is not None), time.time()
    shutil.rmtree(out)
    print(json.dumps({"warm": warm, "tokens_per_s": steps * t.step_tokens / (t1 - t0) if steps else 0.0,
                      "memory_gb": torch.cuda.max_memory_allocated() / 2 ** 30}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="corpus dir (corpus.py)")
    ap.add_argument("--size", required=True)
    ap.add_argument("--chunks", type=int, nargs="+", required=True, help="rows per forward")
    ap.add_argument("--copies", type=int, nargs="+", default=[1], help="runs sharing the GPU")
    ap.add_argument("--tokens", type=float, default=2e8, help="the runs' token budget (sets their lr schedule only)")
    ap.add_argument("--warmup", type=float, default=150, help="seconds the copies get to start and compile")
    ap.add_argument("--seconds", type=float, default=60, help="the timed window")
    ap.add_argument("--start", type=float, help="(a copy) when its window opens, in epoch seconds")
    a = ap.parse_args()
    if a.start:
        copy(a)
        sys.exit()
    for chunk in a.chunks:
        for n in a.copies:
            cmd = [sys.executable, os.path.abspath(__file__), "--data", a.data, "--size", a.size, "--chunks", str(chunk),
                   "--tokens", str(a.tokens), "--seconds", str(a.seconds), "--start", str(time.time() + a.warmup)]
            procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) for _ in range(n)]
            outs = [p.communicate()[0] for p in procs]
            if any(p.returncode for p in procs):
                print(f"{a.size} chunk {chunk} x{n}: FAILED (see the error above)", flush=True)
                continue
            rows = [json.loads(out.strip().splitlines()[-1]) for out in outs]
            late = "" if all(r["warm"] >= 3 for r in rows) else "  (still compiling when the window opened: raise --warmup)"
            print(f"{a.size} chunk {chunk} x{n}: {sum(r['tokens_per_s'] for r in rows) / 1e3:.0f}K tokens/s in all, "
                  f"{rows[0]['tokens_per_s'] / 1e3:.0f}K and {rows[0]['memory_gb']:.1f} GB per run{late}", flush=True)
