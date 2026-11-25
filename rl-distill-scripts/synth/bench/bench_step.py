"""Seconds per fastrl training step by part (sampling, reward, update) for one setting, on --gpus GPUs: --steps training
steps from --base (W&B off, nothing kept), and with --validate one validation first; --profile: the last step's
update by operation. Every other argument goes to
fastrl (--batch, --minibatches, --n, --micro, --decode-mem-gb, --decode-rows, --decode-admit, --sort-rows, --val-n ...).
The first step also compiles and captures; compare the later ones.

    python bench/bench_step.py --name base --base chess/bases/cot410noinj_50m_1B@1875 --data data/chess_rlb_b1full \
        --batch 256 --minibatches 4 --n 16 --micro 32 --decode-mem-gb 44 --steps 3 --validate
"""

import argparse
import json
import os
import sys
import tempfile
import time

import torch
import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

import fastrl


def run(a):
    tr = fastrl.Trainer(a)
    res = {"cfg": a.name, "model": os.path.basename(a.base.rstrip("/")), "prompts": a.batch, "rollouts": a.batch * tr.n,
           "gpus": a.gpus, "micro": tr.micro, "mem_gb": tr.decoder.mem / 2 ** 30, "steps": []}
    if a.validate:
        t = time.perf_counter()
        res["val_score"] = round(tr.validate()["val/score"], 4)
        res["val_s"], res["val_rollouts"] = round(time.perf_counter() - t, 2), tr.r["val_prompts"] * tr.r["val_n"]
    for step in range(1, a.steps + 1):
        tr.step = step
        if a.profile and step == a.steps:  # the last step's update, by operation
            update, prof = tr.update, torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])

            def profiled(*args):
                with prof:
                    return update(*args)
            tr.update = profiled
        t = time.perf_counter()
        m = tr.train_step()
        if a.profile and step == a.steps and tr.rank == 0:
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=40, max_name_column_width=60), flush=True)
        row = {"step_s": round(time.perf_counter() - t, 2), **{k: round(m[f"timing_s/{k}"], 2) for k in ("gen", "reward", "update_actor")},
               "len": round(m["response_length/mean"], 1), "mixed": round(m["groups/mixed"], 3), "score": round(m["train/score"], 4),
               "tok_s": round(a.batch * tr.n * m["response_length/mean"] / m["timing_s/gen"]),
               "update_tflops_s": round(m["tflops/update_actor"] / max(m["timing_s/update_actor"], 1e-9), 1),
               "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1),
               "reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 1), "grad_norm": round(m["actor/grad_norm"], 4),
               "pg_loss": m["actor/pg_loss"]}
        res["steps"].append(row)
        if tr.rank == 0:
            print(f"BENCH_STEP_PART {a.name} step {step}: {json.dumps(row)}", flush=True)
    if tr.rank == 0:
        print("BENCH_STEP " + json.dumps(res), flush=True)
    wandb.finish()


if __name__ == "__main__":
    os.environ["WANDB_MODE"] = "disabled"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--name", required=True)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--profile", action="store_true", help="the last step's update by operation (torch.profiler)")
    extra, rest = ap.parse_known_args()
    a = fastrl.parser().parse_args([*rest, "--out", tempfile.mkdtemp(), "--seed", "3", "--wandb-project", "bench", "--wandb-id", "bench"])
    a.name, a.validate, a.profile = extra.name, extra.validate, extra.profile
    fastrl.launch(a, run)
