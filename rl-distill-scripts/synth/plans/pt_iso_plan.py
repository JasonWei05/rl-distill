"""plans/pt_iso_plan.py <out dir> [round]: the lr tuning of the iso-compute pretraining recipe (configs/chess_iso.yaml), two ways.

The sizes 5m, 10m, 20m and 50m, each at five peak rates sqrt-2 apart (LRS: around the rate chess_pretrain's sweep picked
for the 20m, 8e-3, and the 50m, 4e-3; the 10m one rung and the 5m two rungs above the 20m: narrower, never tuned), seed 0:

  tokens  every size at 1B tokens (1,907 steps);
  flops   every size at a budget proportional to the FLOPs of its forward pass (fastrl.train_tflops on a row of 1024
          tokens), the 5m at 1B: 10m 1.96B, 20m 3.23B, 50m 8.73B. The 5m's runs are the same in both.

35 runs under runs/chess_iso/pretrain/ (plan.pretrain_jobs), as PODS one-GPU plans <out dir>/pt-iso-<i>.json: the
longest runs first, each to the pod with the least time so far (TOKENS_PER_S: bench/bench_pretrain.py on an H100, plus
VAL for the validations), a pod's runs shortest first (pack.py runs a one-GPU pod's runs in order).

Later rounds (MORE) add rates where a size's best one was on the edge of its grid, and a second seed around the best
rate of three cells: <out dir>/pt-iso-x<round>-<i>.json.
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
import plan  # noqa: E402
from fastrl import train_tflops  # noqa: E402
from model import hf_config  # noqa: E402
from pretrain import run_name  # noqa: E402

CONFIG = "chess_iso"
RUNG = lambda k: float(f"{1e-3 * 2 ** (k / 2):.3g}")  # the sqrt-2 ladder through 1e-3: ..., 4e-3, 5.66e-3, 8e-3, 1.13e-2, ...
LRS = {"5m": [RUNG(k) for k in range(6, 11)], "10m": [RUNG(k) for k in range(5, 10)],  # 8e-3 ... 3.2e-2, 5.66e-3 ... 2.26e-2
       "20m": [RUNG(k) for k in range(4, 9)], "50m": [RUNG(k) for k in range(2, 7)]}   # 4e-3 ... 1.6e-2, 2e-3 ... 8e-3
BASE, PODS = 1e9, 10
# round -> (pods, {(size, tokens[, seed]): the rates added}); seed 0 unless given
MORE = {1: (2, {("5m", 1e9): [RUNG(k) for k in range(2, 6)]}),  # 2026-12-11: the 5m's best rate was its lowest, 8e-3
        # the 10m's too (5.66e-3), and the 5m's best fell to 2.83e-3: lower rates for the other sizes at both budgets
        2: (4, {("10m", 1e9): [RUNG(k) for k in (2, 3, 4)], ("10m", 1.96e9): [RUNG(k) for k in (2, 3, 4)],
                ("20m", 1e9): [RUNG(2), RUNG(3)], ("20m", 3.23e9): [RUNG(2), RUNG(3)],
                ("50m", 1e9): [RUNG(1)], ("50m", 8.73e9): [RUNG(1)]}),
        # seed 1 at the best rate and its neighbours: the 10m at 1.96B (5.66e-3 was 0.009 under both neighbours), the 20m
        # at 1B (a 0.016 step from 8e-3 to 1.13e-2) and the 5m at 1B (three rates within 0.0013)
        3: (3, {("10m", 1.96e9, 1): [RUNG(k) for k in (4, 5, 6)], ("20m", 1e9, 1): [RUNG(k) for k in (5, 6, 7)],
                ("5m", 1e9, 1): [RUNG(k) for k in (3, 4, 5)]})}
TOKENS_PER_S = {"5m": 4.2e6, "10m": 2.6e6, "20m": 1.84e6, "50m": 0.69e6}  # a run alone on an H100
VAL = 1.15  # a run's time over its training steps' (a validation every 10 steps)


def budgets():
    """size -> its token budgets: BASE, and BASE x its forward FLOPs per token over the 5m's (3 significant figures)."""
    cfg = plan.config(CONFIG)
    context = cfg["pretrain"]["context"]
    flops = {size: train_tflops(hf_config(size, cfg["corpus"]["vocab"], context), torch.tensor([context])) for size in LRS}
    return {size: sorted({BASE, float(f"{BASE * f / flops['5m']:.3g}")}) for size, f in flops.items()}


def runs(rnd=0):
    """(size, tokens, lr, seed) of every run of a round."""
    if rnd:
        return [(k[0], k[1], lr, (*k, 0)[2]) for k, lrs in MORE[rnd][1].items() for lr in lrs]
    return [(size, tokens, lr, 0) for size, bs in budgets().items() for tokens in bs for lr in LRS[size]]


def hours(size, tokens):
    return VAL * tokens / TOKENS_PER_S[size] / 3600


def pods(rnd=0):
    """The runs of each pod of a round: the longest first, each to the pod with the least time so far; a pod's runs
    shortest first."""
    out = [[] for _ in range(MORE[rnd][0] if rnd else PODS)]
    for r in sorted(runs(rnd), key=lambda r: -hours(*r[:2])):
        min(out, key=lambda p: sum(hours(*q[:2]) for q in p)).append(r)
    return [sorted(p, key=lambda r: hours(*r[:2])) for p in out]


def plans(rnd=0):
    """pod -> its plan, for a round."""
    job = lambda size, tokens, lr, seed: plan.pretrain_jobs(argparse.Namespace(
        configs=[CONFIG], sizes=[size], tokens=[tokens], lrs=[lr], seeds=[seed]))[0]
    name = "pt-iso-" + (f"x{rnd}-" if rnd else "")
    return {f"{name}{i}": {"data": [CONFIG], "jobs": [job(*r) for r in p]} for i, p in enumerate(pods(rnd))}


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    rnd = int(sys.argv[2]) if len(sys.argv) == 3 else 0
    for (pod, p), rs in zip(plans(rnd).items(), pods(rnd)):
        with open(os.path.join(sys.argv[1], f"{pod}.json"), "w") as f:
            json.dump(p, f, indent=1)
        print(f"{pod}: {len(rs)} runs, ~{sum(hours(*r[:2]) for r in rs):.1f} h: " + " ".join(run_name(*r) for r in rs))
