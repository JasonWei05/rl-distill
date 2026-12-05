"""The under-training ablations' page: for six same-size pairs of the B3 start-matched study (matched_report.py's "same":
the base, a mid and the strongest RL checkpoint of the original 50m / 100m 5B bases, each distilled into the same size's
forward-KL student at mb 128), the student's KL to its teacher and its pass@1 against the training step, for the
original run (k1, 500 steps) and each variant:

  _rkl          the exact full-vocabulary reverse KL as the loss (fastrl --distill-loss rkl), 500 steps
  _rkl_cos      _rkl with the rate decayed on a cosine to 10% (--lr-decay 0.1)
  _rkl_lr<M>x   _rkl at M (2, 4, 8, 15) times the rate
  _s2000        the original run continued to 2,000 steps
  _off<N>       N (200, 500) steps of exact forward KL on the teacher's samples, then exact reverse KL on the student's,
                1,000 in all (--off-policy-steps N --distill-loss rkl)

The pairs and the variants are the launch driver's (drivers/opd_waves.py: ABLATED, ABLATIONS); the template names each
variant it draws.

KL is the training-time token mean on the step's rollouts, from W&B (project synth-chess-opd): distill/k1 (the sampled
token's log p - log q, whose expectation is the exact reverse KL) for the original and its continuation, distill/rkl
(exact) for the others and distill/fkl (exact, on the teacher's samples) in an off-policy phase, averaged over blocks
of BLOCK steps. pass@1 is the validation (300 puzzles x 32 samples), smoothed as on the main page.

    python reports/ablation_report.py --same-teachers opd_b3/teachers.json --cache CACHE --html ablation.html [--no-sync]
"""
import argparse
import json
import os
import sys
import time

import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from drivers.opd_waves import ABLATED as PAIRS, ABLATIONS
from reports.curves import best, done, mirror, smoothed, teacher_cell, write_page
from reports.matched_report import DATA

WANDB = "rl-distill/synth-chess-opd"
BLOCK = 10


def kl_keys(flags):
    """The W&B keys that hold the KL of a run with these fastrl flags changed: the loss it trains on, phase by phase."""
    if "--off-policy-steps" in flags:
        return ["distill/fkl", "distill/rkl"]
    return ["distill/rkl"] if flags.get("--distill-loss") == "rkl" else ["distill/k1"]


# run-name suffix: its KL keys; "" is the original run
VARIANTS = {"": kl_keys({}), **{suffix: kl_keys(flags) for variants in ABLATIONS.values() for suffix, flags in variants}}


def pair_name(size, run, rollouts):
    """The original run of a pair: the original <size> base's checkpoint into the <size> forward-KL student, mb 128."""
    at = "base" if run == "BASE" else f"{teacher_cell(run)}_r{rollouts:08d}"
    return f"opd_b3fkl_{size}5B_{at}_to_{size}fkl_mb128"


def kl_curve(api, name, keys):
    """[[step, mean KL over the block ending at step]] of whichever of keys each step logged; [] before the run has logged."""
    try:
        run = api.run(f"{WANDB}/{name}")
    except wandb.errors.CommError:
        return []
    blocks = {}
    for key in keys:
        h = run.history(keys=[key], samples=10000)
        for st, v in zip(h["_step"], h[key]) if len(h) else ():
            blocks.setdefault(-(-int(st) // BLOCK) * BLOCK, []).append(float(v))
    return [[st, round(sum(vs) / len(vs), 5)] for st, vs in sorted(blocks.items())]


def pass_curve(opd, name):
    b = best(opd, name)
    return ([[st, round(v, 2)] for st, v in smoothed(b["history"])], done(opd, name)) if b else ([], False)


def collect(api, opd, picks):
    """picks: the original bases' picked RL checkpoints, {size: [[run | "BASE", rollouts, RL TFLOPs, smoothed pass@1, final]]}."""
    scores = {(s, run, r): sc for s, ps in picks.items() for run, r, _, sc, _ in ps}
    pairs = []
    for s, teachers in PAIRS.items():
        for run, r in teachers:
            runs = {}
            for v, keys in VARIANTS.items():
                name = pair_name(s, run, r) + (f"_{v}" if v else "")
                curve, finished = pass_curve(opd, name)
                runs[v or "orig"] = {"kl": kl_curve(api, name, keys), "pass": curve, "done": finished}
            pairs.append({"size": s, "tr": r, "teacher": scores[(s, run, r)], "runs": runs})
    return {"built": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "block": BLOCK, "pairs": pairs}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--same-teachers", required=True, help="the original bases' picked RL checkpoints (the B3 distillation's table)")
    ap.add_argument("--cache", required=True, help="the local mirror of S3 runs/")
    ap.add_argument("--html", required=True)
    ap.add_argument("--no-sync", action="store_true", help="build from the mirror as it is")
    a = ap.parse_args(argv)
    opd = mirror(a.cache, DATA, "opd", ["opd_b3fkl_*"], sync=not a.no_sync)
    data = collect(wandb.Api(), opd, json.load(open(a.same_teachers)))
    write_page("ablation_report.html", a.html, data)
    print(f"built {data['built']}: {sum(len(r['kl']) > 0 for p in data['pairs'] for r in p['runs'].values())} runs with KL")


if __name__ == "__main__":
    main()
