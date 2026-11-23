"""The batch size x learning rate RL sweep's page (rl_scale_plan.py): per (prompts per update, lr) the validation pass@1
at every 32,768 sampled rollouts with the cumulative training TFLOPs there (S3 best.json; a preliminary run's
validations before 32,768 come from its <run>_early), the run's state (COMPLETE.json) and its training curves against
rollouts (W&B: train score, group fractions, response length, entropy).

    python rls_report.py --html /tmp/synth/rls.html [--cache /tmp/synth/rls_cache] [--note "..."] [--findings FILE]
"""
import argparse
import json
import os
import time

import wandb

from files import read_json
from report import S3, aws
from rl_scale_plan import DATA, EARLY, LRS, MINIBATCHES, N, PROMPTS, VAL_ROLLOUTS, cells, run_name

WANDB = "rl-distill/synth-chess-rls"
KEYS = {"score": "train/score", "mixed": "groups/mixed", "all_zero": "groups/all_zero", "all_one": "groups/all_one",
        "length": "response_length/mean", "entropy": "actor/entropy", "step_s": "timing_s/step"}
PERCENT = ("score", "mixed", "all_zero", "all_one")
STATUS = {"max_steps": "done", "collapse": "collapsed", "early_stop": "early stop"}


def wandb_curves(api, name):
    try:
        r = api.run(f"{WANDB}/rls-{name}")
    except (wandb.errors.CommError, ValueError):
        return {}
    h = r.history(keys=list(KEYS.values()), samples=500, pandas=False)
    return {k: [[x["_step"], x[key]] for x in h if x.get(key) is not None] for k, key in KEYS.items()}


def run(api, root, prompts, lr):
    """One run: its validations as [rollouts, pass@1 %, TFLOPs], its training curves as [rollouts, value]."""
    name, per_step = run_name(prompts, lr), MINIBATCHES * prompts * N
    d = os.path.join(root, name)
    get = lambda f: read_json(os.path.join(d, f)) if os.path.exists(os.path.join(d, f)) else None
    best, done, early = get("best.json"), get("COMPLETE.json"), get("../" + name + "_early/best.json")
    curves = wandb_curves(api, name) if best else {}
    step_s = [v for _, v in curves.pop("step_s", [])][-20:]
    points = lambda b: [[s * per_step, 100 * v, dict(map(tuple, b["tflops"]))[s]] for s, v in b["history"]] if b else []
    val = sorted(points(best) + [p for p in points(early) if 0 < p[0] < VAL_ROLLOUTS] * bool(best))
    return {"lr": f"{lr:g}", "status": STATUS[done["reason"]] if done else "running" if best else
            "starting" if os.path.exists(os.path.join(d, "job.log")) else "queued",
            "val": val, "best": max(val, key=lambda x: x[1])[:2] if val else None,
            "rollouts": max([val[-1][0] if val else 0, *(s * per_step for s, _ in curves.get("score", [])[-1:])]),
            "step_s": sum(step_s) / len(step_s) if step_s else None,
            "train": {k: [[s * per_step, 100 * v if k in PERCENT else v] for s, v in c] for k, c in curves.items()}}


def collect(cache):
    root = os.path.join(cache, "rls")
    aws(["aws", "s3", "sync", "--delete", "--only-show-errors", f"{S3}/runs/{DATA}/rls", root, "--exclude", "*",
         "--include", "*/best.json", "--include", "*/COMPLETE.json", "--include", "*/job.log"])
    api = wandb.Api()
    every = sorted({lr for p in PROMPTS for lr in cells(p)})
    return {"updated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "lrs": [f"{x:g}" for x in every],
            "core": [f"{x:g}" for x in LRS], "val_rollouts": VAL_ROLLOUTS, "early": EARLY, "n": N, "minibatches": MINIBATCHES,
            "batches": [{"prompts": p, "rollouts": p * N, "per_step": MINIBATCHES * p * N, "budget": PROMPTS[p][0],
                         "runs": [run(api, root, p, lr) if lr in cells(p) else None for lr in every]}
                        for p in sorted(PROMPTS)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="/tmp/synth/rls_cache")
    ap.add_argument("--html", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--findings")
    a = ap.parse_args()
    data = {**collect(a.cache), "note": a.note,
            "findings": [x for x in open(a.findings).read().splitlines() if x.strip()] if a.findings else []}
    page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rls_report.html")).read()
    with open(a.html, "w") as f:
        f.write(page.replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
