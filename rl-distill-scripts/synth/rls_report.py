"""The batch size x learning rate RL sweep's page (rl_scale_plan.py): per (prompts per update, lr) the validation pass@1
at every 32,768 sampled rollouts with the cumulative training TFLOPs there (S3 best.json; a preliminary run's
validations before 32,768 come from its <run>_early), the run's state (COMPLETE.json) and its training curves against
rollouts (W&B: train score, group fractions, response length, entropy).

Training FLOPs are the trained ones: sampling for every rollout, the update (and the pi_old forward) only for rollouts of
mixed groups; a rollout of an all-right or all-wrong group has zero advantage and no gradient. Runs from before fastrl
skipped those rollouts (best.json without skip_from_step, or up to that step) counted every rollout's update: their
count is scaled by the share W&B's per-step tflops and groups/mixed give the mixed groups (as if a step's mixed and
other groups were equally long). A validation is [rollouts, pass@1 %, trained TFLOPs, TFLOPs as counted].

    python rls_report.py --html /tmp/synth/rls.html [--cache /tmp/synth/rls_cache] [--note "..."] [--findings FILE]

One page, a block per model size (GRIDS): the 20m, then the 100m.
"""
import argparse
import json
import os
import time

import wandb

from files import read_json
from report import S3, aws
from rl_scale_plan import DATA, EARLY, LRS, MINIBATCHES, N, PROMPTS, VAL_ROLLOUTS, WIDE, WIDE_LRS, cells, run_name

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


def untrained_share(api, root, name, best, done):
    """step -> the share of the run's counted TFLOPs through that validation that updated zero-advantage rollouts:
    sum of (1 - groups/mixed) x tflops/update_actor over sum of tflops/total, over the steps before fastrl skipped them
    (W&B; kept in root/<name>/flops.json once the run is done)."""
    switch = best.get("skip_from_step", float("inf"))
    cache = os.path.join(root, name, "flops.json")
    if done and os.path.exists(cache):
        rows = read_json(cache)
    else:
        try:
            h = api.run(f"{WANDB}/rls-{name}").history(keys=["tflops/gen", "tflops/update_actor", "groups/mixed"], samples=20000, pandas=False)
        except (wandb.errors.CommError, ValueError):
            h = []
        rows = sorted([x["_step"], x["tflops/gen"], x["tflops/update_actor"], x["groups/mixed"]] for x in h)
        if done:
            with open(cache, "w") as f:
                json.dump(rows, f)
    out, i, total, waste = {}, 0, 0.0, 0.0
    for step, _ in best["history"]:
        while i < len(rows) and rows[i][0] <= min(step, switch):
            total, waste, i = total + rows[i][1] + rows[i][2], waste + (1 - rows[i][3]) * rows[i][2], i + 1
        out[step] = waste / total if total else 0.0
    return out


def points(api, root, name, per_step, best, done):
    """A run's validations as [rollouts, pass@1 %, trained TFLOPs, TFLOPs as counted]."""
    if not best:
        return []
    share, counted = untrained_share(api, root, name, best, done), dict(map(tuple, best["tflops"]))
    switch = max([s for s in counted if s <= best.get("skip_from_step", float("inf"))], default=0)
    # counted through the switch step with every rollout's update, after it without the zero-advantage ones
    trained = lambda s: counted[min(s, switch)] * (1 - share[s]) + counted[s] - counted[min(s, switch)]
    return [[s * per_step, 100 * v, trained(s), counted[s]] for s, v in best["history"]]


COMMON = """<p>Scaling laws of RL hyperparameters, after DeepSeek LLM (arXiv 2401.02954, section 3.1): which batch size and learning
      rate are best at each compute budget. Each model, pretrained on 1B tokens and fine-tuned on our 410M search traces, is
      trained with GRPO + PPO clip × TIS (cap 2): group size 16, four updates per step, 20 warmup steps, then a constant learning
      rate, on the whole B1 pool (about 24,800 puzzles). Every run validates on the same 300 held-out B1 puzzles × 16 samples
      every 32,768 rollouts (runs of up to 512 rollouts per update also at 8,192 and 16,384), so each batch size and learning
      rate has a score at the same compute budgets. Because the rate is constant, a run's score at a smaller budget is exactly
      what a run planned for that budget would get.</p>"""
# size -> (page title, prompts per update -> budget, the grid's rates, each batch size's rates, the grid's paragraph)
GRIDS = {"20m": ("Chess RL Batch × LR Scaling", {p: v[0] for p, v in PROMPTS.items()}, LRS, cells, """<p>The grid is eight batch sizes, 32 to 4,096 rollouts per update, by five learning rates a factor √2 apart, 4e-5 to 1.6e-4.
      Runs train to 2M rollouts; batches 64 and 128 stop at 1M and batch 32 at 524k. The first, sparser grid also ran 1e-5 and
      2e-5 at some batch sizes (to 1M rollouts), shown in gray. A run stops early only after three validations in a row below
      half its starting score.</p>"""),
         "100m": ("Chess RL Batch × LR, 100M", {p: v[0] for p, v in WIDE.items()}, WIDE_LRS, lambda p: list(WIDE_LRS), """<p>A wide first grid for this size: four batch sizes, 64 to 4,096 rollouts per update, by four learning rates a factor 2
      apart, 2e-5 to 1.6e-4. Runs train to 1M rollouts, 2M for the largest batch. The trainer leaves groups with zero advantage
      out of the update. A run stops early only after three validations in a row below half its starting score.</p>""")}


def run(api, root, prompts, lr, size):
    """One run: its validations (points), its training curves as [rollouts, value]."""
    name, per_step = run_name(prompts, lr, size), MINIBATCHES * prompts * N
    d = os.path.join(root, name)
    get = lambda f: read_json(os.path.join(d, f)) if os.path.exists(os.path.join(d, f)) else None
    best, done, early = get("best.json"), get("COMPLETE.json"), get("../" + name + "_early/best.json")
    curves = wandb_curves(api, name) if best else {}
    step_s = [v for _, v in curves.pop("step_s", [])][-20:]
    val = sorted(points(api, root, name, per_step, best, done) + [
        p for p in points(api, root, name + "_early", per_step, early, True) if 0 < p[0] < VAL_ROLLOUTS] * bool(best))
    return {"lr": f"{lr:g}", "status": STATUS[done["reason"]] if done else "running" if best else
            "starting" if os.path.exists(os.path.join(d, "job.log")) else "queued",
            "val": val, "best": max(val, key=lambda x: x[1])[:2] if val else None,
            "rollouts": max([val[-1][0] if val else 0, *(s * per_step for s, _ in curves.get("score", [])[-1:])]),
            "step_s": sum(step_s) / len(step_s) if step_s else None,
            "train": {k: [[s * per_step, 100 * v if k in PERCENT else v] for s, v in c] for k, c in curves.items()}}


def collect(cache, size):
    _, budgets, core, rates, grid = GRIDS[size]
    root = os.path.join(cache, "rls")
    aws(["aws", "s3", "sync", "--delete", "--only-show-errors", f"{S3}/runs/{DATA}/rls", root, "--exclude", "*",
         "--include", "*/best.json", "--include", "*/COMPLETE.json", "--include", "*/job.log"])
    api = wandb.Api()
    every = sorted({lr for p in budgets for lr in rates(p)})
    return {"updated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "lrs": [f"{x:g}" for x in every],
            "core": [f"{x:g}" for x in core], "val_rollouts": VAL_ROLLOUTS, "early": EARLY, "n": N, "minibatches": MINIBATCHES,
            "model": size.upper(), "grid": grid, "estimated": size == "20m",
            "batches": [{"prompts": p, "rollouts": p * N, "per_step": MINIBATCHES * p * N, "budget": budgets[p],
                         "runs": [run(api, root, p, lr, size) if lr in rates(p) else None for lr in every]}
                        for p in sorted(budgets)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="/tmp/synth/rls_cache")
    ap.add_argument("--html", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--findings")
    a = ap.parse_args()
    sizes = [collect(a.cache, size) for size in GRIDS]
    data = {"updated": sizes[0]["updated"], "intro": COMMON, "sizes": sizes, "note": a.note,
            "findings": [x for x in open(a.findings).read().splitlines() if x.strip()] if a.findings else []}
    page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rls_report.html")).read()
    with open(a.html, "w") as f:
        f.write(page.replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
