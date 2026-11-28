"""The batch size x learning rate RL sweep's page (rl_scale_plan.py): per (prompts per update, lr) the validation pass@1
at every 32,768 sampled rollouts with the cumulative training TFLOPs there (S3 best.json; a preliminary run's
validations before 32,768 come from its <run>_early), the run's state (COMPLETE.json) and its training curves against
rollouts (W&B: train score, group fractions, response length, entropy).

Training FLOPs are the trained ones: sampling for every rollout, the update (and the pi_old forward) only for rollouts of
mixed groups; a rollout of an all-right or all-wrong group has zero advantage and no gradient. Runs from before fastrl
skipped those rollouts (best.json without skip_from_step, or up to that step) counted every rollout's update: their
count is scaled by the share W&B's per-step tflops and groups/mixed give the mixed groups (as if a step's mixed and
other groups were equally long). A validation is [rollouts, pass@1 %, trained TFLOPs, TFLOPs as counted].

    python reports/rls_report.py --html /tmp/synth/rls.html [--cache /tmp/synth/rls_cache] [--note "..."] [--findings FILE]

One page, a block per model size (GRIDS): the 20m, then the 100m.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import curve_fit

import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from files import read_json
from plans.rl_scale_plan import (CORNER, DATA, EARLY, FIRST, LRS, MID, MINIBATCHES, N, PROMPTS, VAL_ROLLOUTS, WIDE, WIDE_LRS,
                                 cells, b5_name, big_name, BIG_BUDGET, EXT_BUDGET, EXT_CELLS, LV, lv_name, G_BUDGET, G_LRS, g_name, mid_lrs, redo_budget, run_name, wandb_id)
from report import S3, aws

WANDB = "rl-distill/synth-chess-rls"
KEYS = {"score": "train/score", "mixed": "groups/mixed", "all_zero": "groups/all_zero", "all_one": "groups/all_one",
        "length": "response_length/mean", "entropy": "actor/entropy", "step_s": "timing_s/step"}
PERCENT = ("score", "mixed", "all_zero", "all_one")
STATUS = {"max_steps": "done", "collapse": "collapsed", "early_stop": "early stop"}


def wandb_curves(api, name):
    try:
        r = api.run(f"{WANDB}/{wandb_id(name)}")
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
            h = api.run(f"{WANDB}/{wandb_id(name)}").history(keys=["tflops/gen", "tflops/update_actor", "groups/mixed"], samples=20000, pandas=False)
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


def merged(best):
    """A best.json as one record. fastrl restarts the record when a resumed run validates with another --val-n (the 8M
    continuations: 16 or 32 -> 32 samples), keeping the old one as "previous", and the new record's skip_from_step is the
    resume step: the curve is the previous record's validations before the restart step and the new record's from it
    (the restart step's own validation, with the new sample count, replaces the old one), and the zero-advantage switch
    is the previous record's."""
    if not best or "previous" not in best:
        return best
    prev = merged(best["previous"])
    start = best["history"][0][0] if best["history"] else float("inf")
    skip = min(prev.get("skip_from_step", float("inf")), best.get("skip_from_step", float("inf")))
    return {**best, "history": [h for h in prev["history"] if h[0] < start] + best["history"],
            "tflops": [t for t in prev.get("tflops", []) if t[0] < start] + best.get("tflops", []),
            **({"skip_from_step": skip} if skip < float("inf") else {})}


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
EXT_P = """
      <p>To 8M rollouts (from 2026-11-28): eight cells continued from their 2M checkpoints, the same for the 20M-1B and
      20M-5B: lr 8e-5 at 256 to 4,096 rollouts per update and 1.13e-4 at 1,024 to 4,096, chosen to bracket the band's
      predicted position at 4M and 8M by a factor 2 on each side. Past 2M they validate every 262,144 rollouts with 32
      samples per puzzle, and only they enter the fits there (a budget counts once all eight have reached it): whether the
      best score keeps rising log-linearly or bends into a sigmoid.</p>"""
# size -> (page title, prompts per update -> budget, the grid's rates, each batch size's rates, the grid's paragraph)
GRIDS = {"20m": ("Chess RL Batch × LR Scaling", {**{p: v[0] for p, v in PROMPTS.items()}, 1: 2 ** 17}, LRS,
                  lambda p: sorted(set(cells(p)) | (set(LRS) if p in LV["20m"][2] else set())), """<p>The grid is eight batch sizes, 32 to 4,096 rollouts per update, by five learning rates a factor √2 apart, 4e-5 to 1.6e-4.
      Runs train to 2M rollouts; batches 64 and 128 stop at 1M and batch 32 at 524k. The first, sparser grid also ran 1e-5 and
      2e-5 at some batch sizes (to 1M rollouts), shown in gray. A run stops early only after three validations in a row below
      half its starting score.</p>
      <p>Warmup correction: the original runs ramp the learning rate over 20 steps (80 updates), which costs a run about 40
      × (rollouts per update) of effective rollouts and handicaps large batches at small budgets. Every cell was rerun with
      a 10-update warmup up to the first budget where the old warmup costs at most 10% (400 × rollouts per update: 16k
      rollouts at batch 32 up to 1.64M at batch 4,096); below that budget a cell shows the rerun, from it on the original
      run. The small-batch corner (batch 16, and lr 2.26e-4 at batch 32 and 64, to 131k rollouts) uses the 10-update
      warmup only.</p>""" + EXT_P),
         "50m": ("", {p: v[0] for p, v in MID.items()}, LRS, lambda p: list(LRS) if p in LV["50m"][2] else mid_lrs(p), """<p>The detailed grid straight away: eight batch sizes, 32
      to 4,096 rollouts per update, by four learning rates √2 apart, the band shifted one rung up from 512 rollouts per update
      along the 20M's diagonal (4e-5 to 1.13e-4 below, 5.66e-5 to 1.6e-4 from there). Runs train to 2M rollouts from batch
      512, 1M at 64-256, 524k at 32. Validation uses 32 samples per puzzle (half the sampling variance of the 20M's 16) and
      every validation's weights are kept. The trainer leaves groups with zero advantage out of the update. The 50M starts at
      53% on B1 (the 20M at 26%).</p>"""),
         "20m-5b": ("", {p: v[0] for p, v in PROMPTS.items()}, LRS, lambda p: list(LRS), """<p>The 20M again, pretrained on
      5B tokens instead of 1B (the same SFT on the 410M search traces, chess/bases/cot410noinj_20m_5B@1875): the 20M-1B's grid
      (eight batch sizes, 32 to 4,096 rollouts per update, by the five rates 4e-5 to 1.6e-4, the same budgets) with the
      10-update warmup from the start and every validation's weights kept. Same parameters, a better starting model: whether
      the ridge follows the model size or the starting score.</p>""" + EXT_P),
         "200m": ("", G_BUDGET, LRS, lambda p: list(LRS) if p <= 32 else list(G_LRS or LRS), """<p>The 200M (1B tokens, the
      same SFT) in two phases on fastrl --fast, every run validated at log-spaced budgets (about two per doubling: 4k, 6k,
      8k, 12k, 16k, ... 1M, 1.5M, 2M) with 32 samples per puzzle and every validation kept. Phase A: 32 to 512 rollouts
      per update by all five rates, to 256k. Phase B: every batch size, 32 to 4,096, at the two adjacent rates that did
      best in phase A (chosen automatically when phase A ends), to 2M from 128 rollouts per update (1M at 64, 512k at
      32); phase A's runs at those rates continue from 256k.</p>"""),
         "100m": ("", BIG_BUDGET, LRS, lambda p: list(LRS), """<p>The 100M (pretrained on 1B
      tokens, the same SFT), the detailed grid at once on fastrl --fast (same algorithm, 2-3x faster per GPU): eight batch
      sizes, 32 to 4,096 rollouts per update, by the same four rates at every batch size, 4e-5 to 1.13e-4 (the best rate
      stayed near 8e-5 at every budget for the 20M, 20M-5B and 50M: fix the rate, scale the batch). Budgets as the 50M's:
      2M rollouts from batch 512, 1M at 64-256, 512k at 32. 32 validation samples per puzzle, every validation's weights
      kept, the 10-update warmup. Completed on 2026-11-26 so the 2M budget brackets the ridge: 128 and 256 rollouts per
      update continued from 1M to 2M, and the fifth rate, 1.6e-4, added at every batch size.</p>""")}


SHOWN = ("20m", "50m", "20m-5b", "100m", "200m")  # the 100m: the fast detailed grid (the wide one was stopped on 2026-11-24)


def run(api, root, prompts, lr, size):
    """One cell (cell): plus, for a small batch with a log-validation run (rl_scale_plan.lv_plans, seed 1, to 512k), that
    run's validations: at a budget both have, the mean of the two seeds (the gap kept as v[5]); at the others, the one run's."""
    out = cell(api, root, prompts, lr, size)
    if prompts not in LV.get(size, ((),) * 3)[2]:
        return out
    lv = one_run(api, root, prompts, lr, lv_name(size, prompts, lr))
    if not lv["val"]:
        return out if out["val"] else {**out, "status": lv["status"]}
    if not out["val"]:
        return {**lv, "seeds": 1}
    mine = {v[0]: v for v in out["val"]}
    for v in lv["val"]:
        if v[0] in mine and v[0] > 0:
            o = mine[v[0]]
            mine[v[0]] = [o[0], (o[1] + v[1]) / 2, o[2], o[3], o[4] if len(o) > 4 else 0, round(abs(o[1] - v[1]), 2)]
        elif v[0] not in mine:
            mine[v[0]] = v
    out["val"] = sorted(mine.values())
    out["best"] = max(out["val"], key=lambda x: x[1])[:2]
    out["seeds"] = 2
    return out


def cell(api, root, prompts, lr, size):
    """One grid cell: its validations (points), its training curves as [rollouts, value]. A 20m cell with a warmup redo
    (<run>_wu10, rl_scale_plan.REDO) takes the redo's validations below the redo's budget and the original run's from
    there on; a corner cell (CORNER) is its redo run alone."""
    if size == "20m-5b":
        return one_run(api, root, prompts, lr, b5_name(prompts, lr))
    if size == "100m":
        return one_run(api, root, prompts, lr, big_name(prompts, lr))
    if size == "200m":
        return one_run(api, root, prompts, lr, g_name(prompts, lr))
    name = run_name(prompts, lr, size)
    if size != "20m" or prompts in CORNER and lr in CORNER[prompts] or prompts not in PROMPTS:  # the last: a corner batch's other rates (lv runs only)
        return one_run(api, root, prompts, lr, name if size != "20m" else name + "_wu10")
    out = one_run(api, root, prompts, lr, name)
    if lr not in LRS:  # the first grid's other rates were not redone
        return out
    redo = one_run(api, root, prompts, lr, name + "_wu10")
    if redo["val"]:  # the redo as far as it has reached (continued to the full budget: cont_plans), the original after
        cut = max(redo_budget(prompts), redo["val"][-1][0] + 1)
        out["val"] = sorted([p for p in redo["val"] if p[0] < cut] + [p for p in out["val"] if p[0] >= cut or p[0] == 0])
        out["best"] = max(out["val"], key=lambda x: x[1])[:2]
        if redo["val"][-1][0] >= max(p[0] for p in out["val"]):  # the redo now covers the whole cell
            out.update({k: redo[k] for k in ("status", "rollouts", "step_s", "train")})
    out["redo"] = {"status": redo["status"], "to": PROMPTS[prompts][0],
                   "at": redo["val"][-1][0] if redo["val"] else 0}
    return out


RESCORED = {}  # (run, rollouts) -> (pass@1 %, samples per puzzle): rescore.py's re-scored validation checkpoints


def rescored(cache):
    """rescore.py's results (runs/rescore/<model>/<job>/<run>__r<rollouts>.json) as RESCORED."""
    root = os.path.join(cache, "rescore")
    aws(["aws", "s3", "sync", "--only-show-errors", f"{S3}/runs/rescore", root, "--exclude", "*", "--include", "*__r*.json"])
    for dirpath, _, files in os.walk(root):
        for f in files:
            if "__r" in f:
                r = read_json(os.path.join(dirpath, f))
                RESCORED[r["run"], r["rollouts"]] = (100 * r["mean"]["score"], r["n"])


def one_run(api, root, prompts, lr, name):
    """One run dir: its validations (points; a re-scored checkpoint's score replaces its validation's, the sample count
    appended), its training curves as [rollouts, value]."""
    per_step = MINIBATCHES * prompts * N
    d = os.path.join(root, name)
    get = lambda f: read_json(os.path.join(d, f)) if os.path.exists(os.path.join(d, f)) else None
    best, done, early = merged(get("best.json")), get("COMPLETE.json"), get("../" + name + "_early/best.json")
    curves = wandb_curves(api, name) if best else {}
    step_s = [v for _, v in curves.pop("step_s", [])][-20:]
    val = sorted(points(api, root, name, per_step, best, done) + [
        p for p in points(api, root, name + "_early", per_step, early, True) if 0 < p[0] < VAL_ROLLOUTS] * bool(best))
    val = [[v[0], RESCORED[name, v[0]][0], *v[2:4], RESCORED[name, v[0]][1]] if (name, v[0]) in RESCORED else v for v in val]
    return {"lr": f"{lr:g}", "status": STATUS[done["reason"]] if done else "running" if best else
            "starting" if os.path.exists(os.path.join(d, "job.log")) else "queued",
            "val": val, "best": max(val, key=lambda x: x[1])[:2] if val else None,
            "rollouts": max([val[-1][0] if val else 0, *(s * per_step for s, _ in curves.get("score", [])[-1:])]),
            "step_s": sum(step_s) / len(step_s) if step_s else None,
            "train": {k: [[s * per_step, 100 * v if k in PERCENT else v] for s, v in c] for k, c in curves.items()}}


LAW_FROM = 2 ** 14  # every fit starts here (8k is still inside the warmup transient: an outlier on the 50m)
FIT_FROM = LAW_FROM  # the score fits too (user, 2026-11-26: all the laws from 16k)
MIN_UPDATES = 16  # a cell counts at a budget once it has taken this many updates there (6 past the 10-update warmup)
NEAR = 1.5  # near-optimal (DeepSeek LLM's fits): within this many points of the budget's best smoothed score (noise ~0.7)


def sigmoid(x, s0, top, b, mid):
    """ScaleRL's compute-performance curve (Khatri et al. 2025): s0 + (top - s0) / (1 + (mid / x)^b), in log10 x and mid."""
    return s0 + (top - s0) / (1 + 10 ** (b * (mid - x)))


def laws(batches):
    """The scaling-law fits of one size (None without enough budgets). Each run's scores are smoothed over three
    neighbouring validations. At every budget from LAW_FROM on that at least a third of the runs (and 8) have reached with
    MIN_UPDATES updates or more (a run still in its warmup is not yet a point on the ridge):
    the ridge position B*/lr*^2 (the peak of a quadratic in log2(B / lr^2) fitted to every cell, weighted
    exp(-(best - score) / 4); bracketed when some run lies at least a factor 2 in B/lr^2 beyond the peak on each side, and
    only the bracketed budgets enter the ridge fit), and the best cell's score with the training TFLOPs it had spent. Fits: B*/lr*^2 = a x^b,
    S* = a + b log10 x and the sigmoid (S0, the score before RL, fixed; the asymptote at most 100), for x
    the rollouts and the TFLOPs; the score fits use the budgets from FIT_FROM on. DeepSeek LLM's (arXiv 2401.02954 section
    3.1) batch and lr laws: B_opt = a x^b and lr_opt = a x^b through every near-optimal (budget, cell): smoothed score within
    NEAR points of the budget's best. Every fit starts at LAW_FROM and weighs each doubling of rollouts
    the same (a budget's weight: 1 / the budgets in its doubling), so the dense validations at large budgets do not
    dominate. Scatter = weighted rms residual (decades or points); the sigmoid's asymptote also has its standard error."""
    runs = {}
    for b in batches:
        for r in b["runs"]:
            if r and r["val"]:
                s = [x[1] for x in r["val"]]
                runs[(b["rollouts"], float(r["lr"]))] = {
                    x[0]: (sum(s[max(0, i - 1):i + 2]) / len(s[max(0, i - 1):i + 2]), x[2]) for i, x in enumerate(r["val"])}
    need, pts = max(8, len(runs) // 3), []  # a third: the 200m two-rate phase B (16 of 31 runs) reaches past 512k
    ext = sum(len(ps) for ps in EXT_CELLS.values())  # past 2M only the 8M continuations (ext_plans): every one of them
    for n in sorted({n for v in runs.values() for n in v if n >= LAW_FROM}):
        cells = [(B, lr, *v[n]) for (B, lr), v in runs.items() if n in v and n >= MIN_UPDATES * B]
        if len(cells) < (need if n <= 2 ** 21 else min(need, ext)):
            continue
        top = max(c[2] for c in cells)
        u = np.array([math.log2(B / lr ** 2) for B, lr, _, _ in cells])
        z, w = np.array([c[2] for c in cells]), np.exp(-(top - np.array([c[2] for c in cells])) / 4)
        q = np.polyfit(u, z, 2, w=np.sqrt(w))
        best = max(cells, key=lambda c: c[2])
        if q[0] < 0:
            pts.append({"rollouts": n, "tflops": best[3], "score": best[2], "ridge": 2 ** (-q[1] / (2 * q[0])),
                        "bracketed": bool(u.min() <= -q[1] / (2 * q[0]) - 1 and u.max() >= -q[1] / (2 * q[0]) + 1),
                        "cell": [best[0], f"{best[1]:g}"],  # every run there: its B/lr^2, its weight in the fit
                        "cells": [[float(f"{B / lr ** 2:.4g}"), round(float(wi), 3)] for (B, lr, _, _), wi in zip(cells, w)],
                        "near": [[B, lr] for B, lr, s, _ in cells if top - s <= NEAR]})  # DeepSeek's near-optimal set
    if len(pts) < 4:
        return None
    s0 = float(np.mean([r["val"][0][1] for b in batches for r in b["runs"] if r and r["val"] and r["val"][0][0] == 0]))
    late = [p for p in pts if p["rollouts"] >= FIT_FROM]
    late = late if len(late) >= 4 else pts

    def octave(n):  # every doubling of rollouts weighs the same: a budget's weight is 1 / the budgets in its doubling
        o = np.floor(np.log2(n))
        return 1 / np.array([np.sum(o == k) for k in o])

    def fit_sigmoid(x, y, w):
        x, y = np.log10(x), np.array(y)
        try:
            k, cov = curve_fit(lambda x, top, b, mid: sigmoid(x, s0, top, b, mid), x, y, p0=[min(99.0, y.max() + 20), 0.5, x.max() + 0.5],
                               sigma=1 / np.sqrt(w), bounds=([y.max(), 0.01, x.min() - 4], [100.0, 5.0, x.max() + 8]), maxfev=20000)
        except RuntimeError:
            return None
        se = np.sqrt(np.diag(cov)) if np.all(np.isfinite(cov)) else [float("nan")] * 3
        res = y - sigmoid(x, s0, *k)
        return {"s0": s0, "top": k[0], "b": k[1], "mid": k[2], "top_se": float(se[0]), "scatter": float(np.sqrt(np.average(res ** 2, weights=w)))}

    def fit(x, y, log_y, w):
        x, y = np.log10(x), np.log10(y) if log_y else np.array(y)
        k = np.polyfit(x, y, 1, w=np.sqrt(w))
        return {"slope": k[0], "intercept": k[1], "scatter": float(np.sqrt(np.average((y - np.polyval(k, x)) ** 2, weights=w)))}
    out = {"points": pts, "fit_from": FIT_FROM if late is not pts else 0, "s0": s0, "near": NEAR}
    for axis in ("rollouts", "tflops"):
        xl, wl = [p[axis] for p in late], octave([p["rollouts"] for p in late])
        wp = octave([p["rollouts"] for p in pts])
        # DeepSeek: a power law through every near-optimal (budget, setting); a budget's settings share its weight
        xn = [p[axis] for p in pts for _ in p["near"]]
        wn = np.array([wi / len(p["near"]) for p, wi in zip(pts, wp) for _ in p["near"]])
        rb = [p for p in pts if p["bracketed"]] or pts  # the ridge fit: the budgets whose cells bracket the peak
        out[axis] = {"ridge": fit([p[axis] for p in rb], [p["ridge"] for p in rb], True, octave([p["rollouts"] for p in rb])),
                     "loglin": fit(xl, [p["score"] for p in late], False, wl), "sigmoid": fit_sigmoid(xl, [p["score"] for p in late], wl),
                     "batch": fit(xn, [B for p in pts for B, _ in p["near"]], True, wn),
                     "lr": fit(xn, [lr for p in pts for _, lr in p["near"]], True, wn)}
    return out


def collect(cache, size):
    _, budgets, core, rates, grid = GRIDS[size]
    root = os.path.join(cache, "rls")
    aws(["aws", "s3", "sync", "--delete", "--only-show-errors", f"{S3}/runs/{DATA}/rls", root, "--exclude", "*",
         "--include", "*/best.json", "--include", "*/COMPLETE.json", "--include", "*/job.log"])
    api = wandb.Api()
    every = sorted({lr for p in budgets for lr in rates(p)})
    out = {"updated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "lrs": [f"{x:g}" for x in every],
            "core": [f"{x:g}" for x in core], "val_rollouts": VAL_ROLLOUTS, "early": EARLY, "n": N, "minibatches": MINIBATCHES,
            "model": size.upper(), "prefix": {"20m-5b": "20m_5B_noinj", "100m": "100m_1B_noinj (…_fast)", "200m": "200m_1B_noinj (…_lv)"}.get(size, f"{size}_1B_noinj"), "grid": grid, "estimated": size == "20m",
            "notes": {f"{lr:g}": "first grid" for p in FIRST for lr in FIRST[p] if lr not in LRS} | (
                {f"{lr:g}": "corner" for lrs in CORNER.values() for lr in lrs if lr not in LRS} if size == "20m" else {}),
            "ext_budget": EXT_BUDGET, "ext_n": sum(len(ps) for ps in EXT_CELLS.values()) if size in ("20m", "20m-5b") else 0,
            "batches": [{"prompts": p, "rollouts": p * N, "per_step": MINIBATCHES * p * N, "budget": budgets[p],
                         # the rates continued to EXT_BUDGET at this batch size (ext_plans: the 20m-1B and 20m-5B)
                         "ext": [f"{lr:g}" for lr, ps in EXT_CELLS.items() if p in ps] if size in ("20m", "20m-5b") else [],
                         "runs": [run(api, root, p, lr, size) if lr in rates(p) else None for lr in every]}
                        for p in sorted(budgets)]}
    return {**out, "laws": laws(out["batches"])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="/tmp/synth/rls_cache")
    ap.add_argument("--html", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--findings")
    a = ap.parse_args()
    rescored(a.cache)
    sizes = [collect(a.cache, size) for size in SHOWN]
    data = {"updated": sizes[0]["updated"], "intro": COMMON, "sizes": sizes, "note": a.note,
            "findings": [x for x in open(a.findings).read().splitlines() if x.strip()] if a.findings else []}
    page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rls_report.html")).read()
    with open(a.html, "w") as f:
        f.write(page.replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
