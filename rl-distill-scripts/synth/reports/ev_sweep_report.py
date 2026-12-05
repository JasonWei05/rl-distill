"""The even-validation sweep's page (rl_scale_plan.ev_jobs: the 20m and 50m pretrained on 5B tokens, B1, 9 batch sizes x
6 rates, every run validated near the same 37 log-even budgets): every run's validation curve, the per-budget frontier,
the near-optimal band (the cells within NEAR points of a budget's best) and power-law fits of the band's batch, rate,
updates and B/lr^2 against the rollout budget and against training TFLOPs, the batch x rate matrix at any budget, and
the runs' progress.

A cell takes part in a budget when one of its validations lies within TOL doublings of it. A budget is "final" for a
size when every such cell has reported there (or ended before it) and "provisional" when at least COVER of them have
(drawn hollow on the frontier). The fits use the final budgets from FIT_MIN rollouts on, each budget weighing the same.
Seed 1: the driver flags the cells near a final budget's best and reruns them with seed 1 (h1, s1 per cell).

--state is the sweep driver's state file ({"pods": {tag: {state, borrow, runs}}, "flagged": {...}, "seed1": {run:
budget}}): which pod runs each cell, and the seed-1 runs planned.

The sweep's driver (drivers/ev_sweep.py) gives each run's estimated wall hours (info: progress is weighed by
GPU-hours), its validation schedule and TOL.

    python reports/ev_sweep_report.py --state driver_state.json --cache CACHE --html sweep.html [--no-sync]
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from drivers.ev_sweep import TOL, info, schedule
from plans import rl_scale_plan as P
from reports.curves import best, done, mirror, write_page

NEAR, COVER, FIT_MIN = 1.5, 0.0, 16384


def read(root, name, prompts):
    """A run's validations as [rollouts, pass@1 %, training TFLOPs]."""
    b = best(root, name)
    if not b:
        return []
    tf = dict(map(tuple, b.get("tflops", [])))
    return [[k * P.MINIBATCHES * P.N * prompts, round(100 * v, 2), round(tf.get(k, 0), 1)] for k, v in b["history"]]


def ended(root, name):
    f = os.path.join(root, name, "COMPLETE.json")
    return json.load(open(f)).get("reason", "max_steps") if os.path.exists(f) else None


def fit(xs, ys):
    """log10 y = a + b log10 x by least squares: b, a, the rms of the log10 residuals, the 90% half-width of b (None with
    under 3 points)."""
    if len(xs) < 3:
        return None
    lx, ly = [math.log10(x) for x in xs], [math.log10(y) for y in ys]
    n = len(lx)
    mx, my = sum(lx) / n, sum(ly) / n
    sxx = sum((x - mx) ** 2 for x in lx)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(lx, ly)) / sxx
    a = my - b * mx
    res = [y - (a + b * x) for x, y in zip(lx, ly)]
    rms = math.sqrt(sum(r * r for r in res) / n)
    se = math.sqrt(sum(r * r for r in res) / max(1, n - 2) / sxx)
    return {"b": round(b, 3), "a": round(a, 4), "rms": round(rms, 3), "ci": round(1.86 * se, 3), "n": n}


def gmean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v))


def budget_rows(cells):
    """Per target budget (EV_AT): cov [cells reported, cells taking part] and, once enough have reported, whether it is
    final, the best cell [B, lr, score], the near-optimal cells, their median TFLOPs, the geometric means of their batch B,
    rate lr and B/lr^2 (r), the updates U = budget / B, and the best cell's own B1, lr1, r1."""
    rows = []
    for t in P.EV_AT:
        part, rep, sc = 0, 0, []
        for c in cells:
            v = min(c["sched"], key=lambda v: abs(math.log2(v / t)))
            if abs(math.log2(v / t)) > TOL:
                continue
            part += 1
            pt = next((q for q in c["h"] if q[0] == v), None)
            if pt:
                rep += 1
                sc.append((pt[1], c, pt[2]))
            elif c["state"] in ("done", "collapsed") and (c["h"][-1][0] if c["h"] else 0) < v:
                rep += 1
        if not sc or rep < COVER * part:
            rows.append({"t": t, "cov": [rep, part]})
            continue
        top = max(sc, key=lambda x: x[0])
        near = [x for x in sc if x[0] >= top[0] - NEAR]
        Bg, lrg = gmean([x[1]["B"] for x in near]), gmean([x[1]["lr"] for x in near])
        rows.append({"t": t, "cov": [rep, part], "final": rep == part, "best": [top[1]["B"], top[1]["lr"], top[0]],
                     "tf": round(sorted(x[2] for x in near)[len(near) // 2], 1), "near": [[x[1]["B"], x[1]["lr"]] for x in near],
                     "B": round(Bg, 1), "lr": lrg, "U": round(t / Bg, 1), "r": round(gmean([x[1]["B"] / x[1]["lr"] ** 2 for x in near]), 0),
                     "B1": top[1]["B"], "lr1": top[1]["lr"], "r1": round(top[1]["B"] / top[1]["lr"] ** 2, 0)})
    return rows


def collect(root, state):
    """The page's data from the mirror dir root (runs/chess_rlb_b1full/rls) and the driver's state."""
    pod = {n: (t, pd["state"], pd["borrow"]) for t, pd in state["pods"].items() if pd["state"] in ("running", "queued") for n in pd["runs"]}
    sizes, hours, hours_done = {}, 0.0, 0.0
    for size in P.EV_LRS:
        cells = []
        for p in P.EV_PROMPTS:
            for lr in P.EV_LRS[size]:
                n0, job, b = P.ev_name(size, p, lr, 0), P.ev_job(size, p, lr, 0), P.ev_budget(p)
                h, end = read(root, n0, p), ended(root, n0)
                last = h[-1][0] if h else 0
                gh = info(job)["h"] * job["share"]
                hours, hours_done = hours + gh, hours_done + gh * min(1, last / b)
                n1 = n0.replace("_s0_ev", "_s1_ev")
                running = n0 in pod and pod[n0][1] == "running" and last > 0
                cells.append({"p": p, "B": 16 * p, "lr": lr, "budget": b, "sched": schedule(job), "h": h,
                              "state": "done" if end == "max_steps" else "collapsed" if end else "running" if running else "queued",
                              "pod": pod.get(n0, ("", "", False))[0], "h1": read(root, n1, p), "s1": state["seed1"].get(n1, 0)})
        rows = budget_rows(cells)
        use = [r for r in rows if r.get("final") and r["t"] >= FIT_MIN]
        fits = {}
        for xk in ("t", "tf"):
            for yk in ("B", "lr", "U", "r", "B1", "lr1", "r1"):
                f = fit([r[xk] for r in use], [r[yk] for r in use])
                if f:
                    f["prov"] = any(not r["final"] for r in use)
                fits[f"{yk}@{xk}"] = f
        b0 = sorted(c["h"][0][1] for c in cells if c["h"] and c["h"][0][0] == 0)
        sizes[size] = {"base": b0[len(b0) // 2] if b0 else None, "lrs": list(P.EV_LRS[size]), "prompts": list(P.EV_PROMPTS),
                       "cells": [{k: v for k, v in c.items() if k != "sched"} for c in cells], "rows": rows, "fits": fits}
    live = [(t, pd) for t, pd in state["pods"].items() if pd["state"] in ("running", "queued")]
    return {"built": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "sizes": sizes, "progress": round(100 * hours_done / hours, 1),
            "near": NEAR, "cover": COVER, "fit_min": FIT_MIN,
            "seed1": {"flagged": len(state["flagged"]), "planned": len(state["seed1"]), "complete": sum(done(root, n) for n in state["seed1"])},
            "pods": [{"tag": t, "state": pd["state"], "pool": "borrowed" if pd["borrow"] else "dedicated", "runs": len(pd["runs"])} for t, pd in live],
            "at": list(P.EV_AT)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True, help="the sweep driver's state file")
    ap.add_argument("--cache", required=True, help="the local mirror of S3 runs/")
    ap.add_argument("--html", required=True)
    ap.add_argument("--no-sync", action="store_true", help="build from the mirror as it is")
    a = ap.parse_args(argv)
    root = mirror(a.cache, P.DATA, "rls", ["*_ev"], sync=not a.no_sync)
    data = collect(root, json.load(open(a.state)))
    write_page("ev_sweep_report.html", a.html, data)
    cells = [c for s in data["sizes"].values() for c in s["cells"]]
    print(f"built {data['built']}: {data['progress']}% of seed-0 GPU-hours, {sum(c['state'] == 'done' for c in cells)}/{len(cells)} done")


if __name__ == "__main__":
    main()
