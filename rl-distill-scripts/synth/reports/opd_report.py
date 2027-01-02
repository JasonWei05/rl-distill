"""A band's RL vs on-policy distillation page: each size's RL frontier against training TFLOPs (the band's 5B ladder;
ladder_report.py) and the band's distillation runs (fastrl --teacher into a smaller size's 5B base), placed at the
teacher's RL TFLOPs + the distillation's (total), at the distillation's alone, or at the teacher's RL TFLOPs alone (the
distillation free; a teacher before RL is then at zero compute, drawn in a column left of an axis break with each
size's score before RL, `rl[<size>_base]`). Scores are validation pass@1 smoothed over three validations, as on the
ladder page.

b1 (plans/opd_plan.py): teachers are opd_plan's TEACHERS and EARLY_TEACHERS for the 50m and 100m and the list --teachers
for the 200m ([[run | "BASE", rollouts, RL TFLOPs, smoothed pass@1]]); runs go to 250 steps unless --continued (the
500-step continuation's ledger: {"continue": [run names], "fresh": [run names]}) lists them, and opd_plan's four EXT
runs to 2,000; the 20m RL counts its two ladder rates only. b2 / b3 / b4 (500 steps): --teachers is the wave picker's
table, {size: [[run | "BASE", rollouts, RL TFLOPs, smoothed pass@1, final]]}.

    python reports/opd_report.py b3 --teachers teachers.json --cache CACHE --html opd_b3.html [--no-sync]
    python reports/opd_report.py b1 --rnd --ladder rnd_ladder.json [--rerun LEDGER ...] --cache CACHE --html rnd_opd_b1.html [--no-sync]
    python reports/opd_report.py b1 --t5 --ladder t5_ladder.json --cache CACHE --html t5_opd_b1.html [--no-sync]

--rnd: the band's rounded-law comparison instead (drivers/rnd_ladder.py's ladder, whose ledger --ladder is, and
drivers/rnd_opd.py's distillations: the exact reverse KL at 4x the rate, 128 prompts a step and, from the cheap
teachers, a smaller batch as well (rnd_opd.mbs, at rnd_opd.rate; runs named _rkl<rate>x_mb<prompts>), 500-step stages to 2,000).
The teachers are pick_teachers.py's picks from the mirror as it is; a pair is shown by its latest stage's run, whose
record holds the earlier stages'. --rerun LEDGER ... (drivers/rnd_ladder.py --rerun's): every rerun in its first run's
place, as on the ladder page and in rnd_opd.py --rerun: the frontiers and the picks are the ladder's with reruns, the
distillations from a first run that was run again are left out, and the redo's pairs (opd_rndkp<band>_...,
opd_rndfklkp<band>_...) are shown.

--t5 --matched: the 500-token start-matched comparison (drivers/t5_ladder.py --matched's ledger; rnd_opd.py --t5
--matched's distillations, opd_t5m<band>_...): the 20m, 50m and 100m from the 10m's forward-KL students, the 10m its
500-token ladder's (its runs are read from the mirror by their name).

--t5: the band's 500-token comparison (drivers/t5_ladder.py's ladder, whose ledger --ladder is, and drivers/rnd_opd.py
--t5's distillations, opd_t5<band>_...): the 10m, 20m, 50m and 100m; the 20m, 50m and 100m teach every smaller size;
the same recipe and stages, the smaller batch rnd_opd.T5_SMALL_MB's. Its page also holds `within`: the comparison inside
each student's own RL compute (within(), at the multiples `margins` of it).
"""
import argparse
import collections
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from drivers.pick_teachers import picks
from drivers.rnd_opd import LR, STUDENTS as RND_STUDENTS, T5, T5K, T5M, T5P, T5P_STUDENTS, T5W, T5_SIZES, T5_STUDENTS, data_of, mbs, rate
from plans.opd_plan import EARLY_TEACHERS, EXT, EXT_STEPS, TEACHERS, opd_name
from plans.rl_scale_plan import N, RND_FIRST, RND_KP, RND_LOW, RND_TOP, T5_FIRST, T5_LRS, T5_TOP, rnd_in_range, with_reruns
from reports.curves import SIZES, best, distilled, frontier, mirror, seeded, smoothed, teacher_cell, write_page

B1_RATES = {"20m": {"8e-05", "0.000113"}}  # the 20m-5B grid has five rates: its RL frontier counts the ladder's two
STUDENTS = {"50m": 1, "100m": 2, "200m": 3}  # students per teacher size (every smaller size), each at mb 32 and 128
RATING = {"b2": "1200–1600", "b3": "1600–2000", "b4": "2000–2400"}
# a teacher in a distillation run's name: its RL cell and rollouts, or the base
CELL = r"(?:(?P<cell>b(?P<p>\d+)x4(?:n(?P<n>\d+))?_lr(?P<lr>[0-9.e-]+)(?:s\d+)?)_r(?P<r>\d+)|base)"  # s<seed>: a seed other than 0


def rl_prefix(band, size):
    """What the band's 5B ladder run names of a size start with."""
    return f"{size}_5B_noinj" if band == "b1" else f"{size}_5B_{band.upper()}"


def rnd_prefix(band, size):
    """What the band's rounded-law ladder run names of a size start with."""
    return f"{size}_rnd_{band.upper()}"


def t5_prefix(band, size):
    """What the band's 500-token ladder run names of a size start with."""
    return f"{size}_t5_{band.upper()}"


def rl_frontiers(band, rls, prefix=rl_prefix, runs=None, seeds=None):
    """size -> frontier, size_grid, size_from (curves.frontier, a run counting once it has taken 16 updates). The
    rounded-law ladders keep to the sizes' equal ladders (rl_scale_plan.RND_TOP: not the 200m's runs at 4,096); the
    500-token ladders' sizes are rnd_opd.T5_SIZES. runs: {size: its run names} instead of the prefix's runs, for the
    sizes it holds (a ladder with reruns). seeds: the frontier of each cell's mean over these seeds (curves.frontier)."""
    out = {}
    for size in T5_SIZES if prefix in (t5_prefix, t5m_prefix, t5w_prefix, t5k_prefix) else SIZES:
        rates = B1_RATES.get(size) if band == "b1" and prefix is rl_prefix else None
        top = None if prefix in (rl_prefix, t5_prefix, t5m_prefix, t5w_prefix, t5k_prefix) else N * RND_TOP[size]
        out[size], out[size + "_grid"], out[size + "_from"] = frontier(rls, prefix(band, size), rates, from_step=4, top=top,
                                                                      names=(runs or {}).get(size), seeds=seeds)
        out[size + "_base"] = base_score(rls, prefix(band, size), (runs or {}).get(size))
    return out


def base_score(rls, prefix, names=None):
    """The pass@1 % before RL of the size whose runs are rls/<prefix>_b...: the mean of their validations at step 0
    (pick_teachers.picks' BASE; names: these run dirs instead of the prefix's); None before any. The page's point at
    zero compute."""
    names = [os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(rls, f"{prefix}_b*x4_n*_lr*", "best.json"))] if names is None else names
    first = [b["history"][0] for b in (best(rls, name) for name in names) if b and b["history"]]
    scores = [100 * v for step, v in first if step == 0]
    return round(sum(scores) / len(scores), 1) if scores else None


def teacher_point(band, rls, t, cell, rollouts, prefix=rl_prefix):
    """(TFLOPs, smoothed score) of an RL checkpoint the picker no longer lists: it was picked from a bin called final
    before every run had started, and a later-starting run then beat it. prefix(band, t): what the run's name starts
    with."""
    p, n, lr, seed = re.match(r"b(\d+)x4(?:n(\d+))?_lr([0-9.e-]+?)(?:s(\d+))?$", cell).groups()
    b = best(rls, seeded(f"{prefix(band, t)}_b{p}x4_n{n or 16}_lr{lr}_lv", int(seed or 0)))
    step, tf = rollouts // (4 * int(p) * int(n or 16)), dict(map(tuple, b.get("tflops", [])))
    return round(tf[step], 1), round(dict(smoothed(b["history"]))[step], 1)


def teacher_table(teachers, tag=""):
    """(size + tag, cell, rollouts) -> (RL TFLOPs, smoothed score) of the picker's table {size: picks}."""
    return {(t + tag, teacher_cell(run), 0 if run == "BASE" else r): (tf, sc) for t, ps in teachers.items() for run, r, tf, sc, *_ in ps}


def opd_runs(opd, name, point, more):
    """Every run dir of `opd` with validations that the pattern `name` matches (its groups: t and s, the teacher's and the
    student's size; mb; CELL's): its teacher's point(match, cell, rollouts) = (RL TFLOPs, score), its smoothed curve
    [[step, distillation TFLOPs, pass@1]], and the fields more(match)."""
    runs = []
    for d in sorted(os.listdir(opd)) if os.path.isdir(opd) else []:
        m = name.match(d)
        if not m or not os.path.exists(os.path.join(opd, d, "best.json")):
            continue
        cell, r = m["cell"] or "base", int(m["r"] or 0)
        ttf, tsc = point(m, cell, r)
        runs.append({"name": d, "teacher": m["t"], "student": m["s"], "mb": int(m.groupdict().get("mb") or 128), "lr": LR[m["s"]],
                     "tB": int(m["p"]) * int(m["n"] or 16) if m["p"] else 0, "tlr": float(m["lr"]) if m["lr"] else 0, "tr": r, "ttf": ttf, "tscore": tsc,
                     **distilled(opd, d), **more(m)})
    return runs


def rndfkl_prefix(band, size):
    """What the band's start-matched ladder run names of a size start with: the 20m's are its rounded-law ladder's."""
    return rnd_prefix(band, size) if size == "20m" else f"{size}_rndfkl_{band.upper()}"


# The rounded-law page's wording that the start-matched comparison's page changes (index: --matched).
RND_TEXT = {
    "TITLE": ("Rounded-law RL vs distillation __BAND__", "Start-matched RL vs distillation __BAND__"),
    "MODELS": ("rounded-law models", "start-matched rounded-law models"),
    "START": ("", " <b>Start-matched:</b> the 50M, 100M and 200M start RL from students of the 20M (each fine-tuned base distilled into the "
              "20M's behaviour with the forward KL on 320,000 samples of the 20M, so every size starts at the 20M's score); the 20M's "
              "line is its rounded-law ladder."),
    "STUDENTS": ("their own fine-tuned bases", "the same start-matched bases (the 20M from its fine-tuned base)"),
}
# --t5's table inside the student's own RL compute: the compute a distillation may cost, as multiples of the most the
# student's RL runs spent (1.1 and 1.2: points just over it count too; user, 2026-12-21).
MARGINS = (1.0, 1.1, 1.2)


def spent(rls, names):
    """The most training TFLOPs any of these RL runs has spent (at a validation); 0.0 when none has validated."""
    tables = [b["tflops"] for b in (best(rls, name) for name in names) if b and b.get("tflops")]
    return max((tf for table in tables for _, tf in table), default=0.0)


def within(caps, rl, runs, sizes):
    """Distillation inside a student's own RL compute, per size of sizes: "cap", the most its RL runs spent
    (caps[size], TFLOPs); "rl", its frontier's best pass@1 (rl[size]: the frontier; None without one); "best", per margin
    of MARGINS the best distilled validation after step 0 of any of `runs` into the size whose total, the teacher's RL
    TFLOPs + the distillation's so far, is at most margin x cap: [margin, total TFLOPs, pass@1, run, step] (of equal
    scores the cheapest; None when there is none). A validation counts wherever its run went on to: a distillation
    may stop early to stay inside."""
    out = {}
    for size in sizes:
        pts = [(-v, r["ttf"] + tf, r["name"], step) for r in runs if r["student"] == size for step, tf, v in r["curve"] if step > 0]
        tops = [min((p for p in pts if p[1] <= m * caps[size]), default=None) for m in MARGINS]
        out[size] = {"cap": caps[size], "rl": rl[size][-1][1] if rl[size] else None,
                     "best": [top and [m, round(top[1], 1), -top[0], top[2], top[3]] for m, top in zip(MARGINS, tops)]}
    return out


# The 500-token comparison's teacher checkpoints whose distillations are not shown or counted (user, 2026-12-22): on B1
# the 100m's run at 128 rollouts an update and 8e-5 at its end, a degraded checkpoint (smoothed 83.3, below its start
# 88.2) that won the highest compute bin unopposed. (teacher size, rollouts an update, rate, rollouts.) The RL run stays.
T5_DROPPED = {"b1": {("100m", 128, 8e-05, 2097152)}}


def cell_of(run):
    """(rollouts per update, rate) of an RL run's name."""
    p, n, lr = re.search(r"_b(\d+)x4_n(\d+)_lr([0-9.e-]+)_", run).groups()
    return int(p) * int(n), float(lr)


def t5m_prefix(band, size):
    """What the band's 500-token start-matched ladder run names of a size start with: the 10m's are its 500-token ladder's."""
    return t5_prefix(band, size) if size == "10m" else f"{size}_t5m_{band.upper()}"


def t5w_prefix(band, size):
    """t5m_prefix for the weight-decay 0.1 students' ladder (<size>_t5w_<BAND>_...)."""
    return t5_prefix(band, size) if size == "10m" else f"{size}_t5w_{band.upper()}"


def t5k_prefix(band, size):
    """What the band's data-constrained 500-token ladder run names of a size start with."""
    return f"{size}_t5k_{band.upper()}"


T5K_START = (" <b>Data-constrained:</b> every RL run and every distillation here trains on the same 1,024 of the band's 1,048,576 "
             "training puzzles (drawn at random once per band), with the same bases, rates, batch sizes, rollout budgets and "
             "validation puzzles as the 500-token study: the 10M's 16.8M rollouts are 1,024 passes over those puzzles.")
T5_WD_START = (" <b>Start-matched:</b> the 20M, 50M and 100M start RL from students of the 10M (each fine-tuned base distilled into the "
               "10M's behaviour with the forward KL on 1,024,000 samples of the 10M, at pretraining's weight decay 0.1 so that the "
               "weights do not grow: chess/bases/fklt5wd_10m_&lt;size&gt;), so every size starts near the 10M's score; the 10M's "
               "line is its 500-token ladder.")


SEEDS_START = (" <b>Seeds:</b> every RL run at its size's smaller rate was run at __N__ seeds (the puzzle order and the sampling "
               "differ). An RL line here is the frontier of the mean over the seeds of each batch size's runs; a teacher is picked "
               "from those means and is the checkpoint of the middle-scoring seed at the picked step, distilled once (the "
               "distillation is not repeated per seed).")


ALL_SEEDS_START = (" <b>Seeds:</b> every RL run at its size's smaller rate was run at __N__ seeds (the puzzle order and the sampling "
                   "differ). An RL line here is the frontier of the mean over the seeds of each batch size's runs; a teacher is picked "
                   "from those means, and its checkpoint at the picked step of every one of the __N__ seeds is distilled into the "
                   "student: a distillation point is the mean over those __N__ students.")


# The 500-token page's wording (--t5; index: --matched, the start-matched comparison's page).
T5_TEXT = {
    "TITLE": ("500-token RL vs distillation __BAND__", "500-token start-matched RL vs distillation __BAND__"),
    "MODELS": ("500-token models", "start-matched 500-token models"),
    "START": ("", " <b>Start-matched:</b> the 20M, 50M and 100M start RL from students of the 10M (each fine-tuned base distilled into the "
              "10M's behaviour with the forward KL on 1,024,000 samples of the 10M, then rescaled by a factor of four along an exact "
              "symmetry of the network so that half-precision sampling stays in range: chess/bases/fklt5_10m_&lt;size&gt;), so every "
              "size starts near the 10M's score; the 10M's line is its 500-token ladder."),
    "STUDENTS": ("their own fine-tuned bases", "the same start-matched bases (the 10M from its fine-tuned base)"),
}
T5P_START = (" <b>Size-matched:</b> teacher and student have the same size. The student is the start-matched base of the 20M, 50M or "
             "100M (its fine-tuned base distilled down to the 10M's behaviour, weight decay 0.1) and its own RL is the start-matched "
             "ladder's; the teacher is the regular ladder's model of the same size, from its own fine-tuned base. Optimization is "
             "held fixed (one size) and only the starting point differs.")
# --rerun's paragraph of the setup (index: the page has reruns).
RERUN_TEXT = ("", "\n      <p><b>Reruns.</b> Some RL runs were run again with a sampler fix (see the ladder page: in the first runs a sampled "
              "token id 0, the padding id, ended the rollout outside the loss, and some runs learned to emit it and collapsed). Here "
              "each rerun takes its first run's place: the RL frontiers and the teacher picks are the ladder's with the reruns, "
              "distillations from a first run that was run again are left out, and the picks the reruns changed are distilled "
              "again with the same fix in the student's sampling (every sampled token is in the loss). Distillations from "
              "checkpoints that are still picked are the earlier ones.</p>")


def seed_averaged(latest, picked):
    """The pairs' latest stages with each picked pair (picked(run): its teacher is a seed-mean pick's middle seed) made
    the mean over the teacher's seeds: the pairs that differ from it only in the teacher's seed and are done are
    averaged with it, at the steps all of them validated (score and distillation TFLOPs; another seed's pair that went
    on to a later stage counts by its validations up to this pair's steps); "seeds": how many, "done":
    every one the page has is. The other seeds' own entries are dropped; a pair that is not picked stays as it is."""
    plain = lambda stem: re.sub(r"(_lr[0-9.e-]+)s\d+(_r\d+_to_)", r"\1\2", stem)
    groups = collections.defaultdict(list)
    for stem, r in latest.items():
        groups[plain(stem)].append(r)
    out = {}
    for stem, r in latest.items():
        if not picked(r):
            if not any(picked(x) for x in groups[plain(stem)]):
                out[stem] = r
            continue
        members = [r] + [x for x in groups[plain(stem)] if x is not r and x["done"] and x["target"] >= r["target"]]
        curves = [{st: (tf, v) for st, tf, v in x["curve"]} for x in members]
        steps = [st for st, _, _ in r["curve"] if all(st in c for c in curves)]
        curve = [[st, round(sum(c[st][0] for c in curves) / len(curves), 1), round(sum(c[st][1] for c in curves) / len(curves), 2)] for st in steps]
        out[stem] = {**r, "curve": curve, "s250": next((v for st, _, v in curve if st == 250), None), "seeds": len(members),
                     "done": all(x["done"] for x in groups[plain(stem)])}
    return out


def rnd_page(band, ladder, cache, sync, matched=False, reruns=(), t5=False, seeds=None, pretrain=False, all_seeds=False):
    """The page's data for a band's rounded-law comparison; matched: its start-matched one (ladder: rnd_ladder.py
    --matched's ledger; the runs of rnd_opd.py --matched). reruns: rnd_ladder.py --rerun's ledgers, each rerun in its
    first run's place (the ladder page's and rnd_opd.py --rerun's way): the redo's pairs (the reruns' word in their
    names) are from the ladder with reruns, the earlier pairs from the first runs, and of those the ones whose teacher
    run was run again are left out. t5: the 500-token comparison (ladder: t5_ladder.py's ledger; the runs of rnd_opd.py
    --t5). seeds (with t5; rnd_opd.py --seeds): the three-seed comparison: the RL frontiers are those of the mean over
    these seeds of each smaller-rate cell, the teachers the middle seeds' checkpoints picked from the means
    (pick_teachers.picks), and only the distillations from those picks are shown (a teacher's point is its cell's mean).
    all_seeds (with seeds; rnd_opd.py --all-seeds): a pick's distillation is the mean over its teacher's seeds
    (seed_averaged): the same step of the same cell of every seed, each distilled into the student.
    pretrain (with t5 and seeds on the regular ladder; rnd_opd.py --pretrain): the size-matched comparison: each
    start-matched 20m / 50m / 100m student's own RL (the weight-decay 0.1 ladder's runs, in the same data dir) against
    the same student distilled from the regular ladder's teacher of its own size."""
    kind, prefix = ((T5M, t5m_prefix) if matched else (T5, t5_prefix)) if t5 else ("rndfkl", rndfkl_prefix) if matched else ("rnd", rnd_prefix)
    if t5 and matched and ladder.get("word") == T5W:
        kind, prefix = T5W, t5w_prefix
    if t5 and not matched and ladder.get("word") == T5K:
        kind, prefix = T5K, t5k_prefix
    own = prefix  # what the students' own RL runs start with
    if pretrain:
        kind, own = T5P, t5w_prefix
    data, students, first = data_of(kind, band), T5P_STUDENTS if pretrain else T5_STUDENTS if t5 else RND_STUDENTS, T5_FIRST if t5 else RND_FIRST
    in_range = (lambda size, b: b <= T5_TOP[size]) if t5 else rnd_in_range
    kinds = (kind, RND_KP[kind]) if reruns else (kind,)
    ladder = with_reruns(ladder, reruns) if reruns else ladder
    opd = mirror(cache, data, "opd", [f"opd_{k}{band}_*" for k in kinds], sync=sync)
    anchor = [] if not matched else [f"10m_t5_{band.upper()}_*"] if t5 else [f"20m_rnd_{band.upper()}_*"]  # the start-matched page's own-base size
    rls = mirror(cache, data, "rls", [f"*_{k}_{band.upper()}_*" for k in ((T5, T5W) if pretrain else kinds)] + anchor, sync=sync)
    planned = [row for pod in ladder["pods"] if pod["band"] == band for row in pod["rows"] if in_range(row["size"], row["B"])]
    if seeds:
        planned = [row for row in planned if row["lr"] == min(T5_LRS[row["size"]])]
    teachers = {t: picks([r["run"] for r in planned if r["size"] == t], rls, first[t], RND_LOW, seeds) for t in students}
    teach = teacher_table(teachers)
    now = {(r["size"], teacher_cell(r["run"])): r["run"] for r in planned}  # a cell's run: its rerun where there is one
    again = {cell for cell, run in now.items() if f"_{kinds[-1]}_" in run} if reruns else set()

    def point(m, cell, r):
        """The teacher's (RL TFLOPs, score): a redo's pair's is its cell's run now, an earlier pair's the first run."""
        if reruns and m["kind"] == kinds[-1]:
            return teach.get((m["t"], cell, r)) or teacher_point(band, rls, m["t"], cell, r, lambda b, t: now[(t, cell)].split("_b", 1)[0])
        if (m["t"], cell) in again:
            return teacher_point(band, rls, m["t"], cell, r, prefix)  # left out below; the table's entry of the cell is the rerun's
        return teach.get((m["t"], cell, r)) or teacher_point(band, rls, m["t"], cell, r, prefix)

    name = re.compile(rf"opd_(?P<kind>{'|'.join(kinds)}){band}_(?P<t>\d+m)_{CELL}_to_(?P<s>\d+m)_rkl(?P<x>[\d.]+)x(?:_mb(?P<mb>\d+))?_s(?P<steps>\d+)$")
    runs = opd_runs(opd, name, point, lambda m: {"target": int(m["steps"]), "lr": float(m["x"]) * LR[m["s"]],
                                                 **({"again": m["kind"] == kinds[-1], "cell": m["cell"]} if reruns else {})})
    runs = [r for r in runs if r["lr"] == rate(r["student"], r["mb"]) * LR[r["student"]]]  # not the smaller batches' runs at an earlier rate
    runs = [r for r in runs if r.get("again", True) or (r["teacher"], r["cell"]) not in again]  # not from a first run that was run again
    picked = lambda r: (r["teacher"], name.match(r["name"])["cell"] or "base", r["tr"]) in teach  # from a seed mean's pick: its middle seed
    if seeds and not all_seeds:
        runs = [r for r in runs if picked(r)]
    latest = {}  # a pair's latest stage: its record holds the earlier stages' validations
    for r in runs:
        stem = r["name"].rsplit("_s", 1)[0]
        if stem not in latest or r["target"] > latest[stem]["target"]:
            latest[stem] = r
    if seeds and all_seeds:
        latest = {stem: r for stem, r in seed_averaged(latest, picked).items() if picked(r)}
    sizes = {r["size"] for r in planned}
    dropped = T5_DROPPED.get(band, ()) if kind == T5 else ()  # teacher checkpoints left off the page, with their distillations
    latest = {k: r for k, r in latest.items() if (r["teacher"], r["tB"], r["tlr"], r["tr"]) not in dropped}
    teachers = {t: [p for p in ps if p[0] == "BASE" or (t, *cell_of(p[0]), p[1]) not in dropped] for t, ps in teachers.items()}
    page = {"built": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
            "rl": rl_frontiers(band, rls, own, {s: [r["run"] for r in planned if r["size"] == s] for s in sizes} if reruns else None, seeds),
            "runs": [{k: v for k, v in r.items() if k != "cell"} for r in latest.values()],
            "planned": sum(len(mbs(t, run, s, kind)) for t, ps in teachers.items() for run, *_, final in ps if final for s in students[t])}
    if t5:
        taught = [s for s in T5_SIZES if any(s in ss for ss in students.values())]
        mine = lambda s: [os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(rls, f"{own(band, s)}_b*x4_n*_lr*", "best.json"))]
        page["margins"], page["within"] = list(MARGINS), within({s: spent(rls, mine(s)) for s in taught}, page["rl"], page["runs"], taught)
    return page


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("band", choices=["b1", "b2", "b3", "b4"])
    ap.add_argument("--rnd", action="store_true", help="the band's rounded-law comparison (b1, b2, b3); needs --ladder")
    ap.add_argument("--t5", action="store_true", help="the band's 500-token comparison (b1, b2, b3); needs --ladder")
    ap.add_argument("--ladder", help="--rnd: drivers/rnd_ladder.py's ledger; --t5: drivers/t5_ladder.py's")
    ap.add_argument("--matched", action="store_true", help="with --rnd: the start-matched comparison (--ladder: rnd_ladder.py --matched's ledger); "
                                                              "with --t5: the 500-token one (t5_ladder.py --matched's)")
    ap.add_argument("--rerun", nargs="*", default=[], help="with --rnd: drivers/rnd_ladder.py --rerun's ledgers: each rerun in its first run's place")
    ap.add_argument("--seeds", nargs="+", type=int, help="with --t5: the three-seed comparison (rnd_opd.py --seeds): seed-mean frontiers, "
                    "middle-seed teachers")
    ap.add_argument("--pretrain", action="store_true", help="with --t5 --seeds on the regular ladder: the size-matched comparison "
                    "(rnd_opd.py --pretrain): the start-matched students' own RL against distillation from the regular teacher of their size")
    ap.add_argument("--all-seeds", action="store_true", help="with --t5 --seeds: a pick's distillation is the mean over the students of "
                    "its teacher's seeds (rnd_opd.py --all-seeds)")
    ap.add_argument("--teachers", help="the picked teachers (b1: the 200m's list; a band: every size's)")
    ap.add_argument("--continued", help="b1: the 500-step continuation's run ledger")
    ap.add_argument("--cache", required=True, help="the local mirror of S3 runs/")
    ap.add_argument("--html", required=True)
    ap.add_argument("--no-sync", action="store_true", help="build from the mirror as it is")
    a = ap.parse_args(argv)
    if a.t5:
        ledger = json.load(open(a.ladder))
        page = rnd_page(a.band, ledger, a.cache, not a.no_sync, matched=a.matched, t5=True, seeds=a.seeds, pretrain=a.pretrain, all_seeds=a.all_seeds)
        text = {k: v[a.matched] for k, v in T5_TEXT.items()}  # before BAND: the title names the band
        if not a.matched and ledger.get("word") == T5K:
            text.update(START=T5K_START, TITLE="500-token data-constrained (1,024 puzzles) RL vs distillation __BAND__")
        if a.matched and ledger.get("word") == T5W:
            text.update(START=T5_WD_START, TITLE="500-token start-matched (weight decay 0.1) RL vs distillation __BAND__")
        if a.pretrain:
            text.update(START=T5P_START, TITLE="500-token size-matched RL vs distillation __BAND__")
        if a.seeds:
            text["START"] += (ALL_SEEDS_START if a.all_seeds else SEEDS_START).replace("__N__", str(len(a.seeds)))
        write_page("opd_report.html", a.html, page, "t5", **text, BAND=a.band.upper(), BANDL=a.band,
                   PUZZLES="1,024-puzzle" if ledger.get("word") == T5K else "1M-puzzle")
        print(f"built {page['built']}: {len(page['runs'])} distillation runs with validations, {sum(r['done'] for r in page['runs'])} done")
        return
    if a.rnd:
        page = rnd_page(a.band, json.load(open(a.ladder)), a.cache, not a.no_sync, a.matched, [json.load(open(p)) for p in a.rerun])
        text = {k: v[a.matched] for k, v in RND_TEXT.items()}  # before BAND: the title names the band
        write_page("opd_report.html", a.html, page, "rnd", **text, RERUN=RERUN_TEXT[bool(a.rerun)], BAND=a.band.upper(), BANDL=a.band, RATING="", PUZZLES="1M-puzzle")
        print(f"built {page['built']}: {len(page['runs'])} distillation runs with validations, {sum(r['done'] for r in page['runs'])} done")
        return
    data, picked = f"chess_rlb_{a.band}full", json.load(open(a.teachers)) if a.teachers else None
    opd = mirror(a.cache, data, "opd", ["*"], sync=not a.no_sync)
    rls = mirror(a.cache, data, "rls", ["*_5B_noinj*" if a.band == "b1" else f"*_5B_{a.band.upper()}_*"], sync=not a.no_sync)
    if a.band == "b1":
        teachers = {**{t: TEACHERS[t] + EARLY_TEACHERS[t] for t in TEACHERS}, "200m": picked or []}
        cont = json.load(open(a.continued)) if a.continued else {"continue": [], "fresh": []}
        steps = {**{r: 500 for k in ("continue", "fresh") for r in cont[k]},
                 **{opd_name(t, run, r, "20m", 128): EXT_STEPS for t, run, r in EXT}}
        target = lambda run: steps.get(run, 250)
    else:
        teachers, target = picked or {}, lambda run: 500
    name = re.compile(("opd_" if a.band == "b1" else f"opd_{a.band}_") + rf"(?P<t>\d+m)5B_{CELL}_to_(?P<s>\d+m)5B_mb(?P<mb>\d+)$")
    teach = teacher_table(teachers)
    point = lambda m, cell, r: teach.get((m["t"], cell, r)) or teacher_point(a.band, rls, m["t"], cell, r)
    page = {"built": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "rl": rl_frontiers(a.band, rls),
            "runs": opd_runs(opd, name, point, lambda m: {"target": target(m.string)}),
            "planned": sum(len(ps) * STUDENTS[t] * 2 for t, ps in teachers.items())}
    write_page("opd_report.html", a.html, page, "b1" if a.band == "b1" else "band", BAND=a.band.upper(), BANDL=a.band,
               RATING=RATING.get(a.band, ""))
    print(f"built {page['built']}: {len(page['runs'])} distillation runs with validations, {sum(r['done'] for r in page['runs'])} done")


if __name__ == "__main__":
    main()
