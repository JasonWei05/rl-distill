"""What the chess result pages share (rls_report, ladder_report, opd_report, matched_report, ablation_report,
ev_sweep_report): a run's validation record from a local mirror of S3 runs/, its smoothed curve, the compute frontier
of a set of RL runs, the weights of the fits, and filling a page template.

The mirror (a page's --cache) keeps S3's layout, <cache>/<data>/<kind>/<run>/{best.json, COMPLETE.json}: data is the RL
data dir (chess_rlb_b1full ...), kind is rls (RL runs) or opd (distillation runs). mirror() fills it from the study's S3
root (drivers/paths.py).
"""
import glob
import json
import os
import re
import subprocess

import numpy as np

from drivers.paths import S3

SIZES = ("20m", "50m", "100m", "200m")
RL_RUN = re.compile(r"_b(\d+)x4_n(\d+)_lr([0-9.e-]+)_(wu10|lv)$")  # an RL run dir: prompts per update, samples per prompt, rate, 10-update warmup or log validations


def mirror(cache, data, kind, runs, sync=True):
    """The mirror dir of S3 runs/<data>/<kind>; with sync, first fetches best.json and COMPLETE.json of the run dirs
    matching the globs in runs (a failed fetch leaves the mirror as it was)."""
    root = os.path.join(cache, data, kind)
    cmd = ["aws", "s3", "sync", "--only-show-errors", f"{S3}/runs/{data}/{kind}", root, "--exclude", "*"]
    for r in runs:
        cmd += ["--include", f"{r}/best.json", "--include", f"{r}/COMPLETE.json"]
    if sync and subprocess.run(cmd).returncode:
        print(f"sync of runs/{data}/{kind} failed: the page shows the mirror as it was")
    return root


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


def best(root, name):
    """The run's best.json as one record (merged), or None before its first validation."""
    f = os.path.join(root, name, "best.json")
    return merged(json.load(open(f))) if os.path.exists(f) else None


def done(root, name):
    return os.path.exists(os.path.join(root, name, "COMPLETE.json"))


def seeded(name, seed):
    """A cell's run dir at a seed: the ladder's run at seed 0, drivers/t5_seeds.py's name of it at another."""
    return name if seed == 0 else f"{name[:-3]}_s{seed}_lv"


def seed_mean(root, name, seeds):
    """The cell's record over its seeds' runs (seeded(name, seed)), None until every seed has validated: a best.json's
    history and tflops, each the mean over the seeds at the steps every seed has validated, and "middle": step -> the
    run dir of the seed whose smoothed score there is the median (of an even count, the upper of the two), the seed
    whose checkpoint stands for the cell at that step."""
    recs = [(seeded(name, seed), best(root, seeded(name, seed))) for seed in seeds]
    if not all(b and b["history"] for _, b in recs):
        return None
    steps = [st for st, _ in recs[0][1]["history"] if all(st in dict(map(tuple, b["history"])) for _, b in recs)]
    hs = [[[st, dict(map(tuple, b["history"]))[st]] for st in steps] for _, b in recs]
    tfs = [dict(map(tuple, b.get("tflops", []))) for _, b in recs]
    sm = [dict(smoothed(h)) for h in hs]
    return {"history": [[st, sum(h[i][1] for h in hs) / len(hs)] for i, st in enumerate(steps)],
            "tflops": [[st, sum(tf[st] for tf in tfs) / len(tfs)] for st in steps if all(st in tf for tf in tfs)],
            "middle": {st: sorted((s[st], run) for s, (run, _) in zip(sm, recs))[len(recs) // 2][1] for st in steps}}


def smoothed(history):
    """[(step, pass@1 %)] of a best.json history, each validation averaged with the one before and the one after."""
    s = [100 * v for _, v in history]
    return [(st, sum(s[max(0, i - 1):i + 2]) / len(s[max(0, i - 1):i + 2])) for i, (st, _) in enumerate(history)]


def octave(n):
    """Fit weights of the budgets n that weigh every doubling of rollouts the same: 1 / the budgets in its doubling."""
    o = np.floor(np.log2(n))
    return 1 / np.array([np.sum(o == k) for k in o])


def frontier(root, prefix, rates=None, from_step=0, top=None, names=None, seeds=None):
    """The RL runs root/<prefix>_b<prompts>x4_n<samples>_lr<rate>_<wu10|lv> against training TFLOPs (rates: only these rates, as
    the run names spell them; top: only the batches of at most this many rollouts per update; names: these run dirs of
    root instead of the prefix's, e.g. a ladder with reruns in their first runs' places; seeds: each run is its cell's
    mean over these seeds, seed_mean, and counts once every seed has validated), from their smoothed
    validations after step 0 and from step from_step on:
    (frontier, grid, start). frontier: [[TFLOPs, best pass@1 so far, rollouts per update, rate]], one point per new best;
    grid: [[TFLOPs, best pass@1 using at most that compute]] at every quarter-doubling of TFLOPs that holds a validation
    (it never dips: a window holding only a size's longest runs, one of them crashed, would otherwise show a fall);
    start: the least TFLOPs at which a run has reached 16k rollouts (where the fits start), 0 if none has."""
    pts, early = [], []
    files = glob.glob(os.path.join(root, f"{prefix}_b*x4_n*_lr*", "best.json")) if names is None else [
        f for f in (os.path.join(root, name, "best.json") for name in names) if os.path.exists(f)]
    for f in files:
        m = RL_RUN.search(os.path.basename(os.path.dirname(f)))
        if not m or (rates and m.group(3) not in rates) or (top and int(m.group(1)) * int(m.group(2)) > top):
            continue
        B, b = int(m.group(1)) * int(m.group(2)), merged(json.load(open(f)))
        if seeds:
            b = seed_mean(root, os.path.basename(os.path.dirname(f)), seeds)
            if not b:
                continue
        tf = dict(map(tuple, b.get("tflops", [])))
        pts += [(tf[s], v, B, float(m.group(3))) for s, v in smoothed(b["history"]) if s in tf and s > 0 and s >= from_step]
        early += [tf[s] for s, _ in smoothed(b["history"]) if s in tf and s * 4 * B >= 2 ** 14]
    pts.sort()
    front, top = [], -1.0
    for t, v, B, lr in pts:
        if v > top + 1e-9:
            top = v
            front.append([round(t, 1), round(v, 2), B, lr])
    grid, L = [], 1e3
    while pts and L / 2 ** 0.25 < pts[-1][0]:
        w = [v for t, v, _, _ in pts if t <= L]
        if w and any(L / 2 ** 0.25 < t <= L for t, _, _, _ in pts):
            grid.append([round(L, 1), round(max(w), 2)])
        L *= 2 ** 0.25
    return front, grid, round(min(early), 1) if early else 0


def distilled(root, name):
    """A distillation run's smoothed curve [[step, distillation TFLOPs, pass@1 %]], whether it is done, and its score at
    step 250 (None before it)."""
    b = best(root, name)
    tf = dict(map(tuple, b.get("tflops", [])))
    curve = [[st, round(tf.get(st, 0.0), 1), round(v, 2)] for st, v in smoothed(b["history"])]
    return {"curve": curve, "done": done(root, name), "s250": next((v for st, _, v in curve if st == 250), None)}


def teacher_cell(run):
    """A teacher RL run's cell as distillation run names spell it: <...>_b4x4_n16_lr8e-05_lv -> b4x4_lr8e-05, a group of
    8 or 4 samples named (<...>_b1x4_n8_lr4e-05_lv -> b1x4n8_lr4e-05), a seed other than 0 named
    (<...>_b4x4_n16_lr8e-05_s2_lv -> b4x4_lr8e-05s2); BASE -> base."""
    if run == "BASE":
        return "base"
    b, n, lr, seed = re.search(r"_(b\d+)x4_n(\d+)_lr([0-9.e-]+)(?:_s(\d+))?_lv$", run).groups()
    return f"{b}x4{'' if n == '16' else 'n' + n}_lr{lr}{'s' + seed if seed else ''}"


def page_data(page):
    """The data embedded in a page write_page wrote."""
    html = open(page).read()
    return json.JSONDecoder().raw_decode(html, html.index("const D = ") + len("const D = "))[0]


def write_page(template, out, data, variant=None, **names):
    """Fill a template next to this file and write it to out (whole: a reader never sees a partial page). Lines between
    `%% if a b` and the next `%% if` / `%% end` are kept only for variant a or b; __KEY__ becomes names[KEY]; __DATA__
    becomes data as JSON."""
    keep, lines = True, []
    for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), template)).read().split("\n"):
        if line.startswith("%% "):
            keep = line == "%% end" or variant in line.split()[2:]
        elif keep:
            lines.append(line)
    page = "\n".join(lines)
    for k, v in names.items():
        page = page.replace(f"__{k}__", v)
    with open(out + ".tmp", "w") as f:
        f.write(page.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")))
    os.replace(out + ".tmp", out)
