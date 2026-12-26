"""A chess RL ladder's page: the model sizes pretrained on 5B tokens on one puzzle band's RL data (chess_rlb_<band>full),
2 rates x 8 batch sizes each.

b1 is the 5B ladder (rl_scale_plan.five_b_plans: the 50m / 100m / 200m to 2M rollouts, with the 20m-5B grid's runs at
REF_LRS as the 20m and the 1B ladder's frontiers, read from the page rls_report.py wrote, for comparison); b2 / b3 / b4
are the band ladders (rl_scale_plan.band_plans: 20m ... 200m to the standard budgets, with the same size's B1 frontier,
read from this script's b1 page, for comparison).

Per run (the launch ledger --runs: {"launched", "code", "runs": [{tag, run, size, B, lr, budget, borrow}]}): its
validation curve (S3 best.json, previous records merged, smoothed over 3 validations) and its state; with --supervisors
also its supervisor's state (supervisor.out, STOP), its pod's phase (kubectl) and the problems in its pod logs.
Per size: the frontier (the best smoothed score at each budget over the runs that have taken 16+ updates there, a run's
value being its latest validation within a quarter-doubling below the budget), per rate the best batch at each budget
(the argmax over the batch sizes; the peak of a parabola in log2 B through it and its two neighbours when it is
interior), and the compute-performance fits of the frontier (fit_all).
Prints the run counts per state and the runs with problems.

A fit that does not converge, or whose start lies outside its bounds, is recorded as not ok and the page is built
(fit_all). Any other error stops the build: a best.json or a pod log that cannot be read is not skipped.

    python reports/ladder_report.py b2 --runs runs_b2.json --cache CACHE --html b2.html \
        [--compare b1.html] [--supervisors DIR] [--no-sync]
    python reports/ladder_report.py b1 --rnd --runs rnd_ladder.json --cache CACHE --html rnd_b1.html [--supervisors DIR]

--rnd: the band's rounded-law ladder instead (rl_scale_plan.rnd_plans, launched by drivers/rnd_ladder.py, whose ledger
--runs then is): the rounded-law bases on the 2^20-puzzle band chess_rlm_<band>, the strict format reward; a band page
without the B1 comparison.

    python reports/ladder_report.py b1 --t5 --runs t5_ladder.json --cache CACHE --html t5_b1.html [--supervisors DIR]

--t5: the band's 500-token ladder (rl_scale_plan.t5_runs, launched by drivers/t5_ladder.py, whose ledger --runs then
is): the 10m, 20m, 50m and 100m on chess_rl5_<band>, ten batch sizes a size up to 16,384 rollouts per update; the
rounded-law page's layout.
"""
import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import time
import warnings

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from plans.rl_scale_plan import RND_KP, T5_LRS, T5_TOP, rnd_in_range, with_reruns
from reports.curves import SIZES, best, done, mirror, octave, page_data, smoothed, write_page

F_AT = [2 ** k * q // 4 for k in range(12, 24) for q in (4, 5, 6, 7)] + [2 ** 24]  # the frontier's budgets
REF_LRS = (8e-5, 1.13e-4)  # the 20m-5B's two rates on the b1 page (its anchor and one sqrt-2 step up), as every size has two
FIT_FROM = 2 ** 14


def curve(root, name, B):
    """A run's validations as [rollouts, pass@1 %, smoothed pass@1 %]."""
    b = best(root, name)
    if not b:
        return []
    return [[st * 4 * B, round(100 * v, 2), round(s, 2)] for (st, v), (_, s) in zip(b["history"], smoothed(b["history"]))]


def sup_state(sup, tag):
    """The latest supervisor run dir of a pod tag under sup: its last status and job id, the submissions so far, whether it
    was stopped, and the last 3 problem lines of its pod logs."""
    ds = sorted(glob.glob(os.path.join(sup, f"{tag}-" + "[0-9]" * 8))) if sup else []  # <tag>-<UTC date>, as launch_synth_st.sh names it
    if not ds:
        return {"state": "none", "job": None, "attempts": 0, "stop": False, "problems": []}
    d = ds[-1]
    lines = open(os.path.join(d, "supervisor.out")).read().splitlines() if os.path.exists(os.path.join(d, "supervisor.out")) else []
    st = next((re.search(r"status=([A-Z_]+)", l).group(1) for l in reversed(lines) if "status=" in l), "SUBMITTING")
    job = next((re.search(r"job_id=(job_[a-z0-9]+)", l).group(1) for l in reversed(lines) if "job_id=" in l), None)
    probs = []
    for f in glob.glob(os.path.join(d, "pod-logs", "*")):
        for l in open(f, errors="replace").read()[-400000:].splitlines():
            if re.search(r"JOB_FAILED|JOB_RETRY|SYNC_FAILED|Traceback|CUDA out of memory", l) and "UserWarning" not in l:
                probs.append(l.strip()[:200])
    return {"state": st, "job": job, "attempts": len([l for l in lines if " submitted" in l]),
            "stop": os.path.exists(os.path.join(d, "STOP")), "problems": probs[-3:]}


def pods(tags):
    """tag -> pod phase, from kubectl (pods are named <tag>-<user>-...)."""
    out = subprocess.run(["kubectl", "get", "pods", "-n", "train", "--no-headers"], capture_output=True, text=True,
                         env={k: v for k, v in os.environ.items() if k != "AWS_PROFILE"}).stdout
    rows = [l.split() for l in out.splitlines() if l.split()]
    return {t: f[2] for f in rows for t in tags if f[0].startswith(t + "-")}


def value_at(c, x, B):
    """A run's smoothed score at budget x: its latest validation in (x / 1.25, x], once it has taken 16 updates."""
    if x < 16 * B:
        return None
    v = [s for r, _, s in c if x / 1.25 < r <= x]
    return v[-1] if v else None


def best_batch(cells):
    """cells: {B: score}. The argmax batch and, when interior, the peak of the parabola in log2 B through it and its
    neighbours (bounded to them)."""
    bs = sorted(cells)
    i = max(range(len(bs)), key=lambda j: cells[bs[j]])
    if 0 < i < len(bs) - 1 and len(bs) >= 3:
        (a, fa), (b, fb), (c, fc) = [(math.log2(bs[j]), cells[bs[j]]) for j in (i - 1, i, i + 1)]
        den = (b - a) * (fb - fc) - (b - c) * (fb - fa)
        v = b - 0.5 * ((b - a) ** 2 * (fb - fc) - (b - c) ** 2 * (fb - fa)) / den if den else b
        return bs[i], 2 ** min(max(v, a), c), True
    return bs[i], bs[i], False


def forms(s0):
    """The six compute-performance forms, name: (f(lx, *p), p0(lx, y), bounds(lx, y), asymptote(p)); lx = log10 rollouts,
    y = pass@1 %, s0 the score before RL."""
    return {
        "pow": (lambda lx, k, a: 100 - k * 10 ** (-a * lx), lambda lx, y: [100.0, 0.1], lambda lx, y: ([0, 0.0], [1e6, 3]), lambda k: 100.0),
        "pow_floor": (lambda lx, e, k, a: 100 - e - k * 10 ** (-a * lx), lambda lx, y: [2.0, 100.0, 0.2],
                      lambda lx, y: ([0, 0, 0.0], [100 - y.max(), 1e6, 3]), lambda k: 100 - k[0]),
        "sig_s0": (lambda lx, top, b, mid: s0 + (top - s0) / (1 + 10 ** (b * (mid - lx))),
                   lambda lx, y: [min(99.9, y.max() + 5), 0.5, lx.min() + 0.5],
                   lambda lx, y: ([y.max(), 0.01, lx.min() - 4], [100, 5, lx.max() + 8]), lambda k: k[0]),
        "sig_free": (lambda lx, a0, top, b, mid: a0 + (top - a0) / (1 + 10 ** (b * (mid - lx))),
                     lambda lx, y: [min(s0, y.min() - 1), min(99.9, y.max() + 3), 0.5, lx.min() + 0.5],
                     lambda lx, y: ([0, y.max(), 0.01, lx.min() - 4], [y.min(), 100, 5, lx.max() + 8]), lambda k: k[1]),
        "logit": (lambda lx, a, b: 100 / (1 + np.exp(-(a + b * lx))), lambda lx, y: [0.0, 0.5],
                  lambda lx, y: ([-np.inf, -np.inf], [np.inf, np.inf]), lambda k: 100.0),
        "loglin": (lambda lx, a, b: a + b * lx, lambda lx, y: [y[0], 5.0], lambda lx, y: ([-np.inf, -np.inf], [np.inf, np.inf]), lambda k: None),
    }


def fit_all(points, s0):
    """The fits of a frontier, points [[rollouts, score], ...] from FIT_FROM rollouts on: every form on all the data
    (hold 0) and with the last 1, 2 or 3 doublings held out (fitted up to the furthest budget / 2, / 4, / 8 and scored on
    the held-out budgets), each doubling of rollouts weighing the same. Returns {"<hold>:<form>": {cut, ok, params, asym,
    rms, and with budgets held out err_last (the miss at the furthest budget) and mae}}; {} with under 6 points."""
    P = [p for p in points if p[0] >= FIT_FROM]
    if len(P) < 6:
        return {}
    x, y = np.array([p[0] for p in P], float), np.array([p[1] for p in P], float)
    out = {}
    for hold in (0, 1, 2, 3):
        cut = x.max() / 2 ** hold
        sel = x <= cut * 1.001
        if sel.sum() < 6:
            continue
        lx, ys, w = np.log10(x[sel]), y[sel], octave(x[sel])
        for name, (f, p0, bd, asym) in forms(s0).items():
            rec = {"cut": float(cut), "ok": False}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # overflow in a trial step, covariance not estimated
                    k, _ = curve_fit(f, lx, ys, p0=p0(lx, ys), sigma=1 / np.sqrt(w), bounds=bd(lx, ys), maxfev=100000)
                    pred = f(np.log10(x), *k)
                rec.update(ok=True, params=[float(f"{v:.6g}") for v in k], asym=asym(k),
                           rms=round(float(np.sqrt(np.average((ys - pred[sel]) ** 2, weights=w))), 3))
                if (~sel).any():
                    err = pred[~sel] - y[~sel]
                    rec.update(err_last=round(float(err[-1]), 3), mae=round(float(np.average(np.abs(err), weights=octave(x[~sel]))), 3))
            except (RuntimeError, ValueError) as e:  # no convergence, or a start outside the bounds
                rec["error"] = type(e).__name__
            out[f"{hold}:{name}"] = rec
    return out


def compared(band, page):
    """size -> [[rollouts, smoothed pass@1]]: the frontiers a ladder is drawn against, from another built page. b1: the 1B
    ladder's ridge points in rls_report.py's page; a band: the b1 page's frontiers."""
    if not page or not os.path.exists(page):
        return {}
    if band != "b1":
        D = page_data(page)
        return {s: [[p[0], p[1]] for p in D["sizes"][s]["frontier"]] for s in SIZES if s in D["sizes"]}
    html, dec, out = open(page).read(), json.JSONDecoder(), {}
    for m in re.finditer(r'"points":\s*\[\{"rollouts"', html):
        laws, _ = dec.raw_decode(html, html.rfind("{", 0, m.start()))
        model = re.findall(r'"model":\s*"([^"]+)"', html[:m.start()])[-1]
        out[model] = [[p["rollouts"], round(p["score"], 2)] for p in laws["points"]]
    return {s: out.get(s.upper()) for s in SIZES}


def state_of(finished, s, pod, c):
    if finished or s["state"] == "COMPLETED_RECEIPTS":
        return "done"
    if s["stop"]:
        return "stopped"
    if s["problems"] and pod != "Running":
        return "problem"
    if pod == "Running":
        return "training" if c else "starting"
    return "queued"


def rnd_ledger(ledger, band, in_range=rnd_in_range):
    """drivers/rnd_ladder.py's ledger as this page's: the band's runs of the sizes' equal ladders (rl_scale_plan.RND_TOP:
    not the 200m's at 4,096 rollouts per update), each with its pod's tag, all on borrowed capacity; launched: when the
    band's first pod was. in_range: the ladder's own rule (--t5: rl_scale_plan.T5_TOP)."""
    mine = [pod for pod in ledger["pods"] if pod["band"] == band]
    times = sorted(pod["launched"] for pod in mine if pod["launched"] and pod["launched"] != "before")
    return {"launched": times[0].replace(" UTC", "Z") if times else "not yet", "code": ledger["code"],  # the page turns a T into a space
            "runs": [{**row, "tag": pod["tag"], "borrow": True} for pod in mine for row in pod["rows"] if in_range(row["size"], row["B"])]}




def matched_ledgers(matched, own, band, in_range=rnd_in_range, anchor="20m"):
    """--matched: the start-matched ladder's ledger (drivers/rnd_ladder.py --matched) and the band's rounded-law one as
    this page's two: the 20m's rounded-law runs and the 50m's, 100m's and 200m's start-matched runs (the page's runs);
    the rounded-law ledger's (the sizes' own-base frontiers, dashed). --t5: drivers/t5_ladder.py --matched's ledger and
    the band's 500-token one, the anchor the 10m (in_range: rl_scale_plan.T5_TOP's rule)."""
    mine, ref = rnd_ledger(matched, band, in_range), rnd_ledger(own, band, in_range)
    return {**mine, "runs": [r for r in ref["runs"] if r["size"] == anchor] + mine["runs"]}, ref


# The rounded-law page's wording that the start-matched ladder's page changes (index: --matched).
RND_TEXT = {
    "TITLE": ("Rounded-law RL __BAND__", "Start-matched RL __BAND__"),
    "MODELS": ("rounded-law models", "start-matched rounded-law models"),
    "LEDE": ("the rounded-law 20M, 50M, 100M and 200M",
             "the rounded-law 20M, and the 50M, 100M and 200M started at the 20M's level (each distilled from it before RL)"),
    "DASHED": ("", " Dashed: the same size from its own fine-tuned base (the rounded-law ladder on this dataset)."),
    "START": ("", " <b>Start-matched.</b> The 50M, 100M and 200M here start from students of the 20M instead: each fine-tuned base distilled "
              "into the 20M's behaviour, off-policy, with the forward KL over the full vocabulary on 320,000 samples of the 20M (one per "
              "distinct training puzzle of B1, B2 and B3), 5,000 steps of 64 at twice the size's pretraining rate "
              "(chess/bases/fklrnd20m_&lt;size&gt;). The 20M's runs are its rounded-law ladder's."),
    # index: the page has reruns (--rerun)
    "RERUNCAP": ("", " R: a rerun with the sampler fix (see Setup)."),
    "RERUN": ("", "\n      <p><b>Reruns.</b> The runs marked R are reruns with a sampler fix, each in its first run's place. In the first "
              "runs a sampled token id 0 (the padding id, which is also &lt;bos&gt;) ended the rollout and was left out of the loss, and "
              "some runs learned to emit it in the middle of the thinking and collapsed. In the reruns it is an ordinary trained token "
              "and a rollout that contains it is not rewarded; nothing else differs. The first runs are kept on S3 and in W&amp;B.</p>"),
    "OWN": ('<button class="tog" id="oldTog" hidden>Show B1</button>',
            '<span style="--c:var(--ink2)"><i class="d"></i>Own base, same size</span> '
            '<button class="tog" id="oldTog" aria-pressed="${st.old}">Show own bases</button>'),
}


def collect(band, ledger, root, sup=None, rnd=False, sizes=None):
    """The page's data from the ledger and the mirror dir root (runs/chess_rlb_<band>full/rls; rnd: the rounded-law
    ladder's, runs/chess_rlm_<band>/rls). sizes: the page's model sizes (default the earlier ladders' four)."""
    five_b = band == "b1" and not rnd  # the 5B ladder's page: the 20m is its reference grid
    ph = pods({r["tag"] for r in ledger["runs"]}) if sup else {}
    runs = []
    for r in ledger["runs"]:
        s, c, pod = sup_state(sup, r["tag"]), curve(root, r["run"], r["B"]), ph.get(r["tag"])
        runs.append({**{k: r[k] for k in ("tag", "run", "size", "B", "lr", "budget", "borrow")}, **({"of": r["of"]} if r.get("of") else {}),
                     "state": state_of(done(root, r["run"]), s, pod, c), "sup": s["state"], "job": s["job"],
                     "attempts": s["attempts"], "pod": pod or "-", "problems": s["problems"], "curve": c})
    ref = []  # b1: the 20m-5B reference grid (the REF_LRS runs: its curves, frontier, fits, best batch)
    for f in sorted(glob.glob(os.path.join(root, "20m_5B_noinj_b*x4_n16_lr*_wu10"))) if five_b else []:
        m = re.search(r"_b(\d+)x4_n16_lr([0-9.e-]+)_wu10$", f)
        B, lr = int(m.group(1)) * 16, float(m.group(2))
        if lr in REF_LRS:
            ref.append({"size": "20m", "B": B, "lr": lr, "curve": curve(root, os.path.basename(f), B), "state": "done", "shown": True})
    names, sizes = sizes or SIZES, {}
    for size in names:
        rs = [x for x in (ref if five_b and size == "20m" else runs) if x["size"] == size and x["curve"]]
        front, bb = [], {}
        for x in F_AT:
            v = [(value_at(r["curve"], x, r["B"]), r) for r in rs]
            v = [(s, r) for s, r in v if s is not None]
            if len(v) >= 3:
                s, r = max(v, key=lambda t: t[0])
                front.append([x, s, r["B"], r["lr"]])
            for lr in sorted({r["lr"] for r in rs}):
                cells = {r["B"]: s for s, r in v if r["lr"] == lr}
                if len(cells) >= 3:
                    g, peak, inside = best_batch(cells)
                    bb.setdefault(f"{lr:g}", []).append([x, g, round(peak, 1), inside])
        s0 = [r["curve"][0][1] for r in rs if r["curve"][0][0] == 0]  # the score before RL: the mean step-0 validation
        s0 = sum(s0) / len(s0) if s0 else None
        sizes[size] = {"frontier": front, "best_batch": bb, "s0": s0,
                       "fits": fit_all([[p[0], p[1]] for p in front], s0) if s0 is not None else {}}
    return {"built": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "launched": ledger["launched"], "code": ledger["code"],
            **({} if five_b else {"band": band.upper()}), "runs": runs, "ref": ref, "sizes": sizes}


def status(data):
    """The monitor's lines: run counts per state, then the runs with problems and the queued ones."""
    counts = {}
    for r in data["runs"]:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    lines = [f"built {data['built']}: " + " ".join(f"{k}={v}" for k, v in sorted(counts.items()))]
    for r in data["runs"]:
        if r["problems"] or r["state"] in ("problem", "stopped") or r["attempts"] > 1:
            lines.append(f"  {r['tag']} state={r['state']} sup={r['sup']} attempts={r['attempts']} pod={r['pod']} job={r['job']} | "
                         + " || ".join(r["problems"][-2:]))
    queued = [r for r in data["runs"] if r["state"] == "queued"]
    if queued:
        lines.append("  queued: " + " ".join(f"{r['tag']}({'B' if r['borrow'] else 'D'})" for r in queued))
    return lines


# The rounded-law page's notes that differ for B3 (index: the band is b3): its puzzles keep the 2022 games', and its
# ladder runs one run per GPU (drivers/rnd_ladder.py --solo).
RND_GAMES2022 = ("none comes from a 2022 game (the pretraining year)",
                 "puzzles from 2022 games (the pretraining year) are kept, because without them this band is about 50k puzzles short")
RND_CAPACITY = ("4-GPU jobs on borrowed GPUs with runs packed by memory (the 20M and 50M two or three to a GPU, the small-batch 100M and 200M two "
                "to a GPU), launched in turn for B1 and B2 while this study stays within 32 GPUs.",
                "4-GPU jobs on borrowed GPUs, every run alone on a GPU. The 20M's and 50M's runs at the standard budget, the longest, use two "
                "GPUs each: every GPU samples and updates on half of each mini-batch's puzzles, so the batch is unchanged. The runs with one "
                "puzzle per update share GPUs three to one.")


# The 500-token page's wording on the start-matched ladder's page (--t5 --matched; user 2026-12-21).
T5_MATCHED_TEXT = {
    "TITLE": "500-token start-matched RL __BAND__", "MODELS": "start-matched 500-token models",
    "LEDE": "the 500-token 10M, and the 20M, 50M and 100M started at the 10M's level (each distilled from it before RL)",
    "DASHED": " Dashed: the same size from its own fine-tuned base (the 500-token ladder on this dataset).",
    "START": (" <b>Start-matched.</b> The 20M, 50M and 100M here start from students of the 10M instead: each fine-tuned base distilled "
              "into the 10M's behaviour, off-policy, with the forward KL over the full vocabulary on 1,024,000 samples of the 10M (one per "
              "distinct training puzzle of B1, B2 and B3), 8,000 steps of 128 at twice the size's pretraining rate, then rescaled by a "
              "factor of four along an exact symmetry of the network so that half-precision sampling stays in range "
              "(chess/bases/fklt5_10m_&lt;size&gt;). The 10M's runs are its 500-token ladder's."),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("band", choices=["b1", "b2", "b3", "b4"])
    ap.add_argument("--runs", required=True, help="the launch ledger (runs.json / runs_<band>.json)")
    ap.add_argument("--cache", required=True, help="the local mirror of S3 runs/")
    ap.add_argument("--html", required=True)
    ap.add_argument("--compare", help="b1: the page rls_report.py wrote; a band: this script's b1 page")
    ap.add_argument("--supervisors", help="the ScaleTrain supervisors' state dir: adds each run's live state")
    ap.add_argument("--no-sync", action="store_true", help="build from the mirror as it is")
    ap.add_argument("--rnd", action="store_true", help="the band's rounded-law ladder (b1, b2, b3): --runs is drivers/rnd_ladder.py's ledger")
    ap.add_argument("--t5", action="store_true", help="the band's 500-token ladder (b1, b2, b3): --runs is drivers/t5_ladder.py's ledger")
    ap.add_argument("--rerun", nargs="*", default=[], help="with --rnd: ledgers of drivers/rnd_ladder.py --rerun; each rerun takes its first "
                                                           "run's place on the page (and among the own-base runs of --matched)")
    ap.add_argument("--matched", help="with --rnd: the start-matched ladder's page; this is that ladder's ledger (rnd_ladder.py --matched) "
                                      "and --runs the band's rounded-law one (the 20m's runs, the sizes' own-base frontiers). With --t5: "
                                      "t5_ladder.py --matched's ledger, --runs the band's 500-token one (the 10m's runs, the own-base frontiers)")
    a = ap.parse_args(argv)
    reruns = [json.load(open(p)) for p in a.rerun]
    ledger = with_reruns(json.load(open(a.runs)), reruns) if a.rnd else json.load(open(a.runs))
    globs = lambda *words: [f"*_{w}_{a.band.upper()}_*" for word in words for w in ((word, RND_KP[word]) if reruns else (word,))]
    if a.rnd and a.matched:
        root = mirror(a.cache, f"chess_rlm_{a.band}", "rls", globs("rndfkl", "rnd"), sync=not a.no_sync)
        mine, ref = matched_ledgers(with_reruns(json.load(open(a.matched)), reruns), ledger, a.band)
        own = collect(a.band, ref, root, rnd=True)["sizes"]
        data = {**collect(a.band, mine, root, a.supervisors, rnd=True),
                "old": {s: [p[:2] for p in own[s]["frontier"]] for s in SIZES if s != "20m" and own[s]["frontier"]}}
    elif a.t5 and a.matched:
        in_range, sizes = (lambda size, b: b <= T5_TOP[size]), tuple(T5_LRS)
        matched = json.load(open(a.matched))
        root = mirror(a.cache, f"chess_rl5_{a.band}", "rls", [f"*_{w}_{a.band.upper()}_*" for w in (matched.get("word", "t5m"), "t5")], sync=not a.no_sync)
        mine, ref = matched_ledgers(matched, ledger, a.band, in_range, "10m")
        own = collect(a.band, ref, root, rnd=True, sizes=sizes)["sizes"]
        data = {**collect(a.band, mine, root, a.supervisors, rnd=True, sizes=sizes),
                "old": {s: [p[:2] for p in own[s]["frontier"]] for s in sizes if s != "10m" and own[s]["frontier"]}}
    elif a.t5:
        k = ledger.get("word") == "t5k"  # the data-constrained ladder (t5_ladder.py --word t5k): its own data dir and run-name word
        root = mirror(a.cache, f"chess_rl5{'k' if k else ''}_{a.band}", "rls", [f"*_{'t5k' if k else 't5'}_{a.band.upper()}_*"], sync=not a.no_sync)
        mine = rnd_ledger(ledger, a.band, lambda size, b: b <= T5_TOP[size])
        data = {**collect(a.band, mine, root, a.supervisors, rnd=True, sizes=tuple(T5_LRS)), "old": {}}
    elif a.rnd:
        root = mirror(a.cache, f"chess_rlm_{a.band}", "rls", globs("rnd"), sync=not a.no_sync)
        data = {**collect(a.band, rnd_ledger(ledger, a.band), root, a.supervisors, rnd=True), "old": {}}
    else:
        runs = "*_5B_noinj*" if a.band == "b1" else f"*_5B_{a.band.upper()}_*"
        root = mirror(a.cache, f"chess_rlb_{a.band}full", "rls", [runs], sync=not a.no_sync)
        data = {**collect(a.band, ledger, root, a.supervisors), "old": compared(a.band, a.compare)}
    text = {k: v[any(r.get("of") for r in data["runs"]) if k.startswith("RERUN") else bool(a.matched)] for k, v in RND_TEXT.items()}  # before BAND: the title names the band
    if a.t5:
        text.update(TITLE="500-token RL __BAND__", MODELS="500-token models",
                    LEDE="the 10M, 20M, 50M and 100M pretrained on 500 tokens per parameter and fine-tuned on half-length traces")
        if a.matched:
            text.update(T5_MATCHED_TEXT)
            if json.load(open(a.matched)).get("word") == "t5w":
                text.update(TITLE="500-token start-matched (weight decay 0.1) RL __BAND__", START=text["START"].replace(
                    "then rescaled by a factor of four along an exact symmetry of the network so that half-precision sampling stays in range "
                    "(chess/bases/fklt5_10m_&lt;size&gt;)", "with pretraining's weight decay 0.1 so that the weights do not grow "
                    "(chess/bases/fklt5wd_10m_&lt;size&gt;)"))
    write_page("ladder_report.html", a.html, data, "t5" if a.t5 else "rnd" if a.rnd else "b1" if a.band == "b1" else "band", **text, BANDL=a.band,
               BAND=a.band.upper(), GAMES2022=RND_GAMES2022[a.band == "b3"], CAPACITY=RND_CAPACITY[a.band == "b3"])
    print("\n".join(status(data)))


if __name__ == "__main__":
    main()
