"""The checkpoints behind the frontier points of the 500-token RL-vs-distillation pages (opd_report.py --t5), for the
out-of-distribution evaluation (ood_eval.py): of every page given,
  rl   each size's RL frontier (curves.frontier's points: a new best of the smoothed validation pass@1 against TFLOPs),
  opd  each teacher-size x student pair's frontier over the validations after step 0 of its runs, with a distilled
       student at its teacher's RL TFLOPs plus the distillation's ("total") and at its teacher's RL TFLOPs alone
       ("teacher"): the union of the two frontiers.
Each point names the weights fastrl --save-val-ckpts kept: runs/<data>/rls/<run>/ckpts/r<rollouts> (rollouts = steps x
4 x rollouts per update), runs/<data>/opd/<pair>_s<stage>/ckpts/r<steps x prompts> (the 500-step stage holding the step).

    python reports/ood_points.py --page main-b1=<t5_opd_b1.html> ... --cache /tmp/synth/t5_cache --out points.json

The pages' data gives the distillation runs; the RL frontiers are recomputed from the mirror (--cache, as the pages
were built from) with their runs and steps, and checked against the pages' own.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from reports.curves import RL_RUN, merged, page_data, smoothed  # noqa: E402

SIZES = ("10m", "20m", "50m", "100m")
STAGE = 500


def rl_points(rls, prefix, from_step=4):
    """curves.frontier's frontier of the runs rls/<prefix>_b*x4_n*_lr*, each point with its run and step:
    [(TFLOPs, pass@1, run, step, rollouts)]."""
    pts = []
    for f in glob.glob(os.path.join(rls, f"{prefix}_b*x4_n*_lr*", "best.json")):
        run = os.path.basename(os.path.dirname(f))
        m = RL_RUN.search(run)
        if not m:
            continue
        B, b = int(m.group(1)) * int(m.group(2)), merged(json.load(open(f)))
        tf = dict(map(tuple, b.get("tflops", [])))
        pts += [(tf[s], v, B, float(m.group(3)), run, s) for s, v in smoothed(b["history"]) if s in tf and s > 0 and s >= from_step]
    pts.sort()
    front, top = [], -1.0
    for t, v, B, _, run, s in pts:
        if v > top + 1e-9:
            top = v
            front.append((round(t, 1), round(v, 2), run, s, s * 4 * B))
    return front


def records(pts):
    """The points of pts = [(x, pass@1, ...)] that are a new best in x order (all_page.records)."""
    best, out = -1.0, []
    for p in sorted(pts, key=lambda p: (p[0], -p[1])):
        if p[1] > best:
            best = p[1]
            out.append(p)
    return out


def opd_points(runs):
    """The union of every pair's two frontiers: [(run record, step, distillation TFLOPs, pass@1)]."""
    out = {}
    for pair in {(r["teacher"], r["student"]) for r in runs}:
        mine = [r for r in runs if (r["teacher"], r["student"]) == pair]
        for mode in ("total", "teacher"):
            pts = [(r["ttf"] + (tf if mode == "total" else 0), v, i, step, tf) for i, r in enumerate(mine) for step, tf, v in r["curve"] if step > 0]
            for _, v, i, step, tf in records(pts):
                out[(mine[i]["name"], step)] = (mine[i], step, tf, v)
    return list(out.values())


def study_points(study, page, cache):
    D = page_data(page)
    band = os.path.basename(page).rsplit("_", 1)[1].split(".")[0]  # ..._b2.html
    data, word = f"chess_rl5_{band}", "t5w" if "t5w" in os.path.basename(page) else "t5"
    out = []
    for size in SIZES:
        prefix = f"{size}_{'t5' if size == '10m' else word}_{band.upper()}"
        front = rl_points(os.path.join(cache, data, "rls"), prefix)
        assert [[t, v] for t, v, *_ in front] == [p[:2] for p in D["rl"][size]], (study, size, "the mirror's frontier is not the page's")
        out += [{"study": study, "band": band, "kind": "rl", "size": size, "tflops": t, "ttf": t, "score": v, "step": s,
                 "ckpt": f"runs/{data}/rls/{run}/ckpts/r{r:08d}"} for t, v, run, s, r in front]
    for r, step, tf, v in opd_points(D["runs"]):
        stem = r["name"].rsplit("_s", 1)[0]
        out.append({"study": study, "band": band, "kind": "opd", "size": r["student"], "teacher": r["teacher"], "mb": r["mb"],
                    "tflops": round(r["ttf"] + tf, 1), "ttf": r["ttf"], "score": v, "step": step, "run": r["name"],
                    "ckpt": f"runs/{data}/opd/{stem}_s{STAGE * -(-step // STAGE)}/ckpts/r{step * r['mb']:08d}"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--page", nargs="+", required=True, help="study=page.html")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    pts = [p for sp in a.page for p in study_points(*sp.split("=", 1), a.cache)]
    with open(a.out, "w") as f:
        json.dump(pts, f)
    for study in dict.fromkeys(p["study"] for p in pts):
        mine = [p for p in pts if p["study"] == study]
        print(study, {k: sum(p["kind"] == k for p in mine) for k in ("rl", "opd")})
    print(len(pts), "points,", len({p["ckpt"] for p in pts}), "checkpoints")


if __name__ == "__main__":
    main()
