"""The approach-2 comparison's table: at each compute budget, the student's own RL against the detour through a teacher
(drivers/a2_opd.py's picks and runs), per level, band and pair.

    python reports/a2_report.py --opd-ledger DIR/a2_opd.json --cache MIRROR [--levels 2 3 4] [--bands b1 b2 b3]
        [--no-sync] [--json OUT.json]

A row is one budget of one pair: the budget's compute C (TFLOPs) and the RL arm's pass@1 (the pick's record: the
student's best cell at the budget's rollouts, mean of three seeds), and the detour's pass@1: over the pick's distillation
runs, each the mean over its teacher seeds' students at the steps all of them validated, the best validation after
step 0 whose total compute (the teacher's RL TFLOPs + the distillation's so far) is within C. A run counts once every
seed's student is finished; a row's detour is "final" when every run of its pick counts. Scores are not smoothed.
Prints the rows and, with --json, writes them.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import a2_ladder as A, a2_opd as O  # noqa: E402
from plans import rl_scale_plan as P  # noqa: E402
from reports import curves  # noqa: E402


def seed_students(opd, names):
    """The mean student of a pick's run over its teacher seeds: [[step, distillation TFLOPs, pass@1 %]] at the steps
    every seed's student validated; None until every one is finished."""
    recs = [curves.best(opd, name) for name in names]
    if not all(curves.done(opd, name) and b and b["history"] for name, b in zip(names, recs)):
        return None
    hs, tfs = [{st: 100 * v for st, v in b["history"]} for b in recs], [dict(map(tuple, b.get("tflops", []))) for b in recs]
    steps = [st for st in sorted(hs[0]) if all(st in h for h in hs) and all(st in tf for tf in tfs)]
    return [[st, sum(tf[st] for tf in tfs) / len(tfs), sum(h[st] for h in hs) / len(hs)] for st in steps]


def detour(opd, level, code, band, teacher, student, entry):
    """The pick's best detour within its C: {"score", "total", "run", "rollouts", "mb", "step", "tscore"} (None when no
    finished run has a validation within C) and whether every run of the pick is finished."""
    top, final = None, True
    for r in entry["runs"]:
        seeds = ["BASE"] if r["run"] == "BASE" else [curves.seeded(r["run"], seed) for seed in A.SEEDS]
        curve = seed_students(opd, [f"{O.pair(level, code, band, teacher, run, r['rollouts'], student, r['mb'])}_s{r['steps']}" for run in seeds])
        if curve is None:
            final = False
            continue
        for st, tf, v in curve:
            if st > 0 and r["ttf"] + tf <= entry["C"] and (top is None or v > top["score"]):
                top = {"score": round(v, 2), "total": round(r["ttf"] + tf, 1), "run": r["run"], "rollouts": r["rollouts"], "mb": r["mb"],
                       "step": st, "tscore": r["tscore"]}
    return top, final


def rows(picks, cache, levels, bands, sync=True):
    out = []
    for band in bands:
        opd = curves.mirror(cache, P.t5_data(band), "opd", [f"opd_a2l*{band}_*"], sync=sync)
        for level in levels:
            for code, pairs in O.PAIRS.items():
                for teacher, student in pairs:
                    for over in A.BUDGETS:
                        entry = picks.get(O.key(level, band, code, teacher, student, over))
                        if not entry:
                            continue
                        top, final = detour(opd, level, code, band, teacher, student, entry)
                        out.append({"level": level, "band": band, "kind": code or "base", "teacher": teacher, "student": student, "over": over,
                                    "C": entry["C"], "rl": entry["rl"][0], "rl_B": entry["rl"][1], "detour": top, "final": final})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--opd-ledger", required=True, help="drivers/a2_opd.py's ledger (its picks)")
    ap.add_argument("--cache", required=True, help="the local mirror of S3 runs/")
    ap.add_argument("--levels", nargs="+", type=int, default=list(A.LEVELS))
    ap.add_argument("--bands", nargs="+", default=list(P.RND_BANDS))
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    table = rows(json.load(open(a.opd_ledger))["picks"], a.cache, a.levels, a.bands, not a.no_sync)
    print("level band kind   pair         budget        C      RL  detour   lead  (teacher cell, rollouts, prompts, step)")
    for r in table:
        t = r["detour"]
        tail = "      -       -" if not t else (f"{t['score']:7.2f} {t['score'] - r['rl']:+6.2f}  ({t['run']}, {t['rollouts']}, {t['mb']}, {t['step']})"
                                                + ("" if r["final"] else "  [runs pending]"))
        print(f"{r['level']:5d} {r['band']:4s} {r['kind']:6s} {r['teacher']:>4s}->{r['student']:<4s}   1/{r['over']:<3d} {r['C']:10.1f} {r['rl']:7.2f} {tail}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(table, f, indent=1)


if __name__ == "__main__":
    main()
