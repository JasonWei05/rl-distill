"""The B3 start-matched page: the forward-KL students' RL ladder against the original 5B bases' B3 ladder, and the
students' on-policy distillations against their own RL, in opd_report.py's layout. The forward-KL students are the 50m /
100m / 200m 5B bases distilled into the 20m 5B base's behaviour (fkl.py; chess/bases/fkl20m_<size>_5B), so every size
starts RL at the 20m's score.

rl:    per size its frontier, size_grid and size_from (curves.frontier, every validation after step 0): 50m / 100m / 200m
       from the forward-KL students' ladder, 20m from the 20m 5B ladder (the 20m is not distilled)
orig:  size_grid / size_from of the original 5B bases' B3 ladder (50m / 100m / 200m)
ladder: size -> [runs complete, runs with a validation, runs] of the students' ladder (--runs, its launch ledger)
runs:  the distillation runs whose teachers are the forward-KL students' RL checkpoints (--teachers, the wave picker's table)
same:  the same-size control: the original 50m / 100m bases' RL checkpoints (--same-teachers, the B3 distillation's
       table) into the same size's forward-KL student
abl:   the under-training ablations of six same-size pairs shown here: _rkl (exact reverse-KL loss) and _s2000 (continued
       to 2,000 steps); the others are on ablation_report.py's page

    python reports/matched_report.py --runs runs.json --teachers teachers.json --same-teachers opd_b3/teachers.json \
        --cache CACHE --html matched_b3.html [--no-sync]
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from reports.curves import SIZES, done, frontier, mirror, write_page
from reports.opd_report import CELL, STUDENTS, base_score, opd_runs, teacher_table

DATA = "chess_rlb_b3full"
SAME_SIZES = ("50m", "100m")  # the same-size control's sizes
# kind: the teacher's tag, <size>fkl a student's RL checkpoint, <size>5B an original base's; the student is the 20m 5B base or a <size>fkl
RUN = re.compile(rf"opd_b3fkl_(?P<t>\d+m)(?P<kind>fkl|5B)_{CELL}_to_(?P<s>\d+m)(?:5B|fkl)_mb(?P<mb>\d+)(?:_(?P<variant>rkl|s2000))?$")


def collect(rls, opd, ledger, teachers):
    """teachers: {"fkl": the students' picks, "5B": the original bases' picks}."""
    rl, orig, ladder = {}, {}, {}
    for size in SIZES:
        rl[size], rl[size + "_grid"], rl[size + "_from"] = frontier(rls, "20m_5B_B3" if size == "20m" else f"{size}_fkl_B3")
        rl[size + "_base"] = base_score(rls, "20m_5B_B3" if size == "20m" else f"{size}_fkl_B3")  # the page's point at zero compute
        if size != "20m":
            _, orig[size + "_grid"], orig[size + "_from"] = frontier(rls, f"{size}_5B_B3")
    for r in ledger["runs"]:
        n = ladder.setdefault(r["size"], [0, 0, 0])
        n[0] += done(rls, r["run"])
        n[1] += os.path.exists(os.path.join(rls, r["run"], "best.json"))
        n[2] += 1
    teach = {**teacher_table(teachers["fkl"], "fkl"), **teacher_table(teachers["5B"], "5B")}
    runs = opd_runs(opd, RUN, lambda m, cell, r: teach[m["t"] + m["kind"], cell, r],
                    lambda m: {"orig": m["kind"] == "5B", "variant": m["variant"], "target": 2000 if m["variant"] == "s2000" else 500})
    return {"built": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "rl": rl, "orig": orig, "ladder": ladder,
            "runs": [r for r in runs if not r["orig"]], "same": [r for r in runs if r["orig"] and not r["variant"]],
            "abl": [r for r in runs if r["variant"]],
            "planned": sum(len(ps) * STUDENTS[t] * 2 for t, ps in teachers["fkl"].items()),
            "samePlanned": sum(len(ps) * 2 for ps in teachers["5B"].values())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="the students' RL ladder's launch ledger")
    ap.add_argument("--teachers", help="the students' picked RL checkpoints (none before the first wave)")
    ap.add_argument("--same-teachers", required=True, help="the original bases' picked RL checkpoints")
    ap.add_argument("--cache", required=True, help="the local mirror of S3 runs/")
    ap.add_argument("--html", required=True)
    ap.add_argument("--no-sync", action="store_true", help="build from the mirror as it is")
    a = ap.parse_args(argv)
    rls = mirror(a.cache, DATA, "rls", ["*_fkl_B3_*", "*_5B_B3_*"], sync=not a.no_sync)
    opd = mirror(a.cache, DATA, "opd", ["opd_b3fkl_*"], sync=not a.no_sync)
    teachers = {"fkl": json.load(open(a.teachers)) if a.teachers else {},
                "5B": {s: ps for s, ps in json.load(open(a.same_teachers)).items() if s in SAME_SIZES}}
    data = collect(rls, opd, json.load(open(a.runs)), teachers)
    write_page("opd_report.html", a.html, data, "matched")
    print(f"built {data['built']}: ladder {data['ladder']}, {len(data['runs'])} distillation runs with validations")


if __name__ == "__main__":
    main()
