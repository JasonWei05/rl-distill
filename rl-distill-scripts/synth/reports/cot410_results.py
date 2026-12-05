"""B1-B5 results of the cot410 SFT runs (inj / noinj) from S3, next to the old-trace SFT (chess_big_bos sft16): a table
of each model's best checkpoint (by B1-B5 pass@1) per trace variant; the rows also go to <cache>/summary.json.

    python reports/cot410_results.py --cache /tmp/synth/cot410_results
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from report import S3, aws

RUNS = [f"{s}_{t}_lr{lr}_s0" for t in ("1B", "5B") for s, lr in (("50m", "0.004"), ("100m", "0.004"), ("200m", "0.002"), ("410m", "0.002"))]
EVALS = {"old": "chess_big_bos/sft16_eval", "inj": "chess_cot410_inj/sft_eval", "noinj": "chess_cot410_noinj/sft_eval"}  # under runs/


def curve(cache, d, name):
    """step -> (all, groups) of a run's evaluated checkpoints, and whether its evaluation is done."""
    p = f"{cache}/{d}/{name}"
    if not os.path.isdir(p):
        return {}, False
    out = {}
    for f in os.listdir(p):
        m = re.match(r"step(\d+)\.json$", f)
        if m:
            r = json.load(open(f"{p}/{f}"))
            out[int(m.group(1))] = (r["all"], r["groups"])
    return out, os.path.exists(f"{p}/DONE")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="local mirror of the evaluations (synced here); summary.json is written into it")
    a = ap.parse_args(argv)
    for d in EVALS.values():
        aws(["aws", "s3", "sync", "--only-show-errors", "--exclude", "*", "--include", "*/step*.json", "--include", "*/DONE",
             f"{S3}/runs/{d}", f"{a.cache}/{d}"])
    rows = []
    print(f"{'model':<12}{'variant':<8}{'steps':>18}  {'best':>5} {'p@1':>5} {'p@16':>5}   B1   B2   B3   B4   B5  {'last p@1':>8}")
    for run in RUNS:
        lr = re.search(r"_lr([\d.]+)_", run).group(1)
        name = f"{run}_sftlr{float(lr):g}"
        for v, d in EVALS.items():
            c, done = curve(a.cache, d, name)
            c = {s: x for s, x in c.items() if s > 0}
            if not c:
                print(f"{'_'.join(run.split('_')[:2]):<12}{v:<8}{'(none yet)':>18}")
                continue
            best = max(c, key=lambda s: c[s][0]["pass@1"])
            al, g = c[best]
            last = max(c)
            bands = " ".join(f"{100*g[b]['pass@1']:4.0f}" for b in ("B1", "B2", "B3", "B4", "B5"))
            print(f"{'_'.join(run.split('_')[:2]):<12}{v:<8}{len(c):>3} ckpt last {last:>5}{'*' if done else ' '} {best:>5} "
                  f"{100*al['pass@1']:5.1f} {100*al['pass@16']:5.1f} {bands}  {100*c[last][0]['pass@1']:8.1f}")
            rows.append({"run": run, "variant": v, "best": best, "last": last, "done": done, "all": al, "groups": g,
                         "curve": {s: x[0]["pass@1"] for s, x in sorted(c.items())}})
    with open(f"{a.cache}/summary.json", "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
