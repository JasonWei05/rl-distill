"""The forward-KL distillation page: every run's validation records (fkl.py val.jsonl) and the evaluations of the bases
and of the runs' checkpoints (fkl_eval.py JSONs), embedded as one JSON in fkl_report.html.

Runs are the directories fkl*_20m_to_<size>_b<batch>_s<steps>_lr<lr> under --runs; a run's evaluations are
<run>@<step>_n<n>.json under --evals (a run with a STOPPED file was
ended early by hand); the bases' are base_<size>.json under --bases.

    python reports/fkl_report.py --runs WORK/runs2 --evals WORK/evals2 --bases WORK/evals \
        --traces WORK/traces_20m_320k --out page.html                          # WORK: drivers/fkl_local.py --work
"""

import argparse
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = re.compile(r"fkl\w*?_20m_to_(?P<size>\d+m)_b(?P<batch>\d+)_s(?P<steps>\d+)_lr(?P<lr>[\d.e-]+)$")
SUMMARY = ("closed_think", "first_move", "all_calls", "entropy", "nll", "tokens")


def eval_row(path):
    """Per band: pass@k (rounded) and the summary outcomes of an fkl_eval.py result."""
    with open(path) as f:
        bands = json.load(f)["bands"]
    return {b: {"pass": [round(x, 5) for x in r["pass@k"]], **{k: round(r[k], 5) for k in SUMMARY}} for b, r in bands.items()}


def run_entry(run_dir, evals_dir):
    name = os.path.basename(run_dir)
    m = RUN.match(name)
    with open(os.path.join(run_dir, "val.jsonl")) as f:
        val = [json.loads(line) for line in f]
    evals = {}
    for p in glob.glob(os.path.join(evals_dir, f"{name}@*.json")):
        step, n = map(int, re.search(r"@(\d+)_n(\d+)\.json$", p).groups())
        evals.setdefault(str(n), {})[step] = eval_row(p)
    return {"name": name, "size": m["size"], "lr": float(m["lr"]), "lr_label": m["lr"], "steps": int(m["steps"]), "batch": int(m["batch"]),
            "done": os.path.exists(os.path.join(run_dir, "DONE")), "stopped": os.path.exists(os.path.join(run_dir, "STOPPED")), "val": val,
            "evals": {n: dict(sorted(e.items())) for n, e in evals.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--evals", required=True, help="the runs' evaluations")
    ap.add_argument("--bases", required=True, help="the bases' evaluations (base_<size>.json)")
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    bases = {re.match(r"base_(\w+)\.json", os.path.basename(p)).group(1): eval_row(p)
             for p in glob.glob(os.path.join(a.bases, "base_*.json"))}
    runs = [run_entry(d, a.evals) for d in sorted(glob.glob(os.path.join(a.runs, "fkl*_20m_to_*")))]
    with open(os.path.join(a.traces, "meta.json")) as f:
        meta = json.load(f)
    traces = {split: {b: {"rows": v["rows"][1], "teacher_score": round(v["teacher_score"], 4)} for b, v in s["bands"].items()}
              for split, s in meta["splits"].items()}

    data = {"bases": bases, "runs": runs, "traces": traces}
    with open(os.path.join(HERE, "fkl_report.html")) as f:
        page = f.read().replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    with open(a.out, "w") as f:
        f.write(page)
    print(f"{a.out}: {len(bases)} bases, {len(runs)} runs, {sum(len(e) for r in runs for e in r['evals'].values())} evals")


if __name__ == "__main__":
    main()
