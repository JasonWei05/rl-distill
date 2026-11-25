"""The chess pretraining page (configs/chess_pretrain.yaml, pretrain.py): the learning-rate sweep at 1B tokens and the
token budgets each size then runs at the rate it picked; every run's validation loss against the tokens it has trained
on, from the runs' files on S3 (val.jsonl, DONE, job.log), next to their released checkpoints of the same sizes on the
same validation games.

    python reports/chess_pretrain_report.py --html /tmp/synth/chess_pretrain.html [--note "..."] [--findings FILE]
"""

import argparse
import json
import math
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from files import read_json
from pretrain import run_name
from report import S3, aws

SIZES, LRS, TOKENS = ["20m", "32m", "50m", "100m", "200m", "410m"], [5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2], 1e9  # the lr sweep
HIGHER = ("50m", "100m")  # the sizes still improving at lr 4e-3: they also ran 8e-3 and 1.6e-2
SMALL = ("20m", "32m")  # added 11-23: sweep 2e-3 ... 1.6e-2, budgets 1B and 5B, SFT on the noinj traces only
BUDGETS = [1e9, 5e9, 10e9]  # the token budgets a size runs at the lr it picked (the 1B run is the sweep's)
SIZE_BUDGETS = {s: [1e9, 5e9] for s in SMALL}
PICKED = {"20m": 8e-3, "32m": 8e-3, "50m": 4e-3, "100m": 4e-3, "200m": 2e-3, "410m": 2e-3}  # the sweep's lr per size (200m: 2e-3 and 4e-3 tied, the lower one)
POD = {("410m", 5e9): "chess-pt6", ("410m", 10e9): "chess-pt6", ("200m", 10e9): "chess-pt6",  # the budget runs on pods
       ("100m", 10e9): "chess-pt5", ("50m", 10e9): "chess-pt5"}  # (dedicated GPUs; pt6 data parallel); the others: devbox
CHECKS = {"50m": [(2e-3, 5e9)]}  # a budget at a lower rate too: does a longer run want a lower rate than the 1B sweep's?
STEP_TOKENS = 256_000  # configs/chess_pretrain.yaml pretrain.step_tokens
# their released checkpoints pretrained on ~1.1B tokens (HF pavelslab-nyu/Chess-Pretrain-Models model_<size>_1.1B), on
# our validation games packed as ours are (pretrain.nll, 2026-11-21)
THEIRS = {"50m": 0.5275, "100m": 0.5160, "200m": 0.5270, "410m": 0.5103}  # (none for 20m / 32m)
POINTS = 160  # validation points kept per run (every 10 steps on disk)


def where(size, lr, tokens):
    """Where each run ran: a ScaleTrain pod (chess-pt2: borrowed GPUs, the others dedicated) or the devbox."""
    if size in SMALL:
        return f"chess-pts-5b-{size}" if tokens > TOKENS else "chess-pts-lr0" if lr in (2e-3, 8e-3) else "chess-pts-lr1"
    if tokens > TOKENS:
        return POD.get((size, tokens), "devbox")
    return "devbox" if lr > 4e-3 else "chess-pt1" if lr in (5e-4, 2e-3) else "chess-pt2" if size in ("200m", "410m") else "devbox"


def lrs(size):
    return [lr for lr in LRS if lr >= 2e-3] if size in SMALL else [lr for lr in LRS if lr <= 4e-3 or size in HIGHER]


def run(root, size, lr, tokens=TOKENS):
    d = os.path.join(root, run_name(size, tokens, lr, 0))
    path = lambda name: os.path.join(d, name)
    vals = [json.loads(line) for line in open(path("val.jsonl"))] if os.path.exists(path("val.jsonl")) else []
    vals = [v for v in vals if math.isfinite(v["val_loss"])]  # a diverging run's last losses can be nan
    done = read_json(path("DONE")) if os.path.exists(path("DONE")) else None
    speed = re.findall(r"tokens_per_s ([\d.e+]+)", open(path("job.log")).read()) if os.path.exists(path("job.log")) else []
    keep = set(range(0, len(vals), max(1, len(vals) // POINTS))) | {len(vals) - 1}
    return {"lr": f"{lr:g}", "budget": f"{tokens / 1e9:g}B", "on": where(size, lr, tokens), "steps": int(tokens) // STEP_TOKENS,
            "step": vals[-1]["step"] if vals else 0,
            "status": (done["reason"] if done["reason"] != "max_steps" else "done") if done else "running" if vals else "queued",
            "val": [[v["tokens"], round(v["val_loss"], 4)] for i, v in enumerate(vals) if i in keep],
            "tokens_per_s": float(speed[-1]) if speed else None}


def evals(root, size, tokens, lr):
    """The pretrained model's B1-B5 scores after pretraining: no CoT (pretrain_eval.py) and after SFT on chess_big_bos at
    its pretraining lr (sft16; eval_curve.py at every checkpoint, n 16), with the SFT's validation loss."""
    run = run_name(size, tokens, lr, 0)
    sft = f"{run}_sftlr{lr:g}"
    path = lambda *a: os.path.join(root, *a)
    nocot = read_json(path("nocot_eval", run, "EVAL.json")) if os.path.exists(path("nocot_eval", run, "EVAL.json")) else None
    curve = []
    if os.path.isdir(path("sft16_eval", sft)):
        for name in os.listdir(path("sft16_eval", sft)):
            if name.startswith("step") and name.endswith(".json"):
                d = read_json(path("sft16_eval", sft, name))
                curve.append([int(name[4:-5]), round(100 * d["all"]["pass@1"], 2), round(100 * d["all"]["pass@16"], 2),
                              {g: [round(100 * x["pass@1"], 1), round(100 * x["pass@16"], 1)] for g, x in d["groups"].items()}])
    curve.sort(key=lambda c: c[0])
    vals = [json.loads(line)["val_loss"] for line in open(path("sft16", sft, "val.jsonl"))] if os.path.exists(path("sft16", sft, "val.jsonl")) else []
    return {"budget": f"{tokens / 1e9:g}B", "lr": f"{lr:g}",
            "nocot": {g: nocot[g] for g in ("B1", "B2", "B3", "B4", "B5", "B1-B5")} if nocot else None,
            "sft": {"done": os.path.exists(path("sft16", sft, "DONE")), "val_min": round(min(vals), 4) if vals else None,
                    "curve": curve}}


COT = ("inj", "noinj")  # the 410m-10B traces (cot_gen.py): SFT of the 1B / 5B models on each (runs/chess_cot410_<v>)


def cot_evals(root, size, tokens, lr):
    """The SFT on the new traces (chess_cot410_inj / _noinj; eval_curve.py n 16 every 250 steps): per variant, the curve
    [step, pass@1, pass@16, {group: [pass@1, pass@16]}] and whether it is done."""
    name = f"{run_name(size, tokens, lr, 0)}_sftlr{lr:g}"
    out = {}
    for v in COT:
        d = os.path.join(root, f"chess_cot410_{v}", "sft_eval", name)
        curve = []
        for f in (os.listdir(d) if os.path.isdir(d) else []):
            if f.startswith("step") and f.endswith(".json") and f != "step0.json":
                x = read_json(os.path.join(d, f))
                curve.append([int(f[4:-5]), round(100 * x["all"]["pass@1"], 2), round(100 * x["all"]["pass@16"], 2),
                              {g: [round(100 * y["pass@1"], 1), round(100 * y["pass@16"], 1)] for g, y in x["groups"].items()}])
        out[v] = {"done": os.path.exists(os.path.join(d, "DONE")), "curve": sorted(curve, key=lambda c: c[0])}
    return {"budget": f"{tokens / 1e9:g}B", **out}


def collect(cache):
    aws(["aws", "s3", "sync", "--only-show-errors", f"{S3}/runs/chess_pretrain/pretrain", cache, "--exclude", "*",
         "--include", "*/val.jsonl", "--include", "*/DONE", "--include", "*/job.log"])
    post = os.path.join(cache, "post")  # the SFT and its evaluations
    aws(["aws", "s3", "sync", "--only-show-errors", f"{S3}/runs/chess_big_bos", post, "--exclude", "*", "--include", "nocot_eval/*/EVAL.json",
         "--include", "sft16_eval/*/step*.json", "--include", "sft16/*/val.jsonl", "--include", "sft16/*/DONE"])
    cot = os.path.join(cache, "cot410")
    for v in COT:
        aws(["aws", "s3", "sync", "--only-show-errors", f"{S3}/runs/chess_cot410_{v}/sft_eval", f"{cot}/chess_cot410_{v}/sft_eval",
             "--exclude", "*", "--include", "*/step*.json", "--include", "*/DONE"])
    return {"updated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "tokens": TOKENS, "lrs": [f"{lr:g}" for lr in LRS],
            "budgets": BUDGETS,
            "sizes": [{"key": s, "label": s.upper(), "theirs": THEIRS.get(s), "runs": [run(cache, s, lr) for lr in lrs(s)],
                       "picked": f"{PICKED[s]:g}" if s in PICKED else None,
                       "grid": [run(cache, s, PICKED[s], t) for t in SIZE_BUDGETS.get(s, BUDGETS)] if s in PICKED else [],
                       "checks": [run(cache, s, lr, t) for lr, t in CHECKS.get(s, [])],
                       "post": [evals(post, s, t, PICKED[s]) for t in BUDGETS] if s in PICKED and s not in SMALL else [],
                       "cot": [cot_evals(cot, s, t, PICKED[s]) for t in BUDGETS[:2]] if s in PICKED else []} for s in SIZES]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="/tmp/synth/pt_report_cache")
    ap.add_argument("--html", required=True)
    ap.add_argument("--note", default="", help="a sentence for the page's status line")
    ap.add_argument("--findings", help="a text file, one finding per line, listed under the introduction")
    a = ap.parse_args()
    data = {**collect(a.cache), "note": a.note, "findings": open(a.findings).read().splitlines() if a.findings else []}
    page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "chess_pretrain_report.html")).read()
    with open(a.html, "w") as f:
        f.write(page.replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
