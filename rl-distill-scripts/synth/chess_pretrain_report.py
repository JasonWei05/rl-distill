"""The chess pretraining sweep's page (configs/chess_pretrain.yaml, pretrain.py): every run's validation loss against
the tokens it has trained on, from the runs' files on S3 (val.jsonl, DONE, job.log), next to their released checkpoints
of the same sizes on the same validation games.

    python chess_pretrain_report.py --html /tmp/synth/chess_pretrain.html [--note "..."] [--findings FILE]
"""

import argparse
import json
import math
import os
import re
import time

from files import read_json
from pretrain import run_name
from report import S3, aws

SIZES, LRS, TOKENS = ["50m", "100m", "200m", "410m"], [5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2], 1e9  # the lr sweep
HIGHER = ("50m", "100m")  # the sizes still improving at lr 4e-3: they also ran 8e-3 and 1.6e-2
STEP_TOKENS = 256_000  # configs/chess_pretrain.yaml pretrain.step_tokens
# their released checkpoints pretrained on ~1.1B tokens (HF pavelslab-nyu/Chess-Pretrain-Models model_<size>_1.1B), on
# our validation games packed as ours are (pretrain.nll, 2026-11-21)
THEIRS = {"50m": 0.5275, "100m": 0.5160, "200m": 0.5270, "410m": 0.5103}
POINTS = 160  # validation points kept per run (every 10 steps on disk)


def where(size, lr):
    """Where the sweep ran each run: chess-pt1 (dedicated GPUs), chess-pt2 (borrowed) or the devbox's GPUs."""
    return "chess-pt1" if lr in (5e-4, 2e-3) else "chess-pt2" if size in ("200m", "410m") else "devbox"


def lrs(size):
    return [lr for lr in LRS if lr <= 4e-3 or size in HIGHER]


def run(root, size, lr):
    d = os.path.join(root, run_name(size, TOKENS, lr, 0))
    path = lambda name: os.path.join(d, name)
    vals = [json.loads(line) for line in open(path("val.jsonl"))] if os.path.exists(path("val.jsonl")) else []
    vals = [v for v in vals if math.isfinite(v["val_loss"])]  # a diverging run's last losses can be nan
    done = read_json(path("DONE")) if os.path.exists(path("DONE")) else None
    speed = re.findall(r"tokens_per_s ([\d.e+]+)", open(path("job.log")).read()) if os.path.exists(path("job.log")) else []
    keep = set(range(0, len(vals), max(1, len(vals) // POINTS))) | {len(vals) - 1}
    return {"lr": f"{lr:g}", "on": where(size, lr), "steps": int(TOKENS) // STEP_TOKENS, "step": vals[-1]["step"] if vals else 0,
            "status": (done["reason"] if done["reason"] != "max_steps" else "done") if done else "running" if vals else "queued",
            "val": [[v["tokens"], round(v["val_loss"], 4)] for i, v in enumerate(vals) if i in keep],
            "tokens_per_s": float(speed[-1]) if speed else None}


def collect(cache):
    aws(["aws", "s3", "sync", "--only-show-errors", f"{S3}/runs/chess_pretrain/pretrain", cache, "--exclude", "*",
         "--include", "*/val.jsonl", "--include", "*/DONE", "--include", "*/job.log"])
    return {"updated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "tokens": TOKENS, "lrs": [f"{lr:g}" for lr in LRS],
            "sizes": [{"key": s, "label": s.upper(), "theirs": THEIRS[s], "runs": [run(cache, s, lr) for lr in lrs(s)]} for s in SIZES]}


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
