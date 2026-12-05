"""The band RL lr sweep's page (rl_band_plan.py): per (band, model) the 4 lrs' validation pass@1 on the band's 300 val
puzzles (every 10 steps, S3 best.json) and their training curves (W&B: train score, response length, entropy).

    python reports/rlb_report.py --cache CACHE --html /tmp/synth/rlb.html [--note "..."] [--findings FILE]

--cache is the page's own mirror of the runs' records (synced with --delete).
"""
import argparse
import os
import sys
import time

import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from files import read_json
from plans.rl_band_plan import BANDS, LRS, MINIBATCHES, N, PROMPTS, STEPS, run_name
from report import S3, aws
from reports.curves import write_page
from reports.rls_report import PERCENT, wandb_curves

WANDB = "rl-distill/synth-chess-rlb2"
GROUPS = (("score", "length", "entropy", "step_s"), ("mixed", "all_zero", "all_one"))  # these runs log the group fractions only from their resume on


def run(api, root, band, size, lr):
    name = run_name(size, lr)
    d = os.path.join(root, f"chess_rlb_{band}", "rl2", name)
    get = lambda f: read_json(os.path.join(d, f)) if os.path.exists(os.path.join(d, f)) else None
    best, done, stopped = get("best.json"), get("COMPLETE.json"), get("STOPPED.json")
    started = os.path.exists(os.path.join(d, "job.log"))
    curves = wandb_curves(api, f"{WANDB}/rlb2-{band}-{name}", GROUPS) if best else {}
    step_s = curves.get("step_s", [])
    last = curves.get("score", [[0]])[-1][0] if curves.get("score") else (best["history"][-1][0] if best else 0)
    return {"lr": f"{lr:g}", "status": ("early stop" if done["reason"] == "early_stop" else "done") if done else "stopped" if stopped else "running" if best else "starting" if started else "queued",
            "val": [[s, 100 * v] for s, v in best["history"]] if best else [],
            "val4": [[s, 100 * v] for s, v in best.get("previous", {}).get("history", [])] if best else [],
            "best4": [best["previous"]["best_step"], 100 * best["previous"]["best_value"]] if best and "previous" in best else None,
            "best": [best["best_step"], 100 * best["best_value"]] if best else None, "step": last,
            "step_s": sum(v for _, v in step_s[-20:]) / len(step_s[-20:]) if step_s else None,
            "train": {k: ([[s, 100 * v] for s, v in c] if k in PERCENT else c) for k, c in curves.items() if k != "step_s"}}


def collect(cache):
    for band in BANDS:
        aws(["aws", "s3", "sync", "--delete", "--only-show-errors", f"{S3}/runs/chess_rlb_{band}/rl2",
             os.path.join(cache, f"chess_rlb_{band}", "rl2"), "--exclude", "*", "--include", "*/best.json",
             "--include", "*/COMPLETE.json", "--include", "*/STOPPED.json", "--include", "*/job.log"])
    api = wandb.Api()
    return {"updated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "steps": STEPS, "lrs": [f"{x:g}" for x in LRS],
            "panels": [{"band": band.upper(), "size": size.upper(), "prompts": PROMPTS[size],
                        "rollouts": PROMPTS[size] * N, "runs": [run(api, cache, band, size, lr) for lr in LRS]}
                       for band in BANDS for size in PROMPTS]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="this page's mirror of the runs' records (synced with --delete)")
    ap.add_argument("--html", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--findings")
    a = ap.parse_args(argv)
    data = {**collect(a.cache), "note": a.note, "minibatches": MINIBATCHES, "n": N,
            "findings": [x for x in open(a.findings).read().splitlines() if x.strip()] if a.findings else []}
    write_page("rlb_report.html", a.html, data)


if __name__ == "__main__":
    main()
