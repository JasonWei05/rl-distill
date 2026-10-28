#!/usr/bin/env python3
"""Start each 4B'-RL -> 1.7B-base OPD v1 run after verified teacher completion.

Run in tmux with .venv/bin/python. --once --dry-run only inspects readiness.
The persistent state and exclusive lock prevent duplicate submissions on restart.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rl-distill-scripts"))
import full_checkpoint_s3 as checkpoints

BASE = "s3://scale-ml/genai/rl-distill"
RUN_TAG = "pgk1-base-v1"
TEACHERS = {"easy": "q4bpe", "medium": "q4bpm", "hard": "q4bph"}
STATE_DIR = ROOT / ".scale_train_supervisors/q3-opd-4bp-followup"


def log(message):
    print(f"{datetime.now(timezone.utc).isoformat()} {message}", flush=True)


def write_state(path, state):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def teacher_ready(band):
    ckpt = f"{BASE}/qwen3-4b-base-rl-full-checkpoints/qwen30b-{band}-p4b1000-es10"
    artifact = f"{BASE}/qwen3-4b-base-rl/qwen3-4b-{band}-p4b1000-es10"
    receipt = checkpoints.read_run_completion_receipt(ckpt)
    if receipt is None:
        return None
    checkpoints.check_run_completion_at_most(
        s3_uri=ckpt, max_step=1000, expected_world_size=4,
        model="Qwen/Qwen3-4B-Base", difficulty=band, seed=42,
        wandb_run_id=f"q3-4b-{band}-p4b1000-es10-s42-v1", hf_repo=receipt["hf_repo"],
    )
    export = checkpoints.check_best_hf_export(artifact)
    if export is None:
        return None
    outcome = export["run_outcome"]
    if outcome["final_step"] != receipt["checkpoint_step"]:
        return None  # Publication from an earlier, extended run is not sufficient.
    if outcome["stop_reason"] not in {"max_steps", "early_stopping"}:
        raise ValueError(f"unexpected teacher stop reason: {outcome['stop_reason']}")
    if not 0 < outcome["best_step"] <= outcome["final_step"]:
        raise ValueError("teacher has no trained best checkpoint")
    if export["best_step"] != outcome["best_step"]:
        raise ValueError("teacher best-step metadata mismatch")
    return {"checkpoint_uri": ckpt, "teacher_uri": f"{artifact}/best_hf", **outcome}


def launch_environment(band, code_ref):
    return {
        "CODE_REF": code_ref, "SPEC": f"{TEACHERS[band]}-to-q1p7b-base",
        "RUN_TAG": RUN_TAG, "TOTAL_TRAINING_STEPS": "500",
        "S3_BASE": f"{BASE}/qwen3-opd", "SUP_TAG": "",
        "OPD_LR": "2e-6", "OPD_LR_WARMUP_STEPS": "20",
        "TEST_FREQ": "10", "SAVE_FREQ": "10",
        "EARLY_STOPPING_PATIENCE": "10", "EARLY_STOPPING_MIN_DELTA": "0.005",
        "EARLY_STOPPING_RESET_PATIENCE_AT_STEP": "", "EARLY_STOPPING_LEGACY_STATE_B64": "",
        "ALLOW_BORROWING": "false", "MAX_RELAUNCHES": "200",
        "FAILURE_BACKOFF_SECONDS": "3600", "MAX_FAILURE_BACKOFF_SECONDS": "3600",
    }


def process_band(band, state, path, dry_run=False):
    entry = state["bands"].setdefault(band, {"status": "waiting_for_teacher"})
    if entry["status"] == "supervised":
        return
    env = launch_environment(band, state["code_ref"])
    name = f"q3-opd-{env['SPEC']}"
    sup = ROOT / f".scale_train_supervisors/{name}-{RUN_TAG}"
    if (sup / "STOP").exists():
        log(f"{band}: STOP exists; leaving student stopped")
        return
    if (sup / "state.json").exists() or subprocess.run(
        ["tmux", "has-session", "-t", f"=rl-{name}"], capture_output=True
    ).returncode == 0:
        entry.update(status="supervised", supervisor=str(sup))
        if not dry_run:
            write_state(path, state)
        log(f"{band}: existing student supervisor; no duplicate launch")
        return
    if entry["status"] == "launching":
        raise RuntimeError(f"{band}: previous launch outcome uncertain; inspect before retrying")
    teacher = teacher_ready(band)
    if teacher is None:
        log(f"{band}: waiting for RL completion and verified best_hf")
        return
    entry.update(teacher=teacher, launch_env=env)
    log(f"{band}: teacher finished at {teacher['final_step']}, best {teacher['best_step']}; OPD v1 ready")
    if dry_run:
        log(json.dumps(env, sort_keys=True))
        return
    entry["status"] = "launching"
    write_state(path, state)  # Record intent before starting a process that can submit.
    subprocess.run(
        ["bash", "rl-distill-scripts/scale_train/start_qwen3_onpolicy_distill_supervisor.sh"],
        cwd=ROOT, env={**os.environ, **env}, check=True, timeout=60,
    )
    entry.update(status="supervised", supervisor=str(sup))
    write_state(path, state)
    log(f"{band}: started rl-{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    os.environ["AWS_PROFILE"] = "ml-worker"
    os.environ.setdefault("AWS_DEFAULT_REGION", "us-west-2")
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with (STATE_DIR / "watcher.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = STATE_DIR / "state.json"
        state = json.loads(path.read_text()) if path.exists() else {
            "code_ref": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "bands": {band: {"status": "waiting_for_teacher"} for band in TEACHERS},
        }
        if not args.dry_run:
            write_state(path, state)
        log(f"watching 4B' RL -> 1.7B base; code={state['code_ref']}; dry_run={args.dry_run}")
        while not (STATE_DIR / "STOP").exists():
            for band in TEACHERS:
                try:
                    process_band(band, state, path, args.dry_run)
                except Exception as exc:
                    log(f"{band}: {type(exc).__name__}: {exc}; no new launch")
            if args.once or all(x["status"] == "supervised" for x in state["bands"].values()):
                return
            time.sleep(60)


if __name__ == "__main__":
    main()
