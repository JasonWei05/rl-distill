#!/usr/bin/env python3
"""Launch the two authorized 14B-easy@300 OPD runs after their one-step checks.

Both students stay borrowing false / high priority. A verified checkpoint, finite
training metrics and successful worker exit are required before full training.
"""

import fcntl
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

from run_qwen3_4bp_opd_followup import BASE, ROOT, checkpoints, launch_environment, log, write_state

CODE_REF = "a4626fec"
STATE_DIR = ROOT / ".scale_train_supervisors/q3-opd-14b-easy-promotion"
STUDENTS = {"q1p7b": ("Qwen/Qwen3-1.7B-Base", 2), "q4b": ("Qwen/Qwen3-4B-Base", 4)}


def check_training_metrics(lines):
    for line in reversed(lines):
        if not re.search(r"\bstep:1 - ", line):
            continue
        values = {}
        for key in ["actor/distillation/loss", "actor/grad_norm", "response_length/mean"]:
            match = re.search(re.escape(key) + r":(?:np\.float64\()?([0-9.eE+-]+)", line)
            if not match:
                raise ValueError(f"missing or non-finite canary metric: {key}")
            values[key] = float(match[1])
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("non-finite canary training metric")
        if values["actor/grad_norm"] <= 0 or values["response_length/mean"] <= 0:
            raise ValueError("canary must have nonzero gradients and response tokens")
        return values
    return None


def canary_ready(student):
    model, gpus = STUDENTS[student]
    spec = f"q14be-s300-to-{student}-base"
    tag = "pgk1-base-v1-canary"
    prefix = f"{BASE}/qwen3-opd-full-checkpoints/{spec}-{tag}"
    receipt = checkpoints.read_run_completion_receipt(prefix)
    if receipt is None:
        return None
    checkpoints.check_run_completion_at_most(
        s3_uri=prefix, max_step=1, expected_world_size=gpus, model=model,
        difficulty="easy", seed=42, wandb_run_id=f"q3-opd-{spec}-{tag}-s42",
        hf_repo=receipt["hf_repo"],
    )
    if checkpoints.check_best_hf_export(f"{BASE}/qwen3-opd/{spec}-{tag}") is None:
        return None
    sup = ROOT / f".scale_train_supervisors/q3-opd-{spec}-{tag}"
    state = json.loads((sup / "state.json").read_text())
    env = dict(os.environ)
    env.pop("AWS_PROFILE", None)
    pods = json.loads(subprocess.check_output(
        ["kubectl", "get", "pods", "-n", "train", "-l", f"scaletrain/job_id={state['job_id']}", "-o", "json"],
        env=env, text=True, timeout=30,
    ))["items"]
    if not pods or any(p["status"]["phase"] != "Succeeded" for p in pods):
        return None
    for path in sorted((sup / "pod-logs").glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True):
        if state["job_id"] not in path.name:
            continue
        metrics = check_training_metrics(path.read_text(errors="replace").splitlines())
        if metrics is not None:
            return {"job_id": state["job_id"], "metrics": metrics, "checkpoint_uri": prefix}
    return None


def main():
    os.environ["AWS_PROFILE"] = "ml-worker"
    os.environ.setdefault("AWS_DEFAULT_REGION", "us-west-2")
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with (STATE_DIR / "watcher.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = STATE_DIR / "state.json"
        state = json.loads(path.read_text()) if path.exists() else {s: {"status": "waiting_for_canary"} for s in STUDENTS}
        write_state(path, state)
        while not (STATE_DIR / "STOP").exists():
            for student, entry in state.items():
                if entry["status"] == "supervised":
                    continue
                spec = f"q14be-s300-to-{student}-base"
                sup = ROOT / f".scale_train_supervisors/q3-opd-{spec}-pgk1-base-v1"
                if (sup / "STOP").exists():
                    log(f"{student}: full run has STOP; leaving stopped")
                    continue
                if (sup / "state.json").exists():
                    entry.update(status="supervised", supervisor=str(sup))
                    write_state(path, state)
                    continue
                try:
                    if entry["status"] == "launching":
                        raise RuntimeError("previous submission outcome uncertain; inspect before retrying")
                    result = canary_ready(student)
                    if result is None:
                        log(f"{student}: waiting for successful one-step canary")
                        continue
                    env = launch_environment("easy", CODE_REF)
                    env["SPEC"] = spec
                    entry.update(status="launching", canary=result, launch_env=env)
                    write_state(path, state)
                    subprocess.run(
                        ["bash", "rl-distill-scripts/scale_train/start_qwen3_onpolicy_distill_supervisor.sh"],
                        cwd=ROOT, env={**os.environ, **env}, check=True, timeout=60,
                    )
                    entry.update(status="supervised", supervisor=str(sup))
                    write_state(path, state)
                    log(f"{student}: canary passed; started cap500 OPD v1, borrowing=false, priority=high")
                except Exception as exc:
                    log(f"{student}: {type(exc).__name__}: {exc}; no new launch")
            if all(e["status"] == "supervised" for e in state.values()):
                return
            time.sleep(60)


if __name__ == "__main__":
    main()
