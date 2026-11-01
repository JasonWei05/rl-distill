#!/usr/bin/env python3
"""Prepare completed-run evals; --launch --watch starts them once training finishes.

This controller only owns the six d06 evaluation jobs. Training supervisors are
untouched. An existing launch intent without a live supervisor requires review,
so a controller restart cannot silently submit a duplicate job.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from qwen3_eval_manifest import load_tasks

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / ".scale_train_supervisors/d06-grid-20261101"
PLAN = ROOT / "rl-distill-scripts/docs/QWEN3_DISTILLED_1P7B_RL_VS_OPD.plan.json"
EVAL_ROOT = "s3://scale-ml/genai/rl-distill/qwen3-1p7b-d06s1000-evals-v1"
EVAL_CODE_REF = "0773a137"
VAL = "val-core/math/acc/mean@16"
# Confirmed from the live d06 worker logs and W&B API. Historical controls remain in rl-distill.
WANDB_ENTITY = "egarcial-cmu"


def read_json(s3, uri):
    bucket, key = uri[5:].split("/", 1)
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    except Exception as error:
        if getattr(error, "response", {}).get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def completed_step(run, receipt, best_hf):
    if receipt is None or best_hf is None:
        return None
    expected = {"protocol": "gemma4_rl_run_complete_v1", "status": "complete",
                "checkpoint_s3_uri": run["checkpoint_s3_uri"], "checkpoint_world_size": 2,
                "wandb_run_id": run["wandb_run_id"], "difficulty": run["difficulty"], "seed": 42}
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("training receipt identity mismatch")
    step = receipt.get("checkpoint_step")
    if type(step) is not int or not 1 <= step <= int(run["env"]["TOTAL_TRAINING_STEPS"]):
        raise ValueError("invalid completed step")
    if (best_hf.get("protocol") != "gemma4_rl_best_hf_v1" or best_hf.get("status") != "complete"
            or best_hf.get("checkpoint_s3_uri") != run["artifact_s3_uri"] or best_hf.get("final_step") != step):
        raise ValueError("best-HF completion identity mismatch")
    return step


def select_tasks(run, final_step, history):
    rows = {int(r["_step"]): float(r[VAL]) for r in history if r.get(VAL) is not None}
    expected = set(range(0, final_step + 1, 10)) | {final_step}
    if not expected <= rows.keys():
        raise ValueError(f"validation history incomplete: missing {sorted(expected - rows.keys())}")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in rows.values()):
        raise ValueError("invalid validation accuracy")
    best = min(expected, key=lambda step: (-rows[step], step))
    tasks = []
    for step, role in [(best, "best"), (final_step, "final")]:
        source = (run["student_init_s3_uri"] if step == 0 else
                  f"{run['checkpoint_s3_uri']}/global_step_{step}/actor/huggingface")
        existing = next((t for t in tasks if t["source"] == "s3:" + source), None)
        if existing:
            existing["roles"].append(role)
        else:
            tasks.append({"name": f"{run['id']}-s{step}", "band": run["difficulty"],
                          "source": "s3:" + source, "roles": [role]})
    if run["teacher_s3_uri"]:
        tasks.append({"name": f"original-1p7b-rl-{run['difficulty']}", "band": run["difficulty"],
                      "source": "s3:" + run["teacher_s3_uri"], "roles": ["teacher", "original_base_rl"]})
    return {"schema_version": 1, "run": run["id"], "wandb_path": f"{WANDB_ENTITY}/DAPO/{run['wandb_run_id']}",
            "best_step": best, "best_mean_at_16": rows[best],
            "final_step": final_step, "validation_history": [{"step": s, "mean_at_16": rows[s]} for s in sorted(expected)],
            "tasks": tasks}


def verify_export(s3, source):
    uri = source.removeprefix("s3:").rstrip("/")
    step_root = uri.removesuffix("/actor/huggingface") if uri.endswith("/actor/huggingface") else uri.removesuffix("/huggingface")
    receipt = read_json(s3, step_root + "/_REMOTE_COMPLETE.json")
    if receipt is None or receipt.get("global_step") != int(step_root.rsplit("_", 1)[1]):
        raise ValueError(f"missing or invalid export receipt: {uri}")
    hf_prefix = uri[len(step_root) + 1:] + "/"
    files = {f["path"][len(hf_prefix):]: f["size"] for f in receipt["files"] if f["path"].startswith(hf_prefix)}
    if not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= files.keys() or not any(f.endswith(".safetensors") for f in files):
        raise ValueError(f"incomplete HF export: {uri}")
    bucket, prefix = uri[5:].split("/", 1)
    for name, size in files.items():
        if s3.head_object(Bucket=bucket, Key=prefix + "/" + name)["ContentLength"] != size:
            raise ValueError(f"export size mismatch: {uri}/{name}")


def supervisor_command(run, manifest, manifest_uri, digest, state_dir):
    out = f"{EVAL_ROOT}/{run['id']}"
    name = f"q3-d06-eval-{run['id']}-v1"
    command = [sys.executable, str(ROOT / "rl-distill-scripts/scale_train/supervise_borrowing_job.py"),
               "--name", name, "--relaunch-on-failure", "--relaunch-on-cancel", "--max-relaunches", "40",
               "--failure-backoff-seconds", "900", "--quick-cancel-seconds", "300", "--max-quick-cancels", "3",
               "--launch-log", str(state_dir / "launch.log"), "--monitor-log", str(state_dir / "monitor.log"),
               "--state-file", str(state_dir / "state.json"), "--stop-file", str(state_dir / "STOP"),
               "--pod-log-dir", str(state_dir / "pod-logs")]
    for task in manifest["tasks"]:
        command += ["--completion-marker-s3-uri", f"{out}/{task['name']}/{task['band']}/summary.json"]
    extras = f"EVAL_S3={out},EVAL_TP=1,EVAL_OWN_NLL=true,EVAL_TASK_MANIFEST_S3_URI={manifest_uri},EVAL_TASK_MANIFEST_SHA256={digest}"
    command += ["--", "env", f"CODE_REF={EVAL_CODE_REF}", "GPUS=2", "ALLOW_BORROWING=false", "EVAL_N=32",
                f"JOB_NAME={name}", f"EXTRA_ENV_VARS={extras}", "bash",
                str(ROOT / "rl-distill-scripts/scale_train/launch_qwen3_passk32_evals_st.sh"),
                "--image", run["env"]["ST_IMAGE"], "--cluster", "eks"]
    return command


def summaries_complete(s3, run, manifest):
    for task in manifest["tasks"]:
        summary = read_json(s3, f"{EVAL_ROOT}/{run['id']}/{task['name']}/{task['band']}/summary.json")
        if summary is None:
            return False
        if (summary.get("source") != task["source"] or summary.get("band") != task["band"]
                or summary.get("questions") != 300 or summary.get("n") != 32 or not summary.get("own_nll")
                or not {"1", "2", "4", "8", "16", "32"} <= summary.get("pass_at_k", {}).keys()):
            raise ValueError("evaluation summary identity/protocol mismatch")
        scores = [summary["pass_at_k"][str(k)] for k in (1, 2, 4, 8, 16, 32)]
        nll = summary["own_nll"]
        if (any(not math.isfinite(v) or not 0 <= v <= 100 for v in scores) or scores != sorted(scores)
                or nll.get("tokens", 0) <= 0 or nll.get("sequences", 0) <= 0
                or not math.isfinite(nll.get("nll_per_token", float("nan")))):
            raise ValueError("invalid evaluation metrics")
    return True


def process_run(run, s3, get_history, launch):
    state_dir = ROOT / f".scale_train_supervisors/q3-d06-eval-{run['id']}-v1"
    manifest_path = state_dir / "tasks.json"
    session = f"rl-q3-d06-eval-{run['id']}-v1"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        final = completed_step(run, read_json(s3, run["checkpoint_s3_uri"] + "/run_complete.json"),
                               read_json(s3, run["artifact_s3_uri"] + "/best_hf/_REMOTE_COMPLETE.json"))
        if final is None:
            return "WAITING_TRAINING"
        manifest = select_tasks(run, final, get_history(run["wandb_run_id"]))
        for task in manifest["tasks"]:
            verify_export(s3, task["source"])
        state_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    load_tasks(manifest_path, digest)
    if summaries_complete(s3, run, manifest):
        return "EVAL_COMPLETE"
    if subprocess.run(["tmux", "has-session", "-t", "=" + session], capture_output=True).returncode == 0:
        return "EVAL_SUPERVISED"
    if (state_dir / "launch_intent.json").exists() or (state_dir / "state.json").exists():
        return "NEEDS_REVIEW_EXISTING_EVAL"
    manifest_uri = f"{EVAL_ROOT}/manifests/{run['id']}-{digest}.json"
    command = supervisor_command(run, manifest, manifest_uri, digest, state_dir)
    (state_dir / "supervisor_command.json").write_text(json.dumps(command, indent=2) + "\n")
    if not launch:
        return "EVAL_READY_NOT_LAUNCHED"
    for task in manifest["tasks"]:
        verify_export(s3, task["source"])
    bucket, key = manifest_uri[5:].split("/", 1)
    s3.put_object(Bucket=bucket, Key=key, Body=manifest_path.read_bytes(), ContentType="application/json")
    (state_dir / "pod-logs").mkdir(exist_ok=True)
    (state_dir / "launch_intent.json").write_text(json.dumps({"manifest_sha256": digest,
        "at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "command": command}, indent=2) + "\n")
    shell = shlex.join(command) + " >> " + shlex.quote(str(state_dir / "supervisor.out")) + " 2>&1"
    env = os.environ.copy()
    env.pop("AWS_PROFILE", None)
    subprocess.run(["tmux", "new-session", "-d", "-c", str(ROOT), "-s", session, shell], env=env, check=True)
    return "EVAL_SUPERVISOR_STARTED"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--watch", action="store_true", help="Recheck every 60 seconds")
    args = parser.parse_args()
    import boto3
    from botocore.config import Config
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    s3 = boto3.Session(profile_name="ml-worker").client("s3", config=Config(connect_timeout=10, read_timeout=20, retries={"max_attempts": 2}))
    GRID.mkdir(parents=True, exist_ok=True)
    lock = (GRID / "eval_watcher.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads(PLAN.read_text())
    api = None

    def history(run_id):
        nonlocal api
        if api is None:
            import wandb
            api = wandb.Api(timeout=60)
        return api.run(f"{WANDB_ENTITY}/DAPO/{run_id}").history(keys=[VAL], samples=100000, pandas=False)

    previous = None
    while True:
        states = {}
        for run in plan["runs"]:
            try:
                states[run["id"]] = process_run(run, s3, history, args.launch)
            except Exception as error:
                states[run["id"]] = f"NEEDS_REVIEW: {type(error).__name__}: {error}"
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        payload = {"observed_at": now, "launch_enabled": args.launch, "wandb_entity": WANDB_ENTITY, "runs": states}
        temporary = GRID / "eval_watcher_state.tmp"
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(GRID / "eval_watcher_state.json")
        if states != previous:
            print(json.dumps(payload), flush=True)
            previous = states
        if not args.watch or all(value == "EVAL_COMPLETE" for value in states.values()):
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
