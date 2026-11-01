#!/usr/bin/env python3
"""Print the six-run plan; never upload, submit, or start a supervisor.

Default: JSON manifest. --commands: reviewable supervisor commands, to be executed
only after launch approval. Both modes are offline and ignore ambient recipe env.
"""

from __future__ import annotations

import argparse
import json
import shlex


S3_ROOT = "s3://scale-ml/genai/rl-distill"
STUDENT_INIT = (
    f"{S3_ROOT}/qwen3-0p6b-base-distill-ckpts-v1/"
    "q0p6b-base-all-to-q1p7b-bs128-s1000-lr2e-6/global_step_1000/huggingface"
)
CODE_REF = "a9c23926fee7bbb524ef888bb7067019cb4e314c"
IMAGE = (
    "692474966980.dkr.ecr.us-west-2.amazonaws.com/scale_train/shared/training/tmp:"
    "20260829-002920.cd13c11a-e0f3-4f65-a74b-0e0c5d72d58a"
)
SCRIPTS = "rl-distill-scripts/scale_train"
TEACHERS = {"easy": ("e", 470), "medium": ("m", 680), "hard": ("h", 910)}


def build_plan() -> dict:
    runs = []
    for arm in ("rl", "opd"):
        for band, (letter, step) in TEACHERS.items():
            name = f"q3-d06-1p7b-{arm}-{band}-v1"
            tag = "d06s1000-rl-es5-v1" if arm == "rl" else "d06s1000-pgk1-v1"
            base = f"{S3_ROOT}/qwen3-1p7b-d06s1000-{arm}-v1"
            env = {
                "CODE_REF": CODE_REF,
                "ST_IMAGE": IMAGE,
                "ST_CLUSTER": "eks",
                "ALLOW_BORROWING": "false",
                "INIT_MODEL_S3_URI": STUDENT_INIT,
                "RUN_TAG": tag,
                "S3_BASE": base,
                "SUPERVISOR_NAME": name,
                "JOB_NAME": name,
                "MAX_RELAUNCHES": "40",
                "INITIAL_JOB_ID": "",
                "SUP_TAG": "",
                "EARLY_STOPPING_RESET_PATIENCE_AT_STEP": "",
                "EARLY_STOPPING_LEGACY_STATE_B64": "",
            }
            if arm == "rl":
                env.update({
                    "QWEN_SIZE": "1.7b", "BAND": band,
                    "TOTAL_TRAINING_STEPS": "1000", "EARLY_STOPPING_PATIENCE": "5",
                    "MBS": "4", "PADDED_TOKENS": "8192",
                    "ROLLING_CHECKPOINT_ENABLED": "True", "ASYNC_CHECKPOINT_UPLOAD": "False",
                })
                supervisor = "start_qwen3_30b_a3b_medium_rl_supervisor.sh"
                ckpt = f"{base}-full-checkpoints/qwen30b-{band}-{tag}"
                artifacts = f"{base}/qwen3-1.7b-{band}-{tag}"
                wandb_id = f"q3-1.7b-{band}-{tag}-s42-v1"
                teacher = None
            else:
                spec = f"q1p7b{letter}-s{step}-to-q1p7b-init"
                env.update({
                    "SPEC": spec, "TOTAL_TRAINING_STEPS": "500",
                    "OPD_LR": "2e-6", "OPD_LR_WARMUP_STEPS": "20",
                    "EARLY_STOPPING_PATIENCE": "10", "EARLY_STOPPING_MIN_DELTA": "0.005",
                    "TEST_FREQ": "10", "SAVE_FREQ": "10",
                })
                supervisor = "start_qwen3_onpolicy_distill_supervisor.sh"
                ckpt = f"{base}-full-checkpoints/{spec}-{tag}"
                artifacts = f"{base}/{spec}-{tag}"
                wandb_id = f"q3-opd-{spec}-{tag}-s42"
                teacher = (
                    f"{S3_ROOT}/qwen3-1.7b-base-rl-full-checkpoints/"
                    f"qwen30b-{band}-es5/global_step_{step}/actor/huggingface"
                )
            command = ["env", *(f"{key}={value}" for key, value in env.items()),
                       "bash", f"{SCRIPTS}/{supervisor}"]
            runs.append({
                "id": f"{arm}-{band}", "arm": arm, "difficulty": band,
                "student_init_s3_uri": STUDENT_INIT, "teacher_s3_uri": teacher,
                "gpus": 2, "priority": "high", "allow_borrowing": False,
                "env": env, "supervisor_script": f"{SCRIPTS}/{supervisor}",
                "supervisor_session": f"rl-{name}", "janitor_session": f"ckpt-janitor-{name}",
                "checkpoint_s3_uri": ckpt, "artifact_s3_uri": artifacts, "wandb_run_id": wandb_id,
                "launch_command": shlex.join(command),
            })
    return {
        "schema_version": 1,
        "status": "PREPARED_NOT_LAUNCHED",
        "experiment": "qwen3-distilled-1p7b-rl-vs-opd-v1",
        "runtime_code_ref": CODE_REF,
        "dataset": {
            "repo": "JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k",
            "revision": "be4dcd8b1fad7d5eb7bf721f0210baf78277aaa9",
            "train_questions_per_band": 3000, "validation_questions_per_band": 300,
            "validation_samples_per_question": 16, "seed": 42,
        },
        "evaluation": {
            "checkpoint_selection": "audit raw validation mean@16 for its maximum; retain final checkpoint too",
            "best_hf_note": "OPD best_hf follows the 0.005 improvement threshold; raw maximum may differ slightly.",
            "offline_checkpoints": ["shared initialization", "each run's best", "each run's final"],
            "offline_samples_per_question": 32, "pass_at_k": [1, 2, 4, 8, 16, 32],
            "diagnostics": ["own-sample NLL (approximate entropy)", "response length", "truncation rate"],
            "note": "Offline evals require trained checkpoints; no eval jobs or watchers are started.",
        },
        "resources": {"cluster": "eks", "team": "egp", "product": "train.enterprise_rlvr",
                      "gpus_per_job": 2, "gpu_type": "H100", "gpus_if_all_six_concurrent": 12},
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commands", action="store_true", help="Print shell commands without executing them")
    args = parser.parse_args()
    plan = build_plan()
    if args.commands:
        print("# REVIEW ONLY: these commands submit jobs if executed. Nothing has been launched.")
        print("# Run from the repository root after approval and launcher commit/review.")
        for run in plan["runs"]:
            print(f"\n# {run['id']}: {run['supervisor_session']}")
            print(run["launch_command"])
    else:
        print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
