#!/usr/bin/env python3
"""Print the three-run 4B RL -> 4B-prime OPD plan without submitting anything."""
from __future__ import annotations

import argparse
import json
import shlex

S3 = "s3://scale-ml/genai/rl-distill"
CODE_REF = "d7ad26b46c5951a32bf4a9d0c94f647522fbd03e"
IMAGE = "692474966980.dkr.ecr.us-west-2.amazonaws.com/scale_train/shared/training/tmp:20260829-002920.cd13c11a-e0f3-4f65-a74b-0e0c5d72d58a"
BATCH = ".scale_train_supervisors/qwen3-4b-prime-student-opd-20261105"
INIT = f"{S3}/qwen3-4b-base-distill-ckpts-v1/q1p7b-base-all-to-q4b-bs128-s1000-lr2e-6/global_step_1000/huggingface"
SDK_PYTHON = "/mnt/efs/jasonwei/.local/pipx/venvs/scaletrain-cli/bin/python"


def build_plan():
    runs = []
    for band, letter, teacher_step, teacher_score, reference_step, reference_score in [
        ("easy", "e", 500, 0.890625, 930, 0.8989583333333333),
        ("medium", "m", 510, 0.658125, 870, 0.6202083333333334),
        ("hard", "h", 560, 0.4116666666666667, 750, 0.31333333333333335),
    ]:
        name = f"q3-p4b-opd-{band}-20261105"
        spec = f"q4b{letter}-s{teacher_step}-to-q4b-init"
        tag = "p4b1000-pgk1-v1-20261105"
        base = f"{S3}/qwen3-4bp-student-opd-v1"
        state = f"{BATCH}/runs/{name}"
        checkpoint = f"{base}-full-checkpoints/{spec}-{tag}"
        artifact = f"{base}/{spec}-{tag}"
        teacher = f"{S3}/qwen3-4b-base-rl-full-checkpoints/qwen30b-{band}-es5/global_step_{teacher_step}/actor/huggingface"
        wandb_id = f"q3-opd-{spec}-{tag}-s42"
        env = {
            "CODE_REF": CODE_REF, "SPEC": spec, "RUN_TAG": tag, "S3_BASE": base,
            "INIT_MODEL_S3_URI": INIT, "JOB_NAME": name, "ALLOW_BORROWING": "true",
            "TOTAL_TRAINING_STEPS": "1000", "OPD_LR": "2e-6", "OPD_LR_WARMUP_STEPS": "20",
            "TEST_FREQ": "10", "SAVE_FREQ": "10", "EARLY_STOPPING_PATIENCE": "10",
            "EARLY_STOPPING_MIN_DELTA": "0.005", "EARLY_STOPPING_LEGACY_STATE_B64": "",
            "EARLY_STOPPING_RESET_PATIENCE_AT_STEP": "", "OFFLOAD": "False",
            "TEACHER_GPU_MEM_UTIL": "0.20", "VLLM_KV_CACHE_MEMORY_BYTES": "8589934592",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
        launch = ["env", *(f"{k}={v}" for k, v in env.items()), "bash",
                  "rl-distill-scripts/scale_train/launch_qwen3_onpolicy_distill.sh",
                  "--image", IMAGE, "--cluster", "eks", "--team", "egp",
                  "--product", "train.enterprise_rlvr"]
        supervisor = [
            SDK_PYTHON, f"{BATCH}/supervise_with_proxy.py", "--name", name,
            "--relaunch-on-cancel", "--relaunch-on-failure", "--max-relaunches", "200",
            "--quick-cancel-seconds", "300", "--max-quick-cancels", "3",
            "--failure-backoff-seconds", "900", "--max-failure-backoff-seconds", "0",
            "--launch-log", f"{state}/launch.log", "--monitor-log", f"{state}/monitor.log",
            "--state-file", f"{state}/state.json", "--stop-file", f"{state}/STOP",
            "--pod-log-dir", f"{state}/pod-logs", "--completion-s3-uri", checkpoint,
            "--max-completion-step", "1000", "--expected-completion-world-size", "4",
            "--completion-best-hf-s3-uri", artifact, "--", *launch,
        ]
        runs.append({
            "id": name, "status": "PREPARED_NOT_LAUNCHED", "difficulty": band,
            "student_init_s3_uri": INIT, "teacher_s3_uri": teacher,
            "teacher_rl_step": teacher_step, "teacher_validation_score": teacher_score,
            "direct_rl_reference": {
                "wandb_url": f"https://wandb.ai/rl-distill/DAPO/runs/q3-4b-{band}-p4b1000-es10-s42-v1",
                "best_step": reference_step, "best_validation_score": reference_score,
                "checkpoint_s3_uri": f"{S3}/qwen3-4b-base-rl-full-checkpoints/qwen30b-{band}-p4b1000-es10/global_step_{reference_step}/actor/huggingface",
            },
            "gpus": 4, "nodes": 1, "instance_type": "p5.48xlarge:4",
            "allow_borrowing": True, "priority": "high", "target_step": 1000,
            "seed": 42, "seed_scope": "Established data.seed convention",
            "fresh_optimizer": True, "env": env, "launch_argv": launch,
            "state_path": f"{state}/state.json", "checkpoint_s3_uri": checkpoint,
            "artifact_s3_uri": artifact, "wandb_run_id": wandb_id,
            "wandb_url": f"https://wandb.ai/rl-distill/DAPO/runs/{wandb_id}",
            "supervisor_session": f"rl-{name}", "janitor_session": f"ckpt-janitor-{name}",
            "janitor_argv": ["env", "AWS_PROFILE=ml-worker", "AWS_REGION=us-west-2",
                             ".venv/bin/python", "rl-distill-scripts/full_checkpoint_s3.py",
                             "cleanup-rolling", "--s3-uri", checkpoint],
            "janitor_worker_argv": ["python3", f"{BATCH}/rolling_janitor.py", "--run", name],
            "supervisor_argv": supervisor, "supervisor_command": shlex.join(supervisor),
        })
    return {
        "schema_version": 1, "status": "PREPARED_NOT_LAUNCHED", "launch_authorized": False,
        "experiment": "4B RL teacher -> pre-RL 4B-prime student: OPD v1 vs existing direct 4B-prime RL",
        "code_ref": CODE_REF, "code_s3_uri": f"{S3}/code/rl-distill-code-{CODE_REF[:8]}.tar.gz",
        "image": IMAGE, "run_count": 3, "total_requested_gpus_if_all_running": 12,
        "wandb": {"organization": "jwwei-carnegie-mellon-university-org", "entity": "rl-distill", "project": "DAPO"},
        "resources": {"cluster": "eks", "team": "egp", "product": "train.enterprise_rlvr",
                      "gpu_type": "H100", "borrowing_note": "Proposed true/high; pending user approval"},
        "dataset": {"repo": "JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k",
                    "revision": "be4dcd8b1fad7d5eb7bf721f0210baf78277aaa9",
                    "train_questions_per_band": 3000, "validation_questions_per_band": 300,
                    "validation_samples_per_question": 16, "bands": ["easy", "medium", "hard"]},
        "recipe": {"objective": "OPD v1 PG-k1, no task reward", "batch": "128 prompts x 1 student response",
                   "lr": 2e-6, "warmup_steps": 20, "max_response_tokens": 8192,
                   "temperature": 1.0, "advantage_clip": [-5, 5], "icepop_mask": [0.5, 2.0],
                   "max_steps": 1000, "early_stopping_patience": 10, "min_delta": 0.005,
                   "early_stopping_note": "10 consecutive validations without >0.5pp qualifying improvement; no RL-style miss tolerance",
                   "validation_and_permanent_save_every": 10, "rolling_full_state_save_every": 5},
        "evaluation": {"primary": "Compare new OPD against existing seed42 direct 4B-prime RL on the same band",
                       "checkpoint_selection": "Raw maximum validation mean@16; retain final separately",
                       "pass_at_k": [1, 2, 4, 8, 16, 32], "samples_per_question": 32,
                       "diagnostics": ["own-sample NLL", "response length", "truncation"],
                       "note": "Post-training evals are planned only; none submitted. Validation-selected scores are not independent test estimates."},
        "interpretation": "Controls model size and student initialization; does not erase pretraining history or equalize historical RL budgets/code. Historical 4B-prime hard RL was manually stopped around780, best750.",
        "recovery": "Use the prepared SDK/proxy supervisor. Preserve original job/W&B identity and complete model/Adam/scheduler/RNG/dataloader/stopping state; STOP overrides relaunch. Verify startup and all-rank permanent checkpoints after admission.",
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commands", action="store_true", help="Print supervisor commands; never execute them")
    args = parser.parse_args()
    plan = build_plan()
    if args.commands:
        print("# REVIEW ONLY. Execute after explicit launch approval, under the established tmux/logging wrapper.")
        for run in plan["runs"]:
            print(run["supervisor_command"])
    else:
        print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
