#!/usr/bin/env python3
"""Prepare the 36-run v2 optimizer-minibatch sweep; never submit jobs."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / ".scale_train_supervisors/qwen3-v2-batch-sweep-20261108"
DATASET = "JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2"
DATASET_REVISION = "c958fae5adcca989ce6e6eefbe033dc89b2ee12d"
MODELS = {
    "0.6b": {"repo": "Qwen/Qwen3-0.6B-Base", "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
             "gpus": 1, "batches": [256, 1024, 4096], "slug": "0p6b"},
    "1.7b": {"repo": "Qwen/Qwen3-1.7B-Base", "revision": "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
             "gpus": 2, "batches": [128, 512, 2048], "slug": "1p7b"},
    "4b": {"repo": "Qwen/Qwen3-4B-Base", "revision": "906bfd4b4dc7f14ee4320094d8b41684abff8539",
           "gpus": 4, "batches": [64, 256, 1024], "slug": "4b"},
}
BANDS = {"easy": [6, 8], "medium": [4, 5], "hard": [2, 3], "very_hard": [1, 1]}
CODE_FILES = [
    "dapo/validation_early_stopping.py",
    "rl-distill-scripts/scale_train/run_gemma4_pt_deepscaler_4of4strict_rl.sh",
    "rl-distill-scripts/run_dapo_rl.sh",
    "rl-distill-scripts/data/prepare_deepscaler_qwen3_30b_difficulty_v2_rl_data.py",
    "rl-distill-scripts/data/prepare_deepscaler_qwen3_30b_difficulty_rl_data.py",
]


def build(optimizer_minibatches=2):
    previous = json.loads((ROOT / ".scale_train_supervisors/qwen3-base-rl-seeds-20261104/plan.json").read_text())
    template = next(r["env"] for r in previous["runs"] if r["size"] == "1.7b")
    runs = []
    for size, model in MODELS.items():
        for batch in model["batches"]:
            rollout_batch = batch * optimizer_minibatches
            prompts = rollout_batch // 16
            for band in BANDS:
                rid = f"q3-{model['slug']}-v2-{band}-mb{batch}-g16-s42"
                env = deepcopy(template)
                env.pop("CODE_S3_URI", None)
                env.update({
                    "GEMMA4_MODEL": model["repo"], "GEMMA4_MODEL_REVISION": model["revision"],
                    "DIFFICULTY_DATASET_SOURCE": "qwen3_30b_bands_v2", "DIFFICULTY_DATASET": band,
                    "DATA_SEED": "42", "TRAIN_PROMPT_BSZ": str(prompts), "GEN_PROMPT_BSZ": str(prompts),
                    "TRAIN_PROMPT_MINI_BSZ": str(prompts // optimizer_minibatches), "N_RESP_PER_PROMPT": "16",
                    "ENABLE_FILTER_GROUPS": "False", "TOTAL_TRAINING_STEPS": "1000",
                    "TOTAL_TRAIN_EPOCHS": "1000",
                    "EARLY_STOPPING_PATIENCE": "15", "EARLY_STOPPING_MISS_TOLERANCE": "0.0",
                    "EARLY_STOPPING_MIN_DELTA": "0.0", "EARLY_STOPPING_EQUAL_RESETS_PATIENCE": "True",
                    "EARLY_STOPPING_ENABLED": "True", "EARLY_STOPPING_INCLUDE_INITIAL_VALIDATION": "True",
                    "MICRO_BATCH_SIZE_PER_GPU": "4", "MAX_PADDED_TOKENS_PER_MICROBATCH": "8192",
                    "RUN_SLOT": rid, "RUN_NAME_SUFFIX": f"v2-mb{batch}-rb{rollout_batch}-g16-es15-equal-20261108",
                    "EXP_NAME": f"Qwen3-{size.upper()} Base RL | v2 {band} | minibatch {batch} | rollout {rollout_batch} / {prompts} prompts x 16 | {optimizer_minibatches} minibatches | seed 42",
                    "WANDB_RUN_ID": rid + "-20261108", "WANDB_ENTITY": "rl-distill", "PROJECT_NAME": "DAPO",
                    "FULL_CHECKPOINT_S3_URI": f"s3://scale-ml/genai/rl-distill/qwen3-v2-batch-sweep-20261108/checkpoints/{rid}",
                    "RUN_ARTIFACT_S3_URI": f"s3://scale-ml/genai/rl-distill/qwen3-v2-batch-sweep-20261108/artifacts/{rid}",
                })
                assert rollout_batch == prompts * 16 and prompts % optimizer_minibatches == 0
                assert batch % model["gpus"] == 0
                assert (batch // model["gpus"]) % 4 == 0
                runs.append({
                    "id": rid, "status": "PLANNED_NOT_LAUNCHED", "launch_authorized": False,
                    "size": size, "model": model["repo"], "model_revision": model["revision"], "difficulty": band,
                    "seed": 42, "seed_scope": "data.seed, matching the existing experiment convention",
                    "total_response_batch": rollout_batch, "prompt_batch": prompts, "responses_per_prompt": 16,
                    "optimizer_minibatches_per_rollout_step": optimizer_minibatches,
                    "optimizer_response_batch": batch,
                    "max_optimizer_updates": 1000 * optimizer_minibatches,
                    "max_steps": 1000, "max_training_responses": rollout_batch * 1000,
                    "max_training_prompt_presentations": prompts * 1000,
                    "gpus": model["gpus"], "nodes": 1, "instance_type": f"p5.48xlarge:{model['gpus']}",
                    "allow_borrowing": size != "4b", "priority": "high", "env": env,
                    "runtime_entrypoint": "run_gemma4_pt_deepscaler_4of4strict_rl.sh",
                    "hydra_overrides": ["actor_rollout_ref.actor.ppo_epochs=1"],
                    "checkpoint_s3_uri": env["FULL_CHECKPOINT_S3_URI"],
                    "artifact_s3_uri": env["RUN_ARTIFACT_S3_URI"],
                    "wandb_run_id": env["WANDB_RUN_ID"],
                    "state_path": str((HERE / "runs" / rid / "state.json").relative_to(ROOT)),
                })
    assert len(runs) == 36 and len({r["id"] for r in runs}) == 36
    return {
        "created_at": datetime.now(timezone.utc).isoformat(), "status": "PLANNED_NOT_LAUNCHED",
        "launch_authorized": False, "run_count": len(runs), "training": "Direct DAPO/GRPO from original base weights",
        "dataset": {"repo": DATASET, "revision": DATASET_REVISION, "bands": BANDS,
                    "train_questions_per_band": 3000, "validation_questions_per_band": 300,
                    "validation_samples_per_question": 16, "fixed_splits_across_all_runs": True},
        "early_stopping": {"metric": "val-core/math/acc/mean@16", "validation_every_steps": 10,
                           "patience": 15, "miss_tolerance": 0.0, "equal_resets_patience": True,
                           "baseline_validation_at_step_zero": True,
                           "rule": "Stop after 15 consecutive scores strictly below the all-time best; ties/new maxima reset misses",
                           "equal_checkpoint_selection": "Keep the earliest checkpoint attaining the best score"},
        "optimizer_minibatches_per_rollout_step": optimizer_minibatches,
        "common_recipe": {"actor_lr": 1e-6, "warmup_steps": 20, "ppo_epochs": 1,
                          "temperature": 1.0, "top_p": 1.0, "top_k": -1,
                          "max_response_tokens": 8192, "max_prompt_tokens": 4096,
                          "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "loss_aggregation": "token-mean",
                          "entropy_coefficient": 0.0, "kl_regularization": False, "filter_groups": False,
                          "overlong_buffer_tokens": 2048, "token_tis_threshold": 2.0},
        "checkpointing": {"rolling_every_steps": 5, "permanent_every_steps": 10,
                          "resume": "model, Adam, scheduler, RNG, dataloader cursor and early-stopping history",
                          "automatic_preemption_recovery": True, "best_hf_export_on_completion": True},
        "wandb": {"organization": "jwwei-carnegie-mellon-university-org", "entity": "rl-distill", "project": "DAPO"},
        "proposed_scheduling": {"borrowing_by_model": {"0.6b": True, "1.7b": True, "4b": False}, "priority": "high",
                                "gpus_if_all_concurrent": sum(r["gpus"] for r in runs),
                                "note": "Authorized allocation; actual concurrency depends on admission"},
        "assumptions_for_review": [
            "The requested stopping phrase is interpreted as WITHOUT a new maximum or equal maximum for 15 validations.",
            "One seed (42) per cell gives 36 total runs.",
            "Final user clarification: original values are optimizer minibatch sizes; rollout batches are twice those values.",
            "User authorized 4B borrowing false, smaller models borrowing true; high priority and 1/2/4 H100 per run.",
        ],
        "comparison": "Original numbers denote optimizer-minibatch responses. Report score versus rollout steps AND sampled responses/tokens/FLOPs; largest batch sees 16x more responses at matched steps.",
        "final_eval_proposal": {"responses_per_question": 32, "questions_per_band": 300,
                                "checkpoint": "highest validation score; earliest on ties",
                                "run_count": 36, "launch_authorized": False},
        "code_files_sha256": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE_FILES},
        "before_launch": ["Record user launch authorization", "Package and pin the current v2/tie-reset code artifact",
                          "CPU configuration/data checks", "Attach existing full-state recovery and monitoring supervisors",
                          "Verify finite first update and full checkpoint on each resource layout after authorized startup"],
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizer-minibatches", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    plan = build(args.optimizer_minibatches)
    HERE.mkdir(parents=True, exist_ok=True)
    previous_path = HERE / "plan.json"
    if previous_path.exists():
        previous = json.loads(previous_path.read_text())
        if previous.get("launch_authorized"):
            raise RuntimeError("Refusing to overwrite an authorized launch plan")
        current_ids = {r["id"] for r in plan["runs"]}
        for old in previous["runs"]:
            if old["id"] not in current_ids:
                (HERE / "configs" / (old["id"] + ".json")).unlink(missing_ok=True)
    for run in plan["runs"]:
        folder = HERE / "configs"
        folder.mkdir(exist_ok=True)
        (folder / (run["id"] + ".json")).write_text(json.dumps(run, indent=2) + "\n")
    (HERE / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({"plan": str(HERE / "plan.json"), "runs": len(plan["runs"]),
                      "launch_authorized": False, "gpus_if_all_concurrent": plan["proposed_scheduling"]["gpus_if_all_concurrent"]}))


if __name__ == "__main__":
    main()
