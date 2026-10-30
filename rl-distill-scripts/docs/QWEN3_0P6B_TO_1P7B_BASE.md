# Qwen3 0.6B base to 1.7B base matching experiment

Approved 2026-10-30: one off-policy base-to-base distillation over easy, medium, and hard,
followed by matching evaluations. No RL follow-up is authorized by this launch.

First two-GPU job: `job_dbhv389ir1lg07nil9fg` (submitted 2026-10-30 01:23:45 UTC).
It failed before trace generation because the new direction was missing from the generator registry.
The generator and training preflight now register the direction and its Qwen sampling contract;
the latest replacement job is recorded in `PROGRESS_LOG.md`.
The original four-GPU job `job_dbhv05hir1lg07nil9e0` was canceled before startup.

- Teacher: `Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.
- Student: `Qwen/Qwen3-1.7B-Base@ea980cb0a6c2ae4b936e82123acc929f1cec04c1`.
- Both tokenizer model/added-token fingerprints match; config vocabulary size is 151936.
- Data: existing Qwen3-30B-defined DeepScaleR bands, 3000 training questions per band,
  eight teacher responses per question (72000 total). Held-out questions are excluded from training.
- Sampling: existing Qwen base prompt, temperature 1, response cap 8192, seed 42; retain incorrect responses.
- Loss: response-token-mean forward KL on the teacher top 128 plus a residual tail bucket.
- Training: global batch 128, 1000 steps, AdamW lr 2e-6, 100 warmup steps, linear decay to 2e-7.
- Permanent resumable checkpoints/HF exports at 250, 500, 750, 1000. Validation KL every 10 steps.
- Per the user's updated instruction, skip the canary (`DISTILL_CANARY=false`) and train directly after trace validation.
- Evals: teacher, original student, and four student checkpoints, each on 300 held-out questions per band,
  32 responses/question. Actual pass@1..32, mean accuracy, own-sample NLL (eight responses/question),
  response length, boxed-answer rate, and truncation rate. All 18 summaries are required for completion.
- Hardware: EKS `p5.48xlarge:2`, one allocation of two H100s, `egp` / `train.enterprise_rlvr`,
  high priority, borrowing **false on initial submission and every retry**. No borrowing fallback registration.

Launch from the repository root after committing the runtime changes:

```bash
TEACHER_SPEC=q0p6b-base-all STUDENT=q1p7b GPUS=2 ALLOW_BORROWING=false SUP_TAG=-g2-nocanary-r2 \
  MAX_RELAUNCHES=40 FAILURE_BACKOFF_SECONDS=900 MAX_FAILURE_BACKOFF_SECONDS=3600 \
  EXTRA_ENV_VARS=TOPK_KL_TAIL_BUCKET=true,DISTILL_CANARY=false,EVAL_N=32,VERL_FAIL_ON_NONFINITE_GRAD=1 \
  bash rl-distill-scripts/scale_train/start_qwen3_30bm_to_4b_distill_supervisor.sh
```

The supervisor pins the current commit. The stages reuse completed S3 artifacts on retry.
State: `.scale_train_supervisors/q3-0p6bbase-dist-1p7b-20261030-g2-nocanary-r2/`.
Tmux: `rl-q3-0p6bbase-dist-1p7b`.

Under `s3://scale-ml/genai/rl-distill/`:

- Traces: `qwen3-0p6b-base-traces-topk128-v1/q0p6b-base-all/`.
- Checkpoints: `qwen3-0p6b-base-distill-ckpts-v1/q0p6b-base-all-to-q1p7b-bs128-s1000-lr2e-6/`.
- Evals: `qwen3-0p6b-base-distill-evals-v1/q0p6b-base-all-to-q1p7b-bs128-s1000-lr2e-6/`.
- W&B project: `rl-distill/qwen3-0p6b-base-distill-v1`.

Success is behavioral matching to the smaller teacher across difficulty, including pass@k and entropy/NLL.
This holds student architecture fixed and removes RL from the matching stage; it does not prove that all
knowledge acquired during the original 1.7B pretraining has been erased.
