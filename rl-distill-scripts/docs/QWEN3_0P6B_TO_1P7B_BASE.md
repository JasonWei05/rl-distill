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

### Continuous collection restart (2026-10-30)

At the user's request, canceled `job_dbi13hpir1lg08a79br0` after preserving 125 complete
shards (32,000 responses) in S3. The replacement uses `TRACE_STREAMING=true` and
`TRACE_PIN_ENGINE_IDENTITY=1` to reuse those shards with the same sampling contract.
Each worker keeps 256 requests in flight across shard boundaries and replenishes
them as responses finish. It writes ungraded responses atomically under
`<split>/raw/shard-N/row-N.npz`, with background S3 mirroring and bounded buffering.
Grading, rank validation and parquet conversion run in eight CPU processes only
after both train and validation generation finish. Full bundle validation still
gates training. Partial raw shards can resume response by response.

The collector uses vLLM's flat logprob representation and skips decoding unused
alternative-token strings. Response decoding and stop conditions remain intact.
The per-question seeds, eight samples, 8,192 response cap, top-128 targets and tail
bucket are unchanged; changing batch composition need not be bitwise reproducible.
Actual runtime/source changes are recorded in `engine_changes.jsonl` while preserving
the original artifact identity. No extra GPU allocation or canary is introduced.

Use a new `SUP_TAG=-g2-streaming-r3` and append
`TRACE_STREAMING=true,TRACE_PIN_ENGINE_IDENTITY=1,TRACE_FINALIZE_WORKERS=8` to the
launch overrides above. The replacement ID and pinned commit are in `PROGRESS_LOG.md`.

The streaming run completed its remaining 40,000 training responses in 71 minutes,
and all 900 validation responses by 16:21Z. All 282 training shards were graded,
validated and saved by 16:42Z, but the finalizer hung during nested verifier-pool
shutdown. The 17:52Z recovery adds explicit cleanup of each finalizer's owned verifier
processes after its shard returns. A regression reproduces the timed-out nested
process and verifies that even a process ignoring SIGTERM cannot prevent shutdown.
The recovery also skips raw files backed by complete final parquet/manifest pairs
when restoring. Use `SUP_TAG=-g2-streaming-r4`; all generated responses are retained.

Under `s3://scale-ml/genai/rl-distill/`:

- Traces: `qwen3-0p6b-base-traces-topk128-v1/q0p6b-base-all/`.
- Checkpoints: `qwen3-0p6b-base-distill-ckpts-v1/q0p6b-base-all-to-q1p7b-bs128-s1000-lr2e-6/`.
- Evals: `qwen3-0p6b-base-distill-evals-v1/q0p6b-base-all-to-q1p7b-bs128-s1000-lr2e-6/`.
- W&B project: `rl-distill/qwen3-0p6b-base-distill-v1`.

Success is behavioral matching to the smaller teacher across difficulty, including pass@k and entropy/NLL.
This holds student architecture fixed and removes RL from the matching stage; it does not prove that all
knowledge acquired during the original 1.7B pretraining has been erased.

## Completed results (verified 2026-11-01)

Training completed 2026-10-30 23:04 UTC at step 1000. All 18 evaluation summaries completed by
2026-10-31 03:39 UTC; ScaleTrain job `job_dbidl3ush7hg08dhc2qg` is COMPLETED and the supervisor
is COMPLETED_RECEIPTS. All four permanent checkpoints are complete in S3. No RL follow-up was launched.

Each band uses 300 held-out questions and 32 samples/question. Cells below are **pass@1 / actual pass@32 (%)**.

| Model | Easy | Medium | Hard |
|---|---:|---:|---:|
| 0.6B base teacher | 11.65 / 75.00 | 3.14 / 40.67 | 1.57 / 25.67 |
| 1.7B base (original) | 31.20 / 92.67 | 9.34 / 67.67 | 3.67 / 44.00 |
| 1.7B distilled, step 250 | 9.31 / 70.00 | 2.47 / 36.67 | 1.21 / 22.33 |
| 1.7B distilled, step 500 | 10.23 / 74.33 | 2.80 / 39.33 | 1.36 / 24.00 |
| 1.7B distilled, step 750 | 9.36 / 72.67 | 2.93 / 39.33 | 1.28 / 23.00 |
| 1.7B distilled, step 1000 | 10.23 / 73.67 | 2.82 / 36.67 | 1.52 / 27.33 |

The final student is much closer to the smaller teacher’s accuracy/pass@k than the original student.
This supports approximate performance matching without RL, but does not establish erased pretraining knowledge
or identical output distributions. In particular, own-sample token-mean NLL still differs:

| Model | Easy NLL | Medium NLL | Hard NLL |
|---|---:|---:|---:|
| 0.6B base teacher | 3.5040 | 2.9207 | 3.2214 |
| 1.7B base (original) | 0.9653 | 0.9888 | 1.0010 |
| 1.7B distilled, step 1000 | 2.4936 | 2.2150 | 2.3318 |

NLL uses eight own-generated responses/question (2400 sequences/band). Full pass@1..32 curves,
boxed/truncation rates and response lengths are in the S3 evaluation summaries, with a local copy at
`.scale_train_supervisors/q3-0p6bbase-dist-1p7b-20261030-g2-streaming-r4/final_eval_summaries.json`.
