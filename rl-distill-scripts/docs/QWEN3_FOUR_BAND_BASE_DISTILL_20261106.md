# Qwen3 1.7B base → 4B base, including revised very-hard traces

> **Status:** frozen snapshot written at submission on 2026-11-06, when results were pending; it was not updated afterwards. Final numbers: [figures/qwen3_four_band_base_distill_final_all_passk_20261108.md](../figures/qwen3_four_band_base_distill_final_all_passk_20261108.md) (KL and pass@k at step 1000, compiled 2026-11-08 01:51 UTC) and [figures/qwen3_four_band_final_assessment_20261106.md](../figures/qwen3_four_band_final_assessment_20261106.md) (all checkpoints and the teacher-matching assessment).

Requested and submitted 2026-11-06. The student starts from the original 4B
base, producing a new 4B′ initialization. The teacher is the original 1.7B
base; neither model has RL training in this experiment.

- ScaleTrain: `job_dbmm4219s2o008dq8kq0`, EKS, four H100s, borrowing true,
  priority high, team `egp`, product `train.enterprise_rlvr`.
- [W&B](https://forge.coreweave.com/wandb/rl-distill/DAPO/runs/q3-1p7base-to-4base-four-bands-zero8-20261106-s42)
  (appears once training starts). Organization: `jwwei-carnegie-mellon-university-org`;
  team `rl-distill`, project `DAPO`.
- State, exact commands and immutable code hashes:
  `.scale_train_supervisors/q3-four-band-base-distill-20261106/plan.json`.
- Results root:
  `s3://scale-ml/genai/rl-distill/qwen3-1p7base-to-4base-four-bands-zero8-20261106/`.

## Data

Reuse all 72,000 original easy/medium/hard training traces and their 900
held-out teacher traces from
`qwen3-4b-base-traces-topk128-v1/q1p7b-base-all`.
Collect eight responses for each of 3,000 revised very-hard training questions
(24,000 new traces), and one for each of its 300 validation questions.
No filtering by correctness. The total is 96,000 training traces and 1,200
held-out traces. All four bands have equal question counts.

Very-hard revision: `5b9063e8f07fe022af825465038b9979ff8aebec`, sampled from the
entire original 0/8 pool. Train SHA-256:
`9b316b05776e02d713d006890579aee86a320272b4de2fd2cc43204163c831a3`;
validation SHA-256:
`6ad7dd9d9415b83c79e113311bd4270d170a49431b741e81034f7fa54c5b750f`.
Easy/medium/hard files retain their original checksums. All eight source files
were checked locally, with 12,000 training and 1,200 validation question texts
and UIDs disjoint.

Teacher: `Qwen/Qwen3-1.7B-Base@ea980cb0a6c2ae4b936e82123acc929f1cec04c1`.
Student: `Qwen/Qwen3-4B-Base@906bfd4b4dc7f14ee4320094d8b41684abff8539`.
Sampling: temperature 1, top-p 1, no sampling top-k restriction, 8,192 response
tokens, 4,096 prompt tokens, native Qwen ChatML plus the boxed-answer instruction.
The 128 saved teacher probabilities are separate from sampling top-k.
Streaming generation persists raw responses and defers grading until generation
finishes. Reused and new traces keep their original generation provenance; the
combined index validates both child views and checks for cross-component leakage.

## Fit and recovery

Off-policy forward KL, teacher top 128 plus one bucket containing the remaining
probability mass, applied to response tokens. Same optimizer recipe as the
original 4B′: batch 128, AdamW betas 0.9/0.98, weight decay 0.1, gradient clip 1,
learning rate 2e-6 with 100-step warmup then linear decay to 2e-7. Train to
1,000 steps without early stopping. With more data, this fixes optimizer updates
and gives fewer effective epochs than the original three-band fit.

Validate KL every ten steps on all 1,200 held-out teacher traces. Keep permanent
checkpoints and HF exports at 250/500/750/1000, with rolling full-state checkpoints
every 50 steps for preemption. Automatic recovery restores model, Adam,
scheduler, RNG and data position. A separate one-update check verifies the new
data union, finite losses/gradients and durable checkpoint before the full fit.
Its weights do not initialize the experiment.

## Evaluation

For each easy/medium/hard/revised-very-hard validation set, use all 300 questions:

- 32 fresh responses per question for the 1.7B teacher, 4B base, and new student
  checkpoints 250/500/750/1000: 24 model/band tasks, 230,400 responses total.
  Report accuracy (mean@32 / estimated pass@1), unbiased pass@k through 32,
  response lengths, truncation and own-sample NLL. Strict boxed math grading
  matches the existing comparison protocol.
- Forward KL of the 4B base and each trained checkpoint against the fixed
  held-out teacher traces, separately by band. Report token-weighted and
  question-weighted means in nats/token. This uses top-128 plus tail, the same
  objective as training; it does not resolve probability differences within the
  tail. The 32-response count applies to accuracy; KL uses the requested one
  held-out teacher trace per question.

The result watcher checks all exact model sources, 300×32 accuracy coverage and
all five four-band KL results before marking the comparison complete. It writes
`rl-distill-scripts/figures/qwen3_four_band_base_distill_20261106.md` and the
state directory's `results.json`. Full experiment completion requires trace
collection, training and every evaluation. At submission, results are pending.

Validation before submission: shell syntax checks; 20 passing union/provenance
and evaluation-manifest tests; evaluation CLI import; immutable code archive
read-back SHA-256 and launcher dry run.
