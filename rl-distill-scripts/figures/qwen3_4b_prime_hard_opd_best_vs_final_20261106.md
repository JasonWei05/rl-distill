# 4B RL teacher → 4B′ OPD v1: hard validation

Verified 2026-11-06T02:27:53.708819+00:00. Both checkpoints used the same 300 validation questions,32 fresh responses per question, sampling settings and evaluator.

| Checkpoint | pass@1 | pass@32 | Correct responses /9,600 | Questions solved /300 |
|---|---:|---:|---:|---:|
| Step 250 (validation-selected best) | 40.125% | 90.33% | 3852 | 271 |
| Step 350 (final training checkpoint) | 40.135% | 89.00% | 3853 | 267 |

Step350 adds one correct response among9,600 and solves four fewer questions at least once. Pass@1 is essentially unchanged. Step250 remains the checkpoint selected by the training-validation maximum.

All traces, grades, generation/data identity, own-sample NLL, S3 results and clean worker/SDK completion were verified.
