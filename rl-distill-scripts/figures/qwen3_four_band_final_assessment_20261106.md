# Four-band 1.7B base → 4B base distillation: final assessment

Updated 2026-11-06T12:58:21.807022+00:00. Training, 24 accuracy tasks and all five KL checkpoint groups are complete and verified.

The teacher is untrained Qwen3-1.7B-Base and the student starts from Qwen3-4B-Base. Training uses 96,000 teacher traces: eight per training question across easy, medium, hard and the revised very-hard split. The recipe is off-policy forward KL with top 128 probabilities plus a tail bucket, batch 128, 1,000 steps, learning rate 2e-6, 100 warmup steps and linear decay to 2e-7.

Accuracy uses 300 held-out questions per difficulty with 32 fresh responses per question. KL uses one saved teacher response per held-out question and is reported in nats per response token. Checkpoints evaluated are the original student and steps 250, 500, 750 and 1000.

## Distribution matching

Step 1000 has the lowest held-out KL in every difficulty. Pooled token-weighted KL fell from 0.089331 to 0.055319, a 38.07% reduction.

| Student checkpoint | Pooled KL/token | Reduction from 4B base |
|---|---:|---:|
| 4B base | 0.089331 | 0.00% |
| Step 250 | 0.058965 | 33.99% |
| Step 500 | 0.056664 | 36.57% |
| Step 750 | 0.055722 | 37.62% |
| Step 1000 | 0.055319 | 38.07% |

| Difficulty | 4B base KL/token | Step 1000 KL/token |
|---|---:|---:|
| easy | 0.082318 | 0.050338 |
| medium | 0.078999 | 0.048632 |
| hard | 0.097154 | 0.061022 |
| very hard | 0.098046 | 0.060713 |

## Accuracy matching

Cells show pass@1 / pass@32, in percent.

| Difficulty | 1.7B base teacher | Original 4B base | Distilled 4B, step 1000 |
|---|---:|---:|---:|
| easy | 31.20 / 92.67 | 44.44 / 98.67 | 28.21 / 92.33 |
| medium | 9.33 / 67.33 | 20.36 / 92.67 | 8.23 / 63.67 |
| hard | 3.68 / 44.00 | 8.25 / 71.33 | 3.72 / 41.00 |
| very hard | 1.65 / 24.67 | 3.32 / 39.67 | 1.25 / 20.33 |

Use step 1000 as the primary checkpoint for matching the teacher distribution under the measured KL objective. Its hard pass@1 is close to the teacher, while easy, medium and very-hard pass@1 remain below the teacher. This does not establish teacher–student equivalence.

Step 500 is a useful sensitivity checkpoint: its very-hard pass@1 / pass@32 is 1.72% / 26.00%, compared with the teacher’s 1.65% / 24.67%. Lower held-out KL does not necessarily give the closest sampled accuracy.

The original 4B base was more accurate than the 1.7B teacher on all four bands. Distillation moves its accuracy toward the weaker teacher and overshoots on several bands. The remaining accuracy gap means this initialization is an imperfect control for removing the pretraining-performance difference.

KL is coarsened to the top 128 tokens plus one tail bucket; differences within that bucket are unresolved. The paired question-bootstrap intervals in the companion report describe uncertainty over held-out questions, not training-seed variation. These are validation results and do not establish independent-test generalization.

[All checkpoint results](qwen3_four_band_base_distill_20261106.md) · [Paired accuracy gaps and intervals](qwen3_four_band_teacher_matching_20261106.md) · [W&B](https://forge.coreweave.com/wandb/rl-distill/DAPO/runs/q3-1p7base-to-4base-four-bands-zero8-20261106-s42)
