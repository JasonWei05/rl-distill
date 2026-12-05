# 1.7B base → 4B base distillation, with revised very-hard traces

Updated 2026-11-06T12:57:15.130764+00:00. Accuracy evaluations 24/24; KL checkpoints 5/5.

Training: fresh 4B base, 96,000 traces, 1,000 steps, forward KL with top 128 plus tail.
Accuracy: 300 held-out questions per band, 32 fresh responses each. KL: one fixed teacher response per held-out question, in nats/token.

| Model | Difficulty | Accuracy / pass@1 (%) | pass@32 (%) | Forward KL/token | Gap to teacher (pp) |
|---|---|---:|---:|---:|---:|
| teacher | easy | 31.198 | 92.667 | — | +0.000 |
| teacher | medium | 9.333 | 67.333 | — | +0.000 |
| teacher | hard | 3.677 | 44.000 | — | +0.000 |
| teacher | very_hard | 1.646 | 24.667 | — | +0.000 |
| student-base | easy | 44.438 | 98.667 | 0.082318 | +13.240 |
| student-base | medium | 20.365 | 92.667 | 0.078999 | +11.031 |
| student-base | hard | 8.250 | 71.333 | 0.097154 | +4.573 |
| student-base | very_hard | 3.323 | 39.667 | 0.098046 | +1.677 |
| student-step250 | easy | 27.969 | 91.667 | 0.053998 | -3.229 |
| student-step250 | medium | 7.573 | 61.667 | 0.051809 | -1.760 |
| student-step250 | hard | 3.094 | 41.667 | 0.064792 | -0.583 |
| student-step250 | very_hard | 1.417 | 24.333 | 0.064701 | -0.229 |
| student-step500 | easy | 28.458 | 92.000 | 0.051669 | -2.740 |
| student-step500 | medium | 8.354 | 64.333 | 0.049851 | -0.979 |
| student-step500 | hard | 3.312 | 43.333 | 0.062411 | -0.365 |
| student-step500 | very_hard | 1.719 | 26.000 | 0.062155 | +0.073 |
| student-step750 | easy | 27.479 | 91.667 | 0.050796 | -3.719 |
| student-step750 | medium | 8.344 | 66.333 | 0.048979 | -0.990 |
| student-step750 | hard | 3.354 | 40.667 | 0.061415 | -0.323 |
| student-step750 | very_hard | 1.396 | 21.000 | 0.061137 | -0.250 |
| student-step1000 | easy | 28.208 | 92.333 | 0.050338 | -2.990 |
| student-step1000 | medium | 8.229 | 63.667 | 0.048632 | -1.104 |
| student-step1000 | hard | 3.719 | 41.000 | 0.061022 | +0.042 |
| student-step1000 | very_hard | 1.250 | 20.333 | 0.060713 | -0.396 |

Lowest macro-average held-out forward KL among saved trained checkpoints: step 1000.
KL uses the training top-128-plus-tail objective; it does not resolve differences within the tail bucket.
