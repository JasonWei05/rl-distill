# Final four-band 1.7B base → 4B base distillation

Compiled 2026-11-08T01:51:18.758506+00:00. Training finished at step 1000 using 96,000 teacher traces, forward KL top-128 plus tail. No RL teacher.

Each accuracy evaluation uses 300 validation questions ×32 fresh responses. Very hard is the revised unrestricted original-zero8 split. KL is teacher-to-student top-128-plus-tail forward KL in nats/token on one fixed teacher trace per validation question.

## KL before and after distillation

| Dataset | Initial 4B base | Final 4B student | Reduction |
|---|---:|---:|---:|
| easy | 0.082318 | 0.050338 | 38.85% |
| medium | 0.078999 | 0.048632 | 38.44% |
| hard | 0.097154 | 0.061022 | 37.19% |
| very_hard | 0.098046 | 0.060713 | 38.08% |
| Pooled, token weighted | 0.089331 | 0.055319 | 38.07% |

## Final student pass@k (%)

| Dataset | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|---:|---:|---:|
| easy | 28.21 | 44.20 | 60.84 | 74.48 | 84.70 | 92.33 |
| medium | 8.23 | 14.58 | 23.97 | 36.09 | 49.75 | 63.67 |
| hard | 3.72 | 6.97 | 12.43 | 20.56 | 30.68 | 41.00 |
| very_hard | 1.25 | 2.41 | 4.49 | 7.99 | 13.27 | 20.33 |

## Teacher and initial student controls (%)

| Dataset | Model | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 |
|---|---|---:|---:|---:|---:|---:|---:|
| easy | teacher | 31.20 | 48.00 | 64.79 | 77.97 | 86.80 | 92.67 |
| easy | student-base | 44.44 | 66.05 | 83.72 | 93.05 | 97.04 | 98.67 |
| medium | teacher | 9.33 | 16.48 | 26.99 | 40.41 | 54.93 | 67.33 |
| medium | student-base | 20.36 | 34.46 | 52.46 | 70.57 | 84.49 | 92.67 |
| hard | teacher | 3.68 | 6.89 | 12.25 | 20.27 | 31.02 | 44.00 |
| hard | student-base | 8.25 | 15.00 | 25.56 | 39.96 | 56.26 | 71.33 |
| very_hard | teacher | 1.65 | 3.10 | 5.67 | 9.98 | 16.53 | 24.67 |
| very_hard | student-base | 3.32 | 6.24 | 11.14 | 18.54 | 28.29 | 39.67 |

Step 1000 has the lowest saved held-out KL. Final-student pass@1 is below the 1.7B teacher on easy, medium, and very hard; hard is close. Accuracy equivalence has not been established. The top-128-plus-tail KL does not resolve probability differences within the tail bucket.

Source: .scale_train_supervisors/q3-four-band-base-distill-20261106/{accuracy-verification,kl-verification}/. All 24 accuracy tasks and 5 KL checkpoint groups were verified.
