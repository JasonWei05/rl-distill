# Gemma 4 12B base → E4B base: final step-1000 evaluation

Completed 2026-10-27 16:15 UTC. Each model/band uses 300 questions × 32 samples, temperature 1, top-p 1, top-k disabled, 8192 response tokens. Validation-file SHA256 and sampling settings match across the three models in each band. Only the requested student step 1000 was evaluated.

The student does not reproduce the teacher’s accuracy advantage. Its predictive entropy and own-sample NLL increase above both base references. Validation forward KL falls from 0.13568 to 0.09873 (27.2%); the remaining mismatch is substantial. This does not establish a successful pre-training transfer for the proposed E4B′ RL comparison. E4B′ RL remains unlaunched pending user inspection.

![Pass@k curves](gemma4_12b_base_to_e4b_step1000_eval_20261027.png)

## Accuracy

| Model | Band | mean@32 | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E4B base | easy | 29.05 | 29.05 | 45.15 | 62.79 | 78.53 | 89.59 | 95.67 |
| E4B base | medium | 8.48 | 8.48 | 15.54 | 26.73 | 42.05 | 59.28 | 74.00 |
| E4B base | hard | 3.94 | 3.94 | 7.49 | 13.65 | 23.16 | 35.77 | 50.67 |
| 12B base teacher | easy | 42.38 | 42.38 | 60.26 | 76.50 | 88.40 | 95.68 | 99.00 |
| 12B base teacher | medium | 13.63 | 13.62 | 23.96 | 38.71 | 56.24 | 73.24 | 86.33 |
| 12B base teacher | hard | 5.90 | 5.90 | 11.01 | 19.48 | 31.83 | 47.09 | 63.33 |
| E4B′ step 1000 | easy | 27.52 | 27.52 | 42.42 | 58.85 | 73.99 | 85.49 | 92.67 |
| E4B′ step 1000 | medium | 7.76 | 7.76 | 14.06 | 23.91 | 37.49 | 53.56 | 69.33 |
| E4B′ step 1000 | hard | 3.72 | 3.72 | 7.13 | 13.17 | 22.84 | 36.15 | 51.33 |

## Entropy and own-sample NLL

Entropy is the top-128 plus residual-bucket lower bound, not exact full-vocabulary entropy. NLL is −Σ sampled-token log-probabilities / response-token count, aggregated from all 86,400 saved responses. Both columns below weight tokens equally; the JSON also preserves sequence-weighted values.

| Model | Band | Entropy (nats/token) | Own NLL (nats/token) | Mean response tokens |
|---|---|---:|---:|---:|
| E4B base | easy | 0.716 | 0.751 | 134.2 |
| E4B base | medium | 0.898 | 0.977 | 223.0 |
| E4B base | hard | 1.024 | 1.133 | 289.0 |
| 12B base teacher | easy | 0.665 | 0.708 | 126.1 |
| 12B base teacher | medium | 0.841 | 0.919 | 233.6 |
| 12B base teacher | hard | 0.938 | 1.070 | 319.3 |
| E4B′ step 1000 | easy | 0.826 | 0.867 | 135.3 |
| E4B′ step 1000 | medium | 1.074 | 1.174 | 250.2 |
| E4B′ step 1000 | hard | 1.188 | 1.334 | 341.0 |

The top-128 validation mass is 0.99169 for the student vs 0.99399 for the teacher, so the student did not simply concentrate extra mass on the teacher’s retained top-k set.

Artifacts: `s3://scale-ml/genai/rl-distill/gemma4-12b-base-distill-evals-v1/12b-base-all-to-e4b-bs128-s1000-lr2e-6/`. Each `<model>__x32_<band>/metrics.json` and its root `traces/*.jsonl` were used once; DP copies were excluded. Completion: `ALL_DONE.json`. Training: [W&B](https://wandb.ai/rl-distill/gemma4-12b-base-distill-v1/runs/63898eo5).

[Metrics and provenance JSON](gemma4_12b_base_to_e4b_step1000_eval_20261027.json). These single-seed, 300-question results are descriptive; small differences against E4B base should not be treated as statistically established regressions.
