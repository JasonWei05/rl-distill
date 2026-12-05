# Distilled 1.7B: RL versus OPD v1

Generated 2026-11-04T07:30:13.551298+00:00; job status checked 2026-11-04T06:57:31.222506+00:00.

All new runs start independently from the 0.6B-base → 1.7B off-policy step-1000 checkpoint. OPD uses the frozen original-1.7B RL teachers. All new jobs use two H100s, high priority, borrowing false.

Validation uses 300 questions ×16 responses. Mean accuracy estimates single-sample accuracy; it is not pass@16. Best below means the raw maximum observed so far, including step 0. W&B may trail worker logs by one step. Job state describes the training job; audited final sampled evaluations are listed separately below.

| Run | Job state | Logged training step | Latest validation (% / step) | Best validation (% / step) |
|---|---|---:|---:|---:|
| rl-easy | COMPLETED | 710 | 71.33 / 710 | 72.77 / 660 |
| rl-medium | COMPLETED | 1000 | 31.04 / 1000 | 32.71 / 890 |
| rl-hard | COMPLETED | 1000 | 11.79 / 1000 | 12.35 / 990 |
| opd-easy | COMPLETED | 350 | 72.12 / 350 | 72.33 / 260 |
| opd-medium | COMPLETED | 260 | 33.92 / 260 | 33.92 / 260 |
| opd-hard | COMPLETED | 270 | 12.98 / 270 | 13.65 / 170 |

![Validation curves](qwen3_distilled_1p7b_rl_vs_opd.png)

## Actual pass@k evaluations

32 samples per validation question. These questions are disjoint from training but are also used for checkpoint selection; this is not an independent test set. Rows appear once their evaluation summaries pass identity and protocol checks. Own-sample NLL is an entropy estimate in nats/token, not exact full-vocabulary entropy.

| Model/checkpoint | Difficulty | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 | Own-sample NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.6B base teacher | easy | 11.65 | 20.71 | 33.76 | 48.98 | 63.23 | 75.00 | 3.5040 |
| Original 1.7B base | easy | 31.20 | 48.00 | 64.79 | 77.97 | 86.80 | 92.67 | 0.9653 |
| Distilled 1.7B initialization | easy | 10.23 | 18.48 | 30.92 | 46.40 | 61.40 | 73.67 | 2.4936 |
| 0.6B base teacher | medium | 3.14 | 5.97 | 10.89 | 18.61 | 29.10 | 40.67 | 2.9207 |
| Original 1.7B base | medium | 9.34 | 16.50 | 27.03 | 40.49 | 55.10 | 67.67 | 0.9888 |
| Distilled 1.7B initialization | medium | 2.82 | 5.40 | 9.91 | 16.96 | 26.29 | 36.67 | 2.2150 |
| 0.6B base teacher | hard | 1.57 | 3.03 | 5.67 | 10.11 | 16.82 | 25.67 | 3.2214 |
| Original 1.7B base | hard | 3.67 | 6.87 | 12.21 | 20.21 | 30.94 | 44.00 | 1.0010 |
| Distilled 1.7B initialization | hard | 1.52 | 2.94 | 5.54 | 9.99 | 17.04 | 27.33 | 2.3318 |
| rl-easy-s660 | easy | 71.99 | 80.74 | 86.98 | 91.25 | 94.02 | 95.67 | 0.3961 |
| rl-easy-s710 | easy | 71.10 | 79.61 | 85.64 | 89.81 | 92.67 | 94.67 | 0.4283 |
| rl-medium-s890 | medium | 32.06 | 42.69 | 53.03 | 62.56 | 70.90 | 78.00 | 0.7780 |
| rl-medium-s1000 | medium | 30.80 | 41.03 | 50.89 | 59.94 | 68.34 | 75.67 | 0.8808 |
| rl-hard-s990 | hard | 11.66 | 17.27 | 24.31 | 32.58 | 41.41 | 50.00 | 0.5469 |
| rl-hard-s1000 | hard | 11.85 | 17.47 | 24.32 | 32.28 | 40.99 | 50.33 | 0.5573 |
| opd-easy-s260 | easy | 71.53 | 81.51 | 88.39 | 92.97 | 95.92 | 98.00 | 0.2209 |
| opd-easy-s350 | easy | 72.34 | 82.43 | 89.12 | 93.53 | 96.36 | 98.00 | 0.2214 |
| original-1p7b-rl-easy | easy | 72.18 | 82.32 | 88.90 | 92.93 | 95.21 | 96.33 | 0.2208 |
| opd-medium-s260 | medium | 33.14 | 45.36 | 57.82 | 69.51 | 79.37 | 86.00 | 0.4093 |
| original-1p7b-rl-medium | medium | 34.75 | 46.75 | 58.82 | 70.01 | 78.77 | 84.00 | 0.3953 |
| opd-hard-s170 | hard | 13.28 | 19.99 | 28.19 | 37.53 | 47.72 | 57.67 | 0.5613 |
| opd-hard-s270 | hard | 13.57 | 20.55 | 29.10 | 38.58 | 48.42 | 58.33 | 0.5554 |
| original-1p7b-rl-hard | hard | 13.59 | 20.37 | 28.64 | 37.90 | 47.34 | 55.67 | 0.5581 |

### Response length and truncation

These diagnostics use all 32 sampled responses per question. Own-sample NLL above uses eight responses per question. The response limit is 8,192 tokens.

| Model/checkpoint | Difficulty | Mean response tokens | Truncated responses (%) |
|---|---|---:|---:|
| 0.6B base teacher | easy | 1653.3 | 7.88 |
| Original 1.7B base | easy | 785.2 | 0.75 |
| Distilled 1.7B initialization | easy | 1444.8 | 5.08 |
| 0.6B base teacher | medium | 1753.9 | 7.49 |
| Original 1.7B base | medium | 969.9 | 0.86 |
| Distilled 1.7B initialization | medium | 1497.8 | 4.58 |
| 0.6B base teacher | hard | 1783.6 | 7.92 |
| Original 1.7B base | hard | 992.5 | 1.00 |
| Distilled 1.7B initialization | hard | 1530.0 | 4.77 |
| rl-easy-s660 | easy | 1678.8 | 0.08 |
| rl-easy-s710 | easy | 1718.7 | 0.05 |
| rl-medium-s890 | medium | 2200.8 | 0.01 |
| rl-medium-s1000 | medium | 1867.4 | 0.00 |
| rl-hard-s990 | hard | 1008.2 | 0.00 |
| rl-hard-s1000 | hard | 1045.8 | 0.00 |
| opd-easy-s260 | easy | 732.6 | 0.02 |
| opd-easy-s350 | easy | 725.1 | 0.03 |
| original-1p7b-rl-easy | easy | 727.3 | 0.02 |
| opd-medium-s260 | medium | 1173.6 | 0.02 |
| original-1p7b-rl-medium | medium | 1172.8 | 0.01 |
| opd-hard-s170 | hard | 919.3 | 0.00 |
| opd-hard-s270 | hard | 914.8 | 0.01 |
| original-1p7b-rl-hard | hard | 913.9 | 0.00 |

## Compute and interpretation

Shared initialization is verified. Each phase's counted-through step below states the extent of its compute coverage; training-job states and audited final evaluations are listed above.

Essential accounting follows the earlier figure's idealized mixed-correctness-only RL training convention. The second column includes every RL training sample. Both exclude validation, padding, checkpoint recomputation and old-log-probability recomputation; these are algorithmic estimates, not hardware measurements. One EFLOP is 10^18 FLOPs.

| Phase | Counted through step | Essential EFLOP | All-sample EFLOP |
|---|---:|---:|---:|
| rl-easy | 710 | 9.4854 | 13.0085 |
| rl-medium | 1000 | 17.0926 | 23.6680 |
| rl-hard | 1000 | 8.3089 | 15.8511 |
| opd-easy | 350 | 0.7020 | 0.7020 |
| opd-medium | 260 | 0.7870 | 0.7870 |
| opd-hard | 270 | 0.6933 | 0.6933 |
| teacher-easy | 470 | 4.1484 | 5.3620 |
| original-opd-easy | 230 | 0.4414 | 0.4414 |
| teacher-medium | 680 | 8.5860 | 10.8374 |
| original-opd-medium | 190 | 0.5534 | 0.5534 |
| teacher-hard | 910 | 8.4345 | 13.7528 |
| original-opd-hard | 180 | 0.4543 | 0.4543 |

These phase costs stop at the last consecutive step with verified input data. Teacher phases, when available, stop at the selected frozen checkpoint. No full-pipeline total is claimed for unfinished runs.

Shared 0.6B → 1.7B initialization: **3.2355 EFLOP** (0.2394 trace generation + 2.9961 off-policy training). Replayed prompt/response token totals matched all 1,000 logged batches. This common cost is listed once, separately from the six new training phases.

![Compute comparison](qwen3_distilled_1p7b_rl_vs_opd_flops.png)

Top row: each model's training phase only. Bottom row: cumulative cost including the common initialization for each new model, plus the full frozen-teacher RL cost for each OPD model. Teacher cost is not amortized across students; pretraining cost is outside this comparison. Original-base RL and OPD start without the extra initial distillation. Historical OPD references appear only when their identity, recipe and compute have been verified.

Latest validation with matching, consecutive compute coverage. Final sampled pass@k results are reported separately above:

| Model | Difficulty | Step | Validation (%) | Phase essential EFLOP | Pipeline essential EFLOP |
|---|---|---:|---:|---:|---:|
| Distilled 1.7B: direct RL | easy | 710 | 71.33 | 9.4854 | 12.7210 |
| Distilled 1.7B: direct RL | medium | 1000 | 31.04 | 17.0926 | 20.3282 |
| Distilled 1.7B: direct RL | hard | 1000 | 11.79 | 8.3089 | 11.5445 |
| Distilled 1.7B: OPD v1 | easy | 350 | 72.12 | 0.7020 | 8.0859 |
| Distilled 1.7B: OPD v1 | medium | 260 | 33.92 | 0.7870 | 12.6085 |
| Distilled 1.7B: OPD v1 | hard | 270 | 12.98 | 0.6933 | 12.3633 |
| Original 1.7B base: direct RL | easy | 470 | 72.60 | 4.1484 | 4.1484 |
| Original 1.7B base: OPD v1 | easy | 230 | 71.46 | 0.4414 | 4.5898 |
| Original 1.7B base: direct RL | medium | 680 | 34.73 | 8.5860 | 8.5860 |
| Original 1.7B base: OPD v1 | medium | 190 | 34.04 | 0.5534 | 9.1394 |
| Original 1.7B base: direct RL | hard | 910 | 14.06 | 8.4345 | 8.4345 |
| Original 1.7B base: OPD v1 | hard | 180 | 13.35 | 0.4543 | 8.8887 |

Curves use exact checkpoint steps, without interpolating missing compute. Both essential and all-sample costs are retained in the JSON ledger. Check each phase's observation time and omitted validation steps there when the compute collector trails training.

Report the shared initial off-policy distillation cost, original teacher RL cost, and student RL/OPD cost separately. Equal steps do not imply equal samples, optimizer updates, or compute. Performance recovery does not establish that initial distillation erased pretraining knowledge. These are single-seed experiments; validation selects the best checkpoint.

