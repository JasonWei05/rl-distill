# Qwen training status

Observed 2026-11-08T03:08:43.953084+00:00. Resource counts below are a fresh pod census.

- Borrowing false Running: 1 jobs, 8 H100s.

Counts include the RL/OPD runs below and the four-band off-policy pipeline. Standalone evaluation jobs are reported separately.

Validation ×32 comparison entries verified: **51/51**, including verified reused evaluations. See [verified comparisons](qwen3_primary_eval32_comparison_20261105.md). Evaluation report updated 2026-11-07T10:50:42.607526+00:00.

[Four-band 1.7B base → 4B base off-policy distillation](https://forge.coreweave.com/wandb/rl-distill/DAPO/runs/q3-1p7base-to-4base-four-bands-zero8-20261106-s42): COMPLETED_RECEIPTS; 4 H100s, borrowing true. Accuracy evaluations 24/24; KL groups 5/5. See [four-band results](qwen3_four_band_base_distill_20261106.md).

Seventeen base-RL continuations preserve Adam, scheduler, RNG and data state. All use borrowing true/high priority with recovery. The target is 1000 for 1.7B and 1000/750/650 for original 4B easy/medium/hard, without early stopping. The separately authorized 4B-prime medium/hard continuations target1000 with the same recovery policy; 4B-prime easy already completed1000.

Scores below are training validation with 16 responses per question. They include the original and continued phases; final fresh ×32 results are separate.

| Run / W&B | Status | Step / target | Latest validation | Best validation | GPUs/job | Borrowing |
|---|---|---:|---:|---:|---:|---|
| [Qwen3 1.7B RL easy seed42](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-easy-es5-s42-v1) | COMPLETED_RECEIPTS; continuation | 1000 / 1000 | 73.94% @1000 | 74.48% @980 | 2 | true |
| [Qwen3 1.7B RL easy seed43](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-easy-es5-repl-20261104-s43-v1) | COMPLETED_RECEIPTS; continuation | 1000 / 1000 | 73.81% @1000 | 74.35% @950 | 2 | true |
| [Qwen3 1.7B RL easy seed44](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-easy-es5-repl-20261104-s44-v1) | COMPLETED_RECEIPTS; continuation | 1000 / 1000 | 72.73% @1000 | 73.77% @980 | 2 | true |
| [Qwen3 1.7B RL hard seed43](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-hard-es5-repl-20261104-s43-v1) | COMPLETED_RECEIPTS; continuation | 1000 / 1000 | 13.75% @1000 | 14.50% @660 | 2 | true |
| [Qwen3 1.7B RL hard seed44](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-hard-es5-repl-20261104-s44-v1) | COMPLETED_RECEIPTS; continuation | 1000 / 1000 | 14.15% @1000 | 14.71% @740 | 2 | true |
| [Qwen3 1.7B RL medium seed42](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-medium-es5-s42-v1) | COMPLETED_RECEIPTS; continuation | 1000 / 1000 | 34.15% @1000 | 36.02% @910 | 2 | true |
| [Qwen3 1.7B RL medium seed43](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-medium-es5-repl-20261104-s43-v1) | COMPLETED_RECEIPTS; continuation | 1000 / 1000 | 34.85% @1000 | 35.17% @950 | 2 | true |
| [Qwen3 1.7B RL medium seed44](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-medium-es5-repl-20261104-s44-v1) | COMPLETED_RECEIPTS; continuation | 1000 / 1000 | 35.21% @1000 | 35.69% @770 | 2 | true |
| [Qwen3 4B RL easy seed42](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-easy-es5-s42-v1) | COMPLETED_RECEIPTS; continuation | 1000 / 1000 | 88.54% @1000 | 89.19% @930 | 4 | true |
| [Qwen3 4B RL easy seed43](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-easy-es5-repl-20261104-s43-v1) | COMPLETED_RECEIPTS; continuation | 1000 / 1000 | 88.29% @1000 | 89.50% @700 | 4 | true |
| [Qwen3 4B RL easy seed44](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-easy-es5-repl-20261104-s44-v1) | COMPLETED_RECEIPTS; continuation | 1000 / 1000 | 88.98% @1000 | 90.23% @880 | 4 | true |
| [Qwen3 4B RL hard seed42](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-hard-es5-s42-v1) | COMPLETED_RECEIPTS; continuation | 650 / 650 | 33.94% @650 | 41.17% @560 | 4 | true |
| [Qwen3 4B RL hard seed43](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-hard-es5-repl-20261104-s43-v1) | Succeeded; continuation | 650 / 650 | 36.46% @650 | 40.25% @470 | 4 | true |
| [Qwen3 4B RL hard seed44](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-hard-es5-repl-20261104-s44-v1) | Succeeded; continuation | 650 / 650 | 32.90% @650 | 40.48% @480 | 4 | true |
| [Qwen3 4B RL medium seed42](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-medium-es5-s42-v1) | COMPLETED_RECEIPTS; continuation | 750 / 750 | 60.44% @750 | 65.81% @510 | 4 | true |
| [Qwen3 4B RL medium seed43](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-medium-es5-repl-20261104-s43-v1) | COMPLETED_RECEIPTS; continuation | 750 / 750 | 60.46% @750 | 64.71% @510 | 4 | true |
| [Qwen3 4B RL medium seed44](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-medium-es5-repl-20261104-s44-v1) | Succeeded; continuation | 750 / 750 | 60.65% @750 | 67.12% @390 | 4 | true |
| [q3-p4b-opd-easy-20261105](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4be-s500-to-q4b-init-p4b1000-pgk1-v1-20261105-s42) | COMPLETED_RECEIPTS; existing | 250 / 1000 | 87.35% @250 | 88.02% @210 | 4 | true |
| [q3-p4b-opd-medium-20261105](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4bm-s510-to-q4b-init-p4b1000-pgk1-v1-20261105-s42) | COMPLETED_RECEIPTS; existing | 270 / 1000 | 63.83% @270 | 65.40% @170 | 4 | true |
| [q3-p4b-opd-hard-20261105](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4bh-s560-to-q4b-init-p4b1000-pgk1-v1-20261105-s42) | COMPLETED_RECEIPTS; existing | 350 / 1000 | 40.62% @350 | 41.23% @250 | 4 | true |
| [q3-1p7b-rl-vhard-zero8-s42](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-very_hard-zero8-v2-es5-20261104-s42-v1) | COMPLETED_RECEIPTS; existing | 1000 / 1000 | 5.75% @1000 | 5.98% @870 | 2 | true |
| [q3-4b-rl-vhard-zero8-s42](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-very_hard-zero8-v2-es5-20261104-s42-v1) | COMPLETED_RECEIPTS; existing | 770 / 1000 | 11.92% @770 | 14.48% @590 | 4 | true |
| [q3-14b-rl-vhard-zero8-s42](https://wandb.ai/rl-distill/DAPO/runs/q3-14b-very_hard-zero8-v2-es10-20261104-s42-v1) | Succeeded; existing | 650 / 1000 | 23.62% @650 | 25.42% @380 | 8 | true |
| [qwen14-hard-redo](https://wandb.ai/rl-distill/DAPO/runs/q3-14b-hard-es10-redo-20261104-s42-v1) | Running; existing | 776 / 1000 | 54.08% @770 | 57.56% @730 | 8 | false |
| [qwen14-hard-seed43](https://wandb.ai/rl-distill/DAPO/runs/q3-14b-hard-es10-20261104-s43-v1) | COMPLETED_RECEIPTS; existing | 420 / 1000 | 55.65% @420 | 56.71% @320 | 8 | false |
| [q3-p4b-rl-medium-s42-noes](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-medium-p4b1000-es10-s42-v1) | COMPLETED_RECEIPTS; existing | 1000 / 1000 | 59.54% @1000 | 62.02% @870 | 4 | true |
| [q3-p4b-rl-hard-s42-noes](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-hard-p4b1000-es10-s42-v1) | COMPLETED_RECEIPTS; existing | 1000 / 1000 | 27.27% @1000 | 31.33% @750 | 4 | true |

1.7B hard seed42 already completed step1000. Its selected best checkpoint has verified fresh n32 pass@1 13.59% and pass@32 55.67%. Original4B hard seed42 completed650; raw best remains560, with verified n32 pass@1 40.10% and pass@32 87.67%. The exact prior evaluation is reused after full-history selection; a redundant new evaluation was canceled.

All 21 original bulk n32 tasks are complete and verified. The three 4B-prime OPD best-checkpoint n32 evaluations are complete; hard step250 was reused as the verified final-best result. The final-step350 evaluation is also verified:40.1354% pass@1 and89.00% pass@32, versus40.125% and90.3333% at selected step250. Extended 1.7B easy seed43 has verified best-step950 n32 scores of74.18% pass@1 and95.00% pass@32. The comparison report records coverage and verification status for all tracked final-best evaluations.

Gemma, 30B-teacher experiments and retired very-hard datasets remain stopped/excluded. The [verified comparisons](qwen3_primary_eval32_comparison_20261105.md) identify the selected checkpoints and verification status for each entry.
