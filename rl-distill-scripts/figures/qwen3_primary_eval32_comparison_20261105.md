# Qwen3 direct RL and OPD: fresh validation comparison

Updated 2026-11-07T10:50:42.938490+00:00; verified registry updated 2026-11-07T10:50:42.607526+00:00. Each numeric cell uses 300 validation questions ×32 fresh responses. Checkpoint selection used training validation; these are not independent test scores. Direct original-base RL references use seed42.

† marks a prior-phase result while that RL extension is unfinished or its final evaluation is pending. Unmarked cells have verified evaluations of the displayed experiment checkpoints. The full registry distinguishes final selections from historical evaluated checkpoints.

The requested base-RL targets are 1000 for 1.7B and 1000/750/650 for 4B easy/medium/hard, without early stopping. The 4B′ RL target is 1000. [Current per-run status](qwen3_active_training_20261105.md).

## Original 1.7B base student

| Training | Easy pass@1 | Easy pass@32 | Medium pass@1 | Medium pass@32 | Hard pass@1 | Hard pass@32 |
|---|---:|---:|---:|---:|---:|---:|
| Direct RL, seed42 | 74.64% | 96.67% | 34.71% | 83.00% | 13.59% | 55.67% |
| 1.7B RL teacher → OPD v1 | 72.45% | 97.67% | 34.39% | 87.33% | 12.81% | 55.00% |
| 4B RL teacher → OPD v1 | 73.45% | 96.33% | 37.38% | 88.67% | 18.53% | 74.00% |
| 4B′ RL teacher → OPD v1 | 75.36% | 96.67% | 38.40% | 85.33% | 17.36% | 62.67% |
| 14B RL teacher → OPD v1 | 72.47% | 97.33% | 33.48% | 85.00% | 16.74% | 74.33% |
| Two-stage: off-policy → 4B RL teacher OPD | — | — | 38.78% | 88.33% | 19.25% | 73.00% |

## Original 4B base student

| Training | Easy pass@1 | Easy pass@32 | Medium pass@1 | Medium pass@32 | Hard pass@1 | Hard pass@32 |
|---|---:|---:|---:|---:|---:|---:|
| Direct RL, seed42 | 88.83% | 98.00% | 65.00% | 96.67% | 40.10% | 87.67% |
| 14B RL teacher → OPD v1 | 88.02% | 99.00% | 62.99% | 95.67% | 35.59% | 89.33% |

## 4B′ student

| Training | Easy pass@1 | Easy pass@32 | Medium pass@1 | Medium pass@32 | Hard pass@1 | Hard pass@32 |
|---|---:|---:|---:|---:|---:|---:|
| Direct 4B′ RL, seed42 | 89.00% | 97.67% | 61.33% | 92.33% | 30.93% | 77.00% |
| Original 4B RL teacher → 4B′ OPD v1 | 87.61% | 97.67% | 63.91% | 95.67% | 40.13% | 90.33% |

## Distilled 1.7B student (0.6B-base teacher initialization)

| Training | Easy pass@1 | Easy pass@32 | Medium pass@1 | Medium pass@32 | Hard pass@1 | Hard pass@32 |
|---|---:|---:|---:|---:|---:|---:|
| Direct RL | 71.99% | 95.67% | 32.06% | 78.00% | 11.66% | 50.00% |
| Original 1.7B RL teacher → OPD v1 | 71.53% | 98.00% | 33.14% | 86.00% | 13.28% | 57.67% |

4B′ is the 4B base model after off-policy distillation from the untrained 1.7B base model. The separately listed distilled 1.7B student was initialized by off-policy distillation from the untrained 0.6B base model. Each changed initialization has its own direct-RL control.

The historical two-stage medium/hard rows include 1000 off-policy steps before OPD. This extra stage contributes to their training cost; there is no corresponding easy row in this comparison.

OPD rows retain their recorded teacher checkpoints: in particular, the original 1.7B easy/medium teachers are steps 470/680, and the 14B hard teacher is step 160. Extended direct-RL controls are updated as their final best-checkpoint evaluations become verified. The newer 14B hard redo runs are separate experiments.

4B′ hard OPD finished at 350 and selected checkpoint 250. Its final-step 350 evaluation is reported separately in the [best versus final comparison](qwen3_4b_prime_hard_opd_best_vs_final_20261106.md).

On hard, 14B-teacher OPD responses reach the length cap in 4.5625% of samples for the 1.7B student and 2.1250% for the 4B student.

Seed43/44 replicas, revised very-hard runs, selected checkpoint steps, and final evaluation status are listed in the [full evaluation registry](qwen3_all_eval32_20261105.md). The new off-policy experiment covering four difficulty bands has a [separate report](qwen3_four_band_base_distill_20261106.md).
