# Qwen3 v2 TIS: direct RL against the 4B -> 1.7B distillation detour

Results as of **2026-12-04 23:54 UTC** (the run-board snapshot). 16 runs were still training at that time (all finished on 2026-12-05) and have no number
here; section 7 lists them. Paths are relative to `rl-distill-scripts/` unless they start with `tests/`, `dapo/` or `verl/`.

## 1. What is compared

- **Direct RL.** Qwen3-1.7B-Base and Qwen3-4B-Base trained with DAPO/GRPO RL in its TIS form on four difficulty bands, at four
  batch sizes each: 32 runs, data seed 42, 16 responses per prompt.
- **The detour.** A checkpoint of a 4B RL run teaches Qwen3-1.7B-Base by on-policy distillation (OPD). The student is charged
  the teacher's RL FLOPs up to that checkpoint plus its own OPD FLOPs.
- **Question.** At the same total FLOPs, is the distilled 1.7B student ahead of 1.7B direct RL?

Compute is in EF = 1e18 essential FLOPs (definition: [`analysis/run_board/README.md`](../analysis/run_board/README.md),
"Definitions"). Scores are percentages of correct answers.

## 2. Sources

| Source | Used for | Date |
|---|---|---|
| `analysis/run_board/snapshots/qwen3_v2_tis_20261204.json` ("the snapshot") | Every table in section 6 marked "snapshot": steps, EF, validation, x32, split-sample scores, frontier. | built 2026-12-04 23:54:30 UTC |
| `rl-distill-scripts/PROGRESS_LOG.md` of the main checkout ("the log"), entries named by their heading time | The paired-SE comparison of section 6.3, run statuses, the as-run settings of section 4. | read 2026-12-05 |
| Entry "2026-12-04 23:20Z" of this branch's `rl-distill-scripts/PROGRESS_LOG.md` ("the results entry") | The numbers of sections 6.4 to 6.6 that are not in the snapshot: best validations of the smallest rung (its section 2), the seed-43 / 44 numbers (its section 3), the 8B run's validation readings of 19:53Z and 23:14Z (its section 6). The entry is in this branch's log only, so every one of these values was read again for this document: the validations from the pod logs of the 15 runs in the main checkout's plan directories (seed 42 included), the seed-43 / 44 x32 scores from the `summary.json` objects of their evals on S3 (`mean_at_n`, n = 32). All agree with the entry. Only the two reading times of the 8B run rest on the entry alone. | entry of 2026-12-04; re-read 2026-12-05 03:57 UTC |
| `status` field of the supervisors' `state.json` files in the main checkout's plan directories | Which runs were still running (sections 6.6 and 7). | read 2026-12-05 00:57 and 04:10 UTC |
| The code in this tree | The recipe (section 4) and the checkpoint rule (section 5); each paragraph names its file. | 2026-12-05 |

The snapshot is rebuilt with the command in section 8. A rebuild after the 16 running runs finish changes sections 6 and 7.

## 3. Bands and dataset pins

Dataset `JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2`: DeepScaleR questions sorted by how many of 8 samples of
Qwen3-30B-A3B-Base were correct; 3,000 training and 300 validation questions per band
(`data/build_deepscaler_qwen3_30b_difficulty_v2.py`).

| Band in this document and the paper | Correct of 8 | Band id in run ids, S3 prefixes and plan files | Dataset revision the runs loaded | Plan directory |
|---|---|---|---|---|
| Easy | 4-8 | `easy` | 252cb24579c9c9b385a150e32b4b0ce5998531cb | `qwen3-v2-tis-r4-20261120` |
| Medium | 2-3 | `hard` | c958fae5adcca989ce6e6eefbe033dc89b2ee12d | `qwen3-v2-tis-r3-20261112` |
| Hard | 1 | `very_hard` | c958fae5adcca989ce6e6eefbe033dc89b2ee12d | `qwen3-v2-tis-r3-20261112` |
| Extreme | 0 | `extreme` | 252cb24579c9c9b385a150e32b4b0ce5998531cb | `qwen3-v2-tis-r4-20261120` |

A band id means different questions at the two revisions: `hard` is Medium at c958fae5 and Hard at 252cb245. All revisions
and what was and was not verified about them: [`../README.md`](../README.md), "Dataset pins and band names".

## 4. Recipe as run

### 4.1 RL (TIS)

Pod chain: `scale_train/run_qwen3_v2_optimized_rl.sh` -> `scale_train/run_gemma4_pt_deepscaler_4of4strict_rl.sh` ->
`run_dapo_rl.sh` -> `python3 -m dapo.main_dapo`. The values below are the `common_recipe`, `early_stopping` and `checkpointing`
blocks of `scale_train/plan_qwen3_v2_batch_sweep.py`, which the TIS runs inherited (log, 2026-11-12 04:10Z), and the defaults of
`run_dapo_rl.sh` and the RL run-file.

| Setting | Value |
|---|---|
| Objective | PPO clip (low 0.2, high 0.28, dual-clip c 10) on GRPO advantages, with an old-policy log-prob pass by the trainer and a token-level truncated importance weight `min(pi_old / pi_vLLM, 2)` (`ROLLOUT_IS_THRESHOLD=2.0`, `ROLLOUT_CORR_BYPASS=False`). No KL term, no entropy term, token-mean loss, 1 PPO epoch. |
| Group size | 16 responses per prompt (`N_RESP_PER_PROMPT=16`); groups are not filtered. |
| Batch | A rollout step samples `prompts_per_step x 16` responses and makes 2 optimizer updates on half of them each. `mb` in a run id is the responses per optimizer update, so a step rolls out `2 x mb` responses. |
| Optimizer | AdamW, learning rate 1e-6, constant after a 20-step linear warm-up. |
| Sampling | Temperature 1, top-p 1, for training and validation. Prompt at most 4,096 tokens, response at most 8,192 tokens, soft overlong buffer 2,048 tokens. |
| Prompt and reward | 0-shot native ChatML template `data/qwen3_base_native_chat.jinja` with a `\boxed{}` instruction. Reward 1 if the last well-formed `\boxed{}` is correct (`verl/utils/reward_score/math_verify.py`), else 0. |
| Execution | `QWEN_EXECUTION_MODE=packed_fused`: padding removed, the `kernels-community/flash-attn2` attention kernel, fused Triton log-prob kernels, per-GPU token budgets (`QWEN_TRAIN_TOKEN_BUDGET`, `QWEN_INFER_TOKEN_BUDGET`). It changes speed and memory only. |
| Checkpoints | Resumable rolling checkpoint every 5 steps; permanent checkpoint `global_step_<N>/` every 10 steps. Its Hugging Face export `global_step_<N>/actor/huggingface` is what the x32 evals and the OPD teachers load. |
| Seed | `DATA_SEED=42` (43 and 44 for the extreme reruns of section 6.5). |

Batch ladder (snapshot fields `mb` and `prompts_per_step`):

| Model | `mb` (responses per update) | Prompts per step | Responses per step |
|---|---|---|---|
| Qwen3-4B-Base | 16 / 64 / 256 / 1024 | 2 / 8 / 32 / 128 | 32 / 128 / 512 / 2048 |
| Qwen3-1.7B-Base | 32 / 128 / 512 / 2048 | 4 / 16 / 64 / 256 | 64 / 256 / 1024 / 4096 |
| Qwen3-8B-Base (extreme only) | 32 | 4 | 64 |

GPUs (log, 2026-11-12 04:10Z, 2026-11-13, 2026-11-15, 2026-11-20 00:40Z and 12:50Z, 2026-12-03 15:40Z): 4B runs on 4 H100,
launched with borrowing false. 1.7B runs on 2 H100 and `mb` 2048 on 4, launched with borrowing true, with these exceptions:
the two `mb` 2048 runs of Medium and Hard (`hard`, `very_hard`) started on 2 GPUs and moved to 4 on 2026-11-13; Easy `mb` 32
was launched with borrowing false; Extreme `mb` 512, Easy `mb` 128 and Easy `mb` 2048 moved to borrowing false on 2026-11-20
after 3 preemptions each. The launch arguments in the plan records (read 2026-12-05) also have no borrowing flag for 1.7B
`very_hard` `mb` 2048 and Extreme `mb` 2048; the log does not say when those two changed. 4B `very_hard` `mb` 1024 ran on 8
GPUs from 2026-11-15. The 8B run uses 4 GPUs, borrowing false. The GPU count does not change the batch sizes.

### 4.2 Validation and early stopping in RL

- Validation: the band's 300 validation questions x 16 samples (`val-core/math/acc/mean@16`), before training and every 10
  steps.
- Early stopping (`dapo/validation_early_stopping.py`): a validation strictly below the best so far is a miss; an equal score
  resets the miss count without moving the best step (`EARLY_STOPPING_EQUAL_RESETS_PATIENCE=True`); the run stops after
  `patience` consecutive misses. The validation before training counts.
- Patience and step cap as run:

| Runs | Patience (validations) | Step cap | Source (log entry) |
|---|---|---|---|
| Medium and Hard (`hard`, `very_hard`), the three larger batch sizes | 15 | 1,000; 2,000 for the runs that reached 1,000 while improving and for the runs relaunched on more GPUs | 2026-11-12 04:10Z, 2026-11-13, 2026-11-15 |
| Easy, the three larger batch sizes | 15 | 1,000; 2,000 for 1.7B `mb` 128 | 2026-11-20 00:40Z, 2026-11-22 06:10Z |
| Extreme, the three larger batch sizes | 15; 30 from 2026-11-22 with the miss count kept (`EARLY_STOPPING_PATIENCE=30`, `EARLY_STOPPING_MIGRATE_PATIENCE_FROM=15`) | 1,000; 2,000 from 2026-11-22 | 2026-11-20 00:40Z, 2026-11-22 06:10Z, 2026-11-22 18:45Z |
| Smallest rung (4B `mb` 16, 1.7B `mb` 32), all bands | 15; 30 on Extreme | 2,000 | 2026-12-03 15:40Z |
| Extreme seed reruns, 8B Extreme | 30 | 2,000 | 2026-12-01 20:30Z, 2026-12-03 15:10Z |

- Of the 32 runs of this document, two were continued after an early stop with the miss count set to 0: 1.7B `very_hard`
  `mb` 128 (stopped at step 770, continued with a 2,000-step cap; log, 2026-11-15) and 1.7B `easy` `mb` 512 (stopped at step
  700, continued to the 1,000-step cap with `EARLY_STOPPING_RESET_PATIENCE_AT_STEP=700`; log, 2026-11-21 06:30Z).

### 4.3 On-policy distillation (OPD) with the IcePop mask

`scale_train/qwen3_v2/opd_recipe.py` (`opd_env`, `build`) and `scale_train/qwen3_v2/launch_opd.py`:

| Setting | Value |
|---|---|
| Teacher | `global_step_<N>/actor/huggingface` of a 4B RL run, served by a colocated vLLM engine (TP 1) that scores the student's sampled tokens. |
| Student | Qwen3-1.7B-Base from its original weights, 2 GPUs. |
| Objective | Sampled-token reverse KL as a policy gradient: per-token advantage `A = -clip(log pi_student - log pi_teacher, -5, 5)`, no task reward (`ONPOLICY_DISTILL_LOSS_MODE=k1`, `ONPOLICY_DISTILL_USE_POLICY_GRADIENT=True`, `ONPOLICY_DISTILL_USE_TASK_REWARDS=False`, `ONPOLICY_DISTILL_LOSS_MAX_CLAMP=5.0`). |
| IcePop mask | The bypass path of the trainer (`ROLLOUT_CORR_BYPASS=True`, `ROLLOUT_CORR_LOSS_TYPE=reinforce`, `ROLLOUT_IS_THRESHOLD=0.5_2.0`): no old-policy pass and no PPO clip; the loss is `-token_mean(w * A * log pi)` with `w = sg(pi_train / pi_vLLM)` from the training forward pass, set to 0 for tokens whose ratio is outside [0.5, 2.0]. |
| Batch | 32 prompts per step, 1 response per prompt, one update per step. |
| Optimizer | Learning rate 2e-6, constant after a 20-step warm-up. |
| Length | 250 steps. |
| Validation | 300 validation questions x 16 samples every 5 steps. The early-stopping tracker runs with patience 1000, so it never stops a run; it only records the best-validation step. |
| Dataset and code | The teacher's band and dataset revision; code archive `qwen3-v2-icepop-624a699f...` (Medium, Hard) or `qwen3-v2-icepop-4band-cc2cc50c...` (Easy, Extreme). |

The rule-teacher students all use 32 prompts per step (log, "2026-12-02 21:45Z": 1x only). Runs at 128 prompts per step
("4x") exist from earlier teachers; none is in the snapshot (`x4` is false for all 52 students).

### 4.4 Offline x32 eval and the scores built on it

- **x32 eval** (`scale_train/qwen3_v2/eval_common.py`, `PROTOCOL`; pod run-file `scale_train/run_qwen3_passk32_evals_st.sh`):
  the band's 300 validation questions x 32 samples, temperature 1, top-p 1, at most 8,192 response tokens, sampling seed 42,
  the same template and strict boxed grading as training. `x32` is the mean over the 9,600 samples.
- **Split-sample score** (`analysis/run_board/top5_r3.py`, `pareto_r3.py`): among several checkpoints, pick the best on samples
  1-16 and score it on samples 17-32, do the reverse, and average the two. Selection and score use different samples, so
  picking the best of many checkpoints does not inflate the score.
- **RL frontier at compute C**: the split-sample score over all RL rule checkpoints of one model and band with EF <= C. It is
  an estimate, not a running maximum, so one more checkpoint can lower it. The largest such drop in the snapshot is 0.39
  points (1.7B Medium: 42.17 at 11.38 EF, 41.78 at 14.27 EF).
- **OPD student score**: the split-sample score over the x32 evals of its 3 best-validation checkpoints. Its EF is the
  teacher's EF at the teacher checkpoint plus the OPD FLOPs up to the student's best-validation step
  (`pareto_r3.opd_points`).

## 5. The checkpoint rule

`scale_train/qwen3_v2/rule.py` decides which RL checkpoints get an x32 eval and which 4B checkpoints become OPD teachers. In
words:

1. Find the run's best-validation checkpoint: the highest `val-core/math/acc/mean@16` among the checkpoints at multiples of 50
   steps; on a tie, the earlier step.
2. Take the steps START, 2 x START, 4 x START, ... that are not past that checkpoint, and add that checkpoint itself.
3. START is 100 for the smallest batch size of a model at the time the rule was made (4B `mb` 64, 1.7B `mb` 128), for the
   smallest rung added later (4B `mb` 16, 1.7B `mb` 32) and for the seed reruns. START is 200 for the two larger batch sizes.

Example: a best-validation checkpoint at step 550 gives 100, 200, 400, 550 with START 100 and 200, 400, 550 with START 200.

The validation samples that select the best checkpoint are not the x32 samples, so the x32 score of a rule checkpoint is not
inflated by the selection. The file is pinned by its sha256 in `tests/special_standalone/test_rl_distill_qwen3_v2_rule.py`;
a different rule belongs in a new file.

## 6. Results

### 6.1 RL frontier per model and band

Split-sample x32 score (%) over all rule checkpoints with EF at or below the column's budget. Source: snapshot,
`panels[].front`.

| Model | Band | 0.1 EF | 0.3 EF | 1 EF | 3 EF | 10 EF | 30 EF | 100 EF | All rule checkpoints (largest EF, count) |
|---|---|---|---|---|---|---|---|---|---|
| 1.7B | Easy | 60.00 | 67.77 | 71.18 | 75.38 | 75.38 | 76.61 | 76.61 | 76.61 (16.91 EF, 15) |
| 1.7B | Medium | 18.82 | 27.16 | 29.39 | 35.61 | 36.58 | 41.78 | 45.01 | 45.01 (59.36 EF, 17) |
| 1.7B | Hard | 6.46 | 10.42 | 14.17 | 16.52 | 18.19 | 19.66 | 25.11 | 25.11 (85.97 EF, 17) |
| 1.7B | Extreme | 3.28 | 4.43 | 4.43 | 5.16 | 7.70 | 7.70 | 7.70 | 7.70 (17.96 EF, 17) |
| 4B | Easy | 78.54 | 83.91 | 86.00 | 88.22 | 88.78 | 88.78 | 88.78 | 88.78 (7.32 EF, 12) |
| 4B | Medium | 41.84 | 46.77 | 55.54 | 58.40 | 60.50 | 67.74 | 67.74 | 67.74 (26.17 EF, 14) |
| 4B | Hard | 17.83 | 21.18 | 33.57 | 35.98 | 40.98 | 45.47 | 49.31 | 52.59 (119.05 EF, 15) |
| 4B | Extreme | 4.61 | 6.60 | 8.08 | 8.74 | 11.89 | 16.56 | 16.56 | 16.56 (37.28 EF, 16) |

### 6.2 Rule checkpoints of the 32 RL runs

123 rule checkpoints, each with an x32 eval (snapshot: `rule_evals_done` 123 of `rule_evals_total` 123). `*` marks the
best-validation checkpoint of step 1 of the rule; the last column is the validation mean@16 (%) at that checkpoint. Source:
snapshot, `runs[].checkpoints`.

| Model | Band | mb | Prompts per step | Rule checkpoints, `step: x32 (EF)` | Validation at `*` |
|---|---|---|---|---|---|
| 1.7B | Easy | 32 | 4 | 100: 60.00 (0.06); 200: 63.14 (0.13); 400: 67.77 (0.25); 700*: 69.67 (0.44) | 69.92 |
| 1.7B | Easy | 128 | 16 | 100: 61.06 (0.24); 200: 66.04 (0.48); 400: 71.18 (0.93); 800: 73.53 (1.91); 1100*: 75.38 (2.86) | 76.02 |
| 1.7B | Easy | 512 | 64 | 200: 70.40 (1.72); 400: 74.01 (3.13); 550*: 73.38 (4.06) | 74.44 |
| 1.7B | Easy | 2048 | 256 | 200: 73.25 (6.59); 400: 75.49 (11.73); 650*: 76.61 (16.91) | 76.81 |
| 1.7B | Medium | 32 | 4 | 100: 18.82 (0.07); 200: 21.79 (0.14); 400: 27.16 (0.28); 700*: 29.39 (0.50) | 29.50 |
| 1.7B | Medium | 128 | 16 | 100: 20.86 (0.26); 200: 25.27 (0.54); 400: 31.21 (1.17); 800: 35.61 (2.51); 1050*: 36.59 (3.45) | 38.40 |
| 1.7B | Medium | 512 | 64 | 200: 30.57 (2.28); 400: 36.76 (5.12); 800: 42.17 (11.38); 950*: 42.21 (14.27) | 42.50 |
| 1.7B | Medium | 2048 | 256 | 200: 35.75 (9.28); 400: 40.90 (20.54); 800: 45.01 (43.49); 1100*: 44.85 (59.36) | 45.77 |
| 1.7B | Hard | 32 | 4 | 100: 6.46 (0.05); 200: 9.26 (0.10); 400: 10.42 (0.25); 800*: 14.17 (0.67) | 14.42 |
| 1.7B | Hard | 128 | 16 | 100: 7.73 (0.19); 200: 9.21 (0.40); 400: 11.96 (0.92); 800: 16.52 (2.55); 1250*: 17.57 (4.89) | 17.92 |
| 1.7B | Hard | 512 | 64 | 200: 10.34 (1.58); 400: 13.75 (3.67); 800: 18.19 (9.49); 1150*: 19.66 (16.49) | 21.04 |
| 1.7B | Hard | 2048 | 256 | 200: 13.25 (7.08); 400: 16.97 (18.48); 800: 22.17 (47.77); 1350*: 25.11 (85.97) | 25.56 |
| 1.7B | Extreme | 32 | 4 | 100: 2.39 (0.04); 200: 3.28 (0.07); 400: 3.64 (0.14); 800*: 4.43 (0.28) | 4.67 |
| 1.7B | Extreme | 128 | 16 | 100: 2.27 (0.14); 200: 3.36 (0.26); 400: 4.03 (0.51); 800: 4.49 (1.13); 1600: 5.16 (2.67); 1950*: 5.98 (3.42) | 6.69 |
| 1.7B | Extreme | 512 | 64 | 200: 3.33 (1.03); 400: 4.72 (2.04); 800: 7.11 (4.27); 1100*: 7.70 (6.00) | 8.21 |
| 1.7B | Extreme | 2048 | 256 | 200: 4.55 (4.18); 400: 6.06 (9.19); 700*: 7.43 (17.96) | 7.79 |
| 4B | Easy | 16 | 2 | 100: 78.54 (0.08); 200: 79.64 (0.14); 400: 83.91 (0.26); 700*: 84.52 (0.42) | 84.58 |
| 4B | Easy | 64 | 8 | 100: 82.90 (0.28); 200: 84.12 (0.47); 400: 86.00 (0.87); 550*: 86.23 (1.16) | 86.21 |
| 4B | Easy | 256 | 32 | 200: 86.02 (1.75); 400*: 88.22 (2.94) | 88.58 |
| 4B | Easy | 1024 | 128 | 200: 87.71 (6.27); 250*: 88.78 (7.32) | 88.85 |
| 4B | Medium | 16 | 2 | 100: 41.84 (0.10); 200: 46.77 (0.21); 400: 54.00 (0.56); 600*: 55.54 (0.99) | 55.67 |
| 4B | Medium | 64 | 8 | 100: 43.99 (0.40); 200: 49.80 (0.80); 400: 55.92 (1.72); 550*: 58.40 (2.48) | 59.48 |
| 4B | Medium | 256 | 32 | 200: 60.50 (4.04); 400: 66.65 (10.06); 500*: 67.74 (13.25) | 68.77 |
| 4B | Medium | 1024 | 128 | 200: 59.56 (12.83); 400: 62.86 (23.83); 450*: 64.10 (26.17) | 64.60 |
| 4B | Hard | 16 | 2 | 100: 17.83 (0.10); 200: 21.18 (0.20); 350*: 33.57 (0.52) | 32.60 |
| 4B | Hard | 64 | 8 | 100: 18.82 (0.37); 200: 24.78 (0.89); 400: 35.98 (2.24); 800: 41.06 (6.34); 850*: 41.88 (6.98) | 42.73 |
| 4B | Hard | 256 | 32 | 200: 35.07 (4.14); 400: 44.44 (12.08); 450*: 45.47 (14.14) | 46.00 |
| 4B | Hard | 1024 | 128 | 200: 42.01 (20.31); 400: 49.31 (52.36); 800: 51.38 (112.13); 850*: 52.59 (119.05) | 52.90 |
| 4B | Extreme | 16 | 2 | 100: 4.61 (0.06); 200: 6.66 (0.12); 400: 6.96 (0.24); 700*: 8.08 (0.42) | 8.33 |
| 4B | Extreme | 64 | 8 | 100: 5.07 (0.23); 200: 5.95 (0.45); 400: 6.82 (0.92); 800: 8.74 (2.29); 1100*: 10.21 (3.53) | 10.40 |
| 4B | Extreme | 256 | 32 | 200: 7.98 (1.91); 400: 11.89 (5.27); 800: 15.67 (13.88); 1050*: 16.56 (20.83) | 17.44 |
| 4B | Extreme | 1024 | 128 | 200: 9.52 (7.75); 400: 12.43 (18.71); 700*: 13.86 (37.28) | 14.33 |

### 6.3 Rule-teacher OPD students against 1.7B RL

52 students with finished x32 evals: 42 from the rule checkpoints of the 12 seed-42 4B runs at `mb` 64 / 256 / 1024 (39 runs
launched for the rule, 3 earlier runs from the identical teacher checkpoint, marked "earlier run") and 10 from the rule
checkpoints of the two 4B `mb` 64 Extreme seed reruns. 51 students have 3 evaluated checkpoints and one has 2.

**Paired comparison** (log, entry "2026-12-04 19:20Z"): against the 1.7B RL frontier at the student's total EF, **0 of 52
students are ahead of RL by more than 2 paired standard errors, and RL is ahead by more than 2 paired standard errors in 20 of
52**. The three closest students are Medium `mb` 256 @400 (+1.2 +- 1.0), Medium `mb` 64 @400 (+0.9 +- 0.8) and Extreme seed 43
@800 (+0.8 +- 0.5). The standard errors are not in the snapshot; the per-student values are in section 4 of the entry
"2026-12-04 23:20Z" of this branch's `PROGRESS_LOG.md`.

Point differences from the snapshot (student split-sample x32 minus the seed-42 1.7B RL frontier of section 6.1 at the
student's total EF; computed for this document from `opd_runs[]` and `panels[].front`):

| Band | Students | Above the RL frontier | Below | Maximum of student - RL | Minimum of student - RL |
|---|---|---|---|---|---|
| Easy | 8 | 0 | 8 | -1.06 | -4.73 |
| Medium | 10 | 2 | 8 | +1.19 | -7.07 |
| Hard | 12 | 2 | 10 | +0.65 | -2.96 |
| Extreme | 22 | 5 | 17 | +0.76 | -3.09 |
| All | 52 | 9 | 43 | +1.19 | -7.07 |

Per student, ordered by total EF within a band. The students of the seed-43 / 44 teachers are compared with the seed-42 RL
frontier as well.

| Band | 4B teacher (mb, seed, step) | Teacher EF | Total EF | Student x32 (split) | 1.7B RL frontier at the same EF | Student - RL |
|---|---|---|---|---|---|---|
| Easy | mb64 s42 @100 | 0.28 | 0.34 | 66.71 | 67.77 | -1.06 |
| Easy | mb64 s42 @200 | 0.47 | 0.62 | 67.33 | 69.67 | -2.34 |
| Easy | mb64 s42 @400 | 0.87 | 1.00 | 69.72 | 71.18 | -1.46 |
| Easy | mb64 s42 @550 | 1.16 | 1.31 | 69.36 | 71.18 | -1.82 |
| Easy | mb256 s42 @200 | 1.75 | 1.86 | 68.64 | 71.18 | -2.54 |
| Easy | mb256 s42 @400 | 2.94 | 3.06 | 71.32 | 75.38 | -4.06 |
| Easy | mb1024 s42 @200 | 6.27 | 6.40 | 70.65 | 75.38 | -4.73 |
| Easy | mb1024 s42 @250 | 7.32 | 7.45 | 71.65 | 75.38 | -3.73 |
| Medium | mb64 s42 @100 | 0.40 | 0.57 | 26.44 | 29.39 | -2.95 |
| Medium | mb64 s42 @200 | 0.80 | 0.90 | 28.51 | 29.39 | -0.88 |
| Medium | mb64 s42 @400 | 1.72 | 1.99 | 32.06 | 31.21 | +0.85 |
| Medium | mb64 s42 @550 (earlier run) | 2.48 | 2.80 | 34.45 | 35.61 | -1.16 |
| Medium | mb256 s42 @200 | 4.04 | 4.40 | 35.23 | 36.59 | -1.36 |
| Medium | mb256 s42 @400 | 10.06 | 10.48 | 37.77 | 36.58 | +1.19 |
| Medium | mb1024 s42 @200 | 12.83 | 13.07 | 35.10 | 42.17 | -7.07 |
| Medium | mb256 s42 @500 | 13.25 | 13.68 | 39.41 | 42.17 | -2.76 |
| Medium | mb1024 s42 @400 | 23.83 | 24.05 | 36.33 | 41.78 | -5.45 |
| Medium | mb1024 s42 @450 | 26.17 | 26.41 | 38.33 | 41.78 | -3.45 |
| Hard | mb64 s42 @100 | 0.37 | 0.57 | 9.60 | 10.42 | -0.82 |
| Hard | mb64 s42 @200 | 0.89 | 1.05 | 11.21 | 14.17 | -2.96 |
| Hard | mb64 s42 @400 | 2.24 | 2.52 | 13.86 | 14.17 | -0.31 |
| Hard | mb256 s42 @200 | 4.14 | 4.54 | 14.96 | 16.52 | -1.56 |
| Hard | mb64 s42 @800 | 6.34 | 6.67 | 15.62 | 17.57 | -1.95 |
| Hard | mb64 s42 @850 | 6.98 | 7.46 | 16.99 | 17.57 | -0.58 |
| Hard | mb256 s42 @400 | 12.08 | 12.67 | 18.84 | 18.19 | +0.65 |
| Hard | mb256 s42 @450 (earlier run) | 14.14 | 14.63 | 18.52 | 18.19 | +0.33 |
| Hard | mb1024 s42 @200 | 20.31 | 20.68 | 17.96 | 19.66 | -1.70 |
| Hard | mb1024 s42 @400 | 52.36 | 52.95 | 20.66 | 22.17 | -1.51 |
| Hard | mb1024 s42 @800 | 112.13 | 112.82 | 23.54 | 25.11 | -1.57 |
| Hard | mb1024 s42 @850 | 119.05 | 119.70 | 23.03 | 25.11 | -2.08 |
| Extreme | mb64 s44 @100 | 0.22 | 0.24 | 3.26 | 3.27 | -0.01 |
| Extreme | mb64 s43 @100 | 0.23 | 0.28 | 3.28 | 2.97 | +0.31 |
| Extreme | mb64 s42 @100 | 0.23 | 0.39 | 3.55 | 4.43 | -0.88 |
| Extreme | mb64 s44 @200 | 0.42 | 0.44 | 3.83 | 4.43 | -0.60 |
| Extreme | mb64 s42 @200 | 0.45 | 0.60 | 3.52 | 4.43 | -0.91 |
| Extreme | mb64 s43 @200 | 0.47 | 0.65 | 3.85 | 4.43 | -0.58 |
| Extreme | mb64 s43 @400 | 0.94 | 1.00 | 4.24 | 4.43 | -0.19 |
| Extreme | mb64 s44 @400 | 0.88 | 1.03 | 3.71 | 4.43 | -0.72 |
| Extreme | mb64 s42 @400 | 0.92 | 1.07 | 3.88 | 4.43 | -0.55 |
| Extreme | mb256 s42 @200 | 1.91 | 2.16 | 3.90 (2 checkpoints) | 4.42 | -0.52 |
| Extreme | mb64 s43 @800 | 2.10 | 2.31 | 5.18 | 4.42 | +0.76 |
| Extreme | mb64 s42 @800 | 2.29 | 2.47 | 4.58 | 4.42 | +0.16 |
| Extreme | mb64 s44 @800 | 2.29 | 2.53 | 4.96 | 4.42 | +0.54 |
| Extreme | mb64 s44 @850 | 2.48 | 2.73 | 5.19 | 5.16 | +0.03 |
| Extreme | mb64 s42 @1100 | 3.53 | 3.71 | 4.40 | 5.98 | -1.58 |
| Extreme | mb64 s43 @1150 | 3.62 | 3.94 | 5.72 | 5.98 | -0.26 |
| Extreme | mb256 s42 @400 | 5.27 | 5.56 | 5.50 | 7.11 | -1.61 |
| Extreme | mb1024 s42 @200 | 7.75 | 7.87 | 4.61 | 7.70 | -3.09 |
| Extreme | mb256 s42 @800 | 13.88 | 14.23 | 6.54 | 7.70 | -1.16 |
| Extreme | mb1024 s42 @400 | 18.71 | 19.00 | 5.95 | 7.70 | -1.75 |
| Extreme | mb256 s42 @1050 (earlier run) | 20.83 | 21.42 | 7.36 | 7.70 | -0.34 |
| Extreme | mb1024 s42 @700 | 37.28 | 37.59 | 6.96 | 7.70 | -0.74 |

### 6.4 Smallest rung (4B `mb` 16, 1.7B `mb` 32)

All 8 runs finished and their 31 rule checkpoints are in section 6.2. Every one of those checkpoints is below 1 EF (largest:
4B Medium `mb` 16 @600, 0.99 EF). At its best-validation checkpoint, against the next batch size (snapshot):

| Model | Band | Smallest rung: batch, best-validation step, x32 (%), EF | Next batch size: batch, best-validation step, x32 (%), EF |
|---|---|---|---|
| 1.7B | Easy | mb32, 700, 69.67, 0.44 | mb128, 1100, 75.38, 2.86 |
| 1.7B | Medium | mb32, 700, 29.39, 0.50 | mb128, 1050, 36.59, 3.45 |
| 1.7B | Hard | mb32, 800, 14.17, 0.67 | mb128, 1250, 17.57, 4.89 |
| 1.7B | Extreme | mb32, 800, 4.43, 0.28 | mb128, 1950, 5.98, 3.42 |
| 4B | Easy | mb16, 700, 84.52, 0.42 | mb64, 550, 86.23, 1.16 |
| 4B | Medium | mb16, 600, 55.54, 0.99 | mb64, 550, 58.40, 2.48 |
| 4B | Hard | mb16, 350, 33.57, 0.52 | mb64, 850, 41.88, 6.98 |
| 4B | Extreme | mb16, 700, 8.08, 0.42 | mb64, 1100, 10.21, 3.53 |

Best validation over all validations (every 10 steps, so it can lie between the 50-step grid points of the rule), as
mean@16 (%) @ step. These values are not in the snapshot. Source: the runs' pod logs, read 2026-12-05 03:57 UTC (the same
values as section 2 of the results entry):

| Run | Easy | Medium | Hard | Extreme |
|---|---|---|---|---|
| 4B `mb` 16 | 85.40 @660 | 57.10 @580 | 33.58 @360 | 9.02 @610 |
| 1.7B `mb` 32 | 70.19 @620 | 30.04 @610 | 14.54 @930 | 4.75 @730 |

The log entry "2026-12-04 10:10Z" records the effect on the comparison: the rung raises the 1.7B RL frontier below about 1 EF
(1.7B Medium by 6 to 8 points at 0.3 to 0.5 EF; 1.7B Extreme reaches 4.4 at 0.28 EF). The entry "2026-12-04 19:20Z" records
that the 4B `mb` 16 teachers reach the x32 level of `mb` 64 at 3 to 5 times less RL compute (Medium 54.0 at 0.56 EF against
55.9 at 1.7 EF; Extreme 8.1 at 0.42 EF against 8.7 at 2.3 EF). OPD from those teachers is running (section 7).

### 6.5 Extreme seeds 42, 43, 44

Reruns of the smallest batch size of the original ladder on Extreme (4B `mb` 64, 1.7B `mb` 128) with `DATA_SEED` 43 and 44,
otherwise as seed 42. All four finished by 2026-12-03 10:57 UTC, when the last of their rule-eval plans was launched
(`scale_train/qwen3_v2/eval_index/README.md`), and their rule checkpoints have x32 evals. Source: validation from the pod
logs of the six runs, seed-43 / 44 x32 from the evals' `summary.json` on S3, both read 2026-12-05 03:57 UTC (the same
values as section 3 of the results entry); the two seed-42 x32 scores are from the snapshot.

| Run | Seed | Best validation (%) @ step | x32 (%) @ the rule's best-validation checkpoint |
|---|---|---|---|
| 4B `mb` 64 | 42 | 10.88 @1010 | 10.21 @1100 |
| 4B `mb` 64 | 43 | 11.96 @1160 | 11.18 @1150 |
| 4B `mb` 64 | 44 | 11.12 @870 | 10.43 @850 |
| 1.7B `mb` 128 | 42 | 6.71 @1890 | 5.98 @1950 |
| 1.7B `mb` 128 | 43 | 7.94 @1900 | 7.34 @1900 |
| 1.7B `mb` 128 | 44 | 6.62 @1460 | 6.03 @1750 |

The seed reruns are not on the snapshot's RL panels, which hold seed 42 only. The 10 OPD students of the seed-43 / 44 4B
teachers are in section 6.3 (rows "s43", "s44"): 4 are above the seed-42 1.7B RL frontier and 6 below, with differences
from -0.72 to +0.76 points (snapshot). Which seed the paper uses for these two cells is an open decision (log, "2026-12-04
10:10Z").

### 6.6 Qwen3-8B on Extreme: finished after the snapshot

One run, `q3-8b-v2tis-extreme-mb32-g16-s42`: the settings of the 4B Extreme `mb` 64 run with Qwen3-8B-Base, 4 prompts x 16
responses per step in 2 updates of 32, patience 30, 2,000-step cap, and `VERL_FSDP2_WRAP_EMBED_LM_HEAD=0` (log, "2026-12-03
15:10Z"; planner `scale_train/qwen3_v2/prepare_rl_8b_extreme.py`). Readings so far, all best validation mean@16 (%) @ step:
14.1 @610 at about step 620 (log, "2026-12-04 10:10Z"); 14.7 @890 at 2026-12-04 19:53Z and 15.38 @970 at step 979 (pod log
at 2026-12-04 23:14Z), both from section 6 of the results entry. At 23:14Z the best validation on the rule's 50-step grid
was 14.85 @900. The pod log, read again on 2026-12-05 03:57 UTC, gives the same four values up to those steps (the reading
times are from the entries) and by then had reached step 1104 with best validation 15.88 @1050, also the best on the 50-step
grid. The supervisor state was `IN_PROGRESS` on 2026-12-05 04:10 UTC. The run has no x32 eval, no EF and no point in the
snapshot. The run finished on 2026-12-05 13:14 UTC (pod log: last step 1350, best validation 15.88 @1050, also the rule's
best-validation checkpoint). Its 5 rule checkpoints (100, 200, 400, 800, 1050) were x32-evaluated the same day (plan
`plan-rule-extra-q3-8b-v2tis-extreme-mb32-g16-s42.json`, launched 13:22 UTC by the plan-directory script, job
`COMPLETED_RECEIPTS` at 14:50 UTC). Those x32 scores and EF are not in the snapshot and not in this document; the main
checkout's log entry "2026-12-05 18:00Z" reports them. The Pareto
panels (`analysis/run_board/pareto_r3.py`) are built for 1.7B and 4B only, so the 8B run is in no panel.

## 7. Finished after the snapshot, not in this document

On 2026-12-05 20:37 UTC all 16 runs below were `COMPLETED_RECEIPTS` and all had x32 evals (the 15 students in OPD-evals batches
b21 to b28); results: main checkout's log, entry "2026-12-05 18:00Z". A new snapshot (section 8) is needed to add them.

Status read on 2026-12-05 00:57 UTC from the `status` field of each run's `state.json`:

- `q3-8b-v2tis-extreme-mb32-g16-s42` (section 6.6): `IN_PROGRESS`.
- The 15 OPD students of the 4B `mb` 16 rule teachers, `q3-opdr-4b-<band id>-mb16-t<N>-to-1p7b` (Easy @100 / 200 / 400 / 700,
  Medium @100 / 200 / 400 / 600, Hard @100 / 200 / 350, Extreme @100 / 200 / 400 / 700; log, "2026-12-04 19:20Z"): 2
  `COMPLETED_RECEIPTS` (Easy @100 and @200), 13 `IN_PROGRESS`. None has an x32 eval in the snapshot. On 2026-12-05 04:10
  UTC 10 were `COMPLETED_RECEIPTS` and 5 `IN_PROGRESS`, and 8 of the finished ones were in the OPD-evals batches b21 to b23
  (b21 `COMPLETED_RECEIPTS`, b22 and b23 `QUEUED`), which are newer than the snapshot. When they are added, check their EF:
  the run board gives these students teacher FLOPs 0
  ([`analysis/run_board/README.md`](../analysis/run_board/README.md), "Known issues").

Not covered here: the `veryhard` band (revision 7ee29444, plan directory `qwen3-v2-tis-r5-veryhard-20261127`), the 0.6B runs
and the group-size-4 runs. They are not in the snapshot; their results are in `PROGRESS_LOG.md`.

## 8. Rebuilding the numbers

```bash
cd rl-distill-scripts
<main checkout>/.venv/bin/python -m analysis.run_board.pareto_r3 --plan-root <main checkout>/.scale_train_supervisors \
    --cache-dir /dev/shm/run-board --panels-json /dev/shm/run-board/panels.json \
    --snapshot-json analysis/run_board/snapshots/qwen3_v2_tis_YYYYMMDD.json --note "..."
```

The command reads the plan directories and the `grades.json` objects of the x32 evals on S3 (read only) and starts no job.
Write a new dated snapshot and keep `qwen3_v2_tis_20261204.json`, which this document describes. The tables of section 6 are
plain reductions of the snapshot: 6.1 from `panels[].front`, 6.2 and 6.4 from `runs[].checkpoints`, 6.3 from `opd_runs[]`
against `panels[].front` of the 1.7B panel of the same band.

## 9. Related documents

- [`../scale_train/qwen3_v2/README.md`](../scale_train/qwen3_v2/README.md): the tools that planned and launched these runs,
  the code archives, restart after a reboot.
- [`../analysis/run_board/README.md`](../analysis/run_board/README.md): FLOPs, split-sample score, snapshot format.
- [`../paper/README.md`](../paper/README.md): the paper's math figure. Its data snapshot is older (2026-12-03 18:51 UTC) and
  lacks the smallest rung.
- [`QWEN3_RESULTS.md`](QWEN3_RESULTS.md): the earlier results on the v1 dataset. Historical; superseded by this document for
  the RL-against-distillation comparison.
