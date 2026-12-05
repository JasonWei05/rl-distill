---
title: "Matching Teacher and Student Performance"
subtitle: "Qwen3 base matching, reinforcement learning, and on-policy distillation v1"
date: "29 October 2026"
lang: en-US
---

# Executive findings

The study asks whether the advantage of a 4B RL teacher over direct 1.7B RL depends on its stronger starting behavior, its larger capacity during RL, or both. We first trained a 4B base model to imitate the 1.7B base. We call that model **4B′**. We then RL-trained 4B′ separately on easy, medium, and hard DeepScaleR, and distilled each selected RL teacher into a fresh 1.7B base using **OPD v1**.

The final 4B′-teacher students beat direct 1.7B RL by **3.08, 2.98, and 3.40 percentage points** on easy, medium, and hard. The original 4B teacher remains better on medium and hard, while 4B′ produces the strongest easy student. Best observed validation mean@16 (%), with the student training step after “@”:

| Difficulty | Direct 1.7B RL | 4B RL → 1.7B OPD v1 | 4B′ RL → 1.7B OPD v1 |
| --- | --- | --- | --- |
| Easy | 72.60 @ 470 | 74.19 @ 430 | 75.69 @ 330 |
| Medium | 34.73 @ 680 | 38.29 @ 380 | 37.71 @ 230 |
| Hard | 14.06 @ 910 | 19.54 @ 280 | 17.46 @ 250 |

Three findings establish the scope of that result. First, forward-KL pre-distillation substantially reduced the original 4B base's advantage: 4B′ was close to the 1.7B base on hard, slightly below it on easy, and further below on medium. Second, the reverse direction—training 1.7B to match the 4B base—did not reproduce the stronger teacher's ability. Third, aggregate behavioral matching does not remove the larger model's pretraining history or prove identical internal knowledge. The result supports a useful larger-model RL pathway after approximate base matching; it does not isolate a numerical causal effect of capacity alone.

This report covers the Qwen3 1.7B/4B matching study, its diagnostic 4B-to-30B base-distillation control, and the related v1 OPD compute and two-stage comparisons. All final teacher-to-1.7B OPD comparisons use v1. The abandoned base-matching attempt is explicitly identified. The 14B and Gemma studies are separate experiments.

# 1. Research question and experimental design

Ordinary 4B RL → 1.7B OPD changes two things relative to direct 1.7B RL: the teacher starts with stronger measured base-model behavior, and RL runs in a larger model. The intended ablation holds the measured starting behavior approximately fixed while changing the model that performs RL.

| Path | Starting model for RL | Post-RL student | Purpose |
| --- | --- | --- | --- |
| Direct baseline | Original 1.7B base | The same 1.7B model | Baseline learning with task rewards |
| Same-size control | Original 1.7B base | Fresh 1.7B base via OPD v1 | Check whether an extra OPD stage alone explains the gain |
| Original larger teacher | Original 4B base | Fresh 1.7B base via OPD v1 | Measure the established larger-teacher advantage |
| Matched larger teacher | 4B′, pre-distilled from 1.7B base | Fresh 1.7B base via OPD v1 | Test the larger-model pathway after matching starting behavior |
| Reverse matching arm | 1.7B′, pre-distilled from 4B base | Planned RL/OPD follow-up | Intended reverse control; held because base matching failed |

**Notation.** The prime denotes the result of base-to-base pre-distillation, before RL. The selected 4B′ base is the **step-1000 forward-KL checkpoint**. “4B′ RL teacher @870,” for example, means 870 subsequent RL steps from that checkpoint. OPD step counts refer to the final fresh 1.7B student's own training, starting again at zero.

The 4B′ path is therefore: **1.7B base → forward-KL pre-distillation into 4B → RL in 4B′ → OPD v1 into fresh 1.7B base**. The final 1.7B student is not initialized from the pre-distillation or RL weights.

# 2. Models, data, and evaluation

## Models

The primary models are `Qwen/Qwen3-1.7B-Base` and `Qwen/Qwen3-4B-Base`, pinned to revisions `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` and `906bfd4b4dc7f14ee4320094d8b41684abff8539`. They are dense models with tied embeddings. RL used 2 H100s for 1.7B and 4 H100s for 4B/4B′; final 1.7B OPD used 2 H100s. GPU allocations are implementation details, not measures of training compute.

## DeepScaleR difficulty bands

We use `JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k`, revision `be4dcd8b`. Difficulty was assigned from eight Qwen3-30B-A3B-Base samples per question in a deduplicated pool of 38,796 questions.

| Difficulty | Correct samples out of 8 from the band-defining model | Training questions | Validation questions |
| --- | --- | --- | --- |
| Easy | 4–8 | 3,000 | 300 |
| Medium | 2–3 | 3,000 | 300 |
| Hard | 1 | 3,000 | 300 |

Questions were selected by SHA-256 hash ranking with seed 42; the validation split used seed 43. The forward-KL base-matching phase pooled the three training bands into 9,000 questions. RL and final OPD trained independently within each band. Training seed was 42.

## Shared prompting and scoring

Models receive the zero-shot native ChatML prompt with “Please reason step by step, and put your final answer within `\boxed{}`.” Sampling uses temperature 1, top-p 1, no top-k truncation, and up to 8,192 response tokens. The prompt cap is 4,096 tokens. Grading uses the last well-formed boxed answer and the same strict math verifier used for RL rewards.

We distinguish three measurement types:

- **RL/OPD selection score:** exact validation mean@16 over 300 questions × 16 samples. “Best” in the final tables means the highest observed value in that run, including resumed segments.
- **Base-matching pass@k:** 32 samples per question on each 300-question validation band, scored with the unbiased estimator $1-\binom{n-c}{k}/\binom{n}{k}$, then averaged over questions. pass@1 equals mean@32 on this sample set.
- **Distributional matching:** forward KL on held-out teacher-generated prefixes, plus own-sample negative log likelihood (NLL) per response token as an entropy estimate.

The trainer's logged `best@16` is a with-replacement bootstrap statistic. It is not the offline pass@16 estimator used here. Base-matching n=32 scores and training-time n=16 scores are separate evaluations, so their small numerical differences should not be read as model changes.

# 3. Training recipes

## Base matching: off-policy forward KL

One run per direction trained on the union of easy, medium, and hard. The teacher generated **8 responses per training question**, giving **72,000 trajectories**. Each response position stored the teacher's top-128 log probabilities. We used a **tail bucket** for the remaining probability mass.

| Setting | Adopted base-matching recipe |
| --- | --- |
| Directions | 1.7B base → 4B base; 4B base → 1.7B base |
| Objective | Forward KL over top-128 tokens plus a tail bucket |
| Optimizer | AdamW; betas (0.9, 0.98), weight decay 0.1, gradient clipping 1.0 |
| Learning rate | 2e-6, 100 warmup steps, linear decay to 2e-7 |
| Global batch | 128 sequences |
| Training | 1,000 optimizer steps, approximately 1.78 data passes |
| KL validation | Every 10 steps, on 300 held-out teacher generations |
| Behavioral evaluations | Steps 0, 250, 500, 750, 1000; n=32 on each band |

For teacher distribution $p$, student distribution $q$, and teacher top-128 set $S$, the token loss is

$$\sum_{v\in S}p_v\log\frac{p_v}{q_v} + p_{tail}\log\frac{p_{tail}}{q_{tail}}.$$

This is the KL between 129-category coarse-grained distributions: 128 individual tokens and everything else. It preserves a constraint on total tail mass. It does not measure how probability is distributed among individual tail tokens, and is a lower bound on full-vocabulary forward KL. The values in this report are this coarse-grained quantity, in nats per response token, averaged on teacher prefixes.

## Reinforcement learning

RL used the same GRPO/DAPO-style objective across model families: 64 prompts × 16 responses = 1,024 responses per rollout step, prompt mini-batch 32, two optimizer updates per rollout step, token-mean loss, asymmetric clipping 0.2/0.28, and group-relative task rewards. Dynamic filtering was disabled. There was no KL penalty or entropy bonus. AdamW used learning rate 1e-6 with 20 warmup steps then a constant schedule, weight decay 0.1, betas (0.9, 0.999), and gradient clipping 1.0. A 2,048-token soft overlong buffer starts penalizing responses beyond 6,144 tokens.

RL budgets and early-stopping configurations differed across experiment generations. The original runs used patience 5 evaluations with a 1-percentage-point miss tolerance; 4B′ used patience 10 with the same tolerance and a 1,000-step cap. A score within that tolerance resets the RL miss streak. Thus RL's stopping rule is different from OPD's qualifying-improvement rule described below.

## Final on-policy distillation: v1

The student samples a response, and the fixed RL teacher scores the sampled tokens. The stopped-gradient per-token advantage is the teacher-minus-student log probability, clipped to [−5, 5]. Training uses the policy-gradient form of sampled-token reverse KL, with no task reward or advantage normalization.

| Setting | OPD v1 used in the main comparison |
| --- | --- |
| Student initialization | Fresh Qwen3-1.7B-Base |
| Objective | PG-k1; sampled-token log-ratio advantage clipped to ±5 |
| Learning rate | 2e-6; 20 warmup steps, then constant |
| Batch | 128 prompts × 1 response; one optimizer update per step |
| Sampling | Temperature 1; shared prompt and token limits |
| Rollout correction | IcePop token importance mask [0.5, 2] |
| Validation | Mean@16 on the teacher's corresponding difficulty band |
| Early-stopped phase | Validate every 10 steps; patience 10; min_delta 0.005 |

The final comparison uses `pgk1-base-v1`. The earlier two-stage runs use `pgk1-v1`, with the same nominal v1 learning rate and warmup but a different initialization and an earlier runtime revision. OPD v2, with learning rate 1e-6 and 50 warmup steps, is excluded from these results.

# 4. Why the first matching attempt was rejected

The initial attempt used on-policy reverse-KL pre-distillation separately on each band, in both directions, for up to 250 steps. It reduced the student's entropy too far and did not reproduce the source base's accuracy/diversity profile.

For example, on medium, the 4B student at step 250 scored **14.6% mean@16**, while its 1.7B base teacher scored **9.2%**. Own-sample NLL was **0.521** versus **0.892 nats/token**. A higher accuracy was not sufficient: the purpose of this phase was to match the starting behavior, including diversity. The reverse direction also settled near 13.7% on medium with NLL about 0.521, rather than matching the 4B teacher's 20.9% and 0.870.

These are the measurements from the initial n=16 inspection, separate from the later n=32 forward-KL evaluations. The failed attempt was abandoned; its checkpoints were not used to initialize the final 4B′ RL runs.

A related diagnostic trained a 30B-A3B base student from a 4B base teacher using top-128 forward KL without a tail bucket. Task scores approached the teacher, but own-sample entropy remained much lower: on medium, the step-1000 student's NLL was about 0.426 versus the teacher's 0.957. The student assigned about 0.986 probability mass to the teacher's top-128, versus the teacher's 0.970. The truncated loss encouraged deletion of tail mass. This motivated the tail-bucket objective used in the adopted matching experiment.

# 5. Base-matching results before RL

## Forward KL fell substantially for 4B′

| Direction | Before | Step 250 | Step 500 | Step 750 | Step 1000 |
| --- | --- | --- | --- | --- | --- |
| 1.7B base → 4B′ | 0.07924 | 0.05131 | 0.04918 | 0.04832 | 0.04797 |
| 4B base → 1.7B′ | 0.08830 | 0.07570 | 0.07393 | 0.07324 | 0.07283 |

Each row is one pooled-band training run. Its KL is a single aggregate over the mixed-band teacher validation generations; it is not a separate per-band KL. The 4B′ direction fell from **0.07924 to 0.04797 nats/token**, a **39.5% reduction**. The reverse direction fell from 0.08830 to 0.07283, a much smaller reduction.

## Selected 4B′ @1000 versus its 1.7B base teacher

All entries below are percentages from the same offline n=32 evaluation protocol.

| Difficulty | Model | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Easy | 1.7B base | 31.23 | 48.04 | 64.83 | 78.00 | 86.81 | 92.67 |
| Easy | 4B′ @1000 | 29.48 | 46.03 | 63.01 | 76.54 | 85.86 | 91.33 |
| Medium | 1.7B base | 9.33 | 16.48 | 26.99 | 40.41 | 54.93 | 67.33 |
| Medium | 4B′ @1000 | 7.99 | 14.14 | 23.18 | 34.78 | 47.94 | 61.00 |
| Hard | 1.7B base | 3.68 | 6.89 | 12.25 | 20.27 | 31.02 | 44.00 |
| Hard | 4B′ @1000 | 3.77 | 7.00 | 12.36 | 20.47 | 31.35 | 43.67 |

The step-1000 4B′ matches hard closely: pass@1 differs by +0.09 points and pass@32 by −0.33. It is modestly below its teacher on easy: −1.75 points at pass@1 and −1.33 at pass@32. Medium is the weakest match: −1.34 points at pass@1 and −6.33 at pass@32. Describing the selected checkpoint as a perfect match on every band would overstate the evidence.

Own-sample NLL, in nats per response token, provides an additional check:

| Difficulty | 1.7B base | 4B′ @1000 | Original 4B base |
| --- | --- | --- | --- |
| Easy | 0.953 | 1.043 | 1.241 |
| Medium | 0.988 | 0.980 | 1.042 |
| Hard | 1.012 | 1.083 | 0.882 |

These NLL values estimate entropy along each model's own sampled trajectories. They are not cross-model KL values. The adopted forward-KL run avoided the large entropy reduction observed in the first on-policy matching attempt, while still leaving measurable discrepancies.

![Base-model pass@k before RL. Each curve uses 32 samples per question; the selected prime-model checkpoints are step 1000.](../figures/qwen3_matching_base_passk.png)

## Why step 1000 was selected

The user selected the final step-1000 checkpoint because it had the lowest validation KL among the evaluated checkpoints. Earlier steps 500 and 750 were sometimes closer on behavioral metrics: for example, 4B′ medium pass@32 was 69.0 at step 500, 63.7 at step 750, and 61.0 at step 1000, versus 67.3 for the 1.7B base. Lower teacher-prefix KL did not guarantee a better match on the student's generated answers.

This selection matters for interpretation. The RL results below use step 1000 consistently; they do not retrospectively substitute the best-matching checkpoint for each difficulty. A follow-up should compare these initializations explicitly rather than conflate them.

## The reverse direction did not match the stronger base

Each cell is pass@1 / pass@32 (%).

| Difficulty | 4B base teacher | Original 1.7B base | 1.7B′ @1000 |
| --- | --- | --- | --- |
| Easy | 44.44 / 98.67 | 31.23 / 92.67 | 29.10 / 92.00 |
| Medium | 20.61 / 92.67 | 9.33 / 67.33 | 8.71 / 66.33 |
| Hard | 8.42 / 70.33 | 3.68 / 44.00 | 3.52 / 39.67 |

The 1.7B′ student's scores remained near the original 1.7B base rather than approaching the stronger 4B base, especially on medium and hard. The intended reverse ablation therefore did not satisfy its starting-condition requirement. Its RL/OPD follow-up was held, and no result from that unperformed arm is inferred here.

# 6. Reinforcement learning after matching

The table reports the best observed validation mean@16 (%) and the RL checkpoint step.

| Difficulty | Direct 1.7B RL | Original 4B RL | 4B′ RL |
| --- | --- | --- | --- |
| Easy | 72.60 @ 470 | 89.06 @ 500 | 89.90 @ 930 |
| Medium | 34.73 @ 680 | 65.81 @ 510 | 62.02 @ 870 |
| Hard | 14.06 @ 910 | 41.17 @ 560 | 31.33 @ 750 |

The selected 4B′ RL teachers were easy **@930**, medium **@870**, and hard **@750**. The original 4B teachers were easy @500, medium @510, and hard @560. These fixed exports were used for final OPD.

4B′ recovered strong RL performance despite its lower measured starting behavior. It slightly exceeded the original 4B on easy (+0.83 points), but remained below it on medium (−3.79) and hard (−9.83). Its RL performance was substantially higher than direct 1.7B RL on all bands. This is evidence that the larger-model path can learn useful behavior from task rewards after pre-distillation. It does not show that initial-model history is irrelevant.

Actual RL budgets were:

| Family | Easy total RL steps | Medium total RL steps | Hard total RL steps |
| --- | --- | --- | --- |
| 1.7B direct RL | 600 | 760 | 1000 |
| Original 4B RL | 600 | 590 | 600 |
| 4B′ RL | 1000 | 970 | ~780 (last logged eval: 770) |

4B′ easy reached the 1,000-step cap. Medium early-stopped at 970. Hard was manually stopped around step 780 to begin distillation; the last W&B validation was at 770. Its best teacher checkpoint was 750. The original 4B medium run early-stopped at 590; easy and hard reached 600. The 1.7B baseline medium run early-stopped at 760, while easy and hard reached their respective caps. Different model sizes, response lengths, and budgets mean these are not compute-matched RL comparisons.

# 7. Final 1.7B OPD v1 results

## Best achieved scores

| Difficulty | Direct 1.7B RL | 4B RL → 1.7B OPD v1 | 4B′ RL → 1.7B OPD v1 |
| --- | --- | --- | --- |
| Easy | 72.60 @ 470 | 74.19 @ 430 | 75.69 @ 330 |
| Medium | 34.73 @ 680 | 38.29 @ 380 | 37.71 @ 230 |
| Hard | 14.06 @ 910 | 19.54 @ 280 | 17.46 @ 250 |

The corresponding differences are in percentage points:

| Difficulty | 4B OPD − direct RL | 4B′ OPD − direct RL | 4B′ OPD − 4B OPD |
| --- | --- | --- | --- |
| Easy | +1.58 | +3.08 | +1.50 |
| Medium | +3.56 | +2.98 | -0.58 |
| Hard | +5.48 | +3.40 | -2.08 |

![Final 1.7B validation performance. Every OPD bar uses v1 and a fresh base student. The bars summarize best observed checkpoints, not equal-compute runs.](../figures/qwen3_matching_final_scores.png)

4B′-teacher OPD beats direct 1.7B RL on every band. Its advantage over ordinary 4B-teacher OPD is confined to easy (+1.50 points); the original 4B teacher is better on medium (+0.58) and hard (+2.08). The medium difference is small enough that repeated seeds and independent evaluation are particularly important before attributing it to a stable effect.

The final 1.7B students do not reproduce their larger RL teachers' full task performance. For example, 4B′ medium goes from **62.02% in the RL teacher to 37.71% in its 1.7B student**; original 4B medium goes from 65.81% to 38.29%. “Matching” in this study refers primarily to the pre-RL starting behavior, not a claim of lossless compression after RL.

## How many OPD steps were taken, and why

| Teacher | Difficulty | Teacher RL checkpoint | OPD steps taken | Best OPD step |
| --- | --- | --- | --- | --- |
| 4B | Easy | 500 | 440 | 430 |
| 4B | Medium | 510 | 480 | 380 |
| 4B | Hard | 560 | 350 | 280 |
| 4B′ | Easy | 930 | 330 | 330 |
| 4B′ | Medium | 870 | 260 | 230 |
| 4B′ | Hard | 750 | 310 | 250 |

All six runs eventually stopped under the OPD early-stopping rule. During that phase, validation ran every 10 steps. An improvement counted only if the score was **strictly greater than the previously accepted best plus 0.005**—a gain exceeding 0.5 percentage points. Ten consecutive evaluations without such a gain ended the run, corresponding to about 100 training steps.

The original 4B-teacher runs first had a 250-step budget without early stopping, then were extended to a 500-step cap. Medium was extended again from its initial stop at 360, with a cap of 560, after inspection showed its actual maximum at the stopping boundary and a strict-threshold artifact. It eventually stopped at 480. The 4B′-teacher runs started with a 500-step cap and early stopping enabled. Some initial sweep evaluations occurred every 5 steps; extended phases used every 10.

The **best observed checkpoint**, the **early-stopping accepted best**, and the **final checkpoint** can differ. Small new highs may count as misses, explaining how 4B′ easy can have its observed best at the same step that training stops. This report uses actual observed maxima. Any later independent evaluation should explicitly load the listed checkpoint rather than assume that a `best_hf` pointer identifies that maximum.

## Same-size OPD control

| Difficulty | 1.7B RL teacher | 1.7B RL → 1.7B OPD v1 | OPD steps taken |
| --- | --- | --- | --- |
| Easy | 72.60 @ 470 | 72.60 @ 190 | 230 |
| Medium | 34.73 @ 680 | 34.77 @ 170 | 190 |
| Hard | 14.06 @ 910 | 13.73 @ 170 | 180 |

The same-size students approximately reproduce their 1.7B RL teachers: their best differences from direct RL are 0.00, +0.04, and −0.33 points. This argues against the gain from 4B/4B′ teachers being explained simply by adding any extra v1 OPD stage. The exact maxima above were refreshed from W&B; older notes sometimes quote the early-stopping accepted best instead.

# 8. Compute and two-stage context

## Medium FLOPs comparison

The existing medium sweep trains ordinary 4B RL teachers to steps 20, 50, 100, 150, 200, and 250, then applies OPD to fresh 1.7B students. Each sweep dot selects the best score within the student's first 200 steps. Its x-coordinate includes teacher RL through the selected checkpoint plus OPD through the selected student step.

The full-run best-teacher anchor uses 4B RL @510. Its teacher costs **29.9710 EFLOP**. Exact OPD step 200 scores **36.00%** at **31.4789 EFLOP** total; the best within the first 200 steps is **36.9167% at step 190**. The extended run's best is **38.2917% at step 380**, at **32.8880 EFLOP** total, including **2.9170 EFLOP of OPD**. Direct 1.7B RL peaks at **34.7292% at step 680**, at approximately **8.6 EFLOP**.

![Medium compute comparison. The broken x-axis separates the intermediate-teacher sweep from the best-teacher anchor. The star uses the full extended run; the diamond marks exactly OPD step 200.](../figures/qwen3_flops_matched_opd_vs_rl_medium.png)

This demonstrates a higher achieved score at greater training compute. It does not establish a universal compute-efficiency advantage. Below roughly 6 EFLOP, the recorded direct-RL curve generally leads the intermediate-teacher sweep; later OPD points exceed the direct-RL plateau. There is no corresponding completed FLOP ledger for the entire 4B′ path in this report.

## What is counted as a FLOP

The ledger estimates essential model computation. Linear model operations use approximately $2NT$ FLOPs for a forward pass and $6NT$ for forward plus backward, with response-output projection and length-dependent causal attention added. Per-step sampled trace lengths are scaled to the logged token-length means. RL includes generation and useful training; OPD includes student generation, teacher scoring, and student training. Teacher RL cost is charged in full to each plotted student, without amortizing it across multiple students.

The accounting excludes validation, padding, checkpoint recomputation, repeated old-log-probability passes, I/O, and experiment-search costs. It stops charging teacher training at the selected checkpoint. It also applies the existing idealized zero-advantage exclusion, treating all-correct/all-wrong RL groups as generation-only in the ledger. Actual GPU computation can be higher, and reward penalties can complicate the relationship between correctness groups and exact zero advantage. These figures are algorithmic estimates under the stated convention, not hardware-counter measurements. One EFLOP is $10^{18}$ FLOPs.

A complete 4B′ compute comparison would additionally charge generation of the 1.7B teacher traces and the 1,000-step forward-KL pre-distillation before 4B′ RL. Those costs are not included in the ordinary-4B figure.

## Two-stage off-policy → OPD v1

The earlier two-stage experiment used 1,000 off-policy distillation steps from the same original 4B RL teacher, then OPD v1. Scores below are logged validation mean@16 (%); “@” gives the OPD step.

| Difficulty | OPD v1 from fresh base | Off-policy 1000 → OPD v1 | Two-stage OPD steps taken |
| --- | --- | --- | --- |
| Medium | 38.29 @ 380 | 38.25 @ 120 | 120 |
| Hard | 19.54 @ 280 | 19.69 @ 110 | 120 |

Medium two-stage **38.25% @120** is essentially tied with pure OPD **38.29% @380**, a 0.04-point difference. On hard, two-stage **19.69% @110** is 0.15 points above pure OPD **19.54% @280**. Fewer OPD steps do not imply lower total compute, because the earlier off-policy stage and its teacher traces also cost compute.

These historical two-stage jobs ran an earlier v1 runtime (`5c6d47d5`), before the `global_batch_info` normalization fix (`07e9460f`) used in later runs. Consequently this is useful context, not a tightly controlled initialization-only comparison. No two-stage easy result is claimed here.

# 9. Analysis and limits of the conclusion

**What the data support.** Approximate base-performance matching does not eliminate the advantage of training a larger teacher and distilling it into 1.7B. The 4B′ route still gains about three points over direct RL in each band. The same-size control approximately matches direct RL, making a generic benefit from an extra OPD phase an insufficient explanation. Original 4B retains an advantage on medium and hard, consistent with some useful effect of its stronger starting model or a better trajectory through RL.

**Why this is not a clean capacity-only decomposition.** 4B′ was initialized from pretrained 4B weights. Matching a finite set of task scores, pass@k values, and teacher-prefix KL cannot show that its prior representations or knowledge have been erased. RL may exploit latent capabilities that the matching evaluations do not reveal. In addition, 4B′ is not an exact behavioral match on medium, and the intended reverse control did not work.

**Budget and selection confounds.** Original 4B and 4B′ teachers used different RL caps and stopping policies; OPD also stopped at different steps. Model size and response length change cost per step. Reported maxima are chosen on the same validation sets used for monitoring, creating selection optimism. Early-stopping thresholds affect which checkpoints are accepted and how long a run continues.

**Statistical and generalization limits.** These are seed-42 trajectories on 300 questions per band. There are no multi-seed confidence intervals for the reported differences. Repeated generations of the same question are correlated, so uncertainty should be assessed at the question level. Independent held-out and out-of-distribution evaluations of the final 4B′-OPD best checkpoints are needed before generalizing the result beyond these bands. Existing math-suite results from older two-stage experiments do not substitute for that evaluation.

**Distributional limits.** The forward-KL metric groups all tail tokens into one bucket and is measured on teacher-generated prefixes. It can improve while the student's own generated-solution pass@k becomes worse. Own-sample NLL is an additional behavioral check, not a proof of distributional equality. Nor does matching aggregate pass@k prove that two models solve the same individual questions.

Taken together, the strongest defensible conclusion is: **a 4B model brought close to 1.7B base behavior can still become a useful RL teacher whose v1 OPD students outperform direct 1.7B RL; the experiment suggests a benefit from the larger-model learning path, while leaving capacity, retained pretraining information, and compute incompletely separated.**

# 10. Recommended next experiments

1. **Independently evaluate the selected checkpoints.** Re-evaluate direct RL, ordinary-4B OPD, and 4B′ OPD with identical sampling seeds and question sets. Report pass@1, pass@k, response lengths, and paired question-level bootstrap intervals; include the math suite or another held-out set.
2. **Repeat the main comparison across seeds.** Prioritize medium and hard, where teacher families differ and the matching control is least exact. Report run-level variation rather than only maxima.
3. **Test the pre-distillation checkpoint choice.** Compare 4B′ initializations at 500, 750, and 1000 under the same RL/OPD budgets. Define the behavioral matching criterion in advance, using accuracy, pass@k, entropy, and per-question agreement, not only minimum aggregate KL.
4. **Account for the entire 4B′ pipeline.** Add trace generation, forward-KL training, RL, and OPD to a consistent FLOP ledger, and compare at fixed compute. State explicitly whether teacher costs are amortized across students.
5. **Revisit the failed reverse arm separately.** Establish that 1.7B′ actually matches the stronger base before treating it as a valid reverse control. A failure to do so is itself a result, rather than a reason to assume an unmeasured arm worked.

These are proposed follow-ups. Preparing this report did not launch, resume, stop, or alter any training job.

# Appendix: sources and reproducibility

## Primary run records

Metrics for completed runs were checked from W&B on 29 October 2026 using per-metric `run.history`, preserving resumed segments. The primary comparison was checked earlier the same day; teacher, same-size-control, and two-stage values were refreshed during report preparation. The source snapshot retains exact numerical values and run IDs.

| Run family | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Direct 1.7B RL | [Easy](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-easy-es5-s42-v1) | [Medium](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-medium-es5-s42-v1) | [Hard](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-hard-es5-s42-v1) |
| Original 4B RL | [Easy](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-easy-es5-s42-v1) | [Medium](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-medium-es5-s42-v1) | [Hard](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-hard-es5-s42-v1) |
| 4B′ RL | [Easy](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-easy-p4b1000-es10-s42-v1) | [Medium](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-medium-p4b1000-es10-s42-v1) | [Hard](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-hard-p4b1000-es10-s42-v1) |
| 4B → 1.7B OPD v1 | [Easy](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4be-s500-to-q1p7b-base-pgk1-base-v1-s42) | [Medium](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4bm-s510-to-q1p7b-base-pgk1-base-v1-s42) | [Hard](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4bh-s560-to-q1p7b-base-pgk1-base-v1-s42) |
| 4B′ → 1.7B OPD v1 | [Easy](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4bpe-to-q1p7b-base-pgk1-base-v1-s42) | [Medium](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4bpm-s870-to-q1p7b-base-pgk1-base-v1-s42) | [Hard](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4bph-s750-to-q1p7b-base-pgk1-base-v1-s42) |
| Same-size OPD v1 control | [Easy](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q1p7be-s470-to-q1p7b-base-pgk1-base-v1-s42) | [Medium](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q1p7bm-s680-to-q1p7b-base-pgk1-base-v1-s42) | [Hard](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q1p7bh-s910-to-q1p7b-base-pgk1-base-v1-s42) |

Two-stage records: [medium](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4bm-to-q1p7b-pgk1-v1-s42) and [hard](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4bh-to-q1p7b-pgk1-v1-s42). Forward-KL base-matching runs are in the W&B project `rl-distill/qwen3-4b-base-distill-v1`, with display names `q1p7b-base-all-to-q4b-base-bs128-s1000-lr2e-6-g4` and `q4b-base-all-to-q1p7b-base-bs128-s1000-lr2e-6-g4`.

## Stored artifacts

- **Report data:** `figures/qwen3_matching_teacher_student_performance.json`. Includes the main run comparisons, refreshed teacher/control/two-stage histories, the completed base-matching evaluations, and the existing FLOP ledger.
- **Base-matching source report:** [qwen3_distill_vs_teacher.md](../figures/qwen3_distill_vs_teacher.md) and its JSON; generated by `analysis/qwen3_distill_vs_teacher_report.py` from S3 evaluations and W&B KL histories.
- **Abandoned on-policy matching inspection:** [qwen3_predistill_inspection.md](../figures/qwen3_predistill_inspection.md) and its JSON.
- **Recipes and implementation:** [RECIPES.md](RECIPES.md), `analysis/qwen3_flops_matched_opd_vs_rl.py`, `scale_train/launch_qwen3_onpolicy_distill.sh`, and `dapo/validation_early_stopping.py`.
- **Run decisions and extensions:** [PROGRESS_LOG.md](../PROGRESS_LOG.md). Older rounded summaries can contain stale accepted-best values; use this report's cited run snapshots for the exact maxima reported here.
- **Dataset:** [DeepScaleR easy/medium/hard bands](https://huggingface.co/datasets/JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k).

All S3 paths below are under `s3://scale-ml/genai/rl-distill/`:

| Artifact | Relative S3 path |
| --- | --- |
| 4B′ selected initialization | `qwen3-4b-base-distill-ckpts-v1/q1p7b-base-all-to-q4b-bs128-s1000-lr2e-6/global_step_1000/huggingface/` |
| Base-matching behavioral evaluations | `qwen3-4b-base-distill-evals-v1/<direction>-bs128-s1000-lr2e-6/step_<N>/<band>/` |
| 4B′ RL checkpoints | `qwen3-4b-base-rl-full-checkpoints/qwen30b-<band>-p4b1000-es10/global_step_<N>/` |
| Final OPD checkpoints | `qwen3-opd-full-checkpoints/<SPEC>-pgk1-base-v1/global_step_<N>/` |

For 4B′ final OPD, the specs are `q4bpe-to-q1p7b-base`, `q4bpm-s870-to-q1p7b-base`, and `q4bph-s750-to-q1p7b-base`. For original-4B OPD, they are `q4be-s500-to-q1p7b-base`, `q4bm-s510-to-q1p7b-base`, and `q4bh-s560-to-q1p7b-base`. Select the explicit student steps in Section 7 when exporting the best observed models.
