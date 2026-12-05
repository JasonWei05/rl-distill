# 4B RL teacher → 4B′ student: OPD v1 versus direct 4B′ RL

> **Status:** frozen mid-run snapshot, last updated 2026-11-05 20:28 UTC while the hard run was still training. Final numbers: the "4B′ student" table of [figures/qwen3_primary_eval32_comparison_20261105.md](../figures/qwen3_primary_eval32_comparison_20261105.md) (300 questions × 32 responses, updated 2026-11-07 10:50 UTC) and [figures/qwen3_4b_prime_hard_opd_best_vs_final_20261106.md](../figures/qwen3_4b_prime_hard_opd_best_vs_final_20261106.md) (hard: selected step 250 versus final step 350).

**All three runs were submitted at 05:09:34 UTC on 2026-11-05, borrowing true/high.
As of 20:28 UTC, easy and medium training and all eight comparison evaluations
are complete and verified. Hard continues training; both fixed control evaluations are verified.**
Latest verified hard validation: **39.0833% at step270**, with **2/10 stopping misses**. The best remains **41.2292% at step250**; training has resumed. This is the 16-response training validation, not a final 32-response evaluation.

Easy's final accuracy is 87.3542%, with its raw best 88.0208% at step 210.
The worker exited successfully, durable completion markers were published, and
the final 21-file/four-rank checkpoint audit passed at 10:34:33.
Easy evaluation was submitted as `job_dbm5pbi74hdg07l250r0`, requesting two
H100s on borrowing true/high with automatic recovery. The four tasks are OPD
raw-best 210, final 250, frozen original 4B RL teacher 500, and direct 4B′ RL
930, all with 32 samples/question and own-sample NLL. The complete validation
history and all exact exports passed preparation checks. Manifest SHA-256:
`5312de36f4c40806179d7075e2f7745166817e309b944745ca7c41769fd9efd3`.
Evaluation state is in `.scale_train_supervisors/q3-p4b-opd-eval-easy-20261105/`;
do not resubmit or regenerate its already-uploaded manifest. Its original handoff
is preserved there as `handoff-at-submission.json`.
The evaluation worker exited successfully at 11:19:39 UTC; ScaleTrain reports
COMPLETED. All four tasks passed artifact verification at 11:21:08. Each has
300 questions ×32 responses, matching dataset/template hashes, complete traces
and grades, recomputed pass@k, and 2,400 own-NLL sequences. Runtime checks verified
two H100s, borrowing true/high, the expected image digest, pinned code and
manifest, TP1/two slots and the requested sampling/NLL protocol. Evidence:
`completion-verified.json` and `result-verification-complete-20261105-1121.json`
in the evaluation directory. No additional easy evaluation is needed.

| Easy evaluation checkpoint | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 | Own NLL (nats/token) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OPD 210, selected best | 87.6146% | 92.8306% | 95.5321% | 96.8372% | 97.4507% | 97.6667% | 0.1960 |
| OPD 250, final | 87.9583% | 93.1015% | 95.6520% | 97.0139% | 97.7658% | 98.3333% | 0.1926 |
| Original 4B RL teacher 500 | 88.6979% | 93.3938% | 95.8439% | 97.3019% | 98.3252% | 99.0000% | 0.1916 |
| Direct 4B′ RL 930 | 89.0000% | 93.4738% | 95.5063% | 96.4692% | 97.1000% | 97.6667% | 0.3087 |

Mean response lengths are 870.30, 857.63, 848.22 and 1,463.85 tokens in table
order; response-cap hit rates are 0.1458%, 0.0417%, 0.0313% and 0.0104%.
The direct-RL task took 23m30s, versus about 12–15 minutes for the others;
its longer answers are consistent with its historical validation length of
1,458.00 tokens at 930. This does not attribute every runtime difference to length.
Direct RL has the highest observed pass@1, exceeding selected OPD by 1.3854
percentage points, while final OPD has higher observed pass@32 than direct RL
by 0.6667 points. The teacher has the highest pass@32 at 99.0000%.
Final OPD is slightly higher than selected OPD in this fresh sample; the original
16-sample validation selection remains step 210, and both endpoints are reported.
These are fresh samples on the existing validation questions, not an independent
test set. Own-sample NLL describes each policy's own responses, not their KL
divergence or an accuracy measure. Full verified summaries and artifact hashes
are preserved in the completion receipt.

Medium evaluation completed at 18:19:39 UTC as `job_dbmatqq74hdg08bpb3mg`. All four tasks passed full artifact verification at 18:23:34. It used two H100s, borrowing true/high, with the same 300-question × 32-response protocol as easy.

| Medium evaluation checkpoint | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 | Own NLL (nats/token) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OPD 170, selected best | 63.9062% | 75.9308% | 84.1605% | 89.7762% | 93.4223% | 95.6667% | 0.5203 |
| OPD 270, final | 64.1354% | 76.4523% | 84.8785% | 90.2938% | 93.5701% | 95.6667% | 0.5239 |
| Original 4B RL teacher 510 | 65.0000% | 77.1028% | 85.2131% | 90.4901% | 94.1104% | 96.6667% | 0.5182 |
| Direct 4B′ RL 870 | 61.3333% | 72.4772% | 80.4225% | 85.9602% | 89.9389% | 92.3333% | 0.4902 |

Selected OPD exceeds direct 4B′ RL by 2.5729 percentage points in pass@1 and 3.3333 points in pass@32. It remains 1.0938 points below its original 4B RL teacher in pass@1. Final OPD scores 0.2292 points above the selected checkpoint in this fresh sample; selection remains step 170 from the original validation history. These are fresh samples on existing validation questions, not an independent test set.

Teacher mean response length is 2,333.38 tokens with no cap hits. Direct 4B′ RL averages 1,834.00 tokens with a 0.0625% cap-hit rate. Each task has 2,400 own-NLL sequences.

Both hard control evaluations are complete and verified. Direct 4B′ RL step750 finished at 19:30:32 UTC; the original 4B RL teacher step560 finished at 19:56:25 UTC. The separate control job `job_dbmcpvq74hdg07l251gg` passed its full worker, ScaleTrain and artifact completion checks. Hard OPD's best/final evaluation awaits training completion.

| Hard evaluation checkpoint | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 | Own NLL (nats/token) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original 4B RL teacher 560 | 40.1042% | 54.4153% | 67.0962% | 76.6538% | 83.1902% | 87.6667% | 0.6051 |
| Direct 4B′ RL 750 | 30.9271% | 41.7171% | 52.0077% | 61.2268% | 69.4740% | 77.0000% | 0.7748 |

This control uses 300 questions ×32 responses, averages 2,387.38 response tokens, has no cap hits, and includes 2,400 own-NLL sequences. Its historical RL training was manually stopped before an established plateau. Both results and the whole-job completion receipt are preserved in `qwen3-all-eval32-20261105/jobs/q3-all32-hard-controls-20261105/`. The original teacher averages 3,066.59 response tokens with no cap hits.

A local completion-observation bug mistook S3 CLI timeouts for missing markers, called cancellation on completed work, and submitted one redundant replacement (`job_dbmck1274hdg08bpb3qg`). The replacement reused all four saved outputs and exited successfully at 18:27:01. Both jobs currently report COMPLETED. The supervisor has been guarded against further submissions, and the observer now distinguishes unavailable reads from missing markers. Evidence: `completion-verified.json` and `result-verification-latest.json` in `.scale_train_supervisors/q3-p4b-opd-eval-medium-20261105/`. The submitted manifest is unchanged.

Hard retains its original job and W&B IDs and now has worker UID
`83a6f6bf-c917-469b-a199-d6f89d7cc39d`. Its rolling step-65 recovery checkpoint
passed all 20 files and four scheduler/RNG states at 08:40:47, with LR 2e-6 and
zero stopping misses. Runtime restoration now passes for all four ranks' model,
Adam, scheduler and RNG state, dataloader restore control flow, stopping history
and the original W&B identity. Update 66 completed at 09:06:33 with finite loss
0.0133635, gradient norm 0.230422 and LR 2e-6. Teacher/student source identities
also match the original launch. Permanent checkpoint 70 now passes its complete
four-rank audit and current-worker/W&B agreement at 37.9792%, a new best with zero
stopping misses. Recovery is verified through this new checkpoint; see
`readmission-0856-post-recovery-checkpoint-verified.json` in the same run directory.
Evidence: `runs/q3-p4b-opd-hard-20261105/readmission-0856-recovery-through-update.json`
and `readmission-0856-source-config-verified.json` in the same directory.


| Difficulty | ScaleTrain job ID | W&B run |
|---|---|---|
| Easy | `job_dbm0v3a74hdg08bpb1k0` | [Easy OPD](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4be-s500-to-q4b-init-p4b1000-pgk1-v1-20261105-s42) |
| Medium | `job_dbm0v3a74hdg07l24vu0` | [Medium OPD](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4bm-s510-to-q4b-init-p4b1000-pgk1-v1-20261105-s42) |
| Hard | `job_dbm0v3a6jud007gk8580` | [Hard OPD](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4bh-s560-to-q4b-init-p4b1000-pgk1-v1-20261105-s42) |

Best verified validation results as of 2026-11-05 19:23 UTC:

| Difficulty | Original 4B RL teacher | Direct 4B′ RL best | 4B RL → 4B′ OPD v1 best | OPD minus direct 4B′ RL |
|---|---:|---:|---:|---:|
| Easy | 89.0625% at500 | 89.8958% at930 | 88.0208% at210 | −1.8750pp |
| Medium | 65.8125% at510 | 62.0208% at870 | 65.3958% at170 | +3.3750pp |
| Hard | 41.1667% at560 | 31.3333% at750 | 41.2292% at250 | +9.8958pp |

These are the original seed42 teachers and direct4B′ RL controls, with new
OPD students initialized from the same pre-RL4B′ checkpoint. OPD is 0.4167pp
below its teacher on medium and 0.0625pp above on hard; direct4B′ RL remains
highest on easy. Medium OPD is complete; hard OPD is unfinished. Direct4B′ hard was manually
stopped before an established plateau, and these are validation-selected
results, so the hard gap does not establish a converged performance ceiling.

All three have matching worker metrics, permanent checkpoint state and W&B.
Easy's new raw best is 88.0208% at 210, a 0.2500-point gain over its tracked
best of 87.7708% at 150. This does not clear the 0.5-point qualifying threshold,
so it retains tracked step150. Step 240 was 87.0000% with nine misses;
step 250 was 87.3542% with ten misses and triggered stopping. Final evaluation selects
the raw best, currently210. Evidence: `easy-step210-complete-agreement.json` and
`easy-step210-raw-vs-tracked-best.json`, including the complete validation history.
At130, medium reached a new raw best of 64.0208%, improving by 0.2083 points
over tracked best 63.8125% at 110. It then retained tracked step 110 and two
stopping misses. Its step-130 checkpoint and worker/W&B agreement are verified;
see `medium-step130-complete-agreement.json` and
`medium-step130-raw-vs-tracked-best.json`. The earlier 90 result
(62.7083%) had narrowly missed the qualifying threshold; its historical receipt
is retained. Hard reached a new raw best of 38.0625% at 90, while its stopping
tracker remains at 37.9792% at 70 with two misses. See
`hard-step90-complete-agreement.json` and `hard-step90-raw-vs-tracked-best.json`.
All three latest results agree across worker/checkpoint/W&B; easy's final
agreement is in `easy-step250-complete-agreement.json`.
Medium's step170 is fully verified at a new best65.3958%. It exceeds the
tracked63.8125%@110 by1.5833 points, so both raw and tracked best now point to170
and its stopping streak resets from five misses to zero. All21 files/four rank
states and worker/W&B agree; see `medium-step170-complete-agreement.json`.
Medium's next validation at180 returned64.3125%, retaining its best170 and
one stopping miss. Its upload completed12:34:53; all21 files/four rank states
passed at12:37:16 and worker/W&B agree. See
`medium-step180-complete-agreement.json`. Training has continued beyond180.
Medium190 is now fully verified at64.0625%, retaining best65.3958%@170 and
two stopping misses. All21 files/four rank states passed13:02:29 and worker/W&B
agree; see `medium-step190-complete-agreement.json`. Training continues.
Medium220 is fully verified at63.5417%, retaining the same best170 and five
stopping misses. Its full checkpoint and worker/W&B agreement pass; see
`medium-step220-complete-agreement.json`. Training continues beyond220.
Medium230 is fully verified at63.8542%, retaining best65.3958%@170 and six
of ten stopping misses. All21 checkpoint files/four rank states and worker/W&B
agree; see `medium-step230-complete-agreement.json`. Training continues.
Medium240 is fully verified at64.2083%, retaining best65.3958%@170 and seven
of ten stopping misses. Its full21-file/four-rank checkpoint audit and
worker/W&B agreement pass. The worker continued past240; see
`medium-step240-complete-agreement.json`.
Medium250 is fully verified at64.8542%,retaining best65.3958%@170 and eight
of ten stopping misses. All21 files/four rank states and worker/W&B agree;
see `medium-step250-complete-agreement.json`. Medium260 is fully verified at
64.8542%, retaining best65.3958%@170 and nine of ten stopping misses. All21
files/four rank states and worker/W&B agree; see
`medium-step260-complete-agreement.json`. The worker continued through263.
The following validation at270 reached the stopping threshold, as verified below.
Medium270 has now triggered early stopping at63.8333%, with ten misses and
best65.3958%@170. All21 files/four rank states, worker metrics and W&B agree.
The best export and run-completion record were published, the worker exited0
at16:23:00, ScaleTrain reports COMPLETED, and its supervisor recorded
COMPLETED_RECEIPTS. Replaying all28 validation records reproduces the first
stop exactly at270. See `medium-training-completion-verified.json` and
`medium-step270-complete-agreement.json`. The prepared four-task comparison
selects student170/final270, original teacher510 and direct4B′ RL870.
Hard's step 100 is fully verified at 39.3333%, improving over both its raw best
and stopping tracker and resetting its misses from two to zero. See
`hard-step100-complete-agreement.json`.
Hard subsequently reached a new raw best of 39.6458% at 110, verified across
worker metrics, all21 checkpoint files/four rank states and W&B. Its 0.3125-point
gain does not exceed the 0.5-point qualifying threshold, so its tracker stays
at100/39.3333% with one miss. Step120 subsequently returned39.0208%, fully
verified across worker/checkpoint/W&B, with two misses out of ten. See
`hard-step120-complete-agreement.json`. Final evaluation will select the raw maximum.
Hard's next validation at130 is fully verified at38.6667%, retaining the same
raw/tracked bests and three misses out of ten. Its upload completed12:47:35;
the complete checkpoint audit and worker/W&B agreement pass. See
`hard-step130-complete-agreement.json`. Validation took1,013.1 seconds versus
1,049.1 at120; mean response length fell from3,148.5 to3,091.5 tokens. The
scheduled validation completed normally and training resumed.
Hard150 is fully verified at39.5000%, still below its raw best39.6458%@110.
It also does not exceed the tracked39.3333%@100 by0.5 percentage points, so
its stopping streak is now five misses out of ten. See
`hard-step150-complete-agreement.json`. Training continues.
Hard160 is fully verified at a new best40.2500%. The gain of0.9167 percentage
points over its tracked39.3333%@100 exceeds the0.5-point threshold, so both
raw and tracked best are now160 and its stopping streak resets to zero.
All21 checkpoint files/four rank states and worker/W&B agree; see
`hard-step160-complete-agreement.json`.
Hard170 is fully verified at39.3125%, retaining best40.2500%@160 and one
of ten stopping misses. All21 files/four rank states and worker/W&B agree.
Generation ran14:40:02–14:56:10, about968seconds; the full checkpoint audit
passed14:59:19 and the worker resumed training. See
`hard-step170-complete-agreement.json`.
Hard180 is fully verified at38.8542%,retaining best40.2500%@160 and two
of ten stopping misses. All21 files/four rank states and worker/W&B agree;
see `hard-step180-complete-agreement.json`. The worker continued training.
Hard190 is fully verified at40.2083%, just0.0417 percentage points below its
best40.2500%@160, with three of ten stopping misses. All21 checkpoint files
and four rank states pass, and worker/W&B agree; see
`hard-step190-complete-agreement.json`. Training has continued beyond190.
Hard200 is fully verified at39.5833%, retaining best40.2500%@160 and four
of ten stopping misses. All21 checkpoint files/four rank states and worker/W&B
agree; see `hard-step200-complete-agreement.json`. Training has continued to201.
Hard210 is fully verified at39.9167%, retaining best40.2500%@160 and five
of ten stopping misses. All21 checkpoint files/four rank states and worker/W&B
agree; see `hard-step210-complete-agreement.json`. Its validation took1,026.62
seconds and training continued to211. No stopping trigger or restart occurred.
Hard220 is fully verified at a new raw best40.6042%, with all21 checkpoint
files, four rank states and worker/W&B metrics agreeing. This is only0.3542
percentage points above tracked best40.2500%@160, below the strict0.5-point
reset threshold, so the stopping counter is6/10. Training continued to224.
Final evaluation will select raw best220 if it remains the maximum; see
`hard-step220-complete-agreement.json`.
Evidence: `hard-step110-complete-agreement.json` and
`hard-step110-raw-vs-tracked-best.json`, including all scheduled validations.
The step110 validation took1,052.95 seconds and averaged3,144.96 response tokens;
it completed normally on the same worker.

Easy 160 and medium 90 passed their four-rank state audits at 08:46:57 and
08:47:13, with matching worker and W&B scores. Evidence:
`easy-step160-complete-agreement.json`, `medium-step90-complete-agreement.json`
and `medium-step90-raw-vs-tracked-best.json`.
Medium 110 passed its four-rank audit at 09:37:32 and agrees with worker/W&B;
see `medium-step110-complete-agreement.json`.
Medium's 65.3958% is 3.3750 points above the best observed direct medium RL
result; these validation-selected results still need the fresh comparison evaluation.

**Hard OPD now exceeds the best observed direct 4B′ RL validation score by
9.8958 percentage points.** Its current best is 41.2292% at250. The
historical direct hard RL run was manually stopped around 780, with its best at
750, so this does not establish that OPD exceeds a fully converged direct RL run.
Medium training is complete and hard remains unfinished; these are training-validation results.

At easy 160, medium 90 and hard 60, mean validation response lengths are
871.3, 2552.2 and 3000.3 tokens; validation including grading took 188.1, 864.5
and 955.1 seconds. Their corresponding training-batch cap-hit values and finite
loss/gradient checks are saved in the length-observation receipts; those cap
measurements describe training batches, not validation truncation. Best-result
receipts are `easy-step150-complete-agreement.json`,
`medium-step90-complete-agreement.json` and `hard-step60-complete-agreement.json`.
Earlier raw-best/tracker differences are retained in the step-specific receipts;
final evaluation always selects the raw maximum.

All three launch commands returned zero. All three workers are Running with zero
restarts and have completed their first optimizer update as of 05:26 UTC. The exact
student and teacher cache paths, difficulty bands and 1,000-step cap passed runtime
verification in all three worker logs. Their initial validation scores agree with
W&B:

| Difficulty | Initial validation mean accuracy | Initial mean response length |
|---|---:|---:|
| Easy | 29.0000% | 785.6 tokens |
| Medium | 8.1667% | 987.7 tokens |
| Hard | 3.5625% | 1,004.5 tokens |

These are the shared pre-RL 4B-prime student's scores **before OPD updates**.
All first updates have finite loss and gradient norm and the expected warmup LR
1e-7. Their receipts are in each run's `first-update-verified.json`; initial score
agreement is in `initial-validation-worker-wandb-agreement.json`.
All three first rolling checkpoints at step5 passed verification of all20 files
and four scheduler/RNG states, with the correct warmup LR5e-7 and initial stopping
state. The first trained validations at step10 are now fully verified as of
05:44 UTC, including all21 files/four rank states per permanent checkpoint,
half-warmup LR1e-6, worker metrics and W&B agreement:

| Difficulty | Before OPD | Step10 | Gain |
|---|---:|---:|---:|
| Easy | 29.0000% | 33.5625% | +4.5625 pp |
| Medium | 8.1667% | 9.2708% | +1.1042 pp |
| Hard | 3.5625% | 4.4375% | +0.8750 pp |

All three step20 results are fully verified as of 06:08 UTC:

| Difficulty | Step20 mean accuracy | Gain from initialization | Mean validation response length |
|---|---:|---:|---:|
| Easy | 64.7917% | +35.7917 pp | 898.2 tokens |
| Medium | 23.2083% | +15.0417 pp | 1,903.2 tokens |
| Hard | 9.1458% | +5.5833 pp | 2,224.4 tokens |

Each permanent checkpoint's 21 files and all four scheduler/RNG states passed;
the schedulers reached step20/LR2e-6, and worker metrics agree with W&B. All 60
warmup updates have finite losses/gradients and the expected learning rates.
Evidence: `all-step20-complete-agreement.json`, the three band-specific step20
receipts, and `warmup-observed-updates.json`.

Medium and hard's step20 validations took 12.7 and 16.4 minutes including grading,
with mean response lengths roughly double step10. Both completed on their original
workers and resumed training without intervention. Longer responses accompanied
the delay; this does not establish the entire cause of the runtime increase.
Continue tracking response length, truncation, and validation time.

Easy subsequently reached **76.2292% at step30** and **81.5000% at step40**,
fully verified at 06:08 and 06:21 UTC respectively, with constant LR2e-6 and zero
stopping misses. Saved-state, worker and W&B agreement is recorded in
`easy-step30-complete-agreement.json` and `easy-step40-complete-agreement.json`.

At 06:14 UTC, medium's step25 training batch averaged 2,889.8 response tokens,
with 14.84% reaching the response cap; hard's step24 batch averaged 3,109.4,
with 19.53% reaching the cap. These are training-batch measurements, not validation
truncation rates. Losses and gradients remain finite. The next validation will
show whether the continued length increase accompanies further accuracy gains;
the approved recipe is unchanged. Evidence: `post-warmup-length-observation.json`.

Training continues under the agreed stopping rule. These are early validation
results, not converged endpoints. Evidence:
`first-recovery-checkpoints-verified.json`, `all-step10-complete-agreement.json`
and the individual `easy/medium/hard-step10-complete-agreement.json` receipts.
The local dependency import delay resolved without restarting or duplicating any
submission. Source evidence: `initialization-sources-verified.json` and
`wandb-startup-verification.json`.

The three new runs start from the same pre-RL 4B′ checkpoint used in the existing direct-RL experiments. Each learns by on-policy distillation from the corresponding completed, seed-42 Qwen3-4B-Base RL teacher. The comparison is therefore direct RL from 4B′ versus OPD into 4B′, with student size and initialization held fixed.

4B′ is Qwen3-4B-Base after 1,000 steps of off-policy forward-KL distillation from the untrained Qwen3-1.7B-Base, with a tail bucket. It is not a checkpoint from subsequent 4B′ RL. Every new OPD run starts with fresh Adam and scheduler state; recovery after interruption restores that OPD run's full training state.

## Runs and existing references

Scores are best training-validation mean accuracy over 300 questions ×16 samples; they are not pass@16.

| Difficulty | Frozen original 4B RL teacher | New run | Existing direct 4B′ RL reference |
|---|---|---|---|
| Easy | 89.0625% at step 500 | 4B RL @500 → pre-RL 4B′ | 89.8958% at step 930 |
| Medium | 65.8125% at step 510 | 4B RL @510 → pre-RL 4B′ | 62.0208% at step 870 |
| Hard | 41.1667% at step 560 | 4B RL @560 → pre-RL 4B′ | 31.3333% at step 750 |

Teacher references: [easy](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-easy-es5-s42-v1), [medium](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-medium-es5-s42-v1), [hard](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-hard-es5-s42-v1).

Direct 4B′ RL references: [easy](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-easy-p4b1000-es10-s42-v1), [medium](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-medium-p4b1000-es10-s42-v1), [hard](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-hard-p4b1000-es10-s42-v1).

The current seed-43/44 replicas are unfinished and are not selected as teachers for this batch. All three original seed-42 teacher runs are complete. Direct 4B′ easy reached 1,000 steps and medium stopped at 970. Direct 4B′ hard was manually stopped at about 780 (W&B last logged update 779, best validation 750), so it must not be described as having trained to the cap or established a plateau.

## Exact initialization and data

Shared student export:

```text
s3://scale-ml/genai/rl-distill/qwen3-4b-base-distill-ckpts-v1/q1p7b-base-all-to-q4b-bs128-s1000-lr2e-6/global_step_1000/huggingface
```

The historical RL model-cache path is `/tmp/gemma4_init_model/s3_96ef720170a9` in all three W&B configs. Recomputing the entrypoint's URI hash matches this exact export. Student and teacher exports have matching Qwen3 architecture, vocabulary and tied-embedding settings, with 8,822,894,520 bytes of safetensors weights each.

Each run uses its corresponding easy, medium or hard DeepScaleR band: 3,000 training questions and 300 validation questions, sampled 16 times per validation. Data seed 42, native Qwen ChatML prompting, 4,096-token prompt limit and 8,192-token response limit follow the established recipe.

Dataset: `JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k`, pinned to `be4dcd8b1fad7d5eb7bf721f0210baf78277aaa9` for these unchanged easy/medium/hard files. The revised very-hard split is outside this experiment.

## OPD v1 and resources

| Setting | Proposed value |
|---|---|
| Objective | PG-k1 on student-generated responses; no task reward |
| Batch | 128 prompts ×1 response; one optimizer update per batch |
| Learning rate | 2e-6, 20-step linear warmup, then constant |
| Advantage clipping | ±5 |
| Rollout correction | IcePop mask [0.5, 2.0] |
| Sampling | Temperature 1, top-p 1, top-k disabled |
| Maximum OPD steps | 1,000 |
| Early stopping | 10 consecutive validations without >0.5 percentage point qualifying improvement over tracked best |
| Validation | Before training and every 10 steps |
| Checkpoints | Permanent full state and HF export every 10; rolling full state every 5 |
| GPUs | 4 H100s per job, 12 if all three run concurrently |
| Scheduling | EKS, borrowing true, high priority; approved by the user |
| Team / product | `egp` / `train.enterprise_rlvr` |
| W&B | Organization `jwwei-carnegie-mellon-university-org`, entity `rl-distill`, project `DAPO` |

OPD's stopping rule is the established qualifying-improvement rule, not the RL rule that tolerates a one-point decline. Raw maximum validation accuracy will be used to select the comparison checkpoint even if OPD's thresholded `best_hf` points to a slightly different step. Final checkpoints are retained and reported separately.

Teacher and student use the established four-GPU FSDP2/vLLM layout: TP1 engines, sleep between phases, 8 GiB student KV cache per GPU, teacher memory utilization 0.20. Runtime code is pinned to the existing `d7ad26b46c5951a32bf4a9d0c94f647522fbd03e` artifact. Each run has distinct S3 checkpoint/artifact prefixes, W&B identity and supervisor state.

The SDK/proxy supervisors retain complete model, Adam, scheduler, RNG, dataloader and stopping state through recovery. They treat status-read failures as unavailable observations. Dedicated cleanup workers handle retired rolling checkpoints. All three recovery supervisors and cleanup workers have been started, together with pod/W&B, checkpoint, rank-state and validation-agreement monitors.

## Analysis and interpretation

The primary comparison is each new OPD result against the corresponding existing direct 4B′ RL result. The original 4B RL teacher is an additional performance reference. After training, evaluate the raw-best and final checkpoints with 32 responses per question for pass@1/2/4/8/16/32, own-sample NLL, response length and truncation. Reuse compatible historical evaluations where available; no evaluation jobs are launched during preparation.

The [prepared evaluation handoff](QWEN3_4B_PRIME_STUDENT_OPD_20261105.evaluation.json)
records completion gates, exact control exports, checkpoint selection, protocol
and unique evaluation identities. It plans one two-H100 job per band on borrowing
true/high using the existing evaluator. Easy and medium evaluations are complete; hard awaits training completion. The
training checkpoint world size is four, independent of evaluation TP1. The older
d06-only controller is not reused because its account, paths and defaults belong
to the earlier experiment. Completed evaluation tasks can be reused on recovery;
an interrupted task is rerun under its unchanged manifest.

The 08:33 UTC historical-control review found exact medium/hard teacher
re-evaluations, but both used only 16 samples per question and have no NLL output
or generation manifest. They cannot provide the requested pass@32-plus-NLL
comparison, so both teachers require the planned fresh evaluation. No compatible
candidate has been established for the other controls in the known roots that
were inventoried; this is not an exhaustive search of all remote namespaces.
Evidence: `eval-control-prefix-inventory.json`, `historical-teacher-eval-candidates.json`
and `eval-control-reuse-decisions.json` in the batch directory. The handoff and
its documentation copy now record these decisions; no evaluation was submitted.

At 09:14 UTC, the exact direct 4B′ RL controls (easy 930, medium 870, hard 750)
passed completion-marker, HF-file-size and architecture checks. The shared
evaluation code still matches its pinned commit. All three current OPD workers
resolve the planned image to the same digest. Registry metadata access is
unavailable under the read-only worker credentials, so image evidence comes from
the actual Running containers; confirm the same digest in each future eval pod.
Evidence: `evaluation-control-export-readiness.json` and
`evaluation-image-running-pod-evidence.json`. At that 09:14 snapshot no OPD
training-completion marker existed. Easy has since completed and its checkpoint
selection/evaluation passed. Medium has also completed; its selected170/final270
evaluation is now complete. Hard final selection remains pending.

This controls model size and student initialization, and tests whether teacher guidance closes the gap left by direct RL from the matched student. It is not a pure causal isolation of pretraining: distillation did not erase the original 4B pretraining history, and historical RL budgets/code differ. The teacher has also undergone RL. Checkpoint selection and these sampled evaluations use the same validation questions, so independent test-set and compute-matched claims would require further work.

## Prepared artifacts and verification

- [Exact JSON plan](QWEN3_4B_PRIME_STUDENT_OPD_20261105.plan.json): sources, output paths, environment, and supervisor/cleanup argv for all three runs.
- [Offline planner](../scale_train/plan_qwen3_4b_prime_student_opd.py): prints JSON, or commands with `--commands`; has no execution mode.
- Local evidence directory: `.scale_train_supervisors/qwen3-4b-prime-student-opd-20261105/`.
- `source-exports.json` verifies all four initialization/teacher exports.
- `reference-runs.json` and `reference-outcomes.json` confirm historical best steps/scores and initialization; hard 4B′ has no normal completion outcome because it was manually stopped.
- `offline-config-verification.json` resolves all three runs through the actual OPD shell launcher into a capture stub, then the actual ScaleTrain backend in dry-run mode with credentials disabled. It checks sources, 4 GPUs, borrowing true/high, v1 loss/batch/LR/warmup, 1,000 steps, stopping settings, W&B entity and recovery arguments.
- `namespace-and-code-verification.json` checks that new S3 namespaces are unused, reference exports exist, and the pinned code artifact is present.

The user approved submission with “can you launch all on borrwoing true.” The local batch plan and `authorization.json` record that approval. Runtime job IDs and current state are recorded in each run's `state.json` after submission succeeds.

At 18:37 UTC the two fixed hard controls were submitted separately as `job_dbmcpvq74hdg07l251gg` (two H100s, borrowing true/high). The original 4B RL step560 and direct 4B′ RL step750 evaluations can proceed while current hard OPD finishes. The hard OPD manifest will contain only its selected/final checkpoints; the separate-control submission is recorded in the handoff to prevent duplicate evaluation.

At 18:50 UTC, hard OPD step240 is fully verified against checkpoint state, worker metrics and W&B:39.625% validation accuracy,8/10 stopping misses. Raw best remains40.6042%@220;tracked qualifying best remains40.25%@160. Validation took1034.22seconds, consistent with1012–1048seconds over the previous four validations. The worker continued to241. Evidence: hard-step240-complete-agreement.json and hard-validation-duration-20261105-1849.json.

At 19:23 UTC, hard OPD step250 is fully verified at a new raw and tracked best of 41.229167%, resetting the stopping counter from eight misses to zero. All 21 checkpoint files, four rank scheduler/RNG states, worker metrics and W&B agree. Validation took 1006.31 seconds; generation ended at 19:17:58, followed by grading and checkpoint upload before the step250 metric at 19:20:08. The worker continued to251. The local cleanup monitor successfully removed22 stale rolling objects after the worker deferred deletion due to its existing S3 permissions. Evidence: hard-step250-complete-agreement.json. Final selection remains pending training completion.

At 19:56 UTC, hard OPD step260 is fully verified at 40.229167%, with one stopping miss out of ten. The raw and tracked best remains 41.229167% at250. All checkpoint rank states, worker metrics and W&B agree; training continues. Evidence: hard-step260-complete-agreement.json.

At 20:27 UTC, hard OPD step270 passed worker, W&B and complete checkpoint-state agreement at 39.083333%, with two stopping misses. The raw/tracked best remains41.229167% at250. The worker proceeded to271. Evidence: q3-p4b-opd-hard-20261105-step270-complete-agreement.json. Keep the existing stopping rule and select the final comparison checkpoint after actual completion.
