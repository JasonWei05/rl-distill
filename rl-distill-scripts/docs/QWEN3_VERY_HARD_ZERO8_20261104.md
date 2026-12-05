# Qwen3 very-hard RL on the entire original 0/8 pool

> **Status:** frozen mid-run snapshot, last updated 2026-11-05 17:52 UTC while the 1.7B, 4B and 14B runs were still training. Final numbers: the two "revised very-hard RL" rows (1.7B, 4B) of [figures/qwen3_all_eval32_20261105.md](../figures/qwen3_all_eval32_20261105.md) (300 questions × 32 responses; the 14B run has no row there) and the three `vhard-zero8` rows of [figures/qwen3_active_training_20261105.md](../figures/qwen3_active_training_20261105.md) (final step and best training validation, observed 2026-11-08 03:08 UTC).

The user replaced the old resample-filtered very-hard band on 2026-11-04.
The current band samples 3,300 questions from all 9,182 original Qwen3-30B-A3B-Base
0/8 questions. The subsequent 16-sample results do not affect eligibility.
Stable hash ranking with selection seed 42 chooses the 3,300; independent
ranking with validation seed 43 selects 300 validation and leaves 3,000 train.

Published dataset: [JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k](https://huggingface.co/datasets/JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k).
The new revision is `5b9063e8f07fe022af825465038b9979ff8aebec`.
The two very-hard Parquets, README and manifest were published together and
downloaded again to verify their hashes. Easy/medium/hard files are unchanged.

| Split | Questions | Published SHA-256 |
|---|---:|---|
| Train | 3,000 | `9b316b05776e02d713d006890579aee86a320272b4de2fd2cc43204163c831a3` |
| Validation | 300 | `6ad7dd9d9415b83c79e113311bd4270d170a49431b741e81034f7fa54c5b750f` |

The local build is `/mnt/efs/jasonwei/verl/data/deepscaler_easy_medium_hard_very_hard_qwen3_30b_a3b_base_zero8_20261104`.
The internal materialized training and validation files are
`/mnt/efs/jasonwei/verl/data/deepscaler_qwen3_30b_very_hard_train.parquet` and
`/mnt/efs/jasonwei/verl/data/deepscaler_qwen3_30b_very_hard_val300_x16.parquet`.
Validation repeats each of the 300 UIDs sixteen times, for 4,800 rows.
All selected records have eight false original teacher flags. Train/validation
UIDs are disjoint, selection is independent of input row order, and no selected
UID overlaps the other three bands. One whitespace-normalized problem occurs
under different UIDs across train/validation; this is recorded in the manifest.
The requested sampling rule was applied without an additional duplicate filter.

The previous band remains available at revision
`9bec69ca0c432e6286cafdf8b26b4c6aa737084e`. Its 1.7B/4B/30B historical runs were
already terminal; the active old 14B run `job_dblce5e5okag07nhh240` was canceled,
its worker disappeared, and its supervisor/rolling janitor were disabled.
Old very-hard supervisor directories have durable STOP markers, including
historical distillation entries referenced by the borrowing fallback watcher.
Old results must retain their old dataset label.

## Latest verified results (2026-11-05 17:52 UTC)

1.7B step490 is fully verified at4.1875%, retaining its best4.3542%@410
with zero stopping misses. Its permanent checkpoint and worker/W&B metrics
agree in the current group `latest.json` and referenced checkpoint audit.

4B step400 is fully verified at a new best11.9583%, up0.5625 percentage
points over its previous best11.3958%@350, with zero stopping misses.
All21 checkpoint files, four rank states and worker/W&B agree; see
`four-b-step400-complete-agreement.json`.

14B has continued to a fully verified new best **11.0417% at step110**, up0.8958
percentage points over step100, with zero stopping misses. All 33 checkpoint
files/eight rank states and worker/W&B agree; see
`fourteen-b-step110-complete-agreement.json`. The recovery described below is
complete, and this is a subsequent normal training checkpoint.

**14B's recovery is fully verified through its new permanent30 checkpoint,
with a new best6.9167% and zero stopping misses.** It continues on borrowing
true/high under its original job ID. It was readmitted at12:04:53; worker UID
`64081c31-bc4e-4c33-b889-73309354b33e` started at12:04:58 on eight H100s.
Its image digest and custom zero8 code artifact match the original launch.
New startup logs confirm the revised dataset revision/both hashes and selection
of rolling25, with the download starting12:07:08 and completing12:14:38.
The new trainer confirmed 3,000 training and 4,800 validation rows at12:15:01.
All eight ranks' model, Adam, scheduler and RNG loads are verified, with Ray
aggregation explicitly recorded in the receipt. The original W&B identity,
global step25, dataloader restore control flow and stopping history are preserved;
the baseline validation was skipped. Update26 completed at12:24:07 with finite
loss0.1936613, gradient norm0.2257683 and LR1e-6. Updates27–29 have also
completed with finite metrics and the same LR, at about2.7 minutes/update.
The first
worker exited at 11:27:30 before completing training; ScaleTrain subsequently
reported QUEUED. No completed-training receipt exists. The latest committed
recovery source is rolling step 25: all 32 files and eight scheduler/RNG states
passed the recovery audit at 11:32:16, with LR 1e-6 and zero stopping misses.
The replacement has restored this state and continued from update26. Updates
26–29 had been logged, and step 30 reached validation/stopping-state save, but
its remote checkpoint was not committed. The provisional 6.6042% at 30 is not
counted as a verified checkpoint result. The underlying interruption cause was
not captured in the available logs; scheduler requeue is independently verified.
Recovery source receipt: `fourteen-b-preemption-1127-checkpoint-readiness.json`.
The run's `readmission-1204-pod-observation.json` and
`readmission-1204-source-selection.json` record the new worker and source checks.
Runtime restoration is verified through the first update. Evidence:
`readmission-1204-recovery-through-update.json` in the run directory.
The replacement's permanent30 upload completed at12:42:59. All33 files/eight
rank states passed at12:43:58, with every scheduler at30/LR1e-6; worker and W&B
agree on6.9167%. This is0.5833 percentage points above its baseline best.
Recovery is complete; see `readmission-1204-post-recovery-checkpoint-verified.json`
in the run directory and `fourteen-b-step30-complete-agreement.json` in the
group directory. The plan now records RECOVERY_VERIFIED_THROUGH_PERMANENT30.
The old worker's uncommitted6.6042% remains excluded; the new committed result
is independently verified. Training has advanced beyond30.

Both smaller runs are advancing on borrowing true/high. Best fully verified
mean validation accuracy: **1.7B 4.3542% at 410** and **4B 11.3958% at 350**.
4B improves by 0.9167 percentage points over its previous best10.4792% at330.
1.7B improved by 0.4167 points over its previous best 3.9375% at 390. These results
have matching W&B history and verified checkpoint audits.
Both had zero stopping misses at their best checkpoints.
Worker logs, all-rank checkpoint state and W&B agree. Receipts include
`one-p7b-step230-complete-agreement.json`
and `four-b-step240-complete-agreement.json`, plus
`one-p7b-step410-complete-agreement.json` and
`four-b-step350-complete-agreement.json` for these bests. The latest fully
verified results are1.7B 4.1250% at450 and4B 10.9583% at370. Both have zero
stopping misses;4B's recovery to within one percentage point of its best
reset its preceding one miss. See `one-p7b-step450-complete-agreement.json`
and `four-b-step370-complete-agreement.json`.
Both latest checkpoints passed their full rank-state audits and then W&B
agreement without intervention after the ordinary history delay.
Scores average 300 questions with 16 samples each.
14B was first admitted at **09:22:12 UTC** on an eight-H100 node, borrowing
true/high, and ran until the interruption described above. Its revised dataset revision, both
hashes, 3,000 train/4,800 validation rows, pinned base model and code artifact,
fresh checkpoint prefix, eight GPUs, 1,000-step cap/20-step warmup and stopping
settings are verified. Baseline validation returned **6.3333%** at 09:35:07;
the first update completed at 09:37:45 with finite loss 0.0950468, gradient norm
0.229205 and expected warmup LR 5e-8. W&B agreement passed at 09:38:31, completing
all startup checks. Its first rolling checkpoint at step 5 passed all32 files
and eight scheduler/RNG states at09:51:50, with LR2.5e-7 and the initial
6.3333% best/zero misses preserved. The first permanent checkpoint at step 10
passed all 33 files and eight scheduler/RNG states at 10:15:26, with the expected
half-warmup LR 5e-7. Worker/checkpoint/W&B agree on **5.6667%** at step 10,
within one percentage point of the 6.3333% baseline, so the stopping streak
remains zero. All first-checkpoint checks are complete; training continues.
Evidence: `first-admission-14b-20261105/first-permanent10-complete-agreement.json`,
`first-admission-14b-20261105/startup-source-checks.json` and the run's
`dataset-runtime-verified.json` and `initial-runtime-verified.json`.
The rolling-state receipt is `q3-14b-rl-vhard-zero8-s42-step5-rolling-state-verified.json`.
The permanent-state receipt is `q3-14b-rl-vhard-zero8-s42-step10-permanent-state-verified.json`.

14B's step-20 validation is now fully verified at **6.1250%**, with the baseline
6.3333% still its best and zero misses. All 33 checkpoint files and eight rank
states passed at 10:54:02. Every scheduler is at step 20/LR 1e-6, confirming
warmup completion; worker/checkpoint/W&B agreement passed by 10:56:26. The worker
has advanced through update 21 with finite loss and gradients. Evidence:
`fourteen-b-step20-complete-agreement.json`. No recovery or restart was needed.

## Fresh training runs

On 2026-11-05 the user changed all three new runs to **borrowing true**, retaining
high priority and automatic full-state recovery. The old queued submissions were
canceled and confirmed to have no pods before replacement supervisors launched.
The dataset, model/seed, image/code artifact, training settings, checkpoint roots
and W&B IDs are unchanged. At 01:04 UTC the API verified every expected runtime
environment value and borrowing true/high for all three replacements. At that
snapshot all were queued: 1.7B/4B awaited schedulable capacity and 14B team GPU quota.

The 1.7B worker started at 01:05:37 UTC and 4B at 01:12:10. Both now pass all
runtime startup checks: the published dataset revision and both hashes, 3,000
train/4,800 validation rows, fresh checkpoint prefix, pinned base model, seed42,
GPU count, 1,000 steps/20-step warmup, stopping settings, baseline/W&B agreement,
and a finite first optimizer update at LR5e-8. Baseline mean accuracy is 1.5417%
for 1.7B and 3.4583% for 4B. Per-run `initial-runtime-verified.json` and
`dataset-runtime-verified.json` record these checks. At 01:26 the direct census
has sixteen Running workers/58 H100s, with only 14B very-hard queued for eight H100s.

Local CLI status calls began timing out under both tested AWS profile settings.
At 01:24 the three local supervisors adopted their existing job IDs through
`supervise_with_proxy.py`, using the existing private read-only pod connection
and persistent ScaleTrain SDK status reads. GPU workers were not restarted.
Live running/queued/canceled checks, suspended-preemption/timeout cases, and log
capture passed before deployment. The adapter requires control-plane status
before treating terminated pods as terminal. Status and log capture now work;
all three checkpoint-cleanup watchers remained live. Evidence:
`borrowing-true-20261105/proxy-adapter-preflight.json` and
`borrowing-true-20261105/proxy-adapter-liveness.json`.

At02:45 a direct process check found the14B local supervisor and its janitor
missing while the same GPU job remained queued. The old tmux session had exited,
so its exact exit trigger could not be recovered. Inspection and a regression
check reproduced a concrete failure path: the ScaleTrain SDK turns API errors
into `SystemExit(1)`, which escaped the adapter's `Exception` handler. The adapter
now treats that as an unavailable observation and retries. A synthetic503 using
the real SDK wrapper followed by a successful read passed without terminating.
The status monitor now checks actual supervisor PIDs and reports missing
processes instead of relying only on saved job status.

At02:50 all three local supervisors adopted their existing job IDs using the
patched adapter. The14B janitor was restored, and process output is persisted
for future diagnosis. The two GPU workers retained their UIDs and continued
training. All three supervisors/janitors and the updated status monitor passed
live verification at02:51. Evidence in `borrowing-true-20261105/`:
`sdk-exit-regression-0249.json`, `liveness-regression-0249.json`,
`sdk-exit-fix-deployment-0250.json`, and `sdk-exit-fix-live-verification-0251.json`.

The 1.7B rolling step5 checkpoint committed at 01:26:24. A direct read-only audit
at 01:32:16 verified all fourteen files and both scheduler/RNG rank states, with
the expected LR2.5e-7 and retained baseline/zero stopping misses. Receipt:
`q3-1p7b-rl-vhard-zero8-s42-step5-rolling-state-verified.json`. The continuous
rank-state watcher begins at the first permanent checkpoint; this direct check
verifies the earlier recovery point. Runtime progress at 01:32 is step7 for 1.7B
and step3 for 4B; 14B remains queued. No GPU job was restarted for monitor timeouts.

The 4B rolling step5 checkpoint committed at 01:36:05; all twenty files and four
scheduler/RNG rank states passed the direct audit at 01:36:21, retaining LR2.5e-7
and zero stopping misses. Both smaller runs therefore have audited recovery points.

The first trained 1.7B validation at step10 scored 1.4167% mean accuracy, versus
the 1.5417% baseline. It retained zero stopping misses at the halfway point of
warmup (LR5e-7). Its permanent checkpoint uploaded at 01:43:07, and all fifteen
files/two rank states passed audit at 01:43:31. W&B agreement passed at 01:47:08,
completing verification of the first trained validation. Receipt:
`first-trained-validation-complete-agreement.json`.

The first trained 4B validation at step10 scored 3.2500%, versus baseline3.4583%,
retaining zero misses at LR5e-7. Generation lasted 3m48s; the permanent checkpoint
uploaded at 01:55:21. All twenty-one files/four scheduler-RNG rank states passed
at 01:56:33, and W&B agreement passed at 01:59:15. Receipt:
`four-b-first-trained-validation-complete-agreement.json`. Both smaller models
now have a verified trained validation and permanent checkpoint. These step10
evaluations occur halfway through warmup; training continues. The 02:00 direct
census retains sixteen Running workers/58 H100s and queued 14B very-hard.

Both smaller models have now completed their20-step warmup at LR1e-6. The
following mean accuracies are fully verified across worker logs, checkpoint
stopping state and W&B as of02:30 UTC; training is unfinished:

| Model | Baseline | Step10 | Step20 | Stopping misses |
|---|---:|---:|---:|---:|
| Qwen3-1.7B-Base | 1.5417% | 1.4167% | 1.6042% | 0 |
| Qwen3-4B-Base | 3.4583% | 3.2500% | 4.0208% | 0 |

These are mean accuracies across300 questions ×16 samples, not pass@16. The
changes are preliminary. The1.7B step20 checkpoint passed all15 files/two rank
states at02:12:34 and W&B agreement at02:14:32. The4B step20 upload finished
02:25:59; all21 files/four rank states passed02:26:32 and agreement passed
02:29:58. Receipts: `one-p7b-warmup-complete-agreement.json` and
`four-b-warmup-complete-agreement.json`. Both workers continued after saving.

The1.7B step30 validation is also fully verified at1.8333%, a new best with zero
misses. Generation ran02:33:27–02:35:54, the checkpoint uploaded02:37:40, and
W&B agreement passed02:41:10. Model/Adam files and both scheduler/RNG states
passed the checkpoint audit. Receipt: `one-p7b-step30-complete-agreement.json`.

The4B step30 score is fully verified at4.7917%, a new best with zero misses.
Generation ran02:48:45–02:51:00, all21 files/four rank states passed audit at
02:55:35, and W&B agreement passed02:57:43. Receipt:
`four-b-step30-complete-agreement.json`. Training continues.

Step40 is fully verified for both smaller models:1.7B scored1.7083%, retaining
best1.8333%@30/zero misses;4B scored a new best4.9167%, zero misses. The4B
checkpoint passed all21 files/four rank states at03:20:40 and W&B agreement
at03:23:19. Receipts: `one-p7b-step40-complete-agreement.json` and
`four-b-step40-complete-agreement.json`.

The1.7B step50 score is fully verified at1.8125%, retaining best1.8333%@30 and
zero stopping misses. Its checkpoint completed03:24:41, all15 files/two rank
states passed03:27:08, and W&B agreement passed03:28:22. Receipt:
`one-p7b-step50-complete-agreement.json`.

The next verified scores are4B4.8125%@50 (agreement03:47:37) and1.7B1.6042%@60
(agreement03:50:39). Both retain zero stopping misses; their best scores remain
4.9167%@40 and1.8333%@30 respectively. Both checkpoints passed all model/Adam
files and scheduler/RNG rank-state checks. Receipts:
`four-b-step50-complete-agreement.json` and `one-p7b-step60-complete-agreement.json`.

The direct census at04:15:18 has16 Running workers/58H100s and one queued
job requesting8H100s: this14B very-hard run. The4B hard43 replica has been
readmitted and verified through its first resumed update. All three new very-hard
jobs retain borrowing true/high and automatic full-state recovery.

Current ScaleTrain job IDs:

| Model | ScaleTrain job ID |
|---|---|
| 1.7B | `job_dbltbjl5a4qg08d8u0tg` |
| 4B | `job_dbltbjl5a4qg08d8u0u0` |
| 14B | `job_dbltbjgj9erg08b8kerg` |

Transition and recovery evidence is in
`.scale_train_supervisors/qwen3-very-hard-zero8-20261104/borrowing-true-20261105/`.
The live supervisor launch arguments include borrowing true for later resubmissions.
Checkpoint-cleanup watchers were restarted after the controlled supervisor switch.

The following submission records describe the superseded borrowing-false jobs:

All three jobs were submitted at approximately 22:57 UTC. The ScaleTrain API
verified all expected environment values, borrowing false, priority high,
one instance each and the requested GPU presets. At 22:57:54 all three were
QUEUED with no worker pod yet; runtime dataset/baseline checks await admission.

The direct API confirmation at 00:52:55 UTC on 2026-11-05 found all three still
QUEUED for team GPU quota, borrowing false/high, with the original job IDs and
2/4/8-GPU presets. No queue position is supplied. The 00:52 Kubernetes census
found no worker for these jobs; the fourteen other authorized workers were
Running on 52 H100s. Startup and recovery monitors remain active.

| Model | ScaleTrain job ID |
|---|---|
| 1.7B | `job_dblrgesamujg08f24f1g` |
| 4B | `job_dblrgeoj9erg07nukb6g` |
| 14B | `job_dblrgesamujg07jqbptg` |

All three new runs start from pinned original base models with fresh Adam,
seed 42, borrowing true, priority high, on EKS. Their checkpoint/artifact
prefixes were checked empty before launch. No old very-hard checkpoint is used.

| Model | H100s | W&B | Max steps | Stopping patience |
|---|---:|---|---:|---:|
| Qwen3-1.7B-Base | 2 | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-very_hard-zero8-v2-es5-20261104-s42-v1) | 1,000 | 5 |
| Qwen3-4B-Base | 4 | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-very_hard-zero8-v2-es5-20261104-s42-v1) | 1,000 | 5 |
| Qwen3-14B-Base | 8, full node | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-14b-very_hard-zero8-v2-es10-20261104-s42-v1) | 1,000 | 10 |

Recipe remains direct DAPO/GRPO, 64 prompts ×16 responses, minibatch 32,
learning rate 1e-6 with 20-step linear warmup, 8,192 response tokens,
temperature 1, and validation every ten steps. A stopping miss means a validation
more than one percentage point below the best; a score within tolerance resets
the streak. A flat plateau alone does not trigger stopping.

Rolling full-state checkpoints every five steps and permanent checkpoints every
ten support automatic recovery of model, Adam, scheduler, RNG, dataloader and
stopping history. Run and W&B identities persist through preemption. Existing
status, checkpoint, rank-state, and worker/W&B agreement monitors are reused.

Code is the verified `d7ad26b4` artifact with only the dataset prep and builder
files overlaid. Immutable artifact:
`s3://scale-ml/genai/rl-distill/code/rl-distill-zero8-v2-4e90df7d6f00eeab.tar.gz`.
Its full SHA-256 and file hashes are saved in `code-artifact.json`.

Live submission, startup, metrics and checkpoint evidence resides under
`.scale_train_supervisors/qwen3-very-hard-zero8-20261104/`.
`plan.json` contains exact configs and recovery commands; `live_status.json`,
`latest_checkpoints.json`, `checkpoint_state_audit_status.json` and `latest.json`
record the latest observations after monitor startup. W&B organization is
`jwwei-carnegie-mellon-university-org`, team/entity `rl-distill`, project `DAPO`.

At 23:00 UTC, all three jobs remained queued. Status, checkpoint, rank-state,
validation-agreement and startup monitors each produced a successful snapshot
and were independently confirmed live. The startup observer checks the pinned
dataset revision and both published hashes before accepting a first finite update.

At 23:24 UTC, direct API checks still show all three QUEUED, borrowing false/high,
with the requested 2/4/8-GPU presets. Kubernetes has no worker for these jobs;
training and runtime dataset verification have not started. The old 14B very-hard
job remains CANCELED with no worker. The other fourteen authorized workers are
Running on 52 H100s, and monitoring/recovery processes continue.

At 23:29 UTC, the API explicitly reported the same reason for all three new jobs:
"Waiting for GPU quota in your team's queue. The job will start once earlier
jobs release capacity." No queue position was supplied. Borrowing false/high
remains in effect; no submission or startup failure was reported.
