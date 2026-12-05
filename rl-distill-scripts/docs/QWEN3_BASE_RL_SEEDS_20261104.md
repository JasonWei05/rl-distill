# Qwen3 base direct RL: seeds 43 and 44

> **Status:** frozen mid-run snapshot, last updated 2026-11-05 18:10 UTC while ten replica runs were still training. Final numbers: the 12 "replica RL" rows of [figures/qwen3_all_eval32_20261105.md](../figures/qwen3_all_eval32_20261105.md) (selected checkpoints, 300 questions × 32 responses, updated 2026-11-07 10:50 UTC) and the per-run final step and best training validation in [figures/qwen3_active_training_20261105.md](../figures/qwen3_active_training_20261105.md) (observed 2026-11-08 03:08 UTC).

Current status, 18:10 UTC on 2026-11-05: **ten replica workers are Running
on32 H100s**, borrowing true/high. 1.7B easy seed44 completed at680;
1.7B medium seed43 completed at520. Its best is33.2083%@470 and final
31.3333%@520. Full checkpoint/export, stopping-history, worker exit0, SDK
completion and supervisor exit are verified in its `completion-verification.json`.
Its baseline0 was rejected by resumed W&B and is preserved separately with
worker/checkpoint agreement; steps10–520 have complete W&B coverage.
The new32-response evaluation backfill now includes this selected checkpoint.

The scheduler requeued 4B easy44 and hard43 around 08:26 under their original
job IDs. Their rolling recovery sources, easy44 325 and hard43 155, passed
20-file/four-rank audits at 08:32:51 and 08:33:14 with LR 1e-6 and zero misses.
Hard43's first replacement disappeared during startup and was requeued again.
Its current replacement UID `3ca7dc73-9306-43c9-9a11-c06d0c15d29c` has been
readmitted and passed full restoration through update 156 at 09:03:42
(loss 0.0640365, gradient 0.131689, LR 1e-6). Its new permanent checkpoint 160
now fully agrees across current-worker logs, four-rank state and W&B at
28.0833%, a new best with zero stopping misses. The recovery is complete;
see its `readmission-0850-post-recovery-checkpoint-verified.json`.

4B easy44's replacement UID `3200d003-1761-41d0-855f-5f5a26b9fbc2` restored
rolling325. All four ranks' model/Adam/scheduler/RNG loads, dataloader restore
control flow, stopping history, skipped baseline and original W&B identity pass.
Update326 completed at08:56:33 with finite loss0.0107241/gradient0.153107/LR1e-6.
New permanent 330 now passes the four-rank audit and worker/W&B agreement:
87.8333%, a new best, with zero stopping misses. Evidence: each run's
`worker-replacement-0850-recovery-plan.json` and easy44's
`readmission-0850-post-recovery-checkpoint-verified.json`.

1.7B easy44's recovery from rolling475 is now verified through its new permanent
480 checkpoint:72.4375%, zero misses,15 files/two rank states audited08:52:01,
and matching current-worker/W&B scores. Its full runtime restore previously
passed through update476. Evidence:
`runs/q3-1p7b-rl-easy-s44/readmission-0834-post-recovery-checkpoint-verified.json`.
It has since improved to a fully verified new best of 73.6250% at step 570.

Latest fully verified validation results as of 17:53 UTC (mean accuracy, not pass@16):

| Model / difficulty | Seed 43 | Seed 44 |
|---|---|---|
| 1.7B easy | 72.8958% at 800 | 72.5208% at 680 (finished) |
| 1.7B medium | 31.1458% at 510 | 32.4583% at 550 |
| 1.7B hard | 11.3958% at 550 | 12.4167% at 620 |
| 4B easy | 88.5833% at 660 | 89.2500% at 620 |
| 4B medium | 62.1875% at 430 | 64.2083% at 310 |
| 4B hard | 36.2083% at 260 | 33.6875% at 260 |

4B hard seed 43 reached a new fully verified best of 36.2083% at step 260,
up 0.6667 percentage points over step 230. All 21 checkpoint files, four rank
states and worker/W&B metrics agree, with zero stopping misses. Evidence:
`four-b-hard43-step260-complete-agreement.json`.

4B hard seed44 also reached a new verified best33.6875% at260, resetting
its stopping misses to zero. All21 files, four rank states and worker/W&B
agree; see `four-b-hard44-step260-complete-agreement.json`.

4B easy seed 43 reached a verified best of 89.0625% at step 650, and seed 44
reached 89.4167% at step 610, up 0.5833 percentage points over its prior best.
Both four-rank checkpoints and worker/W&B metrics agree, with zero stopping
misses. Evidence: `four-b-easy43-step650-complete-agreement.json` and
`four-b-easy44-step610-complete-agreement.json`.

1.7B easy seed43 reached a new fully verified best74.2083% at760,
up0.5625 percentage points over73.6458%@670, with zero stopping misses.
All15 checkpoint files/two rank states and worker/W&B agree; see
`one-p7b-easy43-step760-complete-agreement.json`. Training continues.

1.7B easy seed 44 completed normally at step 680 after five stopping misses.
Final accuracy is 72.5208%; its best is 73.6250% at step 570. The 69 validation
records reproduce the stop exactly at 680. The final two-rank checkpoint,
best HF export, durable completion markers, worker exit 0 and SDK COMPLETED
all pass. Evidence: `runs/q3-1p7b-rl-easy-s44/completion-verification.json`.
Its supervisor briefly misclassified the completion markers as missing, then
its next completion check succeeded and exited without submitting a duplicate.
A durable STOP guard was added and its stale local status corrected to
COMPLETED_RECEIPTS; the original job/W&B IDs are preserved.
The underlying race is now fixed: completion is checked after the status query,
and the outer completion guard persists the completed state. All27 supervisor
regression tests passed. All18 active local supervisors adopted the fixed code
and original job IDs; current process arguments and unchanged worker identities
were independently verified at14:43. Evidence:
`../supervisor-completion-fix-20261105/deployment-complete.json`.

1.7B medium seed 43 recovered to32.4792% at420, resetting its prior four
misses to zero, and then reached a new best32.6667% at440.
4B hard seed43 reached a verified new best35.5417% at230, with zero misses.
Their W&B-history delays resolved normally; complete-agreement receipts
verify both new checkpoints. Medium seed 44 reached a verified best33.2500%
at510, and hard seed 44 reached a verified best 13.0000% at 540.
4B medium seed44 reached a verified best63.6875% at270 and4B easy seed43
reached89.0417% at550. Their permanent checkpoints and worker/W&B agree.
4B medium seed43 reached a new best63.1042% at380, resetting its one stopping
miss to zero. Its complete-agreement receipt verifies all21 files/four rank
states and worker/W&B. 1.7B hard seed43 reached a new best11.6042% at480.
4B hard seed44 reached a verified new best32.5000% at230;1.7B easy seed43
recovered to73.5625% at700, just0.0833pp below best. Their complete-agreement
receipts verify the full checkpoints and matching worker/W&B results.
New bests are fully verified for1.7B medium43 at470=33.2083% and4B hard44
at240=33.3542%, both with zero stopping misses. 4B easy43 recovered to88.4583%
at600, resetting its two misses to zero. Their complete-agreement receipts
verify the full checkpoints and matching worker/W&B metrics.
4B medium seed44 reached a new fully verified best64.7708% at300,
up1.0833 percentage points over63.6875%@270. All21 checkpoint files/four
rank states and worker/W&B agree; see `four-b-medium44-step300-complete-agreement.json`.
Current verified stopping misses:1.7B medium43 at510=31.1458% has4/5;
1.7B easy43 at800=72.8958% has1/5. The prior hard44 misses have reset: 4B hard44 reached a new best33.6875%@260 and1.7B hard44 recovered to12.4167%@620.
All other running replica counters are zero. Flat plateaus alone do not stop RL.
The medium seed-43 step-510 result is fully verified across all 15 checkpoint
files, two rank states and worker/W&B metrics. Its best remains 33.2083% at 470.
If the next validation is again more than one percentage point below that best,
the fifth consecutive miss will trigger stopping. Evidence:
`one-p7b-medium43-step510-complete-agreement.json`.

Each table entry agrees across worker metrics, the permanent checkpoint audit
and W&B. Step-specific receipts preserve these result and stopping-state checks.
Latest table receipt: `validation-snapshot-20261105-1753.json`.

Across all authorized experiments,17 training workers and one evaluation worker
are Running on70 H100s:54 borrowing true and16 borrowing false. Medium OPD
completed at270, and its four-checkpoint evaluation is running on two GPUs. Revised 14B very-hard was readmitted
at12:04:53 under its original job ID and has restored its verified rolling25
checkpoint. Full runtime restoration passes, including all eight ranks' Adam,
scheduler and RNG state, dataloader control flow, stopping state and W&B identity.
Its first resumed update26 completed at12:24:07 with finite metrics and LR1e-6.
The replacement's new permanent30 checkpoint is now fully verified at6.9167%,
a new best with zero misses, including all33 files/eight rank states and matching
worker/W&B results. Its recovery is complete; the other17 training workers
also continue.
Easy OPD has completed at 250 and its
four-model evaluation completed successfully at 11:19:39 UTC. Revised14B very-hard was admitted
at09:22:12 and passed its startup/first-update checks at09:38:31 on eight H100s.
Hard OPD's recovery is now
verified through permanent70, and 4B hard43's through permanent160.

## Earlier monitoring snapshots

Latest fully verified validation snapshot, 05:14 UTC on 2026-11-05. All twelve
replica workers remain Running on 36 H100s, borrowing true/high. Values below
are validation mean accuracy, not pass@16.

| Model / difficulty | Seed 43 | Seed 44 |
|---|---|---|
| 1.7B easy | 71.0625% at 330 | 70.9792% at 350 |
| 1.7B medium | 25.7917% at 200 | 28.0833% at 250 |
| 1.7B hard | 8.3333% at 220 | 9.6250% at 270 |
| 4B easy | 87.0000% at 200 | 86.8542% at 220 |
| 4B medium | 54.4583% at 160 | 52.7500% at 130 |
| 4B hard | 19.1458% at 80 | 18.0625% at 80 |

4B medium44 recovered to a new best 52.7500% at step130, resetting its stopping
counter to zero. Its four rank states and worker/checkpoint/W&B agreement pass.
The current verified validation receipts all show zero stopping misses.
Evidence: `replica-validation-snapshot-20261105-0514.json` and
`four-b-medium44-step130-complete-agreement.json`.

The three approved 4B RL -> pre-RL 4B-prime OPD jobs have also been submitted;
all three workers are Running and initializing. Across all authorized experiments,
19 workers are Running on70 H100s (54 borrowing true,16 false), with only the
new14B very-hard run queued for8 H100s. The counts below are older snapshots.

At 04:45 UTC on 2026-11-05, **all twelve replica workers are Running on 36 H100s**,
borrowing true/high. Five workers were replaced around 04:02; the exact causes
were not established from the captured logs. All five restored their complete
training state and retained their original job and W&B IDs.

All five recoveries are now verified through fresh permanent checkpoints:
1.7B easy44 at320 (69.8750%), 1.7B medium44 at230 (26.3125%),
4B easy44 at200 (86.5417%), 4B hard43 at70 (17.6042%), and
4B hard44 at80 (18.0625%, new best).
These checks cover the current worker's upload, all rank-state files,
scheduler/RNG state, and agreement between worker, checkpoint and W&B.
4B hard44 continued to81 with finite loss/gradient and LR1e-6 after the save.
Both 1.7B and4B medium44 have one stopping miss out of five; all others have zero.
Evidence: `worker-replacements-0402-permanent-followthrough.json` and per-run
`readmission-0402-post-recovery-checkpoint-verified.json`.

Including the other Qwen jobs, 16 workers are Running on58 H100s:42 borrowing
true and16 false. Only the new14B very-hard job is queued, requesting8 H100s.
The separate three-run 4B RL→4B-prime OPD proposal awaits user approval and has
not been submitted; it is excluded from these active and queued counts.

Earlier snapshot as of 03:32 UTC: **eleven replica workers were Running on
32 H100s**, borrowing true/high. Four 4B workers were preempted at about02:06–02:07,
retaining their original job IDs. Easy43, medium44 and hard44 have resumed automatically;
hard43 remains queued for four H100s. All recovery supervisors
and cleanup monitors are live. Their recovery points passed fresh file and
four-rank state audits: easy43 rolling105, hard43 rolling65, medium44 rolling85,
and hard44 permanent50. Easy43 replayed one logged completed update;
hard43 will replay one, and medium44 replayed four. Before preemption, hard44
logged through54 and began its step55 save; that incomplete upload was ignored.
Hard43 awaits runtime restoration on readmission. Per-run evidence:
`preemption-0206-recovery-plan.json` and `preemption-0209-recovery-plan.json`.
Easy43's replacement started02:13:58 and restored rolling105 at02:18:00. Logs
verify model, Adam, RNG and scheduler loading on all four ranks, retained
best83.8958%@90/zero misses/last validation100, skipped initial validation and
the original W&B identity. Update106 completed02:21:46 with finite loss0.0112093,
gradient0.145036 and LR1e-6. Step110 validation set a new best84.6458%, zero
misses; its checkpoint uploaded02:31:09 and all four rank-state checks passed.
W&B agreement passed02:34:28, verifying recovery through a fresh permanent
checkpoint. Evidence: `runs/q3-4b-rl-easy-s43/readmission-0211-recovery-through-update.json`
and `readmission-0211-post-recovery-checkpoint-verified.json`.
Medium44 restored rolling85 and completed its first resumed update86 at03:06:38;
hard44 explicitly rejected incomplete rolling55, restored permanent50, and
completed update51 at03:04:25. Both restorations passed model/Adam/RNG/scheduler,
stopping-state and W&B identity checks, with finite first updates at LR1e-6.
Medium44's new permanent90 checkpoint is fully verified at49.0625%, zero misses,
including all21 files/four rank states and W&B agreement at03:21:55. Receipt:
`readmission-0258-post-recovery-checkpoint-verified.json`. Hard44's permanent60
is fully verified at16.7917%, zero misses: upload completed03:28:02, all21 files/
four rank states passed03:28:39, and W&B agreement passed03:31:36. Receipt:
`readmission-0252-post-recovery-checkpoint-verified.json`. Hard44 also committed a new
rolling55 at03:13:39, passed all20 files/four rank-state checks at03:18:23,
and completed finite update56. The earlier partial upload was correctly ignored.
Evidence: `readmission-0258-recovery-through-update.json` for medium44 and
`readmission-0252-recovery-through-update.json` for hard44, in their run directories.
Both 4B hard replicas previously recovered automatically from preemption and
were verified through new step20 checkpoints, retaining their original job and W&B IDs.
All twelve have a durable, audited full-state
checkpoint and a trained validation verified against worker logs and W&B.
The two earlier 14B hard jobs continue on borrowing false/high,
16 H100s. The old 14B very-hard job was stopped by the user. Of the three fresh
very-hard jobs on the revised all-zero8 split, 1.7B/4B are Running on 2/4 H100s and
14B remains queued for eight H100s. All three use borrowing true/high after
the user's scheduling change. Total running: fifteen workers, 54 H100s;
two queued jobs request twelve H100s. Running allocation is38H100s borrowing
true and16false.

4B hard44 completed step19 before preemption. Its rolling step15 checkpoint
passed a fresh audit of all twenty files and all four scheduler/RNG states;
stopping history retains zero misses. It restored automatically on readmission;
four completed updates were replayed. Warmup continued at step16/LR8e-7,
with the same job and W&B identities. No manual resubmission was made. Evidence:
`runs/q3-4b-rl-hard-s44/preemption-recovery-plan.json`.
Its new pod appeared at00:09:36 and initially waited for node resources. It was
Running by00:10:54. Restore and first resumed update passed at00:19:23. Its fresh
step20 checkpoint now passes all rank-state and W&B checks at10.6875%, zero misses,
and LR1e-6; the worker reached21 at00:37:17. See
`readmission-0009-post-recovery-checkpoint-verified.json`.

Inspection at 23:54 also verified 4B hard43's automatic recovery: it briefly
returned to the queue at23:41, received a replacement worker, restored rolling15,
and completed resumed step16 at LR8e-7 with finite loss/gradient. Model, optimizer,
RNG, scheduler, stopping history and W&B identity were retained. The old worker
had reached19, so four updates were replayed. Its fresh step20 checkpoint is now
fully verified, including all four rank states and W&B agreement at10.8542%.
Warmup completed at LR1e-6, and the worker advanced to21. Receipt:
`runs/q3-4b-rl-hard-s43/readmission-2342-post-recovery-checkpoint-verified.json`.

Latest fully verified validation scores as of 04:45 UTC (mean accuracy over
300 questions ×16 samples; training unfinished). These are latest scores,
not converged or compute-matched seed comparisons.

**1.7B replicas**

| Difficulty | Seed 43 | Seed 44 |
|---|---|---|
| Easy | 71.3542% at step 320 | 70.5833% at step 330 |
| Medium | 24.6458% at step 180 | 26.3125% at step 230 |
| Hard | 8.1042% at step 200 | 9.8125% at step 260 |

**4B replicas**

| Difficulty | Seed 43 | Seed 44 |
|---|---|---|
| Easy | 86.3125% at step 180 | 86.5417% at step 200 |
| Medium | 54.5208% at step 150 | 49.6250% at step 120 |
| Hard | 17.6042% at step 70 | 18.0625% at step 80 |

Worker logs, checkpoint stopping state and W&B agree for every entry.
1.7B medium44 and4B medium44 each have one stopping miss; all other entries have
zero. Both4B hard replicas are advancing after fully verified recovery.

Automatic recovery was verified through resumed updates and fresh permanent
checkpoints for 1.7B medium seed 43, 4B medium seed 43, 4B easy seed 44 and
both 4B hard seeds.
Recovery retains model, Adam, scheduler, RNG, dataloader and stopping state.
Status/checkpoint/state/agreement monitors remain active. Current machine-readable
evidence is in `.scale_train_supervisors/qwen3-base-rl-seeds-20261104/`, including
`initial-checkpoints-complete-2303.json`,
`all-initial-validations-agreed-2324.json` and the continuously updated snapshots.
The separate new very-hard batch is documented in
[QWEN3_VERY_HARD_ZERO8_20261104.md](QWEN3_VERY_HARD_ZERO8_20261104.md).

This adds two data-seed replicas to each existing seed-42 cell: 12 new runs,
18 total results once complete. Both model sizes start from their original
Qwen3 base checkpoints with fresh optimizer states.

| Model | Dataset difficulty | New seeds | GPUs per run | Maximum steps |
|---|---|---|---:|---:|
| Qwen3-1.7B-Base | Easy | 43, 44 | 2 H100 | 1,000 |
| Qwen3-1.7B-Base | Medium | 43, 44 | 2 H100 | 1,000 |
| Qwen3-1.7B-Base | Hard | 43, 44 | 2 H100 | 1,000 |
| Qwen3-4B-Base | Easy | 43, 44 | 4 H100 | 1,000 |
| Qwen3-4B-Base | Medium | 43, 44 | 4 H100 | 1,000 |
| Qwen3-4B-Base | Hard | 43, 44 | 4 H100 | 1,000 |

All 12 jobs request **borrowing true, priority high** on EKS, using the established
2-/4-GPU verl presets. Concurrent total: **36 H100s** (12 for 1.7B, 24 for 4B).
Actual concurrency depends on admission. ScaleTrain team/product: egp / train.enterprise_rlvr.

## Recipe and comparison

The six historical W&B configs were read on 2026-11-04. The user chose 1,000-step
limits for every new replica while retaining the historical early-stopping rule.
Seed 42 had a 600-step cap for 1.7B easy and all 4B bands, and a 1,000-step cap for
1.7B medium/hard. Report both best validation and matched-step results when comparing seeds.

- Direct DAPO/GRPO, 64 prompts ×16 responses per training step; minibatch 32.
- AdamW learning rate 1e-6; 20-step linear warmup, then constant.
- PPO clip 0.2/0.28, token-mean loss, token importance-sampling threshold 2.
- No KL penalty or entropy bonus; 8,192-token responses, 4,096-token prompts,
  soft overlong penalty across the final 2,048 response tokens.
- Native Qwen chat template and boxed-answer instruction, strict boxed-answer grading.
- Train and validation sampling temperature 1, top-p 1.
- Microbatch 8 / padded cap 16,384 on easy; 4 / 8,192 on medium/hard.
- FSDP2 DP2 (1.7B) or DP4 (4B), TP1 rollout engines, 24 GiB KV per engine,
  vLLM sleep enabled and CPU offload disabled.
- Validate before training and every 10 steps on 300 questions ×16 samples.
  The main metric is mean accuracy over these samples, not pass@16.
- Early stopping matches seed 42: five consecutive validations more than one
  percentage point below the best; a score within that tolerance resets the streak.
  A flat plateau within tolerance can therefore run to the step cap.

The dataset is the same pinned Qwen3-30B-defined DeepScaleR split, with 3,000
training and 300 validation questions per band. Easy means 4–8 of 8 correct
base-teacher samples, medium 2–3 of 8, and hard 1 of 8. The published splits
stay fixed. The experiment seed changes `data.seed`, controlling prompt-order
shuffling, following the prior seed convention; engine, minibatch, and rollout
seed defaults remain unchanged. These are data-seed replicas, not a sweep of
every random-number generator.

Models are pinned to the historical revisions:

- 1.7B: `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`
- 4B: `906bfd4b4dc7f14ee4320094d8b41684abff8539`
- Dataset: `be4dcd8b1fad7d5eb7bf721f0210baf78277aaa9`
- Runtime: verified archive `d7ad26b46c5951a32bf4a9d0c94f647522fbd03e` and the
  established prebuilt image. Historical baselines span older runtime revisions;
  this preserves their training recipe, not a bitwise replay of their software.

## Recovery, tracking, and prepared files

Rolling full-state recovery saves every 5 steps and permanent checkpoints with
HF exports every 10. Each run gets its own existing
borrowing supervisor and checkpoint janitor. Automatic resume restores model,
Adam, scheduler, RNG, dataloader, and stopping history, preserving the run ID.
Completion requires durable completion and best-HF artifacts. Monitoring checks
pod progress, finite metrics, validation agreement, and saved checkpoint state.

W&B: organization `jwwei-carnegie-mellon-university-org`, team `rl-distill`,
project `DAPO`. Each prepared run has a unique W&B ID, S3 prefix, state directory,
and tmux session. W&B links become live when each worker initializes logging.

The full launch and supervisor argument arrays, environments, and per-run configs
are in `.scale_train_supervisors/qwen3-base-rl-seeds-20261104/plan.json` and
`runs/<run-id>/run.json`. The six source W&B configs are saved alongside them.
The prepared commands use the generic repository launcher, avoiding the older
Qwen wrapper's hardcoded seed 42. The preparation-only STOP files were removed
after the user's launch authorization. Recovery supervisors preserve borrowing
true on every relaunch; recreating a run's STOP file disables further launches.

All 12 local launcher dry-runs and reference/config consistency checks passed
at 18:17:53 UTC on 2026-11-04. These verified seed routing, borrowing flags,
GPU counts, step limits, core training settings, unique identities, and STOP
files without submitting jobs or loading runtime credentials. Evidence:
`.scale_train_supervisors/qwen3-base-rl-seeds-20261104/preflight.json`.
After authorization, all 12 launch configs were checked again with the 1,000-step
cap and recovery arguments; `authorized-preflight.json` records that check.

## Submitted runs

W&B links become available when workers initialize logging.

| Model | Difficulty | Seed | ScaleTrain job | W&B |
|---|---|---:|---|---|
| 1.7b | easy | 43 | `job_dblngnsc4kr007k62gc0` | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-easy-es5-repl-20261104-s43-v1) |
| 1.7b | easy | 44 | `job_dblngnsc4kr007k62gb0` | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-easy-es5-repl-20261104-s44-v1) |
| 1.7b | medium | 43 | `job_dblngnjlcqi0089hagkg` | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-medium-es5-repl-20261104-s43-v1) |
| 1.7b | medium | 44 | `job_dblngnrlcqi007k8hn0g` | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-medium-es5-repl-20261104-s44-v1) |
| 1.7b | hard | 43 | `job_dblngnsc4kr00887n4tg` | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-hard-es5-repl-20261104-s43-v1) |
| 1.7b | hard | 44 | `job_dblngnsc4kr00887n4u0` | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-1.7b-hard-es5-repl-20261104-s44-v1) |
| 4b | easy | 43 | `job_dblngnjlcqi0089hagk0` | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-easy-es5-repl-20261104-s43-v1) |
| 4b | easy | 44 | `job_dblngnrlcqi007k8hmvg` | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-easy-es5-repl-20261104-s44-v1) |
| 4b | medium | 43 | `job_dblngnsc4kr00887n4ug` | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-medium-es5-repl-20261104-s43-v1) |
| 4b | medium | 44 | `job_dblngnrlcqi007k8hmv0` | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-medium-es5-repl-20261104-s44-v1) |
| 4b | hard | 43 | `job_dblngnrlcqi007k8hn00` | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-hard-es5-repl-20261104-s43-v1) |
| 4b | hard | 44 | `job_dblngnsc4kr007k62gbg` | [Run](https://wandb.ai/rl-distill/DAPO/runs/q3-4b-hard-es5-repl-20261104-s44-v1) |

Verification: `sdk-submission-verification.json` checks all remote environment
overrides, allocation, borrowing, and priority against the plan.
`initial-pod-verification.json` records the initial queue state.
The four `q3-base-rl-seeds-*` monitors cover pod/W&B status, checkpoint manifests,
scheduler/RNG/stopping state, and worker/W&B/checkpoint validation agreement.

At 18:35 UTC, the existing read-only `rl-distill-local-api-watch` backup was
extended to include all 12 replicas and follow their supervisor job IDs after
preemption. Its private pod/log proxy was retained; no GPU jobs were restarted.
The first collection verified all 12 identities without errors. This supplements
the four batch monitors during slow CLI authentication or shared-filesystem
reads. Evidence: `local-api-watch-deployment.json` and
`local-api-watch-verification.json` in the batch directory.

After direct CLI pod reads timed out, the primary status monitor also switched
to the existing proxy, retaining a bounded CLI fallback. Live pod/log reads and
a socket-failure fallback check passed. Its fresh 12-run collection at 18:46:39
UTC had no errors; all runs were still awaiting admission. No GPU jobs were
restarted. Receipts: `proxy-transport-deployment.json` and
`proxy-transport-verification.json`.

The first admission is `q3-1p7b-rl-medium-s43`, job
`job_dblngnjlcqi0089hagkg`. Its worker was created at 18:54:34 UTC and became
Running at 18:57:46, using two H100s. The SDK independently reconfirmed borrowing
true/high and the expected `p5.48xlarge:2` allocation. Runtime dependencies
were downloading normally at 18:58 UTC. Receipt:
`runs/q3-1p7b-rl-medium-s43/first-admission.json`.


## Runtime and first preemption, 19:02 UTC

The first worker confirmed the pinned Qwen3-1.7B-Base model, seed 43,
64-prompt batches, 1,000 total steps, 20 warmup steps, validation every 10,
and patience 5 with a 0.01 miss tolerance. FSDP and vLLM initialized, and W&B
started under `rl-distill/DAPO`. No validation or training update completed.
At 19:02:05 UTC the worker exited; ScaleTrain explicitly confirmed preemption
to free capacity for a higher-priority job and returned the same job ID to
QUEUED. No duplicate job was submitted. There was no training checkpoint yet,
so its next admission will initialize from the same pinned base model.

By 19:02:08, easy seed 43 and hard seed 44 had Running containers, and easy
seed 44 and medium seed 44 were creating containers. Seven other jobs had
not yet been admitted. Including the preempted medium seed 43, eight jobs
were awaiting capacity. All 12 recovery supervisors and checkpoint janitors,
plus all four batch monitors, were verified live at 19:01 UTC.

Receipts: `recovery-liveness-1901.json`, `admission-census-1902.json`, and
`runs/q3-1p7b-rl-medium-s43/{runtime-config-verification,first-interruption-sdk}.json`.


At 19:05 UTC, runtime logs independently confirmed the model revision, seeds,
difficulty data, two-GPU allocation, 1,000-step cap, 20-step warmup, and stopping
policy for easy seed 43, easy seed 44, medium seed 44, and hard seed 44.
Each has a `runs/<run-id>/runtime-config-verification.json` receipt. All four
had initialized W&B by 19:06:49. At 19:07:42 their workers were Running with
no fatal errors, but no validation result or training update had been logged
yet. The other eight replicas remained queued; medium seed 43 retained its
original job ID after scheduler preemption.


## First validation and optimizer update

The first four baseline evaluations completed before any optimizer update:

| Run | Initial validation mean accuracy | Worker logged at (UTC) |
|---|---:|---|
| 1.7B easy seed 43 | 31.9583% | 19:09:52 |
| 1.7B easy seed 44 | 31.8333% | 19:10:44 |
| 1.7B medium seed 44 | 9.2708% | 19:11:15 |
| 1.7B hard seed 44 | 3.7500% | 19:10:40 |

These are mean accuracies over 300 questions ×16 samples, not pass@16.
Easy seed 43 completed its first optimizer step at 19:11:43 UTC: loss
0.184720, gradient norm 0.270746, LR 5e-8. All are finite and the LR matches
step 1 of the 20-step warmup to 1e-6. This verifies the first actual training
update on the two-GPU easy configuration. Recovery checkpoints begin at step 5.

Evidence: per-run `initial-validation-and-training.json`, plus
`runs/q3-1p7b-rl-easy-s43/first-finite-update.json`.


All four admitted 1.7B runs have now completed a verified finite first update:
easy seed 44 at 19:12:39 (loss 0.231249, gradient norm 0.307300), hard seed 44
at 19:13:01 (loss 0.469186, gradient norm 0.381933), and medium seed 44 at
19:13:32 (loss 0.305354, gradient norm 0.340624), joining easy seed 43 above.
All four used LR 5e-8, matching the first warmup step. Evidence:
`first-four-finite-updates.json` and each run's `first-finite-update.json`.


## First recovery checkpoints verified

All four admitted 1.7B workers saved complete step-5 rolling checkpoints:

| Run | Upload committed (UTC) | State audit passed (UTC) |
|---|---|---|
| Easy seed 43 | 19:19:16 | 19:20:44 |
| Easy seed 44 | Before 19:20:10 step-5 log | 19:20:44 |
| Medium seed 44 | 19:22:48 | 19:23:03 |
| Hard seed 44 | 19:22:34 | 19:23:03 |

Each checkpoint contains 14 files, approximately 20.66 GB, including model and
Adam shards, dataloader state, early-stop state, and scheduler/RNG state for
both ranks. Every scheduler is at step 5 with LR 2.5e-7. Stopping state retains
the initial validation at step 0 with patience 5 and 0.01 tolerance; the first
post-training validation remains due at step 10. All workers continued after
saving. These checks verify saved recovery state without interrupting a run to
force a resume test.

Receipts: `<run-id>-step5-rolling-state-verified.json` and
`first-four-recovery-checkpoints.json` in the batch directory.


## Easy seeds 43 and 44, step 10

| Run | Baseline | Step 10 | Change (percentage points) | Early-stop misses |
|---|---:|---:|---:|---:|
| 1.7B easy seed 43 | 31.9583% | 32.2917% | +0.3333 | 0 |
| 1.7B easy seed 44 | 31.8333% | 31.9583% | +0.1250 | 0 |

Both scores are small increases halfway through the 20-step warmup; they do
not establish a performance trend. The metric is mean accuracy over 300
questions ×16 samples, not pass@16. Both permanent checkpoints committed
at 19:33 UTC on 2026-11-04. All 15 files and both ranks' scheduler/RNG states
passed audits at 19:34:26 and 19:34:29 respectively, with scheduler step 10 and
LR 5e-7. Losses and gradients are finite. Worker, W&B, and checkpoint scores
agreed by 19:35:48, after both workers continued to step 11.

Evidence: `easy-step10-comparison.json`, the per-run step-10 permanent-state
receipts, and `runs/<run-id>/step10-worker-wandb-checkpoint-agreement.json`.
Medium seed 44 and hard seed 44 are running their step-10 evaluations; their
trained scores were not available at this observation. Eight replicas remain
queued. The three Qwen14 jobs continue on borrowing false.


## Medium and hard seed 44, step 10

| Run | Baseline | Step 10 | Change (percentage points) | Early-stop misses |
|---|---:|---:|---:|---:|
| 1.7B medium seed 44 | 9.2708% | 8.9792% | -0.2917 | 0 |
| 1.7B hard seed 44 | 3.7500% | 3.6042% | -0.1458 | 0 |

Both scores remain within one percentage point of their initial best, so the
configured tolerance correctly leaves the miss counters at zero. Their best
step is still 0, while the latest observed validation step is 10. Warmup is
halfway complete, LR 5e-7, and losses/gradients are finite. The small changes
at step 10 do not establish a performance trend.

The hard and medium permanent uploads committed at 19:38:56 and shortly before
19:39:02 UTC on 2026-11-04. Both 15-file checkpoints and two rank scheduler/RNG
states passed audits at 19:40:25–27. Worker, W&B, and checkpoint score agreement
passed by 19:41:49, after both workers continued to step 11.

Evidence: `medium-hard-step10-comparison.json`,
`medium-hard-step10-worker-checkpoint-agreement.json`, and the per-run state
and worker/W&B/checkpoint agreement receipts. ScaleTrain's 19:37 SDK check
confirmed capacity waits for sampled queued jobs; the previously preempted
medium seed-43 run retained its original queued ID. Receipt:
`queue-observation-1938.json`.


## Easy seeds 43 and 44, step 20 — warmup complete

| Run | Baseline | Step 10 | Step 20 | Gain from step 10 (percentage points) |
|---|---:|---:|---:|---:|
| 1.7B easy seed 43 | 31.9583% | 32.2917% | 39.9167% | +7.6250 |
| 1.7B easy seed 44 | 31.8333% | 31.9583% | 43.1250% | +11.1667 |

Both are new bests with zero stopping misses. Their permanent checkpoints and
both ranks' scheduler/RNG states passed verification; each scheduler is at
step 20 with LR 1e-6, confirming completed warmup. Worker losses and gradients
remain finite. Worker/W&B/checkpoint agreement passed by 19:57:23 UTC on
2026-11-04, and both workers continued training. These remain validation mean
accuracies, not pass@16. The two seeds differ by 3.2083 percentage points at
this early checkpoint; this is not yet a comparison of converged runs.

Evidence: `easy-step20-comparison.json`, the two step-20 permanent-state
receipts, and each run's `step20-worker-wandb-checkpoint-agreement.json`.

## Medium and hard seed 44, step 20 — warmup complete

| Run | Baseline | Step 10 | Step 20 | Gain from step 10 (percentage points) |
|---|---:|---:|---:|---:|
| 1.7B medium seed 44 | 9.2708% | 8.9792% | 11.1667% | +2.1875 |
| 1.7B hard seed 44 | 3.7500% | 3.6042% | 3.7292% | +0.1250 |

Medium has a new best at step 20. Hard remains near its initial score, with
best step still 0. Both have zero early-stop misses and finite losses and
gradients. The metric remains mean accuracy over 300 questions ×16 samples.

Both permanent checkpoints passed full-state audits, including scheduler and
RNG state for both ranks, at 20:07:23 and 20:09:06 UTC on 2026-11-04.
Schedulers are at step 20 with LR 1e-6. Worker/W&B/checkpoint agreement passed
using the 20:09:53 W&B snapshot. Both workers subsequently reached step 21.
There were no new failures or preemptions; four replicas were running and
eight remained capacity-queued at this observation.

Evidence: `medium-hard-step20-comparison.json`,
`medium-hard-step20-worker-checkpoint-agreement.json`, the per-run step-20
permanent-state receipts, and each run's
`step20-worker-wandb-checkpoint-agreement.json`.

## Easy seeds 43 and 44, step 30

| Run | Step 20 | Step 30 | Gain (percentage points) |
|---|---:|---:|---:|
| 1.7B easy seed 43 | 39.9167% | 51.1458% | +11.2292 |
| 1.7B easy seed 44 | 43.1250% | 53.0417% | +9.9167 |

Both scores are new bests with zero early-stop misses and finite losses and
gradients. The permanent checkpoints passed all state audits, including both
ranks' scheduler/RNG states at step 30 and LR 1e-6. Worker/W&B/checkpoint
agreement passed using the 20:17:53 UTC W&B snapshot on 2026-11-04. These are
validation mean accuracies, not pass@16. Evidence: `easy-step30-comparison.json`
and the per-run step-30 state and agreement receipts.

## First 4B replica admitted

4B easy seed 44 was admitted under its original ID
`job_dblngnrlcqi007k8hmvg`; its worker started at 20:14:05 UTC on 2026-11-04
with four GPUs. ScaleTrain confirmed borrowing true/high and the existing
supervisor retained attempt 1. Runtime checks at 20:17:12 verified the pinned
Qwen3-4B-Base revision, easy split, seed 44, four GPUs, max 1000, warmup 20,
patience 5, and tolerance 0.01. Initial validation, finite first update, and
the first recovery checkpoint remain pending at this observation.

This brings the replica batch to five active workers using 12 H100 and seven
queued replicas requesting 24 H100. The three existing 14B workers add 24 H100
on borrowing false. Evidence is in the 4B run's `runtime-config-verification.json`
and `first-admission.json`.

## First 4B baseline and training update verified

4B easy seed 44 scored 46.6458% at step 0, before training. The worker and W&B
agree on this initial mean accuracy over 300 questions ×16 samples. Its mean
response length was 980.66 tokens, with 3.0417% overlong responses.

The first update completed at 20:25:28 UTC on 2026-11-04 with finite loss
0.48038, gradient norm 0.29619, and the expected warmup LR 5e-8. There were no
fatal errors. The first full-state recovery save is due at step 5, and the
first trained validation is due at step 10; neither is claimed complete here.

Evidence: the run's `baseline-worker-metrics.json`,
`baseline-worker-wandb-agreement.json`, and `first-finite-update.json`.

## Hard seed 43 admitted

1.7B hard seed 43's worker started at 20:25:27 UTC on 2026-11-04 under the
original ID `job_dblngnsc4kr00887n4tg`, using two H100. ScaleTrain confirmed
borrowing true/high. Runtime checks at 20:28:55 verified the pinned model
revision, hard split, seed 43, two GPUs, max 1000, warmup 20, patience 5, and
tolerance 0.01. It reached initial validation at 20:29:40, with no observed
fatal errors. The baseline score, first finite update, and first recovery
checkpoint remain pending at this observation.

Six replicas are now active on 14 H100; six remain queued, requesting 22 H100.
The existing three 14B workers use a further 24 H100 on borrowing false.
Evidence: the run's `first-admission.json`, `first-admission-sdk.json`, and
`runtime-config-verification.json`.

## Step-30 medium/hard and step-40 easy results

| Run | Previous validation | Latest validation | Gain (percentage points) |
|---|---:|---:|---:|
| 1.7B medium seed 44 | 11.1667% at 20 | 13.7083% at 30 | +2.5417 |
| 1.7B hard seed 44 | 3.7292% at 20 | 4.2500% at 30 | +0.5208 |
| 1.7B easy seed 43 | 51.1458% at 30 | 56.5417% at 40 | +5.3958 |
| 1.7B easy seed 44 | 53.0417% at 30 | 55.9583% at 40 | +2.9167 |

All four are new bests with zero early-stop misses and finite losses/gradients.
The worker logs, W&B histories, and audited permanent checkpoints agree.
Both ranks' saved schedulers are at the respective training step with LR 1e-6.
Easy seed 43's last pending state audit finished at 20:37:52 UTC on 2026-11-04.
These are validation mean accuracies, not pass@16; the runs are still early
in training. Evidence: `medium-hard-step30-comparison.json`,
`easy-step40-comparison.json`, and the per-run state and agreement receipts.

## First 4B recovery checkpoint and hard seed-43 update

The 4B easy seed-44 rolling checkpoint at step 5 passed its audit at 20:36:07
UTC on 2026-11-04. Its 20 files total 48.28 GB and include model/Adam shards,
dataloader and stopping state, and scheduler/RNG state for all four ranks.
Each scheduler is at step 5 with LR 2.5e-7. Initial validation state is retained
with best 46.6458% at step 0 and zero misses. The read-only audit completed
without interrupting the worker. Receipt:
`q3-4b-rl-easy-s44-step5-rolling-state-verified.json`.

1.7B hard seed 43's initial score was 3.6458%, confirmed in both worker logs and
W&B. Its first update completed at 20:36:14 with finite loss 0.30491, gradient
norm 0.32452, and LR 5e-8. Its own first recovery checkpoint remains due at
step 5, and first trained validation at step 10. Receipts are in that run's
`baseline-worker-wandb-agreement.json` and `first-finite-update.json`.

## Hard seed-43 first recovery checkpoint verified

The 1.7B hard seed-43 rolling checkpoint at step 5 passed its read-only audit
at 20:46:23 UTC on 2026-11-04. Its 14 files total 20.66 GB and include
model/Adam shards, dataloader and stopping state, and scheduler/RNG states
for both ranks. Both schedulers are at step 5 with LR 2.5e-7. The saved
stopping history retains its 3.6458% initial best at step 0 and zero misses.
The first trained validation is still due at step 10. Receipt:
`q3-1p7b-rl-hard-s43-step5-rolling-state-verified.json`.

The ScaleTrain recheck in `queue-observation-2040.json` confirmed all 12
replicas retain borrowing true/high and their original IDs: six active and
six capacity-queued. The three existing 14B jobs remain borrowing false/high.

## 4B medium seed 43 admitted

The worker started at 20:47:40 UTC on 2026-11-04 under original job ID
`job_dblngnsc4kr00887n4ug`, with four H100 and borrowing true/high. Runtime
configuration passed all checks at 20:51:19: pinned Qwen3-4B-Base revision,
medium split, seed 43, four GPUs, max 1000, warmup 20, patience 5, tolerance
0.01. Initial validation started at 20:52:01. Baseline agreement, finite first
update, and first recovery checkpoint remain pending at this observation.
Its admission and runtime receipts are in the run directory.

Seven replicas now use 18 H100, with five queued for a further 18 H100. The
three existing 14B workers add 24 H100 on borrowing false. All 12 recovery
supervisors, 12 checkpoint janitors, and four batch monitors passed process
liveness checks at 20:51:19.

## First trained 4B evaluation and 1.7B easy step 50

| Run | Previous validation | Latest validation | Gain (percentage points) |
|---|---:|---:|---:|
| 4B easy seed 44 | 46.6458% at 0 | 48.8750% at 10 | +2.2292 |
| 1.7B easy seed 43 | 56.5417% at 40 | 59.0000% at 50 | +2.4583 |
| 1.7B easy seed 44 | 55.9583% at 40 | 58.6875% at 50 | +2.7292 |

All three are new bests with zero stopping misses and finite losses/gradients.
The worker logs, W&B histories, and audited permanent checkpoint states agree
using the 20:55:54 UTC W&B snapshot on 2026-11-04. The 4B checkpoint includes
all four rank states, with scheduler step 10 and LR 5e-7, halfway through
warmup. The two 1.7B checkpoints have both ranks at step 50 and LR 1e-6.
These remain validation mean accuracies, not pass@16.

Evidence: `four-b-easy-seed44-step10-comparison.json`,
`easy-step50-comparison.json`, and the per-run state and agreement receipts.

## Medium/hard seed 44, step 40

| Run | Step 30 | Step 40 | Change (percentage points) |
|---|---:|---:|---:|
| 1.7B medium seed 44 | 13.7083% | 15.9583% | +2.2500 |
| 1.7B hard seed 44 | 4.2500% | 4.2083% | -0.0417 |

Medium has a new best at step 40; hard's best remains step 30. The small hard
decline is within the configured one-percentage-point tolerance, so both
have zero misses. Worker logs, W&B, and audited checkpoint states agree using
the 20:59:54 UTC snapshot on 2026-11-04. Losses/gradients are finite; both ranks
of each run have saved scheduler step 40 and LR 1e-6. Evidence:
`medium-hard-step40-comparison.json` and the per-run state/agreement receipts.

## 4B medium seed 43 baseline and first update

Initial mean validation accuracy was 20.3125%, confirmed in worker logs and
W&B. Mean response length was 1165.56 tokens, with 3.1250% overlong responses.
The first training update completed at 20:59:34 UTC on 2026-11-04, with finite
loss 0.31798, gradient norm 0.25556, and the expected warmup LR 5e-8. Its first
recovery checkpoint is due at step 5, and its first trained validation at
step 10. Evidence: the run's `baseline-worker-wandb-agreement.json` and
`first-finite-update.json`.


## Preemption recovery and baseline logging, 21:19 UTC

The latest complete 4B easy seed-44 recovery checkpoint is rolling step 15.
It passed the full state audit at 21:18:31: 20 files and all four ranks'
scheduler/RNG states, preserving the step-10 validation best of 48.8750%
and zero stopping misses. The medium seed-43 rolling step-5 checkpoint was
already fully audited. Both jobs remain queued under their original IDs;
actual checkpoint restoration awaits readmission. The runtime restore code
was compared byte-for-byte with the deployed `d7ad26b4` revision and matches.

1.7B medium seed 43 was readmitted at 21:03 and completed finite updates
through step 3 by 21:18. There was no completed checkpoint before its earlier
preemption, so initialization from the pinned base model was expected.
Its new baseline is 9.5417% mean accuracy, from the worker's step-0 validation;
response length was 947.35 tokens and overlong fraction 1.2292%.
W&B resumed with internal step 1 and explicitly rejected this repeated step-0
log. The baseline is preserved in `runs/q3-1p7b-rl-medium-s43/baseline-worker-metrics.json`
and the source worker log; W&B agreement is not claimed. Subsequent training
updates are reaching W&B normally. The first update has finite loss 0.388539,
gradient norm 0.360079, and LR 5e-8. Its step-5 recovery checkpoint committed at 21:23:06 and passed the full
two-rank state audit at 21:23:22, with scheduler LR 2.5e-7. The 9.5417%
baseline agrees exactly between the worker and saved stopping state;
`baseline-worker-checkpoint-agreement.json` records that check.


## 4B medium seed 44 startup preemption, 21:28 UTC

The worker became Running at 21:25:10 on four H100s, borrowing true/high,
but was preempted during initialization. A direct ScaleTrain query at
21:28:29 explicitly confirmed higher-priority preemption and return to
QUEUED under the same job ID. The captured log contains no completed update,
initial validation, or fatal traceback. The supervisor remains live and will
retain the automatic recovery path. Startup matched the model, seed, band,
step cap, and stopping policy; the warmup message had not appeared, so full
runtime verification remains pending readmission. Per-run receipts are
`interruption-2128-sdk.json` and `interruption-2128-worker-evidence.json`.


## First full-state automatic recovery verified, 21:36 UTC

The 1.7B medium seed-43 worker was replaced after completing step 7. Its
replacement retained the original job ID and automatically restored rolling
checkpoint 5. Both ranks loaded model, Adam, RNG and scheduler state; global
step and stopping history were restored, and initial validation was skipped.
The first resumed update, step 6, completed at 21:35:56 with finite loss
0.225177, gradient norm 0.293397, and LR 3e-7, matching the continuing warmup.
Two completed updates need replay; no manual restart was required. This is
an observed restore followed by a successful training update, not only a
checkpoint-file audit. Receipt:
`runs/q3-1p7b-rl-medium-s43/second-readmission-recovery-verified.json`.

At step 70, easy seeds 43/44 reached 61.4583%/61.2500%, fully verified across
workers, checkpoints and W&B. Gains from step 60 were 1.3542/1.3958 percentage
points, with zero stopping misses. See `easy-step70-comparison.json`.


## Recovery verified through a fresh validation and checkpoint, 21:54 UTC

The resumed 1.7B medium seed-43 run scored 10.0417% at step 10, up 0.5000
percentage points from its 9.5417% baseline. Its new permanent checkpoint
committed at 21:49:42 and passed the full two-rank state audit at 21:51:10:
15 files, LR 5e-7 on both ranks, and zero stopping misses. Training advanced
to step 11, and the score now agrees across worker, checkpoint and W&B.
The step-0 baseline remains independently preserved from the worker and
checkpoint because W&B rejected the repeated step-0 log. Evidence:
`medium-seed43-step10-comparison.json` and the per-run step-10 receipts.

Medium/hard seed 44 reached 18.4792%/6.0000% at step 60, fully verified,
with gains of 0.6875/0.7292 percentage points from step 50 and zero misses.
See `medium-hard-step60-comparison.json`.
