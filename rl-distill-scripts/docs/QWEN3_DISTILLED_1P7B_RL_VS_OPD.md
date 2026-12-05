# Distilled 1.7B: direct RL versus 1.7B RL teacher on-policy distillation

Submitted 2026-11-01 **21:39Z** after user approval. As of **2026-11-04 07:29 UTC**, all six training runs and their best/final-checkpoint sampled evaluations are complete. Easy direct RL stopped at step 710; medium and hard direct RL reached step 1000. OPD v1 stopped at steps 350/260/270 for easy/medium/hard. Training completion receipts and final checkpoints are verified.

## Completed comparison

Both arms start from the same 1.7B checkpoint obtained by off-policy distillation from the 0.6B base model. The OPD arm uses the corresponding original-base 1.7B RL teacher. Each row below uses the checkpoint selected by the training validation score; pass@k is then measured with 32 sampled responses on each of the 300 validation questions. The checkpoint-selection and sampled-evaluation questions overlap, so this is not an independent held-out test or a multi-seed comparison.

| Difficulty | Direct RL step | Direct RL pass@1 / pass@32 | OPD v1 step | OPD v1 pass@1 / pass@32 |
|---|---:|---:|---:|---:|
| Easy | 660 | 71.9896% / 95.6667% | 260 | 71.5313% / 98.0000% |
| Medium | 890 | 32.0625% / 78.0000% | 260 | 33.1354% / 86.0000% |
| Hard | 990 | 11.6563% / 50.0000% | 170 | 13.2813% / 57.6667% |

Easy direct RL has slightly higher sampled pass@1 at the validation-selected checkpoints, while OPD has higher pass@32 at every difficulty and higher pass@1 on medium and hard. Final checkpoints are reported separately in the [full comparison](../figures/qwen3_distilled_1p7b_rl_vs_opd.md); they were not substituted for the validation-selected checkpoints to maximize the displayed sampled score.

The last evaluation to finish was medium direct RL (`job_dblddam5okag07nhh27g`), which exited successfully at 07:28 UTC. Its best checkpoint at step 890 scored 32.0625% pass@1 and 78.0000% pass@32; its final step 1000 scored 30.8021% and 75.6667%. Both checkpoints' per-k scores were independently recomputed from the saved 300×32 grades, and source identities, NLL summaries, and nonempty artifacts passed audit. Evidence is in `d06-grid-20261101/evaluation_checks.jsonl`, `eval_status.json`, and `eval_watcher_state.json`.

## Earlier monitoring notes

The dated entries below preserve observations made while training was in progress; the completed comparison above supersedes their status statements.

**Hard RL progress, 2026-11-03 11:06 UTC:** step 940 scored 11.458333%.
Its permanent checkpoint and both scheduler/RNG shards verified. The best
remains 12.0625% at 890; because the new score is within the configured
one-percentage-point tolerance, the saved stopping miss count reset to zero.
Training continues. Evidence: `rl-hard940-verified.json` in the d06 controller.

**Medium RL progress, 2026-11-03 11:00 UTC:** step 720 scored 29.520833%,
below its 30.791667% best at 650. All checkpoint files and both scheduler/RNG
shards verified. The saved state records one stopping miss out of five and
no trigger. Evidence: `rl-medium720-verified.json` in the d06 grid controller.

**Hard RL progress, 2026-11-03 10:44 UTC:** step 930 scored 10.958333%,
below its 12.0625% best at 890. The permanent checkpoint and both
scheduler/RNG shards verified. The saved stopping state records one miss
out of five and no trigger; this score is more than one percentage point
below the best. Training and the completion-to-evaluation watcher continue.
Evidence: `rl-hard930-verified.json` in the d06 grid controller.

**Saved progress, 2026-11-03 10:19 UTC:** medium step 710 scored 30.3125%;
hard step 920 scored 11.6250%. Both permanent checkpoints passed all file-size
checks and both ranks' scheduler/RNG audits. Their best validations remain
30.791667% at 650 and 12.0625% at 890. Both have zero current early-stopping
misses because these results remain within the configured one-percentage-point
tolerance. Their final sampled evaluations still await natural completion.
Evidence: `rl-medium710-verified.json` and `rl-hard920-verified.json` in the
d06 grid controller.

**Easy RL completion, 2026-11-03 08:31 UTC:** training stopped at step 710
after five validations more than one percentage point below its best. Best
validation is 72.770833% at step 660; terminal validation is 71.333333% at 710.
The ScaleTrain job is COMPLETED and its worker exited 0. The terminal checkpoint,
best checkpoint, best-HF export and natural early-stop completion receipt are
independently verified. The terminal full checkpoint has 15 files /
24,722,918,277 bytes. Evidence: `rl-easy-completion-verified.json` and
`rl-easy710-verified.json` in the d06 grid controller.

Final sampled evaluation of both checkpoints was automatically submitted as
`job_dbkpmskdqvrg08bf39ng`, two H100s, borrowing false/high. Its manifest selects
exactly best660 and final710 from the complete 72-row validation history.
Both evaluation tasks started on 2026-11-03 at 09:08 UTC, one checkpoint per
GPU. The running worker's code archive digest and six critical runtime files
match pinned commit `0773a137`; the remote task manifest and both exact checkpoint
starts are verified in `q3-d06-eval-rl-easy-v1/runtime-startup-verified.json`.
The evaluation uses the same 300 questions ×32 responses and own-sample NLL
protocol as the completed OPDs.

**Easy RL evaluations completed, 2026-11-03 09:35 UTC:** the ScaleTrain job
is COMPLETED and its worker Succeeded. Both checkpoints' summaries, source
identities and artifact sizes passed audit; all pass@k values were independently
recomputed from the 300 ×32 response grades.

| Easy policy | pass@1 | pass@32 | Own-sample NLL (nats/token) | Mean response tokens |
|---|---:|---:|---:|---:|
| Distilled initialization → RL, best-validation step 660 | 71.9896% | 95.6667% | 0.396054 | 1678.8 |
| Distilled initialization → RL, final step 710 | 71.1042% | 94.6667% | 0.428253 | 1718.7 |
| Distilled initialization → OPD v1, final step 350 | 72.3438% | 98.0000% | 0.221431 | 725.1 |
| Original 1.7B base → RL teacher, step 470 | 72.1771% | 96.3333% | 0.220796 | 727.3 |

Easy RL recovered comparable pass@1. Final OPD has higher observed pass@32
and shorter responses, while the new RL policies have higher own-sample NLL.
These are sampled, single-seed comparisons; own-sample NLL is an entropy
estimate rather than exact full-vocabulary entropy. Medium and hard RL remain
unfinished. The generated report contains all per-k results and compute costs.

**Live comparison, 2026-11-03 09:28 UTC:** easy RL is completed; medium
and hard have running workers with zero container restarts, borrowing false/high,
and two H100s each. W&B has logged medium step 699 and hard step 899.
Medium's best validation remains 30.791667% at step 650; hard improved to
12.0625% at step 890. Matched OPD raw bests are 33.916667% and 13.645833%,
respectively. These two RL comparisons remain provisional. The easy RL
evaluation worker is running, but both best660/final710 summaries remain pending.

**Live check, 2026-11-03 06:17 UTC:** all three RL jobs remain IN_PROGRESS,
with Ready workers, zero container restarts, two H100s each, borrowing false,
and high priority. Logged updates are easy676 / medium652 / hard819. Raw best
validation is easy72.7708% at660, medium30.7917% at650, hard11.6250% at790.
Their matched completed OPDs reached72.3333%,33.9167%,13.6458%; original-base
RL reached72.6042%,34.7292%,14.0625%. These are validation-selection results;
final sampled evaluations of the new direct-RL checkpoints remain pending.
Medium's new result supersedes the older milestone paragraph below.

**Interim result, 2026-11-03 05:19 UTC:** distilled-student RL reached a new
easy validation best of **72.7708% at step 660**, compared with 72.3333% for
its matched OPD run and 72.6042% for original-base RL. This is a small lead on
the checkpoint-selection validation set; final RL pass@k evaluation remains
pending, and this is a single-seed result. It establishes recovery to comparable easy-task
performance, not erasure of pretraining knowledge. The RL phase through 660
costs 8.5952 essential EFLOP, versus 0.7020 for completed easy OPD; initial
distillation and teacher RL costs are separate in the generated report.
Hard RL also improved to 11.6250% at 790; medium's best remains 29.9583% at
580. Both still trail their matched OPDs. Full checkpoint receipts are
`rl-easy660-verified.json` and `rl-hard790-verified.json` in the d06 controller.

| OPD difficulty | Final step | Raw best validation / step | Final validation |
|---|---:|---:|---:|
| Easy | 350 | 72.3333% / 260 | 72.1250% |
| Medium | 260 | 33.9167% / 260 | 33.9167% |
| Hard | 270 | 13.6458% / 170 | 12.9792% |

All matched OPD evaluations completed successfully: easy
`job_dbk04elsaclg089fmacg`, medium `job_dbk0d4tsaclg089fmaf0`, and hard
`job_dbjvp1tsaclg07ls0m90`. Every student/teacher summary and per-question grade
file passed an independent audit. Medium evaluated student260 once for both
best/final roles and frozen teacher680. Medium260 improved the raw
maximum by less than the configured 0.5-point threshold, so patience still
triggered; its ES-selected best-HF alias points to160 and is not used for final
evaluation. See the
[generated report](../figures/qwen3_distilled_1p7b_rl_vs_opd.md) and its observation
timestamps for newer results. Scheduling: EKS, borrowing **false**,
priority **high**, **2 H100s per job** (12 if all six run concurrently), team `egp`,
product `train.enterprise_rlvr`. No borrowing fallback.

| Run | Initial ScaleTrain job |
|---|---|
| RL easy | `job_dbjr351juu4g08aqbce0` |
| RL medium | `job_dbjr355saclg07ls0leg` |
| RL hard | `job_dbjr35dsaclg089fm9ig` |
| OPD easy | `job_dbjr351juu4g07jqgs1g` |
| OPD medium | `job_dbjr35dsaclg089fm9j0` |
| OPD hard | `job_dbjr359juu4g08aqbceg` |

The current job IDs after any recovery live in
`.scale_train_supervisors/q3-d06-1p7b-*/state.json`; the launch record and status
snapshots are in `.scale_train_supervisors/d06-grid-20261101/`. The JSON plan below
is the original configuration, not a live status file. Monitor live ScaleTrain
status and worker logs alongside the supervisor's state; do not restart a job on
an observation timeout or merely because it is queued.

**W&B workspace:** new d06 runs are in `egarcial-cmu/DAPO`; historical reference
runs remain in `rl-distill/DAPO`. This was verified against the live RL-medium and
OPD-easy runs through both worker logs and the W&B API. Their old-workspace lookups
returned not found. The evaluation handoff uses the new workspace and records its
full history path in each evaluation manifest. Verification evidence is in
`.scale_train_supervisors/d06-grid-20261101/verified_wandb_paths.json`.

## Question and initialization

Can direct RL recover the performance of a 1.7B model whose behavior was first
distilled toward 0.6B, and how does this compare with OPD from an RL-trained
original 1.7B base? Teacher and student have the same architecture and tokenizer.
Their training histories and starting behavior differ.

Every new run independently starts from this **same weight-only initialization**:

```text
s3://scale-ml/genai/rl-distill/qwen3-0p6b-base-distill-ckpts-v1/q0p6b-base-all-to-q1p7b-bs128-s1000-lr2e-6/global_step_1000/huggingface
```

This is Qwen3-1.7B-Base after 1,000 off-policy distillation steps from
Qwen3-0.6B-Base: 9,000 pooled training questions × 8 teacher responses, incorrect
responses retained, forward KL with top-128 plus a tail bucket. There was no RL in
that initialization. Both new arms reset optimizer, scheduler, data cursor and
training step; resumable checkpoints subsequently belong only to each new run.
OPD does **not** wait for, or start from, the new distilled-student RL outputs.

Existing pass@1 (%), evaluated with 32 samples per held-out question:

| Starting policy | Easy | Medium | Hard |
|---|---:|---:|---:|
| Original 1.7B base | 31.20 | 9.34 | 3.67 |
| 0.6B base teacher used for initialization | 11.65 | 3.14 | 1.57 |
| Distilled 1.7B, step 1,000 | 10.23 | 2.82 | 1.52 |

Full provenance, pass@32 and approximate entropy are in
[QWEN3_0P6B_TO_1P7B_BASE.md](QWEN3_0P6B_TO_1P7B_BASE.md).

## Six-run matrix

| Run | Student update | Frozen OPD teacher | Teacher validation mean@16 | Step cap |
|---|---|---|---:|---:|
| `rl-easy` | Direct RL on easy | — | — | 1,000 |
| `rl-medium` | Direct RL on medium | — | — | 1,000 |
| `rl-hard` | Direct RL on hard | — | — | 1,000 |
| `opd-easy` | OPD v1 on easy | Original 1.7B base → easy RL, step 470 | 72.60% | 500 |
| `opd-medium` | OPD v1 on medium | Original 1.7B base → medium RL, step 680 | 34.73% | 500 |
| `opd-hard` | OPD v1 on hard | Original 1.7B base → hard RL, step 910 | 14.06% | 500 |

The original-base RL runs already exist and will not be repeated. Teachers use
fixed checkpoint exports, not mutable `best_hf` paths:

```text
s3://scale-ml/genai/rl-distill/qwen3-1.7b-base-rl-full-checkpoints/qwen30b-{easy|medium|hard}-es5/global_step_{470|680|910}/actor/huggingface
```

All four source exports were verified on S3 on 2026-11-01: completion receipt,
config, tokenizer and 4,063,515,640-byte model weights present; all have
`Qwen3ForCausalLM`, hidden size 2048, 28 layers, vocabulary 151936 and tied
embeddings. Teacher scores above were read from their checkpoint early-stopping
states. Easy ended at step 600, medium at 760, and hard at 1,000; easy/hard hit
their caps, so these are best observed teachers, not proof of full convergence.

## Training and stopping rules

The proposed caps and early stopping preserve the existing recipes; they are not
equal-step or equal-compute budgets.

| Setting | Direct RL | OPD v1 |
|---|---|---|
| Objective | GRPO/DAPO math reward | PG-k1 teacher log-probability advantage |
| Batch | 64 prompts × 16 responses | 128 prompts × 1 response |
| Optimizer updates per training step | 2 | 1 |
| Learning rate | 1e-6 | 2e-6 |
| Warmup / schedule | 20 steps / constant | 20 steps / constant |
| Task reward in objective | Yes; strict final boxed answer | No |
| Overlong penalty | 2,048-token soft buffer | Off |
| Advantage / rollout correction | GRPO; token TIS threshold 2 | Clip advantage ±5; IcePop mask [0.5, 2] |
| Early stopping | 5 consecutive validations >1 percentage point below best | 10 validations without an improvement >0.5 percentage point over tracked best |

RL's one-point tolerance means a flat curve near its best can continue to the cap.
OPD has no miss tolerance. Both use the same data seed 42, 8,192-token response
limit, 4,096-token prompt limit, temperature 1, top-p 1 and no top-k truncation.
No KL penalty or entropy bonus is added to RL. OPD's PG-k1 recipe is distinct from
the off-policy forward-KL recipe that produced the initial student.

Data: `JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k` at
`be4dcd8b1fad7d5eb7bf721f0210baf78277aaa9`; 3,000 training / 300 held-out questions
per band. Difficulty is defined by the 30B-A3B base model: easy 4–8/8, medium
2–3/8, hard 1/8. Both arms use the same native Qwen ChatML prompt and boxed-answer
instruction. These are the same held-out questions used for the earlier controls.

Validate before training and every 10 steps, 300 questions × 16 samples. Save
permanent checkpoints/HF exports every 10 steps and resumable rolling checkpoints
every 5. The existing supervisor handles recovery; each run has separate S3,
W&B, supervisor and checkpoint-janitor names. The 1.7B teacher is colocated within
the OPD job's two GPUs and sleeps between phases; it needs no extra teacher job.

## Evaluation and interpretation

Compare each new arm with its initialization, the corresponding original-base RL
curve, and existing original-base-student same-size OPD v1 controls. Report raw
validation mean@16 curves, final and best observed scores, steps, generated tokens,
and FLOPs. Trainer mean@16 estimates single-sample accuracy; its `best@16` is a
bootstrap statistic and must not be labeled true pass@16.

Reference curves re-fetched from W&B on 2026-11-01 (raw validation maxima, not the
early-stopping threshold's selected checkpoint):

| Original-base reference | Easy best / step | Medium best / step | Hard best / step |
|---|---|---|---|
| Direct 1.7B RL | 72.60% / 470 | 34.73% / 680 | 14.06% / 910 |
| Same-size RL-teacher OPD v1 into original 1.7B base | 72.60% / 190 | 34.77% / 170 | 13.73% / 170 |

All six reference runs finished. Full curves and source run IDs are cached in
`.scale_train_supervisors/d06-grid-20261101/reference_validation.json`; history was
queried one metric at a time to retain observations after resumption.

After training, audit the full validation history to select the raw maximum and
evaluate that checkpoint and the final checkpoint with 32 samples per question:
actual pass@1/2/4/8/16/32, response lengths, truncation, and own-sample NLL as an
approximate entropy measure. OPD's automatic `best_hf` follows the 0.005 improvement
threshold and can differ slightly from the raw maximum; resolve exact checkpoint
steps before final evaluation. Reuse existing initialization evals where protocols
match. Offline evals are submitted by the supervised handoff only after training
completion and export verification; see the timestamped status above.

Performance recovery would be consistent with retained capabilities that are hard
to elicit after distillation. This design controls architecture and the initial
student across RL/OPD, but does not demonstrate erased pretraining knowledge or
isolate a pure pretraining effect. The distilled student's entropy is still lower
than 0.6B's, and this is one seed per condition. Best-checkpoint comparisons use
the validation set for selection. Account for the shared initial distillation and
the original teacher RL cost separately from each arm's student training cost.

### Completed OPD evaluations

The 2026-11-02 matched evaluation uses 300 held-out questions ×32 responses per
checkpoint. All pass@k values were independently recomputed from the grades;
own-sample NLL uses eight responses per question (2,400 sequences).

| Difficulty | Policy | pass@1 | pass@32 | Own-sample NLL, nats/token |
|---|---|---:|---:|---:|
| Easy | OPD student, best validation step260 | 71.5313% | 98.0000% | 0.220887 |
| Easy | OPD student, final step350 | 72.3438% | 98.0000% | 0.221431 |
| Easy | Frozen original-base RL teacher, step470 | 72.1771% | 96.3333% | 0.220796 |
| Medium | OPD student, best and final step260 | 33.1354% | 86.0000% | 0.409266 |
| Medium | Frozen original-base RL teacher, step680 | 34.7500% | 84.0000% | 0.395274 |
| Hard | OPD student, best validation step170 | 13.2813% | 57.6667% | 0.561308 |
| Hard | OPD student, final step270 | 13.5729% | 58.3333% | 0.555370 |
| Hard | Frozen original-base RL teacher, step910 | 13.5938% | 55.6667% | 0.558133 |

On easy and hard, final OPD approximately matches teacher pass@1 and own-sample
NLL. Medium's observed pass@1 is 1.61 percentage points below the teacher, while
pass@32 is 2 points higher and NLL is slightly higher. Across all three bands,
the higher observed student pass@32 is a sampled difference, not an established
improvement. Easy/hard final checkpoints also score above their validation-selected
checkpoints on these new samples, so their lower training-validation scores
alone do not establish a performance decline. Easy direct RL and its sampled
evaluations have completed; medium and hard direct RL remain in training.
The full three-band RL-versus-OPD comparison remains provisional.

The easy student phase cost 0.533236 EFLOP through best260 and 0.701964 EFLOP
through final350; hard cost 0.448377 through best170 and 0.693295 through final270.
Medium cost 0.786999 EFLOP through its best/final260. These exclude the shared
initial distillation (3.235544 EFLOP) and the frozen teacher's RL training
(easy 4.148427 / medium 8.585975 / hard 8.434461 essential EFLOP). Full per-k scores,
response lengths, truncation and source artifacts are in the generated report
and `.scale_train_supervisors/d06-grid-20261101/evaluation_checks.jsonl`.

## Prepared files and launch procedure

- [JSON manifest](QWEN3_DISTILLED_1P7B_RL_VS_OPD.plan.json): all six source/output paths,
  environments, W&B IDs, supervisor names and exact commands.
- [Offline planner](../scale_train/plan_qwen3_distilled_1p7b_rl_vs_opd.py): prints JSON
  by default; `--commands` prints commands without executing them. It has no launch mode.
  These are now submitted runs: do not execute those commands again without resolving
  the existing jobs and supervisor states.
- OPD launcher now accepts explicit `q1p7b-init` / `q4b-init` students with
  `INIT_MODEL_S3_URI`; existing base/legacy-distilled modes are preserved. Both
  supervisor wrappers accept distinct names and forward job names; OPD forwards the
  initialization on every relaunch.

The training runtime is pinned to `a9c23926fee7bbb524ef888bb7067019cb4e314c` (already
supports these settings). Devbox launcher changes were committed as `f0f0d375`
before submission. All six actual API job configs were checked for high priority,
borrowing false, one `p5.48xlarge:2` instance, team and product.

The shared pass@32 evaluator now accepts a SHA-256-pinned task manifest through
`EVAL_TASK_MANIFEST_S3_URI` / `EVAL_TASK_MANIFEST_SHA256`. Each task names an exact
checkpoint, difficulty and unique output label; mutable `best_hf` aliases are
rejected. Use `EVAL_TP=1,EVAL_N=32,EVAL_OWN_NLL=true` on two GPUs when completed
checkpoints become available. The existing generation/grading protocol is
preserved, and each task publishes its summary last. Evaluation jobs must use a
commit containing `scale_train/qwen3_eval_manifest.py` and the evaluator extension;
they must not use the older training runtime pin. Six manifest validation tests
passed. Evaluation jobs will be supervised with completion markers for their
exact summaries, independently of the training supervisors.

[Evaluation handoff](../scale_train/watch_qwen3_distilled_1p7b_evals.py) runs on the
devbox with `--launch --watch`, under tmux `q3-d06-eval-handoff`. It checks each
training receipt and best-HF completion identity, requires the full validation
history through the final step, verifies each selected export, and starts one
2-GPU/high-priority/borrowing-false evaluation job per completed training run.
The OPD evaluation manifests also include the frozen original-base RL teacher.
Best and final exports are deduplicated when identical. Existing launch intents
without live supervisors are held for review instead of submitting duplicates.

Watcher heartbeat: `.scale_train_supervisors/d06-grid-20261101/eval_watcher_state.json`.
Evaluation states/manifests: `.scale_train_supervisors/q3-d06-eval-<arm>-<band>-v1/`.
To stop automatic future eval submissions, stop exactly `q3-d06-eval-handoff`;
already-submitted evaluations have their own `rl-q3-d06-eval-<arm>-<band>-v1`
supervisors and ScaleTrain job IDs. The watcher does not alter training jobs.
Fifteen CPU tests passed for the manifest/handoff logic, including raw-maximum
selection, incomplete history, receipt mismatch, no launch before completion,
dry-run non-submission, and duplicate prevention. A live read-only pass correctly
classified all six queued training jobs as `WAITING_TRAINING`.

Validation: CPU tests replace tmux and the upload/submission boundary with local
captures, then resolve all six supervisors through the real shell launchers. They
check sources, output isolation, borrowing, allocation, OPD v1 settings, legacy
student behavior, and rejection of missing/ambiguous initialization. This verifies
configuration wiring, not GPU runtime behavior.

## Comparison report

[Report generator](../analysis/qwen3_distilled_1p7b_report.py) reads W&B histories
and verified S3 evaluation summaries without submitting or changing jobs:

```bash
.venv/bin/python rl-distill-scripts/analysis/qwen3_distilled_1p7b_report.py --refresh
```

Outputs: [Markdown report](../figures/qwen3_distilled_1p7b_rl_vs_opd.md),
[validation curves](../figures/qwen3_distilled_1p7b_rl_vs_opd.png), and a JSON ledger
with source URIs and observation timestamps. Re-render the saved cache by omitting
`--refresh`. Run `monitor_once.py` first to update job status; the report displays
the status observation time separately from its generation time.

The report includes all nine baseline evaluations (original 1.7B, distilled
initialization, and 0.6B teacher, across three difficulties). New actual pass@k
results appear only after the evaluation watcher validates their summaries.
Training validation remains a separate metric, and raw-best selection includes
step 0. Six CPU report tests passed. The step-axis chart is not a FLOPs comparison.

The report also emits `qwen3_distilled_1p7b_rl_vs_opd_flops.png` with two compute
views: training phase alone, and initialization + teacher RL + student training.
It pairs each validation only with its exact-step cumulative compute; missing
compute is not interpolated. The latter view charges each new model the shared
initialization once and each OPD model its full frozen-teacher RL cost, without
amortizing that teacher across students. This is a per-model pipeline estimate,
not the aggregate compute consumed by the six-run study. Pretraining and
validation are excluded. Original-base RL references stop at the selected teacher
checkpoint. Original-base OPD references use the same teacher plus their own OPD
phase, without the extra 0.6B→1.7B initialization. Their collector verifies the
actual student checkpoint revision, the teacher URI against its hashed local
cache path, 128×1 batch, and PG-k1/no-task-reward configuration before reusing them.
The JSON records essential and all-sample alternatives, omitted validation steps,
compute observation timestamps and the verified historical recipe. Tests cover
exact-step pairing, cost allocation, missing/invalid coverage, and rejection of
a different historical teacher or objective.

[FLOP ledger](../analysis/qwen3_d06_flops.py) counts each phase from same-step
100-trace W&B tables, rescaled to the logged batch means. It preserves the earlier
user-selected essential-FLOP convention and also reports the version counting
all RL training samples. Missing metrics/tables stop the cumulative ledger;
later steps are never spliced across a gap. Each table is selected by its
step-specific immutable W&B history pointer and verified SHA-256, resolving
duplicate trace files from historical resumption. Original teacher phases stop
at470/680/910. The partial report does not claim a complete pipeline cost while
student training is unfinished.

```bash
TOKENIZERS_PARALLELISM=false .venv/bin/python rl-distill-scripts/analysis/qwen3_d06_flops.py --refresh
```

Use `--runs rl-medium opd-easy` (or `teacher-easy teacher-medium teacher-hard`) to
refresh a subset. Historical original-base-student OPD runs are selected with
`--runs original-opd-easy original-opd-medium original-opd-hard`. Raw trace tables stay on local storage under
`/tmp/qwen3_d06_flops`; only numeric lengths, hashes, histories and ledgers are
cached in the grid directory. Token counting uses the initialization checkpoint's
actual tokenizer JSON; it matched Transformers on all 15 initial cached tables.
Seven arithmetic/coverage tests passed, including prompt prefill sharing, teacher
scoring, zero-group accounting, selected-checkpoint limits, and missing-step gaps.

[Initial-distillation ledger](../analysis/qwen3_d06_initial_flops.py) reconstructs
the shared 0.6B→1.7B initialization. It reads only prompt/response length columns
from the1125 S3 training-view shards, verifies the dataset identity and file order
against W&B, and replays the seeded distributed sampler. Prompt/response totals
matched **all1000 logged training batches exactly**. Under the same arithmetic
convention, the initialization cost is **3.235544 EFLOP**: **0.239437** for teacher
trace generation and **2.996108** for off-policy student training. Validation,
retries, checkpoint recomputation and pretraining remain excluded. This shared
cost is reported separately from the six new training phases.

```bash
.venv/bin/python rl-distill-scripts/analysis/qwen3_d06_initial_flops.py
```

The derived length cache and `initial_flops.json` are in the grid state directory.
Use `--refresh` to re-read S3/W&B inputs. The replay refuses to publish a total if
any logged batch is missing or disagrees with the reconstructed token counts.
