# Distilled 1.7B: direct RL versus 1.7B RL teacher on-policy distillation

Submitted 2026-11-01 **21:39Z** after user approval. At **23:06Z**, all six original
jobs are IN_PROGRESS with Running workers, active supervisors, and zero restarts.
All six have independently verified resumable checkpoints. OPD easy reached
35.29% validation mean accuracy at step 20 (10.73% initially); training remains
in progress. See the [generated report](../figures/qwen3_distilled_1p7b_rl_vs_opd.md)
and its observation timestamps for newer results. No final-evaluation jobs have
been submitted yet. Scheduling: EKS, borrowing **false**,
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
match. Offline evals are specified in the manifest; no eval jobs are submitted.

Performance recovery would be consistent with retained capabilities that are hard
to elicit after distillation. This design controls architecture and the initial
student across RL/OPD, but does not demonstrate erased pretraining knowledge or
isolate a pure pretraining effect. The distilled student's entropy is still lower
than 0.6B's, and this is one seed per condition. Best-checkpoint comparisons use
the validation set for selection. Account for the shared initial distillation and
the original teacher RL cost separately from each arm's student training cost.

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
