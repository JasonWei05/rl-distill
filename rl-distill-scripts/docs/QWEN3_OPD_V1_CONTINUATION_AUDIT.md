# Qwen3 OPD v1 continuation audit — 2026-10-27

Recommendation: continue **4B medium RL @510 → 1.7B base** from student step 360, with the same
v1 optimizer recipe, for another 150–200 steps before reassessing. Easy and hard are lower priority.
The user approved this continuation after the audit. It was submitted at 16:22 UTC as
`job_dbgcvn860acg08d56e6g`, with a 560-step cap (up to 200 additional steps), borrowing false,
priority high, 2 H100s, and a one-time patience reset at step 360. Early stopping remains enabled.

The question left unanswered in tmux `rl-distill` was whether any v1 runs had stopped before plateauing.
The v1 standard is already committed in `3667e109`: lr 2e-6, 20 warmup steps, constant thereafter.

## Main 4B-teacher runs

Scores are validation `val-core/math/acc/mean@16`, in percent. Tail averages use only steps divisible by 10,
so the change from validation every 5 steps to every 10 does not overweight the earlier segment.

| Teacher band | Final student step | Actual best score (step) | Previous 100-step mean | Last 100-step mean | Recommendation |
|---|---:|---:|---:|---:|---|
| easy @500 | 440 | 74.19 (430) | 73.40 | 73.39 | Leave stopped: two late highs, but the window mean is flat. |
| medium @510 | 360 | 37.98 (360) | 36.24 | 36.92 | Continue: final step is the best, with a sustained positive late trend. |
| hard @560 | 350 | 19.54 (280) | 18.14 | 18.78 | Leave stopped: improvement was earlier; last two 50-step means fall from 18.84 to 18.72, ending at 18.31. |

![Late validation curves](../figures/qwen3_opd_v1_plateau_audit_20261027.png)

The medium run's last two 50-step means are 36.68 → 37.16. Its least-squares slope over the last
100 steps is +1.12 percentage points per 100 steps. These are descriptive signals from a single seed,
not a statistically established gain forecast.

### Why medium stopped at a new best

S3 `run_outcome.json` confirms `stop_reason=early_stopping`, not the 500-step budget.
The saved early-stopping state is:

- accepted best: 0.3747916666666667 at step 260;
- final observation: 0.3797916666666667 at step 360;
- `min_delta=0.005`, patience 10, 10 non-improving observations.

`ValidationEarlyStopping.observe()` uses `score > best_score + min_delta`. The final gain was exactly
0.005, so it did not reset patience. This implements a strict threshold and does not establish a plateau.
The actual best is 37.98 at step 360, although the early-stopping outcome still names 37.48 at step 260.

### Resume and export details

Run: `q3-opd-q4bm-s510-to-q1p7b-base-pgk1-base-v1-s42`.

Checkpoint:
`s3://scale-ml/genai/rl-distill/qwen3-opd-full-checkpoints/q4bm-s510-to-q1p7b-base-pgk1-base-v1/global_step_360/`.

Its completion manifest lists the two-rank model and Adam state, extra state, data cursor, HF export,
and early-stopping state (15 files, 24,722,918,253 bytes). Resume should preserve the optimizer and
data cursor on 2 H100s. Keep the v1 learning rate and warmup configuration.

A continuation must archive the existing completion/outcome receipts and preserve the existing export,
then handle the already-triggered stopping state. At audit time the OPD launcher/supervisor did not
forward the trainer's `EARLY_STOPPING_RESET_PATIENCE_AT_STEP=360` option; this was fixed for the approved
continuation. The checkpoint/run completion preflight also needs handling; changing only the step cap
is insufficient. Both the receipt archival and reset forwarding are complete for this submission.

At audit time, `best_hf/_REMOTE_COMPLETE.json` still pointed at step 260. Any evaluation intended to measure
the actual best 37.98 must use the step-360 HF export or republish that checkpoint with the existing
publication tooling. Before the approved continuation, the old export and completion/outcome receipts
were copied and verified under
`<checkpoint-prefix>/archive_extension_step360_20261027/`; the three old completion/outcome markers
were then removed. The step-360 checkpoint is preserved.

The missing reset forwarding described above was added in `c2241151` and this commit is pinned for the
new supervisor and its relaunches. State directory:
`.scale_train_supervisors/q3-opd-q4bm-s510-to-q1p7b-base-pgk1-base-v1-to560/`.
The borrowing fallback watcher includes this continuation: if queued for more than 60 minutes, it
switches to borrowing true with the same recipe, checkpoint prefix, reset step, cap and pinned code.

Launch command (executed):

```bash
CODE_REF=c2241151 SPEC=q4bm-s510-to-q1p7b-base RUN_TAG=pgk1-base-v1 SUP_TAG=-to560 \
TOTAL_TRAINING_STEPS=560 TEST_FREQ=10 SAVE_FREQ=10 EARLY_STOPPING_PATIENCE=10 \
EARLY_STOPPING_MIN_DELTA=0.005 EARLY_STOPPING_RESET_PATIENCE_AT_STEP=360 \
OPD_LR=2e-6 OPD_LR_WARMUP_STEPS=20 ALLOW_BORROWING=false MAX_RELAUNCHES=200 \
FAILURE_BACKOFF_SECONDS=3600 MAX_FAILURE_BACKOFF_SECONDS=3600 \
bash rl-distill-scripts/scale_train/start_qwen3_onpolicy_distill_supervisor.sh
```

Validation: shell syntax and isolated launcher/supervisor argument checks passed; the actual saved
early-stopping state resets at 360 and retains subsequent misses at a simulated resume at 370.
`PYTHONPATH=$PWD:$PWD/rl-distill-scripts .venv/bin/python -m pytest -q
tests/special_standalone/test_rl_distill_dapo_trainer_shutdown.py -k 'resume or history or initial_validation'`
passed (6 tests). The ScaleTrain build manifest also passed its real CLI model loader.

## Other v1 runs

The intermediate-teacher compute sweep also stopped at the 250-step cap. Extending selected points can
help complete the compute/performance curve, but is lower priority than the best-teacher medium run.

| 4B medium teacher step | Best student score (step) | Previous 100-step mean | Last 100-step mean | Assessment |
|---|---:|---:|---:|---|
| 20 | 18.69 (50) | 17.43 | 17.97 | Low priority: best still dates to step 50. |
| 50 | 25.52 (225) | 23.88 | 24.71 | Reasonable continuation candidate for the compute sweep. |
| 100 | 30.21 (210) | 28.39 | 28.90 | Reasonable continuation candidate for the compute sweep. |
| 150 | 34.04 (180) | 32.31 | 33.18 | Some residual improvement; lower priority than 50/100/250. |
| 200 | 34.92 (175) | 33.71 | 34.10 | Weak late trend; lower priority. |
| 250 | 35.90 (180) | 33.89 | 34.89 | Reasonable candidate: ends near best, with improving window averages. |

The original FLOP plot explicitly caps OPD selection at 200 steps. Longer continuations would extend
the measured tradeoff; they should not silently replace that fixed-budget comparison.

The three same-size 1.7B RL → 1.7B controls have little headroom relative to their teachers and are not
priority continuations. The six 8B-teacher v1 histories were inspected, but all 8B work remains excluded
by the user's 2026-10-26 instruction to switch to 14B.

## Evidence

- [Medium W&B run](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4bm-s510-to-q1p7b-base-pgk1-base-v1-s42)
- [Easy W&B run](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4be-s500-to-q1p7b-base-pgk1-base-v1-s42)
- [Hard W&B run](https://wandb.ai/rl-distill/DAPO/runs/q3-opd-q4bh-s560-to-q1p7b-base-pgk1-base-v1-s42)
- [Downloaded validation histories and derived summaries, 18 runs](../figures/qwen3_opd_v1_plateau_audit_20261027.json)
- S3 completion/outcome receipts for all three main runs and all six intermediate-teacher runs.
- [Early-stopping implementation](../../dapo/validation_early_stopping.py).

W&B was queried with `run.history(keys=[metric], samples=10000)`, not `scan_history()`, to include
resumed segments. This corrects stale best-score statements in the older results narrative that used
the early-stopping accepted best rather than the actual maximum. No training code changed in this audit.
