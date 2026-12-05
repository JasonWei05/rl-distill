# Run board for the Qwen3 v2 TIS sweep

This package computes the Qwen3 math numbers of the paper from the plan dirs under `<repo>/.scale_train_supervisors/`
(supervisor state and pod logs of every run, and the x32 eval plans) and from the x32 `grades.json` objects on S3:
the FLOPs of every checkpoint, the split-sample x32 scores, and the Pareto panels (RL frontier and OPD students per band).
It also renders the board page those numbers are shown on.

## Files

| File | What it does |
|---|---|
| `build.py` | Parses pod logs (validation curve, per-step metric rows, early-stopping state), computes cumulative essential FLOPs (`cum_flops` for RL, `opd_cum_flops` for OPD), loads the runs of a plan dir (`load_sweep`, `load_opd`) and renders the board page (`build`). Its defaults are the IcePop r2 board. |
| `build_tis_r3.py` | The TIS board: RL runs of `qwen3-v2-tis-r3-20261112` (run bands `hard`, `very_hard`) and `qwen3-v2-tis-r4-20261120` (`easy`, `extreme`), and the OPD runs of r3, r4 and `qwen3-v2-tis-opdrule-20261202`. Entry point for the page. |
| `build_tis_r5.py` | The `veryhard` board (`qwen3-v2-tis-r5-veryhard-20261127`). Reads W&B and the newest S3 checkpoint of each run. Not run since it was moved here; only its run set is tested, with a fake W&B and S3. See "The r5 board" below before running it. |
| `cmp_r3.py` | `collect`: per-run RL and OPD records (validation curve at cumulative FLOPs; an OPD run carries its teacher's RL FLOPs). `section_html`: the RL vs OPD section of the page. |
| `top5_r3.py` | `results`: per run, the 2-fold split-sample x32 score over its evaluated top-k checkpoints, read from the eval plans and S3. |
| `pareto_r3.py` | The Pareto section on the checkpoint rule: `results` (x32 of every RL rule checkpoint at its own FLOPs), `frontier` (split-sample frontier), `opd_points`, `panels`. Entry point for the panels JSON and the snapshot. |
| `templates/` | The page templates: `board_tpl.html` (r2 board), `board_tpl_r3.html`, `board_tpl_r5.html`, `board_curves.js`, `cmp_r3_tpl.html`, `cmp_r3_top5_tpl.html` (copies of `<plan root>/run-board/`, taken 2026-12-05) and `pareto_r3_tpl.html` (the panels are embedded at `@@PDATA@@`). |
| `snapshots/` | Dated results files written by `pareto_r3 --snapshot-json`. |

`--template-dir` reads the templates from another directory. The panels JSON and the snapshot need no template. The r2
board (`build.py` run directly) also reads the near-best checkpoint x32 results from `<plan root>/run-board/topk_results.json`,
which the plan-directory script `topk_results.py` writes (neither is in git); without that file the page says
`not computed yet` and counts the runs as `running or not yet re-evaluated`.

## Running

Run from `rl-distill-scripts/` with the repo's `.venv`. `--plan-root` is read only. `--cache-dir` holds `parse_cache.json`,
`nll_cache.json` and the downloaded grades (`grades/`); use a local disk, not EFS.

```bash
cd rl-distill-scripts
# Pareto panels (the list the page embeds) and a results snapshot, without building the page
python -m analysis.run_board.pareto_r3 --plan-root ../.scale_train_supervisors --cache-dir /dev/shm/run-board \
    --panels-json panels.json --snapshot-json analysis/run_board/snapshots/qwen3_v2_tis_YYYYMMDD.json --note "..."
# the board page; --pareto-json also writes the panels
python -m analysis.run_board.build_tis_r3 OUT.html --plan-root ../.scale_train_supervisors --cache-dir /dev/shm/run-board \
    [--pareto-json panels.json]
```

### S3 access

S3 use is read only: a paginated `list_objects_v2` over each eval root
(`s3://scale-ml/genai/rl-distill/qwen3-v2-tis-*-eval32-*`) and one download per `grades.json` that is not in the cache yet.
The scripts start no job and write nothing outside `--cache-dir` and the output files. The client (`top5_r3.client`) uses
the default credential chain, so any identity that can list and read those prefixes works; the 2026-12-04 snapshot was built
that way. The planners in `scale_train/qwen3_v2` read the same grades with the `ml-worker` profile
(`QWEN3_V2_AWS_PROFILE` there), which they need for their uploads; set `AWS_PROFILE` to make the board use a named profile.

### The r5 board

`build_tis_r5.py` also reads `latest_checkpointed_iteration.txt` and `validation_early_stopping.json` under each r5 run's
checkpoint prefix, and W&B (`WANDB_API_KEY`). It keeps the W&B rows in `<cache dir>/board_wandb_cache.json` and falls back to
that file when W&B cannot be reached. The plan-dir script kept this file in the plan dir
(`qwen3-v2-tis-r5-veryhard-20261127/board_wandb_cache.json`): copy it into `--cache-dir` before the first build, otherwise a
build without W&B access shows the r5 runs without FLOPs. The plan-dir script also kept its downloaded grades in
`top5-grades-cache/` of the plan dir; here they go to `<cache dir>/grades` like those of the other boards.

## Definitions

- **FLOPs.** Essential FLOPs, the convention of `analysis/qwen3_flops_matched_opd_vs_rl.py` (`docs/QWEN3_RESULTS.md`
  section 7), evaluated at each step's mean prompt and response length from the pod log. The `build.py` docstring states
  the formula and how the two scripts differ. The old-log-prob recompute is not counted. `ef` and `x` are in 1e18 FLOPs.
- **x32 eval.** 300 validation questions with 32 samples each; `grades.json` holds the 32 per-sample grades of each question.
- **Split-sample score.** Among several checkpoints, pick the one with the best mean on samples 1-16 and score it on
  samples 17-32, do the reverse, and average the two. The selection and the score use different samples, so choosing
  the best of many checkpoints does not inflate the score.
- **Checkpoint rule.** The RL checkpoints with an x32 eval are listed in
  `<plan-root>/qwen3-v2-tis-pareto-eval32-20261201/plan-rule-*.json` (rule text in each plan's `rule_doc`); `optimal`
  marks the checkpoint with the highest validation on the 50-step grid.
- **Bands.** Run ids keep the old band keys; the display names are `easy` = Easy, `hard` = Medium, `very_hard` = Hard,
  `extreme` = Extreme.
- **Batch.** `mb` is the optimizer response batch of the run id; a step rolls out `2 * mb` responses. `prompts_per_step`
  is `prompt_batch` of the run's `run.json`; for the runs of the 2026-12-04 snapshot it equals `2 * mb / 16` (16 responses
  per prompt).

## Output formats

Panels (`--panels-json`, `--pareto-json`, `@@PDATA@@`): a list with one panel per model size and band.

- `title`, `size` (`1p7b` student or `4b` teacher).
- `pts`: evaluated RL rule checkpoints: `mb`, `step`, `x` (EF, 2 decimals), `val` (validation mean@16, %), `full` (x32, %),
  `rank` (batch-size rank, for the colour).
- `front`: `[x, split-sample score, step_a, mb_a, step_b, mb_b]`, one entry per checkpoint in order of FLOPs: the score
  over all checkpoints with FLOPs at or below `x`, and the two checkpoints picked on samples 1-16 and 17-32.
- `opd` (1.7B panels): OPD students with a finished top-3 x32 eval: teacher `t`, `tmb`, `tstep`, `x4` (4x OPD batch),
  `y` (split-sample x32, %), `n` / `nt` (evals finished / planned), `x` (teacher RL + OPD FLOPs, EF), `tf` (teacher part).

Snapshot (`--snapshot-json`): `note`, `built_at` (UTC), `rule_evals_done`, `rule_evals_total`, `panels` (as above) and

- `runs`: one row per RL run: `run`, `model`, `band`, `band_name`, `mb`, `prompts_per_step`, `checkpoints` (`step`, `ef`
  unrounded, `val`, `x32`, `x32_a` and `x32_b` for the two halves, `optimal`) and `split_x32` over its checkpoints.
- `opd_runs`: one row per OPD student: `run`, `student_model`, `band`, `band_name`, `teacher_run`, `teacher_mb`,
  `teacher_step`, `x4`, `split_x32`, `evals_done`, `evals_total`, `teacher_ef`, `total_ef`.

## Snapshots

- `snapshots/qwen3_v2_tis_20261204.json`: built 2026-12-04 23:54 UTC. 123 of 123 RL rule evals; 32 RL runs (16 Qwen3-1.7B,
  16 Qwen3-4B; 4 bands x 4 batch sizes, group 16, seed 42) with 123 rule checkpoints; 52 OPD students (42 from seed-42
  teachers, 10 from the seed-43 / 44 extreme teachers). It is a dated snapshot: 16 runs were still training on 2026-12-04
  (the 15 OPD students of the 4B mb16 rule teachers and the Qwen3-8B extreme mb32 RL run) and have no point in it. Its
  panels are byte-identical to the Pareto data of the board page built from the plan-dir scripts at 2026-12-04 22:52 UTC.

## Known issues

`cmp_r3.collect` looks up an OPD run's teacher in the r3 and r4 plan dirs and in the extreme seed reruns
(`qwen3-v2-tis-r4-extreme-seeds-20261201`), not in the smallest group-16 rung (`qwen3-v2-tis-smallrung-20261203`). The 15
OPD students of the 4B mb16 teachers therefore get teacher FLOPs 0 (`tf`), and `opd_points` places them at their
OPD FLOPs alone. Their x32 evals finished on 2026-12-05 (OPD-evals batches b21 to b28), so a snapshot built now contains
15 students with a wrong `total_ef` until `collect` also reads the smallest-rung plan dir. The plan-dir scripts behave
the same way. No point in the 2026-12-04 snapshot is affected (those 15 runs had no x32 eval then).

The Qwen3-8B extreme run (`qwen3-v2-tis-8b-extreme-20261203`) is not on the board. `CFG` in `build.py` has the 8B model
constants, which `scale_train/qwen3_v2/prepare_rule.py --group extra` needs for the FLOPs of its rule checkpoints, but no
board script loads that plan dir, and `pareto_r3.panels` builds panels for 1.7B and 4B only. The run and its 5 rule x32 evals finished on 2026-12-05; they
are on no panel.

## Tests

`tests/special_standalone/test_rl_distill_run_board_flops.py` (hand-computed FLOPs, agreement with
`qwen3_flops_matched_opd_vs_rl.py`) and `tests/special_standalone/test_rl_distill_run_board_x32.py` (split-sample score,
frontier, panels, template fill, CLI, `prompts_per_step` read from the run record (`_prompt_batch`; a run without a
record in the r3, r4 or smallest-rung plan dir raises `KeyError`), the r2 page with its near-best results file, the whole
`build_tis_r3` page from `templates/` and what `paper/extract_snapshots.py` cuts out of it, the r5 run set) run on CPU with
a fake S3, a fake W&B and a temporary plan-dir tree.
