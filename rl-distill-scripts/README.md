# rl-distill: RL against distillation for math reasoning

Last updated: 2026-12-05.

## What this repository is

A fork of [verl](https://github.com/verl-project/verl). Everything fork-specific is in this directory
(`rl-distill-scripts/`), the `dapo/` package at the repo root, narrow edits under `verl/`, and tests under `tests/`.

| Branch | Work | Start reading at |
|---|---|---|
| `main` (this branch) | Math reasoning on DeepScaleR difficulty bands: Qwen3 base models, and earlier Gemma 4 and EvoLM. | this file |
| `jiahaoz` | Synthetic chess: small transformers trained from scratch. | `rl-distill-scripts/synth/README.md` on that branch |

The question is when distilling a stronger teacher into a student beats training the student directly with RL at the same
compute. The current experiment on `main` is **Qwen3 v2 TIS**: direct RL of Qwen3-1.7B-Base and Qwen3-4B-Base against RL of
4B followed by on-policy distillation (OPD) into 1.7B, on four difficulty bands. Results:
[docs/QWEN3_V2_TIS.md](docs/QWEN3_V2_TIS.md).

Three training recipes are in the tree: DAPO/GRPO RL (`python3 -m dapo.main_dapo`), on-policy distillation through the same
trainer with a colocated vLLM teacher, and off-policy top-k forward-KL distillation (`main_full_vocab_distill_fsdp2.py`).
Jobs run on H100 ScaleTrain pods (EKS `p5.48xlarge`, whole node or 1 / 2 / 4 GPUs); the devbox plans, launches and supervises.

## Documents

| Document | State | Content |
|---|---|---|
| [docs/QWEN3_V2_TIS.md](docs/QWEN3_V2_TIS.md) | current, numbers of 2026-12-04 | The v2 TIS recipe as run, the checkpoint rule, results tables. |
| [scale_train/qwen3_v2/README.md](scale_train/qwen3_v2/README.md) | current | The v2 planning, launch, eval and OPD tools; code archives; restart after a devbox reboot. |
| [analysis/run_board/README.md](analysis/run_board/README.md) | current | FLOPs, split-sample x32 score, Pareto panels, snapshot format. |
| [paper/README.md](paper/README.md) | current | Figure and table scripts of the paper with their data snapshots. |
| [PROGRESS_LOG.md](PROGRESS_LOG.md) | running log | One entry per experiment, newest first. Keep it at this path. |
| [../CLAUDE.md](../CLAUDE.md) | rules | Fixed paths, launch rules, test commands, infrastructure gotchas. |
| [docs/OPERATIONS.md](docs/OPERATIONS.md), [docs/RECIPES.md](docs/RECIPES.md) | 2026-10-26 | The v1 launch chain, supervisors, checkpoints, S3 and W&B layout, and the three recipes with the v1 hyperparameters. Still the reference for the git-archive chain and off-policy distillation; the RL and OPD settings of v2 are in QWEN3_V2_TIS.md. |
| the rest of `docs/` | historical | See "Historical" at the end. |

## Files and scripts by folder

| Folder | Files | What they are |
|---|---|---|
| `./` (flat on purpose) | `main_dapo.py`, `dapo_ray_trainer.py`, `hf_push.py`, `config/` | The RL / OPD trainer: `RayDAPOTrainer` with its own `fit()`, early stopping, rolling and permanent S3 checkpoints, `best_hf`. `config/dapo_trainer.yaml` is its Hydra config. |
| | `run_dapo_rl.sh` | Builds the `python3 -m dapo.main_dapo` command; every RL and OPD run ends here. `DRY_RUN=1` prints the config. |
| | `main_full_vocab_distill_fsdp2.py`, `full_vocab_distill_dataset.py`, `full_vocab_kl_loss.py`, `gemma4_topk_distill_fsdp2.sh` | Off-policy top-k distillation trainer and its torchrun launcher. Runs with cwd `rl-distill-scripts/` and imports its siblings by bare name. |
| | `full_checkpoint_s3.py` | S3 checkpoint protocol (`restore-latest`, `upload-rolling`, `cleanup-rolling`, `publish-best-hf`, `complete-run`, `check-completion`, ...). Runs on pods and on the devbox. |
| | `assert_local_fs.sh`, `setup_env.sh`, `setup_env_gemma4.sh`, `patch_vllm_gemma4_r3.py` | Refuses bulk writes on EFS; builders of `.venv` and `.venv-gemma4`. |
| `../dapo/` | `main_dapo.py`, `dapo_ray_trainer.py`, `hf_push.py`, `config` (symlinks into this directory), `validation_early_stopping.py` (real file) | The package `python3 -m dapo.main_dapo` imports. It has no `__init__.py`. |
| `data/` | `build_deepscaler_qwen3_30b_difficulty_v2.py`, `build_deepscaler_qwen3_30b_v2_veryhard_band.py`, `build_deepscaler_qwen3_30b_difficulty_dataset.py` and the other `build_*` | Band dataset builders. Devbox-only: their default input and output directories are absolute paths on the devbox (`--questions`, `--grades` and `--output-dir` replace them; the `veryhard` builder has no option for the directory of the build it extends). `build_deepscaler_easy_medium.py` without arguments rewrites its parquet files under `~/verl/data`. `--upload` publishes to the Hub. |
| | `prepare_deepscaler_qwen3_30b_difficulty_v2_rl_data.py`, `prepare_deepscaler_qwen3_30b_difficulty_rl_data.py`, `prepare_qwen3_four_band_distill.py` | Pod-side download of one band at a pinned revision (v2, v1); data preparation of `scale_train/run_qwen3_four_band_base_distill.sh`. |
| | `generate_deepscaler_4bpt_samples.py`, `grade_band_eval_samples.py`, `score_own_sample_nll.py`, `qwen3_base_native_chat.jinja` | Sampler, strict grader, own-sample NLL and the Qwen3 prompt template of the offline evals. |
| | `generate_gemma4_distill_traces.py`, `build_gemma4_distill_training_view.py`, `preflight_*`, `tests/` | Teacher traces and training views for off-policy distillation (Qwen3 too, despite the names), with their CPU tests. |
| `data/`, `eval/local/` | `data/gemma4_it_fewshot4_math.jinja`, `eval/local/fewshot_prompt_compare_gen.py`, `eval/local/fewshot_prompt_compare_grade.py` | Gemma 4 few-shot prompt: a chat template with 4 worked examples, a local-GPU sampler that draws N responses per validation question of the Gemma bands under a given template, and its grader (the RL grader; it imports `verl` from the devbox main checkout by absolute path). `scale_train/run_deepscaler_samples_st.sh` samples with the template's stops when `SAMPLER_PRESET=gemma4`. |
| `scale_train/` launch chain | `launch_st_job.py`, `launch_st_with_code.sh`, `supervise_borrowing_job.py`, `borrowing_fallback_watcher.sh`, `st_config/` | Submit one ScaleTrain job; ship a git archive and submit; relaunch a job until its S3 completion receipt exists; move long-queued jobs to borrowing; image build files. `launch_st_job.py` submits unless it is given `--dry-run`, also when run with no arguments (its defaults are 2 instances x 8 GPUs and the job name `rl-distill`). |
| `scale_train/` run-files (pod side) | `run_qwen3_v2_optimized_rl.sh` | Entry of every v2 RL and OPD job: execution settings, then the next file. |
| | `run_gemma4_pt_deepscaler_4of4strict_rl.sh` | The run-file of all RL and OPD (Qwen3 and Gemma 4, despite the name): env, data prep, checkpoint restore, `run_dapo_rl.sh`, completion. |
| | `run_qwen3_passk32_evals_st.sh`, `qwen3_eval_manifest.py` | The x32 eval job and the validator of its task manifest. |
| | `run_qwen3_v2_offkl_then_opd.sh`, `run_qwen3_v2_single_gpu_smoke.sh`, `run_qwen3_four_band_base_distill.sh` | Off-policy warm start followed by OPD in one job; a one-step layout check; 1.7B -> 4B base distillation. Every `run_*.sh` is a pod run-file, started on a pod through `launch_st_job.py --run-file`: do not run one on the devbox (the layout check starts the whole RL run-file). |
| `scale_train/` v1 chain | `launch_qwen3_30b_a3b_medium_rl.sh`, `start_qwen3_30b_a3b_medium_rl_supervisor.sh`, `launch_qwen3_onpolicy_distill.sh`, `start_qwen3_onpolicy_distill_supervisor.sh`, `launch_qwen3_opd_recipe_v2_batch.sh`, `run_qwen3_30bm_to_4b_distill_st.sh` | Qwen3 RL for every `QWEN_SIZE` (despite the name), OPD, and off-policy distillation, launched through the git-archive chain. |
| `scale_train/` planners | `plan_qwen3_v2_batch_sweep.py`, `plan_qwen3_4b_prime_student_opd.py`, `plan_qwen3_distilled_1p7b_rl_vs_opd.py` | Write or print a plan; never submit. Kept as they were run, as records of how logged runs were planned. The first holds the v2 RL recipe the TIS runs inherited; it reads `.scale_train_supervisors/qwen3-base-rl-seeds-20261104/plan.json` and writes `plan.json` and `configs/` into `.scale_train_supervisors/qwen3-v2-batch-sweep-20261108/` of its own checkout (gitignored), so it does not run from a fresh clone, and it refuses once that plan has `launch_authorized`. The second only prints, but the commands it prints name `supervise_with_proxy.py` and `rolling_janitor.py` in the gitignored plan directory `qwen3-4b-prime-student-opd-20261105` and the SDK interpreter of the devbox. The third prints and reads no file. |
| `scale_train/qwen3_v2/` | `rule.py`, `prepare_rl_*.py`, `prepare_rule.py`, `launch_opd.py`, `opd_recipe.py`, `prepare_opd_evals.py`, `watch_*.py`, `seed_pipeline.py`, `switch_pool.py`, `eval_switch.py`, `supervise_with_proxy.py`, `kube_read.py`, `follow_proxy_log.py`, `build_code_archive.py`, `plan_dirs.py`, `eval_index/` | The v2 TIS tooling (next section). `plan_dirs.py` holds every path and S3 prefix. |
| `scale_train/gemma4/`, `scale_train/evolm/`, `evolm/` | | Gemma 4 and EvoLM launchers and run-files (historical). |
| `analysis/run_board/` | `build.py`, `build_tis_r3.py`, `build_tis_r5.py`, `cmp_r3.py`, `top5_r3.py`, `pareto_r3.py`, `templates/`, `snapshots/` | Computes FLOPs, split-sample x32 scores and the RL / OPD Pareto panels from the plan directories and S3, renders the board pages from `templates/`, and writes the dated results snapshot. |
| `analysis/` | `qwen3_flops_matched_opd_vs_rl.py`, `plot_extreme_g4_ablation.py`, `qwen3_*`, `plot_*` | Older reports and plots; outputs in `figures/`. `plot_extreme_g4_ablation.py` is devbox-only: it has no main guard, reads the plan directories of the devbox main checkout by absolute path and writes a PNG into the cwd as soon as it is run or imported. |
| `paper/` | `scaling/`, `results/`, `data/`, `extract_snapshots.py` | Paper figures and Table 1 from saved JSON snapshots (chess and math). |
| `eval/`, `eval/local/` | `summarize_qwen3_math_suite.py`, `eval_qwen3_trace_forward_kl.py`, `eval_math_passk.py`, `eval_gemma4_*` | Offline eval drivers and summarizers; local-GPU re-evals. |
| `utils/` | `reshard_fsdp2_checkpoint.py`, `recover_wandb_from_podlog.py`, `patches/` | Reshard an FSDP2 checkpoint to another GPU count; rebuild W&B metrics from a pod log; Ray patches for the devbox. |
| `docs/`, `figures/` | | Results documents and the plots and tables they cite. |
| `../tests/` | `special_standalone/test_rl_distill_*.py` (40 files), files under `utils/`, `workers/`, `trainer/`, and `data/tests/` here (8 files) | CPU tests of the fork ("Tests" below). |

`verl/` is upstream code with narrow edits (reward in `verl/utils/reward_score/math_verify.py`, on-policy distillation in
`verl/trainer/distillation/`, FSDP engine fixes, checkpoint and resume helpers). `lm-evaluation-harness/` is an unmodified
gitlink used only by the Gemma 4 out-of-distribution evals.

## The Qwen3 v2 TIS pipeline

Recipe, rule and results are in [docs/QWEN3_V2_TIS.md](docs/QWEN3_V2_TIS.md); every tool and its options are in
[scale_train/qwen3_v2/README.md](scale_train/qwen3_v2/README.md). One command per stage, run from the repo root:

```bash
PY=<main checkout>/.venv/bin/python; V2=rl-distill-scripts/scale_train/qwen3_v2
export QWEN3_V2_REPO_ROOT=<main checkout>     # where .scale_train_supervisors/, .env and .venv are; default: this checkout

# 1. Dataset bands. Published already; a local rebuild needs the teacher samples (--questions, --grades). Do not pass
#    --upload again: it commits onto the current head of the dataset repo (it names no parent revision), replaces
#    README.md and manifest.json there and deletes very_hard/*. Revision 7ee29444 (band veryhard) was committed later,
#    on top of the 4-band revision 252cb245, by build_deepscaler_qwen3_30b_v2_veryhard_band.py
$PY rl-distill-scripts/data/build_deepscaler_qwen3_30b_difficulty_v2.py --output-dir DIR
# 2. Code archive for the pods: an existing archive with some files replaced. Writes locally; upload by hand
$PY $V2/build_code_archive.py BASE_TGZ TREE OUT_DIR --name NAME --base-sha256 SHA --changed PATH
# 3. Plan RL runs (writes runs/<id>/run.json of runs that are not launched yet and dry-runs the launch);
#    --launch --authorization TEXT starts one supervisor per run
$PY $V2/prepare_rl_smallrung.py          # also prepare_rl_extreme_seeds.py, prepare_rl_8b_extreme.py
# 4. What a supervisor runs (the planners build this command; do not type it by hand)
#    <SDK python> <supervisor entry> <supervisor flags> -- /usr/bin/python3 rl-distill-scripts/scale_train/launch_st_job.py \
#       --code-s3-uri s3://scale-ml/genai/rl-distill/code/<name>-<sha256>.tar.gz --run-file run_qwen3_v2_optimized_rl.sh \
#       --dotenv <main checkout>/.env --env-vars KEY=VALUE,... [--allow-borrowing]
# 5. On the pod: run_qwen3_v2_optimized_rl.sh -> run_gemma4_pt_deepscaler_4of4strict_rl.sh -> run_dapo_rl.sh -> dapo.main_dapo
# 6. Rule checkpoints of finished RL runs and their x32 evals (one 4-GPU job per group)
$PY $V2/prepare_rule.py --group r4       # r4 | r3 | seeds | extra; --launch --authorization TEXT submits
# 7. OPD into Qwen3-1.7B-Base from every 4B rule checkpoint
$PY $V2/launch_opd.py                    # --seed RUN_ID | --smallrung; --launch --authorization TEXT submits
# 8. x32 evals of each student's 3 best-validation checkpoints. N = the highest existing plan-b<N>.json + 1
$PY $V2/prepare_opd_evals.py --group r4 --launch-batch N     # --launch --authorization TEXT submits
# 9. Numbers: FLOPs, split-sample scores, frontier, dated snapshot (reads plan directories and S3, starts nothing)
(cd rl-distill-scripts && $PY -m analysis.run_board.pareto_r3 --plan-root <main checkout>/.scale_train_supervisors \
    --cache-dir /dev/shm/run-board --snapshot-json analysis/run_board/snapshots/qwen3_v2_tis_YYYYMMDD.json --note "...")
# 10. The paper's math figure, from the snapshot in paper/data/
$PY rl-distill-scripts/paper/results/math_detour.py OUTDIR
```

- Nothing is submitted, cancelled or uploaded without `--launch`, and `--launch` needs `--authorization TEXT` (who approved
  the launch and when; the text is recorded with what is launched) on every tool: planners, watchers
  (`watch_extra.py`, `watch_opd_evals.py`, `seed_pipeline.py`) and pool switches (`switch_pool.py`, `eval_switch.py`).
  Each of them prints its usage for `-h` / `--help`.
- Without `--launch`: `prepare_rl_*.py` and `launch_opd.py` write the records of runs that are not launched yet
  (`runs/<id>/run.json`, `plan.json`, `opd-runs/<id>/run.json`, `dry-run.log`) into the plan directories of `QWEN3_V2_REPO_ROOT` and run
  `launch_st_job.py --dry-run`; `prepare_rule.py` and `prepare_opd_evals.py` write their plan files into a new temporary
  directory whose path they print; the watchers make one pass and print `WOULD RUN ...`; the switches dry-run the new
  launch and print the job they would cancel. A dry run is not free of side effects: with `QWEN3_V2_REPO_ROOT` set to the
  main checkout the first two write those records into the live plan directories, the planners read S3 with the profile
  `QWEN3_V2_AWS_PROFILE` (default `ml-worker`), the eval planners download `manifest.json` of the dataset revision from the
  Hugging Face Hub into the Hub cache, and a tool that reads validation curves creates `/dev/shm/run-board`
  (`QWEN3_V2_BOARD_CACHE_DIR`) when it is missing.
- A planner leaves a launched run, rule plan or OPD-evals batch as it is, with or without `--launch`. Do not plan or
  launch OPD-evals batches by hand while `watch_opd_evals.py` or its plan-directory original `watch.py` runs (the original
  was running on 2026-12-05 04:08 UTC; none ran at 20:37 UTC): it takes the highest N + 1, and two launches of the same new N within a few
  seconds are not excluded. The plan-directory script that preceded `prepare_rule.py` overwrote
  the launched rule plan `plan-rule-r4.json` on 2026-12-02 in a re-prepare without `--launch`; its launch record was
  restored afterwards (the `note` of that plan; `scale_train/qwen3_v2/eval_index/README.md`).
- The planners of the two main sweeps (plan directories `qwen3-v2-tis-r3-20261112` and `qwen3-v2-tis-r4-20261120`) are not
  in git; the three `prepare_rl_*.py` copy the `run.json` of a finished sweep run.
- The rule x32 evals of the Qwen3-8B run (5 checkpoints) ran on 2026-12-05 13:22 to 14:50 UTC, planned by the
  plan-directory script; the planner of this folder has planned an 8B run only in its tests
  ([scale_train/qwen3_v2/README.md](scale_train/qwen3_v2/README.md), "Not verified").

## How code reaches the pods

Pods start from a pre-built image and unpack a code tarball over it (`launch_st_job.py --code-s3-uri`). There are two ways
to make that tarball.

**1. Git archive of a commit (`CODE_REF`).** `launch_*.sh` -> `scale_train/launch_st_with_code.sh` -> `launch_st_job.py`.
`launch_st_with_code.sh` packs `git archive $CODE_REF` (default `HEAD`), uploads it as
`s3://scale-ml/genai/rl-distill/code/rl-distill-code-<sha8>.tar.gz` and submits; it is not a dry run. Uncommitted changes are
not shipped. Used by the v1 Qwen3 chain, Gemma 4 and EvoLM on `main`, and by the chess launchers of branch `jiahaoz`, which
call this script from the main checkout with `CODE_REF=<chess commit>`. A supervisor pins the `CODE_REF` it started with.

**2. Content-addressed tarball (all Qwen3 v2 runs).** The job gets `--code-s3-uri .../code/<name>-<sha256>.tar.gz`, where the
name carries the sha256 of the file. No git ref is involved: each archive is an earlier archive with a few members replaced
(`scale_train/qwen3_v2/build_code_archive.py`). The 12 archives the v2 TIS runs use, with full names, run counts and changed
members: [scale_train/qwen3_v2/README.md](scale_train/qwen3_v2/README.md), "Code archives".

| Archives | Jobs | Dataset revision |
|---|---|---|
| `qwen3-v2-resume-fixed-wandb-sync-0019fc7b`, `-reshard-63379eeb` | RL on `hard`, `very_hard` | c958fae5 |
| `qwen3-v2-resume-fixed-wandb-sync-4band-515c3d00`, `-4band-8b-990fa4d8`, `-4band-8b-wrapembed-0cc63a44` | RL on `easy`, `extreme`; seed reruns; 8B | 252cb245 |
| `qwen3-v2-resume-fixed-wandb-sync-5band-86ca3d4c` | RL on `veryhard` | 7ee29444 |
| `qwen3-v2-icepop-624a699f`, `-4band-cc2cc50c`, `-5band-3e54a21f` | OPD | c958fae5, 252cb245, 7ee29444 |
| `qwen3-v2-eval32-275d89d1`, `-4band-c84189e5`, `-5band-03f1fc0c` | x32 evals | from the task manifest: c958fae5, 252cb245, 7ee29444 |

**Which tree state matches which archive.** No archive equals this tree. The import of 2026-12-04 compared the sha256 of
every member of 46 archives under `s3://scale-ml/genai/rl-distill/code/` with this tree and with commit `92b26078`. For the
12 archives above:

| File in the tree | Archives with the same bytes |
|---|---|
| `dapo/validation_early_stopping.py`, `run_dapo_rl.sh`, `setup_env_gemma4.sh`, `verl/trainer/ppo/ray_trainer.py`, `verl/utils/dataset/stateful_resume.py` | all 12 |
| `dapo_ray_trainer.py`, `verl/trainer/distillation/losses.py` (with the bypass branch that OPD uses) | the 3 OPD and the 3 eval archives. The 6 RL archives hold the `92b26078` versions without that branch, which runs only with `ROLLOUT_CORR_BYPASS=True`. |
| `scale_train/run_gemma4_pt_deepscaler_4of4strict_rl.sh` | none. The import found the tree's file to be a superset of the archives' versions, except for the reshard block named two rows below. |
| `scale_train/run_qwen3_v2_optimized_rl.sh` (allows Qwen3-8B-Base) | the two `8b` archives |
| `data/prepare_deepscaler_qwen3_30b_difficulty_v2_rl_data.py` (pins 7ee29444) | `qwen3-v2-icepop-5band-3e54a21f` |
| `full_checkpoint_s3.py` | the two `5band` RL and OPD archives |
| `scale_train/run_qwen3_passk32_evals_st.sh`; `scale_train/qwen3_eval_manifest.py` | the 3 eval archives; `qwen3-v2-eval32-5band-03f1fc0c` only |
| `utils/reshard_fsdp2_checkpoint.py` | `-reshard-63379eeb` only. That archive's RL run-file calls it from a 15-line block that is not in the tree; nothing in the tree calls it. |
| `verl/utils/reward_score/math_verify.py` (per-worker memory limit, pool rebuild on timeout), `verl/trainer/sft_trainer.py` (epoch-boundary resume) | none of the 34 `qwen3-v2-*` archives; they hold the `92b26078` versions |

So a v2 pod ran its archive, not this tree. To repeat a v2 run exactly, reuse its archive. An archive built from this tree
pins dataset revision 7ee29444 and ships a grader file that no v2 pod ran.

## Dataset pins and band names

Dataset `JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2`: DeepScaleR questions grouped by how many of 8 samples
of Qwen3-30B-A3B-Base were correct, 3,000 training and 300 validation questions per band. Run ids, S3 prefixes and plan files
use the dataset band ids; the paper and the results document use the names in the first column.

| Paper band | Correct of 8 | Band id @ revision the runs loaded | Plan directory |
|---|---|---|---|
| Easy | 4-8 | `easy` @ 252cb24579c9c9b385a150e32b4b0ce5998531cb | `qwen3-v2-tis-r4-20261120` |
| Medium | 2-3 | `hard` @ c958fae5adcca989ce6e6eefbe033dc89b2ee12d | `qwen3-v2-tis-r3-20261112` |
| Hard | 1 | `very_hard` @ c958fae5adcca989ce6e6eefbe033dc89b2ee12d | `qwen3-v2-tis-r3-20261112` |
| Extreme | 0 | `extreme` @ 252cb24579c9c9b385a150e32b4b0ce5998531cb | `qwen3-v2-tis-r4-20261120` |

| Revision | Bands | Constant in `scale_train/qwen3_eval_manifest.py` |
|---|---|---|
| c958fae5adcca989ce6e6eefbe033dc89b2ee12d | `easy` 6-8, `medium` 4-5, `hard` 2-3, `very_hard` 1 | `V2_REVISION` |
| 252cb24579c9c9b385a150e32b4b0ce5998531cb | `easy` 4-8, `medium` 2-3, `hard` 1, `extreme` 0 | `V2_4BAND_REVISION` |
| 7ee29444b01c700dc6e846abc74fe1561b6b8dba | the 252cb245 bands and `veryhard` (0 of 8, then at least 1 of 16 on a resample) | `V2_5BAND_REVISION` |

- A band id must be read with its revision: `hard` is paper Medium at c958fae5 and paper Hard at 252cb245 and 7ee29444.
- The data-prep file in the tree pins 7ee29444 and accepts `easy`, `medium`, `hard`, `extreme`, `veryhard`. From the tree,
  paper Medium is `DIFFICULTY_DATASET=medium` and paper Hard is `hard`. Of the revisions in the table, the id `very_hard`
  exists only at c958fae5. It also exists at eb3268e05262008df987a365f04de832467abb25 (2026-11-19: the c958fae5 bands plus
  `extreme`), an intermediate revision that 252cb245 superseded on 2026-11-20; the log records no run on it (entries
  2026-11-19 23:30Z and 2026-11-20 00:45Z).
- The log entry of 2026-11-20 00:45Z states that `medium` / `hard` at 252cb245 hold exactly the questions of `hard` /
  `very_hard` at c958fae5 (UID-set hashes checked then). Not re-verified for this file.
- Whether 7ee29444 equals 252cb245 on the four shared bands is not verified. The `veryhard` builder is written to commit
  only new files on top of 252cb245.
- The v1 dataset (`...-10k`, without `-v2`; revision be4dcd8b, its `very_hard` at 5b9063e8) is used by the v1 chain only.

## Supervisors, and what must not move while they run

Live processes read the **main checkout**, not other worktrees.

- v1 Qwen3, Gemma 4 and chess runs: tmux sessions `rl-<name>` running `scale_train/supervise_borrowing_job.py`, state in
  `<main checkout>/.scale_train_supervisors/<name>-<date>/`. Every relaunch runs `launch_st_with_code.sh` with the pinned
  `CODE_REF`, so that commit must stay reachable in the main checkout's `.git`.
- Qwen3 v2 runs: detached processes, no tmux. Each is `<SDK python> <plan root>/qwen3-4b-prime-student-opd-20261105/supervise_with_proxy.py
  <flags> -- /usr/bin/python3 <main checkout>/rl-distill-scripts/scale_train/launch_st_job.py <job flags>`, where `<plan root>`
  is `<main checkout>/.scale_train_supervisors`. The wrapper loads `scale_train/supervise_borrowing_job.py` by path, replaces
  its functions `_job_status`, `_scale_train_status`, `_pod_name`, `_start_pod_log_capture` and `_read_s3_json_object`, and
  calls `_classify_pod_payload`, `_read_s3_json_object_sdk` and `main`. It reads pods through a read-only `kubectl proxy` on
  `/tmp/rl-distill-kube-ro-20261104/api.sock` and imports `/tmp/rl_distill_kube_read.py`. Both are gone after a reboot;
  restart steps: [scale_train/qwen3_v2/README.md](scale_train/qwen3_v2/README.md). The tracked copy of the wrapper is
  `scale_train/qwen3_v2/supervise_with_proxy.py`; supervisors planned from this folder use it.
- The eval watchers call `scale_train/qwen3_eval_manifest.py` and `launch_st_job.py --run-file run_qwen3_passk32_evals_st.sh`.

While any supervisor or watcher runs, do not move, rename or change the command line, environment names or private function
names of: `full_checkpoint_s3.py`, `main_dapo.py`, `dapo_ray_trainer.py`, `hf_push.py`, `config/`, and in `scale_train/`:
`supervise_borrowing_job.py`, `launch_st_job.py`, `launch_st_with_code.sh`, `qwen3_eval_manifest.py`,
`borrowing_fallback_watcher.sh`, `st_config/`, `run_qwen3_v2_optimized_rl.sh`, `run_gemma4_pt_deepscaler_4of4strict_rl.sh`,
`run_qwen3_passk32_evals_st.sh`, `launch_qwen3_onpolicy_distill.sh`, `launch_qwen3_30b_a3b_medium_rl.sh`,
`start_qwen3_onpolicy_distill_supervisor.sh`, `start_qwen3_30b_a3b_medium_rl_supervisor.sh`,
`launch_qwen3_opd_recipe_v2_batch.sh`. Leave in place in the main checkout: `.env`, `.venv/`, `.scale_train_supervisors/`
(plan directories with their scripts, `wandb_defaults.json`, `run-board/`). Make structural edits in a separate worktree and
merge when nothing depends on the old layout.

Stop a tmux-supervised run: `touch <state dir>/STOP`, then `tmux kill-session -t "=rl-<name>"` (the `=` makes the match
exact). Stop a v2 supervisor: `touch` the `STOP` file in its run directory.

## Environments

Two venvs at the root of the main checkout, both editable installs of it: `.venv` (`setup_env.sh`: torch 2.9.1,
transformers 4.57.6, flash-attn) for devbox tools, planners, the run board and the paper scripts, and `.venv-gemma4`
(`setup_env_gemma4.sh`: torch 2.11, transformers 5.14.1, no flash-attn, no matplotlib), which every pod builds and trains
with, Qwen3 included. In another worktree set `PYTHONPATH=<worktree>:<worktree>/rl-distill-scripts` and check
`python -c "import verl; print(verl.__file__)"`. A repo-root `.env` (untracked) holds `HF_TOKEN` and `WANDB_API_KEY`;
`launch_st_job.py --dotenv` forwards them to jobs. Build commands and versions: [../CLAUDE.md](../CLAUDE.md).

## Tests

CPU only; no service is contacted. Both commands passed on 2026-12-05 in this tree; the comments are their result lines.

```bash
cd <checkout>; export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl-distill-scripts
export CUDA_VISIBLE_DEVICES= WANDB_MODE=disabled HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TMPDIR=/dev/shm/rl-distill-tests; mkdir -p $TMPDIR      # keep it short: a long TMPDIR hangs the DataLoader tests
T=(tests/special_standalone/test_rl_distill_*.py rl-distill-scripts/data/tests
   tests/test_validation_early_stopping_batch_sweep.py
   tests/utils/reward_score/test_math_verify_strict_boxed_on_cpu.py tests/utils/reward_score/test_math_verify_worker_limits_on_cpu.py
   tests/utils/ckpt/test_gemma4_checkpoint.py tests/utils/test_fsdp_grad_norm_diagnostics.py
   tests/utils/test_prepare_micro_batches_fixed_length_sort.py tests/utils/test_prepare_micro_batches_with_group_size.py
   tests/utils/test_generation_token_suppression.py tests/workers/utils/test_losses.py tests/workers/utils/test_padding.py
   tests/workers/engine tests/workers/config/test_actor_config_on_cpu.py tests/workers/rollout/test_vllm_cli_args_on_cpu.py
   tests/trainer/test_sft_validation_loader.py tests/trainer/test_sft_epoch_resume.py tests/trainer/test_stateful_dataloader_resume.py)
<main checkout>/.venv/bin/python -m pytest -q -p no:cacheprovider --basetemp=$TMPDIR/venv "${T[@]}"
#   884 passed, 10 skipped, 297 warnings in 214.66s (0:03:34)
<main checkout>/.venv-gemma4/bin/python -m pytest -q -p no:cacheprovider --basetemp=$TMPDIR/gemma4 "${T[@]}"
#   886 passed, 4 skipped, 309 warnings in 245.02s (0:04:05)
```

- Run from the repo root (`tests/workers/config/test_actor_config_on_cpu.py` needs that cwd).
- Skipped under `.venv` and run under `.venv-gemma4` (9 of the 10 skips): `test_rl_distill_reshard_fsdp2_checkpoint.py` (2
  tests; needs torch 2.11), `tests/workers/engine/test_gemma4_router_replay_on_cpu.py` (3) and
  `test_gemma4_distill_logits_on_cpu.py` (2) (need transformers 5), all of `test_qwen3_moe_router_replay_on_cpu.py` (same
  reason; 7 tests, reported as 1 skip), `tests/utils/test_generation_token_suppression.py` (1; needs a venv without
  flash-attn).
- Skipped under `.venv-gemma4` and run under `.venv` (3 of the 4 skips; no matplotlib there): `test_rl_distill_paper_fits.py`
  and `test_rl_distill_paper_results.py` (6 tests each, reported as 1 skip each) and
  `test_plot_seeds_draws_the_reruns_against_seed_42` in `test_rl_distill_qwen3_v2_plans.py`.
- Skipped in both: 1 comparison of `build_code_archive.py` with the plan-directory script it was ported from, which is not
  in git (set `QWEN3_V2_ORIGINALS` and `QWEN3_V2_R4_ARCHIVE`; see
  [scale_train/qwen3_v2/README.md](scale_train/qwen3_v2/README.md), "Tests").

## Where results live

| What | Where |
|---|---|
| Qwen3 v2 TIS results, recipe, rule | [docs/QWEN3_V2_TIS.md](docs/QWEN3_V2_TIS.md) |
| The numbers behind it: every rule checkpoint and OPD student with FLOPs and x32 | `analysis/run_board/snapshots/qwen3_v2_tis_20261204.json` (built 2026-12-04 23:54 UTC; 16 runs were still training) |
| Chronological record of every experiment | [PROGRESS_LOG.md](PROGRESS_LOG.md), newest first; the monitoring entries of 2026-11-01 to 2026-11-06 are in `PROGRESS_LOG_ARCHIVE.md` |
| Run -> checkpoints -> S3 location of each x32 eval | `scale_train/qwen3_v2/eval_index/`: copies of the eval plan files taken 2026-12-05 00:15 UTC, through OPD-evals batch b20. Later batches are only in `<main checkout>/.scale_train_supervisors/qwen3-v2-tis-opdrule-eval32-20261202/`. |
| Data of the paper's figures | `paper/data/` (dated; the math snapshot is older than the run-board snapshot, see `paper/README.md`) |
| Run state: `run.json`, `state.json`, pod logs | `<main checkout>/.scale_train_supervisors/<plan directory>/` (local, not in git; may echo job environment, do not print) |
| Checkpoints, `best_hf`, eval samples and grades | under `s3://scale-ml/genai/rl-distill/`; the prefix of each run family is in `scale_train/qwen3_v2/plan_dirs.py` and in its plan files |
| W&B | entity and project in `docs/WANDB_DESTINATION.md` |
| Older results tables and plots | `figures/`, cited from the documents under `docs/` |

## Historical

Kept for the record; none describes the current recipe.

- `docs/QWEN3_RESULTS.md`: Qwen3 results on the v1 dataset, last updated 2026-10-26; its headline is superseded by
  QWEN3_V2_TIS.md.
- `docs/RECIPES.md`, `docs/OPERATIONS.md`: recipes and operations as of 2026-10-26 (v1 hyperparameters, tmux supervisors).
- `docs/QWEN3_DIFFICULTY_V2_20261108.md`: the v2 dataset at revision c958fae5, before the four-band layout.
- Frozen mid-run snapshots, each with a status line naming where its final numbers are: `docs/QWEN3_VERY_HARD_ZERO8_20261104.md`,
  `docs/QWEN3_BASE_RL_SEEDS_20261104.md`, `docs/QWEN3_14B_RL_20261104.md`, `docs/QWEN3_4B_PRIME_STUDENT_OPD_20261105.md`,
  `docs/QWEN3_FOUR_BAND_BASE_DISTILL_20261106.md`.
- Other v1 Qwen3 studies: `docs/QWEN3_DISTILLED_1P7B_RL_VS_OPD.md`, `docs/QWEN3_0P6B_TO_1P7B_BASE.md`,
  `docs/MATCHING_TEACHER_STUDENT_PERFORMANCE.md`, `docs/QWEN3_MATH_SUITE_RESULTS.md`, `docs/QWEN3_OPD_V1_CONTINUATION_AUDIT.md`,
  `docs/QWEN3_VERY_HARD_EVAL_AUDIT_20261104.md`.
- Earlier v2 rounds (first batch sweep, IcePop RL, the 0.6B and group-size-4 runs, the `veryhard` band): in `PROGRESS_LOG.md`
  only.
- Gemma 4 (E2B, E4B, 12B): `docs/GEMMA4_RESULTS.md`; all Gemma experiments were stopped on 2026-11-04. Code:
  `scale_train/gemma4/`, `eval/`, the `gemma4` files of `data/`.
- EvoLM (0.5B, 1B, 4B): `evolm/`, `scale_train/evolm/`; log entry of 2026-11-06 17:55Z.
- Gemma 3, MoE upcycling, Megatron, SFT, few-shot RL and the NeMo-RL reproduction were removed on 2026-10-26; the last commit
  with them is `8aefaa5a`.
