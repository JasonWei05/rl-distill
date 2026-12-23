# synth: RL and distillation on synthetic tasks (maze, sudoku, chess)

`synth/` is a self-contained trainer in plain PyTorch: its own model code, sampler, pretraining, SFT, RL and
distillation loops. It does not use verl, Ray or vLLM (the Qwen3 / Gemma 4 math line on branch `main` does). One config
file per environment (`configs/<name>.yaml`) drives every stage, and the task is a plug-in in `tasks.py`:

- **maze** and **sudoku**: generated puzzles; Qwen2-shaped models of 0.55M to 13.3M parameters (`model.ARCH`: `3XS` ...
  `L`) trained from scratch, tuned to fixed pass@1 levels, then RL.
- **chess**: the pre2post-chess testbed (arXiv 2607.16097, github.com/pavelslab-nyu/pre2post-chess): Lichess puzzles
  answered over several turns with a search-trace CoT; Qwen3-shaped models `20m` ... `410m`, pretrained on games, SFT'd
  on traces, then RL or distillation.

Stages: config -> data -> pretraining (chess) -> SFT -> tuning (maze / sudoku) -> RL or distillation -> evaluation ->
result page. Every experiment is logged in [`../PROGRESS_LOG.md`](../PROGRESS_LOG.md), newest first.

Sections: [Layout](#layout), [Environment](#environment), [Common jobs](#common-jobs),
[Running on ScaleTrain](#running-on-scaletrain), [Drivers](#drivers),
[Published chess experiments](#published-chess-experiments-scripts-ledgers-log-entries),
[Branches](#branches-what-is-and-is-not-here), [Conventions](#conventions), [Tests](#tests).

Hand-off for the small-teacher task (5M / 10M models pretrained, SFT'd and RL'd to teach the 20M; public data paths):
[`SMALL_TEACHERS.md`](SMALL_TEACHERS.md).

## Layout

Modules that the scripts import:

| Path | What |
|---|---|
| `tasks.py` | The tasks `Maze`, `Sudoku`, `Chess`: vocabulary, example generation (CPU), `parse` and `judge`, the reward (GPU). |
| `model.py` | Qwen2 / Qwen3 run functionally on a weight dict; HF model directories plus `synth.json` (the config a model was trained on); the prefix-shared CUDA-graph sampler `Decoder`. |
| `attn.py` | Triton kernel of the sampler's cache read (`fastrl.py --decode-kernel`, part of `--fast`). |
| `ops.py` | Triton kernels of the update's RMS norm, rotation and MLP gate with their backward passes (`fastrl.py --fast-ops`, part of `--fast`). |
| `supervised.py` | What `sft.py` and `pretrain.py` share: background batches, AdamW and the lr schedule, the resumable run dir. |
| `files.py` | Whole-file writes for run dirs, ledgers and driver state: to `<path>.tmp`, then renamed. |

Data and trainers:

| Path | What |
|---|---|
| `data.py` | A config's dataset: `<split>.npy` uint8 token arrays and `meta.json`. `--refresh` rewrites only the config in `meta.json`. |
| `corpus.py` | The chess pretraining corpus from the HF dataset named in `configs/chess_pretrain.yaml`: `train-<k>.npy` parts, `val.npy` (held-out games), `meta.json`. |
| `pretrain.py` | Chess pretraining from scratch: one size, token budget, peak lr and seed per run; one process per visible GPU. It refuses to start unless `CUDA_VISIBLE_DEVICES` names its GPUs. |
| `sft.py` | Supervised training on a dataset's demonstrations, from scratch (`--size`, `--seed`) or from an HF model dir (`--init`). |
| `tune.py` | Maze / sudoku: a finished SFT run tuned to the config's pass@1 levels, one RL base per level (`<run>/tune/<level>`). |
| `fastrl.py` | RL (GRPO, PPO clip x token TIS) and on-policy distillation (`--teacher`). Its module docstring is the reference for every flag. |
| `fkl_traces.py` | One temperature-1 sample per prompt from a teacher model: the traces that `fkl.py` trains on. |
| `fkl.py` | Off-policy forward-KL distillation of a student on those traces. |
| `theirs.py` | pre2post-chess's own SFT trainer as a pack job (the parity check, log entry 2026-11-18). |

Evaluation, export and results:

| Path | What |
|---|---|
| `eval.py` | pass@k of a model (`--model`) or of an SFT checkpoint (`--run --step`) on a dataset split. |
| `eval_curve.py` | `eval.py` on every checkpoint of an SFT run as it lands. |
| `rescore.py` | Saved RL validation checkpoints (`<run>/ckpts/r<rollouts>/`) re-scored with more samples per puzzle. |
| `pretrain_eval.py` | A pretrained model on the B1-B5 benchmark puzzles without CoT (`build`, `eval`). |
| `fkl_eval.py` | A model on each band's validation puzzles: pass@k, own-sample entropy and NLL, tokens per response. |
| `export.py` | A checkpoint of an SFT or pretraining run as an HF model dir. |
| `hf_upload.py` | The pretraining suite's models and model cards to the Hugging Face Hub (`stage`, then `upload`). Run by hand. |
| `report.py` | Maze / sudoku result tables or page from S3; `reports/rls_report.py`, `rlb_report.py`, `chess_pretrain_report.py`, `cot410_results.py` and `hf_upload.py` import its S3 helpers (`S3`, `aws`). |

ScaleTrain:

| Path | What |
|---|---|
| `plan.py` | Writes pack plans for `pretrain`, `sft`, `rl`, `eval` and `theirs` jobs (the maze / sudoku grids, the chess bases). |
| `pack.py` | Runs a plan on a machine's GPUs: jobs packed by GPU share, run dirs restored from and mirrored to S3; a run's `job.log` opens with its commands at every start (`CMD <UTC time> CUDA_VISIBLE_DEVICES=... <the plan's commands>`, since 2026-12-18). |
| `run_synth_st.sh` | The pod run-file: downloads the TAG's plan, runs `pack.py`, writes the TAG's COMPLETE marker. For pods only. |
| `launch_synth_st.sh` | The devbox launcher: uploads a plan and starts one supervised pod for it. |

Folders:

| Path | What |
|---|---|
| `configs/` | One yaml per environment: `maze25`, `maze33`, `maze49`, `sudoku9`, `sudoku9hard`; `chess` (their 85 SFT trace shards and recipe), `chess_big`, `chess_big_bos` (all 180 shards), `chess_cot410_inj`, `chess_cot410_noinj` (our 410m's traces; `noinj` is the SFT data of the `cot410noinj_*` RL bases), `chess_cot410tpp_noinj` (the same puzzles, traces from the `chess_tpp100` 410m), `chess_pretrain` (corpus and pretraining recipe), `chess_iso` (the same corpus, the iso-compute recipe: 2^19 token positions a step, 500 warmup steps, the peak lr, a linear fall over the last 10% of the steps), `chess_tpp100` (the same corpus further into the source, 141 parts; 2^19 positions a step, 5% warmup, cosine to 10% of the peak: the recipe of the runs at 100 tokens per non-embedding parameter). |
| `chess_hf/` | pre2post-chess's released tokenizer files (MIT), copied into exported chess models. Vendored: never edit. |
| `plans/` | Chess plan builders: `rl_scale_plan.py` (every batch size x learning rate family, the ladders and the sweep; its docstring lists them), `opd_plan.py` (B1 distillation), `sft_plan_cot410.py` (cot410 SFT and its evaluation; env `TRACES` names another trace set), `cot_gen_plan.py` (the pods of `datagen/cot_gen.py gen` for a pretrained model), `pt_iso_plan.py` (the lr tuning of the `chess_iso` recipe), `pt_tpp_plan.py` (pretraining at 100 tokens per non-embedding parameter on the `chess_tpp100` recipe: the budgets, the lr tuning per size, the export and no-CoT evaluation of every run), `rl_band_plan.py` and `chess_rl_plan.py` (two finished early grids). |
| `drivers/` | Devbox-side launch drivers (section Drivers): `pack_ladder.py`, `rnd_ladder.py` (the rounded-law ladders, launched in passes under a GPU cap), `rnd_opd.py` (their teachers distilled with the exact reverse KL in 500-step stages), `split_pods.py`, `opd_waves.py`, `ev_sweep.py`, `racer.py`, `pick_teachers.py`, `fkl_local.py`, helpers `pods.py`, `paths.py`. With `--launch` they submit and cancel real jobs. |
| `ledgers/` | Copies of the launch ledgers of the chess experiments since 2026-11-30 (JSON), one sub-folder per experiment; `ledgers/README.md` describes each file and what each launch ran. |
| `reports/` | Result pages, each a script and an `.html` template: `rls_report` (B1 grids and fits), `ladder_report`, `opd_report`, `matched_report` (on `opd_report.html`), `ablation_report`, `ev_sweep_report`, `fkl_report`, `chess_pretrain_report`, `rlb_report`; `cot410_results.py` (a table); `curves.py` (what the pages share). |
| `datagen/` | Chess data builders: `cot_gen.py` (search-trace CoT from our 410m), `rl_bands.py`, `rl_bands_eq_cands.py`, `rl_bands_eq.py` (the band puzzle sets B1-B4), `rl_bands_1m.py` (the 2^20-puzzle bands B1-B3 from the Lichess puzzle database), `rl_band_data.py` (one band's RL data dir). |
| `bench/` | GPU timing scripts: `bench_step.py` (a fastrl step by part), `bench_sampler.py`, `bench.py`, `bench_decode.py`, `bench_attend.py`, `bench_ops.py`, `bench_pretrain.py`. `tests/test_bench.py` checks on CPU that each one imports, builds its argument parser (`--help`) and still finds the names it takes from the synth modules. |
| `tests/` | The pytest suite (section Tests): `test_*.py`, `conftest.py` (the GPU and S3 skips, the stand-in `aws`), `fake_job.py` (a job for the pack tests), `run.py` (the suite as a pack job on a pod). |

The top level holds the modules other files import and the scripts that plans and drivers name (`pack.py` runs a
plan's commands relative to this folder), plus `hf_upload.py`. The scripts in the sub-folders put this folder on their
import path and run from any directory.

**Frozen interfaces.** Plans on S3, pinned code refs and launch loops name these; do not rename or remove them:
the names and CLIs of `fastrl.py`, `sft.py`, `pretrain.py`, `tune.py`, `eval.py`, `eval_curve.py`, `rescore.py`,
`export.py`, `theirs.py`, `pack.py`, `plan.py`, `tests/run.py`, `run_synth_st.sh` and `launch_synth_st.sh` (env `CODE_REF`,
`TAG`, `GPUS`, `PLAN`, `ALLOW_BORROWING`, `DEADLINE_HOURS`, `ST_IMAGE`, `S3`, `PRIORITY`, `ADOPT_JOB_ID`); the fastrl flags plans emit (`--base --data
--out --batch --minibatches --n --micro --lr --seed --steps --val-rollouts --val-at --val-n --save-val-ckpts
--warmup-updates --patience --collapse --fast --decode-mem-gb --wandb-project --wandb-id --teacher --distill-loss
--off-policy-steps --lr-decay --reward --keep-pad --pad`) and its run-dir formats (`ckpt.pt` and `best.json` keys, `ckpts/r<rollouts>/`,
`COMPLETE.json`); the `tests/test_fastrl.py` test names containing `val_n_and_val_ckpts`, `val_at`,
`val_rollouts_and_collapse`, `leaves_out`, `train_and_resume`, `two_rank`, `warmup_updates`, `teacher` or `opd` (plan
gates select by them); the names `plans/rl_scale_plan.py` exports; `chess_hf/` byte for byte.

## Environment

- Python: `.venv/bin/python` of the main checkout (3.12.13, torch 2.9.1+cu128), called `$PY` below. `report.py`
  needs Python >= 3.12. python-chess is not in the venv: chess data builds and chess tests need
  `PYTHONPATH=/tmp/jw_chess/pylib` (`$PY -m pip install --target /tmp/jw_chess/pylib chess`).
- S3 root: `s3://scale-ml/genai/rl-distill/synth`. Local root: `/tmp/synth`, with the same layout (`data/`, `chess/`,
  `runs/`). Reading S3 works with the devbox's instance role; writing needs `AWS_PROFILE=ml-worker`. Never write
  datasets, checkpoints or caches to EFS.
- A config's `task`, `max_response`, `data` and `sft` sections are frozen once its data is built: `meta.json`, a model's
  `synth.json` and a run's `run.json` carry the config, and stages refuse inputs built from another one. `tune`,
  `decode` and `rl` may change (`data.py --refresh` rewrites `meta.json`).

**What is devbox-only.** Nothing below is in git; `/tmp` is lost on a devbox reboot.

| What | Where | Used by; how to get it back |
|---|---|---|
| python-chess | `/tmp/jw_chess/pylib` | Chess data builds and tests; the `pip install --target` line above. |
| Released pre2post-chess files | `/tmp/jw_chess/hf` | The chess configs (`task.bench`, `task.rl`): HF `pavelslab-nyu/chess_puzzle_benchmark`, `pavelslab-nyu/chess_puzzle_training_datasets`. |
| SFT traces | `/tmp/jw_chess/traces/<set>` | `data.py` on a chess config (`task.traces`); S3 `chess/traces/<set>` (`fixed`, `fixed_all`, `cot410_inj`, `cot410_noinj`). Not on the devbox on 2026-12-05. |
| Band puzzle sets (CSV) | `/tmp/jw_chess/rl_bands_eq`, `/tmp/jw_chess/rl_bands_full` | `datagen/rl_band_data.py --bands`; S3 `chess/rl_bands_eq/`, `chess/rl_bands_full/`. |
| Local root | `/tmp/synth` | Datasets, bases and run dirs in the S3 layout; pods use the same path. Defaults that point into it: `report.py --cache /tmp/synth/report_cache`, `hf_upload.py --out /tmp/synth/hf_upload`. The built datasets are on S3 under `data/<name>/`: syncing one is faster than a rebuild. |
| Forward-KL work dir | `/tmp/jw_fkl` | The forward-KL start-point runs (`drivers/fkl_local.py --work`) and two test fixtures (`FKL_BASES`, `FKL_TRACES`). |
| S3 | `s3://scale-ml/genai/rl-distill/synth` (data, bases, runs, plans, pod markers), `s3://scale-ml/genai/rl-distill/code` (code tarballs) | The root is written out in `drivers/paths.py` (the default of env `S3`), in `plan.py` and in the two shell scripts; `pack.py` takes it as `--s3`. Env `S3` moves the launcher, the run-file, the drivers, `report.py`, the pages, `hf_upload.py` and `reports/cot410_results.py`; it does not move `plan.py`. |
| Main checkout | the `MAIN=` line of `launch_synth_st.sh` | Supervisors run from it, their state is in its `.scale_train_supervisors/`, and pods get their code from its git repository. |
| ScaleTrain, tmux, kubectl | the devbox | Launching, supervising and cancelling pods (`launch_synth_st.sh`, `drivers/`). Pod states: `env -u AWS_PROFILE kubectl get pods -n train`. |
| W&B | entity `rl-distill` | Pods set `WANDB_ENTITY=rl-distill WANDB_MODE=online`. By hand, `export WANDB_MODE=disabled` logs nothing. |
| `figs/` | on the devbox, outside git | The original launch ledgers and the scripts the live loops run (section Drivers). |

## Common jobs

Run names, W&B projects and output dirs below are examples (`demo`); the published names are under Conventions. The
commands are the recipes of the published chess runs at one size; they were not rerun for this README.

```bash
cd rl-distill-scripts/synth; export PYTHONPATH=/tmp/jw_chess/pylib
PY=$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/python   # the main checkout's venv
R=/tmp/synth; S=s3://scale-ml/genai/rl-distill/synth    # local root and S3 root: the same layout
O=$R/runs/demo; B=$R/chess/bases; D=$R/data/chess_rlb_b3full   # your outputs; the SFT bases; band B3's RL data
export CUDA_VISIBLE_DEVICES=<id of one free GPU: check nvidia-smi> WANDB_MODE=disabled   # the devbox is shared; no W&B logging

# 0 inputs from S3, only what is missing (data/chess_pretrain is 9.85 GiB in 38 objects, listed 2026-12-05)
for d in data/chess_pretrain data/chess_cot410_noinj data/chess_rlb_b{1,2,3}full \
         chess/bases/cot410noinj_{20m,50m}_5B@1875 chess/bases_pt/50m_5B_lr0.004_s0; do
  [ -d $R/$d ] || aws s3 sync --only-show-errors $S/$d/ $R/$d/
done

# 1 pretraining (size x token budget x peak lr), then its last checkpoint (step = tokens // 256,000) as an HF model dir
$PY pretrain.py --data $R/data/chess_pretrain --size 50m --tokens 1e9 --lr 4e-3 --seed 0 --chunk 64 \
  --out $O/pt_50m --wandb-project synth-demo --wandb-id pt_50m
$PY export.py --run $O/pt_50m --step 3906 --out $O/pt_50m_hf

# 2 SFT on the cot410 noinj traces from a pretrained model, at its pretraining lr; step 1875 exported is an RL base
$PY sft.py --data $R/data/chess_cot410_noinj --init $R/chess/bases_pt/50m_5B_lr0.004_s0 --size sft_50m --seed 0 --chunk 16 \
  --lr 4e-3 --dtype bfloat16 --out $O/sft_50m --wandb-project synth-demo --wandb-id sft_50m
$PY export.py --run $O/sft_50m --step 1875 --out $O/sft_50m@1875

# 3 RL (GRPO, PPO clip x token TIS): 4 updates per step of 32 prompts x 16 samples (512 rollouts per update), to 4M rollouts
$PY fastrl.py --base $B/cot410noinj_50m_5B@1875 --data $D --out $O/rl_50m --batch 128 --minibatches 4 --n 16 --micro 32 \
  --lr 5.66e-5 --seed 0 --steps 2048 --val-rollouts 4194304 \
  --val-at 4096 8192 16384 32768 65536 131072 262144 524288 1048576 2097152 --val-n 32 --save-val-ckpts \
  --warmup-updates 10 --patience 1000000 --collapse 0.5 --fast --decode-mem-gb 60 --wandb-project synth-demo --wandb-id rl_50m

# 4 evaluation: benchmark pass@k (B1-B5) of a model; every checkpoint of an SFT run; saved RL validation checkpoints
#   re-scored with 128 samples per puzzle
$PY eval.py --model $B/cot410noinj_50m_5B@1875 --data $R/data/chess_cot410_noinj --split test --n 64 --out $O/EVAL.json
$PY eval_curve.py --run $O/sft_50m --data $R/data/chess_cot410_noinj --n 16 --every 250 --out $O/sft_50m_eval
$PY rescore.py --data $D --ckpts $O/rl_50m/ckpts/r04194304 --out $O/rescore --n 128

# 5 on-policy distillation, the TIS form of --teacher (PG-k1): an RL checkpoint of the 50m into the 20m base, one sample
#   per prompt, one update per step of 128 prompts, 500 steps, validation every 25 steps
$PY fastrl.py --base $B/cot410noinj_20m_5B@1875 --teacher $O/rl_50m/ckpts/r04194304 --data $D --out $O/opd_k1 \
  --batch 128 --minibatches 1 --n 1 --micro 16 --lr 1.6e-4 --seed 0 --steps 500 --val-rollouts 3200 --val-n 32 \
  --save-val-ckpts --warmup-updates 10 --patience 1000000 --collapse 0.5 --fast --decode-mem-gb 7 \
  --wandb-project synth-demo --wandb-id opd_k1
#   its options, each a run of its own: the command above with a new --out and --wandb-id, and
#     --distill-loss rkl                                      exact reverse KL at the sampled states (ablation b3rkl)
#     --distill-loss rkl --off-policy-steps 200 --steps 1000  200 steps of forward KL on the teacher's samples, then
#                                                             reverse KL on the student's (b3hyb; also 500)
#     --distill-loss rkl --lr-decay 0.1                       a cosine from lr to 0.1 x lr at --steps (b3cos)
#     --steps 2000                                            four times as long (b3long)

# 6 forward KL on stored traces (the start-point control): sample the teacher once per prompt, train the student on
#   the traces, evaluate per band
$PY fkl_traces.py --teacher $B/cot410noinj_20m_5B@1875 --data $R/data/chess_rlb_b1full $R/data/chess_rlb_b2full $D \
  --n-train 64000 --out $O/traces
$PY fkl.py --traces $O/traces --teacher $B/cot410noinj_20m_5B@1875 --student $B/cot410noinj_50m_5B@1875 --lr 2e-3 \
  --chunk 16 --out $O/fkl_50m --wandb-project synth-demo --wandb-id fkl_50m
$PY fkl_eval.py --run $O/fkl_50m --step 1000 --data $R/data/chess_rlb_b1full $R/data/chess_rlb_b2full $D --n 128 \
  --out $O/fkl_50m_eval.json
$PY drivers/fkl_local.py train --round 2 --work $O/fkl --data $R/data    # prints the published round-2 commands
```

- **Data rebuilds.** The published datasets are on S3; a rebuild goes to a new directory, never into a published one
  (`data.py` and `corpus.py` write into `--out` without asking; `datagen/rl_band_data.py` refuses an `--out` that holds
  `meta.json`):

  ```bash
  $PY corpus.py --config configs/chess_pretrain.yaml --out $R/data/demo_pretrain --cache $R/hf/chess_pretrain --parts 1
  $PY data.py --config configs/chess_cot410_noinj.yaml --out $R/data/demo_cot410_noinj --workers 24
  $PY datagen/rl_band_data.py --base-data $R/data/chess_cot410_noinj --bands /tmp/jw_chess/rl_bands_eq --band B3 \
    --out $R/data/demo_rlb_b3
  ```

  `corpus.py` downloads the HF dataset named in the config into `--cache` (whether it needs `HF_TOKEN` was not verified
  for this README); `data.py` on a chess config reads `/tmp/jw_chess/hf` and `/tmp/jw_chess/traces/<set>`. The band
  puzzle sets (24,800 train and 300 validation puzzles per band) come from `datagen/rl_bands.py` (B1: the released
  pool) and `rl_bands_eq_cands.py` + `rl_bands_eq.py` (B2-B4, topped up from the Lichess puzzle database);
  `rl_bands.py` and `rl_bands_eq.py` exit when `<out>/train.csv` exists. The cot410 traces come from
  `datagen/cot_gen.py` (`select`, `gen` per shard, `assemble`); `gen` seeds each shard's sampler with `<seed>-<shard>`,
  and regenerated traces do not byte-match the published ones (S3 `chess/traces/cot410_*`). Since 2026-12-18 a trace's
  answer is the puzzle's full solution line (`--answers line`, the default of `gen` and `assemble`; `assemble` rewrites
  the answers of rows generated before): the released answers that `cot410` and `cot410tpp` copied (`--answers
  released` repeats them) stop after the 4th reply in the 751 + 1 puzzles with 5 or 6 solver moves, and a model trained
  on them ends its response there. `configs/chess_cot410tpp_full_noinj.yaml` is `cot410tpp` with the full answers and
  `sft.eos_loss: false` (the `<eos>` ending a trace is not an SFT target: a rollout ends at its last call).
- **Pretraining and SFT.** `pretrain.py` runs one process per GPU named in `CUDA_VISIBLE_DEVICES` and stops with an
  error when the variable is unset or empty. A relaunch of either trainer with the same `--out` resumes from `state.pt`.
- **RL.** A run validates at step 0 and at the `--val-rollouts` / `--val-at` rollout counts and writes `best.json`
  (every validation with its cumulative training TFLOPs), `best_hf/`, `ckpts/r<rollouts>/` (`--save-val-ckpts`),
  `ckpt.pt`, `metrics.jsonl` (since 2026-12-18: every row it logs to W&B, `{"step", ...}`, so the S3 mirror has the
  curves when a W&B upload fails) and `COMPLETE.json` (reason `max_steps`, `early_stop` or `collapse`). A relaunch resumes from `ckpt.pt` and
  refuses another `--batch`, `--minibatches`, `--n`, `--lr`, `--seed`, `--warmup-updates`, `--teacher`, `--distill-loss`,
  `--off-policy-steps` or `--lr-decay` (and another `--steps` when `--lr-decay` is set). `--val-rollouts` must be a
  multiple of `--batch` x `--n`. 0 is a value of its own for `--warmup-updates` (the full lr from the first update),
  `--lr` and `--patience`: it is not replaced by the config's value. `--keep-pad` (scripted rollouts: chess, whose pad
  is its `<bos>`, id 0): a sampled pad is a trained token and the row goes on, as verl treats a pad id before the first
  EOS; without it the sampler ends the row there and the pad is outside the loss, an ending nothing penalises, which RL
  runs learned to take in the middle of their thinking (2026-12-16; `model.Decoder keep_pad`, `tasks.KEPT`). A response
  with a kept pad is not well-formed. Since 2026-12-18 `--pad` names what a sampled pad does: `end`, the default
  wherever rollouts follow a script (`fastrl.pad_mode`: the base names an `env_token_id`), for RL and distillation
  alike: the pad is a trained token and ends the row, as `<eos>` does, so the response earns nothing; `keep` is
  `--keep-pad` (the reruns of 2026-12-16 and 17); `drop` is the sampler of every run before. A relaunch refuses another
  mode than its checkpoint's. Validation samples with the trainer's sampler; the offline evaluations (`eval.py`,
  `fkl_eval.py`, the SFT screens) end a row at a sampled pad too. **The chess score is strict since 2026-12-18**
  (`tasks.Chess.judge`): the solution's moves in a well-formed response (exactly one `</T>` and no `<T>`, counted as
  tokens; one complete move before every `<call_env>`; nothing after the last), with `O-O` / `O-O-O` right for a
  castling by either colour. Training, validation, checkpoint selection and every evaluation read it; `strict` is the
  same outcome under its earlier name and `lenient` is the released reward, which the runs before validated and
  selected on (their `val/score` is today's `val/lenient`). `--collapse F` ends a run after 3 validations in a
  row below F x the first validation of the current record: the step-0 score, or, after the record restarted, the
  validation at the restart. With `rl.restart_best_on_val_n_change` (the band data sets it) a resume with another
  `--val-n` tracks its best afresh: `best.json` keeps the old record under `previous` and the old `best_hf/` moves to
  `best_hf_val<old val_n>/`. The chess configs have no `rl.micro`: pass `--micro`. `--gpus K` is data parallel with the
  same update.
- **`--fast`** = `--decode-rows --decode-kernel --sort-rows --fast-ops`: the same sampling distribution and the same
  update up to float rounding, 1.8x to 3.4x per step on an H100 (tables: log entry 2026-11-25, "chess RL speed"). The
  plan families from the 100m 1B grid of 2026-11-25 on pass it; `ext_plans` continues earlier runs without it.
- **Distillation, the TIS form.** `--teacher DIR` replaces the reward: each sampled token's advantage is
  clip(log pi_teacher - log pi_rollout, -5, 5) (PG-k1), and the loss is the RL loss, the PPO clip loss times the
  detached token TIS weight min(pi_old / pi_rollout, `rl.tis_cap`). Options: `--distill-loss k1` (default) | `rkl`
  (the exact full-vocabulary reverse KL at the sampled states; no clip, no TIS weight) | `fkl` (the exact forward KL);
  `--off-policy-steps N` (steps 1..N sample from the teacher and minimise the forward KL, later steps sample from the
  student and use `--distill-loss`; the two-phase runs were `--off-policy-steps N --distill-loss rkl`, and there is no
  separate "hybrid" loss value); `--lr-decay F` (needs `--warmup-updates` of at least 1: after the warmup a cosine to
  F x lr at `--steps`). `--distill-loss rkl | fkl` and `--off-policy-steps` need `--teacher`. As of 2026-12-05 no run
  used `--distill-loss fkl` without off-policy steps, or `--lr-decay` with `--off-policy-steps`; the second has no
  test. The fifth ablation, `b3lr`, is `--distill-loss rkl` at 2, 4, 8 and 15 times the recipe's `--lr` (the snapshot of
  2026-12-05 03:54 UTC; the owner later added 16 times, and the k1 loss at 4, 8 and 16 times, which
  `drivers/opd_waves.py` does not have).
- **Forward KL on traces.** `drivers/fkl_local.py <fetch|traces|train|eval|export> [--round 1|2] --work WORK --data DATA`
  prints the exact commands of the runs behind `chess/bases/fkl20m_{50m,100m,200m}_5B` (64,000 and 320,000 traces, the
  lr sweep, the exports) and runs them only with `--run`. `fkl_traces.py` refuses an `--n-train` below the number of
  `--data` dirs.
- **Pages.** Every page builder takes the page's inputs as arguments and has no default cache; `--help` describes them:

  ```
  reports/rls_report.py             --cache DIR --html FILE [--note TEXT] [--findings FILE]
  reports/ladder_report.py <band>   --runs LEDGER --cache DIR --html FILE [--compare PAGE] [--supervisors DIR] [--no-sync]
  reports/ladder_report.py <band>   --rnd --runs LEDGER [--matched LEDGER] [--rerun LEDGER ...] ...   # --rerun: the ledgers of rnd_ladder.py --rerun; each rerun
                                    # takes its first run's place on the page (one run per cell, marked R), and among --matched's own-base runs
  reports/ladder_report.py <band>   --t5 --runs LEDGER [--matched LEDGER] --cache DIR --html FILE [--supervisors DIR] [--no-sync]   # the 500-token ladders (t5_ladder.py's ledger); --matched: the start-matched ladder's page (t5_ladder.py --matched's ledger; --runs gives the 10m's runs and the own-base frontiers)
  reports/opd_report.py <band>      [--teachers FILE] [--continued LEDGER] --cache DIR --html FILE [--no-sync]
  reports/opd_report.py <band>      --rnd --ladder LEDGER [--matched] [--rerun LEDGER ...] --cache DIR --html FILE [--no-sync]   # --rerun: each rerun in its
                                    # first run's place: the frontiers, the picks and the redo's pairs (rnd_opd.py --rerun); not the pairs of a first run that was run again
  reports/opd_report.py <band>      --t5 [--matched] --ladder LEDGER --cache DIR --html FILE [--no-sync]   # the 500-token comparison (t5_ladder.py's ledger, rnd_opd.py --t5's runs); its page holds the table inside each student's own RL compute (within 1.0x, 1.1x, 1.2x of the most its RL runs spent); --matched: the start-matched comparison (t5_ladder.py --matched's ledger, rnd_opd.py --t5 --matched's runs)
  reports/matched_report.py         --runs LEDGER [--teachers FILE] --same-teachers FILE --cache DIR --html FILE [--no-sync]
  reports/ablation_report.py        --same-teachers FILE --cache DIR --html FILE [--no-sync]
  reports/ev_sweep_report.py        --state FILE --cache DIR --html FILE [--no-sync]
  reports/fkl_report.py             --runs --evals --bases --traces --out
  reports/chess_pretrain_report.py  --cache DIR --html FILE [--note TEXT] [--findings FILE]
  reports/rlb_report.py             --cache DIR --html FILE [--note TEXT] [--findings FILE]
  reports/cot410_results.py         --cache DIR
  ```

  `<band>` is `b1`, `b2`, `b3` or `b4`; the ledgers are the files under `ledgers/`. `--cache` is a local mirror of S3
  `runs/` that the build syncs first (not with `--no-sync`). `rls_report.py` and `rlb_report.py` sync theirs with
  `--delete`: give each a cache of its own. `report.py` (maze / sudoku) still defaults to
  `--cache /tmp/synth/report_cache` and also syncs with `--delete`.
- **Hub upload.** `hf_upload.py stage --report <the pretraining page> [--out DIR]` builds one repo dir per model;
  `hf_upload.py upload [--owner NAME] [--public]` pushes them. The default `--owner` is the account that published
  the suite: pass your own. `upload` exits before any Hub call when a repo dir has no `README.md`.
- **Benchmarks.** `bench/bench_attend.py` and `bench/bench_ops.py` start measuring on the first visible GPU with no
  arguments: set `CUDA_VISIBLE_DEVICES` first. The others have required arguments and stop without them (`--help`
  lists them).
- **Maze / sudoku** use the same scripts (`data.py`, `sft.py --size 2XS`, `tune.py`, `fastrl.py --base <sft
  run>/tune/p3`, `report.py`; each module's docstring has its command), and `plan.py sft|rl` writes their plans.

## Running on ScaleTrain

plan JSON -> `launch_synth_st.sh` -> supervisor -> pod: `run_synth_st.sh` -> `pack.py`.

```bash
# 1 a plan: the generic builder, or a chess builder (they take an output dir, which must exist)
P=$O/plans; mkdir -p $P
$PY plan.py sft --configs maze33 --sizes 2XS XS S --seeds 0 1 2 --out $P/demo-sft-maze33.json
$PY plans/rl_scale_plan.py $P                         # rls2-, rls100m-, rls50m-, rls20r-<pod>.json
$PY plans/opd_plan.py $P                              # opd-<pod>.json, one run per one-GPU pod
$PY plans/opd_plan.py $P node                         # opd-node.json, every run on one 8-GPU pod
$PY plans/rl_band_plan.py $P                          # rlb-<size>-<band>.json
$PY plans/sft_plan_cot410.py $P 50m_5B_lr0.004_s0     # cot410-50m-5B.json: one plan per pretraining run named
# 2 one supervised pod for a plan, under a new TAG of your own
CODE_REF=<commit sha> TAG=demo-sft-maze33 GPUS=4 PLAN=$P/demo-sft-maze33.json bash launch_synth_st.sh
```

- **Plans.** A plan is `{"data": [<dataset names>], "jobs": [{"run", "done", "inputs", "share", "gpus", "cmds"}]}`: per
  job the run dir, its done marker, the S3 dirs to restore first, its fraction of a GPU, its number of GPUs and its
  commands. `plan.py` and `plans/chess_rl_plan.py` (`--pod chess-rl1|chess-rl2 --out FILE`) list S3 and leave out the
  jobs whose done marker exists. The other families of `plans/rl_scale_plan.py` (the 5B ladder, the band ladders, the
  sweep) are functions: the drivers call them, or call them from Python. `rl_scale_plan.py`, `opd_plan.py`,
  `rl_band_plan.py`, `sft_plan_cot410.py`, `pt_iso_plan.py` and `pt_tpp_plan.py` print their docstring and exit non-zero without an output dir.
- **`launch_synth_st.sh`** uploads the plan as `<S3>/plans/<TAG>.json` and starts a supervisor (tmux session
  `rl-<TAG>`, state in the main checkout's `.scale_train_supervisors/<TAG>-<UTC date>/`) that relaunches the pod after
  preemption or failure until `<S3>/pods/<TAG>.COMPLETE` exists. Env: `CODE_REF`, `TAG`, `GPUS`, `PLAN` (required),
  `ALLOW_BORROWING` (default `true`), `DEADLINE_HOURS` (48), `ST_IMAGE`, `S3`, `PRIORITY` (high on borrowed capacity,
  normal on dedicated), `ADOPT_JOB_ID` (this TAG's job that is already submitted: the supervisor takes it over;
  `drivers/pods.launch` never passes it on).
  - **An existing TAG replaces a live supervisor.** The script kills the tmux session `rl-<TAG>` and starts a new one
    while the old job runs on, so two pods then write the same run dirs. Before launching, check `tmux ls` and
    `ls <main checkout>/.scale_train_supervisors/ | grep <TAG>`, and use a TAG that has neither.
  - It has no `--help` and no dry run: any arguments are ignored and it launches as soon as the four variables are set.
  - It refuses a TAG whose COMPLETE marker exists; an AWS error on that check is read as "no marker".
  - Stop a pod: `touch <state>/STOP`, then `tmux kill-session -t "=rl-<TAG>"` (the `=` and the quotes matter), then
    `scale-train cancel job <job id>` from the main checkout (the id is the last `job_id=` in the state dir's logs;
    `drivers/pods.py` does these three steps in `cancel`).
- **On the pod** `run_synth_st.sh` runs `pack.py`: per job, skip if the done marker is on S3 (an exact key match; an AWS
  error is retried and then raised, never read as "not done"), restore the run dir and inputs, pack jobs onto GPUs by
  share with `CUDA_VISIBLE_DEVICES` set, mirror run dirs to S3 every 300 s. A relaunched pod resumes from S3.
  `run_synth_st.sh` is for pods only: on the devbox it would start an MPS daemon, run the plan against the study's S3
  root and write the TAG's COMPLETE marker.
- **`pack.py` by hand** (`$PY pack.py --plan plan.json --gpus 1 --gpu-ids 0 --root /tmp/synth --s3 <S3 root>`) has no dry
  run: it restores data, inputs and run dirs from `--s3` and always mirrors the run dirs back to `--s3`. Give it a
  scratch prefix (`s3://scale-ml/genai/rl-distill/synth_test/<id>`, with the plan's data and inputs copied under it or
  already under `--root`) and never the plan of a live TAG.
- **How pods get code.** The supervisor passes `CODE_REF` as given to the main checkout's
  `rl-distill-scripts/scale_train/launch_st_with_code.sh` at every launch and relaunch. That script resolves it with
  `git rev-parse --short=8` in the main checkout's repository (all worktrees share it), and the pod downloads
  `s3://scale-ml/genai/rl-distill/code/rl-distill-code-<sha8>.tar.gz`; when the tarball is not on S3 the script uploads
  `git archive <sha8>` first. So:
  - `CODE_REF` is a commit of this branch's line (the tarball must hold `rl-distill-scripts/synth/`), committed
    (uncommitted changes are not shipped), and given as a SHA: a branch name would be resolved again at each relaunch.
  - A commit that a live supervisor names must stay resolvable in the local repository, also after a squashed push or
    a deleted branch: keep a branch or an `archive/*` tag on it. Tags of this line present on 2026-12-05 (whether they
    are on the remote was not verified; `archive/main-20261204`, `92b26078`, is the math line's): `archive/jiahaoz-20261204` (`5948948f`), `archive/jiahaoz-opd-20261204` (`b2897e13`),
    `archive/jiahaoz-opd-rkl-20261204` (`86e2d561`), `archive/jiahaoz-fkl-20261204` (`877556be`),
    `archive/jiahaoz-sc-20261204` (`b3d9b92d`), `archive/jiahaoz-history` (`502a9a20`),
    `archive/jiahaoz-history-20261112` (`11a09b87`), `archive/fastrl-opt-wip` (`d54c7758`).
  - The code refs that the pods of the experiments in `ledgers/README.md` ran (`65f758d8`, `7b7e8dac`, `33d025d9`,
    `04dff113`, `b2897e13`, `625bbc50`, `5252d9b3`, `86e2d561`) are all ancestors of this branch's merge commit
    `e798dcca`, and each had its tarball on S3 on 2026-12-05.
  - The plan is built by the checkout you launch from and run by `CODE_REF`: they must agree on script names, flags
    and gate test names. `fastrl.py` has `--teacher` from `2297c88e`, `--distill-loss` from `625bbc50`,
    `--off-policy-steps` with its present meaning from `5252d9b3` (`c4784ff5` had an earlier form) and `--lr-decay`
    from `86e2d561`.
- **Continue a finished run:** move its `COMPLETE.json` aside on S3, then launch the same run dir with more `--steps`.
- **Tests on a pod.** `tests/run.py` is for pods: with no arguments it runs everything in `tests/` on the visible GPUs,
  and it pip-installs pytest where the environment lacks it. Most plan jobs run a gate first: `tests/run.py -q -x
  test_fastrl.py -k "<test names>"` (`rl_scale_plan.GATE`, `GATE_WU`; `opd_plan.GATE_OPD`).

## Drivers

`drivers/` turn plans into many supervised pods: ladders packed by memory, distillation waves, pods queued on both
capacity pools and raced. **All of them act only with `--launch`**: without it each prints what it would do, submits
and cancels nothing and writes nothing (exceptions: `opd_waves.py --sync`, and `rnd_opd.py` unless `--no-sync`, refresh
the local mirror under `--cache` from S3). (`fkl_local.py`, which starts no pod, prints its commands and runs them only
with `--run`; `pick_teachers.py` only reads, and writes a file only with `--out`.) Importing a driver does nothing.

```
drivers/pack_ladder.py <b2|b3|b4> --state-dir DIR --code-ref SHA [--fkl] [--launch]
drivers/rnd_ladder.py  --state-dir DIR --code-ref SHA [--bands b1 b2] [--solo [--matched] [--prompts P ... [--sizes S ...] | --rerun FILE] [--tag T]] [--cap 32] [--also LEDGER.jsonl] [--launch]
drivers/rnd_opd.py     --state-dir DIR --code-ref SHA --ladder DIR/rnd_ladder.json --cache CACHE [--bands b1 b2] [--batches P ...] [--cap 32] [--dedicated N] [--also LEDGER.jsonl] [--no-sync] [--launch]
                       [--matched] [--rerun LEDGER ... [--earlier DIR/rnd_opd.json ...]]   # --rerun: the picks the keep-pad reruns changed, distilled again (fastrl --keep-pad)
                       [--t5 [--matched]]   # the 500-token ladders' distillations (t5_ladder.py's ledger); with --matched the start-matched ones (opd_t5m<band>_...)
drivers/t5_ladder.py   --state-dir DIR --code-ref SHA [--bands b1 b2 b3] [--matched] [--cap 120] [--also LEDGER.jsonl] [--launch]   # the 500-token ladders; --matched: the 20m, 50m and 100m from the 10m's forward-KL students (<size>_t5m_<BAND>_...)
drivers/t5_double.py   --state-dir DIR --ladder LEDGER --cache DIR [--cap 180] [--also LEDGER.jsonl] [--launch]   # a t5_ladder.py ledger's three largest batch sizes per size resumed in place to twice their rollouts (COMPLETE.json moved aside to COMPLETE_<old budget>.json); pods chess-<word>x2-<band>-p<k>
drivers/split_pods.py  --state-dir DIR --code-ref SHA --prefix P [--stem S] [--deadline-hours H] [--launch] plan.json ...
drivers/opd_waves.py   <kind> --state-dir DIR --code-ref SHA --runs LEDGER --cache CACHE [--sync] [--init] [--launch]
drivers/ev_sweep.py    --state-dir DIR --code-ref SHA [--init] [--launch]
drivers/racer.py       --state-dir DIR [--prefix P --pairs N] [--launch]
drivers/pick_teachers.py <size> --runs LEDGER --rls DIR [--out FILE]
drivers/fkl_local.py   <fetch|traces|train|eval|export> [--round 1|2] --work WORK --data DATA [--s3 ROOT] [--gpus ...] [--run]
```

- `<kind>` of `opd_waves.py`: `b2`, `b3`, `b4` (a band's ladder into the smaller sizes), `b3fkl` (the start-matched
  ladder), `b3same` (the same-size control), and the ablations `b3long`, `b3rkl`, `b3hyb`, `b3cos`, `b3lr`, which take
  neither `--runs` nor `--cache`.
- `--state-dir` holds the driver's ledger, plans and logs. It is a required argument and must exist: there is no
  default next to the script. `--code-ref` is the commit the pods run (see "How pods get code").
- The launcher and the plan builders are those of the checkout the driver file is in (`drivers/paths.py`).
- The drivers do not launch a TAG whose supervisor is up (`pods.launch` returns `rl-<tag> is up: not launched again`);
  `launch_synth_st.sh` run by hand still replaces it. `pack_ladder.py`, `split_pods.py` and `opd_waves.py` also stop,
  before they write or copy anything, when a TAG they would launch has a supervisor state dir (`pods.known`: it was
  launched before, running or cancelled), as `ev_sweep.py` does for its later tags.
- With `--launch`, `ev_sweep.py` also moves `COMPLETE.json` objects aside on S3 and `opd_waves.py b3long` copies run
  dirs on S3; both do it with the `ml-worker` profile (the instance role cannot write under the S3 root).
- **Never give a driver the state dir, the ledger or a TAG prefix of a live experiment.** The ledger is the only
  record of what was launched: a call with `--init` in a new state dir treats every run as new. The checks above
  protect only the tags a call would launch itself (a new ledger numbers its waves from 0, so its tags are new and its
  pods run copies of the runs), and the launcher only the tags whose COMPLETE marker exists.
- Tests: `tests/test_drivers_rl.py` and `tests/test_drivers_opd.py` run every driver against a fake launcher, tmux,
  kubectl and S3.

### Which copies the live loops run

The published launches were made, and the loops still alive are run, by earlier copies of these scripts kept outside
git under `figs/` on the devbox. No loop runs a file in `drivers/`. As seen in the process list on 2026-12-05 04:30 UTC
(the three `figs/sweep2` loops have since ended: the sweep completed and wrote `figs/sweep2/DONE` at 19:30 UTC; at 20:30
UTC only `figs/fkl_b3/autorun.sh` and the other session's page loop were running):

| Loop (outside git) | Each pass runs | Uses the worktree | Version in git |
|---|---|---|---|
| `figs/fkl_b3/autorun.sh`, every 30 min | `figs/fkl_b3/fkl_wave.py --launch`, then `figs/fkl_b3/build_page.py` | `rl-distill-opd` (launcher) | `drivers/opd_waves.py b3fkl`, `reports/matched_report.py` |
| `figs/sweep2/run_driver.sh`, every 10 min | `figs/sweep2/sweep_driver.py` | `rl-distill-jiahaoz` (launcher, `plans/rl_scale_plan.py`) | `drivers/ev_sweep.py` |
| `figs/sweep2/racer.py`, one long process | itself | none | `drivers/racer.py` without `--prefix` |
| `figs/sweep2/autobuild_sweep.sh`, every 15 min | `figs/sweep2/build_sweep.py` | `rl-distill-jiahaoz` (`plans/rl_scale_plan.py`) | `reports/ev_sweep_report.py` |
| a page loop of another session | `reports/rls_report.py --html FILE --cache /tmp/synth/rls_cache` | `rl-distill-jiahaoz` (it runs that worktree's file) | `reports/rls_report.py` |

So while these loops run, do not move or rename `launch_synth_st.sh`, `plans/rl_scale_plan.py` (or the names it
exports) or `reports/rls_report.py` in the `rl-distill-jiahaoz` and `rl-distill-opd` worktrees, and do not change their
CLIs there; make such edits in a separate worktree.

### How the drivers differ from the `figs/` originals

The differences below are deliberate. What each published launch ran is in `ledgers/README.md`.

All drivers:

- They act only with `--launch`. Of the originals, `figs/sweep2/sweep_driver.py`, `figs/sweep2/racer.py`,
  `figs/opd_b2/race_pairs.py`, `figs/bands/split_pods.py` and `figs/fkl_b3/split_rl.py` always act; the wave scripts'
  dry run still synced the mirror with the `ml-worker` profile and rewrote `teachers.json`; the pack scripts' dry run
  wrote the plan files.
- `--state-dir` and `--code-ref` are required arguments. The originals keep their state next to the script under
  absolute paths and have the code ref as a constant.
- The launcher and the plan builders come from the driver's own checkout. The originals name the `rl-distill-jiahaoz`
  or `rl-distill-opd` worktree by absolute path.
- A TAG whose supervisor (tmux `rl-<TAG>`) is up is not launched again. The originals call the launcher, which
  replaces it.
- `pack_ladder.py`, `split_pods.py` and `opd_waves.py` exit before any write, S3 copy or launch when a TAG of the
  call has a supervisor state dir (the launcher would also clear the `STOP` file of a cancelled copy). The originals
  do not look at the supervisors' state dirs.
- The launcher's exit status is honoured: `pack_ladder.py`, `split_pods.py` and `opd_waves.py` name the tags it did
  not accept and exit non-zero. The originals piped its output through `tail -1` and ignored the status.
- A supervisor state dir is matched as `<TAG>-` plus 8 digits (the originals: `<TAG>-2026*`); the user in pod names
  comes from `$USER` (the originals: a literal); kubectl and S3 reads use the environment of the call without
  `AWS_PROFILE`; ledgers, plans and state files are written whole (`files.write_json`: tmp file, then rename).

`ev_sweep.py` against `figs/sweep2/sweep_driver.py` (live):

- `--init` starts a sweep. A missing `driver_state.json` without `--init`, or an existing one with it, ends the call
  with a message (the original: `FileNotFoundError` on a missing file).
- Without `--launch` a pass runs no command, writes nothing and does not refresh the pods' states.
- The cache is `<state dir>/cache` (the original: `/tmp/synth/sweep2_cache`).
- A pass, dry or not, exits before any sync, S3 move, launch or state write when a tag `chess-swp<k>` with k at or
  beyond the state's `n` has a supervisor state dir.
- A copy with no supervisor up and no job id 2 minutes after its submission is marked `failed`, and its runs go back
  to the queue unless its twin is active. In the original a launch that left no supervisor state dir makes
  `pod_status` raise `IndexError`, and the pass dies.
- kubectl is read once per pass and tmux only for the pods that are not Running (the original: both for every pod).
  New pod records have no `flips` key.
- Not fixed in either: a pass that dies between moving a seed-1 `COMPLETE.json` aside and writing the state leaves
  that run without its continuation queued.

`racer.py` against `figs/sweep2/racer.py` (live) and `figs/opd_b2/race_pairs.py`:

- Without `--launch` it prints each pair's decision as it stands and exits.
- A copy has started when its pod is Running or its supervisor's last status is `IN_PROGRESS` or
  `COMPLETED_RECEIPTS`. In the originals any `IN_PROGRESS` line ever logged also counts, so a copy that ran, was
  preempted and is queued again counts as started there and not here.
- Sweep mode (no `--prefix`): a loser that is still being submitted (a state dir but no job id) or has no state dir is
  waited for (the original raised `TypeError` in the cancel, logged it and skipped the rest of that poll's pairs); a
  state dir without `driver_state.json` is refused; the cancel log names the winner when both copies started.
- Pair mode (`--prefix P --pairs N`; the original took `P N` as positional arguments): the log is
  `<state dir>/race_<prefix>.log` (the original: in `figs/opd_b2/`); a copy that was never launched loses without a
  cancel; a pair neither copy of which was launched is left out (the original waited for it for ever); a pair with a
  `STOP` file in a copy's state dir is left out, so a watcher started again for a prefix cancels nothing of the pairs
  already decided (the original decided them again and cancelled the same loser again).

`opd_waves.py` against `figs/fkl_b3/fkl_wave.py` (live), `figs/bands/band_wave.py`, `figs/opd_b2/b2_wave.py`,
`figs/fkl_b3/samesize_wave.py` and `figs/fkl_b3/ablation_wave.py`:

- One script with the kind as its first argument; `--runs` and `--cache` are arguments (the originals: constants).
- Without `--launch` no command is run and nothing is written; `--sync` refreshes the mirror first.
- A missing ledger is an exit; `--init` starts one and refuses an existing one. The originals read a missing ledger as
  an empty one and would launch every run again.
- It exits when the ledger holds another kind's runs, when `--runs` is not the ledger of the kind's ladder, and when
  the next wave's plan files exist without a ledger entry (an interrupted launch).
- All plans of a wave are written before the first launch, as `<state dir>/plans/<pod prefix>p<k>.json`. The ledger
  records only the groups with an accepted copy; when none was accepted the plans are removed and nothing is recorded.
  The originals recorded the whole wave. Wave records gain a `code` field.
- Every kind uses `fkl_wave.py`'s rule for when a teacher pick is final, with the planned runs taken from the ladder's
  ledger. `b2_wave.py`, and `band_wave.py` before 2026-12-02 15:19 UTC, took them from the files in the mirror. For
  the 4,096-rollout pick a complete ladder run counts as past 8,192.
- `b3same` picks its teachers from the B3 ladder's ledger and the mirror and writes `teachers_same.json`
  (`samesize_wave.py` read the stored `figs/opd_b3/teachers.json`).
- The ablations are one kind per call, each with its own `--code-ref` (`ablation_wave.py` launched every variant in
  one call, with a code constant per variant).
- The mirror is `<cache>/chess_rlb_<band>full/rls`, synced with the instance role (the originals:
  `/tmp/synth/rls_cache_<band>` with `ml-worker`); only the S3 copy for `b3long` uses `ml-worker`.
- The watcher it starts is `drivers/racer.py --prefix ... --launch` under the current interpreter, with its output in
  `<state dir>/race_<pod prefix>.out`.

`pack_ladder.py` against `figs/bands/pack_band.py` and `figs/fkl_b3/pack_fkl.py`:

- Without `--launch` nothing is written (the originals wrote the plan files on every call).
- `--launch` refuses when the ledger exists (the originals overwrote it and launched again).
- `--fkl` accepts any band; the ledger's `code` is `--code-ref`; `--fkl` ledger rows gain `plan` and `deadline`.

`split_pods.py` against `figs/bands/split_pods.py` and `figs/fkl_b3/split_rl.py`:

- `--launch` is required to launch (the originals always launched).
- `--prefix`, `--stem` and `--deadline-hours` are arguments: the defaults reproduce `figs/bands/split_pods.py`, and
  `--stem split --deadline-hours 120` reproduces `figs/fkl_b3/split_rl.py`.
- It refuses when `<state dir>/plans/<stem>-p0.json` exists.
- When the launcher accepted no tag it removes the group plans and starts no watcher (the originals: not handled; they
  ignored the launcher's status).

`pick_teachers.py` against `figs/opd/pick_teachers.py`:

- CLI `<size> --runs LEDGER --rls DIR [--out FILE]` (the original: `<size> out.json`, with the mirror as a constant).
- The planned runs come from the ledger, not from the files in the mirror; a run's last validation counts only once
  the run is complete; `--out` refuses while a pick is not final.

`fkl_local.py` has no `figs/` original: the forward-KL runs were started by shell scripts in `/tmp/jw_fkl`
(`ledgers/README.md` says where they differ from its commands). `export` is skipped when `<out>/fkl.json` exists, and
`eval` exits with a message when no round-2 run has finished.

## Published chess experiments: scripts, ledgers, log entries

Entries are in `../PROGRESS_LOG.md` under the date given; ledgers are under `ledgers/`, pages under `reports/`.

| Experiment | Plans, drivers | Ledger | Page | Log entry |
|---|---|---|---|---|
| Port of pre2post-chess, parity with their code | `tasks.py`, `theirs.py`, `tests/test_chess.py` | none | none | 2026-11-18 |
| SFT on all 180 trace shards; first RL grids (stopped) | `configs/chess_big.yaml`, `plans/chess_rl_plan.py` | none | none (its page builder was removed) | 2026-11-19 |
| Bases: pretraining suite, cot410 traces and SFT | `plan.py pretrain`, `datagen/cot_gen.py`, `plans/sft_plan_cot410.py` | none | `chess_pretrain_report.py`, `cot410_results.py` | 2026-11-20, 11-22, 11-23 |
| RL lr sweep on B1 / B4 from the 1B bases | `datagen/rl_bands.py`, `plans/rl_band_plan.py` | none | `rlb_report.py` | 2026-11-22 |
| Models on the Hugging Face Hub | `hf_upload.py` | none | none | 2026-11-23 |
| Batch size x learning rate grids on B1: 20m, 50m, 100m, 200m (1B) and 20m (5B), second seeds, continuations to 8M | `rl_scale_plan.py`: `plans`, `redo_plans`, `cont_plans`, `mid_plans`, `wide_plans`, `big_plans`, `big_extra_plans`, `b5_plans`, `lv_plans`, `giant_a_plans`, `giant_b_plans`, `ext_plans` | none (plans on S3) | `rls_report.py` | 2026-11-23 to 11-28 (one per grid; fits and budgets 11-28) |
| `--fast`; re-scored validation checkpoints | `fastrl.py --fast`, `bench/bench_step.py`; `rescore.py` | none | none | 2026-11-25 ("chess RL speed"; "rescore.py") |
| Distillation code (`--teacher` and its options) | `fastrl.py`, `plans/opd_plan.py` | none | none | 2026-11-27 |
| 5B ladder on B1 (50m, 100m, 200m) | `five_a_plans`, `five_b_plans` | `fiveb/runs.json` | `ladder_report.py b1` | 2026-11-30 |
| Band data B1-B4 | `datagen/rl_bands*.py`, `rl_band_data.py` | none | none | 2026-12-01 |
| Band ladders B2, B3, B4 (4 sizes) | `band_plans`; `drivers/pack_ladder.py` (B3, B4) | `bands/runs_b{2,3,4}.json` | `ladder_report.py b2\|b3\|b4` | 2026-12-01 (B2), 12-02 (B3; B4 stopped) |
| On-policy distillation, B1 | `plans/opd_plan.py`, `drivers/pick_teachers.py` | `opd/teachers_200m.json`, `opd/node/c500/runs.json` | `opd_report.py b1` | 2026-11-30 |
| On-policy distillation waves, B2, B3, B4 | `drivers/opd_waves.py b2\|b3\|b4`, `split_pods.py`, `racer.py` | `opd_b{2,3,4}/launched.json`, `opd_b{2,3}/teachers.json` | `opd_report.py b2\|b3\|b4` | 2026-12-02 (three entries) |
| Forward-KL start-point control (20m into 50m, 100m, 200m) | `fkl_traces.py`, `fkl.py`, `fkl_eval.py`, `drivers/fkl_local.py` | none (devbox GPUs) | `fkl_report.py` | 2026-12-02 |
| B3 start-matched ladder and its distillation | `pack_ladder.py b3 --fkl`, `opd_waves.py b3fkl` | `fkl_b3/{runs,launched,teachers}.json` | `matched_report.py` | 2026-12-02 |
| B3 same-size control | `opd_waves.py b3same` | `fkl_b3/launched_same.json` | `matched_report.py` | 2026-12-03 |
| Under-training ablations (longer, reverse KL, off-policy then on-policy, lr decay, higher lr) | `opd_waves.py b3long\|b3rkl\|b3hyb\|b3cos\|b3lr` | `fkl_b3/launched_ablation.json` | `ablation_report.py` | 2026-12-04 |
| Even-validation sweep (20m, 50m 5B on B1) | `rl_scale_plan.ev_jobs`, `drivers/ev_sweep.py`, `racer.py` | `sweep2/runs.json`, `sweep2/driver_state_*.json` | `ev_sweep_report.py` | 2026-12-03 |

## Branches: what is and is not here

- **This branch is the chess trunk.** It is `jiahaoz` (tip `5948948f`) with `jiahaoz-opd-rkl` (`86e2d561`, which
  contains `jiahaoz-opd`, `b2897e13`) and `jiahaoz-fkl` (`877556be`) merged in; the merge commit is `e798dcca`
  (2026-12-04 22:31 UTC), and the code cleanup of 2026-12-04 is on top of it (log entry "2026-12-04 — synth: branches
  consolidated, code cleanup"). `jiahaoz` forked from `main` at `53dd501c` (2026-10-27 UTC); `main` (the Qwen3 /
  Gemma 4 math line) and this branch are two lines and are not merged.
- **Every chess distillation run used the TIS form of `--teacher`**, the one in this `fastrl.py` and described under
  Common jobs. It is the only form ever committed (from `2297c88e` on): the pods ran `b2897e13` and later (`625bbc50`,
  `5252d9b3`, `86e2d561`; one cancelled wave ran `c4784ff5`), and the first two B1 pods ran `33d025d9` and `04dff113`,
  whose `fastrl.py` is `b2897e13`'s. The ablation waves used its options `--distill-loss rkl`, `--off-policy-steps`
  and `--lr-decay`; the reverse-KL and forward-KL losses have no clip and no TIS weight.
- **The IcePop form of `--teacher` is not on this branch.** It was drafted on 2026-12-03 as uncommitted edits on top
  of `b2897e13` (advantage clip(log pi_teacher - log pi_old, -5, 5); token weight pi_old / pi_rollout inside [0.5, 2]
  and 0 outside, in place of the TIS weight) and was never run on a pod. Whether to commit it is a pending user
  decision (log entry 2026-11-27).
- **`jiahaoz-sc` is not merged.** Score centering and the no-std advantage (`--score-centering`, `--no-std`) were a
  negative result; the code is on branch `jiahaoz-sc`, tag `archive/jiahaoz-sc-20261204` (`b3d9b92d`; log entry
  2026-11-29).
- The continuous-refill sampler is not on this branch: it was slower than the chunked sampler (log entry 2026-11-24).
- `../maze/` is the earlier text-maze study (log entries 2026-10-27 to 11-13); nothing in `synth/` imports it.

## Conventions

- **Sizes and bases.** `<size>_<1B|5B>` is a model size and its pretraining tokens. RL bases are
  `chess/bases/cot410noinj_<size>_<1B|5B>@1875` (SFT step 1875); `chess/bases/fkl20m_<size>_5B` are the forward-KL
  students; `chess/bases_pt/<size>_<tokens>_lr<lr>_s0` are the pretrained models.
- **Batch.** Every scaling run uses group size 16 and 4 updates per step. `b<prompts>x4` in a run name is the prompts
  per update; the pages' batch size B is 16 x prompts rollouts per update; a step samples 64 x prompts rollouts.
- **Run names.** RL: `<size>_<1B|5B>_noinj_b<prompts>x4_n16_lr<lr>` plus a suffix: `_wu10` (10-update warmup instead of
  20 warmup steps), `_early` (reruns for the 8,192 and 16,384 validations), `_fast` (the 100m 1B grid on `--fast`),
  `_lv` (log-spaced validations, 32 samples per puzzle, every validation's weights kept). Band ladders:
  `<size>_5B_<B2|B3|B4>_<cell>_lv`; forward-KL students' ladder: `<size>_fkl_B3_<cell>_lv`; sweep:
  `<size>_5B_B1_<cell>_s<seed>_ev`. Distillation: `opd_<teacher>_<cell>_r<rollouts>_to_<student>_mb<prompts>` (bands:
  `opd_<b2|b3|b4|b3fkl>_...`); the ablations add `_s2000`, `_rkl`, `_rkl_cos`, `_rkl_lr<M>x`, `_off<N>`.
- **Budgets** (rollouts; the band ladders', `rl_scale_plan.BAND_BUDGET`): 20m 2^23 (8M), 50m 2^22 (4M), 100m 2^21 (2M),
  200m 2^20 (1M); a batch of `prompts` per update stops at 2^18 x prompts if that is less. The earlier B1 families ran
  to at most 2^21 (the builder's docstring gives each one's); some runs were continued beyond (log 2026-11-28, 11-30).
- **S3** (under the root): `data/<name>/`; `runs/<data>/rls/<run>/` (RL) and `runs/<data>/opd/<run>/` (distillation),
  `<data>` = `chess_rlb_b<1-4>full`; `runs/chess_pretrain/pretrain/`, `runs/chess_cot410_noinj/{sft,sft_eval}/`;
  `chess/bases/`, `chess/bases_pt/`, `chess/traces/`; `fkl/traces_20m_b1b2b3_{64k,320k}/`; `plans/<TAG>.json`,
  `pods/<TAG>.COMPLETE`. Pods cannot delete S3 objects.
- **W&B** (entity `rl-distill`): RL in `synth-chess-rls`, id `rls-<run>` (`rls-<run>-r2` for the runs restarted from
  scratch: `rl_scale_plan.RENAMED`, `drivers/ev_sweep.py` `RESTARTED`); distillation in `synth-chess-opd`, id = run
  name; forward KL on traces in `synth-chess-fkl`.

## Tests

```bash
cd rl-distill-scripts/synth; export PYTHONPATH=/tmp/jw_chess/pylib
PY=$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/python   # the main checkout's venv
# CPU: every GPU test is skipped, real S3 is not touched
env -u SYNTH_TEST_S3 -u AWS_PROFILE CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  $PY -m pytest -p no:cacheprovider --basetemp=/dev/shm/synth_tests -q tests
# GPU: with the one- and two-GPU tests, on two free GPUs (the devbox is shared: check nvidia-smi; 1,4 is an example)
CUDA_VISIBLE_DEVICES=1,4 NCCL_P2P_DISABLE=1 $PY -m pytest -q tests
# real S3 as well (writes and deletes a scratch prefix)
SYNTH_TEST_S3=1 AWS_PROFILE=ml-worker $PY -m pytest -q tests/test_pack.py tests/test_report.py
```

- **CPU result:** `392 passed, 92 skipped in 231.60s (0:03:51)` on the devbox, 2026-12-05 20:32 to 20:36 UTC, with the
  CPU command above. It covers the tasks, fastrl's bookkeeping, the evaluation scripts and pack, and against fakes the
  plan builders, drivers, ledgers and pages (`test_plans.py`, `test_drivers_*.py`, `test_reports_*.py`). The 92 skips:
  72 tests need one visible GPU and 6 need two, 7 are the real-S3 variants, 5 need the chess fixtures (below), 1 needs
  the released pretraining checkpoint and 1 needs `SUDOKU_REF`.
- **GPU result:** `463 passed, 20 skipped, 1 warning in 1365.03s (0:22:45)` on devbox GPUs 1 and 4, 2026-12-05 20:03
  to 20:26 UTC (`CUDA_VISIBLE_DEVICES=1,4 NCCL_P2P_DISABLE=1`, 483 tests collected). That run was made before the last
  test was added (`test_split_pods_launches_nothing_twice`, which needs no GPU; the CPU run above collects 484) and
  before the last change to `drivers/` and its tests; the GPU suite was not run again after it.
  Its 20 skips were 11 of `test_chess.py` (chess fixtures, below), one of `test_pretrain.py` (released checkpoint),
  the 7 real-S3 variants and the `SUDOKU_REF` test.
- **GPU needs.** Most tests of `test_fastrl.py`, `test_model.py`, `test_sft.py`, `test_tune.py`, `test_pretrain.py` and
  `test_chess.py` need one visible GPU; two test functions of `test_fastrl.py` and one of `test_pretrain.py` need two.
  On the shared devbox the two-GPU tests hang in NCCL peer-to-peer without `NCCL_P2P_DISABLE=1`. With fewer GPUs
  visible a test is skipped ("needs N visible GPU(s)"), so on a machine without GPUs a plan's gate passes with every
  test skipped.
- **S3 is opt-in.** By default `test_pack.py` and `test_report.py` use a local stand-in for the `aws` CLI. With
  `SYNTH_TEST_S3=1`, `test_pack.py` also writes and deletes a scratch prefix
  `s3://scale-ml/genai/rl-distill/synth_test/<id>` and `test_report.py` lists `runs/maze33/` recursively.
- **On a pod** `tests/run.py [pytest args]` runs the suite as a pack job (section Running on ScaleTrain).

**Chess fixtures.** `test_chess.py` checks our rows, judge, forward, decoder and SFT loss against the released
pre2post-chess files and code. All of it is skipped ("needs the devbox chess files") unless the three paths below exist
(on 2026-12-05 the devbox had none). Point the env vars at copies, or rebuild the defaults (commands as recorded by the
session that built them; not rerun for this README):

| Env var | Default | Rebuild |
|---|---|---|
| `CHESS_DATA` | `/tmp/jw_chess/data/chess` | `aws s3 sync s3://scale-ml/genai/rl-distill/synth/data/chess/ /tmp/jw_chess/data/chess` (the `configs/chess.yaml` dataset) |
| `CHESS_MODEL` | `/tmp/jw_chess/hf/Chess-SFT-Models/model_20m_16B` | `huggingface_hub.snapshot_download("pavelslab-nyu/Chess-SFT-Models", allow_patterns=["model_20m_16B/*", "generate.py", "README.md"], local_dir="/tmp/jw_chess/hf/Chess-SFT-Models")` |
| `CHESS_REPO` | `/tmp/jw_chess/pre2post-chess` | `git clone --depth 1 https://github.com/pavelslab-nyu/pre2post-chess.git /tmp/jw_chess/pre2post-chess` (commit `07d7a94`) |

`test_keep_pad.py`'s decoder test (`--keep-pad`) needs `CHESS_DATA` (a built chess dataset with an `rl` split: any
`data/chess_rlm_<band>` does) and `CHESS_MODEL` (any chess checkpoint directory) and one GPU; its other two tests run
anywhere. Run on 2026-12-16 with `CHESS_DATA=/tmp/synth/data/chess_rlm_b3` and a 100m RL checkpoint: 4 passed.

`test_chess.py` also sets `HF_MODULES_CACHE` to `/tmp/jw_chess/hf_modules` unless it is set. Also skipped without
their files (defaults in each test file): one test of `test_pretrain.py` (`CHESS_PRETRAIN_DATA`,
`CHESS_PRETRAIN_MODEL`), two GPU tests of `test_fkl.py` (`FKL_BASES`, `FKL_TRACES`), `test_core_cot_gen.py`
(python-chess), and one test of `test_tasks.py`, which is skipped unless `SUDOKU_REF` names sudoku-transfomer's
`data/val_9x9_100k.jsonl`.
