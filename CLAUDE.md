# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A fork of [`verl-project/verl`](https://github.com/verl-project/verl) used as the research codebase "rl-distill":
**RL vs distillation** for math reasoning on **Gemma 4 E2B / E4B / 12B** and **Qwen3 base 1.7B / 4B / 8B (+14B RL)**, trained on
**H100** ScaleTrain (EKS `p5.48xlarge`) pods. Three recipes are in scope:

1. **DAPO/GRPO RL** (`python3 -m dapo.main_dapo`, FSDP2 + vLLM).
2. **Off-policy top-k 128 forward-KL distillation with a tail bucket** (`main_full_vocab_distill_fsdp2.py`).
3. **On-policy distillation, policy-gradient form ("PG-k1")**, run through the RL trainer with a colocated vLLM teacher.

Start with [`rl-distill-scripts/README.md`](rl-distill-scripts/README.md) (entry point + directory map), then
[`docs/QWEN3_V2_TIS.md`](rl-distill-scripts/docs/QWEN3_V2_TIS.md) (the current experiment, Qwen3 v2 TIS: recipe as run, checkpoint
rule, results) and [`scale_train/qwen3_v2/README.md`](rl-distill-scripts/scale_train/qwen3_v2/README.md) (its tools and code archives).
[`docs/RECIPES.md`](rl-distill-scripts/docs/RECIPES.md) (exact hyperparameters) and [`docs/OPERATIONS.md`](rl-distill-scripts/docs/OPERATIONS.md)
(launch / supervise / checkpoint / S3 / W&B / gotchas) were last updated on 2026-10-26: they remain the reference for the
git-archive launch chain and off-policy distillation, but hold the v1 hyperparameters, not the v2 RL and OPD settings. Earlier
results docs: [Qwen3 on the v1 dataset](rl-distill-scripts/docs/QWEN3_RESULTS.md), [Gemma 4](rl-distill-scripts/docs/GEMMA4_RESULTS.md).
[`rl-distill-scripts/PROGRESS_LOG.md`](rl-distill-scripts/PROGRESS_LOG.md) is the running experiment log (newest first): add an
entry per experiment (goal, config, scripts, results, status) and keep it at that path.

Gemma 3, MoE upcycling, Megatron, SFT, few-shot RL, B200 recipes, Ouro/Huginn/IFM and the NeMo-RL repro were removed on
2026-10-26; they are in git history (last pre-cleanup commit `8aefaa5a`).

> **`AGENTS.md` is the upstream verl contribution policy.** Read it before proposing any PR to `verl-project/verl`
> (duplicate-work checks, no busywork PRs, human-accountable review). Those rules still apply; this file covers the fork.

## Where the runtime code is

- **`rl-distill-scripts/`** holds all fork-specific code. Its root keeps the runtime core *flat on purpose*: `main_dapo.py`,
  `dapo_ray_trainer.py` (`RayDAPOTrainer`: custom `fit()`, early stopping, rolling/permanent S3 checkpoints, best_hf), `hf_push.py`,
  `config/`, `run_dapo_rl.sh` (the Hydra command every RL/OPD run ends in), the distill trainer
  (`main_full_vocab_distill_fsdp2.py`, `full_vocab_distill_dataset.py`, `full_vocab_kl_loss.py` with `tail_bucket`,
  `gemma4_topk_distill_fsdp2.sh`) and `full_checkpoint_s3.py`. The distill trainer runs with cwd `rl-distill-scripts/` and imports
  siblings by bare name (`from full_checkpoint_s3 import ...`), so don't move these into subfolders without fixing imports.
- **`dapo/`** (repo root) is the package `python3 -m dapo.main_dapo` imports; it has no `__init__.py`. `main_dapo.py`,
  `dapo_ray_trainer.py`, `hf_push.py` and `config/` are **symlinks** into `rl-distill-scripts/`; `dapo/validation_early_stopping.py`
  is a real file. Editing `rl-distill-scripts/dapo_ray_trainer.py` edits the runtime trainer.
- **`rl-distill-scripts/scale_train/`**: devbox launchers + pod run-files. `run_gemma4_pt_deepscaler_4of4strict_rl.sh` is the pod
  run-file for **all** RL and on-policy distillation (Gemma 4 and Qwen3, despite the name); `launch_qwen3_30b_a3b_medium_rl.sh` is the
  Qwen3 RL launcher for **every** `QWEN_SIZE` (despite the name). Gemma-4-only scripts are in `scale_train/gemma4/`.
- **`rl-distill-scripts/scale_train/qwen3_v2/`**: the devbox tools of the Qwen3 v2 TIS runs (RL planners `prepare_rl_*.py`, the
  checkpoint rule `rule.py`, the x32-eval and OPD planners, watchers, pool switches, the supervisor wrapper
  `supervise_with_proxy.py`, `build_code_archive.py`, and `eval_index/`, a dated copy of the eval plan files). No tool there submits
  or cancels anything without `--launch --authorization TEXT`; its README lists what a dry run still writes.
- **`rl-distill-scripts/analysis/run_board/`**: computes FLOPs, split-sample x32 scores and the RL / OPD Pareto panels from the plan
  directories and S3 (read only), renders the board pages from `templates/`, and writes the dated results snapshot in `snapshots/`
  that `docs/QWEN3_V2_TIS.md` reports.
- **`rl-distill-scripts/paper/`**: the paper's figure and table scripts with their JSON data snapshots (`paper/README.md`).
- Other folders: `data/` (band builders, trace generation, samplers/graders, prompts), `eval/` (+ `eval/local/`), `analysis/`
  (older reports and plots), `utils/`, `docs/`, `figures/`.
- **`verl/`** is upstream, edited narrowly (reward `verl/utils/reward_score/{math_verify,miles_sympy}.py` — only the last well-formed
  `\boxed{}` scores; on-policy distillation in `verl/trainer/distillation/`; Gemma 4 / Qwen3 FSDP engine fixes; vLLM port base;
  router replay). Don't reorganize upstream dirs (`verl/`, `recipe/`, `examples/`, `docs/`, upstream `tests/`). Prefer new behavior in
  `rl-distill-scripts/` or `dapo/`. Some Gemma 3 MoE fork edits remain in `verl/vllm/` (+ the `vllm.general_plugins` entry point in
  `pyproject.toml`); they are dormant for Gemma 4 / Qwen3.
- `lm-evaluation-harness/` is a vendored, unmodified EleutherAI gitlink used only by the Gemma 4 OOD evals
  (`eval/eval_gemma4_ood.py`). Don't hand-edit it.

## Environments

Both venvs live at the repo root of the **main checkout** (`/mnt/efs/jasonwei/rl-distill`) and are editable installs pointing at it.
When testing a worktree, set `PYTHONPATH=<worktree>:<worktree>/rl-distill-scripts` and check `python -c "import verl; print(verl.__file__)"`.

| Venv | Build | Use |
|---|---|---|
| `.venv` | `bash rl-distill-scripts/setup_env.sh` (torch 2.9.1+cu128, vLLM 0.15.1, transformers 4.57.6) | devbox tooling (S3 janitors, republish, W&B backfill), most CPU tests; baked into the ScaleTrain image. Cannot load Gemma 4. |
| `.venv-gemma4` | `GEMMA4_CUDA_VARIANT=cu129 bash rl-distill-scripts/setup_env_gemma4.sh` (torch 2.11, vLLM 0.25.1, transformers 5.14.1, no flash-attn) | every training / eval job (Gemma 4 **and** Qwen3; pods build it into `/tmp`), Gemma 4 CPU tests (`tests/workers/engine/test_gemma4_distill_logits_on_cpu.py`). |

A repo-root `.env` (untracked) holds `HF_TOKEN` / `WANDB_API_KEY`; `launch_st_job.py` forwards them to jobs.

## Launching and monitoring

- Jobs run on ScaleTrain from the **main checkout**: `launch_*.sh` → `launch_st_with_code.sh` (ships `git archive <CODE_REF>`, default
  HEAD, over a pre-built image) → `launch_st_job.py` → pod run-file. **Commit before launching**; uncommitted changes are not shipped.
- The Qwen3 v2 runs do not use that chain and ship no commit: each job gets `launch_st_job.py --code-s3-uri` with a content-addressed
  archive `s3://scale-ml/genai/rl-distill/code/<name>-<sha256>.tar.gz`, which is an earlier archive with some files replaced
  (`rl-distill-scripts/scale_train/qwen3_v2/build_code_archive.py`; it writes locally and never uploads). The archives in use:
  `rl-distill-scripts/scale_train/qwen3_v2/README.md`, "Code archives".
- Long runs go through `start_*_supervisor.sh` → `supervise_borrowing_job.py` in tmux session `rl-<name>` (state in
  `.scale_train_supervisors/`), which relaunches after preemption / failure until the S3 completion receipt + `best_hf` exist and pins
  `CODE_REF` to the commit the run started on. Rolling checkpoints are pruned from the devbox by `ckpt-janitor-<name>` sessions
  (`full_checkpoint_s3.py cleanup-rolling`; pods can't delete S3 objects). `borrowing_fallback_watcher.sh` switches dedicated jobs
  queued > 60 min to borrowing.
- Stop a supervised run: `touch <state>/STOP`, then `tmux kill-session -t "=rl-<name>"` — **always use the `=` exact-match target, quoted (zsh expands a bare `=word`)**
  (a bare name prefix-matches other sessions).
- Live supervisors relaunch by running these paths from the main checkout, so **don't move, rename or change the CLI/env interface** of:
  `rl-distill-scripts/full_checkpoint_s3.py` and `rl-distill-scripts/scale_train/{supervise_borrowing_job.py, launch_st_with_code.sh,
  launch_st_job.py, launch_qwen3_onpolicy_distill.sh, launch_qwen3_30b_a3b_medium_rl.sh, start_qwen3_onpolicy_distill_supervisor.sh,
  start_qwen3_30b_a3b_medium_rl_supervisor.sh, run_gemma4_pt_deepscaler_4of4strict_rl.sh, launch_qwen3_opd_recipe_v2_batch.sh,
  borrowing_fallback_watcher.sh}` (+ the scripts the watcher's job table restarts). The run-file must also exist at that path in the
  pinned `CODE_REF`.
- The Qwen3 v2 supervisors are detached processes (no tmux) that also depend on
  `<main checkout>/.scale_train_supervisors/qwen3-4b-prime-student-opd-20261105/supervise_with_proxy.py` (untracked plan-directory
  file; tracked copy `rl-distill-scripts/scale_train/qwen3_v2/supervise_with_proxy.py`). It loads `supervise_borrowing_job.py` by path,
  replaces its private functions `_job_status`, `_scale_train_status`, `_pod_name`, `_start_pod_log_capture` and
  `_read_s3_json_object`, and calls `_classify_pod_payload`, `_read_s3_json_object_sdk` and `main`: **don't rename those functions**.
  They read pods through a read-only `kubectl proxy` on the socket `/tmp/rl-distill-kube-ro-20261104/api.sock` and import
  `/tmp/rl_distill_kube_read.py`; both are gone after a reboot (restart steps: `rl-distill-scripts/scale_train/qwen3_v2/README.md`,
  "Restart after a devbox reboot").
- **Make structural edits (moving, renaming or deleting files; changing a CLI, env name or one of the function names above) in a
  separate git worktree, never in the main checkout**: live supervisors, watchers and janitors read the main checkout's working tree
  every time they relaunch. Merge into the main checkout only when no running process depends on the old layout.
- Dry runs that never submit: `launch_qwen3_opd_recipe_v2_batch.sh` with no args; `launch_st_job.py --dry-run ...`;
  `DRY_RUN=1 bash rl-distill-scripts/run_dapo_rl.sh` (Hydra config only). `launch_st_with_code.sh` is *not* a dry run (it uploads the tarball).
  Neither is `launch_st_job.py` without arguments: it submits a job with its defaults (2 instances x 8 GPUs, job name `rl-distill`).
  The Qwen3 v2 tools (`scale_train/qwen3_v2/`) submit only with `--launch --authorization TEXT`. `scale_train/run_*.sh` are pod
  run-files; do not run one on the devbox.
- Debugging ScaleTrain: `scale-train get job <ID>` is TTY-only; use `env -u AWS_PROFILE kubectl get pods -n train` / `kubectl logs -n train <pod>`
  (instance role; the kubectl SSO token silently returns empty when expired). Pod-log markers: `CODE_BOOTSTRAPPED`, `RUN_DONE rc=N`.

## Tests

There is no unit-test suite for most launcher scripts; correctness is checked by the CPU tests below plus training metrics.

```bash
cd <worktree>; export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl-distill-scripts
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
/mnt/efs/jasonwei/rl-distill/.venv/bin/python -m pytest -q -p no:cacheprovider --basetemp=$TMPDIR/venv "${T[@]}"
#   2026-12-05: 884 passed, 10 skipped, 297 warnings in 214.66s (0:03:34)
/mnt/efs/jasonwei/rl-distill/.venv-gemma4/bin/python -m pytest -q -p no:cacheprovider --basetemp=$TMPDIR/gemma4 "${T[@]}"
#   2026-12-05: 886 passed, 4 skipped, 309 warnings in 245.02s (0:04:05)
```

- Run from the repo root. Both `PYTHONPATH` entries are needed: without `$PWD`, `import verl` resolves to the main checkout (the
  venvs are editable installs of it); without `$PWD/rl-distill-scripts`, tests that import flat modules by bare name fail
  (`ModuleNotFoundError: No module named 'dapo_ray_trainer'` in `test_rl_distill_icepop_bypass.py`).
- Need `.venv-gemma4` (skipped under `.venv`, 9 of its 10 skips): `tests/special_standalone/test_rl_distill_reshard_fsdp2_checkpoint.py`
  (2 tests; torch 2.11), 3 tests in `tests/workers/engine/test_gemma4_router_replay_on_cpu.py`, the two Gemma 4 model tests in
  `tests/workers/engine/test_gemma4_distill_logits_on_cpu.py` and all of `test_qwen3_moe_router_replay_on_cpu.py` (7 tests,
  reported as 1 skip) (transformers 5), and one test in `tests/utils/test_generation_token_suppression.py` (a venv without flash-attn).
- Need `.venv` (skipped under `.venv-gemma4`, which has no matplotlib; 3 of its 4 skips): `test_rl_distill_paper_fits.py` and
  `test_rl_distill_paper_results.py` (6 tests each, reported as 1 skip each) and `test_plot_seeds_draws_the_reruns_against_seed_42`
  in `test_rl_distill_qwen3_v2_plans.py`.
- Skipped in both: 1 comparison in `test_rl_distill_qwen3_v2_code_archive.py` that needs a plan-directory script and a code archive
  that are not in git (set `QWEN3_V2_ORIGINALS` and `QWEN3_V2_R4_ARCHIVE`).
- No known failures on 2026-12-05. At `92b26078` the same list (without the 5 listed files that do not exist there) shows 20 failures under
  `.venv-gemma4` and 22 under `.venv` (where the two Gemma 4 model tests in `test_gemma4_distill_logits_on_cpu.py` also fail: no
  `transformers.models.gemma4`), all stale test fixtures: 12 in `rl-distill-scripts/data/tests/test_gemma4_distill_traces.py` (11
  `KeyError: 'generator_repository'`, 1 fake engine without `llm_engine`; not the tokenizer stub), 4 in
  `tests/workers/engine/test_full_vocab_distill_dataset.py` plus 2 dataset tests in `test_gemma4_distill_logits_on_cpu.py` (stub
  tokenizer `SimpleNamespace` has no `len()`), and 2 in `tests/special_standalone/test_rl_distill_4bp_opd_followup.py`
  (`test_borrowing_fallback_requires_verified_cancellation` named a job that `708a3145` removed from the JOBS table of
  `borrowing_fallback_watcher.sh`). Counts on a pristine export of `92b26078`, run 2026-12-05: 22 failed, 428 passed, 1 skipped
  under `.venv`; 20 failed, 437 passed under `.venv-gemma4`.
- Not part of this gate: the upstream tests `tests/utils/dataset/test_multiturn_sft_dataset_on_cpu.py`,
  `tests/utils/dataset/test_rl_dataset_on_cpu.py` and `tests/workers/config/test_model_config_on_cpu.py`. 11 of their 14 tests load
  tokenizers or model configs from snapshots under `~/models/<org>/<model>` (the upstream CI layout, absent on the devbox) and fail
  without them; the two dataset files also write `test_data/` into the cwd.

## Gotchas (repo / infra facts)

- `git commit --no-verify`: the pre-commit hooks can time out and eat unstaged work (recoverable from `.cache/pre-commit` patches).
  The main checkout has many long-lived uncommitted files: stage explicit paths, rebase only with `--autostash`, and check the dirty
  count is unchanged afterwards.
- ScaleTrain EKS pods are **IPv6-only**: NCCL/Gloo need `NCCL_SOCKET_FAMILY=AF_INET6` + `eth0` (`AF_INET` → "no socket interface
  found"); GKE a3-mega pods are IPv4. The run-file picks from `SCALE_CLUSTER`.
- Pods run the run-file in a login shell that **resets PATH** (image `ENV PATH` dropped): call venv binaries by absolute path. Job
  commands are `string.Template`-rendered: never put `$(...)` or `$VAR` in them.
- The `ml-worker` AWS profile can submit jobs and write `s3://scale-ml` but has no `ecr:GetAuthorizationToken`: reuse the known-good
  `--image`; don't build.
- Never write checkpoints / HF exports / traces / caches to EFS (`/mnt/efs`, $HOME): one shared NFS connection; `assert_local_fs.sh`
  refuses it. Use `/tmp` + S3.
- Gemma 4: FSDP wrap `Gemma4TextDecoderLayer` (E2B/E4B) / `Gemma4UnifiedTextDecoderLayer` (12B); no flash-attn → `use_remove_padding=False`
  + `attn_implementation=sdpa`; weight-sync bucket `rollout.checkpoint_engine.update_weights_bucket_megabytes=8192`;
  `VERL_GEMMA4_CUDNN_SDPA=0` on E4B (`TORCH_CUDNN_SDPA_ENABLED=0` alone never reaches `update_actor`).
- Gemma 4 in vLLM: load the native unified architecture; never `hf_overrides` → `Gemma4ForCausalLM` (inflates multimodal-token
  logits, corrupts top-k logprobs). Copy the base model's `processor_config.json` next to exports missing it. Gemma 4 has no
  `<end_of_turn>` token: stops are literal strings. `gemma4-bestckpt-traces-topk128-v1` is contaminated; use v2.
- `.venv-gemma4` pins `torchcodec==0.15.0` (0.17 needs `libnvrtc.so.13` → `import vllm` fails on cu129 pods).
- Concurrent RL jobs on one host need distinct `VERL_VLLM_PORT_BASE` (≥1000 apart); `VLLM_PORT` is overwritten.
- verl's logged `best@N` is a with-replacement bootstrap (≈ pass@10 for N = 16); `mean@N` is exact. Use offline evals for pass@k.
- Distilling into an untied-head student (Qwen3-8B and larger; the 30B-A3B control used it) needs `VERL_FSDP2_WRAP_EMBED_LM_HEAD=0`
  and `VERL_FSDP2_LOCAL_LOAD=0` (otherwise NCCL hangs in the first distill validation); see `run_gemma4_distill_one.sh`.
- W&B `run.scan_history()` drops steps logged after a resume; use `run.history(keys=[key], samples=...)` per key and merge by `_step`.
  Re-logging into an old run id drops steps ≤ its last logged step (use a new id for weight-only continuations).
- Process hygiene on the shared devbox: never `pkill -f <pattern>` (matches the killing shell); `tmux kill-session` SIGHUPs a pane's
  background children (start long jobs with `setsid`); only `scale-train cancel` jobs you can name by ID.
- `sp_size=1` always (the Gemma VLM sequence-parallel path has a shape bug).
