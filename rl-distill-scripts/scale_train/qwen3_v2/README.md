# Qwen3 v2 TIS: launch, eval and distillation tooling

The devbox tools that planned, launched and followed the Qwen3 v2 TIS runs of the paper after the main batch sweep: the extra RL
runs (seed reruns, smallest batch rung, Qwen3-8B), the paper's checkpoint rule, the x32 evals of the rule checkpoints, on-policy
distillation (OPD) from the rule teachers and the x32 evals of the OPD students.

They were written and run as loose scripts inside the plan directories under `<repo>/.scale_train_supervisors/` (not in git).
The files here are those scripts with the plan directory, repo root and S3 prefixes turned into `plan_dirs.py` settings and the
cross-directory imports replaced by imports from this folder. The tools keep no state of their own: every run family has one
dated plan directory (`run.json`, `state.json`, plan files, heartbeats, `STOP` files, pod logs) and one S3 prefix of the same
name.

Nothing is submitted, cancelled or uploaded without `--launch`, and `--launch` needs `--authorization TEXT` (who approved
this launch and when) on every planner, watcher and pool switch; without the text the tool exits before it does anything.
`-h` / `--help` prints the docstring of each of them and of `plot_seeds.py` (it ends with the usage line) and exits;
`build_code_archive.py` and `follow_proxy_log.py` print argparse help. `kube_read.py` has no help option: it takes its one
argument as a job id.

- A planner without `--launch` runs `launch_st_job.py --dry-run` on what it planned. The RL planners (`prepare_rl_*.py`)
  and `launch_opd.py` write the records of runs that are not launched yet into the plan directory (`runs/<id>/run.json`
  and `plan.json`; `opd-runs/<id>/run.json`; `dry-run.log` next to each). `prepare_rule.py` and `prepare_opd_evals.py`
  write the plan file, the task manifest and `dry-run.log` into a new temporary directory and print its path
  (`dry run: plan files are written to <dir>`); nothing is written into the plan directory. With `--launch` the text is
  stored as `authorization` in every `run.json` / plan file that is launched.
- A planner leaves what is already launched as it is, with or without `--launch`: a run whose directory has a `state.json`
  or whose `run.json` has `launched_at`; a rule plan or an OPD-evals batch whose plan file has `launched_at` or whose job
  directory (`<tag>/`, `b<N>/`) has a `state.json`; an OPD run that is in `opd_plan.json`. The watchers decide by the same
  rule which runs a rule plan or an OPD-evals batch already covers.
- A watcher (`watch_extra.py`, `watch_opd_evals.py`, `seed_pipeline.py`) without `--launch` makes one pass, prints the
  planner commands it would start (`WOULD RUN ...`), writes nothing and exits. With `--launch --authorization TEXT` it loops
  and passes the text on to the planners.
- `switch_pool.py` and `eval_switch.py` first dry-run the launch command for the other pool. Without `--launch` they then
  print the job they would cancel and stop; with `--launch --authorization TEXT` they stop the supervisor, cancel the job,
  start the new supervisor and record the text in the new `pool_history` entry. A failed dry-run stops them before
  anything is cancelled.

A dry run is not free of side effects. With `QWEN3_V2_REPO_ROOT` set to the main checkout, the RL planners and
`launch_opd.py` write the records named above into the live plan directories; the planners read S3 (checkpoint and grade
listings); `prepare_rule.py` and `prepare_opd_evals.py`, when they have at least one task, download `manifest.json` of the
dataset revision from the Hugging Face Hub into the Hub cache; and a tool that reads validation curves creates
`QWEN3_V2_BOARD_CACHE_DIR` (default `/dev/shm/run-board`) when it is missing.

## Pipeline

| Stage | Script | What it does |
|---|---|---|
| 1. Plan RL runs | `prepare_rl_extreme_seeds.py`, `prepare_rl_smallrung.py`, `prepare_rl_8b_extreme.py` | Copy the `run.json` of a finished sweep run (plan dirs `r3` / `r4`), change what the docstring lists, write `runs/<id>/run.json` (+ `plan.json`) and dry-run the launch. The planners of the r3 / r4 sweeps themselves are not in this folder (see "Not in this folder"). |
| 2. Code archive | `build_code_archive.py` | Pods run a content-addressed tarball, not a git ref. Builds `<name>-<sha256>.tar.gz` from an existing archive plus changed / new files. Never uploads. See "Code archives". |
| 3. RL launch | the planners with `--launch --authorization TEXT` | Start one detached supervisor per run: `<SDK python> <supervisor entry> <supervisor flags> -- <python> launch_st_job.py <job flags>`. The supervisor submits the job and relaunches it after preemption or failure until the S3 completion receipt exists. The RL planners copy the supervisor command of their template run, which names the plan-directory copy of the entry point (see "Restart after a devbox reboot"); the eval and OPD planners write `plan_dirs.SUPERVISOR`. |
| 4. Supervisor with kube proxy | `supervise_with_proxy.py`, `kube_read.py`, `follow_proxy_log.py` | `supervise_borrowing_job.py` with its job-status, pod-name, pod-log and S3-JSON readers replaced: status from the ScaleTrain SDK, pods and pod logs through a read-only `kubectl proxy` on a UNIX socket, one boto3 client. Pod logs go to `<run dir>/pod-logs/`. |
| 5. Rule checkpoints | `rule.py` | The paper's checkpoint rule (next section). |
| 6. x32 evals of RL checkpoints | `prepare_rule.py`, `eval_common.py`, `watch_extra.py`, `eval_switch.py` | `prepare_rule.py --group r4\|r3\|seeds\|extra` lists the rule checkpoints of finished runs, reuses checkpoints that already have x32 grades on S3, writes `plan-<tag>.json` + `tasks-<tag>.json` (eval manifest) and, with `--launch --authorization TEXT`, launches one 4-GPU eval job. `--group seeds` needs `--only RUN_IDS --tag TAG` (one plan per rerun); `--group extra` needs `--run-dir PLAN_DIR --only RUN_ID --tag TAG`. `watch_extra.py --launch --authorization TEXT` does this for the smallest-rung and 8B runs as they finish. `eval_switch.py` moves a queued eval job to the other pool. |
| 7. OPD from rule teachers | `launch_opd.py`, `opd_recipe.py`, `switch_pool.py` | One OPD run 4B -> 1.7B per rule checkpoint of the 4B runs (`opd_recipe.build`: PG-k1 reverse KL on the IcePop bypass path, 32 prompts per step, 250 steps). `--seed RUN_ID` and `--smallrung` take the teachers of a seed rerun / of the 4B mb16 runs. Runs are appended to `<opd plan dir>/opd_plan.json`. `switch_pool.py` moves queued OPD runs to the other pool. |
| 8. x32 evals of OPD students | `prepare_opd_evals.py`, `watch_opd_evals.py`, `eval_switch.py` | Per finished student, its 3 best-validation checkpoints, in batches `plan-b<N>.json` of one dataset group each. `watch_opd_evals.py --launch --authorization TEXT` launches the batches as students finish; it numbers a new batch as the highest existing N + 1. While it or its plan-directory original `watch.py` runs, do not plan or launch a batch by hand: a launched batch is refused, but two launches of the same new N within a few seconds are not excluded. |
| 9. Seed reruns follow-up | `seed_pipeline.py`, `plot_seeds.py` | `seed_pipeline.py --launch --authorization TEXT`, per finished seed rerun: stage 6, and for the 4B reruns stage 7. `plot_seeds.py OUT.png` plots the reruns against seed 42. |
| 10. Board | `../../analysis/run_board/` | Reads the plan directories and the x32 grades on S3 and computes FLOPs, split-sample x32 scores and the Pareto panels (its own README). `run_board.py` here is the planners' adapter to it: validation curves and cumulative FLOPs of runs. |

`eval_index/` holds copies of the eval plan files (run -> checkpoints -> `summary_uri`) taken 2026-12-05 00:15 UTC: every
rule plan and the OPD-evals batches b1 to b20. Later batches are only in the live plan directory; see `eval_index/README.md`.

Run the tools by path with the repo's `.venv` (`.venv/bin/python rl-distill-scripts/scale_train/qwen3_v2/<tool>.py ...`); the
docstrings of the planners, watchers and switches end with the usage line. They import each other by bare name from this folder.

## The checkpoint rule (`rule.py`)

For every group-16 seed-42 TIS run (4B mb64 / 256 / 1024, 1.7B mb128 / 512 / 2048): the steps START, 2 x START, 4 x START, ... up
to the run's best-validation step, plus that step itself. The best-validation step is the highest validation accuracy
(val300 x16, mean@16) among the checkpoints on the 50-step grid, ties to the earlier step. START is 100 for the smallest batch
size of the model and 200 for the middle and largest. Example: best step 550 gives 100, 200, 400, 550 at the smallest batch
and 200, 400, 550 at the others.

The same checkpoints are the x32 eval targets (stage 6) and the 4B OPD teachers (stage 7). Seed reruns and the smallest rung
(4B mb16, 1.7B mb32) are ranked as the smallest batch (START 100).

`rule.py` is byte-for-byte the file the plans were made with (sha256
`892cced120800c9165e721473484fdee0902e93b4ee7008b53e7f6b24cdbe7d7`, pinned in `test_rl_distill_qwen3_v2_rule.py`). Do not
edit it; a different rule belongs in a new file.

## Paths and settings (`plan_dirs.py`)

Defaults point at the checkout the file is in. To work on the plan directories of another checkout (the live ones are in the
main checkout), set `QWEN3_V2_REPO_ROOT`. All settings are read once, at import.

| Variable | Default | Meaning |
|---|---|---|
| `QWEN3_V2_REPO_ROOT` | the checkout of this folder | Holds `.venv`, `.env`, `rl-distill-scripts`; cwd of launch commands and supervisors. |
| `QWEN3_V2_SUPERVISORS_ROOT` | `<repo root>/.scale_train_supervisors` | Parent of the plan directories ("plan root"). |
| `QWEN3_V2_S3_ROOT` | `s3://scale-ml/genai/rl-distill` | Parent of the S3 prefixes and of `code/`. |
| `QWEN3_V2_<KEY>_DIR`, `QWEN3_V2_<KEY>_S3` | `<plan root>/<name>`, `<S3 root>/<name>` | One plan directory / S3 prefix; KEY is a key of the table below in upper case. |
| `QWEN3_V2_PYTHON` | `<repo root>/.venv/bin/python` | Runs repo scripts started by the watchers and the manifest check. |
| `QWEN3_V2_SDK_PYTHON` | `~/.local/pipx/venvs/scaletrain-cli/bin/python` | Interpreter with the ScaleTrain SDK; runs the supervisor. |
| `QWEN3_V2_SUPERVISOR` | `supervise_with_proxy.py` in this folder | Supervisor entry point written into new supervisor commands. |
| `QWEN3_V2_AWS_PROFILE` | `ml-worker` | Profile of the planners' S3 client (checkpoint checks, listing grades, manifest upload on `--launch`). The run board reads the same grades with the default credential chain (`../../analysis/run_board/README.md`, "S3 access"). |
| `QWEN3_V2_BOARD_CACHE_DIR` | `/dev/shm/run-board` | Directory of the run board's `parse_cache.json`. The planners create the directory when it is missing; the file is read if present and never written by them. |
| `RL_DISTILL_KUBE_SOCKET` | `/tmp/rl-distill-kube-ro-20261104/api.sock` | Socket of the read-only kubectl proxy (`kube_read.py`). The default is the path of the proxy started in "Restart after a devbox reboot", step 2; it is gone after a reboot. Without the socket the supervisor logs `POD_OBSERVATION_ERROR`, takes the job status from the control plane only and captures no pod log. |

| Key | Plan directory | Holds |
|---|---|---|
| `r3` | `qwen3-v2-tis-r3-20261112` | RL sweep on dataset bands `hard` / `very_hard`, and its OPD runs |
| `r4` | `qwen3-v2-tis-r4-20261120` | RL sweep on bands `easy` / `extreme`, and its OPD runs |
| `seeds` | `qwen3-v2-tis-r4-extreme-seeds-20261201` | extreme 4B mb64 and 1.7B mb128, data seeds 43 and 44 |
| `smallrung` | `qwen3-v2-tis-smallrung-20261203` | 4B mb16 and 1.7B mb32 on all four bands |
| `extreme_8b` | `qwen3-v2-tis-8b-extreme-20261203` | Qwen3-8B extreme mb32 |
| `rule_evals` | `qwen3-v2-tis-pareto-eval32-20261201` | x32 evals of RL checkpoints |
| `opd` | `qwen3-v2-tis-opdrule-20261202` | OPD from the rule teachers |
| `opd_evals` | `qwen3-v2-tis-opdrule-eval32-20261202` | top-3 x32 evals of the OPD students |
| `r3_top5`, `r4_top5` | `qwen3-v2-tis-r3-eval32-topk-20261118`, `qwen3-v2-tis-r4-eval32-topk-20261120` | earlier top-5 x32 evals whose summaries are reused |

The job image and the vLLM wheel of every job are constants in `plan_dirs.py` (`IMAGE`, `WHEEL`). Supervisors are started
without `AWS_PROFILE` (instance role) and with `AWS_REGION` / `AWS_DEFAULT_REGION` = `us-west-2` (`supervisor_env`).

## Code archives

A job runs `launch_st_job.py --code-s3-uri s3://scale-ml/genai/rl-distill/code/<name>-<sha256>.tar.gz`: a tarball whose name
carries the sha256 of its bytes. There is no git ref for these runs. Each archive below is an earlier archive with a few
members replaced; all twelve have 1,719 entries. "Runs" counts the `run.json` files (RL: `runs/*/`, OPD: `opd-runs/*/`) whose
`code_s3_uri` names the archive, and the eval plan files whose launch command names it, read in the plan directories of the
main checkout on 2026-12-05 20:38 UTC. "Dataset revision" is the v2 revision in the archive's
`rl-distill-scripts/data/prepare_deepscaler_qwen3_30b_difficulty_v2_rl_data.py`, which is what RL and OPD jobs load. "Changed
members" comes from comparing the sha256 of every member of the two archives (read from S3 on 2026-12-05 03:56 UTC).

RL (`qwen3-v2-resume-fixed-wandb-sync-...`):

| Archive | Runs | Dataset revision | Changed members against its base |
|---|---|---|---|
| `-0019fc7b0bd1fc82f0eead653cebcd7487e97511c6c85ff1df9386bbb9399399` | r3: 19 of 24; smallrung `hard` / `very_hard`: 4 | c958fae5 | (the base) |
| `-reshard-63379eeb1056ade11c44ddbadbe4ac8f728a5d1594ff564b5017d8894e7450b1` | r3: 5 (4B `very_hard` mb1024, 1.7B mb2048 on both bands, 0.6B mb4096 on both bands) | c958fae5 | base `0019fc7b`: the RL run-file, `utils/reshard_fsdp2_checkpoint.py` |
| `-4band-515c3d00e26ed7171786c1072bddc63ff9836b4194896555fdb7a3e0524e3ce2` | r4: 16; seeds: 4; smallrung `easy` / `extreme`: 4; `qwen3-v2-tis-r4-g4abl-20261121`: 4 | 252cb245 | base `0019fc7b`: the data-prep file, `full_checkpoint_s3.py`, the RL run-file |
| `-4band-8b-990fa4d8fb021ee063b8314c9aee35fdaf196a9d1a0044ed63e6075c9657e64f` | 8B extreme, first attempt (state `FAILED`; moved on 2026-12-05 from `runs/` to `archive/attempt1-fp32-lmhead-20261203T152419Z` of the plan directory, so no `runs/*/run.json` names this archive) | 252cb245 | base `515c3d00`: `run_qwen3_v2_optimized_rl.sh` |
| `-4band-8b-wrapembed-0cc63a4465c6320e330d3c0c89c0d28b5e66d93db6cf28bbf96b6ab62a7befd8` | 8B extreme, `q3-8b-v2tis-extreme-mb32-g16-s42` (`COMPLETED_RECEIPTS` on 2026-12-05 13:14 UTC) | 252cb245 | base `515c3d00`: `run_qwen3_v2_optimized_rl.sh`, the RL run-file |
| `-5band-86ca3d4c5b3fc8b456cc005b23258b3578818e8b1f7b3617e68deef1db2c0042` | `qwen3-v2-tis-r5-veryhard-20261127`: 8 | 7ee29444 | base `515c3d00`: the data-prep file, `full_checkpoint_s3.py`, the RL run-file |

OPD (`qwen3-v2-icepop-...`):

| Archive | Runs | Dataset revision | Changed members against its base |
|---|---|---|---|
| `-624a699fe432722b4573838c91a7f5c41f3aeecd734b7dce7f3f85216ee47f2e` | r3 OPD: 48; `qwen3-v2-tis-r3-opdckpt-20261202`: 8; rule OPD `hard` 13 + `very_hard` 14 | c958fae5 | base RL `0019fc7b`: `dapo_ray_trainer.py`, the data-prep file, the RL run-file, `verl/trainer/distillation/losses.py` |
| `-4band-cc2cc50cf6690053f184bfbd8afbb79eb08bb5459bdafab589ef88c7548d7c3b` | r4 OPD: 26; rule OPD `easy` 12 + `extreme` 25 | 252cb245 | base `icepop-624a699f`: the data-prep file, `full_checkpoint_s3.py`, the RL run-file |
| `-5band-3e54a21ff02495d36a61ed2daaed42893ea78d3f14e1574d2e8813a10d76c47a` | r5 OPD: 7 | 7ee29444 | base `icepop-4band-cc2cc50c`: the data-prep file, `full_checkpoint_s3.py`, the RL run-file |

x32 evals (`qwen3-v2-eval32-...`). An eval job takes its dataset revision from the task manifest (`protocol.dataset_revision`
in `tasks-*.json`, checked by `qwen3_eval_manifest.py`), not from the archive: the data-prep file of all three archives still
holds c958fae5.

| Archive | Eval plans | Manifest revision | Changed members against its base |
|---|---|---|---|
| `-275d89d197ce58483d1892b2a165ebc75acfc0a9d3e721a5ab7dc516ea4914a6` | dataset group `r3`: rule evals 6 plans, OPD evals 10 (b24 to b28 are newer than `eval_index/`), r3 top-5 8 | c958fae5 | base OPD `icepop-624a699f`: `qwen3_eval_manifest.py`, `run_qwen3_passk32_evals_st.sh` |
| `-4band-c84189e500b27ab30f62d44905cec551bb5732df3353703bb2f3bb3901eb42a2` | dataset group `r4`: rule evals 11 plans (the 8B plan is newer than `eval_index/`), OPD evals 18 (b21 to b23 are newer than `eval_index/`), r4 top-5 36 | 252cb245 | base `eval32-275d89d1`: `qwen3_eval_manifest.py` |
| `-5band-03f1fc0c3c554a698f3d21d25f043fdd3e5929975aab65c44eb9703f019f9fd5` | `qwen3-v2-tis-r5-veryhard-eval32-topk-20261130`: 10 | 7ee29444 | base `eval32-4band-c84189e5`: `qwen3_eval_manifest.py` |

"The RL run-file" is `rl-distill-scripts/scale_train/run_gemma4_pt_deepscaler_4of4strict_rl.sh`; "the data-prep file" is
`rl-distill-scripts/data/prepare_deepscaler_qwen3_30b_difficulty_v2_rl_data.py`.

Who packed them: `icepop-624a699f` was built by `qwen3-v2-icepop-20261109/prepare_rl.py` and `eval32-275d89d1` by
`qwen3-v2-icepop-eval32-20261109/watch_evals.py`; each left a `code.json` with the base archive and the overlaid files, which
agree with the tables. `0019fc7b` has the name `qwen3-v2-throughput-20261108/prepare_wandb_sync_artifact.py` writes (its
output was not checked). For the other nine no packer script was found in the plan directories; `../../PROGRESS_LOG.md`
describes each as its base plus the patched files. None of these packers is in this folder.

`build_code_archive.py` is the generalised form of the last packer written
(`qwen3-easymed-lrbatch-a-20261127/stage_code_archive.py`, for an archive that is not in the tables): the base sha256, the
changed / new paths and the archive name are arguments. Members keep the base's order, modes, owners and mtimes, and the archive
has no top-level `./` entry (the pod's `tar --recursive-unlink` would delete the project root). It writes into `OUT_DIR` (use a
local disk) and never uploads; upload by hand and read the object back to check its sha256.

The 8B archive's change to the RL run-file is one line, which forwards `VERL_FSDP2_WRAP_EMBED_LM_HEAD` to the Ray workers
(default 1 = unchanged; the 8B run sets 0). The plan directory keeps it as `qwen3-v2-tis-8b-extreme-20261203/wrap_embed.patch`.
It is applied in the tree (`run_gemma4_pt_deepscaler_4of4strict_rl.sh`, the line
`+ray_kwargs.ray_init.runtime_env.env_vars.VERL_FSDP2_WRAP_EMBED_LM_HEAD=...`), so the patch file is not copied here.
`run_qwen3_v2_optimized_rl.sh` in the tree already allows `Qwen/Qwen3-8B-Base`.

## Dataset pins and band names

Dataset `JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2`. Run ids, S3 prefixes and plan files use the dataset
band ids; the paper uses its own names:

| Paper band | Dataset band @ revision | Plan directory / group |
|---|---|---|
| Easy | `easy` @ 252cb24579c9c9b385a150e32b4b0ce5998531cb | `r4` |
| Medium | `hard` @ c958fae5adcca989ce6e6eefbe033dc89b2ee12d | `r3` |
| Hard | `very_hard` @ c958fae5adcca989ce6e6eefbe033dc89b2ee12d | `r3` |
| Extreme | `extreme` @ 252cb24579c9c9b385a150e32b4b0ce5998531cb | `r4` |

| Revision | Bands | Constant in `../qwen3_eval_manifest.py` |
|---|---|---|
| c958fae5adcca989ce6e6eefbe033dc89b2ee12d | `easy`, `medium`, `hard`, `very_hard` | `V2_REVISION` |
| 252cb24579c9c9b385a150e32b4b0ce5998531cb | `easy`, `medium`, `hard`, `extreme` | `V2_4BAND_REVISION` |
| 7ee29444b01c700dc6e846abc74fe1561b6b8dba | the 252cb245 bands + `veryhard` | `V2_5BAND_REVISION` |

The paper's bands are defined by how many of 8 samples of the Qwen3-30B-A3B-Base teacher were correct: Easy 4-8, Medium 2-3,
Hard 1, Extreme 0. That is the layout of revision 252cb245 (`BANDS` in `../../data/build_deepscaler_qwen3_30b_difficulty_v2.py`).
The Medium and Hard runs were trained before it, on revision c958fae5, where the 2-3/8 and 1/8 bands are named `hard` and
`very_hard` (and `easy` is 6-8/8, `medium` 4-5/8). The builder states that `medium` / `hard` @ 252cb245 hold exactly the
questions of `hard` / `very_hard` @ c958fae5; that was not re-checked here (not verified). A band id therefore means different
things in the two groups: `hard` is paper Medium in `r3` data and paper Hard in the 252cb245 layout. Read it with its revision.

One job loads one revision, so every eval batch and every OPD run belongs to one group (`r3` or `r4`). Whether 7ee29444
equals 252cb245 on the four bands they share is not verified. The board shows `hard` as Medium and `very_hard` as Hard
(`eval_common.GROUPS`, `band_name` in the rule plans).

## Restart after a devbox reboot

A reboot kills every supervisor and watcher and removes the kubectl proxy and the files in `/tmp`. The ScaleTrain jobs keep running,
but nothing relaunches them after a preemption or failure and no pod log is captured, so the board goes stale. This was last
done on 2026-11-30 after the reboot of 2026-11-28. The steps apply only after a reboot: while the socket exists and
supervisors run (the case on 2026-12-05 04:08 UTC; at 20:37 UTC the socket existed and no supervisor was running), do none of
them.

1. Check: `ps -eo pid,args | grep supervise_with_proxy` and `ls -l /tmp/rl-distill-kube-ro-20261104/api.sock`.
2. Start the read-only proxy if its socket is gone (same identity as the supervisors, only GETs of training pods and their
   logs):

   ```bash
   install -d -m 700 /tmp/rl-distill-kube-ro-20261104
   [ -S /tmp/rl-distill-kube-ro-20261104/api.sock ] && echo 'proxy already running' || \
   env -u AWS_PROFILE setsid kubectl proxy --unix-socket=/tmp/rl-distill-kube-ro-20261104/api.sock \
     '--accept-paths=^/api/v1/namespaces/train/pods(/[^/]+(/log)?)?$' \
     '--reject-methods=^(POST|PUT|PATCH|DELETE|CONNECT|OPTIONS|TRACE)$' --keepalive=30s \
     >> /tmp/rl-distill-kube-ro-20261104/proxy.log 2>&1 < /dev/null &
   ```

   `.venv/bin/python rl-distill-scripts/scale_train/qwen3_v2/kube_read.py <JOB_ID>` prints the pods of a job if it answers.
3. Supervisors that were started from the plan directories name
   `<plan root>/qwen3-4b-prime-student-opd-20261105/supervise_with_proxy.py` in their command; that copy imports its kube
   helper from `/tmp`. Restore it: `cp -p <plan root>/local-api-monitor-20261104/rl_distill_kube_read.py /tmp/`. Supervisors
   planned with this folder use `supervise_with_proxy.py` here, which imports `kube_read.py` from its own folder and needs
   nothing in `/tmp`.
4. Restart the supervisor of every unfinished run. Its command is `supervisor_argv` in `runs/<id>/run.json` or
   `opd-runs/<id>/run.json` (RL, OPD) or in `plan-<tag>.json` (eval batches). Insert `--initial-job-id <job_id>` before the
   `--` separator, with the `job_id` of the run's `state.json`: the supervisor then adopts the running job. Without it the
   supervisor submits a duplicate job. Start it as the planners do: cwd = repo root, detached (`setsid`), output appended to
   `<run dir>/supervisor.out`, no `AWS_PROFILE`, `AWS_REGION=AWS_DEFAULT_REGION=us-west-2`. For a run that has finished, the
   same command records `COMPLETED_RECEIPTS` and exits.
5. Restart the watchers that were running (`watch_extra.py`, `watch_opd_evals.py`, `seed_pipeline.py`), each with
   `--launch --authorization TEXT`. They keep nothing in memory: every pass reads the plan directories again. Run one without
   `--launch` first to see what it would start.

Do not print `run.json` or `launch.log` while doing this: launch commands and logs can echo the job environment.

## Tests

No service is contacted: launch commands, S3, the Hub, the ScaleTrain SDK and the kubectl proxy are fakes.

```bash
cd <checkout>; export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl-distill-scripts
<main checkout>/.venv/bin/python -m pytest -q -p no:cacheprovider tests/special_standalone/test_rl_distill_qwen3_v2_*.py
```

| Test file | Covers |
|---|---|
| `test_rl_distill_qwen3_v2_rule.py` | `rule.py` on synthetic validation curves (best at the first grid step, ties, START per batch rank) and its sha256. |
| `test_rl_distill_qwen3_v2_plans.py` | Every planner, watcher and pool switch, run in pipeline order on a synthetic plan-directory tree, with named tests for what each wrote and started. Single cases: `--launch` without `--authorization` on every planner, watcher and switch; `--help`; launched runs and plans left as they are (by `launched_at` and by `state.json`); eval planners without `--launch` write nothing into the plan directories; an OPD-evals batch launched while its plan was being prepared, and either eval plan launched during the planner's launcher dry-run; watchers given a plan with `state.json` and no `launched_at`; `--group seeds` without `--only` / `--tag`; watchers and switches without `--launch`; a switch whose dry-run or cancel fails, and the authorization text it records; owner-only modes of the written files; the rule-eval and OPD plans and the 8B run through the real run board. |
| `test_rl_distill_qwen3_v2_supervisor.py` | `supervise_with_proxy.py` with the SDK modules stubbed (hooks installed on the tracked supervisor, status mapping), `kube_read.py` and `follow_proxy_log.py` against a fake proxy on a UNIX socket. |
| `test_rl_distill_qwen3_v2_code_archive.py` | `build_code_archive.py` on small tarballs. |
| `test_rl_distill_qwen3_v2_eval_index.py` | `eval_index/`: well-formed, no secret or home path, README tables agree with the files, rule plans list exactly the rule's steps. |

One comparison with a plan-directory script is opt-in, because it needs copies of files that are not in git: with
`QWEN3_V2_ORIGINALS=<dir>` (holding `qwen3-easymed-lrbatch-a-20261127/stage_code_archive.py`) and
`QWEN3_V2_R4_ARCHIVE=<local copy of the 4band-515c3d00 archive>`, the last test of the code-archive file compares
`build_code_archive.py` byte for byte with `stage_code_archive.py`. It is skipped otherwise. The comparison of the planners,
watchers and switches with their plan-directory originals was removed from the plans test on 2026-12-05, when the dry-run
changes listed below made the tools differ from the originals on purpose.

## Where each file comes from

| File | Plan-directory source (under `<plan root>/`) |
|---|---|
| `rule.py` | `qwen3-v2-tis-pareto-eval32-20261201/rule.py` (identical bytes) |
| `prepare_rule.py`, `watch_extra.py` | `qwen3-v2-tis-pareto-eval32-20261201/{prepare_rule.py, watch_extra.py}` |
| `eval_common.py` | the constants `prepare_rule.py` and the OPD-evals planner imported from `qwen3-v2-tis-pareto-eval32-20261201/prepare.py`, and the protocol block they read from `qwen3-all-eval32-20261105/jobs/q3-all32-easy-1-20261105/tasks.json` |
| `launch_opd.py`, `switch_pool.py` | `qwen3-v2-tis-opdrule-20261202/{launch_opd.py, switch_pool.py}` |
| `opd_recipe.py` | `qwen3-v2-icepop-20261109/opd_config.py` and `build()` of `qwen3-v2-tis-r3-20261112/watch_opd.py` / `qwen3-v2-tis-r4-20261120/watch_opd.py` |
| `prepare_opd_evals.py`, `watch_opd_evals.py`, `eval_switch.py` | `qwen3-v2-tis-opdrule-eval32-20261202/{prepare.py, watch.py, eval_switch.py}` |
| `prepare_rl_extreme_seeds.py`, `seed_pipeline.py`, `plot_seeds.py` | `qwen3-v2-tis-r4-extreme-seeds-20261201/{prepare_rl.py, pipeline.py, plot_seeds.py}` |
| `prepare_rl_smallrung.py` | `qwen3-v2-tis-smallrung-20261203/prepare_rl.py` |
| `prepare_rl_8b_extreme.py` | `qwen3-v2-tis-8b-extreme-20261203/prepare_rl.py` |
| `supervise_with_proxy.py`, `follow_proxy_log.py` | `qwen3-4b-prime-student-opd-20261105/{supervise_with_proxy.py, follow_proxy_log.py}` |
| `kube_read.py` | `local-api-monitor-20261104/rl_distill_kube_read.py` (the copy the supervisors import from `/tmp`) |
| `build_code_archive.py` | `qwen3-easymed-lrbatch-a-20261127/stage_code_archive.py` |
| `plan_dirs.py`, `run_board.py` | new: the paths the scripts had hard-coded, and the adapter to `analysis/run_board` |

The three RL planners stay three files: each has its own edits to the template run, and they share only the launch
boilerplate.

Plans made with these tools were last compared with the plans the plan-directory scripts make on the same inputs on
2026-12-05, before the changes of the second list below (the comparison in the plans test, since removed; its last run is
reported by the change that removed it and was not repeated for this file). They were equal, except:

- `authorization` holds the `--authorization` text; the scripts each had one fixed text (the request their first launch
  answered; the launched plan files and `run.json` records keep those).
- The scripts' watchers and pool switches act as soon as they are run, their pool switches cancel the job before they dry-run
  the new launch, and their planners rewrite the files of a launched run or batch when run again (the RL planners'
  `run.json`, `plan-b<N>.json` of the OPD evals, and a rule plan when given `--launch`). See the list at the top.
- `prepare_rule.py` orders an 8B run's tasks first. At the time of the comparison the scripts' table had no `8b` entry and
  they stopped there; the plan-directory script got the same entry on 2026-12-05 13:21 UTC (earlier version:
  `prepare_rule_pre_8b.py`).
- `doc` / `recipe` fields hold the docstrings, which were rewritten (`rule_doc` is unchanged).
- New supervisor commands name `supervise_with_proxy.py` of this folder, not the plan-directory copy
  (`QWEN3_V2_SUPERVISOR` restores the old path). Commands copied from a template run keep the template's path.
- `seed_pipeline.py` starts `launch_opd.py` with cwd = repo root (was the OPD plan directory); `eval_switch.py` restarts the
  supervisor with cwd = repo root (was one hard-coded checkout).
- Curves come from the tracked run board package; its parse cache is read from `QWEN3_V2_BOARD_CACHE_DIR` when it exists (the
  scripts read `<plan root>/run-board/parse_cache.json`). The cache only saves parsing time.
- `supervise_with_proxy.py` loads the supervisor and reads the SDK configuration in `install()`, called from its main guard,
  not at import. `kube_read.py`'s probe takes the job id as an argument and the socket from `RL_DISTILL_KUBE_SOCKET`.

Changed after that comparison (2026-12-05); these are not checked against the scripts:

- A dry `prepare_rule.py` / `prepare_opd_evals.py` writes its plan files into a temporary directory, not into the plan
  directory. Launched plans (`--launch`) are written as before.
- A rule plan or an OPD-evals batch also counts as launched when `<tag>/state.json` / `b<N>/state.json` exists, for the
  planners and for the watchers (`watch_extra.py`, `watch_opd_evals.py`, `seed_pipeline.py`, and the runs earlier batches
  cover in `prepare_opd_evals.py`). With `--launch`, `prepare_rule.py` and `prepare_opd_evals.py` check again directly
  before they write the plan file and stop when another launch has landed meanwhile (`plan <tag> was launched while it was
  being prepared`, `batch <N> was launched while this plan was being prepared`); `prepare_opd_evals.py` also checks before
  its first write. The task manifest and `dry-run.log` of the stopped attempt stay in the plan directory.
- `switch_pool.py` and `eval_switch.py` need `--authorization TEXT` with `--launch` and add it as `authorization` to the
  `pool_history` entry they write.
- `launch_opd.py` builds and dry-runs every run under its own id. It no longer creates and deletes
  `opd-runs/q3-opdt3-4b-<band>-mb<M>-to-1p7b-s42/`; a directory of that name is left alone. Run records, supervisor
  commands and `opd_plan.json` are unchanged.
- `prepare_rule.py --group seeds` needs `--only RUN_IDS --tag TAG`; the group-wide plan `rule-seeds` can no longer be made
  (the live rule-evals directory has no `plan-rule-seeds.json`).
- The watchers count a run directory without `state.json` (prepared, not launched) as unfinished; the scripts'
  `watch_extra.py` and `pipeline.py` read `state.json` unconditionally, so such a run fails their pass with
  `FileNotFoundError`.

`build_code_archive.py` gives the bytes `stage_code_archive.py` gave when `--changed` lists the data-prep file first (new
members take their owner and mtime from the first changed member; the script took them from the data-prep file). It does not
fill a dataset revision into the data-prep file, and it writes `code_archive.json` into `OUT_DIR`, not next to itself.

## Not verified

- The rule x32 evals of the Qwen3-8B extreme run were planned and run with the plan-directory script, not with this folder:
  the run finished on 2026-12-05 13:14 UTC (pod log: best validation on the 50-step grid 15.88% @1050),
  `plan-rule-extra-q3-8b-v2tis-extreme-mb32-g16-s42.json` (5 rule checkpoints: 100, 200, 400, 800, 1050; `EVAL_TP=1`, 4 GPUs,
  no `--allow-borrowing`) was launched 13:22 UTC and its job was `COMPLETED_RECEIPTS` at 14:50 UTC (plan directory read
  2026-12-05 20:37 UTC). `prepare_rule.py --group extra` of this folder has planned an 8B run only in the tests, on fakes.
- No launch made with this folder is on record: on 2026-12-05 04:09 UTC all 312 run records and eval plans of the
  `qwen3-v2-tis-*` plan directories named the plan-directory copy of the supervisor wrapper, which the OPD and eval
  planners here do not write by default. The two watchers running on the devbox at 04:21 UTC that day were the
  plan-directory originals (`watch.py` in the OPD-evals directory, `watch_extra.py` in the rule-evals directory). The
  evidence for the tools here is the tests. On 2026-12-05 20:37 UTC the count was 317 of 317, the 8B run, the 15 OPD
  students of the 4B mb16 teachers and the OPD-evals batches b21 to b28 were `COMPLETED_RECEIPTS`, and no supervisor or
  watcher of the v2 plan directories was running.

## Not in this folder

- The planners and follow-up scripts of the r3 / r4 sweeps themselves (`prepare_rl.py`, `prepare_small.py`, `extend_2000.py`,
  `continue_2000.py`, `regpu8.py`, `redicate.py`, `extend_r4.py`, `resume_reset.py`, `launch_easy_gate.py` and the watcher
  loops of `watch_opd.py` in the two plan directories), the r5 `veryhard` tools and the top-5 eval planners. Only what the
  files above import was taken from them.
- Superseded copies and one-off helpers in the source plan directories: `*_pre_*.py`, `chain.sh`, `chain_rule.sh`,
  `chain_seeds.sh`, `watch_serial.py`, `prio_guard.py`, the every-50-step grid planner
  (`qwen3-v2-tis-pareto-eval32-20261201/prepare.py`), the `-prev-*` and `ruleB-canceled-*` directories and `backups/`.
- Run directories, `run.json`, `state.json`, `launch.log`, pod logs and task manifests. They stay in the plan directories.
