# Progress Log

> Future W&B runs: organization `jwwei-carnegie-mellon-university-org`,
> team/entity `rl-distill`. See [W&B destination](docs/WANDB_DESTINATION.md).
> Resumes preserve the existing run's entity and history.

> Gemma 4 E2B/E4B distillation-vs.-RL planning, current artifact status, and the production runbook
> now live in [`docs/GEMMA4_RESULTS.md`](docs/GEMMA4_RESULTS.md) (was GEMMA4_DISTILL_VS_RL_EXPERIMENTS.md). That
> canonical document supersedes older Gemma 4 status statements in this chronological log.

> All Qwen3 math-suite scores (base / RL / off-policy / on-policy distillation, 1.7B and 4B students) in one place:
> [`docs/QWEN3_MATH_SUITE_RESULTS.md`](docs/QWEN3_MATH_SUITE_RESULTS.md), regenerated from S3 by `eval/summarize_qwen3_math_suite.py`.

> Minute-by-minute monitoring entries of 2026-11-01 to 2026-11-06 were moved verbatim to [`PROGRESS_LOG_ARCHIVE.md`](PROGRESS_LOG_ARCHIVE.md); the record entries of those days remain here. That file is separate from the "Archived entries" list at the end of this log.

> This log covers the math line (Qwen3, Gemma 4, EvoLM) on branch `main`. The synthetic-chess log (maze, sudoku, chess) lives on branch `jiahaoz`, at the same path `rl-distill-scripts/PROGRESS_LOG.md`.

A running log of experiments/work in this repo. Newest entries on top. Each entry records the goal,
what was run (config + exact scripts/data), results, and status, so work is resumable and auditable.

---






## 2026-12-05 20:50Z — Code cleanup: Qwen3 v2 pipeline, launch tooling, run board, paper plots and tests brought into git (done, not yet pushed)

- **Goal:** the user's request for the math line on `main`: the codebase up to date, clean, correct and well tested, no code
  bloat, the logs current, and a README that documents the important files and scripts. Until this work the Qwen3 v2 pipeline
  ran from uncommitted files of the main checkout, and the launch tooling, the run board and the paper figure scripts existed
  only in plan directories under `.scale_train_supervisors/` and in the untracked `plots/` folder.
- **Code ref:** branch `cleanup/main` on base `3251ee33` (main at `92b26078` plus the Gemma 4 few-shot commit), in a separate
  worktree; the main checkout and its plan directories were only read. Commit ids: the seven commits that follow `7ffed90f` on `main` (the worktree was fast-forwarded to it before committing). At the time
  of this entry the changes are uncommitted: 117 `git status` lines (48 modified, 69 untracked entries).
- **Sources of the numbers:** the cleanup's step reports (import, tests, tooling, run board, paper, docs, test matrix, review
  fixes) and the worktree itself. The reports are session files and are not in git; what this entry states from them is the
  record.
- **1. The v2 pipeline as the pods run it.** 87 files were copied from the main checkout at the same paths (37 modified tracked,
  50 untracked): trainer changes (`dapo/validation_early_stopping.py`, `dapo_ray_trainer.py`, `verl/trainer/ppo/ray_trainer.py`,
  the new `verl/utils/dataset/stateful_resume.py`, `verl/trainer/distillation/losses.py`), pod-side run-files and checkpoint
  code, the devbox launcher and supervisor, dataset builders, the off-policy distillation chain, analysis scripts, tests, docs
  and small figures. 81 were byte-identical to the main checkout at the import; the 6 others are the run-file below and five
  dated result docs that got a two-line status note.
  - Compared with S3: all 46 code archives under `s3://scale-ml/genai/rl-distill/code/` (34 named `qwen3-v2-*`, 12 others) were
    downloaded read-only, each file's sha256 equals the hash in its name, and every tar member was hashed and compared with the
    tree and with the HEAD blob. No single archive equals the tree. Archives named in the comparison:
    `qwen3-v2-resume-fixed-wandb-sync-4band-8b-wrapembed-0cc63a44` (the 8B run; 1,442 members, none that the tree lacks),
    `qwen3-v2-eval32-4band-c84189e5` (1,442 members, none that the tree lacks), `qwen3-v2-resume-fixed-wandb-sync-reshard-63379eeb`
    (the only archive with the tree's `utils/reshard_fsdp2_checkpoint.py`), `qwen3-v2-icepop-5band-3e54a21f` (the only one with the
    tree's v2 data-prep script, which pins dataset revision `7ee29444`), `qwen3-v2-eval32-5band-03f1fc0c` (the only one with the
    tree's `qwen3_eval_manifest.py`). The tree's bypass-mode `dapo_ray_trainer.py` and `losses.py` are in all 6 `qwen3-v2-icepop-*`,
    all 5 `qwen3-v2-offkl-opd-*` and 3 of the 4 `qwen3-v2-eval32-*` archives; the 12 `qwen3-v2-resume-fixed-*` RL archives carry
    HEAD's `losses.py`.
  - One line was added on top of the copies: line 611 of `scale_train/run_gemma4_pt_deepscaler_4of4strict_rl.sh` forwards
    `VERL_FSDP2_WRAP_EMBED_LM_HEAD` (default 1) to the Ray workers. It is byte-identical to line 593 of the 8B archive's run-file
    and stands between the same two neighbour lines; the main checkout does not have it.
  - Group "not in the v2 archives": `verl/utils/reward_score/math_verify.py` (per-worker memory limit, pool rebuild on timeout) and
    `verl/trainer/sft_trainer.py` (epoch-boundary resume), with their tests `test_math_verify_worker_limits_on_cpu.py` and
    `test_sft_epoch_resume.py`. All 34 `qwen3-v2-*` archives hold HEAD's version of both files. The tree's `math_verify.py` is in 1
    of the 46 archives (`rl-distill-zero8-v2-grader-limits-3e852f69`), the tree's `sft_trainer.py` in 2
    (`four-band-distill-resume-0a53eced`, `four-band-kl-sdpa-67988544`). Committing them changes the reward grader and the SFT
    trainer relative to what every v2 RL, OPD and eval pod ran.
- **2. New tracked folders.**
  - `scale_train/qwen3_v2/` (57 files: 21 Python files, `README.md`, and `eval_index/` with its README, 14 rule-eval plans and 20
    OPD-eval plans): the planners, watchers, pool switches, the checkpoint rule, the supervisor wrapper and the code-archive
    builder of the Qwen3 v2 TIS runs. Origin plan directories: `qwen3-v2-tis-pareto-eval32-20261201` (`rule.py`, identical bytes;
    `prepare_rule.py`, `watch_extra.py`), `qwen3-v2-tis-opdrule-20261202` (`launch_opd.py`, `switch_pool.py`),
    `qwen3-v2-icepop-20261109` with the `watch_opd.py` of `qwen3-v2-tis-r3-20261112` and `qwen3-v2-tis-r4-20261120`
    (`opd_recipe.py`), `qwen3-v2-tis-opdrule-eval32-20261202` (`prepare_opd_evals.py`, `watch_opd_evals.py`, `eval_switch.py`),
    `qwen3-v2-tis-r4-extreme-seeds-20261201` (`prepare_rl_extreme_seeds.py`, `seed_pipeline.py`, `plot_seeds.py`),
    `qwen3-v2-tis-smallrung-20261203` and `qwen3-v2-tis-8b-extreme-20261203` (`prepare_rl_smallrung.py`, `prepare_rl_8b_extreme.py`),
    `qwen3-4b-prime-student-opd-20261105` (`supervise_with_proxy.py`, `follow_proxy_log.py`), `local-api-monitor-20261104`
    (`kube_read.py`), `qwen3-easymed-lrbatch-a-20261127` (`build_code_archive.py`). New: `plan_dirs.py` (the paths the scripts had
    hard-coded, as `QWEN3_V2_*` settings) and `run_board.py` (adapter to the run board). `eval_index/` is a dated copy of the eval
    plan files through OPD-evals batch b20 (2026-12-04), with the checkout and home paths replaced by placeholders; later plans
    are only in the plan directories.
  - `analysis/run_board/` (16 files: 7 Python files, `README.md`, 7 templates, 1 snapshot): FLOPs of every checkpoint, the
    split-sample x32 scores, the Pareto panels and the board page. Origin: `<plan root>/run-board/`. The snapshot
    `snapshots/qwen3_v2_tis_20261204.json` was built 2026-12-04 23:54 UTC (123 of 123 RL rule evals, 32 RL runs, 52 OPD students);
    its panels are byte-identical to the Pareto data of the board page built from the plan-directory scripts at 22:52 UTC.
  - `paper/` (18 files: 10 Python files, `README.md`, 7 JSON snapshots, 1,172,381 bytes of JSON): the scripts that draw the
    paper's Section 4 and Section 5 figures and print Table 1. Origin: `plots/paper_scaling` and `plots/paper_results` of the main
    checkout (untracked). Against the originals, stdout was byte-identical for all nine commands, the eight PNGs byte-identical
    and the eight PDFs identical outside `/CreationDate`. `data/20m5b.json` was slimmed from 2,683,787 to 118,478 bytes; the other
    six snapshots are byte copies. `extract_snapshots.py` is new and cuts a snapshot out of a saved result page.
- **3. Behaviour of the tracked tooling versus the plan-directory originals.** The LIVE jobs still run the plan-directory
  originals: on 2026-12-05 04:09 UTC all 312 run records and eval plans of the `qwen3-v2-tis-*` plan directories named the
  plan-directory copy of the supervisor wrapper (317 of 317 at 20:37 UTC), and no launch made with the tracked folder is on
  record. The differences, each covered by a test in `test_rl_distill_qwen3_v2_plans.py`:
  - Launch gating: nothing is submitted, cancelled or uploaded without `--launch`, and `--launch` needs `--authorization TEXT`
    on every planner, watcher and pool switch; the text is stored in the launched `run.json` / plan file / `pool_history` entry.
    The originals had one fixed text each, and their watchers and pool switches acted as soon as they were run. Without
    `--launch` a watcher makes one pass and prints `WOULD RUN ...`; a pool switch dry-runs the new launch first and prints the
    job it would cancel (the originals cancelled before the dry-run).
  - Guards: a launched run, rule plan or OPD-evals batch (`launched_at` in its record, or a `state.json` in its job directory) is
    left as it is with or without `--launch`, and the watchers use the same rule; the originals rewrote the files of a launched
    run or batch when run again. `prepare_rule.py` and `prepare_opd_evals.py` check again directly before they write the plan
    file and stop when another launch landed meanwhile. A dry `prepare_rule.py` / `prepare_opd_evals.py` writes into a new
    temporary directory, not into the plan directory. `prepare_rule.py --group seeds` needs `--only RUN_IDS --tag TAG`.
    `launch_opd.py` builds and dry-runs every run under its own id and no longer creates and deletes a
    `opd-runs/q3-opdt3-*` directory. The watchers count a prepared, not launched run as unfinished (the originals' `watch_extra.py`
    and `pipeline.py` fail on it with `FileNotFoundError`). Written files are owner-only (`os.umask(0o077)`). Every tool takes
    `-h` / `--help`, except `kube_read.py`.
  - 8B table entry: `analysis/run_board/build.py` `CFG` has an `8b` entry `(4096, 36, 12288, 32, 8, 128)` and the task-order table
    of `prepare_rule.py` is `{'8b': 0, '4b': 1, '1p7b': 2}`, so the rule evals of an 8B run can be planned. The plan-directory
    script got the same entry on 2026-12-05 13:21 UTC.
  - Other: newly built supervisor commands name the tracked `supervise_with_proxy.py` (`QWEN3_V2_SUPERVISOR` restores the old
    path); curves come from the tracked run-board package; no script acts at import. Run board: paths and cache directory are
    arguments, the S3 client is created lazily on the default credential chain (the original used a fixed profile at import),
    `pareto_r3` has `--panels-json` and `--snapshot-json`, and `_prompt_batch` raises `KeyError` for a run without a record.
    Paper: a figure script without an output directory, or with one that starts with `-`, prints its docstring and exits 1.
  - Plans made by the tracked tools were compared file by file with the plans of the originals on the same synthetic inputs
    before the dry-run changes (44 passed, digests unchanged); that comparison was then removed from the tests, because the tools
    now differ from the originals on purpose. `scale_train/qwen3_v2/README.md` lists every difference.
- **4. Tests.** Command: the `Tests` block of `CLAUDE.md` (CPU only, no service contacted). Final result lines, 2026-12-05:
  - `.venv`: `884 passed, 10 skipped, 297 warnings in 214.66s (0:03:34)`.
  - `.venv-gemma4`: `886 passed, 4 skipped, 309 warnings in 245.02s (0:04:05)`.
  - Baseline, the same list on a pristine export of `92b26078` (without the 5 listed files that do not exist there): `.venv`
    `22 failed, 428 passed, 1 skipped`; `.venv-gemma4` `20 failed, 437 passed`. The failures were stale test fixtures (12 in
    `test_gemma4_distill_traces.py`, 4 in `test_full_vocab_distill_dataset.py`, 4 under `.venv` and 2 under `.venv-gemma4` in
    `test_gemma4_distill_logits_on_cpu.py`, 2 in `test_rl_distill_4bp_opd_followup.py`); they were fixed on the test side, with no
    xfail.
  - New test files for the new folders: 10 (`test_rl_distill_qwen3_v2_*.py` 5, `test_rl_distill_run_board_*.py` 2,
    `test_rl_distill_paper_*.py` 3). Launch commands, S3, the Hub, the ScaleTrain SDK and the kubectl proxy are fakes.
  - Skipped under `.venv` because they need `.venv-gemma4` (9 of the 10): the reshard test file (2 tests, torch 2.11), 3 Gemma 4
    router-replay tests, 2 Gemma 4 model tests in `test_gemma4_distill_logits_on_cpu.py`, the Qwen3-MoE router-replay module
    (transformers 5) and 1 token-suppression test (needs a venv without flash-attn). Skipped under `.venv-gemma4` because it has
    no matplotlib (3 of the 4): `test_rl_distill_paper_fits.py`, `test_rl_distill_paper_results.py` and the `plot_seeds` test of
    the plans file. Opt-in, skipped in both: 1 comparison in `test_rl_distill_qwen3_v2_code_archive.py` that needs a
    plan-directory script and a code archive that are not in git (`QWEN3_V2_ORIGINALS`, `QWEN3_V2_R4_ARCHIVE`). The per-file
    skip counts were taken at the previous full run (881 / 883 passed, same skip totals).
  - One intermittent failure was seen: `test_reshard_preserves_rank_identity_and_optimizer[2]` failed once under `.venv-gemma4`
    in a group run; 4 reruns of the same file list and 6 reruns of the file pair passed. Its cause is not verified; the test now
    shows the child process's stderr when it fails.
  - Outside the gate: 3 upstream test files (`test_multiturn_sft_dataset_on_cpu.py`, `test_rl_dataset_on_cpu.py`,
    `test_model_config_on_cpu.py`) give 11 failed, 3 passed in each venv; all 11 need model snapshots under `~/models/` that the
    devbox does not have.
- **5. Docs added or rewritten:** `rl-distill-scripts/README.md` (file and script tables, launch rules, test commands),
  `CLAUDE.md` (test commands with result lines, frozen interfaces, the separate-worktree rule), the new
  `docs/QWEN3_V2_TIS.md` (recipe as run, checkpoint rule, result tables regenerated from the snapshot), the READMEs of
  `scale_train/qwen3_v2/`, `scale_train/qwen3_v2/eval_index/`, `analysis/run_board/` and `paper/`, two-line status notes at the
  top of five dated result docs, and `.gitignore` rules for the folders left out below. A path check over the 7 documents found
  0 missing paths.
- **6. Log restructuring.** 263 monitoring entries dated 2026-11-01 21:52Z to 2026-11-06 16:33 UTC were moved verbatim, oldest
  first, to `PROGRESS_LOG_ARCHIVE.md` (5,359 lines): 249 from this log and 14 from the untracked log at the repository root.
  The 33 record entries of the old oldest-first block and 8 entries of the root log were put at their dates, 12 entries for
  experiments that had none were added (the newest is the 2026-12-04 23:20Z results entry), and 7 status lines were corrected.
  A line-by-line conservation check against the snapshot of the log passes. The main checkout's log is adopted by a three-way
  merge; entries it gained after the snapshot are kept.
- **7. Deliberately left out of git:** the untracked Gemma 4 / Gemma 3 launchers, queues, supervisors and data scripts of the
  main checkout (the import left out 59 Gemma entries; 3 of their test files were brought in afterwards because they test
  tracked code and pass); `rl-distill-scripts/docs-paper/`; the originals under `plots/` (37 entries; `paper/` holds the
  cleaned copies); `third_party/` (a nested clone); every plan directory under `.scale_train_supervisors/` with its run
  records, state files, pod logs and the planners of the r3 / r4 / r5 sweeps themselves; the code patch of the Qwen3-0.6B easymed
  phase A and its dataset builder; bulk JSON / CSV dumps under `figures/`; and all secrets (`.env`, launch logs, job configs).
  The greps of the added lines for Hugging Face, W&B, AWS, OpenAI-style and GitHub token shapes and private-key headers gave
  0 hits apart from the tests' own fake fixtures and patterns.
- **8. Not verified.**
  - Dataset revision pins: whether the tree's v2 data-prep script (revision `7ee29444`) yields the band files the 8B and
    eval32-4band pods used (their archives carry a different version of that file); whether `7ee29444` is still the head of the
    dataset repo; whether `7ee29444` equals `252cb245` on the four shared bands.
  - Deployment of the `math_verify.py` and `sft_trainer.py` changes: no v2 pod ran them (item 1). Whether the tree's
    `dapo_ray_trainer.py` and `losses.py` behave exactly like HEAD's with bypass mode off was not checked by a run.
  - No 8B x32 eval was run with the tracked tools: the rule x32 evals of the Qwen3-8B extreme run were planned and run with the
    plan-directory script; `prepare_rule.py --group extra` of the tracked folder has planned an 8B run only in tests, on fakes.
  - `analysis/run_board/build_tis_r5.py` has never been run since it was moved; only its run set is tested, with a fake W&B and S3.
  - No tracked planner, watcher, switch, page builder or launcher was run during the cleanup, live or dry; that they behave as
    documented rests on reading the code and on the tests. Nothing was run on a pod or GPU, so an end-to-end reproduction of a v2
    run from a fresh clone is not verified.
  - The 15-line in-pod reshard block of the `...-reshard-63379eeb` archive's run-file is not in the tree's run-file, so
    `utils/reshard_fsdp2_checkpoint.py` has no caller in git.
- **Open items handed to the owners (not changed):** `analysis/run_board/cmp_r3.py` does not look up OPD teachers in
  `qwen3-v2-tis-smallrung-20261203`, so the 15 students of the 4B mb16 teachers get teacher FLOPs 0 in a snapshot built now;
  the Qwen3-8B run is on no board panel; `scale_train/launch_st_job.py` run without arguments submits a job (frozen interface;
  `--dry-run` is the only safe probe); `st_config/Dockerfile.gemma4-trace` tests for a Gemma launcher that is not in git.
- **Status:** done, not yet pushed (the user approves the push).

## 2026-12-04 23:20Z — Qwen3 v2 TIS: results as of 2026-12-04 (rule x32 evals, smallest rung, extreme seeds, rule-teacher OPD vs RL, veryhard: final; 8B RL and 15 OPD runs: running)

- **Goal:** one place for the final numbers of the Qwen3 v2 TIS work launched between 2026-11-27 and 2026-12-04, whose own entries
  stop at "launched" or "running". A number that an existing entry already records in full is not repeated; that entry is named
  instead. All values were read on 2026-12-04 between 22:50Z and 23:20Z, and every table names its source.
- **Definitions:**
  - Bands are named as on the board: easy = dataset config `easy`, medium = `hard`, hard = `very_hard`, extreme = `extreme`. The
    x32 evals of easy and extreme carry dataset revision `252cb245`, those of medium and hard `c958fae5`. `veryhard` (table 5) is
    the separate r5 band at revision `7ee29444`.
  - val = `val-core/math/acc/mean@16` in %: 300 validation questions x 16 samples, every 10 steps in RL and every 5 steps in OPD.
  - x32 = offline eval of one checkpoint on the same 300 validation questions x 32 samples, in % (`mean_at_n` in the eval's
    `summary.json` on S3).
  - split = 2-fold split-sample estimate over the evaluated checkpoints of one run: the checkpoint that is best on samples 1-16 is
    scored on samples 17-32 and the reverse, and the two scores are averaged (`run-board/top5_r3.py`). It removes the upward bias
    of reporting the best of several checkpoints.
  - EF = 1e18 FLOPs of training compute up to that step (`flops` in the plan files). For an OPD student: the teacher's RL FLOPs up
    to the teacher checkpoint plus the OPD FLOPs up to the student's best-validation step.
  - Rule checkpoints (12-02 19:45Z entry; `qwen3-v2-tis-pareto-eval32-20261201/rule.py`): steps 100, 200, 400, ... for the smallest
    batch of a model and band and for the new smallest rung, 200, 400, 800, ... for the other batches, up to the run's optimal
    checkpoint (best validation on the 50-step grid), which is always included and is marked `*`.
- **Code** (archive names read from the plan files; all under `s3://scale-ml/genai/rl-distill/code/`): smallest rung and extreme
  seeds `qwen3-v2-resume-fixed-wandb-sync-4band-515c3d00...` (easy, extreme) and `qwen3-v2-resume-fixed-wandb-sync-0019fc7b...`
  (medium, hard); rule OPD `qwen3-v2-icepop-4band-cc2cc50c...` (easy, extreme) and `qwen3-v2-icepop-624a699f...` (medium, hard);
  x32 evals `qwen3-v2-eval32-4band-c84189e5...` (easy, extreme) and `qwen3-v2-eval32-275d89d1...` (medium, hard); veryhard RL
  `qwen3-v2-resume-fixed-wandb-sync-5band-86ca3d4c...`, veryhard OPD `qwen3-v2-icepop-5band-3e54a21f...`, veryhard evals
  `qwen3-v2-eval32-5band-03f1fc0c...`; 8B `...-4band-8b-wrapembed-0cc63a44...` (12-03 15:10Z entry).
- **Scripts and run locations** (plan dirs under `.scale_train_supervisors/`, local only): `qwen3-v2-tis-pareto-eval32-20261201/`
  (`rule.py`, `prepare_rule.py`, `watch_extra.py`, `plan-rule-{r3,r4}.json`, `plan-rule-seeds-*.json`, `plan-rule-extra-*.json`),
  `qwen3-v2-tis-smallrung-20261203/`, `qwen3-v2-tis-r4-extreme-seeds-20261201/`, `qwen3-v2-tis-opdrule-20261202/` (`launch_opd.py`,
  `opd_plan.json` with 64 runs, `opd-runs/`), `qwen3-v2-tis-opdrule-eval32-20261202/` (`plan-b1.json` to `plan-b20.json`),
  `qwen3-v2-tis-r5-veryhard-20261127/` (`runs/`, `opd-runs/`, `opd_plan.json`), `qwen3-v2-tis-r5-veryhard-eval32-topk-20261130/`
  (`plan-b1.json` to `plan-b10.json`), `qwen3-v2-tis-8b-extreme-20261203/`. The S3 location of every x32 eval is the `summary_uri`
  of its candidate in the plan file; the per-question, per-sample `grades.json` is next to it.

- **1. RL rule checkpoints of the 24 seed-42 group-16 runs: final** (the result of the 12-02 19:45Z entry). 92 checkpoints, each
  with an x32 eval: 53 new evals in the batches `rule-r4` (easy + extreme, 32 evals, completion receipt 2026-12-02 23:56Z) and
  `rule-r3` (medium + hard, 21 evals, receipt 2026-12-03 07:41Z), 39 reused from the earlier grid and top-5 evals. Cells are
  `step: x32 (EF)`. Source: steps, EF and each eval's S3 location from `plan-rule-r4.json` (44 checkpoints) and `plan-rule-r3.json`
  (48); x32 from the 92 `summary.json` objects downloaded from S3 on 2026-12-04.

| model | band | batch | rule checkpoints, `step: x32 (EF)` |
|---|---|---|---|
| 4B | easy | mb64 | 100: 82.90 (0.28); 200: 84.12 (0.47); 400: 86.00 (0.87); 550*: 86.23 (1.16) |
| 4B | easy | mb256 | 200: 86.02 (1.75); 400*: 88.22 (2.94) |
| 4B | easy | mb1024 | 200: 87.71 (6.27); 250*: 88.78 (7.32) |
| 4B | medium | mb64 | 100: 43.99 (0.40); 200: 49.80 (0.80); 400: 55.92 (1.72); 550*: 58.40 (2.48) |
| 4B | medium | mb256 | 200: 60.50 (4.04); 400: 66.65 (10.06); 500*: 67.74 (13.25) |
| 4B | medium | mb1024 | 200: 59.56 (12.83); 400: 62.86 (23.83); 450*: 64.10 (26.17) |
| 4B | hard | mb64 | 100: 18.82 (0.37); 200: 24.78 (0.89); 400: 35.98 (2.24); 800: 41.06 (6.34); 850*: 41.88 (6.98) |
| 4B | hard | mb256 | 200: 35.07 (4.14); 400: 44.44 (12.08); 450*: 45.47 (14.14) |
| 4B | hard | mb1024 | 200: 42.01 (20.31); 400: 49.31 (52.36); 800: 51.38 (112.13); 850*: 52.59 (119.05) |
| 4B | extreme | mb64 | 100: 5.07 (0.23); 200: 5.95 (0.45); 400: 6.82 (0.92); 800: 8.74 (2.29); 1100*: 10.21 (3.53) |
| 4B | extreme | mb256 | 200: 7.98 (1.91); 400: 11.89 (5.27); 800: 15.67 (13.88); 1050*: 16.56 (20.83) |
| 4B | extreme | mb1024 | 200: 9.52 (7.75); 400: 12.43 (18.71); 700*: 13.86 (37.28) |
| 1.7B | easy | mb128 | 100: 61.06 (0.24); 200: 66.04 (0.48); 400: 71.18 (0.93); 800: 73.53 (1.91); 1100*: 75.38 (2.86) |
| 1.7B | easy | mb512 | 200: 70.40 (1.72); 400: 74.01 (3.13); 550*: 73.38 (4.06) |
| 1.7B | easy | mb2048 | 200: 73.25 (6.59); 400: 75.49 (11.73); 650*: 76.61 (16.91) |
| 1.7B | medium | mb128 | 100: 20.86 (0.26); 200: 25.27 (0.54); 400: 31.21 (1.17); 800: 35.61 (2.51); 1050*: 36.59 (3.45) |
| 1.7B | medium | mb512 | 200: 30.57 (2.28); 400: 36.76 (5.12); 800: 42.17 (11.38); 950*: 42.21 (14.27) |
| 1.7B | medium | mb2048 | 200: 35.75 (9.28); 400: 40.90 (20.54); 800: 45.01 (43.49); 1100*: 44.85 (59.36) |
| 1.7B | hard | mb128 | 100: 7.73 (0.19); 200: 9.21 (0.40); 400: 11.96 (0.92); 800: 16.52 (2.55); 1250*: 17.57 (4.89) |
| 1.7B | hard | mb512 | 200: 10.34 (1.58); 400: 13.75 (3.67); 800: 18.19 (9.49); 1150*: 19.66 (16.49) |
| 1.7B | hard | mb2048 | 200: 13.25 (7.08); 400: 16.97 (18.48); 800: 22.17 (47.77); 1350*: 25.11 (85.97) |
| 1.7B | extreme | mb128 | 100: 2.27 (0.14); 200: 3.36 (0.26); 400: 4.03 (0.51); 800: 4.49 (1.13); 1600: 5.16 (2.67); 1950*: 5.98 (3.42) |
| 1.7B | extreme | mb512 | 200: 3.33 (1.03); 400: 4.72 (2.04); 800: 7.11 (4.27); 1100*: 7.70 (6.00) |
| 1.7B | extreme | mb2048 | 200: 4.55 (4.18); 400: 6.06 (9.19); 700*: 7.43 (17.96) |

- **2. Smallest group-16 rung, 4B mb16 and 1.7B mb32 (launch entry 12-03 15:40Z): final.** 8 runs
  `q3-4b-v2tis-<config>-mb16-g16-s42` and `q3-1p7b-v2tis-<config>-mb32-g16-s42`, plan dir `qwen3-v2-tis-smallrung-20261203/`, all
  submitted 2026-12-03 15:19Z. All 8 ended by early stopping (patience 15; 30 on extreme) and have completion receipts between
  2026-12-04 00:16Z and 09:23Z. Their 31 rule checkpoints were x32-evaluated by `watch_extra.py`, one batch `rule-extra-<run>` per
  run, receipts 2026-12-04 00:36Z to 10:07Z. With them the board counts 123 / 123 rule evals (92 + 31). Source: the three
  validation columns from the runs' pod logs, parsed with the regular expressions of `run-board/build.py` (the run-board cache has
  no rows for this plan dir); steps and EF from the 8 `plan-rule-extra-*.json`; x32 from the 31 `summary.json` objects.

| run | val at step 0 | best val @ step | last step | rule checkpoints, `step: x32 (EF)` |
|---|---|---|---|---|
| 4B easy mb16 | 45.50 | 85.40 @660 | 810 | 100: 78.54 (0.080); 200: 79.64 (0.137); 400: 83.91 (0.264); 700*: 84.52 (0.421) |
| 4B medium mb16 | 19.79 | 57.10 @580 | 730 | 100: 41.84 (0.098); 200: 46.77 (0.213); 400: 54.00 (0.557); 600*: 55.54 (0.988) |
| 4B hard mb16 | 9.54 | 33.58 @360 | 510 | 100: 17.83 (0.096); 200: 21.18 (0.200); 350*: 33.57 (0.524) |
| 4B extreme mb16 | 3.48 | 9.02 @610 | 910 | 100: 4.61 (0.061); 200: 6.66 (0.119); 400: 6.96 (0.238); 700*: 8.08 (0.425) |
| 1.7B easy mb32 | 32.31 | 70.19 @620 | 770 | 100: 60.00 (0.064); 200: 63.14 (0.128); 400: 67.77 (0.246); 700*: 69.67 (0.435) |
| 1.7B medium mb32 | 9.62 | 30.04 @610 | 760 | 100: 18.82 (0.067); 200: 21.79 (0.137); 400: 27.16 (0.279); 700*: 29.39 (0.495) |
| 1.7B hard mb32 | 4.17 | 14.54 @930 | 1080 | 100: 6.46 (0.047); 200: 9.26 (0.101); 400: 10.42 (0.249); 800*: 14.17 (0.673) |
| 1.7B extreme mb32 | 1.83 | 4.75 @730 | 1030 | 100: 2.39 (0.036); 200: 3.28 (0.073); 400: 3.64 (0.145); 800*: 4.43 (0.282) |

  Every rule checkpoint of this rung is below 1 EF. The comparison with the next rung (table 1) is already recorded: the 12-04
  19:20Z entry gives the 4B medium and 4B extreme cases, and the 12-04 10:10Z entry gives the effect on the 1.7B RL frontier below
  1 EF.

- **3. Extreme seeds 42 / 43 / 44 (launch: 12-01 20:30Z entry): final.** Reruns of 4B mb64 and 1.7B mb128 on extreme with
  `DATA_SEED` 43 and 44, otherwise identical to seed 42 (cap 2,000 steps, patience 30); plan dir
  `qwen3-v2-tis-r4-extreme-seeds-20261201/`, run ids `q3-4b-v2tis-extreme-mb64-g16-s<43|44>` and
  `q3-1p7b-v2tis-extreme-mb128-g16-s<43|44>`, submitted 2026-12-01 20:20Z. Completion receipts on 2026-12-03: 4B seed 43 00:22Z, 4B
  seed 44 02:49Z, 1.7B seed 44 06:18Z, 1.7B seed 43 10:45Z. Their 22 rule checkpoints were x32-evaluated in four batches
  (`rule-seeds-*`, receipts 2026-12-03 02:57Z to 11:24Z). Source: seed 43 / 44 validation from the runs' pod logs, seed 42
  validation from `run-board/parse_cache.json`; steps and EF from `plan-rule-seeds-*.json` (seeds 43 / 44) and `plan-rule-r4.json`
  (seed 42); x32 from the `summary.json` objects. The seed-42 rows repeat table 1 with three decimals of EF, for comparison.

| run | val at step 0 | best val @ step | last step | rule checkpoints, `step: x32 (EF)` |
|---|---|---|---|---|
| 4B mb64 seed 42 | 2.94 | 10.88 @1010 | 1310 | 100: 5.07 (0.228); 200: 5.95 (0.450); 400: 6.82 (0.915); 800: 8.74 (2.293); 1100*: 10.21 (3.526) |
| 4B mb64 seed 43 | 3.65 | 11.96 @1160 | 1460 | 100: 5.38 (0.229); 200: 6.38 (0.470); 400: 7.72 (0.944); 800: 10.08 (2.097); 1150*: 11.18 (3.619) |
| 4B mb64 seed 44 | 2.96 | 11.12 @870 | 1440 | 100: 5.10 (0.219); 200: 5.74 (0.418); 400: 6.75 (0.878); 800: 9.94 (2.292); 850*: 10.43 (2.476) |
| 1.7B mb128 seed 42 | 2.02 | 6.71 @1890 | 2000 (cap) | 100: 2.27 (0.137); 200: 3.36 (0.262); 400: 4.03 (0.509); 800: 4.49 (1.131); 1600: 5.16 (2.672); 1950*: 5.98 (3.418) |
| 1.7B mb128 seed 43 | 1.85 | 7.94 @1900 | 2000 (cap) | 100: 2.91 (0.139); 200: 2.52 (0.269); 400: 3.54 (0.537); 800: 5.52 (1.130); 1600: 7.00 (2.676); 1900*: 7.34 (3.385) |
| 1.7B mb128 seed 44 | 1.92 | 6.62 @1460 | 1760 | 100: 2.30 (0.137); 200: 3.28 (0.260); 400: 3.80 (0.528); 800: 4.92 (1.142); 1600: 5.72 (2.738); 1750*: 6.03 (3.085) |

  x32 at the optimal checkpoint for seeds 42 / 43 / 44: 4B mb64 10.21 / 11.18 / 10.43; 1.7B mb128 5.98 / 7.34 / 6.03. The seed
  runs are kept off the seed-42 Pareto panels of the board. Which seed the paper uses is an open decision (below).

- **4. Rule-teacher OPD students (4B -> Qwen3-1.7B base, 32 prompts/step, 250 steps) against 1.7B RL: final** (launch: 12-02
  21:45Z entry; seed-teacher runs: 12-02 22:45Z and 12-03 06:05Z entries). 52 students: 39 new runs from the seed-42 4B rule
  checkpoints, the 3 earlier runs reused for an identical teacher (`q3-opdt3-4b-hard-mb64-to-1p7b-s42`,
  `q3-opdt3-4b-very_hard-mb256-to-1p7b-s42`, `q3-opdt3-4b-extreme-mb256-to-1p7b-s42-s42t1050`) and 10 new runs from the rule
  checkpoints of the 4B mb64 extreme seed-43 and seed-44 reruns. The 49 new runs
  (`q3-opdr-4b-<config>-mb<M>[-s<seed>]-t<N>-to-1p7b`, plan dir `qwen3-v2-tis-opdrule-20261202/`) have completion receipts between
  2026-12-03 02:34Z and 2026-12-04 05:23Z. The top 3 validation checkpoints of each student have an x32 eval, 155 evaluated
  checkpoints in total: 146 evals ran in batches b1 to b20 of `qwen3-v2-tis-opdrule-eval32-20261202/` (last receipt 2026-12-04
  07:49Z); the 9 checkpoints of the 3 reused runs keep their results from the earlier top-5 evals (6 in
  `qwen3-v2-tis-r3-eval32-topk-20261118/`, 3 in `qwen3-v2-tis-r4-eval32-topk-20261120/`, per their `summary_uri`).
  - Headline (already in the 12-04 19:20Z entry, with the three closest students): 0 of 52 students are ahead of 1.7B RL by more
    than 2 paired SE; RL is ahead by more than 2 paired SE in 20 of 52 (easy 6 of 8, medium 5 of 10, hard 3 of 12, extreme 6 of 22).
  - Method of the comparison: for each student, RL = the seed-42 1.7B RL rule checkpoints of the same band (tables 1 and 2) with
    EF <= the student's total EF. Both sides are split estimates (student: over its evaluated checkpoints; RL: over those rule
    checkpoints). The difference is taken per question over the 300 validation questions; SE is the standard error of its mean.
    The seed-43 and seed-44 teacher students are also compared with the seed-42 RL runs. Flags use the unrounded values.
  - Teacher column: 4B run (batch, seed) and rule step. The teacher's own x32 is in table 1 (seed 42) or table 3 (seeds 43 / 44).
  - Source: total EF, OPD - RL, SE and flag from the launching session's output `opd_vs_rl.txt` (session scratchpad, written
    2026-12-04 19:16Z with the run-board modules `cmp_r3`, `pareto_r3`, `top5_r3`; not recomputed for this entry). Best val and
    split were recomputed on 2026-12-04 from `plan-b1.json` to `plan-b20.json` and the 155 `grades.json` objects on S3 with the
    `top5_r3.py` definition.
  - One student (extreme, teacher mb256 @200) has 2 evaluated checkpoints; all others have 3.

| band | 4B teacher | total EF | student best val @ step | student x32 split | OPD - RL +- paired SE | beyond 2 SE |
|---|---|---|---|---|---|---|
| easy | mb64 s42 @100 | 0.34 | 67.08 @110 | 66.71 | -1.1 +- 0.7 | |
| easy | mb64 s42 @200 | 0.62 | 68.62 @250 | 67.33 | -2.3 +- 0.8 | RL ahead |
| easy | mb64 s42 @400 | 1.00 | 70.35 @190 | 69.72 | -1.5 +- 0.8 | |
| easy | mb64 s42 @550 | 1.31 | 70.48 @205 | 69.36 | -1.8 +- 0.8 | RL ahead |
| easy | mb256 s42 @200 | 1.86 | 70.27 @170 | 68.64 | -2.5 +- 0.8 | RL ahead |
| easy | mb256 s42 @400 | 3.06 | 72.04 @180 | 71.32 | -4.1 +- 1.0 | RL ahead |
| easy | mb1024 s42 @200 | 6.40 | 71.92 @205 | 70.65 | -4.7 +- 1.0 | RL ahead |
| easy | mb1024 s42 @250 | 7.45 | 72.62 @195 | 71.65 | -3.7 +- 1.0 | RL ahead |
| medium | mb64 s42 @100 | 0.57 | 27.02 @205 | 26.44 | -2.9 +- 0.9 | RL ahead |
| medium | mb64 s42 @200 | 0.90 | 29.79 @115 | 28.51 | -0.9 +- 0.8 | |
| medium | mb64 s42 @400 | 1.99 | 33.98 @240 | 32.06 | +0.9 +- 0.8 | |
| medium | mb64 s42 @550 (reused run) | 2.80 | 35.94 @235 | 34.45 | -1.2 +- 1.0 | |
| medium | mb256 s42 @200 | 4.40 | 36.31 @225 | 35.23 | -1.4 +- 1.1 | |
| medium | mb256 s42 @400 | 10.48 | 39.31 @215 | 37.77 | +1.2 +- 1.0 | |
| medium | mb1024 s42 @200 | 13.07 | 36.40 @250 | 35.10 | -7.1 +- 1.1 | RL ahead |
| medium | mb256 s42 @500 | 13.68 | 39.71 @190 | 39.41 | -2.8 +- 1.2 | RL ahead |
| medium | mb1024 s42 @400 | 24.05 | 37.83 @220 | 36.33 | -5.4 +- 1.2 | RL ahead |
| medium | mb1024 s42 @450 | 26.41 | 38.96 @235 | 38.33 | -3.4 +- 1.2 | RL ahead |
| hard | mb64 s42 @100 | 0.57 | 10.44 @185 | 9.60 | -0.8 +- 0.5 | |
| hard | mb64 s42 @200 | 1.05 | 11.81 @155 | 11.21 | -3.0 +- 0.7 | RL ahead |
| hard | mb64 s42 @400 | 2.52 | 15.02 @190 | 13.86 | -0.3 +- 0.7 | |
| hard | mb256 s42 @200 | 4.54 | 15.94 @235 | 14.96 | -1.6 +- 0.7 | RL ahead |
| hard | mb64 s42 @800 | 6.67 | 16.94 @170 | 15.62 | -1.9 +- 0.9 | RL ahead |
| hard | mb64 s42 @850 | 7.46 | 17.29 @235 | 16.99 | -0.6 +- 0.9 | |
| hard | mb256 s42 @400 | 12.67 | 19.88 @250 | 18.84 | +0.7 +- 0.9 | |
| hard | mb256 s42 @450 (reused run) | 14.63 | 19.77 @220 | 18.52 | +0.3 +- 0.9 | |
| hard | mb1024 s42 @200 | 20.68 | 18.71 @185 | 17.96 | -1.7 +- 1.0 | |
| hard | mb1024 s42 @400 | 52.95 | 21.71 @250 | 20.66 | -1.5 +- 1.1 | |
| hard | mb1024 s42 @800 | 112.82 | 24.00 @245 | 23.54 | -1.6 +- 1.4 | |
| hard | mb1024 s42 @850 | 119.70 | 23.60 @215 | 23.03 | -2.1 +- 1.4 | |
| extreme | mb64 s44 @100 | 0.24 | 4.06 @30 | 3.26 | -0.0 +- 0.3 | |
| extreme | mb64 s43 @100 | 0.28 | 3.96 @60 | 3.28 | +0.3 +- 0.2 | |
| extreme | mb64 s42 @100 | 0.39 | 4.08 @200 | 3.55 | -0.9 +- 0.4 | RL ahead |
| extreme | mb64 s44 @200 | 0.44 | 4.38 @30 | 3.83 | -0.6 +- 0.4 | |
| extreme | mb64 s42 @200 | 0.60 | 3.88 @185 | 3.52 | -0.9 +- 0.4 | RL ahead |
| extreme | mb64 s43 @200 | 0.65 | 4.46 @215 | 3.85 | -0.6 +- 0.4 | |
| extreme | mb64 s43 @400 | 1.00 | 4.88 @70 | 4.24 | -0.2 +- 0.4 | |
| extreme | mb64 s44 @400 | 1.03 | 4.38 @175 | 3.71 | -0.7 +- 0.4 | |
| extreme | mb64 s42 @400 | 1.07 | 4.35 @180 | 3.88 | -0.6 +- 0.4 | |
| extreme | mb256 s42 @200 | 2.16 | 4.21 @250 | 3.90 | -0.5 +- 0.3 | |
| extreme | mb64 s43 @800 | 2.31 | 5.31 @115 | 5.18 | +0.8 +- 0.5 | |
| extreme | mb64 s42 @800 | 2.47 | 4.79 @160 | 4.58 | +0.2 +- 0.4 | |
| extreme | mb64 s44 @800 | 2.53 | 5.25 @220 | 4.96 | +0.5 +- 0.5 | |
| extreme | mb64 s44 @850 | 2.73 | 5.48 @195 | 5.19 | +0.0 +- 0.7 | |
| extreme | mb64 s42 @1100 | 3.71 | 5.17 @115 | 4.40 | -1.6 +- 0.7 | RL ahead |
| extreme | mb64 s43 @1150 | 3.94 | 6.19 @200 | 5.72 | -0.3 +- 0.7 | |
| extreme | mb256 s42 @400 | 5.56 | 5.96 @195 | 5.50 | -1.6 +- 0.7 | RL ahead |
| extreme | mb1024 s42 @200 | 7.87 | 5.35 @120 | 4.61 | -3.1 +- 0.8 | RL ahead |
| extreme | mb256 s42 @800 | 14.23 | 7.23 @195 | 6.54 | -1.2 +- 0.8 | |
| extreme | mb1024 s42 @400 | 19.00 | 6.19 @225 | 5.95 | -1.8 +- 0.8 | RL ahead |
| extreme | mb256 s42 @1050 (reused run) | 21.42 | 8.21 @250 | 7.36 | -0.3 +- 0.9 | |
| extreme | mb1024 s42 @700 | 37.59 | 7.21 @225 | 6.96 | -0.7 +- 0.8 | |

- **5. `veryhard` band, TIS r5 (launch entry 11-27 05:40Z; OPD and evals: 11-30 00:30Z entry): 5 RL runs final, 3 RL runs stopped,
  OPD and evals final.** RL runs `q3-<1p7b|4b>-v2tis-veryhard-mb<M>-g16-s42`, plan dir `qwen3-v2-tis-r5-veryhard-20261127/`, all
  submitted 2026-11-27 05:46Z; group 16, LR 1e-6, seed 42, cap 2,000 steps, patience 30. The user stopped 1.7B mb8192, 4B mb1024
  and 4B mb4096 on 2026-12-01 21:19Z (`STOP` files 21:19:11Z, 21:19:20Z, 21:19:27Z; no completion receipt). x32 evals: batches b1
  to b10 of `qwen3-v2-tis-r5-veryhard-eval32-topk-20261130/`, 80 evals, receipts 2026-11-30 03:50Z to 2026-12-01 15:13Z: the top 5
  validation checkpoints of each finished 1.7B run (RL and OPD) and the 13 and 17 checkpoints of 4B mb64 and 4B mb256 listed in
  the 11-30 entry. The three stopped runs have no x32 eval. FLOPs of the veryhard runs were not read for this entry. Source:
  validation from `run-board/parse_cache.json`; the cache lacks the devbox outage of 11-28 to 11-30, so the bests of 1.7B mb128
  and 4B mb64 come from `plan-b1.json` / `plan-b2.json` and the 11-30 entry; the cache also ends before the last validations of
  the three stopped runs, which were read from their pod logs. x32 and split recomputed from `plan-b*.json` and the 80
  `grades.json` objects. Receipts and stops from `monitor.log` and the `STOP` mtimes. Three values of this table are already in
  the 11-30 entry (1.7B split 11.3 and 16.0; 4B mb64 x32 22.07 @1390) and are repeated only to keep the table whole.

| RL run | val at step 0 | best val @ step | end | x32 at the best-val checkpoint | split (checkpoints) |
|---|---|---|---|---|---|
| 1.7B mb128 | 2.69 | 12.60 @1660 | finished; receipt seen 11-30 00:25Z after the outage; last step not verified | 11.71 | 11.30 (5) |
| 1.7B mb512 | 2.54 | 15.83 @1820 | reached the 2,000-step cap; receipt seen 11-30 00:25Z | 15.25 | 16.00 (5) |
| 1.7B mb2048 | 2.15 | 17.23 @1150 | early stop at 1450; receipt 11-30 14:14Z | 17.36 | 17.36 (5) |
| 1.7B mb8192 | 2.23 | 18.06 @770 | stopped by the user 12-01 21:19Z; last validation 17.27 @830 | none | none |
| 4B mb64 | 5.25 | 23.40 @1390 | finished; receipt seen 11-30 00:25Z after the outage; last step not verified | 22.07 | 22.00 (13) |
| 4B mb256 | 5.44 | 34.19 @1230 | early stop at 1530; receipt 11-30 03:44Z | 33.68 | 33.86 (17) |
| 4B mb1024 | 5.35 | 32.02 @1570 | early stop at 1110 (31.5 @810), continued 11-30 01:34Z, stopped by the user 12-01 21:19Z; last validation 31.21 @1790 | none | none |
| 4B mb4096 | 5.25 | 32.00 @800 | stopped by the user 12-01 21:19Z; last validation 31.25 @870 | none | none |

  veryhard OPD, 4B -> Qwen3-1.7B base, 250 steps, 7 runs (`opd_plan.json`; ids `q3-opdt5x4-...` at 128 prompts/step and
  `q3-opdt5-...` at 32), all with completion receipts:

| 4B teacher | prompts/step | best val @ step | x32 at the best-val checkpoint | split (5 checkpoints) | completion receipt |
|---|---|---|---|---|---|
| mb64 @1390 | 128 | 10.94 @220 | 10.46 | 10.34 | 11-30 12:01Z |
| mb1024 @810 | 128 | 13.23 @230 | 12.80 | 13.56 | 11-30 12:26Z |
| mb256 @1230 | 128 | 15.52 @245 | 15.46 | 15.46 | 12-01 12:13Z |
| mb64 @920 | 32 | 10.10 @245 | 9.35 | 9.62 | 11-30 16:03Z |
| mb64 @920 | 128 | 11.06 @245 | 10.50 | 10.20 | 11-30 16:52Z |
| mb64 @1480 | 32 | 10.23 @215 | 8.89 | 10.16 | 11-30 17:32Z |
| mb64 @1480 | 128 | 11.12 @215 | 10.21 | 9.57 | 11-30 17:38Z |

  The best OPD student (split 15.46, teacher 4B mb256 @1230) is above 1.7B RL mb128 (11.30) and below 1.7B RL mb512 (16.00) and
  mb2048 (17.36); this is not a compute-matched comparison. The five students of the 4B mb64 teacher are between 9.57 and 10.34 for
  all three teacher steps and both prompt batches. Never launched: OPD from 4B mb256 @810 / @1150 and a refresh from 4B mb1024
  @1570. The OPD watcher and the eval watcher were stopped on 2026-12-02 21:38Z (`STOP_OPD_WATCHER`, `STOP_WATCHER`).

- **6. Qwen3-8B extreme mb32 (launch entry 12-03 15:10Z): running, no final number.** Run `q3-8b-v2tis-extreme-mb32-g16-s42`, job
  `job_dc8ojb5l7kn008daeq0g`, submitted 2026-12-03 15:24Z; its supervisor is alive. Pod log at 2026-12-04 23:14Z: step 979 of the
  2,000-step cap; val at step 0 4.52; best val 15.38 @970, which is also the newest logged validation (early-stopping state at
  step 980: 1 miss, patience 30); best on the 50-step grid 14.85 @900. Earlier readings: 14.1 @610 (12-04 10:10Z entry) and 14.7
  @890 at 19:53Z (launching session). No x32 eval exists yet: `watch_extra.py` (heartbeat 23:05Z, `todo 1`) launches the rule evals
  when the run finishes. Its EF was not read. Source: the run's pod log and `monitor.log`, the process list.

- **Still running at 2026-12-04 23:16Z (no result recorded here):**
  - the 8B run of section 6;
  - the 15 OPD students from the 4B mb16 rule teachers (12-04 19:20Z entry; `q3-opdr-4b-<config>-mb16-t<N>-to-1p7b`, submitted
    19:20Z to 19:55Z): 15 supervisors alive, no completion receipt, last logged steps between 49 and 196 of 250. The OPD eval
    watcher (heartbeat 23:12Z: 15 runs unfinished, no batch running) evaluates their top 3 checkpoints when they finish.
- **Open decisions (user), unchanged:** the extreme seed convention (seed 42 on both sides or the best seed on both sides; 12-04
  10:10Z entry); whether the `veryhard` band stays in the paper (its board, artifact `VwMuDBxtSqAtNEzE6igjdY`, was last published
  2026-12-01 18:06Z).
- **Status:** sections 1 to 5 are final. Still to add when the runs finish: the 8B run's final validation, rule x32 and EF; split
  and OPD - RL for the 15 mb16-teacher students.
- **Sources:** this log's entries of 11-27 05:40Z, 11-30 00:30Z, 12-01 20:30Z, 12-02 19:45Z, 12-02 21:45Z, 12-03 15:10Z, 12-03
  15:40Z, 12-04 10:10Z and 12-04 19:20Z; the plan files named in each section; `summary.json` and `grades.json` objects of the x32
  evals on S3 (read-only downloads on 2026-12-04); `run-board/parse_cache.json`; `monitor.log` first and `COMPLETED_RECEIPTS` lines,
  `STOP` mtimes and validation lines of the pod logs in the run dirs; the launching session's `opd_vs_rl.txt` and its session
  digest (items 0b to 4, 7 and 9 to 15).

## 2026-12-04 19:20Z — OPD from the new smallest 4B rung (4B mb16 rule teachers, 15 runs, 1x)

- **Why:** paired comparison of all 52 rule-teacher OPD students vs the final 1.7B RL frontier (incl. the new smallest rung): 0 / 52
  OPD > RL by > 2 paired SE, 20 / 52 RL > OPD; closest: medium mb256 @400 +1.2 +- 1.0, mb64 @400 +0.9 +- 0.8, extreme seed-43 @800
  +0.8 +- 0.5. The new 4B mb16 teachers reach mb64-level x32 at 3-5x less RL compute (medium 54.0 @0.56 EF vs 55.9 @1.7;
  extreme 8.1 @0.42 vs 8.7 @2.3), so OPD from them is the best remaining chance to move OPD left of RL.
- **Runs:** every 4B mb16 rule checkpoint -> 1.7B at 1x (easy 100/200/400/700, medium 100/200/400/600, hard 100/200/350,
  extreme 100/200/400/700): `launch_opd.py --smallrung`; ids `q3-opdr-4b-<band>-mb16-t<N>-to-1p7b`; 10 borrowing true / 5 false.
  Top-3 x32 student evals via the OPD eval watcher (restarted). No 4x (user: 1x only).
- **Status:** running.

## 2026-12-04 10:10Z — status: rule OPD complete, smallest rung complete

- **Rule OPD (49 runs, 1x):** all trained and top-3 x32 evaluated (all four bands); student-eval watcher exited.
- **Smallest group-16 rung (4B mb16, 1.7B mb32 x 4 bands):** all 8 finished and rule-x32 evaluated (`watch_extra.py` ->
  `plan-rule-extra-*`); on the board's RL Pareto panels as a 4th batch size (board: 123 / 123 rule evals).
  It raises the RL frontier sharply below ~1 EF (e.g. 1.7B medium +6-8 pts at 0.3-0.5 EF; 1.7B extreme 4.4 at 0.28 EF), removing the
  earlier low-compute OPD "wins" on extreme; seed-43 OPD @800 stays +0.5-0.8 at ~2.3 EF (within seed noise).
- **Extreme seeds:** all 4 reruns + all 10 seed-teacher OPD students evaluated (12-03).
- **8B extreme mb32:** training (step ~620, best val 14.1 @610); rule evals launch automatically when it finishes.
- **Open decisions (user):** extreme seed convention (seed 42 vs best seed both sides); 4B mb16 rule teachers for OPD.

## 2026-12-03 15:40Z — new smallest group-16 rung: 4B mb16, 1.7B mb32 (all 4 bands, launched)

- **Why:** the group-4 rung (4B mb16 g4, 1.7B mb32 g4) beats the smallest group-16 runs by 1.3-2x in validation below ~1 EF in every
  cell, so dropping it understates the RL frontier at low compute (and flatters OPD there). User 12-03: rerun that rung with group 16
  (batch-only change, no group-size confound).
- **Runs (8):** `q3-{4b-..-mb16,1p7b-..-mb32}-g16-s42` x easy / medium (`hard`) / hard (`very_hard`) / extreme. Each copies the cell's
  smallest group-16 run (4B mb64 / 1.7B mb128; r4 runs for easy / extreme, r3 for medium / hard) and changes only the prompt batch
  (4B: 2 prompts / step, minibatches of 1 prompt = 16 responses; 1.7B: 4 / 2 = 32), ids / prefixes, and cap 2000. GPUs / borrowing /
  patience as the template (4B 4 GPUs false; 1.7B 2 GPUs, easy false, others true; patience 15, extreme 30).
- **Script:** `.scale_train_supervisors/qwen3-v2-tis-smallrung-20261203/prepare_rl.py`. Next: rule x32 evals (smallest rung, start 100) and
  optionally 4B mb16 rule teachers for OPD.
- **Status:** done.
  All 8 runs ended by early stopping, completion receipts 2026-12-04 00:16Z to 09:23Z; their 31 rule checkpoints were
  x32-evaluated by 2026-12-04 10:07Z. Numbers: "Qwen3 v2 TIS: results as of 2026-12-04" entry (12-04 23:20Z), section 2. OPD from
  the 4B mb16 rule teachers: 12-04 19:20Z entry (running).

## 2026-12-03 15:10Z — Qwen3-8B extreme TIS RL at mb32 (launched)

- **Goal (user 12-03):** an 8B RL run on the v2 `extreme` band at minibatch 32 with the same settings as the r4 TIS runs.
- **Config:** copied from `q3-4b-v2tis-extreme-mb64-g16-s42` (TIS, LR 1e-6 + 20 warmup, group 16, 2 minibatches per rollout step,
  val300 x16 every 10 steps, early stop patience 30, cap 2000, seed 42, pin 252cb245, packed_fused). Only: model Qwen3-8B-Base
  @ 49e3418f; 4 prompts x 16 = 64 responses per step in 2 minibatches of 32; execution-only memory layout of the launcher's 8B
  profile (KV 16 GiB, weight-sync bucket 4096 MB, packed token budgets 32768). 4 GPUs, borrowing false.
- **Code:** r4 archive with `run_qwen3_v2_optimized_rl.sh` allow-listing Qwen3-8B-Base (commit 92b26078) ->
  `code/qwen3-v2-resume-fixed-wandb-sync-4band-8b-990fa4d8...tar.gz`. (A malformed first repack `...-8b-98dbbb06...tar.gz` was also
  uploaded; unused, not deleted.)
- **Scripts:** `.scale_train_supervisors/qwen3-v2-tis-8b-extreme-20261203/prepare_rl.py`; run id `q3-8b-v2tis-extreme-mb32-g16-s42`.
- **Correction (12-03):** the rule-OPD eval reuse for extreme mb256 pointed at the @990-teacher OPD run; fixed to the @1050 run
  (`...-s42-s42t1050`): top-3 split 7.4 at 21 EF vs 1.7B RL 7.7 (the 8.1 reported earlier was the @990 run).
- **Attempt 1 failed at step 0** (first fused log-prob pass): with the untied 8B head, `lm_head` is its own FSDP2 unit and the
  Triton fused kernel reads `self.lm_head.weight` outside that unit's forward -> fp32 weight vs bf16 hidden states. Fix (attempt 2,
  15:45Z): the archived RL run-file forwards `VERL_FSDP2_WRAP_EMBED_LM_HEAD` to the Ray workers (default 1, unchanged for other runs;
  `qwen3-v2-tis-8b-extreme-20261203/wrap_embed.patch`, applied to the archive only - the repo copy of the run-file has other people's
  uncommitted edits) and the run sets it to 0 (embed / lm_head in the root unit, as for tied models). Archive
  `...-8b-wrapembed-0cc63a44...tar.gz`; attempt-1 files in `runs/attempt1-fp32-lmhead-*`.
- **Status:** running (attempt 2).

## 2026-12-03 06:05Z — priority for the extreme seed-teacher OPD runs and their x32 evals

- **User 12-03:** prioritize the new extreme seed-teacher OPD runs (4B mb64 seed 43 / 44 rule teachers -> 1.7B) and their evals.
- Non-seed rule-OPD runs queued on borrowing false were moved to borrowing true, so the false (non-preemptible) queue holds the seed runs.
- `qwen3-v2-tis-opdrule-20261202/prio_guard.py`: any seed-teacher run back in QUEUED on borrowing true is moved to borrowing false.
- OPD top-3 eval watcher: each finished seed-teacher run gets its own borrowing-false 4-GPU batch at once (`prepare.py --only`), polls
  every 5 min. Board: `cmp_r3._seed_runs` gives seed-teacher OPD runs their teacher RL FLOPs (they were plotted without them).
- Interim extreme numbers (x32, rule checkpoints): 4B mb64 seed 42 / 43 / 44 @800 = 8.7 / 10.1 / 9.9, best-val ckpt 10.2 / 11.2 / (850 pending).

## 2026-12-02 22:45Z — eval jobs in parallel, pool switching, seed pipeline

- **User 12-02:** evals no longer one job at a time (4 GPUs per job, not too many); be proactive on borrowing false vs true.
- Borrowing true was the faster pool tonight (19/19 rule-OPD runs started vs 6/20 on false): the 14 queued borrowing-false rule-OPD runs
  were moved to borrowing true (`qwen3-v2-tis-opdrule-20261202/switch_pool.py`: stop supervisor, cancel queued job by id, archive
  supervisor files to `prev-noborrow-<ts>/`, relaunch).
- RL rule evals: `rule-r3` launched directly on borrowing true next to `rule-r4` (chain scripts stopped); `prepare_rule.py --borrow`.
- OPD top-3 eval watcher rewritten for parallel batches (≥ 6 finished runs per dataset group or the group's tail; ≤ 4 jobs; `--borrow`).
- Extreme seed reruns: `qwen3-v2-tis-r4-extreme-seeds-20261201/pipeline.py` — when each finishes, rule x32 evals
  (`prepare_rule.py --group seeds --only <run>`) and, for the 4B mb64 seeds, rule-teacher OPD at 1x (`launch_opd.py --seed <run>`).

## 2026-12-02 21:45Z — rule-teacher OPD (39 runs, 1x) + top-3 x32 student evals; off-rule and 4x OPD stopped

- **OPD:** every 4B rule checkpoint is an OPD teacher into 1.7B base: 42 teachers, 3 reuse an identical existing 1x run (medium mb64 @550,
  hard mb256 @450, extreme mb256 @1050) -> 39 new runs, 1x (32 prompts/step) only, 250 steps, recipe of the r3 / r4 OPD watchers;
  alternating borrowing false (20) / true (19). Ids `q3-opdr-4b-<band>-mb<M>-t<N>-to-1p7b`.
  Script `.scale_train_supervisors/qwen3-v2-tis-opdrule-20261202/launch_opd.py`.
- **Student x32:** top 3 validation checkpoints per run, 2-fold split-sample; batches per dataset pin as runs finish, one 4-GPU
  borrowing-false job at a time: `.scale_train_supervisors/qwen3-v2-tis-opdrule-eval32-20261202/{prepare.py,watch.py}`.
- **Seeds:** the 4 extreme small-batch seed reruns get the same RL rule x32 evals (`prepare_rule.py --group seeds`, `chain_seeds.sh`,
  after rule-r3 and once all 4 finish); kept off the seed-42 Pareto panels.
- **Stopped:** the 8 off-rule checkpoint-teacher OPD runs (12-02 19:05Z entry; jobs cancelled) and their eval watcher; idle veryhard
  OPD / eval watchers (STOP files). No 4x OPD from here on.
- **Status:** done.
  All 39 runs and the 10 seed-teacher runs added on 12-03 have completion receipts (2026-12-03 02:34Z to 2026-12-04 05:23Z). The
  top-3 x32 student evals ran in batches b1 to b20 (last receipt 2026-12-04 07:49Z). The 4 seed reruns finished on 12-03 and
  their rule evals are done. Result: 0 of 52 students ahead of 1.7B RL by more than 2 paired SE (12-04 19:20Z entry); per-student
  table: "Qwen3 v2 TIS: results as of 2026-12-04" entry (12-04 23:20Z), sections 3 and 4.

## 2026-12-02 19:45Z — x32 evals switched to the paper checkpoint rule

- **Rule** (`.scale_train_supervisors/qwen3-v2-tis-pareto-eval32-20261201/rule.py`; user 2026-12-02): for every group-16 seed-42 run
  (4B mb64/256/1024, 1.7B mb128/512/2048; easy / medium / hard / extreme) take steps 100, 200, 400, ... (smallest batch) or
  200, 400, 800, ... (middle / largest) up to the run's optimal checkpoint = best validation among the 50-step grid checkpoints, plus
  that checkpoint. 92 rule checkpoints; 39 already had x32 (all 22 for 4B medium/hard from the grid batch; others from the grid / top-5
  evals) and are reused. 0.6B dropped from scope.
- **Evals:** `prepare_rule.py --group r4|r3` → `rule-r4` (easy + extreme, 32 tasks, 4B first; launched 19:40Z) then `rule-r3`
  (medium + hard, 21 tasks) via `chain_rule.sh`. The every-50-steps chain (`chain.sh`) was stopped and the running `4b-r4` grid
  batch (job_dc85likb358g07nkde3g) cancelled; its finished summaries are kept and reused.
- **Board:** `pareto_r3.py` reads `plan-rule-*.json` (frontier over rule checkpoints only); 4B rule checkpoints are listed as the OPD teachers.
- **Status:** done.
  `rule-r4` finished 2026-12-02 23:56Z and `rule-r3` 2026-12-03 07:41Z (completion receipts); all 92 rule checkpoints have an x32
  eval. Table: "Qwen3 v2 TIS: results as of 2026-12-04" entry (12-04 23:20Z), section 1. Rule evals added later: extreme seeds on
  12-03 (22 checkpoints), smallest rung on 12-04 (31 checkpoints; board 123 / 123); those of the 8B run are pending.

## 2026-12-02 19:05Z — OPD into 1.7B from cheaper 4B r3 teacher checkpoints (picked on the x32 grid)

- **Goal:** in every 4B→1.7B OPD run, total cost is dominated by the teacher's RL FLOPs (OPD itself is 0.2–2.9 EF), so test whether
  cheaper teacher checkpoints, nearly as good on the every-50-steps x32 grid, move OPD onto (or past) the 1.7B RL frontier.
- **Runs (8, launched 12-02 ~19:00Z, borrowing false, 2 GPUs each):** medium band (`hard`) teacher 4B mb256 @250 (x32 65.3, 5.5 EF) and
  @350 (67.1, 8.5 EF); hard band (`very_hard`) teacher 4B mb1024 @300 (47.9, 36 EF) and @450 (51.1, 60 EF); each at 32 (1×) and 128 (4×)
  prompts/step. Recipe identical to the r3 OPD watchers (250 steps, val x16 every 5 steps); teacher = `global_step_<N>/actor/huggingface`.
  Ids `q3-opdt3{,x4}-4b-<band>-mb<M>-to-1p7b-s42-s42t<N>`.
- **Scripts:** `.scale_train_supervisors/qwen3-v2-tis-r3-opdckpt-20261202/launch_opd.py` (run dirs + `opd_plan.json` there);
  x32: `.scale_train_supervisors/qwen3-v2-tis-r3-opdckpt-eval32-20261202/{prepare.py,watch.py}` — top-5 split-sample, one 4-GPU
  borrowing-false job, launched automatically once all 8 finish. Board: `build_tis_r3.py` adds these as extra OPD points
  (`_opd_runs_with_ckpt`), `top5_r3.EVDS` includes the new eval dir.
- **Also 12-02:** 4B mb64 extreme seed reruns peak 11.2 (s43, still rising: 12.0 @1160) / 11.1 (s44) vs s42 10.9 — seed spread ~1 pt,
  far below the ~6-pt gap to mb256. 1.7B mb128 reruns track s42. Veryhard RL (1.7B mb8192, 4B mb1024 / mb4096) stopped by the user 12-01 ~21:20Z.
- **Status:** stopped, no result.
  All 8 runs were cancelled on 2026-12-02 21:38Z at the user's request (`STOP` in every run dir, 21:38:58Z); 5 were in progress
  and 3 still queued, and none has a completion receipt. The eval watcher was stopped at the same time; no x32 eval of these runs
  was launched. Superseded by the rule-teacher OPD runs (12-02 21:45Z entry).

## 2026-12-01 20:30Z — old TIS sweep: all-checkpoint Pareto x32 evals + extreme small-rung seed reruns

- **Goal:** the RL vs OPD comparison used one point per run (best validation). Plateaus mean earlier checkpoints can sit on the
  compute-performance Pareto frontier, both for the 1.7B RL curve and as cheaper 4B OPD teachers. Group-4 rung dropped from the
  1.7B/4B comparison.
- **Selection: fixed grid, every 50 steps** (50, 100, ... up to each run's last step) of the g16 seed-42 runs, independent of
  validation so the methods are one sentence; frontier at compute C = split-sample estimate over grid checkpoints with FLOPs <= C.
  Extreme 4B mb64 / 1.7B mb128 held back for the seed reruns. (A validation-based near-frontier rule was launched first and
  cancelled after 15 min: `ruleB-canceled-20261201/`; a log-spaced top-3 rule, 636 ckpts, was rejected as too many.)
- **Evals** (`.scale_train_supervisors/qwen3-v2-tis-pareto-eval32-20261201/prepare.py --group r3|r4 --size 4b|1p7b`): 4B first
  (user). 4b-r3 = medium + hard (pin c958fae5, 93 tasks) on one 4-GPU borrowing-false job `job_dc7j30kb358g07nkcp8g`; `chain.sh`
  then runs 4b-r4 (easy + extreme, pin 252cb245, 77 tasks), 1p7b-r3, 1p7b-r4, one job at a time.
- **Board:** `run-board/pareto_r3.py` + `pareto_r3_tpl.html` adds an all-checkpoint section to the TIS board (artifact
  5mJzsXRcAjfgfcdZnV5KoM): every x32-evaluated RL checkpoint at its own FLOPs, split-sample frontier at each budget, OPD split
  points, 4B teacher-candidate table.
- **Extreme reruns** (`.scale_train_supervisors/qwen3-v2-tis-r4-extreme-seeds-20261201/`): 4B mb64 g16 and 1.7B mb128 g16 with
  DATA_SEED 43, 44, otherwise identical to seed 42 (2000-step cap, patience 30; 4B borrowing false, 1.7B true). Launched 20:20Z.
- **Next:** new 4B → 1.7B OPD runs from frontier teacher checkpoints once the 4B x32 results are in.

## 2026-11-30 00:30Z — r5 veryhard: 4B → 1.7B OPD at 128 prompts/step; supervisors restored after devbox reboot

- **OPD (user 11-29):** every finished 4B veryhard teacher → Qwen3-1.7B base, **128 prompts per step** (= the smallest veryhard
  1.7B RL minibatch, mb128; same as r3/r4 "x4"), **always 250 steps**, otherwise the r4 OPD recipe unchanged. No 32-prompt run (user:
  no mb32 rung on veryhard, it is unstable). Run ids `q3-opdt5x4-4b-veryhard-mb<N>-to-1p7b-s42`; S3 `qwen3-v2-tis-r5-veryhard-20261127/opd-{checkpoints,artifacts}`.
  - Watcher: `.scale_train_supervisors/qwen3-v2-tis-r5-veryhard-20261127/watch_opd.py` (reads teacher completion from S3 `run_outcome.json`).
  - Code: r4 OPD archive + the same 3 `veryhard` patches as the r5 RL archive → `code/qwen3-v2-icepop-5band-3e54a21f…` (same 1,719 entries;
    pod data prep verified locally). Env diffed against an r4 x4 OPD run: only band, teacher, ids/paths differ.
  - Launched 00:13Z from 4B mb64 (best 23.4 @1390) and 4B mb1024 (31.5 @810, early-stopped 1110).
- **Ops:** the 11-28 devbox reboot killed all r5 supervisors (last log 11-27 22:05) and wiped `/tmp/rl_distill_kube_read.py` + its read-only
  kubectl proxy (`/tmp/rl-distill-kube-ro-20261104/api.sock`), which `supervise_with_proxy.py` imports — restored from
  `local-api-monitor-20261104/`. The 4 live RL runs were re-supervised with `--initial-job-id` (adopted, no duplicates); the 4 finished ones
  recorded COMPLETED_RECEIPTS. RL jobs kept training throughout.
- **Board:** `run-board/build_tis_r5.py` now backfills validation / FLOP rows from W&B and early-stop state from S3 (pod-log gap during the
  outage). https://claude.ai/artifact/VwMuDBxtSqAtNEzE6igjdY
- **4B mb1024 continued (user 11-30 01:34Z):** early-stopped at 1110 on a one-off 31.5 @810 (neighbours ~29.8) while its last three
  validations were 30.7 / 31.3 / 31.4. Resumed from 1110 to the 2000 cap with `EARLY_STOPPING_RESET_PATIENCE_AT_STEP=1110` (patience 30,
  best 31.5 @810 kept) via `qwen3-v2-tis-r4-20261120/resume_reset.py <run dir> 1110 --launch`; run_complete.json → run_complete.step1110-earlystop.json,
  phase-1 files in `runs/<id>/phase1-earlystop1110/`. Its OPD run (teacher step 810) continues; if the best moves, add a refresh OPD run.
- **×32 evals (user 11-30 03:09Z):** top-5 validation checkpoints of every finished r5 veryhard 1.7B student run (RL + OPD), same rule /
  protocol / split-sample headline as r3/r4; 4B teachers not evaluated. Queue `.scale_train_supervisors/qwen3-v2-tis-r5-veryhard-eval32-topk-20261130/`
  ({prepare.py, watch_batches.py}; S3 `qwen3-v2-tis-r5-veryhard-eval32-topk-20261130`). Eval archive `code/qwen3-v2-eval32-5band-03f1fc0c…` = r4 eval archive
  + `qwen3_eval_manifest.py` approving revision 7ee29444 and band `veryhard` (mirrored in the repo; manifest tests pass; validator checked
  against the real veryhard validation file). Batch 1 (job_dc6ehikb358g08dcsj0g, 4 GPUs borrowing false): 1.7B mb128 @1660/1760/1630/1670/1520,
  mb512 @1820/1900/1860/1840/1920. Later batches launch automatically as runs finish.
  - Batch 2 (user 11-30 03:26Z, job_dc6epofjmf2g089osr6g, parallel to b1): 4B mb64 teacher, top 5 (1390/1480/1490/1460/1370) + around step 900
    (~3.2 EF; 880/890/900/910/920) + around 1390 (1360/1380/1400), via `EXTRA` in prepare.py. Question: is the step-900 teacher (val 22.6)
    really ~1 pt below the best (23.4) on ×32?
  - **Result:** no. ×32 mean 880–920 = 22.1 (21.5–22.4, pass@32 72–78%) vs 1360–1400 = 22.0 (21.7–22.2, pass@32 67–71%); 1460–1490 = 22.6.
    The 23.4 @1390 validation was a lucky draw (×32 22.07). 1.7B split-sample: mb512 16.0, mb128 11.3.
  - Batch 3 (user 11-30 05:46Z, job_dc6grgcb358g08dcsj8g): 4B mb256 (finished 1530, early stop; best 34.2 @1230), 17 ckpts: top 5
    (1230/1530/1150/1180/1380), around best (1220/1240/1260), earlier peaks on the 4B val-vs-log-FLOPs frontier (350/450/530/710/810/900
    with 890/910, 1090).
- **OPD from chosen 4B mb64 teacher checkpoints (user 11-30 05:50Z):** step 920 (best ×32 in the ~3.2 EF window: 22.4, pass@32 78%) and
  step 1480 (best later ×32: 22.6), each at 32 and 128 prompts/step, 250 steps, watch_opd recipe otherwise. `launch_opd_ckpt.py TEACHER STEPS --launch`
  (teacher = global_step_N/actor/huggingface; ids `q3-opdt5{,x4}-4b-veryhard-mb64-to-1p7b-s42-s42t{920,1480}`; appended to opd_plan.json).
  - User 11-30 06:00Z: run these on **borrowing false**. The 4 borrowing-true jobs were still queued (no checkpoints) and were cancelled by
    id; old dirs in `opd-runs-canceled-borrow-true-20261130/`. Relaunched with `--no-borrow` (2 GPUs each, same ids / S3 / W&B ids).
  - User 11-30 06:20Z reversed: back to **borrowing true**. The 4 borrowing-false jobs were cancelled by id (pods confirmed gone, no
    checkpoints yet), dirs archived in `opd-runs-moved-borrow-false-20261130/`, relaunched without `--no-borrow`.
- **RL status 11-30 00:25Z:** done 1.7B mb128 12.6 @1660, mb512 15.8 @1820 (cap 2000), 4B mb64 23.4 @1390, mb1024 31.5 @810; running
  1.7B mb2048 / mb8192, 4B mb256 (34.2 @1230) / mb4096.
- **Final status (added 2026-12-04):** everything in this entry is finished or stopped. RL: 4B mb256 finished 11-30 03:44Z (early
  stop at 1530) and 1.7B mb2048 11-30 14:14Z (early stop at 1450); 1.7B mb8192, 4B mb1024 (the continuation; best 32.0 @1570) and
  4B mb4096 were stopped by the user 12-01 21:19Z. OPD: all 7 runs finished, receipts 11-30 12:01Z to 12-01 12:13Z. x32: batches
  b1 to b10 done, 80 evals, last receipt 12-01 15:13Z. The OPD watcher and the eval watcher were stopped 12-02 21:38Z. No refresh
  OPD from 4B mb1024 @1570 was launched. Numbers: "Qwen3 v2 TIS: results as of 2026-12-04" entry (12-04 23:20Z), section 5.

## 2026-11-27 20:23Z — Qwen3-0.6B easymed learning rate x batch sweep, phase A (20 runs; stopped 21:32Z the same day, no results kept)

- **Goal:** test whether the batch size x learning rate scaling law measured on synthetic chess RL (branch `jiahaoz`) transfers to
  an LLM math setting: Qwen3-0.6B-Base, verl DAPO with token TIS, every run at the same rollout budget. Phase A = 5 learning rates x
  4 small batch sizes to 262,144 rollouts. Phase B (every batch size at the best two rates) was to follow only on the user's go and
  was never started.
- **Dataset:** `JWei05/DeepScaleR-EasyMed-Qwen3-30B-A3B-Base-20k` (public), revision `f9f86d9170bae5e75c82c379f4c73c41f5294e30`,
  manifest sha256 `1c48d0d4ea0e599f297decaa7205a590742aa8171d9cf20c10f712a5b4df9207`. Pool = the 23,174 DeepScaleR questions that
  Qwen3-30B-A3B-Base solved 2 to 8 times out of 8 (original 8-sample grades, no resample); 20,300 taken by SHA-256 rank (selection
  seed 42), of which 300 are validation (validation seed 43) and 20,000 train. It is not disjoint from the v2 bands at pin `252cb245`:
  2,578 train questions are in v2 `easy` train and 2,595 in v2 `medium` train; none are in v2 `hard` or `extreme`. Builder
  `data/build_deepscaler_qwen3_30b_easymed.py` (untracked file of the live main checkout only; not in git); local build
  `/mnt/efs/jasonwei/verl/data/deepscaler_qwen3_30b_easymed_2to8_20k_20261127` (`manifest.json` holds the counts above). The Hub
  files were verified byte-identical to the local build before launch.
- **Config (20 runs):** template = TIS r3 run `q3-0p6b-v2tis-hard-mb256-g16-s42`: `Qwen/Qwen3-0.6B-Base` @
  `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, TIS + PPO clip 0.2 / 0.28, token TIS cap 2, group 16, 2 optimizer minibatches per
  rollout step, 1 PPO epoch, response cap 8,192 tokens, overlong buffer 2,048, temperature 1, `packed_fused`, seed 42, 1 GPU,
  borrowing true. Changed against the template:
  - band `easymed` (`DIFFICULTY_DATASET=easymed`);
  - learning rate in {7.1e-7, 1e-6, 1.41e-6, 2e-6, 2.83e-6};
  - optimizer minibatch in {64, 128, 256, 512} responses, so a rollout step is 128 / 256 / 512 / 1,024 responses (8 / 16 / 32 / 64
    prompts x 16) and `TOTAL_TRAINING_STEPS` = 262,144 / (2 x minibatch) = 2,048 / 1,024 / 512 / 256;
  - early stopping off;
  - validation (300 questions x 16 samples) at step 0 and at the steps where the rollout count reaches 4,096, 6,144, 8,192, 12,288,
    16,384, 24,576, 32,768, 49,152, 65,536, 98,304, 131,072, 196,608 and 262,144 (`VALIDATION_STEPS`, e.g.
    `32:48:64:96:128:192:256:384:512:768:1024:1536:2048` for minibatch 64);
  - `VALIDATION_HF_EXPORTS=True` (weights-only export at every validation step).
  The learning-rate warmup `ACTOR_LR_WARMUP_STEPS=20` was inherited from the template unchanged; this is why the sweep was stopped.
- **Code:** S3 archive
  `s3://scale-ml/genai/rl-distill/code/qwen3-v2-resume-fixed-wandb-sync-4band-easymed-valsteps-2615f91b822110ff97d47776dbc9fb7ab4a5628b9a26239d49d8f0d036fc8281.tar.gz`
  (6,149,255 bytes, uploaded 2026-11-27 20:20Z, 1,721 entries) = the r4 RL archive `...-4band-515c3d00...` (1,719 entries) +
  `code_diff_vs_r4.patch` (345 lines). The patch adds `dapo/validation_schedule.py` and
  `tests/special_standalone/test_rl_distill_validation_schedule.py` and changes `rl-distill-scripts/dapo_ray_trainer.py`,
  `rl-distill-scripts/full_checkpoint_s3.py`, `rl-distill-scripts/data/prepare_deepscaler_qwen3_30b_difficulty_v2_rl_data.py`,
  `rl-distill-scripts/scale_train/run_gemma4_pt_deepscaler_4of4strict_rl.sh` and
  `tests/special_standalone/test_rl_distill_gemma4_difficulty_matrix.py`. It introduces:
  - `VALIDATION_STEPS`: a ':'-separated list of global steps that replaces `test_freq` (log-spaced validation);
  - `VALIDATION_HF_EXPORTS`: at each validation step the trainer saves a rolling checkpoint with HF weights and keeps only the
    weights at `<checkpoint prefix>/hf_exports/global_step_N/` (`full_checkpoint_s3.upload_hf_export`); the final step is a
    permanent save;
  - band `easymed` with the pinned dataset revision.
  **This trainer change is deliberately not in the repository.** It exists only in `code_diff_vs_r4.patch` in the plan dir and in the
  S3 archive above. On 2026-12-04 the main working tree has no `VALIDATION_STEPS`, `VALIDATION_HF_EXPORTS`, `validation_schedule` or
  `easymed` in `dapo/`, `rl-distill-scripts/*.py`, `rl-distill-scripts/scale_train/*.sh` or `tests/`. The staging tree
  `/tmp/easymed_sweep` no longer exists. CPU suite on the staged tree before launch: 236 passed, 2 failures that predate the patch
  (`test_borrowing_fallback_requires_verified_cancellation`).
- **Scripts (local only):** `.scale_train_supervisors/qwen3-easymed-lrbatch-a-20261127/`: `prepare_rl.py` (writes `plan.json` and the
  run dirs and dry-runs every launch command; `--launch` starts the supervisors), `stage_code_archive.py`, `check_pod_data_prep.py`,
  `janitor_rolling.sh`, `LAUNCH_NOTES.md`, `plan.json`, `code_archive.json`, `code_diff_vs_r4.patch`. One supervisor per run through
  `qwen3-4b-prime-student-opd-20261105/supervise_with_proxy.py`.
- **Runs:** 20, ids `q3-0p6b-em-lr<7p1e7|1e6|1p41e6|2e6|2p83e6>-mb<64|128|256|512>-s42`, all submitted 2026-11-27 20:23:09Z to
  20:23:12Z. S3 `s3://scale-ml/genai/rl-distill/qwen3-easymed-lrbatch-a-20261127/{checkpoints,artifacts}/<run>`; W&B entity
  `rl-distill`, project `DAPO`, run id `<run>-20261127`. 10 runs started training (pod logs exist for 10 run dirs); 10 never left
  the queue.
- **Stop:** at 21:23Z the warmup was found to be counted in rollout steps, not optimizer updates: `ACTOR_LR_WARMUP_STEPS=20` with 2
  optimizer updates per step is 40 updates, and the warmup ends after 2,560 / 5,120 / 10,240 / 20,480 rollouts at minibatch 64 / 128
  / 256 / 512. The small budgets of the larger batches would have been scored at reduced learning rates, which biases exactly the
  budgets where the best batch size is fitted. The chess sweeps use a 10-update warmup. User, 21:31Z: stop and use the 10-update
  warmup. `STOP` files were written in all 20 run dirs at 21:32:08Z to 21:32:09Z and `STOP_JANITOR` at 21:32:09Z; the launching
  session reported all 20 pods gone at 21:34Z. No supervisor of this sweep is running on 2026-12-04. The `state.json` files were
  never updated after the stop (8 say IN_PROGRESS, 12 QUEUED) and are not a liveness signal.
- **Results:** none kept. The captured pod logs end at steps 2 to 19 (19 and 18 at minibatch 64, 12 and 11 at 128, 4 to 6 at 256, 2
  to 3 at 512), before the first scheduled validation of every run, and contain no validation after step 0. Step-0 validation of
  the 10 started runs: 7.40% to 8.19% mean@16 on the 300 easymed validation questions (the same base model each time, so the spread
  is validation noise). S3 on 2026-12-04: only `checkpoints/<run>/rolling/` for 6 runs (rolling checkpoints between step 5 and step
  20, newest pointer written 21:33:44Z); no `hf_exports/`, no permanent checkpoint and no `artifacts/` prefix for any run. The
  rolling janitor's last pass was 21:27Z (it had pruned 12 objects for each of two runs). These leftover rolling checkpoints were
  not deleted. Whether any W&B run holds more than the step-0 validation: not verified.
- **Status:** stopped 2026-11-27 21:32Z; not relaunched; relaunch undecided as of 2026-12-04. Options put to the user at 21:35Z, no
  choice recorded: (a) first a sampling-only comparison of Qwen2.5-0.5B, Qwen2.5-1.5B and Qwen3-0.6B base on the 300 easymed
  validation questions (16 samples; starting pass@1, response length, boxed fraction); (b) relaunch as planned with
  `ACTOR_LR_WARMUP_STEPS=5` (= 10 optimizer updates; an env change only, no new code archive) in a fresh plan dir with new S3
  prefixes and W&B ids; (c) the same with a 4k response cap. A relaunch needs the S3 archive above or the patch applied to a tree
  that has the r4 RL code. A "Qwen3-0.6B math, phase A" section was added to the chess scaling page (artifact
  `GThxRm9GDZXrJFHT53C6kC`, version 189) by a scratchpad script `math_block.py`; its current state is not verified.
- **Sources:** plan dir files `LAUNCH_NOTES.md`, `plan.json`, `code_archive.json`, `code_diff_vs_r4.patch`, `janitor.log`, `STOP` /
  `STOP_JANITOR` mtimes, `runs/*/monitor.log`, `runs/*/pod-logs/` (validation and step lines only); the dataset `manifest.json`;
  non-recursive S3 listings of the code archive and of the run prefix on 2026-12-04; the launching session's transcript of
  2026-11-27 20:26Z to 21:35Z (stop reason, pod confirmation, options a / b / c); `grep` of the main working tree.

## 2026-11-27 05:40Z — dataset `veryhard` + TIS r5 group-16 ladders on it (launched 05:46Z; 5 runs finished, 3 stopped 2026-12-01)
- Why (user): extreme (whole 0/8 pool) has few informative prompts (g16 mixed-group fraction 0.2-0.45 vs 0.35-0.8 on hard 1/8), a non-monotone batch ladder and big seed gaps. 61% of extreme questions were never solved by the 30B in 24 samples; trained 1.7B still gets 3-5% on them (vs 8-12% on the >=1/16 ones, which carry 58-72% of correct samples).
- Dataset: v2 config `veryhard` = original 0/8, then >=1/16 on the 16-sample resample (seed 1042; 3,633 with a gold answer), the 3,300 HARDEST (ascending resample score, hash tie-break: all 1/16 1,784, 2/16 833, 3/16 471, 212 of 4/16), split 3,000 / 300 by the usual validation hash. Overlaps `extreme` (1,166 of 3,300 UIDs; manifest records the split-wise counts); disjoint from easy/medium/hard. Builder `data/build_deepscaler_qwen3_30b_v2_veryhard_band.py`; HF revision `7ee29444b01c700dc6e846abc74fe1561b6b8dba` (manifest 97a3da88…; other bands byte-identical); local `/mnt/efs/jasonwei/verl/data/deepscaler_easy_medium_hard_qwen3_30b_a3b_base_10k_v2_5band_veryhard_20261127`.
- Code: r4 RL archive + `veryhard` in the run-file band list, full_checkpoint_s3 `--difficulty` choices and the 7ee29444 pin → `s3://scale-ml/genai/rl-distill/code/qwen3-v2-resume-fixed-wandb-sync-5band-86ca3d4c…` (same 1,719 entries; pod data prep checked locally against the Hub). Mirrored in the repo, uncommitted.
- Runs: 1.7B mb 128/512/2048/8192 (2/2/4/8 GPUs; borrowing true except mb8192, which is borrowing false) and 4B mb 64/256/1024/4096 (4/4/4/8, borrowing false), g16, LR 1e-6, seed 42, cap 2000, patience 30 (the rule extreme ended on). Top rungs = mb2048/mb1024 templates with prompt batches ×4. `.scale_train_supervisors/qwen3-v2-tis-r5-veryhard-20261127/prepare_rl.py`; 8 dry runs pass, S3 prefixes empty. Status: launched; all 8 runs were submitted 2026-11-27 05:46:50Z to 05:46:51Z (36 GPUs).
- Later: eval archive / manifest validator and OPD archive need `veryhard` + the 7ee29444 pin before the ×32 evals and 4B→1.7B OPD.
- Outcome (added 2026-12-04): 5 runs finished with completion receipts (1.7B mb128, mb512, mb2048; 4B mb64, mb256). The user stopped the other 3 on 2026-12-01 21:19Z: 1.7B mb8192, 4B mb1024 (it had early-stopped at step 1110 and was continued on 11-30) and 4B mb4096; they have no completion receipt and no x32 eval. The x32 evals and the 4B → 1.7B OPD named in the "Later" line were done (11-30 00:30Z entry). Final numbers: "Qwen3 v2 TIS: results as of 2026-12-04" entry (12-04 23:20Z), section 5.

## 2026-11-23 06:15Z — 1.7B extreme mb32 g4 LR 5e-7: early-stop streak reset, continue toward 4000

- **Previous stop:** at 1010, best 4.1 @ 710 under the 300-step rule. The last checks were inching up (~3.9–4.0) and entropy was still falling smoothly.
- **User:** reset the stop rule and keep going. `resume_reset.py <run dir> 1010 --launch` (EARLY_STOPPING_RESET_PATIENCE_AT_STEP=1010, patience 30, cap 4000, LR 5e-7). `resume_reset.py` now also accepts a run-dir path.
- **Stopping:** the run now stops 300 steps after its next best, or at 4000. The 4B 5e-7 run is still going: 7.9 @ 1160, at step ~1200.

## 2026-11-23 00:10Z — LR 5e-7 small-batch extreme runs continued (300-step rule, cap 4000)

- **Question:** does 5e-7 avoid the late drift seen at 1e-6 and end higher, or is it the same trajectory at half the speed?
  - So far it is about the same curve at half the speed: 4B 6.7 @ 640 and 1.7B 4.1 @ 710, both cut by the 150-step rule.
  - The 1e-6 failures came at ~480 steps (4B s42 spike) and after ~1000 (4B s43 drift); at half the LR that is ~1000–2000+ steps.
- **What:** 4B mb16 g4 and 1.7B mb32 g4 LR 5e-7 runs resume from 790 / 860 with patience 30 (300 steps), streak kept, cap 4000.
  - Command: `extend_r4.py g4x2 RUN_DIR... --steps 4000 --launch`.
- **Bar:** the 1e-6 bests, 4B 9.6 (s43) / 8.4 (s42) and 1.7B 6.5 (s43) / 4.1 (s42).
- **Status:** 4B IN_PROGRESS, 1.7B QUEUED at 00:10Z. 1.7B gets top-5 ×32 when it finishes.

## 2026-11-22 23:45Z — board uses seed-43 for the smallest-batch extreme cells; OPD refreshed for changed 4B teachers

- **Board (user):** the 4B mb16 and 1.7B mb32 group-4 extreme cells show the seed-43 LR 1e-6 reruns (4B 9.6 @ 920; 1.7B 6.5 @ 1930, ×32 split 5.61).
  - The entries keep the seed-42 key: `run-board/build_tis_r3.py` G4_SUBST, with the same alias in `top5_r3.py`. Cells are tagged "seed 43".
  - The grid tag now reads "hit 2000" for runs at the 2000 cap.
- **OPD (user):** every finished 4B teacher whose best checkpoint moved, or that replaced the shown run, gets a fresh 4B→1.7B OPD pair (1× and 4×, 250 steps).
  - New ids add a `-<seed>t<step>` suffix.
  - `qwen3-v2-tis-r4-20261120/watch_opd.py` was restarted 23:43Z with this logic. The seed-43 pair (`...-mb16-to-1p7b-s42-s43t920`) launched immediately.
  - The continued 4B teachers (mb64, mb256, mb1024, mb16 g4 s42) get theirs when they finish, if their best moved.
  - The board and the r4 eval queue show only the newest OPD run per teacher cell. New OPD runs get top-5 ×32 evals automatically, as do newly finished 1.7B RL runs.

## 2026-11-22 18:45Z — r4 extreme seed-42 runs: early stop doubled to 300 steps

- **Why:** after continuing, the seed-43 group-4 runs beat their seed-42 counterparts. 1.7B mb32 went from 3.5 to 6.2 @ 1780 and is still rising; 4B mb16 went to 9.6 @ 920. At extreme's ~5% validation, check-to-check noise is about as large as real progress, so the 150-step rule stops runs early.
- **What (user):** every early-stopped seed-42 LR 1e-6 extreme run continues to the 2000 cap with patience 30 (300 steps), keeping the 15-miss streak. They are 4B mb16 g4, mb64, mb256, mb1024 and 1.7B mb32 g4, mb128, mb512, mb2048. The LR 5e-7 ablations are not continued.
- **How:** `extend_r4.py g4x2 RUN_DIR... --launch` (`EARLY_STOPPING_PATIENCE=30` + `EARLY_STOPPING_MIGRATE_PATIENCE_FROM=15`, cap 2000).
- **Results (earlier continuations):** 4B mb256 17.4 @ 1050 (stopped 1200); 1.7B easy mb128 76.8 @ 1040; 1.7B extreme mb512 / mb128 no new best (stopped 1080 / 1130); 4B s43 9.6 @ 920, then degrading with rising entropy, stopped 1220.
- **Status:** 18:45Z, 6 IN_PROGRESS, 2 QUEUED (4B mb16 g4, 1.7B mb2048).

## 2026-11-22 06:10Z — r4 continuations: capped runs to 2000, extreme group-4 seed-43 runs with doubled patience

- **Goal:** runs that were still improving when they stopped (validation curves: `analysis/plot_extreme_g4_ablation.py` → `figures/extreme_g4_ablation.png`).
- **Capped at 1000 while rising → 2000 steps, normal early stop (patience 15 = 150 steps):** 4B extreme mb256 (best 16.9 @ 990), 1.7B extreme mb512 (8.4 @ 930), 1.7B extreme mb128 (5.8 @ 980), 1.7B easy mb128 (76.2 @ 990).
- **Early-stopped group-4 seed-43 runs → 2000 cap, patience 30 (300 steps):** 4B extreme mb16 g4 s43 (8.5 @ 730, stopped 880), 1.7B extreme mb32 g4 s43 (3.5 @ 300, stopped 450). `EARLY_STOPPING_MIGRATE_PATIENCE_FROM=15` keeps the 15-miss streak, so each stops 300 steps after its best unless it improves.
- **Mechanics:** `.scale_train_supervisors/qwen3-v2-tis-r4-20261120/extend_r4.py capped|g4x2 RUN_DIR... --launch`. It moves `run_complete.json` to `run_complete.step<N>.json` on S3 and archives the supervisor files to `phase1-step<N>/`. Same code, GPUs, borrowing, S3 prefixes and W&B ids.
- **Evals:** the r4 eval queue (`qwen3-v2-tis-r4-eval32-topk-20261120/prepare.py`) now also reads the 1.7B ablation runs (`qwen3-v2-tis-r4-g4abl-20261121`). 4B runs are not evaluated ×32, as before. Continued runs get only their new top-5 checkpoints queued.
- **Status:** all 6 IN_PROGRESS 06:11Z.

## 2026-11-21 06:30Z — r4 1.7B easy mb512 resumed to 1000 with the early-stop streak reset
- It early-stopped at 700 (best 74.4 @550, a one-off spike over a ~73–74 plateau; neighbours mb128 76.2, mb2048 75.9). User: resume to the 1000 cap with a reset early-stop rule.
- Mechanism: trainer-supported EARLY_STOPPING_RESET_PATIENCE_AT_STEP=700 (clears misses once on resume from step 700, keeps best 74.4 @550); run_complete.json moved aside to run_complete.step700-earlystop.json; same code/GPUs/borrowing. Script .scale_train_supervisors/qwen3-v2-tis-r4-20261120/resume_reset.py (reusable: RUN_ID STEP --launch); phase-1 local state archived in runs/<id>/phase1-earlystop700.
- Verified in the pod log: EARLY_STOPPING_PATIENCE_RESET checkpoint_step=700, restored misses=0. Job job_dc0jidacpo5007hv0lg0. When it finishes, the r4 eval watcher queues only checkpoints new to its top 5.

## 2026-11-21 06:30Z — r4 group-4 extreme ablation: seed 43 and LR 5e-7
- Why: both smallest-batch extreme runs (4B mb16 g4, 1.7B mb32 g4) had a transient entropy rebound with an accuracy dip (4B: ent 0.23→0.57 at steps 440–500; 1.7B: 0.31→0.42 at 550–600, val 3.7→2.7) and then early-stopped (patience 15). No grad-norm blow-up; ~80–92% all-zero groups, so ~1–2 informative prompts per step.
- Runs (user): same r4 config, extra variants s43 (DATA_SEED 43, LR 1e-6) and lr5e7 (LR 5e-7, seed 42), 2000-step cap, same GPUs/borrowing. Ids q3-{4b-…-mb16,1p7b-…-mb32}-g4-{s43,lr5e7-s42}; S3 s3://scale-ml/genai/rl-distill/qwen3-v2-tis-r4-g4abl-20261121.
- Script: .scale_train_supervisors/qwen3-v2-tis-r4-g4abl-20261121/prepare_rl.py (own dir; not on the main board grid). Status: 4 launched 06:30.

## 2026-11-20 12:50Z — top-5 x32 evals for r4 (easy / extreme), auto-launched as runs finish
- Goal (user 2026-11-19: launch the extra evals as results come in) for the r4 1.7B runs; first r4 student run finished (1.7B extreme mb32 g4).
- New eval queue .scale_train_supervisors/qwen3-v2-tis-r4-eval32-topk-20261120/{prepare.py, watch_batches.py} (copies of the r3 ones): only r4 easy / extreme runs, manifest pins v2 revision 252cb245 with per-band validation SHA-256, S3 s3://scale-ml/genai/rl-distill/qwen3-v2-tis-r4-eval32-topk-20261120.
- Eval archive s3://…/code/qwen3-v2-eval32-4band-c84189e5…: r3 eval archive + qwen3_eval_manifest.py approving revision 252cb245 and band `extreme` (mirrored in the repo). Validator checked locally against the real extreme validation file.
- Batch 1 launched 12:50: q3-1p7b-v2tis-extreme-mb32-g4-s42 top 5 (steps 520/500/470/540/490), 4 GPUs borrowing false. Board's top5_r3.py reads both eval roots.
- Also today: three r4 borrowing-true 1.7B runs moved to borrowing false after 3 preemptions each (extreme mb512, easy mb128, easy mb2048; r4/redicate.py).

## 2026-11-20 00:40Z — TIS r4: 1.7B / 4B RL + 4B→1.7B OPD on extreme (first) and easy
- Goal (user): the r3 1.7B / 4B comparison on the new v2 bands extreme (0/8) and easy (4–8/8); medium / hard are the r3 hard / very_hard runs. Prioritise extreme.
- Config: each run copies its r3 `hard` counterpart's phase-1 config (TIS + PPO clip, LR 1e-6, patience 15); caps 1000 steps, 2000 for group-4 (user); 4B borrowing false on 4 GPUs, 1.7B borrowing true on 2 GPUs (mb2048 on 4). OPD: 4B teachers → 1.7B, 1× (32 prompts) and 4× (128), 250 steps, borrowing true.
- Code: r3 archives + `extreme` in the run-file band list + v2 pin 252cb245. RL `s3://scale-ml/genai/rl-distill/code/qwen3-v2-resume-fixed-wandb-sync-4band-8ee65b73…`, OPD `…/qwen3-v2-icepop-4band-39eaa1e3…`. Mirrored in the repo (prepare_deepscaler_qwen3_30b_difficulty_v2_rl_data.py, run_gemma4_pt_deepscaler_4of4strict_rl.sh), uncommitted.
- First attempt (00:32) failed at bootstrap: my repacked tarball had a top-level `./` entry and the pod's `tar --recursive-unlink` then deleted the project root (incl. the image .venv). Repacked without it (file lists identical to the originals); attempt kept in r4/attempt0-badtar; 4 queued jobs cancelled by ID.
- Scripts: .scale_train_supervisors/qwen3-v2-tis-r4-20261120/{prepare_rl.py, watch_opd.py (OPD auto-launch), launch_easy_gate.py (launches easy once all 8 extreme runs are running, or after 6 h)}. Board: build_tis_r3.py now shows r3 + r4 with the 4-band labels.
- Top-5 eval queue skips easy / extreme for now (needs the 252cb245 pin; at that revision `hard` means different questions than the r3 pin).
- Second attempt (00:36) failed at the pod's completion preflight: `full_checkpoint_s3.py --difficulty` choices lacked `extreme`; added (archives 515c3d00 RL / cc2cc50c OPD, repo too), attempt kept in r4/attempt1-difficulty-choice, 7 jobs cancelled by ID.
- Status 01:25: extreme 4B mb64 training (step 10+), other 7 extreme queued; easy RL submitted 01:25 after the extreme jobs (gate retired), all queued; OPD watcher waiting for teachers.

## 2026-11-20 00:45Z — dataset: v2 re-laid out as four bands (easy 4–8/8, medium 2–3/8, hard 1/8, extreme 0/8)
- User: rename to easy 4/8–8/8, medium 2/8–3/8, hard 1/8, extreme 0/8 in JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2.
- New revision `252cb24579c9c9b385a150e32b4b0ce5998531cb` (supersedes eb3268e0 from the previous entry). `very_hard/` removed from the latest revision.
- Question identity preserved: hash ranks keep the old band strings (RANK_KEY medium→`hard`, hard→`very_hard`), so the new `medium` / `hard` splits have exactly the UIDs of the c958fae5 `hard` / `very_hard` splits (UID-set hashes checked); only the `difficulty_band` label differs. So the TIS r3 `hard` runs = new `medium`, r3 `very_hard` = new `hard`. `extreme` identical to the previous entry's build; `easy` (4–8/8, pool 13,859) newly sampled.
- Older pins (c958fae5, eb3268e0) still resolve for existing runs and evals.
- Local build: /mnt/efs/jasonwei/verl/data/deepscaler_easy_medium_hard_qwen3_30b_a3b_base_10k_v2_4band_20261120. The code archives patched for eb3268e0 earlier tonight are superseded (repin to 252cb245 before launching).

## 2026-11-19 23:30Z — dataset: `extreme` band added to the v2 difficulty dataset
- Goal (user): an even harder band for a 1.7B / 4B RL-vs-OPD comparison (with `medium` as the easier band).
- `extreme` = the entire original 0/8 pool of Qwen3-30B-A3B-Base (n=8, current RL grader), no resample filter; 6 rows with an empty gold answer dropped (9,182 → 9,176 eligible). Same hash-rank selection (seeds 42/43, band string `extreme`), 3,000 train / 300 val.
- Builder: `rl-distill-scripts/data/build_deepscaler_qwen3_30b_difficulty_v2.py` (BANDS + README/manifest updated). The other four bands rebuild byte-identical to the first v2 release (checked locally and on the Hub).
- HF: JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2 revision `eb3268e05262008df987a365f04de832467abb25` (previous pin c958fae5). Local build: /mnt/efs/jasonwei/verl/data/deepscaler_easy_medium_hard_qwen3_30b_a3b_base_10k_v2_extreme_20261119.
- From the old n=16 resample (seed 1042): about 39% of extreme train questions (41% val) were solved at least once in 16, mean accuracy about 5% per sample; about 60% were never solved in 24 samples (some likely mislabeled or impossible).
- Status: data published; runs not launched yet (pending scope / borrowing / OPD-length decisions).

## 2026-11-19 19:30Z — top-5 re-eval: provisional dot for the still-training 0.6B hard mb4096 RL run (batch 6)
- Goal: user asked for a partial point for q3-0p6b-v2tis-hard-mb4096-g16-s42 (still training, step ~1290) on the TIS r3 board's matched-compute top-5 x32 figure.
- `prepare.py --partial <run_id>` (new flag) admits an IN_PROGRESS run with its current top 5 (steps 1250/1190/1270/1230/1200); the plan entry is marked `partial`. Batch 6 = job job_dbvkrog20umg089ta140 (4 GPUs, borrowing false), running alongside batch 5.
- Board: `top5_r3.py` / `cmp_r3.py` / `cmp_r3_top5_tpl.html` draw it hollow with a dashed outline ("run still training, provisional"). When the run finishes, the watcher re-plans it with the final top 5, queues only the new checkpoints, and the dot turns solid.
- Status: queued.

## 2026-11-19 06:12Z — top-5 re-eval: auto-launch for newly finished runs (batch 3)
- Goal (user): launch the extra evals for new results as they come in.
- Change: `watch_batches.py` no longer waits for b06; it launches batch N+1 (4 GPUs, borrowing false) as soon as batch N completes and
  there are new finished runs. `prepare.py` dedupes per checkpoint, so a run whose top-5 changes after a continuation is re-planned
  with only its new checkpoints queued; `run-board/top5_r3.py` uses each run's newest plan entry. Backups: `*_pre_cont.py`.
- Status: b2 done (50/50). b3 = q3-opdt3-4b-very_hard-mb1024-to-0p6b-s42 top-5 (5 tasks), job `job_dbv96q1p3tl008953v00`.
  b06 still running (~95/135). The continued 0.6B g4 runs had already finished before b1 was planned, so they're covered.

## 2026-11-18 22:00Z — top-5 re-eval batch 2 (runs finished since batch 1)

- User 2026-11-18: new 4-GPU job for the newly finished 1.7B and 0.6B runs. `prepare.py --launch --launch-batch 2`: 10 runs x
  top 5 = 50 tasks (1.7B very_hard mb2048 RL; 4B mb16 hard -> 1.7B 1x/4x; 7 OPD runs into 0.6B), rank-first order, 4 GPUs
  borrowing false (b2/). watch_batches.py now never queues a new batch while the 0.6B job (b06) is still running.
- Not yet covered: the two continued 0.6B g4 RL runs (evaluated on their pre-continuation top 5 in b1; re-evaluate when they
  finish) and runs still training (0.6B mb4096 hard / very_hard RL, 4 OPD runs).

## 2026-11-18 18:00Z — top-5 re-eval: queue-order fix and 0.6B split into its own job

- Bug: prepare.py sorted all 1.7B tasks before any 0.6B task (not best-checkpoint-first across runs), so after 89 evals the
  board had only 1.7B points. reorder_b1.py relaunched b1 rank-first (finished evals are skipped); prepare.py fixed.
- User 2026-11-18: "start a new one just for 0.6B". split_b1.py: b1 keeps the 1.7B tasks (105, 89 done); new 4-GPU
  borrowing-false job b06 takes the 135 0.6B tasks (rank-first). Each supervisor watches only its own completion markers;
  watch_batches.py now waits for both before queuing batch 2. 8 dedicated GPUs in total for evals while both run.

## 2026-11-18 04:48Z — TIS r3: top-5 checkpoint x32 re-evaluation of all finished 0.6B / 1.7B student runs

- Goal: remove the checkpoint-selection bias in the RL vs OPD comparison (RL picks its best from up to ~200 noisy validations,
  OPD from ~50). User 2026-11-18: take the 5 highest-validation checkpoints of every finished RL and OPD student run and evaluate
  them more deeply.
- Job `q3-tis-r3-top5-evals-b1` (job_dbuis842rvqg08f8lm9g): one 4-GPU borrowing-false job, EVAL_TP=1 so each GPU runs its own
  engine and pulls the next task from a shared queue; 240 tasks = 48 runs (13 RL incl. the g4 rung, 35 OPD) x top 5 (same K
  for both). Protocol = the r2 x32 evals (300 v2 val q x 32 samples, temp 1, strict boxed, pass@k, own NLL; same pinned code).
  `.scale_train_supervisors/qwen3-v2-tis-r3-eval32-topk-20261118/{prepare.py, watch_batches.py}`; S3
  `qwen3-v2-tis-r3-eval32-topk-20261118/`. watch_batches.py launches batch N+1 (runs finished since) when batch N completes.
- Headline per run: 2-fold split-sample score (pick on samples 1-16, report on 17-32 and vice versa). Results:
  run-board/top5_r3.py -> new "After the top-5 re-evaluation" block on the TIS r3 board (split score vs FLOPs, RL/OPD frontiers).
- Caveat: same 300 validation questions as used in training; removes selection bias, not an independent test set.

## 2026-11-17 17:35Z — TIS r3: long-queued borrowing jobs moved to borrowing false

- User 2026-11-17 ("just move to dedicated"): the two continued 0.6B g4 runs (queued since 16:22) and
  `q3-opdt3x4-4b-hard-mb16-to-1p7b-s42` (queued since 15:32) were cancelled by id and relaunched without `--allow-borrowing`
  (`qwen3-v2-tis-r3-20261112/redicate.py`, now also handles opd-runs/; 4 GPUs total). Old argv saved per run as supervisor_argv_borrowing_*.json.

## 2026-11-17 16:10Z — TIS r3: continue the two 0.6B group-4 runs with fresh early-stopping patience

- `q3-0p6b-v2tis-very_hard-mb64-g4-s42` early-stopped at 330 (best 5.3 @180, 42k responses seen; mb256 needed ~610k for its 10.9)
  and `q3-0p6b-v2tis-hard-mb64-g4-s42` at 880 (best 15.7 @730, 113k responses). User 2026-11-17: continue both and reset the rule.
- Same procedure as 11-15 (`continue_2000.py`, run list extended): validation_early_stopping.json in global_step_880 / _330 rewritten
  to non_improving_rounds=0, last_observed_triggered=false (same byte size; originals in runs/<id>/es-reset/), run_complete.json moved
  to run_complete.step<N>.json, previous files archived to runs/<id>/phase1-to-2000/. Cap 2000, patience 15, 1 GPU, borrowing.
- Not continued: 1.7B hard mb32 (flat ~30, already distilled from 31.1 @750), 4B hard / very_hard mb16 (declining after best).

## 2026-11-17 05:38Z — TIS r3: preempted runs moved back to borrowing false

- At 01:42Z an unknown process restarted the supervisors of the four dedicated runs (0.6B mb4096 hard/very_hard, 4B mb16-g4
  hard/very_hard) with `--allow-borrowing`; nothing in the repo or this log records it. At 05:36Z three of them were preempted.
- User 2026-11-17: move frequently preempted runs to borrowing false. `qwen3-v2-tis-r3-20261112/redicate.py` killed each live
  supervisor, cancelled its job by id (job_dbtr27pah6eg08cae910, job_dbtr27pah6eg08cae90g, job_dbtr27sd63og08fdb4og) and started a
  new supervisor with the same argv minus `--allow-borrowing` (old argv saved as `runs/<id>/supervisor_argv_borrowing_*.json`).
  New jobs: 0.6B hard mb4096 job_dbtughci8bg007h3cefg, 4B hard mb16 job_dbtughb1q57007iu18q0, 4B very_hard mb16 job_dbtughci8bg008e7bong;
  each resumes from its latest S3 checkpoint. 0.6B very_hard mb4096 (13 misses, about to early-stop) and the OPD runs stay on borrowing.

## 2026-11-16 21:05Z — TIS r3: smallest-batch rung at group size 4 (+ automatic OPD)

- Goal: RL vs distillation at small FLOP budgets. The cheapest TIS teacher (4B mb64) costs ~2.5 EFLOP, so no distilled student
  exists below ~3 EF; cheaper teachers and a stronger low-budget RL baseline fill that region.
- 6 runs (user-chosen group size 4; prompts per step equal to each size's g16 smallest rung): `q3-0p6b-v2tis-{hard,very_hard}-mb64-g4-s42`
  (32 prompts x 4, 1 GPU), `q3-1p7b-...-mb32-g4-s42` (16 x 4, 2 GPUs), `q3-4b-...-mb16-g4-s42` (8 x 4, 4 GPUs, borrowing false).
  Everything else copied from the g16 smallest rung (code archive, TIS objective, LR 1e-6, ES patience 15, val300 x16 every 10),
  2000-step cap. `.scale_train_supervisors/qwen3-v2-tis-r3-20261112/prepare_small.py`; jobs job_dbtn0n9dm8g007jc3st0,
  job_dbtn0n1dm8g008bdl97g, job_dbtn0n1dm8g008bdl980, job_dbtn0ncdc8vg07n1bes0, job_dbtn0n4dc8vg08b0c4vg, job_dbtn0n4dc8vg08b0c4v0.
- OPD from the new 1.7B / 4B runs (same recipe, 1x and 4x batch) is launched by `watch_opd.py` / `watch_opd_x4.py` on completion.
- Caveat: group 4 changes group size, not prompts, relative to the g16 rung; fewer mixed groups early at 0.6B (~7-13% vs 26-42%).
- Board: run-board `build.py` now takes the group size from the run id (FLOP training term was hard-coded to 16) and draws the new
  rung in color slot 6; `cmp_r3.py` adds the RL-vs-OPD matched-compute section to the TIS r3 board.

## 2026-11-15 — OPD from TIS r3 teachers, 4x batch rerun

**Goal.** Repeat every OPD pair from the TIS r3 teachers at 4x the prompts per step: 128 for a 1.7B student, 256 for a 0.6B student.

**Recipe.** Everything else is identical to the first set: IcePop OPD recipe, LR 2e-6, 250 steps, no early stopping, val x16 every 5 steps, same GPUs, one update per step.

**Runs.**
- Run ids: `q3-opdt3x4-*`.
- Watcher: `qwen3-v2-tis-r3-20261112/watch_opd_x4.py`, writing `opd_plan_x4.json` and logging to `opd_watcher_x4.log`.
- 13 pairs launched at 22:03Z. The remaining 5 launch when their teachers finish: 4B very_hard mb1024, both 1.7B mb2048 runs, and 1.7B very_hard mb128, which is being continued and will use its new best checkpoint.
- The TIS-r3 board shows these runs as dashed lines in the OPD section (teacher colours), from the `build.py` / `build_tis_r3.py` / `board_tpl_r3.html` changes.

## 2026-11-15 — TIS r3: continue still-improving finished runs to 2000 steps (fresh patience)

**Why.** Four finished runs still had a positive validation trend over their last 200 steps:

| Run | How it ended | Trend (pts per 100 steps) |
|---|---|---|
| 0.6B very_hard mb1024 | hit the 1000-step cap | +0.39 ± 0.14 |
| 1.7B very_hard mb128 | early-stopped at 770 | +0.34 ± 0.13 |
| 0.6B hard mb256 | early-stopped at 1110 | +0.29 ± 0.19 |
| 0.6B very_hard mb256 | early-stopped at 770 | +0.15 ± 0.13 |

With patience 15 on noisy validations (about ±0.7), one lucky high score can stop a run that is still slowly improving.

**What changed.** Each run resumes from its final checkpoint with `TOTAL_TRAINING_STEPS=2000` and a fresh patience under the same rule (15 validations).
- The step's `validation_early_stopping.json` was rewritten in S3 with `non_improving_rounds=0` and `last_observed_triggered=false`. Best score and best step are kept, and the byte size is unchanged so the manifest still validates. Originals are in `<run>/es-reset/`.
- `run_complete.json` was moved to `run_complete.step<N>.json`.

**Scripts.** `qwen3-v2-tis-r3-20261112/continue_2000.py`.

**Caveat.** 1.7B very_hard mb128 is already an OPD teacher (`q3-opdt3-1p7b-very_hard-mb128-to-0p6b`, distilled from its step-620 checkpoint). If it improves, that student is from the older teacher.

## 2026-11-15 — TIS r3: slowest runs to 8 GPUs (dedicated)

**Why.** 0.6B mb4096 (hard and very_hard) ran about 6.5–7 steps/h on 4 GPUs, roughly 530 s/step and mostly generation. 4B very_hard mb1024 ran 7.5 steps/h. All three were still setting new bests.

**What changed.**
- Moved from 4 to 8 GPUs on dedicated capacity (borrowing false), so the larger slot isn't preempted.
- Cancelled at a checkpoint; the reshard code tarball converts 4 → 8 ranks in the pod.
- 4B very_hard mb1024 also gets the 2000-step cap.
- Same S3 prefixes, W&B ids and early-stopping rule.

**Scripts.** `qwen3-v2-tis-r3-20261112/regpu8.py`. Earlier phases are archived under `phase2-4gpu/` or `phase1-1000steps/`.

**Status.** Relaunched 04:0xZ.

## 2026-11-15 — OPD from the TIS r3 teachers (auto-launch)

**Goal.** Distill every finished 4B / 1.7B TIS r3 RL run into each smaller base: 4B → 1.7B and 0.6B, 1.7B → 0.6B. That is 18 pairs.

**Recipe.**
- Same IcePop OPD recipe and code tarball as the IcePop-teacher OPD runs (`qwen3-v2-icepop-20261109/opd_config.py`): sampled-token reverse-KL advantage, IcePop bypass mask [0.5, 2.0], LR 2e-6 with 20-step warmup, 1 response per prompt.
- Changes requested by the user:
  - 32 prompts per step for a 1.7B student, 64 for a 0.6B student.
  - 250 steps, no early stopping. The tracker stays on with patience 1000, so `best_hf` is the best validation step.
  - Validation val300 × 16 (mean@16, same as RL) every 5 steps.
- Students: 1.7B on 2 GPUs, 0.6B on 1 GPU, borrowing true.

**Scripts.** `.scale_train_supervisors/qwen3-v2-tis-r3-20261112/watch_opd.py` runs a watcher every 10 minutes and logs to `opd_watcher.log`. Run ids are `q3-opdt3-<tsize>-<band>-mb<N>-to-<student>-s42`. S3 prefixes are `qwen3-v2-tis-r3-20261112/opd-{checkpoints,artifacts}`. The OPD section was added to the TIS-r3 board.

**Status.** 14 launched at 00:57Z. The remaining 4 pairs (from 4B very_hard mb1024 and the 1.7B mb2048 runs) launch when those teachers finish.

**Caveat.** Five RL runs still have the 1000-step cap. If their cap is raised to 2000 later, the OPD runs launched from them would use the earlier best checkpoint.

## 2026-11-13 — TIS r3: extend capped runs to 2000 steps; large-batch runs to 4 GPUs

**Goal.** Train every TIS r3 run (hard / very_hard) to a true plateau. The rule is unchanged: early stopping with patience 15 validations (150 steps) on val mean@16.

**What changed (user 2026-11-13).**
- Four runs hit the 1000-step cap without early-stopping, still creeping up 0.4–1.0 pts per 100 steps: 0.6B hard mb256, 1.7B hard mb128, 1.7B hard mb512, 1.7B very_hard mb512. They resume from step 1000 in the same S3 prefixes with `TOTAL_TRAINING_STEPS=2000` and `--max-completion-step 2000`.
  - Each step-1000 `run_complete.json` was moved to `run_complete.step1000.json`, because the run-file's `check-completion-max` would otherwise report the run as complete.
  - The early-stopping state, including the non-improving counter, is restored from `validation_early_stopping.json`.
  - Same code and same GPU counts.
- 0.6B mb4096 (hard, very_hard) and 1.7B mb2048 (hard, very_hard) moved from 2 to 4 GPUs. At 2 GPUs they ran 5–9 steps/h at steps 220–380, still climbing 2–5 pts per 100 steps.
  - The supervisors were stopped and the jobs cancelled right after a checkpoint, then relaunched with `TOTAL_TRAINING_STEPS=2000`.
  - The code tarball `qwen3-v2-resume-fixed-wandb-sync-reshard-63379eeb…` is the r3 tarball plus two files. The run-file reshards a restored checkpoint in the pod when its `fsdp_config.json` world size differs from the pod's GPU count (`utils/reshard_fsdp2_checkpoint.py`, the per-rank-mesh fixed version). The tool's dst-4 CPU test passes.
- The other in-progress runs keep the 1000 cap for now; their cap will be raised later.
- The LR is constant after the 20-step warmup and `TOTAL_TRAIN_EPOCHS=1000`, so the higher cap changes neither the schedule nor the data.

**Scripts.** `.scale_train_supervisors/qwen3-v2-tis-r3-20261112/extend_2000.py` (prepare / launch). The phase-1 run.json, state and logs are archived under each run's `phase1-1000steps/`.

**Status.** All 8 relaunched at 19:16–19:25Z.

## 2026-11-12 04:10Z — Decision: TIS; IcePop RL stopped; TIS RL rerun from scratch (r3) on hard + very_hard

- Decision (user): TIS (PPO clip + old-policy pass + token TIS cap 2) over IcePop. Basis: 4B hard / very_hard (TIS 68.4+ / 45.8+
  while still rising vs IcePop 62.1 / 41.0, both 4B mb256), higher entropy in every band, and better-teacher evidence for OPD.
- Stopped (STOP + cancel by id, all CANCELED; state MANUALLY_STOPPED): the 9 unfinished IcePop r2 RL runs (0.6B easy/medium/hard/
  very_hard large batches, 1.7B very_hard mb2048, 4B very_hard mb1024). Distillation runs keep going.
- r3: 18 TIS runs = {0.6B mb256/1024/4096, 1.7B mb128/512/2048, 4B mb64/256/1024} x {hard, very_hard}, exact first-sweep env and
  code archive (`qwen3-v2-resume-fixed-wandb-sync-0019fc7b…`), packed fused from step 0; same GPUs / borrowing (4B false, others true),
  LR 1e-6, 1000-step cap, ES patience 15. Ids `q3-<size>-v2tis-<band>-mb<N>-g16-s42`; S3 `qwen3-v2-tis-r3-20261112/`;
  `.scale_train_supervisors/qwen3-v2-tis-r3-20261112/prepare_rl.py`. Launched 04:09Z (14 running, 4 queued).
  Board: https://claude.ai/artifact/5mJzsXRcAjfgfcdZnV5KoM. No OPD auto-launch from these teachers yet (recipe still being decided).

## 2026-11-12 03:00Z — 100-step warm start + OPD, everything at batch 32

- `q3-offkl100-bs32-opdip-4b-very_hard-mb256-to-1p7b-s42`: as the 100-step run, but off-policy batch 32 (100 steps = 3200 samples)
  and OPD TRAIN_PROMPT_BSZ / TRAIN_PROMPT_MINI_BSZ / GEN_PROMPT_BSZ = 32 (was 64); LR, warmup, steps cap, ES and validation unchanged.
  `prepare_offkl100_bs32.py`; 2 GPUs, borrowing true. No plain-OPD bs32 baseline exists yet.

## 2026-11-12 02:10Z — Same, with a 100-step off-policy warm start

- `q3-offkl100-opdip-4b-very_hard-mb256-to-1p7b-s42`: identical to the 50-step run below (same traces, constant LR 2e-6 after a
  20-step warmup, batch 64, tail bucket, same OPD env) except OFFKL_STEPS=100 (6400 samples, ~2.1 passes over the 3000 traces).
  `prepare_offkl100.py`; job `job_dbqhljhpm3e0088ha04g` (2 GPUs, borrowing true) running 02:10Z.
- 50-step run so far: OPD step-0 val 10.4 (base 4.1); baseline OPD reached 10.6 at step 25, best 19.0 @195, split-sample x32 16.78.

## 2026-11-11 22:30Z — Off-policy top-k KL warm start (50 steps) + OPD vs plain OPD (1.7B, very_hard, 4B mb256 teacher)

- Goal: on very_hard, OPD into 1.7B only ties direct RL (split-sample x32: OPD 16.6–16.8 vs RL mb128 16.8). Test whether a short
  off-policy warm start on teacher traces helps before OPD (the student rarely produces correct very_hard rollouts itself).
- One 2-GPU EKS job, borrowing true (`rl-distill-scripts/scale_train/run_qwen3_v2_offkl_then_opd.sh`):
  1. traces: teacher = `q3-4b-v2ip-very_hard-mb256-g16-s42` best_hf (val 41.0 @270, the exact OPD teacher), all 3000 v2 very_hard
     train questions x 1 + 300 val x 1, top-128 logprobs (new trace spec `q4bv2vh-ip256`, QWEN_V2_DATA=1; S3
     `qwen3-4b-rl-traces-topk128-v2data/q4bv2vh-ip256`);
  2. off-policy top-128 forward KL **with the tail bucket** into Qwen3-1.7B-Base: batch 64, LR 2e-6, 20-step warmup then constant,
     50 steps (3200 samples = 3000 unique + 200 repeats);
  3. OPD with the exact env of `q3-opdip-4b-very_hard-mb256-to-1p7b-s42` (only ids / S3 prefixes changed), student initialized from
     the step-50 export. Baseline = that run (x32 16.18, split-sample 16.78).
- Run id `q3-offkl50-opdip-4b-very_hard-mb256-to-1p7b-s42`; S3 `s3://scale-ml/genai/rl-distill/qwen3-v2-offkl-opd-20261111/`;
  `.scale_train_supervisors/qwen3-v2-offkl-opd-20261111/{prepare.py,runs/}`. First submitted borrowing false (`job_dbqerjsh0d5007nsgvj0`, cancelled while queued); relaunched borrowing true as `job_dbqeu04h0d5008fv3qjg` 22:45Z.

## 2026-11-10 22:40Z — Near-best checkpoint x32 evals (IcePop r2 RL + OPD), one 4-GPU job

- Goal: in-run best validation is a max over noisy validations (OPD x4: x32 came in ~1.9 pts lower on average; RL x16: ~0.5–1.5).
  Re-score near-best checkpoints at x32.
- Rule (user): top-K validation checkpoints within one single-validation noise window of the best, no step spacing:
  OPD window 1.5 pts, K = 5; RL window 0.75 pts, K = 3. The best already has its x32 eval. Headline = split-sample selection
  (choose on samples 1–16, report samples 17–32: unbiased for any K); max / median over the full x32 as supplementary.
- 150 tasks (41 RL, 109 OPD) over 55 finished runs. One 4-GPU EKS job, borrowing false, EVAL_TP=1 (4 engines, one queue),
  supervisor waits on all 150 summaries. Job `job_dbppsjfsjft007geqiq0` running 22:40Z (~12 h).
  `.scale_train_supervisors/qwen3-v2-icepop-eval32-topk-20261110/{prepare.py,plan.json,tasks.json}`;
  S3 `s3://scale-ml/genai/rl-distill/qwen3-v2-icepop-eval32-topk-20261110/`.
- A first version (top 3, >= 10/20-step spacing, `job_dbppg0n05fgg08cja4dg`) was cancelled after 6 evals (`attempt1-spaced-top3/`);
  2 of its summaries are reused, the other 4 stay on S3 as supplementary data.

## 2026-11-10 16:10Z — 4B IcePop mask ablation [0.8, 3.0] at mb256 (all 4 v2 bands) + OPD

- Goal: the r2 IcePop [0.5, 5.0] runs collapse entropy faster than the old TIS/PPO-clip runs on 4B (sampled-token NLL
  ~0.68x at matched steps) and lose 3–6 pts on 4B hard/very_hard mb256. Mask rates at [0.5, 5.0] are tiny
  (>5: 3e-7, <0.5: 4e-5 of tokens; per-step max ratio ~2.1); test a tighter mask [0.8, 3.0].
- Config: identical to `q3-4b-v2ip-<band>-mb256-g16-s42` (same code archive `qwen3-v2-icepop-624a699f…`, seed 42, LR 1e-6,
  1000 steps, ES patience 15 on mean@16, packed fused, 4 GPUs, borrowing false) except `ROLLOUT_IS_THRESHOLD=0.8_3.0`.
  Ids `q3-4b-v2ip0830-<band>-mb256-g16-s42`; S3 `s3://scale-ml/genai/rl-distill/qwen3-v2-icepop-m0830-20261110/`.
- A [0.8, 5.0] version (`q3-4b-v2ipl08-*`, 15:42Z) was cancelled while still queued at the user's request (no training);
  its files are in `cancelled-0.8_5.0/`.
- OPD: `watch_opd.py` launches 4B -> 1.7B / 0.6B (`q3-opd0830-4b-<band>-mb256-to-<s>-s42`) from each finished run's best_hf
  with the unchanged r2 OPD recipe (IcePop [0.5, 2.0], bs64, 250 steps, val x4).
- Scripts: `.scale_train_supervisors/qwen3-v2-icepop-lo08-20261110/{prepare_rl.py,watch_opd.py}`.
- Status: 4 RL jobs queued 16:10Z.

## 2026-11-09 22:30Z — v1 data: remaining OPD pairs + ×32 evals of the 14B teachers

- OPD (exact pgk1-base-v1 recipe of the 10-28/29 14B-teacher runs, env regenerated from the a4626fec launcher; code
  `rl-distill-zero8-v2-grader-limits-3e852f69…` = d7ad26b4 + zero8 very_hard data; borrowing true):
  14B hard redo @800 (57.75) -> 1.7B, 4B (replaces the old step-160 teacher); 4B very_hard zero8 @590 (14.48) -> 1.7B;
  14B very_hard zero8 @380 (25.42) -> 1.7B, 4B. `.scale_train_supervisors/qwen3-v1-opd-remaining-20261109/`
  (S3 `qwen3-opd{,-full-checkpoints}/<spec>-pgk1-base-v1`).
  Relaunched at 100 steps per user (TOTAL_TRAINING_STEPS=100; the 500-step submissions were cancelled while still
  queued, before any training).
- ×32 evals (v1 protocols, 2 GPU TP2): 14B very_hard zero8 @380, 14B hard redo @800, 14B hard s43 @320.
  `.scale_train_supervisors/qwen3-v1-14b-eval32-20261109/`. 1.7B/4B very_hard zero8 evals already existed.

## 2026-11-09 — v2 sweep rerun from scratch (r2) with IcePop RL; OPD aligned on the same IcePop path

Why: the first v2 sweep switched mid-run from the padded training path to packed/fused kernels. On the padded path the
"old" log-prob pass (full batch) and the training pass (per minibatch) group/pad sequences differently, so the PPO ratio
is not exactly 1 on the first minibatch (first-minibatch clip fraction ~7e-4 vs ~2e-5 packed; trainer-vLLM KL -35% after
the switch). The switch step was correlated with batch size (smallest batches padded longest), and all v1-era runs were
padded, explaining v2 > v1 at matched steps (1.7B 2-3/8: 40.2 vs ~35.5 best). OPD (one minibatch) had exactly 0 mismatch.

- RL objective (INTELLECT-3 arXiv:2512.16144 §3.3; arXiv:2607.07508 §3.1): no old-policy pass; w = sg(pi_train/pi_vLLM)
  from the training forward pass, zeroed outside [0.5, 5.0]; rollout dropped if any token ratio < 1e-5
  (`ROLLOUT_RS=seq_max_k2`, threshold 66.27); loss -token_mean(w·A·log pi); no PPO clip. Everything else as the first
  sweep (36 runs, same batches/bands/seed/LR/early stopping), packed fused path from step 0.
  `ROLLOUT_CORR_BYPASS=True ROLLOUT_CORR_LOSS_TYPE=reinforce ROLLOUT_IS_THRESHOLD=0.5_5.0`.
- OPD: same bypass loss with A = -clip(k1, ±5) and band [0.5, 2.0] (verified gradient-identical to the old OPD path);
  validation now val300 × 4 (mean@4) every 5 steps; packed fused kernels; launched by `watch_opd.py` as teachers finish.
- Code: `dapo_ray_trainer.py` bypass branch; run-file opt-in env; `verl/trainer/distillation/losses.py` bypass branch +
  metric-prefix fix; tests `tests/special_standalone/test_rl_distill_icepop_bypass.py` (6 pass). Canaries: RL bypass
  (0.6B, packed) and aligned OPD (padded) RUN_DONE rc=0; packed OPD canary pending at launch.
- 2026-11-09 19:05Z: user cancelled all very_hard runs (9 RL reruns, state MANUALLY_STOPPED; no very_hard OPD or evals
  had started). Checkpoints kept. The other 27 RL reruns and their OPD/eval automation continue.
  21:50Z: very_hard OPD launched from the best stopped teachers (no RL resumes): 4B mb1024 global_step_220 (44.85%)
  -> 1.7B and 0.6B, and 1.7B mb128 global_step_730 (15.21%) -> 0.6B (`opd_config.build(teacher_hf_uri=...)`).
  11-10 01:15Z: user reversed course: the two 4B-teacher very_hard OPD runs were cancelled (archived in
  opd-runs-stopped/ + opd_plan_stopped.json; the 1.7B->0.6B one had already finished and is kept as a record), and all
  9 very_hard RL runs resumed from their latest full checkpoints (Adam/scheduler/RNG/dataloader/early-stopping state),
  same configs. watch_opd.py relaunches very_hard OPD from their real best_hf when they finish, under `-t2` ids.
- Layout: `.scale_train_supervisors/qwen3-v2-icepop-20261109/` (runs/, opd-runs/, plan.json, opd_plan.json), ×32 evals
  `.scale_train_supervisors/qwen3-v2-icepop-eval32-20261109/`, S3 `qwen3-v2-icepop-20261109/`. 4B borrowing false (48
  GPUs), 0.6B/1.7B borrowing true (40). First-sweep and OPD-64 runs cancelled 11-09; their checkpoints are kept.

## 2026-11-09 04:29Z — v2 batch sweep r1: 36 direct-RL runs (0.6B / 1.7B / 4B x 4 bands x 3 minibatch sizes) and its throughput migration (stopped)

- **Goal:** record of the first v2 optimizer-minibatch sweep, which has no launch entry in this log (the "v2 sweep rerun from scratch
  (r2)" entry of 2026-11-09 only explains why it was replaced). Measure how the optimizer minibatch size changes direct RL on each v2
  band for three model sizes, with 16 responses per prompt and two optimizer minibatches per rollout step in every run.
- **Config:** base models Qwen3-0.6B / 1.7B / 4B, fresh Adam, seed 42. Dataset
  `DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2` at `c958fae5adcca989ce6e6eefbe033dc89b2ee12d`; band names of that revision:
  easy 6–8/8, medium 4–5/8, hard 2–3/8, very_hard 1/8 (not the band names used from 2026-11-20 on); 3,000 train / 300 validation
  questions per band.

| model | optimizer minibatch (responses) | prompts per rollout step | rollout responses per step | H100 per run | borrowing |
|---|---|---|---|---:|---|
| 0.6B | 256 / 1,024 / 4,096 | 32 / 128 / 512 | 512 / 2,048 / 8,192 | 1 (mb4096: 2 after the resize of 2026-11-08) | true |
| 1.7B | 128 / 512 / 2,048 | 16 / 64 / 256 | 256 / 1,024 / 4,096 | 2 | true |
| 4B | 64 / 256 / 1,024 | 8 / 32 / 128 | 128 / 512 / 2,048 | 4 | false |

  Common: cap 1,000 rollout steps (2,000 optimizer updates), one PPO epoch per rollout batch, LR 1e-6 after a 20-rollout-step linear
  warmup with no batch-dependent LR scaling, token-mean loss, PPO clip 0.2 / 0.28, token TIS threshold 2, temperature 1, 8,192
  response-token cap. Validation at step 0 and every 10 rollout steps on 300 questions x 16 responses. Early stop after 15
  consecutive validations strictly below the all-time best (a tie resets the counter). Rolling checkpoints every 5 steps (every step
  for 0.6B mb4096 after migration), permanent every 10. 84 H100 if fully concurrent (4B 48, 1.7B 24, 0.6B 12); high priority.
- **Code** (S3 archives under `s3://scale-ml/genai/rl-distill/code/`):
  - launch: `qwen3-v2-sweep-63e90eb10cd60900040b4e08f1300f01406c1203744f3db305655c7dee9012bb.tar.gz` = commit `d7ad26b4` plus five changed
    files (`dapo/validation_early_stopping.py`, `rl-distill-scripts/run_dapo_rl.sh`,
    `rl-distill-scripts/scale_train/run_gemma4_pt_deepscaler_4of4strict_rl.sh`,
    `rl-distill-scripts/data/prepare_deepscaler_qwen3_30b_difficulty_rl_data.py`,
    `rl-distill-scripts/data/prepare_deepscaler_qwen3_30b_difficulty_v2_rl_data.py`).
  - optimized execution: `qwen3-v2-optimized-1f296c537335ffb3d39063aff38823811e76ac8a33ddb6f0165024fc8fdb4994.tar.gz` (the launch archive
    with added files only, verified 2026-11-08T05:09:40Z; pod entrypoint `run_qwen3_v2_optimized_rl.sh`).
  - bootstrap repair: `qwen3-v2-bootstrap-repaired-203bbf0310fbe6510d36421e61058adc1ed2030c70f36a98c49c7814831bd151.tar.gz` (the
    optimized archive with `rl-distill-scripts/setup_env_gemma4.sh` changed, plus a mirror of the vLLM wheel on S3; verified
    2026-11-08T09:06:16Z; it is the base of the resume fix).
  - resume fix: `qwen3-v2-resume-fixed-80a57899a6451420c3cc2f26ac95fa37d8bbae98801a79807ec447b26cd4bf3c.tar.gz` (one trainer hunk plus
    `verl/utils/dataset/stateful_resume.py`, verified 2026-11-08T09:17:37Z).
  - W&B sync fix: `qwen3-v2-resume-fixed-wandb-sync-0019fc7b0bd1fc82f0eead653cebcd7487e97511c6c85ff1df9386bbb9399399.tar.gz` (the
    resume-fix archive with `rl-distill-scripts/scale_train/run_gemma4_pt_deepscaler_4of4strict_rl.sh` changed, verified
    2026-11-08T11:30:42Z).
  - The sweep's `plan.json` (last written 2026-11-08 22:10Z) names the W&B sync archive for 35 runs and the resume-fix archive for
    1 run (`q3-4b-v2-easy-mb64-g16-s42`) in `runs[].code_s3_uri`. Which archive each pod last ran: not verified. The four archive
    records are `qwen3-v2-throughput-20261108/{optimized,bootstrap-repaired,resume-fixed,wandb-sync-fixed}-artifact-verified.json`.
  - x32 evals: `qwen3-v2-eval32-c28fcdab61961c4e3030a3a225c8f862b02c1116489b3e109a78793a7ad8b4a1.tar.gz`.
- **Scripts:** `scale_train/plan_qwen3_v2_batch_sweep.py` (untracked); plan dir `.scale_train_supervisors/qwen3-v2-batch-sweep-20261108/`
  (`submit.py`, `prepare_launch.py`, `verify_plan.py`, `authorization.json`, `code-artifact-verified.json`,
  `launch-complete-verified.json` with all 36 job ids, `runs/<run id>/`); test `tests/test_validation_early_stopping_batch_sweep.py`
  (5 tests, untracked); throughput work in `.scale_train_supervisors/qwen3-v2-throughput-20261108/` (`BENCHMARK_REPORT.md`,
  `EPOCH_BOUNDARY_RESUME_FIX.md`, `selection.json`, `stopped-sweep-recovery-summary-20261109.md`,
  `intentional-stop-census-20261109-0434.json`); x32 evals in `.scale_train_supervisors/qwen3-v2-eval32-20261109/` (`watch_evals.py`,
  `evals.json`).
- **Runs (36):** all submitted and config-verified by 2026-11-08T03:48:39Z. Run ids `q3-{0p6b,1p7b,4b}-v2-{band}-mb{N}-g16-s42` (W&B
  ids add `-20261108`). Checkpoints `s3://scale-ml/genai/rl-distill/qwen3-v2-batch-sweep-20261108/checkpoints/<run id>/` (the four 0.6B
  mb4096 runs continue under `<run id>-w2/` after their move to 2 GPUs, made after checkpoints 49 / 41 / 39 / 37 for easy / medium /
  hard / very_hard).
- **Throughput migration (2026-11-08, same experimental settings, full-state resumes):** every run was moved from the padded execution
  path to `QWEN_EXECUTION_MODE=packed_fused` (packed sequences, fused Triton log-probability kernels, dynamic microbatches by token
  budget, gradient checkpointing, FlashAttention kernel `kernels-community/flash-attn2@c269cc539ad0c1fc0899abd4b05ecc1303d6c4b1`) and a
  larger vLLM KV cache. 32 of 36 workers had passed the live audit by 06:30Z; the four 0.6B mb4096 runs followed after their step-5
  checkpoint, and all 36 were on the selected profiles by 10:54Z.

| model | token budget per GPU | KV cache | optimizer update, before -> after | log-probability pass, before -> after |
|---|---:|---:|---|---|
| 0.6B | 131,072 | 56 GiB | 39.62 s -> 17.14 s | 16.41 s -> 4.33 s |
| 1.7B | 65,536 | 48 GiB | 8.67 s -> 4.70 s | 2.62 s -> 1.36 s |
| 4B | 65,536 | 48 GiB | 13.76 s -> 8.12 s | 3.94 s -> 2.21 s |

  These are component timings on identical real traces (per-rank minibatch 256 / 64 / 64). Generation with the larger KV cache: 1.7B at
  2,048 requests per GPU 154.00 s (24 GiB) -> 136.61 s (48 GiB); 4B validation at 1,200 requests per GPU 172.97 s -> 141.48 s. Observed
  whole-step speedups in production were about 1.3x to 1.6x (0.6B mb4096: 56 to 58 minutes per step before, 39 to 43 minutes after);
  these compare different sampled batches and are not controlled. Numerical check of padded against packed on the same inputs: first
  loss differs by 0.000034 to 0.000100; gradient norm by 0.025 % (0.6B), 0.032 % (1.7B), 0.46 % (4B, 64 responses per rank) and 2.18 %
  (4B, 16 per rank); token log-probabilities by 0.012 to 0.019 nats on average, 0.102 to 0.133 nats at the 99th percentile, 1.38 nats
  at most. The last four migrations exposed a resume bug: at an epoch boundary the trainer skipped restoring the data-loader state and
  repeated the first epoch's shuffle. It was fixed in the resume-fix archive (14 CPU regression cases) before any resumed update of
  those four runs completed; the 32 other workers kept running and their supervisors were pointed at the fixed archive for future
  recoveries. Their earlier migrations were not re-audited for sampling order.
- **Results** (state verified 2026-11-09T04:34:08Z: 15 completed, 21 cancelled, 0 active. Saved step = recovery checkpoint; validation =
  saved in-training mean@16 from `stopped-sweep-recovery-summary-20261109.md`; x32 = 300 validation questions x 32 fresh responses at
  the best step, pass@1 / pass@32, from `evals.json`, evals finished 2026-11-09 03:39Z to 05:19Z, completed runs only):

| model | band | minibatch | state | saved step | best validation | x32 at best step |
|---|---|---:|---|---:|---:|---|
| 0.6B | easy | 256 | completed (early stop) | 470 | 65.1250 % @320 | 63.16 / 95.33 |
| 0.6B | easy | 1,024 | cancelled | 355 | 69.4792 % @340 | none |
| 0.6B | easy | 4,096 | cancelled | 102 | 65.1458 % @100 | none |
| 0.6B | medium | 256 | cancelled | 765 | 41.4375 % @630 | none |
| 0.6B | medium | 1,024 | cancelled | 310 | 40.2083 % @290 | none |
| 0.6B | medium | 4,096 | cancelled | 86 | 36.2917 % @80 | none |
| 0.6B | hard | 256 | completed (early stop) | 640 | 17.9792 % @490 | 17.33 / 68.67 |
| 0.6B | hard | 1,024 | cancelled | 295 | 19.0208 % @290 | none |
| 0.6B | hard | 4,096 | cancelled | 87 | 13.9375 % @80 | none |
| 0.6B | very_hard | 256 | cancelled | 790 | 8.7500 % @740 | none |
| 0.6B | very_hard | 1,024 | cancelled | 330 | 8.0625 % @280 | none |
| 0.6B | very_hard | 4,096 | cancelled | 81 | 6.2500 % @80 | none |
| 1.7B | easy | 128 | completed (early stop) | 740 | 83.8333 % @590 | 83.51 / 98.67 |
| 1.7B | easy | 512 | completed (early stop) | 710 | 85.0000 % @560 | 84.42 / 99.00 |
| 1.7B | easy | 2,048 | cancelled | 385 | 85.7500 % @350 | none |
| 1.7B | medium | 128 | completed (cap) | 1000 | 62.8333 % @990 | 63.23 / 96.00 |
| 1.7B | medium | 512 | cancelled | 795 | 65.6458 % @680 | none |
| 1.7B | medium | 2,048 | cancelled | 280 | 63.2708 % @280 | none |
| 1.7B | hard | 128 | completed (early stop) | 990 | 40.5833 % @840 | 39.24 / 91.33 |
| 1.7B | hard | 512 | cancelled | 770 | 40.2500 % @730 | none |
| 1.7B | hard | 2,048 | cancelled | 250 | 37.4167 % @240 | none |
| 1.7B | very_hard | 128 | completed (early stop) | 920 | 14.9583 % @770 | 13.88 / 66.33 |
| 1.7B | very_hard | 512 | cancelled | 715 | 19.2292 % @690 | none |
| 1.7B | very_hard | 2,048 | cancelled | 260 | 15.0208 % @260 | none |
| 4B | easy | 64 | completed (early stop) | 590 | 93.6042 % @440 | 92.58 / 99.33 |
| 4B | easy | 256 | completed (early stop) | 790 | 94.7083 % @640 | 94.34 / 99.67 |
| 4B | easy | 1,024 | completed (early stop) | 490 | 94.7083 % @340 | 94.38 / 99.33 |
| 4B | medium | 64 | completed (early stop) | 870 | 78.8958 % @720 | 78.78 / 97.00 |
| 4B | medium | 256 | completed (early stop) | 700 | 81.6875 % @550 | 80.70 / 97.00 |
| 4B | medium | 1,024 | completed (early stop) | 480 | 81.8958 % @330 | 81.11 / 97.67 |
| 4B | hard | 64 | completed (cap) | 1000 | 62.0625 % @990 | 61.10 / 96.67 |
| 4B | hard | 256 | cancelled | 645 | 68.3542 % @620 | none |
| 4B | hard | 1,024 | cancelled | 415 | 64.7708 % @360 | none |
| 4B | very_hard | 64 | completed (early stop) | 760 | 42.7708 % @610 | 42.51 / 90.33 |
| 4B | very_hard | 256 | cancelled | 575 | 45.7917 % @540 | none |
| 4B | very_hard | 1,024 | cancelled | 290 | 45.6042 % @290 | none |

  The same `evals.json` holds x32 results of four OPD-64 students distilled from teachers of this sweep before the stop (validation
  there is mean@8): 4B easy mb1024 -> 1.7B @100 81.89 / 98.33; 4B easy mb64 -> 1.7B @145 80.38 / 99.00; 4B medium mb64 -> 1.7B @135
  56.61 / 95.00; 1.7B easy mb512 -> 0.6B @85 63.04 / 95.67.
- **Status:** stopped and superseded. On 2026-11-09 the user asked to stop all current runs; the 21 unfinished runs got `STOP` files at
  04:29:19Z to 04:29:20Z (the OPD-64 watcher at 04:29:21Z), and no pod remained at 04:34Z. A cancelled run here is not a plateau: its
  best value is only the best so far. The supervisor `state.json` of the 21 cancelled runs still says IN_PROGRESS and is stale.
  Per the r2 entry the checkpoints were kept; whether they are still on S3 on 2026-12-04: not verified.
- **Why it was replaced** (r2 entry of 2026-11-09): the runs switched mid-run from the padded to the packed path. On the padded path
  the old-policy log-probability pass and the training pass pad sequences differently, so the PPO ratio is not exactly 1 on the first
  minibatch (first-minibatch clip fraction about 7e-4 against about 2e-5 packed; trainer to vLLM KL 35 % lower after the switch), and
  the step of the switch was correlated with batch size. Runs of r1 are therefore not comparable across batch sizes, and r1 numbers
  must not be mixed with r2 (IcePop, 2026-11-09, packed path from step 0), r3 (TIS, 2026-11-12) or later sweeps.
- **Sources:** `docs/QWEN3_V2_BATCH_SWEEP_20261108.md`, `docs/QWEN3_V2_BATCH_SWEEP_RUNS_20261108.md` (both: untracked files of the
  live main checkout only, not in git), the plan-dir files named above, the "v2 sweep rerun from scratch (r2)" entry of 2026-11-09.

## 2026-11-09 — OPD bs64 from finished v2-sweep RL teachers into smaller Qwen3 bases (prepared, not launched)

Goal: on-policy distill each finished 1.7B / 4B v2 batch-sweep RL teacher (`best_hf`) into smaller bases (4B → 1.7B and
0.6B; 1.7B → 0.6B), to compare with the students' own direct RL in the same sweep.

- Recipe: OPD v1 (PG-k1, adv clip ±5, IcePop 0.5–2, no task reward), **64 prompts × 1 response**, one update/step,
  LR 2e-6, 20-step warmup, **max 250 steps**, validation **every 5 steps on val300 × 8** (`mean@8`), early stop after
  **10 consecutive validations strictly below the max** (a new or equal max resets). v2 bands, seed 42.
- 14 runs now (4 × 1.7B→0.6B, 5 × 4B→1.7B, 5 × 4B→0.6B), 19 H100s, borrowing true / high, auto-resume supervisors.
- Code: live sweep archive + `VALIDATION_REPEATS` (default 16) in `prepare_deepscaler_qwen3_30b_difficulty_v2_rl_data.py`
  and the run-file. Plan + per-run configs/dry-runs: `.scale_train_supervisors/qwen3-v2-opd64-20261109/`.
- Status: launched 2026-11-09 (first attempt died at Hydra parse: parentheses in EXP_NAME; fixed + Hydra-grammar
  check, relaunched). `watch_new_teachers.py` adds OPD pairs as more 1.7B/4B teachers finish.
- ×32 evals: `.scale_train_supervisors/qwen3-v2-eval32-20261109/watch_evals.py` submits a 1-GPU
  `run_qwen3_passk32_evals_st.sh` eval (300 val q × 32, pass@k, own NLL) of the immutable best-step HF export of every
  finished sweep RL run and OPD run, on the pinned v2 dataset (evaluator now accepts the v2 repo via the task
  manifest's `protocol.dataset_repo`, with a required per-band validation SHA-256). Results land in `evals.json`.
- Run board (`.scale_train_supervisors/run-board/build.py`) rebuilds the Claude artifact every ~30 min, incl. a
  best-score-vs-essential-FLOPs scatter per student/band that uses the ×32 eval score once available.

---

## 2026-11-08 21:32Z — Qwen3-14B RL on v1 hard: redo seed 42 (stopped by the user at step 915), seed 43 (done), old very hard (stopped)

- **Goal:** closing record for the three 14B RL runs of 2026-11-04 ("Qwen3-14B hard rerun and very-hard RL launched", 05:52Z; "Hard
  seed 43 submission and live monitoring verified", 17:30Z). Rerun 14B RL on the v1 hard band from the base model (the earlier 14B hard
  run had been stopped at step 160 on 2026-10-29 and that checkpoint used as an OPD teacher), add a second data seed, and run 14B on
  the old very-hard band.
- **Config:** `Qwen/Qwen3-14B-Base@0b0bd3732e2c374d483664439ea334928b65f304`, dataset
  `DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k` (v1) at `be4dcd8b1fad7d5eb7bf721f0210baf78277aaa9` (old very hard: the
  resample-filtered band that remains available at revision `9bec69ca0c432e6286cafdf8b26b4c6aa737084e`). 64 prompts x 16 responses,
  minibatch 32, LR 1e-6, cap 1,000 steps including a 20-step warmup, validation every 10 steps on 300 questions x 16 responses, early
  stop after 10 consecutive validations more than 1 point below the best (`min_delta` 0, `miss_tolerance` 0.01). FSDP2 on 8 GPUs,
  rollout tensor-parallel 2. Each run one full `p5.48xlarge` node (8 H100), high priority, borrowing false.
- **Code:** runtime commit `d7ad26b4` (full SHA `d7ad26b46c5951a32bf4a9d0c94f647522fbd03e`; archive
  `rl-distill-code-d7ad26b4.tar.gz`, per `qwen14-rl-20261104/plan.json` for all three runs). x32 evaluator archive
  `s3://scale-ml/genai/rl-distill/code/qwen3-v2-eval32-275d89d197ce58483d1892b2a165ebc75acfc0a9d3e721a5ab7dc516ea4914a6.tar.gz`.
- **Scripts:** plan dirs `.scale_train_supervisors/qwen14-rl-20261104/`, `q3-14b-rl-hard-redo-20261104/`
  (`user-stop-request-20261108.json`, `STOP`, `rolling-cleanup-heartbeat.json`), `q3-14b-rl-hard-s43-20261104/`
  (`completion-observer.out`), `q3-14b-rl-vhard-20261104/`, `qwen3-v1-14b-eval32-20261109/` (`jobs/*/{prepared,tasks,state}.json`).
- **Runs (3):**
  - Hard redo, seed 42: `job_dblcfau5okag08ceieeg`, submitted 2026-11-04 05:50:41Z; W&B run id `q3-14b-hard-es10-redo-20261104-s42-v1`;
    S3 `s3://scale-ml/genai/rl-distill/qwen3-14b-base-rl-full-checkpoints/qwen30b-hard-es10-redo-20261104`. Base validation 16.0208 %.
  - Hard, seed 43: `job_dblle265okag08ceig3g`, submitted 2026-11-04 16:02 UTC; W&B run id `q3-14b-hard-es10-20261104-s43-v1`; S3
    `.../qwen3-14b-base-rl-full-checkpoints/qwen30b-hard-es10-20261104-s43`. Base validation 15.9167 %.
  - Old very hard, seed 42: `job_dblce5e5okag07nhh240`, submitted 2026-11-04 05:48:09Z; W&B run id
    `q3-14b-very_hard-es10-20261104-s42-v1`. Base validation 11.9375 %.
- **Results:**

| run | end | last validation (mean@16) | best validation | x32 at best step: pass@1 / pass@32 |
|---|---|---:|---:|---|
| hard redo, seed 42 | stopped by the user 2026-11-08 21:32:04Z; last verified resume step 915 (permanent checkpoint 910) | 54.08 % @770 (figure of 2026-11-08 03:08Z, step 776; later validations not re-read) | 57.75 % @800 (stop request) | @800: 57.82 % / 91.00 % |
| hard, seed 43 | early stop at step 420, receipts 2026-11-06T18:06:40Z | 55.65 % @420 | 56.71 % @320 | @320: 55.64 % / 94.33 % |
| old very hard, seed 42 | cancelled 2026-11-04 22:52:35Z when the band was redefined | 34.5208 % @200 (last documented) | not recorded | none |

  x32 detail (300 hard validation questions x 32 responses, 2 GPUs; summaries under
  `s3://scale-ml/genai/rl-distill/qwen3-v1-14b-eval32-20261109/<name>/<name>/hard/summary.json`):
  - `q3-14b-rl-hard-redo-s42-best800` (`job_dbp48ha9iin007jodc40`, finished 2026-11-09T23:54:23Z): pass@1 / 2 / 4 / 8 / 16 / 32 =
    57.82 / 70.22 / 78.36 / 83.69 / 87.63 / 91.00 %, own-sample NLL 1.4192 nats per token, mean response 3,366 tokens, truncation 0.0104 %.
  - `q3-14b-rl-hard-s43-best320` (`job_dbp48idvfqsg07jv5ur0`, finished 2026-11-09T23:48:21Z): 55.64 / 69.26 / 79.12 / 86.02 / 90.93 /
    94.33 %, own-sample NLL 0.4189 nats per token, mean response 3,064 tokens, truncation 0.146 %.
- **Status:** stopped. The redo was not stopped by the early-stopping rule: the user asked to stop it as plateaued on 2026-11-08
  (request 21:30:28Z, supervisor state MANUALLY_STOPPED 21:32:04Z, `STOP` file says not to resume automatically). Its best checkpoint,
  step 800, replaced the old step-160 checkpoint as the 14B hard OPD teacher on 2026-11-09 ("v1 data: remaining OPD pairs + x32 evals
  of the 14B teachers", 22:30Z). The old very-hard run was cancelled when the very-hard band was replaced by the zero8 definition; its
  successor is the 14B zero8 run in the zero8 entry of 2026-11-07. For reference, the 4B seed-42 hard RL x32 is 40.10 % / 87.67 %.
- **Sources:** `docs/QWEN3_14B_RL_20261104.md`, `figures/qwen3_active_training_20261105.md` (both untracked on 2026-12-04), the
  plan-dir files named above, the two S3 summaries named above, the 2026-11-09 22:30Z entry of this log.

## 2026-11-08 02:37Z — dataset: difficulty v2 first release (easy 6–8/8, medium 4–5/8, hard 2–3/8, very hard 1/8), revision c958fae5 (done)

- **Goal:** record of the first release of the v2 difficulty dataset, which has no entry of its own in this log (the 2026-11-19
  dataset entry calls it "previous pin c958fae5" and the 2026-11-20 dataset entry lists it under "Older pins"). The request was for
  new band boundaries on the original Qwen3-30B-A3B-Base eight-response scores, with no new teacher sampling and no resample filter.
  The v1 dataset and its training inputs keep their definitions and paths.
- **Dataset:** `JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2`, revision `c958fae5adcca989ce6e6eefbe033dc89b2ee12d`.
  13,200 question records: 12,000 train and 1,200 validation.

| band (c958fae5 name) | original teacher correct / 8 | eligible pool | train | validation |
|---|---:|---:|---:|---:|
| easy | 6–8 | 6,294 | 3,000 | 300 |
| medium | 4–5 | 7,565 | 3,000 | 300 |
| hard | 2–3 | 9,315 | 3,000 | 300 |
| very_hard | 1 | 6,440 | 3,000 | 300 |

- **Method:** as for v1: hash-rank all eligible UIDs with selection seed 42 and take 3,300 per band, then hash-rank the selected set
  with validation seed 43 and take 300 for validation. The band name is part of both hashes. The original 0/8 pool is excluded. Each
  record keeps the problem, answer, the eight correctness flags, pass count and rate, teacher revision, prompt information, sampling
  settings, band definition, split, seeds and ranks; source artifacts and teacher / grader provenance are pinned by SHA-256 in the
  published manifest.
- **Code / scripts:** builder `data/build_deepscaler_qwen3_30b_difficulty_v2.py` (untracked; the working-tree copy was changed for the
  later layouts and was last modified 2026-11-20 00:28 UTC, the first-release source is under `reproduction/` in the Hub repo); verifier
  `.scale_train_supervisors/dataset-v2-20261108/verify_dataset.py` (`--revision c958fae5adcca989ce6e6eefbe033dc89b2ee12d`).
- **Outputs:** Hub layout `<band>/{train,validation}.parquet` (eight Parquet files; the validation split holds the 300 unique
  questions). Local raw build `verl/data/deepscaler_easy_medium_hard_qwen3_30b_a3b_base_10k_v2_20261108` on the devbox EFS home
  (outside this repo); its `materialized/` subfolder holds the training inputs `deepscaler_qwen3_30b_v2_<band>_train.parquet` and
  `deepscaler_qwen3_30b_v2_<band>_val300_x16.parquet` (300 UIDs x 16 rows, teacher instruction appended once).
- **Verification** (`.scale_train_supervisors/dataset-v2-20261108/`): `local-verified.json` (independent reimplementation of the
  selection, every row checked against the original question and grade artifacts), `published.json` (publication and pinned
  revision), `hub-verified.json` (dated 2026-11-08T02:37:41Z: downloaded hashes, four loadable configurations, eight splits, 13,200
  unique UIDs, disjoint across bands and splits; per-file SHA-256 inside), `materialized.json` (hashes, counts and validation
  multiplicity of the training inputs).
- **Known limits:** one inherited whitespace-normalized text duplicate spans easy train (`deepscaler-1522`) and easy validation
  (`deepscaler-2819`); it is recorded in the manifest and was not filtered. v2 questions can overlap v1 training data, so scores of
  models trained on v1 are not held-out scores on v2.
- **Runs:** none for the dataset request itself. First user: the v2 batch sweep r1 (36 runs, 2026-11-08 03:48Z, pinned to `c958fae5`);
  the IcePop r2 (2026-11-09) and TIS r3 (2026-11-12) reruns use the same band names.
- **Status:** done; superseded as the default pin, still resolvable. Later revisions of the same repo: `eb3268e05262008df987a365f04de832467abb25`
  (2026-11-19, `extreme` = original 0/8 added), `252cb24579c9c9b385a150e32b4b0ce5998531cb` (2026-11-20, re-laid out as easy 4–8/8,
  medium 2–3/8, hard 1/8, extreme 0/8), `7ee29444b01c700dc6e846abc74fe1561b6b8dba` (2026-11-27, `veryhard` added). Band names changed
  meaning: per the 2026-11-20 entry the `252cb245` `medium` and `hard` splits have exactly the UIDs of the `c958fae5` `hard` and
  `very_hard` splits (UID-set hashes checked then); this equality was not re-verified for this entry. The `c958fae5` `easy` (6–8/8) and
  `medium` (4–5/8) bands have no counterpart from `252cb245` on (the later `easy` is 4–8/8, newly sampled).
  `docs/QWEN3_DIFFICULTY_V2_20261108.md` still describes the first release only.
- **Sources:** `docs/QWEN3_DIFFICULTY_V2_20261108.md` (untracked on 2026-12-04), `.scale_train_supervisors/dataset-v2-20261108/*.json`,
  the 2026-11-19, 2026-11-20 and 2026-11-27 dataset entries of this log.

## 2026-11-07 13:32Z — Very hard redefined as the original 0/8 pool (zero8): dataset revision and 1.7B / 4B / 14B RL (done)

- **Goal:** closing record for the zero8 very-hard band and its three RL runs (launch and monitoring notes of 2026-11-04 to 2026-11-06
  call them "revised very hard"). On 2026-11-04 the user replaced the old resample-filtered very-hard band by a sample of all questions
  that the Qwen3-30B-A3B-Base teacher answered 0 of 8 times; direct RL was rerun on the new band at 1.7B, 4B and 14B. Related audit of
  the old band (`docs/QWEN3_VERY_HARD_EVAL_AUDIT_20261104.md`): the 1.7B very-hard RL checkpoint (step 810) scored 12.1042 % on very
  hard and 10.4375 % on hard, a difference of +1.67 points with a 95 % bootstrap interval of [-1.71, +5.04].
- **Dataset:** `JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k`, new revision `5b9063e8f07fe022af825465038b9979ff8aebec`
  (previous band still at `9bec69ca0c432e6286cafdf8b26b4c6aa737084e`; easy / medium / hard files unchanged). 3,300 questions chosen by
  stable hash ranking (selection seed 42) from all 9,182 original 0/8 questions; an independent ranking (validation seed 43) takes 300
  for validation and leaves 3,000 for training. The later 16-sample resample plays no role. Published SHA-256: train
  `9b316b05776e02d713d006890579aee86a320272b4de2fd2cc43204163c831a3`, validation
  `6ad7dd9d9415b83c79e113311bd4270d170a49431b741e81034f7fa54c5b750f`. No UID overlaps the other three bands; one whitespace-normalized
  problem appears under two UIDs across train and validation (recorded in the manifest, not filtered). Builder
  `data/build_deepscaler_qwen3_30b_zero8_band.py`; local build dir
  `verl/data/deepscaler_easy_medium_hard_very_hard_qwen3_30b_a3b_base_zero8_20261104` on the devbox EFS home (outside this repo).
- **Config:** direct DAPO / GRPO from the pinned base models with fresh Adam, seed 42: 64 prompts x 16 responses, minibatch 32, LR 1e-6
  after a 20-step linear warmup, 8,192 response tokens, temperature 1, validation every 10 steps on 300 questions x 16 responses, cap
  1,000 steps. Early stop after 5 (1.7B, 4B) or 10 (14B) consecutive validations more than 1 point below the best. Rolling full-state
  checkpoints every 5 steps, permanent every 10. 1.7B 2 H100, 4B 4 H100, 14B 8 H100 (one full node), high priority.
- **Code:** `s3://scale-ml/genai/rl-distill/code/rl-distill-zero8-v2-4e90df7d6f00eeab.tar.gz` (commit `d7ad26b4` plus three dataset-file
  overlays; sha256 `4e90df7d6f00eeabc710d945e97e2e1997753fa1554e5204ef0978c487432835`).
  `rl-distill-zero8-v2-grader-limits-3e852f69405286ad.tar.gz` was armed on 2026-11-06 07:59Z for future recoveries only. Eval support
  archive `rl-distill-eval-zero8-e3813337b3f1b4dc.tar.gz` (commit `0773a137` plus validator and entrypoint patches).
- **Scripts:** plan dir `.scale_train_supervisors/qwen3-very-hard-zero8-20261104/` (`code-artifact.json`, `hf-published.json`,
  `runs/*/completion-verification.json`, `grader-worker-limits/deployment-verified.json`, `completion-history-readiness-20261107.json`,
  `evaluation-plan.json`, `borrowing-true-20261105/`).
- **Runs (3):** submitted 2026-11-04 22:57 UTC on borrowing false (`job_dblrgesamujg08f24f1g`, `job_dblrgeoj9erg07nukb6g`,
  `job_dblrgesamujg07jqbptg` for 1.7B, 4B, 14B) and replaced by borrowing-true jobs on 2026-11-05 01:03 UTC at the user's request:
  1.7B `job_dbltbjl5a4qg08d8u0tg`, 4B `job_dbltbjl5a4qg08d8u0u0`, 14B `job_dbltbjgj9erg08b8kerg`. The 1.7B and 4B jobs finished
  their runs. The 14B job failed on 2026-11-06 07:13Z (cause not verified) and the supervisor relaunched it as
  `job_dbmo3e19s2o008dq8ktg` (2026-11-06 07:28Z), which finished the run. W&B run ids
  `q3-{1.7b,4b,14b}-very_hard-zero8-v2-es{5,5,10}-20261104-s42-v1`; S3 prefixes
  `s3://scale-ml/genai/rl-distill/qwen3-{1.7b,4b,14b}-base-rl-full-checkpoints/qwen30b-very_hard-zero8-v2-es{5,5,10}-20261104-s42`.
  The old-band 14B run `job_dblce5e5okag07nhh240` was cancelled when the band was replaced (see the 14B RL entry of 2026-11-08).
- **Results** (validation mean@16 during training; fresh x32 eval = 300 validation questions x 32 responses at the best step):

| model | base validation | end of training | last validation | best validation | x32 pass@1 / pass@32 at best step |
|---|---:|---|---:|---:|---|
| 1.7B | 1.5417 % | step 1,000 (cap), verified 2026-11-06T09:39:31Z | 5.75 % | 5.98 % @870 | 5.42 % / 23.00 % |
| 4B | 3.4583 % | step 770 (early stop), verified 2026-11-06T13:38:08Z | 11.92 % | 14.48 % @590 | 14.11 % / 46.33 % |
| 14B | 6.3333 % | step 650 (early stop), verified 2026-11-07T13:32:35Z | 23.62 % | 25.42 % @380 | 24.72 % / 61.00 % |

  14B x32 detail (job `job_dbp48gtvfqsg08eeuegg`, finished 2026-11-09T23:18:19Z, summary
  `s3://scale-ml/genai/rl-distill/qwen3-v1-14b-eval32-20261109/q3-14b-rl-vhard-zero8-s42-best380/q3-14b-rl-vhard-zero8-s42-best380/very_hard/summary.json`):
  pass@1 / 2 / 4 / 8 / 16 / 32 = 24.72 / 33.05 / 40.93 / 48.24 / 54.91 / 61.00 %, own-sample NLL 0.5970 nats per token, mean response
  2,132 tokens, truncation 0.0625 %. The 14B step-300 validation (22.125 %) is missing from W&B and was recovered from worker metrics.
- **Status:** done. Training ended on 2026-11-07 13:32Z (14B); the 1.7B and 4B x32 rows are in the all-eval32 table, the 14B x32 eval
  followed on 2026-11-09. The 4B step-590 and 14B step-380 checkpoints were used as very-hard OPD teachers from 2026-11-09 ("v1 data:
  remaining OPD pairs + x32 evals of the 14B teachers", 2026-11-09 22:30Z).
- **Sources:** `docs/QWEN3_VERY_HARD_ZERO8_20261104.md`, `docs/QWEN3_VERY_HARD_EVAL_AUDIT_20261104.md`,
  `figures/qwen3_active_training_20261105.md`, `figures/qwen3_all_eval32_20261105.md` (all untracked on 2026-12-04), the plan-dir
  JSON files named above, `runs/*/monitor.log` (submit, failure and receipt lines), the S3 summary named above.

## 2026-11-07 10:50Z — All-eval32: fresh x32 validation evals of every selected 1.7B / 4B RL and OPD checkpoint, 51 of 51 (done)

- **Goal:** closing record for the coverage goal set on 2026-11-05 ("completed medium43 and expanded all-Qwen32-response evaluation
  goal", 18:10 UTC; "consolidated evaluation completion audit and training monitoring handoff", 20:06 UTC). Give every
  validation-selected Qwen3 1.7B / 4B checkpoint on the v1 dataset (direct RL, OPD v1, replicas, 4B-prime and D06 arms, revised very
  hard) the same fresh evaluation, so that all comparisons use one metric instead of the in-training mean@16.
- **Config:** 300 validation questions of the checkpoint's band x 32 fresh responses; pass@1 to pass@32, mean response length,
  truncation fraction and own-sample NLL per row. Dataset `DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k` (v1) at
  `be4dcd8b1fad7d5eb7bf721f0210baf78277aaa9` (zero8 very-hard rows at `5b9063e8f07fe022af825465038b9979ff8aebec`). 30B-teacher
  experiments were excluded on 2026-11-05 18:37 UTC. Checkpoints were selected on the same validation split, so these are not
  independent test scores.
- **Code:** evaluator commit `0773a1370993f53156237f8b303ef66c0a4e790f`; the zero8 rows use the eval archive
  `s3://scale-ml/genai/rl-distill/code/rl-distill-eval-zero8-e3813337b3f1b4dc.tar.gz` (the same commit plus validator and entrypoint
  patches).
- **Scripts** (devbox tools kept directly in `.scale_train_supervisors/`, not in git): `prepare_all_qwen_eval32.py`,
  `submit_all_qwen_eval32.py`, `verify_bulk_eval_submissions.py`, `refresh_all_eval32_results.py` (writes the CSV / JSON / Markdown
  report), `prepare_hard_controls_eval32.py`, `prepare_completed_replica_eval32.py`, `reconcile_completed_qwen_eval32.py`,
  `reuse_verified_qwen_eval32.py`. Registry `.scale_train_supervisors/qwen3-all-eval32-20261105/checkpoint-registry.json`; per-job
  receipts under `.scale_train_supervisors/qwen3-all-eval32-20261105/jobs/`.
- **Runs:** 11 bulk eval jobs with 21 tasks were verified by 2026-11-05 20:06 UTC (36 of the then 49 rows). The remaining rows were
  filled as the replicas, the continuations without early stopping, the 4B-prime runs and the revised very-hard runs finished; rows
  that already had a verified x32 summary were reused (`REUSE_VERIFIED`). 51 of 51 rows were verified at 2026-11-07T10:50:42Z. Row
  count by family: original-base RL seed 42 6, original-base OPD v1 12, 4B-prime-teacher OPD 3, two-stage OPD v1 2, distilled-1.7B
  (D06) RL 3 and OPD 3, direct 4B-prime RL 3, 4B-prime-student OPD 3 plus 2 extra hard rows (requested step 250, final step 350),
  replica RL 12, revised very-hard RL 2.
- **Results** (pass@1 / pass@32 in % at the selected step; `figures/qwen3_all_eval32_20261105.md`, compact form in
  `figures/qwen3_primary_eval32_comparison_20261105.md`):

| student | arm | easy | medium | hard |
|---|---|---|---|---|
| 1.7B base | direct RL, seed 42 | @980: 74.64 / 96.67 | @910: 34.71 / 83.00 | @910: 13.59 / 55.67 |
| 1.7B base | OPD v1, 1.7B RL teacher | @190: 72.45 / 97.67 | @170: 34.39 / 87.33 | @170: 12.81 / 55.00 |
| 1.7B base | OPD v1, 4B RL teacher | @430: 73.45 / 96.33 | @380: 37.38 / 88.67 | @280: 18.53 / 74.00 |
| 1.7B base | OPD v1, 4B-prime RL teacher | @330: 75.36 / 96.67 | @230: 38.40 / 85.33 | @250: 17.36 / 62.67 |
| 1.7B base | OPD v1, 14B RL teacher | @260: 72.47 / 97.33 | @340: 33.48 / 85.00 | @210: 16.74 / 74.33 |
| 1.7B | "two-stage OPD v1", 4B teacher (`q3-opd-q4b{m,h}-to-q1p7b-pgk1-v1-s42`; recipe not re-read) | no row | @120: 38.78 / 88.33 | @110: 19.25 / 73.00 |
| 4B base | direct RL, seed 42 | @930: 88.83 / 98.00 | @510: 65.00 / 96.67 | @560: 40.10 / 87.67 |
| 4B base | OPD v1, 14B RL teacher | @250: 88.02 / 99.00 | @330: 62.99 / 95.67 | @140: 35.59 / 89.33 |
| 4B-prime | direct RL | @930: 89.00 / 97.67 | @870: 61.33 / 92.33 | @750: 30.93 / 77.00 |
| 4B-prime | OPD v1, 4B RL teacher | @210: 87.61 / 97.67 | @170: 63.91 / 95.67 | @250: 40.13 / 90.33 |
| distilled 1.7B (D06) | direct RL | @660: 71.99 / 95.67 | @890: 32.06 / 78.00 | @990: 11.66 / 50.00 |
| distilled 1.7B (D06) | OPD v1, 1.7B RL teacher | @260: 71.53 / 98.00 | @260: 33.14 / 86.00 | @170: 13.28 / 57.67 |

  Other rows: the 12 replica rows are in the base-RL-seeds entry of the same date; revised very hard (zero8) 1.7B @870 5.42 / 23.00 and
  4B @590 14.11 / 46.33; 4B-prime-student OPD hard final step 350 40.14 / 89.00. The 14B OPD teachers in this table are the old 14B RL
  checkpoints (easy step 300, medium step 460, hard step 160).
- **Status:** done, 51 of 51 verified. On the 1.7B base student, OPD v1 from the 4B and 4B-prime teachers is above direct RL in pass@1
  on medium (37.38 and 38.40 against 34.71) and hard (18.53 and 17.36 against 13.59); same-size OPD (1.7B teacher) is below direct RL
  on every band by 0.3 to 2.2 points. On the 4B base student, OPD v1 from the old 14B teachers is below direct RL on every band (hard 35.59
  against 40.10). Not in this table: the three 14B RL checkpoints, evaluated on 2026-11-09 (entries "14B RL" of 2026-11-08 and "very-hard
  zero8" of 2026-11-07). One stale field: the CSV row of 4B hard seed 42 still shows `final_evaluation_status` IN_PROGRESS for
  `job_dbmivmrrb0h0088chqpg` although its x32 numbers are verified by reuse from the hard-controls job.
- **Sources:** `figures/qwen3_all_eval32_20261105.md`, `figures/qwen3_primary_eval32_comparison_20261105.md`,
  `figures/qwen3_active_training_20261105.md` (all untracked on 2026-12-04); `figures/qwen3_all_eval32_20261105.csv` and `.json` (the
  same 51 rows with more columns; untracked files of the live main checkout only, not in git); the entries of 2026-11-05 and
  2026-11-06 that were merged into this log from the untracked repo-root `PROGRESS_LOG.md` of the live main checkout (8 here; its
  14 monitoring entries are in `PROGRESS_LOG_ARCHIVE.md`); the 2026-11-05 entries of this log named above.

## 2026-11-07 10:50Z — Base RL seeds 43 / 44 (12 replicas) and 17 continuations without early stopping, 1.7B and 4B (done)

- **Goal:** closing record for the seed replicas ("Qwen3 1.7B/4B seeds 43/44 prepared; launch not authorized", 2026-11-04, and "All 12
  Qwen3 base RL seed replicas submitted", 2026-11-04 18:25Z) and for the continuations authorized on 2026-11-05. Measure seed-to-seed
  variation of direct RL on the v1 easy / medium / hard bands, then run every seed of a cell to the same step without early stopping.
- **Config, replicas:** 1.7B and 4B x easy / medium / hard x data seeds 43 and 44 (only `data.seed` changes against seed 42). Models
  `Qwen/Qwen3-1.7B-Base@ea980cb0a6c2ae4b936e82123acc929f1cec04c1` and `Qwen/Qwen3-4B-Base@906bfd4b4dc7f14ee4320094d8b41684abff8539`.
  Dataset `DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k` (v1) at `be4dcd8b1fad7d5eb7bf721f0210baf78277aaa9`. 64 prompts x 16
  responses, minibatch 32, LR 1e-6 after a 20-step warmup, PPO clip 0.2 / 0.28, token TIS threshold 2, validation every 10 steps on 300
  questions x 16 responses, cap 1,000 steps, the seed-42 early-stopping rule (5 consecutive validations more than 1 point below the
  best). 1.7B 2 H100, 4B 4 H100 (36 H100 in total), high priority, borrowing true.
- **Config, continuations (authorized 2026-11-05T20:38:09Z):** full-state resume, no early stopping, to fixed targets: 1.7B all bands
  1,000 steps; 4B easy 1,000, medium 750, hard 650. 17 continuations = 12 replicas + 5
  seed-42 runs (1.7B hard seed 42 had already finished 1,000 steps on 2026-10-25 and was not continued). All 17 transfers verified
  2026-11-05T21:22:01Z. Borrowing true, high priority. Resume steps: 1.7B easy s42 / s43 / s44 600 / 915 / 680; 1.7B medium 760 / 520 /
  625; 1.7B hard s43 / s44 630 / 705; 4B easy 600 / 780 / 730; 4B medium 590 / 495 / 360; 4B hard 600 / 300 / 300.
- **Code:** replicas `s3://scale-ml/genai/rl-distill/code/rl-distill-code-d7ad26b4.tar.gz`. Continuations: the same archive for all
  17 (`qwen3-base-rl-noes-20261105/plan.json`: `code_ref` `d7ad26b46c5951a32bf4a9d0c94f647522fbd03e` and every run's
  `env.CODE_S3_URI`). Under `source_env` the plan also records the archives of the five original seed-42 runs that were continued:
  `rl-distill-code-f21cdf42.tar.gz` (1.7B easy, 4B easy), `rl-distill-code-259a68d0.tar.gz` (1.7B medium),
  `rl-distill-code-200e671c.tar.gz` (4B medium), `rl-distill-code-5e5c21c6.tar.gz` (4B hard). The x32 evals are rows of the
  all-eval32 table (entry of the same date).
- **Scripts:** plan dirs `.scale_train_supervisors/qwen3-base-rl-seeds-20261104/` (`plan.json`) and
  `.scale_train_supervisors/qwen3-base-rl-noes-20261105/` (`authorization.json`, `transition.py`, `transition-complete.json`,
  `completion_eval.py`, `watch_status.py`, `watch_recovery.py`, `report_status.py`, `runs/*/completion-best-selection.json`,
  `all-1p7b-final-evals-verified-20261106.json`); `.scale_train_supervisors/qwen3-1p7b-rl-noes-20261105/` holds the source inventory.
- **Runs:** replica W&B run ids `q3-{1.7b,4b}-{band}-es5-repl-20261104-s{43,44}-v1`; S3 prefixes
  `s3://scale-ml/genai/rl-distill/qwen3-{1.7b,4b}-base-rl-full-checkpoints/qwen30b-{band}-es5-repl-20261104-s{43,44}`; continuation ids
  `q3-{1p7b,4b}-rl-{band}-s{42,43,44}-noes`, S3 prefixes with the suffix `-noes-20261105`. Replica job ids (submitted 2026-11-04 18:25Z):
  1.7B easy s43 / s44 `job_dblngnsc4kr007k62gc0` / `job_dblngnsc4kr007k62gb0`, medium `job_dblngnjlcqi0089hagkg` /
  `job_dblngnrlcqi007k8hn0g`, hard `job_dblngnsc4kr00887n4tg` / `job_dblngnsc4kr00887n4u0`; 4B easy `job_dblngnjlcqi0089hagk0` /
  `job_dblngnrlcqi007k8hmvg`, medium `job_dblngnsc4kr00887n4ug` / `job_dblngnrlcqi007k8hmv0`, hard `job_dblngnrlcqi007k8hn00` /
  `job_dblngnsc4kr007k62gbg`.
- **Results** (validation mean@16 at the target step and at the best step; fresh x32 eval = 300 validation questions x 32 responses at
  the best step, pass@1 / pass@32 in %; `figures/qwen3_active_training_20261105.md` and `figures/qwen3_all_eval32_20261105.md`):

| model | band | seed | validation at target step | best validation | x32 at best step |
|---|---|---:|---:|---:|---|
| 1.7B | easy | 42 | 73.94 % @1000 | 74.48 % @980 | 74.64 / 96.67 |
| 1.7B | easy | 43 | 73.81 % @1000 | 74.35 % @950 | 74.18 / 95.00 |
| 1.7B | easy | 44 | 72.73 % @1000 | 73.77 % @980 | 73.29 / 95.33 |
| 1.7B | medium | 42 | 34.15 % @1000 | 36.02 % @910 | 34.71 / 83.00 |
| 1.7B | medium | 43 | 34.85 % @1000 | 35.17 % @950 | 34.26 / 84.00 |
| 1.7B | medium | 44 | 35.21 % @1000 | 35.69 % @770 | 34.21 / 87.67 |
| 1.7B | hard | 42 | not continued (1,000 steps on 2026-10-25) | 14.06 % @910 | 13.59 / 55.67 |
| 1.7B | hard | 43 | 13.75 % @1000 | 14.50 % @660 | 13.63 / 64.67 |
| 1.7B | hard | 44 | 14.15 % @1000 | 14.71 % @740 | 13.46 / 59.67 |
| 4B | easy | 42 | 88.54 % @1000 | 89.19 % @930 | 88.83 / 98.00 |
| 4B | easy | 43 | 88.29 % @1000 | 89.50 % @700 | 88.59 / 98.33 |
| 4B | easy | 44 | 88.98 % @1000 | 90.23 % @880 | 90.23 / 99.00 |
| 4B | medium | 42 | 60.44 % @750 | 65.81 % @510 | 65.00 / 96.67 |
| 4B | medium | 43 | 60.46 % @750 | 64.71 % @510 | 64.15 / 96.33 |
| 4B | medium | 44 | 60.65 % @750 | 67.12 % @390 | 65.97 / 96.67 |
| 4B | hard | 42 | 33.94 % @650 | 41.17 % @560 | 40.10 / 87.67 |
| 4B | hard | 43 | 36.46 % @650 | 40.25 % @470 | 40.56 / 89.67 |
| 4B | hard | 44 | 32.90 % @650 | 40.48 % @480 | 40.00 / 87.67 |

- **Status:** done. The last best-checkpoint selection (4B hard seed 44) is dated 2026-11-07T09:31:48Z and the x32 registry was last
  updated 2026-11-07T10:50:42Z. Across the three seeds the x32 pass@1 range per model and band is 0.2 to 1.8 points (1.7B easy 73.29 to
  74.64, medium 34.21 to 34.71, hard 13.46 to 13.63; 4B easy 88.59 to 90.23, medium 64.15 to 65.97, hard 40.00 to 40.56); pass@32
  varies more (1.7B hard 55.67 to 64.67). Two notes on early stopping: before the continuations the 5-validation rule had stopped 1.7B
  easy seed 44 at step 680 and 1.7B medium seed 43 at step 520 (best 33.2083 % @470, last 31.3333 %), and the continued medium run later
  reached 35.17 % @950; 4B medium and hard decline after their best (3.8 to 7.6 points below the best at the target step).
- **Sources:** `docs/QWEN3_BASE_RL_SEEDS_20261104.md`, `figures/qwen3_active_training_20261105.md`,
  `figures/qwen3_all_eval32_20261105.md` (all untracked on 2026-12-04), the plan-dir JSON files named above, the entries of
  2026-11-05 and 2026-11-06 that were merged into this log from the untracked repo-root `PROGRESS_LOG.md` of the live main checkout
  (among them "2026-11-05 — authorized base RL extensions without early stopping"); the 1.7B hard seed-42 best validation is from
  `docs/QWEN3_DISTILLED_1P7B_RL_VS_OPD.md`.

## 2026-11-06 17:55Z — EvoLM 0.5B / 1B / 4B on one recipe: 0.5B CPT + SFT and 4B SFT done

Goal: three EvoLM (arXiv 2506.16029) Llama-2-style models of different sizes trained on the same data, for RL/distill
experiments: 320BT FineWeb-Edu pretrain → CPT FW8+FM42 (50B tokens) → SFT on mathaug-disjoint
`sampled_500k_balanced_first_100k` qwen_7B_solution (100K, 1 epoch), one SFT batch (64), cosine to 0, warmup 0.1.

| Size | CPT | SFT lr | SFT last-10 / epoch-mean loss | S3 (HF) |
|---|---|---|---|---|
| 0.5B | ours: lr 2.5e-4→2.5e-5, batch 512×2048, 47,682 steps, final train loss 1.66 | 1.25e-5 (pretrain/CPT lr ratio) | 0.194 / 0.239 | `evolm/sft/0.5B-320BT-cpt-MixedFW8FM42-sftep1-bs64-lr1.25e-5` |
| 1B | published `zhenting/evolm-1B-320BT-cpt-MixedFW8FM42` | 1e-5 (published SFT, already batch 64) | 0.156 / 0.197 | HF `zhenting/evolm-1B-320BT-cpt-MixedFW8FM42-sftep1-…` |
| 4B | published `zhenting/evolm-4B-320BT-cpt-MixedFW8FM42` | 7.5e-6 (published SFT was batch 256) | 0.119 / 0.164 | `evolm/sft/4B-320BT-cpt-MixedFW8FM42-sftep1-bs64-lr7.5e-6` |

S3 root `s3://scale-ml/genai/rl-distill/evolm/` (CPT: `cpt/0.5B-320BT-cpt-MixedFW8FM42/{final-hf,final-lit,ckpt/step-*}`;
tokenized CPT data `cpt-data/mixedfw8fm42-llama2-v1`: FineMath 65.8B + FineWeb-Edu 12.8B tokens). Code: EvoLM @ 4ef1df97
(tarball under `evolm/code/`), `rl-distill-scripts/evolm/` + `scale_train/evolm/{run,launch}_evolm_st.sh`,
`start_evolm_supervisor.sh` (STAGE=data|cpt|sft). SFT reproduction check: 40-step 1B-320BT and 4B-160BT runs match the
published loss logs to 1e-4. CPT: 8 H100 ≈ 18 h (1.36 s/step); SFT: 0.5B 15 min, 4B 67 min on 4 H100.

Gotchas fixed on the way (tokenization, `prepare_cpt_data.py`): their per-worker cache wipe races; litdata's
`fast_dev_run` defaults to True and keeps ONE file per worker when workers < files; 1-GPU pods are capped at 18 CPU /
192 GiB / 384 GiB disk although `nproc` shows 192 (the first full data job hung 12 h) → workers from the cgroup CPU quota,
data job on 4 GPUs. Status: DONE; no evals yet.

## 2026-11-06 15:49 UTC — hard43 fresh32 verified; late medium43 improvement

- Previous turn made progress renewing the read-only observer. This turn completed verification of hard43 selected660 fresh32:13.625% pass@1,64.6667% pass@32,300questions×32, no truncation. Result verifier checks dataset/question/sample identity and recomputes metrics from grades; all six saved artifact hashes were independently rechecked. Fresh SDK COMPLETED and matching worker UID Succeeded/exit0 confirmed. The automatic result watcher updated the coverage tables to final selected checkpoint verified.
-1.7B medium43 reached a new full-history raw best34.6875%@940, up from34.1458%@770. Step940 full-state audit verified.14B hard43 permanent400 and14B revisedVH permanent390 also have eight-rank state verification. Existing no-early-stop continuation limits remain unchanged.
- Nine RL jobs remain on46H100: false2/16,true7/30. No evaluations running or queued; six continuation handoffs await training. No new failures/replacements. Confirmed-live observer2308076 followed for10minutes; follow49711 ended normally. Observer remains live until about16:37:38; no transient handles remain. Handoff1549.json. Goal remains active while remaining training and final evaluations are incomplete.


## 2026-11-06 15:30 UTC — hard43 finished1000; selected660 evaluation running

- Previous turn was a verified wait. This turn made progress: 1.7B hard seed43 completed1000 with final n16 accuracy13.75%. Direct SDK COMPLETED, worker Succeeded/exit0, final full-state audit and all101 validation observations verified. Full-history selection retained660=14.50%; no early stop. Completion receipt in runs/q3-1p7b-rl-hard-s43-noes/completion-best-selection.json.
- Automatic fresh32 evaluation job_dbmv3hrrb0h0088chrsg submitted and worker Running on1H100, borrowing true/high. Verified selected660 receipt/hash, immutable manifest,300 hard validation questions/32responses protocol, runtime image digest and actual scheduling. Runtime receipt records whether EVAL_START has appeared; no scores yet. Coverage report refreshed and explicitly shows selected660 evaluation pending, without historical-score substitution.
- Nine RL jobs remain on46H100; including evaluation,10jobs/47H100: borrowing false2/16 and true8/31. No failures or preemptions required intervention. Six continuation evaluation handoffs await training. Read-only follow71731 ended normally; observer33021 remains live until about15:37:35. No transient exec handles. Handoff1530.json. Goal remains active until remaining training and final evaluations complete.


## 2026-11-06 12:58Z — Four-band off-policy distillation, 1.7B base -> 4B base, with the zero8 very-hard band (done)

- **Goal:** closing record for the job submitted on 2026-11-06 ("four-band base distillation submitted", 05:19 UTC; the doc
  `docs/QWEN3_FOUR_BAND_BASE_DISTILL_20261106.md` still says results are pending). Distill the 1.7B base into the 4B base on four bands
  (easy, medium, hard and the new zero8 very hard): the same teacher and student as the 4B-prime initialization, with the very-hard
  band added, to get a 4B initialization that imitates the 1.7B base on all four bands.
- **Config:** teacher `Qwen/Qwen3-1.7B-Base@ea980cb0a6c2ae4b936e82123acc929f1cec04c1`, student
  `Qwen/Qwen3-4B-Base@906bfd4b4dc7f14ee4320094d8b41684abff8539`. 96,000 training traces: 72,000 reused easy / medium / hard traces from
  `qwen3-4b-base-traces-topk128-v1/q1p7b-base-all` plus 24,000 new zero8 very-hard traces (3,000 questions x 8); 1,200 held-out traces.
  The new trace set has 24,300 rows and 25,040,155 response tokens. Loss: forward KL on the top-128 teacher tokens plus a tail bucket.
  Batch 128, AdamW betas 0.9 / 0.98, weight decay 0.1, gradient clip 1, LR 2e-6 with a 100-step warmup then linear decay to 2e-7, 1,000
  steps, no early stopping, exports at steps 250, 500, 750 and 1,000. 4 H100, high priority, borrowing true.
- **Code** (S3 archives under `s3://scale-ml/genai/rl-distill/code/`):
  `four-band-distill-1b0d73d79f70bfde6c0b32804a1c3e70e0e6b41c418edf271a1f9050727deb07.tar.gz` (the run);
  `four-band-kl-sdpa-67988544a8a4d0a71e38676d0c1d2311a22ce9e285d33b16b7d78c7f78ccdefe.tar.gz` (recovery of the KL evaluation stage,
  `eval/eval_qwen3_trace_forward_kl.py` switched to SDPA attention);
  `four-band-distill-resume-0a53eced61d6d01bef9f7f5bab08944763fca8b36f10b447b3cf3c807049e425.tar.gz` (SFT epoch-boundary resume fix in
  `verl/trainer/sft_trainer.py`, 21 tests; armed for a future recovery only, see "SFT epoch-boundary resume fixed; live job preserved",
  2026-11-06 09:25 UTC).
- **Scripts:** `scale_train/run_qwen3_four_band_base_distill.sh` (pod run-file), `data/prepare_qwen3_four_band_distill.py`; plan dir
  `.scale_train_supervisors/q3-four-band-base-distill-20261106/` (`final-assessment.json`, `pipeline-completion-verified.json`,
  `kl-fix-package-verified.json`, `kl-fix-deployment.json`, `resume-fix-package-verified.json`, `kl-sdpa-check.json`).
- **Runs:** one pipeline job `job_dbmm4219s2o008dq8kq0`, submitted 2026-11-06 at about 05:14 UTC. Its KL evaluation stage failed
  because FlashAttention2 was not installed; the evaluator was patched to SDPA attention and the recovery job
  `job_dbmscdbrb0h0088chrg0` completed the pipeline. Completion marker 2026-11-06T12:56:07Z, verified 12:57:58Z; 24 of 24 accuracy tasks
  and 5 of 5 KL groups verified.
  Results root `s3://scale-ml/genai/rl-distill/qwen3-1p7base-to-4base-four-bands-zero8-20261106/`; W&B run id
  `q3-1p7base-to-4base-four-bands-zero8-20261106-s42`.
- **Results, held-out forward KL to the teacher** (nats per token; tables in the figure docs listed under Sources and in
  `final-assessment.json`): pooled 0.089331 (4B base) -> 0.058965 (step 250) -> 0.056664 (500) ->
  0.055722 (750) -> 0.055319 (1,000), a 38.07 % reduction. Per band, 4B base -> step 1,000: easy 0.082318 -> 0.050338, medium
  0.078999 -> 0.048632, hard 0.097154 -> 0.061022, very hard 0.098046 -> 0.060713.
- **Results, fresh x32 evals** (300 validation questions x 32 responses per band, pass@1 / pass@32 in %; same figure docs):

| model | easy | medium | hard | very hard (zero8) |
|---|---|---|---|---|
| 1.7B base (teacher) | 31.20 / 92.67 | 9.33 / 67.33 | 3.68 / 44.00 | 1.65 / 24.67 |
| 4B base (student before) | 44.44 / 98.67 | 20.36 / 92.67 | 8.25 / 71.33 | 3.32 / 39.67 |
| distilled 4B, step 1,000 | 28.21 / 92.33 | 8.23 / 63.67 | 3.72 / 41.00 | 1.25 / 20.33 |
| step-1,000 pass@1 minus teacher, 95 % bootstrap interval | -2.99 [-4.21, -1.79] | -1.10 [-1.85, -0.34] | +0.04 [-0.52, +0.60] | -0.40 [-0.81, -0.03] |

- **Status:** done. The distilled 4B matches the 1.7B base on hard, and is below it by 0.4 to 3.0 pass@1 points on very hard, medium and
  easy (intervals exclude zero). No later use of this initialization was found: on 2026-12-04 a search for `four-bands-zero8-20261106`
  over the plan files of `.scale_train_supervisors/` (`*.py`, `*.sh`, `*.md`, `plan.json`, `opd_plan.json`, `code_archive.json`; run,
  job and pod-log folders excluded) and over the repo matched only this experiment's own plan dir, doc, run-file and figures.
- **Sources:** `docs/QWEN3_FOUR_BAND_BASE_DISTILL_20261106.md`, `figures/qwen3_four_band_{base_distill,final_assessment,teacher_matching}_20261106.md`,
  `figures/qwen3_four_band_base_distill_final_all_passk_20261108.md` (all untracked on 2026-12-04),
  `.scale_train_supervisors/q3-four-band-base-distill-20261106/*.json`.

## 2026-11-06 09:54 UTC — Revised-VH1.7B finished; fresh32 handoff repaired and running

- 1.7B revised very-hard training completed1000 naturally; final n16=5.75%, full-history best870=5.9791667%. Worker exited0; final checkpoint and best export receipts are committed. `runs/q3-1p7b-rl-vhard-zero8-s42/completion-verification.json` verifies all101 scheduled validations, best selection, stopping state, SDK completion, checkpoint artifacts, and supervisor exit.
- The completion verifier initially held on missing worker evidence. The final metric was3,975,664bytes before the end of the original captured log, outside the reader's2MiB window. Captured the exact metric line from the same completed Kubernetes pod, with UID and hash receipt; existing agreement checks then passed. Fixed `.scale_train_supervisors/validation-agreement-monitor/monitor.py` to scan older chunks while keeping memory bounded and current-job provenance. Fourteen local regression cases pass, including chunk boundaries and rejecting prior-job evidence; original34MB log also independently passes without the supplemental line. Restarted only the VH read-only agreement monitor:1441492→1707474. Receipt:`worker-log-window-fix-verified.json`.
- The evaluation's original launch then failed because installed ScaleTrain `ImageTag` rejects digest-form image URIs. Held local submission retries and confirmed no evaluation jobs were created. Updated `zero8_eval_deployment.py` to use the established image tag while preserving the expected digest, dataset/source, code artifact, and sampling settings. Installed CLI parser and a live pod prove tag/digest equivalence. Archived original manifests/intents; uploaded a new content-addressed manifest; restarted the VH completion controller4051464→1948546 so the future4B handoff inherits the fix.
- Fresh32 evaluation `job_dbmq5i19s2o007njdceg` is Running on1H100, borrowingtrue/high. Actual EVAL_START09:52:09 uses best870 on the revised300-question validation set. New supervisor1948543. Manifest SHA2e96c9dd4eb0a4e949dc212c1447a409b001b3d1dca9910821fb09a422a567e2; deployed code source, manifest and runtime image digest verified. See `evals/q3-1p7b-rl-vhard-zero8-s42-eval32/running-deployment-verified.json`. No evaluation scores yet.
- VH4B step710 improved to13.6875% (from12.9375% at700), within the existing1-point tolerance of best14.4791667%@590; early-stop counter reset to0. It correctly continues training.
- Global observer renewed only after old process exit:3196097→1310886, active until~10:34:44. Prior focused session60965 ended normally09:34:45; handoff observer32420 ended normally09:52:36 after verifying EVAL_START. Pipeline observer renewal is waiting in exec session73947 for actual exit of3841244 around09:56:15; do not duplicate it.
- Refreshed training status report; counts now include the4GPU four-band off-policy pipeline and distinguish standalone evaluations. At09:36:55, training was15jobs/66H100; the newly running1GPU evaluation adds1job/1H100. Four-band fit was980/1000 at09:51:41. Step1000 verifier67042 remains live. Training and evaluation goals are still incomplete.


## 2026-11-06 09:25 UTC — SFT epoch-boundary resume fixed; live job preserved

- The actual `SFTTrainer.fit` regression reproduced the checkpoint-boundary issue: checkpoints saved on the last batch have not observed StopIteration. Starting `sampler.set_epoch` at the next epoch skips its shuffle. The pre-fix run failed the batch-order comparison (1 failed, 4 passed before stopping); the separate torchdata0.11 probe reproduced it with 0 and 2 workers, matching production's version and step750 snapshot semantics.
- `verl/trainer/sft_trainer.py` now restores the epoch containing the saved batch and lets the restored iterator exhaust before advancing. The progress-bar offset follows that epoch. Added `tests/trainer/test_sft_epoch_resume.py` using the real fit loop and serialized loader/model/Adam/scheduler state; uninterrupted and resumed batch order, parameters, Adam moments and scheduler match exactly for mid-epoch and boundary saves, workers0/2, and sampler ranks0/3.
- Validation: `TMPDIR=/tmp .venv/bin/python -m pytest -q tests/trainer/test_sft_epoch_resume.py tests/trainer/test_sft_validation_loader.py --disable-warnings` — 21 passed. Syntax and diff whitespace checks passed. No GPU interrupted by the tests.
- Immutable bundle uploaded and read back; all1441 file hashes verified, with only the SFT trainer file changed from the production bundle. Receipt: `q3-four-band-base-distill-20261106/resume-fix-package-verified.json`.
- Local recovery controller1611035 replaced by874277, adopting existing job_dbmm4219s2o008dq8kq0. Same worker UID027b2789-7548-456d-8ffc-58fdf2096521, Running, observed step850. No GPU submission/cancellation. The corrected code applies only on a future recovery; current worker continues its original uninterrupted fit. Deployment and observed-adoption receipts are alongside the package receipt.
- The four-band run has no accuracy32/KL-group results yet; those follow training. Step1000 auditor67042, pipeline result watcher1672538, and completion handoffs remain active. Latest VH1.7B is995, VH4B709; focused observer session60965 remains running.


## 2026-11-06T08:43:11.907268+00:00 — hard44 final32 verified;14B VH new best; automatic750 audit armed

- Previous goal turn PROGRESS (identity verification, observer renewal, exact stale-baseline repair). Current turn PROGRESS: new final n32 completion, real automatic report-refresh integration verified, post-recovery checkpoint/new best verified, next permanent audit armed and observed live.
- Hard44 selected740 evaluation job_dbmotgbrb0h0088chr8g completed cleanly08:38:27; artifact verification08:38:53 and completion verification08:38:56 passed.300questions×32responses; pass1=13.4583333%,pass32=59.6666667%,meanlength1076.9847,truncation0%,ownNLL0.52166845. Verifier checks pinned data/template/source, every32response/grade row, recomputes pass@k and hashes all6files. Full registry final selected row updated08:39:07.
- New compact-renderer integration exercised by ACTUAL automatic completed-eval refresh: primary comparison08:39:10 matches registry timestamp,35references/70numeric cells, exact manifest/results match, seed42 hard reference remains13.59375% rather than replacing it with seed44. Receipt compact-refresh-integration-verified-0840.json. This previously pending check is now complete.
- Recovered14B revisedVH completed permanent310 upload08:36:53 with newbest22.8125%n16, up from22.125%@300. At08:38:48 verified all33remote file sizes/206773864078bytes,8rank model/Adam/extra-state manifest, HF export presence, saved early-stop statebest310/misses0; resume selector choosespermanent310. This is metadata/saved-state verification, not full tensor downloads. Receipt recovery-step310-manifest-verified.json. W&B summary/history now include310; no logging fix or GPU restart needed.
- Four-band fit reached640, held-outKL0.05607032290@630.750 audit launched read-only asPID3382907 at08:40:48 with3600sdeadline and file lock; observed alive and AWAITING_COMMITTED_CHECKPOINT. Receipt verify-step750-auto-0840.json, log verify-step750-auto-0840.out. Do not duplicate. All24accuracy/5KL groups still pending fit.
- Fresh08:41:26census16Running/68H100, noPending; borrowingfalse2/16,true14/52 after completed1GPUeval.1.7B revisedVH971,4B revisedVH698; otherRL continue. No new fatal errors. Persistent controllers live; global3196097 expires09:34, pipeline2112476 expires08:55. No transientexec handles. Handoff-0843.json; goal remains active/incomplete.


## 2026-11-06T08:24:42.632310+00:00 — live status report; hard44 completed1000

- Fresh ScaleTrain SDK census08:24:12:16 IN_PROGRESS jobs/68H100; borrowing false2/16, true14/52, no queued session jobs.15RL plus4GPU four-band fit. Prior08:22 census17/70 included hard44 finishing. No active Gemma.
- Hard44 final validation completed08:22:51 with n16=14.1458333%, RUN_DONE rc0 at08:23:05, supervisor COMPLETED_RECEIPTS. Existing controller is verifying full-history best and will submit selected checkpoint n32; prior candidate740 remains higher than final1000. Do not use generic run_outcome best_step1000 in place of full-history selection or duplicate submission.
- Four-band off-policy step550 held-out KL0.05639613238 (36.9% below initial0.08931240856). Rolling550 upload underway; permanent500 remains verified. All24 accuracy tasks and5 per-band KL groups await fit completion.14B VH completed309 at08:22:42 after prior full-state recovery; hard42/43 uploading450/340, patience misses5/2.
- Previous turn fixed stale compact comparison: added render_primary_eval32_comparison.py and called it from refresh_all_eval32_results.py. Direct rendering and py_compile passed;35 provenance references/70 numeric cells, seed42 easy74.64/96.67 andmedium34.71/83.00 corrected. Actual automatic integration awaits next completed eval.
- No GPU job launch/cancellation or training config change during this status request. Persistent recovery/completion/evaluation/cleanup controllers checked alive. See handoff-0825.json.
- Follow-up: hard44 COMPLETION_AND_RAW_BEST_VERIFIED at08:23:58 selected740=14.7083333%n16; evaluation handoff EVALUATION_SUBMISSION_RECORDED, job ID not yet available.


## 2026-11-06T08:01:46.280631+00:00 — full14B recovery verified; three new n32 results; grader fix armed

- Previous goal turn classified PROGRESS: completed RL/eval selections, verified checkpoints and diagnosed14B OOM. This turn also PROGRESS: verified actual full-state recovery and updates, completed3 final n32 results, tested grader fix and armed exact affected-run controller.
-14B revised very-hard attempt2 job_dbmo3e19s2o008dq8ktg restored permanent300 model/Adam/RNG/scheduler and early-stop state at07:46; resumed updates301/302/303 at07:50:25/07:53:40/07:57:24 have finite losses/gradients. Evidence recovery-attempt2-evidence.json. Best n16 at300 was22.125%, recovered from saved early-stop state. Recovery succeeded; no duplicate or GPU cancellation.
- Old OOM top process PID22798 consumed1361.12GB; logged vLLM process PIDs were different (13xxx). Exact runaway process role remains unproven. Found definite grader lifecycle bug: Future.result timeout did not terminate child work and worker allocations had no bound. Added fixed worker-local virtual-address allocation headroom(default8GiB over initialized imports), killed/reaped stale pools on timeout, and retried concurrently interrupted answers once within their original deadline. Changed only verl/utils/reward_score/math_verify.py in the recovery bundle. Scoring algorithm is unchanged.
- New worker-limit tests3/3 pass; original strict-boxed/scoring tests19/19 pass. First two cold-spawn checks initially exceeded60s on EFS; raised TEST-ONLY startup allowance to180s, preserving strict<5s termination assertion. Evidence grader-worker-limits/tests-passed.json and both test logs. No production timeout increase. git diff --check passed.
- Published immutable bundle s3://scale-ml/genai/rl-distill/code/rl-distill-zero8-v2-grader-limits-3e852f69405286ad.tar.gz; full SHA256/other-members-identical/source-match verified. Initial devbox-role PutObject was denied; used established ml-worker deployment profile, with identity matched to prior deployment receipt(account307185671274), upload/readback passed.
- Replaced only local14B VH recovery supervisor3931970 ->2215094, adopting SAME job/pod UID709362e0-5ab7-4d2c-be1a-a9ce0bcd1c88. Patched bundle applies ON NEXT RECOVERY; CURRENT GPU WORKER STILL USES ORIGINAL BUNDLE. All data, model, resources and optimizer settings unchanged. Adoption and next-code URI verified in grader-worker-limits/deployment-verified.json. No GPU job launched/canceled. Attempt counter reset by local adoption; immutable old attempt evidence remains.
-1.7B easy42 andeasy44 both completed1000 and selected980; final n32 verified: easy42=74.6354167%pass1/96.6666667%pass32, easy44=73.2916667%/95.3333333%. Alongside existingeasy43=74.1770833%/95%, all3easy seeds now have completed training and final selected n32.
-1.7B medium42 selected910 final n32 verified34.7083333%pass1/83%pass32; prior680 result34.75%/84% is superseded for final comparison. Registry/Markdown updated automatically, completion receipts checked for all3new evals.
- New four-band off-policy fit reached440/1000 with held-out KL0.0570080300(vs0.0893124086 initial). Rolling350 committed and janitor removed300; subsequent400 checkpoint underway/published according to runtime, not independently audited here. Permanent250 export remains verified. Final24accuracy/5KL groups still pending.
- Fresh namespace census around08:00:17Running jobs/70H100, noPending;16RL/66 plus4GPU new distillation. Borrowing false2/16, true15/54. Gemma remains stopped. All tracked supervisors verified live.
- Pipeline observer1607096 completed normally07:55:04; renewed2112476 for3600s(until08:55:28). Global1404289 remains live until08:34:28. No transient exec handles left. See handoff-0801.json for exact next actions. Goal remains active/incomplete.


## 2026-11-06 07:40 UTC — status refresh, two RL completions, 14B recovery

- Fresh ScaleTrain SDK plus pod census at07:39:00:19 active jobs/73H100, borrowing false2/16 and borrowing true17/57;17RL(including14B restoration), one4GPU four-band fit and one1GPU n32 evaluation. Namespace census confirmed no additional Qwen/Gemma active pods or Pending pods. Snapshot status-census-20261106-0739.json. Counts may change as final-step runs hand off to eval.
- New four-band off-policy fit directly observed through336/1000 at07:38:29; held-out top128+tail KL0.05795086770@330, from0.08931240856 initially. Permanent250/HF export verified previously (production-step250-export-verified.json); rolling300 verified (production-step300-resume-verified.json). All24 final accuracy tasks and5 KL groups still pending training.
-1.7B medium42 completed1000 and full-history raw best910=36.0208333%n16 selected. Its exact910 n32 evaluation job_dbmo3ibrb0h007lgajng Running, EVAL_START07:31:22. No new n32 score yet; old680 results are prior-phase.
-1.7B easy42 completed1000, remote receipt07:37:59 and RUN_DONE rc0 at07:38:00; full-history selection07:38:59 chooses980=74.4791667%n16. Automatic evaluation handoff underway. Easy44 still final validation near1000.
-14B revised very-hard original job_dbltbjgj9erg08b8kerg failed07:11:28 with Ray host-RAM OOM after permanent300 completed07:09:26. Top memory user was multiprocessing-spawn Python PID22798 at1361.12GB; Ray object store only~0.65GB. Exact subprocess role is NOT established from available logs; do not call this CUDA OOM or blame checkpoint DeleteObject warnings. Automatic attempt2 job_dbmo3e19s2o008dq8ktg pod Running; restore source=permanent300 began07:31:11. As of07:40 no confirmed completed restore or post-resume301+ step; do not duplicate this job.
-14B hard42 and43 continue (latest444/334); borrowing false8H100 each. Global observer1404289 and all pipeline, recovery, cleanup and completion/eval controllers verified live. New bounded pipeline observer receipt runtime-observer-renewal-0741.json. No training code/config changed in this status refresh.


## 2026-11-06T06:13:13.777907+00:00 — new collection fully validated; easy44 n32 complete

- The new collection finalized all94 train and10 validation shards and passed full trace validation. S3 COMPLETE and index share SHA0877715855b0a57f5e631667f7c4c67d978349b408e7823a4bff75837adbba02;24,300 rows/25,040,155 response tokens. Counts3,000×8 train +300×1 validation, zero empty responses,235/24,000 train responses and2/300 validation reached8192 tokens. Receipt `q3-four-band-base-distill-20261106/trace-dataset-complete-verified.json`.
- Runtime trace COMPLETE emitted06:04:58. Old/new actual semantic run configs (not merely shard manifests) have equal teacher weights/tokenizer/chat-template/sampling/direction/top128 contracts. Evidence `old-new-contract-verified.json`. Teacher content hash6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841; generation hashes intentionally differ because the source rosters differ.
- Pipeline `job_dbmm4219s2o008dq8kq0` remains Running at data-preparation stage; no subsequent view-union or canary/training marker yet. Commands after trace collection sync new/old finalized artifacts and build/validate views. Old source inventory is25,703,312,100 bytes,629 objects, no raw directory. Log silence alone is not failure; do not restart.
- Attempted read-only live process inspection with kubectl exec; cluster RBAC forbids pods/exec for devbox ec2-ml-worker identity. Did not change credentials or circumvent access. Continue using permitted pod/log reads and S3 stage artifacts.
-4B easy44 n32 `job_dbmmm1jrb0h0088chqt0` finished06:06:21; COMPLETED_VERIFIED/SDK COMPLETED at06:07:11. Exact checkpoint880/300 questions×32:90.2291667% pass1,99.0% pass32; mean response length818.27,no truncation. Comparison registry auto-refreshed. Both newly completed easy43/easy44 evals are now done.
- Training transition observer exec67000 ran a bounded10-minute window starting~06:02:13, expected to end~06:12:13; poll tool handle if still reported live. Other transient S3 inspection sessions closed. Global observer PID2177477 remains live until~06:32; other listed controllers/supervisors unchanged/live.
- Remaining immediate work: wait for combined96k-trace view creation/validation and canary, then verify production training startup/full-state save; continue19 RL jobs and downstream best-checkpoint n32 work. Current allocation after easy44 eval finished:19RL/72H100 +4H100 data/distillation pipeline=76H100. Goal remains active/incomplete.


## 2026-11-06T06:01:24.366312+00:00 — easy44 RL complete; easy43 n32 verified; all new traces generated

-4B easy seed44 (`job_dbmf2sa6jud00884s180`) finished1000 and worker exited Succeeded/rc0. Permanent1000 audited: full model/Adam/scheduler/RNG/data state,20 files,4 ranks. W&B state finished,101 validation observations0..1000, no gaps; raw best90.2291667%@880, final88.9791667%@1000. The W&B teardown callback ConnectionResetError and obsolete optional `wandb sync --sync-all` fallback did NOT lose history or change worker success; no training restart.
- Automatic completion verifier selected880 and submitted n32 `job_dbmmm1jrb0h0088chqt0` at05:52:06 on1H100 borrowing true/high. SDK/resource/source/hash verification in its `submission-verified.json`. EVAL_START emitted05:54:47 for exact noes global_step880; currently IN_PROGRESS.
-4B easy seed43 n32 (`job_dbmm6lh9s2o007njdca0`) finished05:52:18 and is COMPLETED_VERIFIED/SDK COMPLETED. Exact300 questions×32, checkpoint700:88.59375% pass1,98.3333333% pass32. Automatic result watcher verified and updated global registry and comparison report.
- New four-band pipeline generated/saved all24,000 train +300 validation responses,25,040,155 response tokens total. Last generation finished05:57:52; deferred finalization first began05:58:41. Verified ordering and all8 worker counts in `q3-four-band-base-distill-20261106/generation-complete-verified.json`. No grading pauses during generation; all workers reported0 write backpressure.
- At06:00:35 at least48 shards/12,288 training rows finalized; no fatal error/traceback in new pipeline. Remaining train/validation finalization, view-union checks, one-update canary,1000-step off-policy distillation, and accuracy/KL evals remain.
- Phase observer exec24576 completed normally06:00:24. No live exec handles remain. Global observer PID2177477 live until~06:32; base completion2381905, prime completion2202639, evaluation result watcher2202662, pipeline supervisor1611035 and pipeline result watcher1672538 all live. Do not duplicate them.
- Current allocation after easy44 RL/easy43 eval finish:19 RL jobs/72H100 +4H100 pipeline +1H100 easy44 eval=77H100 (borrowing false2 jobs/16; borrowing true19 jobs/61), no known queued jobs.
- Next: watch finalization/trace COMPLETE marker and dataset-union/canary startup; verify easy44 n32 results when ready; continue all RL recovery/selection/evaluation work. Goal remains active/incomplete.


## 2026-11-06 05:19 UTC — four-band base distillation submitted; easy43 selection repaired

- User authorized a fresh 1.7B-base → 4B-base off-policy distillation including the revised zero8 very-hard split. Submitted `job_dbmm4219s2o008dq8kq0`: EKS, four H100s, borrowing true/high, with the existing preemption supervisor. SDK confirmed all scheduling fields; queued/no pod at 05:14:44. All pipeline stages are submitted together: new 3000×8 train +300×1 validation traces; reused original E/M/H traces; top128+tail forward KL, batch128, LR2e-6, warmup100, 1000 steps; permanent exports250/500/750/1000 and full-state rolling50; final 24 model/band n32 tasks plus five checkpoint×four-band KL results. W&B `rl-distill/DAPO/q3-1p7base-to-4base-four-bands-zero8-20261106-s42`.
- Immutable deployed code `four-band-distill-1b0d73d79f70bfde6c0b32804a1c3e70e0e6b41c418edf271a1f9050727deb07.tar.gz` is archived in the experiment plan. All8 source parquets and no UID/text leakage verified;20 relevant tests passed; shell syntax and evaluator import passed. New union validates each original view independently. Training weights are fresh 4B base; a separate one-step check gates training. KL is the coarsened top128+tail objective on1 held-out teacher trace/question; accuracy uses32 fresh samples/question. State/recovery/results watcher directory `.scale_train_supervisors/q3-four-band-base-distill-20261106/`; report `docs/QWEN3_FOUR_BAND_BASE_DISTILL_20261106.md`. The result watcher initially used system Python without boto3 and exited; restarted using the ScaleTrain CLI environment, verified healthy snapshots at05:15/05:16.
- User asked status of everything during setup. Direct census at05:16 found20 RL workers/76H100s: borrowingfalse2/16, borrowingtrue18/60. No live evaluation pods. New distillation queued for4 more. Three 4B-prime OPD fits and their best-checkpoint n32 evaluations complete. 4B-prime medium continuation complete1000; hard continues~830.
- Completed4B easy seed43's follow-up n32 was held by a genuinely missing W&B validation record at the transition step780. Recovered score0.885 from agreeing archived source-worker line and audited full checkpoint early-stopping state (`last_observed_step=780`). Did not rewrite W&B. Ran the existing full completion verifier with just this evidence-backed observation added; selected unchanged raw best0.895@700, verified original source export, and wrote `runs/q3-4b-rl-easy-s43-noes/completion-best-selection.json` with provenance hashes. Existing evaluation controller will prepare/submit its already-authorized n32 automatically.


## 2026-11-06 03:33 UTC — 4B-prime medium completed1000 and final n32 result verified

- Previous goal turn was progress: standalone evaluation reuse fixed, controllers reloaded and990 checkpoint verified. This turn followed confirmed-live observer1245605 for10 minutes (session3672 ended normally), then made progress by verifying a newly completed training run and its final result. No training failure or replacement occurred.
- 4B-prime medium job_dbmihprrb0h0088chql0 finished the requested1000 updates. Final validation59.5417%; raw best remains62.0208%@870 across all101 scheduled validations0..1000. Final model/Adam/scheduler/RNG checkpoint audit passed on all four ranks; fresh SDK COMPLETED, worker Succeeded/exit0/RUN_DONE rc=0 and recovery-supervisor exit verified. Evidence: qwen3-prime-rl-noes-20261106/runs/q3-p4b-rl-medium-s42-noes/{completion-best-selection,final-result-verification,completion-exit-confirmation}.json.
- The completion controller correctly reused the exact verified870 n32 evaluation (61.3333% pass@1,92.3333% pass@32), without submitting a redundant job. Shared result watcher automatically promoted the final selection into the registry, preserving prior-phase lineage. Primary comparison Markdown/JSON and active training report updated. Medium is now a final result; hard remains provisional until1000. Easy already completed1000.
- Original1.7B medium seed42 improved its raw validation best from34.7292%@680 to35.2083%@900. Its900 full checkpoint is verified; training continues (observed909).4B-prime hard remains IN_PROGRESS/Running around805 with best31.3333%@750, still borrowing true/high and target1000 without early stopping.
- Observer1245605 ended normally at03:21:23. A fresh direct census found no changed worker UIDs. Renewed only the bounded read-only observer asPID3090838 at03:31:22 for3600s, output observation-20261106-0331.jsonl. Recovery/completion/result controllers remain live with no errors. No GPU jobs restarted or canceled.
- Fresh resource census:21 training jobs/80H100s, consisting of19jobs/64H100s borrowing true and2jobs/16H100s false. All14 active-inventory evaluation batches are COMPLETED_RECEIPTS; no running/queued evaluations. Remaining final evaluation handoffs wait on training. Persistent goal stays active: required training limits and final evaluations are not all complete.

## 2026-11-06 02:30 UTC — final hard4B′ OPD n32 complete; recovered RL validations verified

- Previous goal turn was a verified wait. This turn made progress: verified new permanent RL checkpoints and their scores, completed final OPD result handling, and renewed the read-only observation window.
- Medium4B′ checkpoint980: all four ranks’ full state verified; worker and W&B validation agree at61.6666667%. Best remains870/62.0208333%. Hard4B′ checkpoint790: full state verified; worker and W&B agree at29.0208333%. Best remains750/31.3333333%. Agreement receipts: qwen3-prime-rl-noes-20261106/{medium-step980,hard-step790}-complete-agreement.json. Both continue toward1000 with no early stopping.
- A W&B scan_history probe failed with Step column _step not found; ordinary history (the established path) and the live monitor subsequently showed the correct980/790 points. No training change was needed. Replayed lower training steps after recovery are correctly ignored by W&B; new validation points are present.
- Hard4B′ OPD final350 evaluation job_dbmievbrb0h007lgaje0 completed and passed trace/grade/protocol/data/NLL checks plus fresh SDK COMPLETED and clean worker exit. Scores: pass@1 40.1354167%, pass@32 89.00%. Selected best250:40.125%/90.3333333%. Counts3853 vs3852 correct responses among9600;267 vs271 questions solved among300. Step250 remains the training-validation-selected checkpoint.
- New comparison artifacts: rl-distill-scripts/figures/qwen3_4b_prime_hard_opd_best_vs_final_20261106.{md,json}. Updated primary comparison/provenance, full evaluation registry/CSV/JSON/Markdown and active training report. Coverage now10REUSE_VERIFIED,30VERIFIED,11WAIT_TRAINING rows. All submitted active-inventory evaluations completed; final selections/evals for ongoing training remain outstanding.
- Observer3490309 ended normally at02:20:19. Renewed only the read-only observer asPID1245605 at02:21:23 for one hour, with fresh pod UID baseline checked against the live monitors. No GPU jobs changed. Output observation-20261106-0221.jsonl; renewal/census receipts are in the supervisor root. Other recovery/completion/result monitors remain live.
- Fresh02:29 training census:20jobs/68H100s borrowing true and2jobs/16H100s borrowing false;84H100s total. No running/queued evaluation or new fatal training error. Persistent goal remains active because22 training runs and their final evaluation handoffs remain unfinished.

## 2026-11-06 02:28Z — OPD v1 from the 4B RL teachers into the distilled 4B (4B-prime) student, 3 runs (done)

- **Goal:** closing record for the three runs submitted on 2026-11-05 ("All three 4B RL -> 4B-prime OPD jobs submitted and verified",
  05:12 UTC). Student = the 4B model distilled off-policy from the 1.7B base ("4B-prime"); teacher = the original seed-42 4B RL
  checkpoint of the same band. Compare OPD v1 with direct RL on the same student (direct 4B-prime RL validation bests: 89.8958 % @930,
  62.0208 % @870, 31.3333 % @750 on easy, medium, hard) and with the RL teacher.
- **Config:** student initialization
  `s3://scale-ml/genai/rl-distill/qwen3-4b-base-distill-ckpts-v1/q1p7b-base-all-to-q4b-bs128-s1000-lr2e-6/global_step_1000/huggingface`.
  Teachers: 4B RL easy step 500, medium step 510, hard step 560 (validation mean@16 89.0625 / 65.8125 / 41.1667 %). OPD v1: 128 prompts
  x 1 response, LR 2e-6 after a 20-step warmup, cap 1,000 steps, stop after 10 validations without a gain above 0.005, clip +-5, IcePop
  mask [0.5, 2.0], validation (300 questions x 16 responses) and permanent checkpoints every 10 steps, rolling checkpoints every 5,
  seed 42. Dataset `DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k` (v1) at `be4dcd8b1fad7d5eb7bf721f0210baf78277aaa9`. Each job 4
  H100, high priority, borrowing true.
- **Code:** runtime commit `d7ad26b46c5951a32bf4a9d0c94f647522fbd03e`, archive
  `s3://scale-ml/genai/rl-distill/code/rl-distill-code-d7ad26b4.tar.gz`, per the plan file
  `docs/QWEN3_4B_PRIME_STUDENT_OPD_20261105.plan.json` (`code_ref`, `code_s3_uri`).
- **Scripts:** `scale_train/plan_qwen3_4b_prime_student_opd.py` (planner); plan dir
  `.scale_train_supervisors/qwen3-4b-prime-student-opd-20261105/` (`supervise_with_proxy.py`, `follow_proxy_log.py`); eval plan dirs
  `.scale_train_supervisors/q3-p4b-opd-eval-{easy,medium,hard}-20261105/`; `docs/QWEN3_4B_PRIME_STUDENT_OPD_20261105.md` with its
  `.plan.json` and `.evaluation.json`.
- **Runs (3, submitted 2026-11-05 05:09:34Z):** easy `job_dbm0v3a74hdg08bpb1k0`, medium `job_dbm0v3a74hdg07l24vu0`, hard
  `job_dbm0v3a6jud007gk8580`. W&B run ids `q3-opd-q4b{e,m,h}-s{500,510,560}-to-q4b-init-p4b1000-pgk1-v1-20261105-s42`. x32 eval jobs:
  easy `job_dbm5pbi74hdg07l250r0`; medium `job_dbmatqq74hdg08bpb3mg` (plus a redundant `job_dbmck1274hdg08bpb3qg` caused by a
  completion-observation bug); hard controls `job_dbmcpvq74hdg07l251gg`, hard step 250 `job_dbmfmla6jud007gk876g`, hard step 350
  `job_dbmievbrb0h007lgaje0` (verified 2026-11-06T02:27:53Z).
- **Results, training** (validation mean@16): easy stopped at step 250 (87.35 % @250, best 88.02 % @210); medium at 270 (63.83 % @270,
  best 65.40 % @170); hard at 350 (40.62 % @350, best 41.23 % @250).
- **Results, fresh x32 evals** (300 validation questions x 32 responses, pass@1 / pass@32 in %; `docs/QWEN3_4B_PRIME_STUDENT_OPD_20261105.md`,
  `figures/qwen3_4b_prime_hard_opd_best_vs_final_20261106.md`, `figures/qwen3_all_eval32_20261105.md`):

| band | OPD, selected step | OPD, final step | 4B RL teacher | direct 4B-prime RL |
|---|---|---|---|---|
| easy | @210: 87.61 / 97.67 | @250: 87.96 / 98.33 | @500: 88.70 / 99.00 | @930: 89.00 / 97.67 |
| medium | @170: 63.91 / 95.67 | @270: 64.14 / 95.67 | @510: 65.00 / 96.67 | @870: 61.33 / 92.33 |
| hard | @250: 40.13 / 90.33 | @350: 40.14 / 89.00 | @560: 40.10 / 87.67 | @750: 30.93 / 77.00 |

  Hard in counts: step 250 has 3,852 of 9,600 responses correct and 271 of 300 questions solved at least once; step 350 has 3,853 and 267.
- **Related, direct 4B-prime RL to 1,000 steps without early stopping** (plan dir `.scale_train_supervisors/qwen3-prime-rl-noes-20261106/`,
  `manage.py`, `prepare.py`; numbers from the entries "authorized 4B-prime direct RL continuations to1000" (2026-11-06) and "4B-prime
  medium completed1000 and final n32 result verified" (2026-11-06 03:33 UTC) of this log, which were merged from the untracked
  repo-root `PROGRESS_LOG.md` of the live main checkout, and from `figures/qwen3_active_training_20261105.md` and
  `figures/qwen3_all_eval32_20261105.md`): medium `job_dbmihprrb0h0088chql0` resumed from step 970 and finished step 1,000 on
  2026-11-06 at about 03:33 UTC with 59.54 % (best 62.02 % @870, x32 61.33 / 92.33); hard `job_dbmij33rb0h0088chqlg` resumed from
  step 780 and ended with 27.27 % @1000 (best 31.33 % @750, x32 30.93 / 77.00); easy had already reached 1,000 (best 89.90 % @930,
  x32 89.00 / 97.67). The extra steps did not change any selected checkpoint.
- **Status:** done. OPD v1 brings the 4B-prime student to within 1.1 points of the 4B RL teacher's pass@1 on easy and medium and level
  with it on hard (40.13 against 40.10), in 250 to 350 steps. Direct RL on the same student is 9.2 points lower on hard (30.93) and 2.6
  points lower on medium (61.33), and 1.4 points higher on easy (89.00).
- **Sources:** `docs/QWEN3_4B_PRIME_STUDENT_OPD_20261105.md`, `figures/qwen3_4b_prime_hard_opd_best_vs_final_20261106.md`,
  `figures/qwen3_active_training_20261105.md`, `figures/qwen3_all_eval32_20261105.md` (all untracked on 2026-12-04); the entries of
  2026-11-05 and 2026-11-06 that were merged into this log from the untracked repo-root `PROGRESS_LOG.md` of the live main checkout.

## 2026-11-06 01:44 UTC — original4B hard42 completed; exact n32 reuse fixed

- Original4B hard seed42 finished the requested650 updates. Final validation33.9375%; raw maximum41.1666667% at560 over all66 validation points. Final full-state650 audit, durable completion, clean worker exit, SDK COMPLETED and recovery-supervisor exit independently verified. Receipt: qwen3-base-rl-noes-20261105/runs/q3-4b-rl-hard-s42-noes/completion-exit-confirmation.json.
- Best560 already had verified300x32 outputs: pass@1 40.1041667%, pass@32 87.6666667%. Confirmed exact checkpoint URI, dataset, protocol, evaluator, manifest hash, complete traces/results and clean earlier evaluation completion. This is now the final selected-checkpoint result for the extended run.
- Found/fixed duplicate-evaluation scheduling when an extension leaves the selected checkpoint unchanged. Added reuse_verified_qwen_eval32.py, preserved selection/evaluation provenance, and linked reuse into base/prime completion controllers, final registries and the result watcher. Tests accept only exact verified matches and reject different checkpoint, difficulty, sample count or evaluator. Existing self-evaluations are not relabeled as reuse.
- Canceled only redundant evaluation job_dbmivmrrb0h0088chqpg after proving equivalence. CLI Result: True; SDK CANCELED, zero remaining pods, recovery supervisor exited. Its STOP and immutable preparation are retained; moved the entry from initial_batches to retired_batches. No training jobs canceled or changed.
- Controllers gracefully reloaded: base completion84854; prime completion84873; result watcher134440. New handoff reports REUSE_VERIFIED; watcher successfully refreshed registries. Final registry row has best560/final650 and training COMPLETED_VERIFIED. Updated primary comparison and active training report.
- Fresh01:43 pod census:20 training jobs/68H100s on borrowing true;2training jobs/16H100s on false. Hard4B′ OPD final350 eval remains separately on1H100 true. 4B′ medium/hard extensions continue without fatal errors; easy already1000. Combined read-only observer3490309 remains live.

## 2026-11-06 01:37 UTC — verified very-hard n32 deployment and ongoing 4B′ extensions

- 4B′ medium and hard no-early-stop continuations remain Running on borrowing true/high, four H100s each. Full model/Adam/scheduler/RNG/data restore was already verified; observed steps975 and784 respectively. Easy previously completed1000. All target1000; no duplicate training jobs submitted.
- Fixed the missing deployment for revised very-hard1.7B/4B final n32. Commit0773a137 did not support very_hard, despite working-tree support. Built a content-addressed archive from that exact base plus only qwen3_eval_manifest.py and run_qwen3_passk32_evals_st.sh. All1421 other regular files match the base. Archive SHA256323695b54049f77f574acaf5e1b36a738b188799fa33171d5381604db7edfef1; S3 upload/readback verified.
- Packaged manifest tests15/15 passed, shell syntax passed, packaged CLI accepted revised validation and checked its exact SHA256. Direct launch_st_job.py dry-run passed with the immutable image digest,1H100,true/high. No canary or GPU evaluation was submitted during preflight. Scoped command validation rejects a changed command, artifact receipt, GPU count or borrowing setting; baseline evaluation paths retain their original commit requirement.
- Enabled qwen3-very-hard-zero8-20261104/completion_eval.py PID4051464. Both rows verified WAIT_TRAINING. After full stopping/history/checkpoint/SDK/worker verification, it selects the raw maximum (earliest tie) and submits300×32 validation plus own-NLL on the revised dataset5b9063e8f07fe022af825465038b9979ff8aebec.14B is outside this two-run handoff. Existing training configs unchanged.
- Gracefully reloaded the result watcher fromPID3254022 to4081390 to include revised very-hard results alongside base/prime extensions. Added result dataset checks, deployed code source/manifest/image checks, and verified-selection registry reconciliation. No training workers affected.
- Original4B hard seed42 reached650, generated final validation, and was uploading its final full checkpoint at01:36. The completion controller will handle its best-checkpoint evaluation after clean exit and verification.
- Fresh01:36 training pod census:21 jobs/72H100s borrowing true and2jobs/16H100s borrowing false. Hard4B′ OPD final350 evaluation is separately Running on1H100 true. No fatal training errors observed.

## 2026-11-06 — authorized 4B-prime direct RL continuations to1000

After reviewing the easy/medium/hard 4B-prime RL plateaus, the user requested: "let's let them all go to step1000. resume on borrowing true." Scope is the three 4B-prime seed42 direct RL controls. Easy already reached1000 and retains its verified best930 n32 result. Medium and hard are being resumed with full model/Adam/scheduler/RNG/dataloader state, no early stopping, four H100s each, borrowing true/high, automatic recovery, and best-checkpoint n32 evaluation after1000.

Authoritative group: `.scale_train_supervisors/qwen3-prime-rl-noes-20261106/`. The original ScaleTrain resolved recipes were read and retained, including the off-policy 1.7B-base-to-4B initialization. Both dry runs and source checkpoint audits passed. Medium source is970; hard source is780. Hard's last W&B validation is770, but its committed step780 checkpoint contains validation28.6667%, best31.3333%@750. `original-validation-history.json` recovers exactly this missing score with provenance; conflicting scores and duplicate steps are rejected. Final selection merges this original history with the continued W&B history and requires all scheduled validation points.

`manage.py` reuses the existing continuation, status, checkpoint/recovery and final-eval machinery with isolated group paths and original W&B IDs. Both full-state copies and submissions are verified. Medium is `job_dbmihprrb0h0088chql0` from970; hard is `job_dbmij33rb0h0088chqlg` from780. Both workers are Running and building their environment as of01:13 UTC; full runtime restore and first-update checks remain pending. `admission-census.json` confirms the resolved recipes, four GPUs each, borrowing true/high. `transition-complete.json` records the completed transfer/submission stage. A local recovery-monitor wrapper startup error was fixed and its process restarted after confirming the failed process had exited. Training jobs were unaffected. The original-base continuation targets remain1000 for1.7B and1000/750/650 for4B easy/medium/hard.

This goal turn made concrete progress: verified and registered completed evaluations, submitted the remaining hard OPD final evaluation, and prepared/launched the newly authorized 4B-prime continuations. The goal remains active while training, recovery verification and final evaluations are outstanding.

## 2026-11-06 — verified results and remaining hard OPD evaluation

Hard 4B-prime OPD finished cleanly at350 by early stopping. Full stopping-history replay, final checkpoint, SDK completion and worker exit are verified; raw best is250. The requested step250 n32 evaluation is now its final-best evaluation and is reused: pass@1 40.125%, pass@32 90.3333%, 300 questions x32. The separate final-step350 evaluation was submitted as `job_dbmievbrb0h007lgaje0`, one H100, borrowing true/high, with the existing recovery supervisor and a dedicated result verifier. Its state is under `qwen3-all-eval32-20261105/jobs/q3-p4b-opd-hard-s350-eval32-20261106/`. Resolution of the best/final/control tasks is recorded separately in `qwen3-4b-prime-student-opd-20261105/resolved-evaluations-hard.json`; the original hashed handoff is preserved.

The first completed original-base continuation, 1.7B easy seed43, reached1000. Raw best950 has verified n32 pass@1 74.1771%, pass@32 95.00%. Registries now point to this final selected result and preserve prior-phase lineage. `reconcile_completed_qwen_eval32.py` performs this promotion only with training-selection, artifact and SDK/worker completion evidence. A dedicated `watch_continuation_eval_results.py` verifies future completed continuation evaluations and refreshes the registry. Primary comparisons now include hard 4B-prime OPD; extended RL comparisons remain explicitly provisional.

The dead local read-only Kubernetes proxy was repaired earlier this goal continuation, with the same context/identity and pod/log GET restrictions. Recovery receipt: `.scale_train_supervisors/proxy-recovery-20261106.json`. Existing training/recovery controllers remain live; no training job was restarted for an observation timeout.

## 2026-11-05 — requested hard 4B-prime OPD step250 n32 evaluation

User explicitly requested step250 of `q3-opd-q4bh-s560-to-q4b-init-p4b1000-pgk1-v1-20261105-s42` while the broader monitoring goal is paused. Submitted only this evaluation: `job_dbmfmla6jud007gk876g`, one H100, borrowing true, priority high, automatic recovery. Exact immutable HF checkpoint verified; 300 hard validation questions ×32 responses, pinned original dataset and evaluator, pass@1/2/4/8/16/32 and own-sample NLL. Training remains untouched.

State/results: `.scale_train_supervisors/qwen3-all-eval32-20261105/jobs/q3-p4b-opd-hard-s250-eval32-20261105/`. Dedicated `watch_result.py` verifies question/response identity, grading-derived metrics, artifacts and terminal worker/SDK status, and writes `results.md`. Registered separately as a user-selected checkpoint; future final-best selection is preserved.

## 2026-11-05 — authorized base RL extensions without early stopping

User requires seeds 42/43/44, easy/medium/hard: 1.7B to step 1000; 4B easy to 1000, medium to 750, hard to 650. All new continuations borrowing true, priority high, automatic full-state recovery. No early stopping. 1.7B hard seed42 already at 1000 with verified best n32; seventeen other continuations are transitioning.

Authoritative plans and receipts: `.scale_train_supervisors/qwen3-base-rl-noes-20261105/`. All seventeen dry runs and source full-state audits passed before action. `transition.py continue` is executing sequential retire/copy/submit for each run; exact original jobs are retired, complete model/Adam/scheduler/RNG/data state is copied into isolated new prefixes, and original W&B IDs resume. At this note four 1.7B supervisors have started, three confirmed jobs admitted; copies and remaining launches are ongoing. Never duplicate a launch intent or restart the active transition because it is quiet.

New local controllers: `watch_status.py`, `watch_recovery.py`, separate rolling-cleanup owner, and `completion_eval.py`. Post-completion selection requires complete original-plus-continued validation history, exact requested final step, clean worker exit and full checkpoint audit; it selects raw maximum, earliest tie, and verifies immutable HF source before launching 300×32 eval with existing pinned evaluator. Never trust no-early-stop trainer final `best_hf` alias as scientific best selection. Eight selection tests passed. Historical evaluation records are preserved.

Unaffected: hard 4B-prime OPD, revised very-hard 1.7B/4B/14B, and 14B hard42/43. Two 14B hard jobs remain borrowing false as previously authorized. Observer group migration pending until new jobs exist.


## 2026-11-05 20:06 UTC — consolidated evaluation completion audit and training monitoring handoff

- Previous goal turn completed the final two evaluations and verified hardprimeOPD260, with one older receipt schema still to reconcile. This turn ran the standard medium-5 completion verifier successfully, then audited all11 exact job IDs, all21 task statuses, and manifest hashes against launch intents. Created all-initial-evaluations-complete.json. No pending evaluation jobs remain; this is not completion of the full goal.
- Updated the hard control table in QWEN3_4B_PRIME_STUDENT_OPD_20261105.md: original4Bhard560=40.104167%pass@1/87.666667%pass@32, direct4B-primehard750=30.927083%/77.0%. Both hard controls and worker/SDK completion are verified. The previously noted documentation update is now finished.
- Created figures/qwen3_primary_eval32_comparison_20261105.md and companion provenance JSON:12 experiment rows,34 primary verified checkpoints/68 numeric score cells, including directRL,OPDv1,two-stage,4B-prime anddistilled1.7B initializations. Pending hardprimeOPD remains labeled Training; no final score inferred. Other two verified registry checkpoints are completed replicas. Full registry remains36/49 verified/reusable,13 awaiting final training selection.
- Verified4Bhardseed43 new raw best37.520833%@290 and1.7Beasyseed43@880=72.666667%,3/5 stopping misses. Saved four-b-hard43-step290-complete-agreement.json andone-p7b-easy43-step880-complete-agreement.json. Watch easy43 validations890/900 without stopping it early. HardprimeOPD continues after260=40.229167%,best41.229167%@250,1/10misses.
- Observer82840 ended normally20:02:02. Started successor14130 at20:02:22, due21:02:22UTC. Poll14130; do not restart a duplicate. Its initial historical eval events refer to completed jobs, not new submissions. Initial direct census16Running/66H100s,17Succeeded,no missingworkers. Training remains4/20complete and16running;false2jobs/16GPUs,true14jobs/50GPUs.
- All16 cleanup heartbeats remain healthy underPID237015. No GPU mutation, failure, or worker replacement observed. New commands continue using bash login=false and source .scale_train_supervisors/task_tmp_env.sh. Medium-5 SDKsession82480 andcomparison generation52174 completed; only observer14130 is pending. No exec cells pending. Continue original16 unfinished training runs and verify/select/submit the13 remaining student-checkpoint evaluations as they finish. KeepGemma,30Bteachers,retiredveryhardandcompletedjobsstopped.

## 2026-11-05 20:00 UTC — all bulk outputs verified; finish consolidated completion audit

All21 bulk tasks are artifact-verified and all11 jobs report COMPLETED_RECEIPTS. Latest hard14B→4B student140 scores35.59375/89.333333 (cap-hit2.125%); original4B hard RL560 scores40.104167/87.666667 (zero cap hits). Hard-2 andhard-controls have fresh standard completion receipts. Registry now36/49 verified/reusable,13 awaiting final training; no evaluations remain running. Originaltraining4/20complete,16running66H100s. Goal remains active.

Consolidated receipt creation correctly halted because medium-5 has the older WORKER_COMPLETION_VERIFIED receipt schema rather than the standard COMPLETED_VERIFIED schema with task count and supervisor-exit check. This is an audit-schema difference, not a demonstrated GPU failure. Started the standard verify_eval_completion.py for medium-5; capture/poll its tool session from the latest result. After it succeeds, finish all-initial-evaluations-complete.json (all11 exact IDs,21 verified tasks) and update the hardcontrol table in the prime-student report; that report still says teacher560 is pending. The failed combined update stopped before creating the consolidated receipt or changing that doc. The all-eval32 reports and original4B comparison ARE updated.

User asks whether hard4B-prime OPD has plateaued. Current verified state:best41.229167%@250,latest40.229167%@260,1/10misses,worker263 at19:57:48. Recent220/230/240/250/260 scores40.6042/40.3542/39.625/41.2292/40.2292. Saved hard-step260-complete-agreement.json; refreshed full20-row training report and appended OPD260 note. Continue current stopping rule.

Observer82840 remains live until20:02:02UTC; poll and renew only after confirmed completion. SDK77212 and80526,refresh18007 and54324 finished. Medium-5 standard completion check is the other pending handle. Use bash login=false and source .scale_train_supervisors/task_tmp_env.sh for local commands. No GPU mutations or new failures. Continue all16training and required future final-checkpoint evaluations; keepGemma,30Bteachers,andretiredveryhardstopped.


## 2026-11-05 19:46 UTC — three further evaluations verified; local temporary storage failure mitigated

- Previous goal turn was progress: verified harddirect4B-prime n32,revised14B140,and20-jobSDKallocationaudit. This turn verified three further checkpoint evaluations and two whole-batch completions, and repaired an actual local temporary-file failure. Goal remains active.
- Hardtwo-stage4B→1.7B best110=19.25%pass@1/73.0%pass@32,meanlength3568.5908,cap-hit0.041667%,ownNLL0.679348603. Extra first stage is1000off-policy steps; compared with4BteacherOPDdirectfrombase280(18.53125/74.0),two-stage gains0.71875pass@1points andloses1.0pass@32point. Jobhard-3 job_dbmcklq6jud00884s10g finished19:35:02 andhasfullSDKCOMPLETED/workerSucceededexit0/PASSK32_DONE/supervisor-exitedreceipt.
- Hard14B→1.7B OPDv1 best210 finished19:40:35 andfullyartifactverified19:42:00:16.739583%pass@1/74.333333%pass@32,meanlength3732.8044,cap-hit4.5625%,ownNLL0.355386246. This useshistorical14Bhardteacher160,not thecurrentlyrunning14Bredoteachers. Preserve thecap-hitqualification. Its containinghard-2jobcontinues14B→4B;do notmarkwholejobcomplete.
- Medium14B→4B OPDv1 best330 finished19:42:20,fullyartifactverified19:43:54:62.989583%pass@1/95.666667%pass@32,meanlength3240.4984,cap-hit0.15625%,ownNLL0.643799614. Direct4BRLseed42reference65.0/96.666667;observedOPDdifferences−2.010417/−1.0points. Medium-2 job_dbmce7i6jud007gk86v0 hasfullSDK/worker/artifact/supervisorcompletionreceipt. Updatedhard1.7Bcomparisonandcreatedfigures/qwen3_4b_eval32_20261105.md. Allnewresults300questions×32freshresponses,2400ownNLLsequences,withdata/trace/grade/protocolidentityverification.
- Actual localfailure: a zsh heredoc command emitted "write failed: no space left on device" after evaluationverificationhadcompleted. Shared/tmp was100%used(~28TBvolume,23GBavailable on immediatecheck);root98%. Scopedourmanualorchestrationtemporaries toprivateEFS .scale_train_supervisors/task-tmp (0700),with .scale_train_supervisors/task_tmp_env.sh. Verifiedtempfilelocationandread/write,thencompletedtherequiredSDK/verifiercommandsfromthere. IMPORTANT futureexeccommands: shell=/bin/bash,login=false,firstline `source .scale_train_supervisors/task_tmp_env.sh`. This avoids zsh/default/tmp heredocs androutesPython/childtempfiles toEFS. A custom shellscript viaexec_command shellparameter wasnot honored(toolfellbackto/bin/sh);that trialscriptwasdeleted. Do notuseit. Nootherusersfiles,caches,checkpointsortemporarydatawere deleted. Broadduwasinterruptedandbothduhandlesclosed;do notrescanall/tmp. Shared/tmp laterhad202GBfree,butkeepourprivateEFSroute. NoGPUworkerrestartsorremotetrainingfailures.
- Storage mitigationreceipt: local-temp-storage-mitigation-20261105-1939.json. All16existingcleanupheartbeatsandfourtrainingmonitorsremainedhealthy;cleanuphealthrefreshed1946. Persistentoldermonitorswerenotrestartedormutated;thenewtemporaryenvironmentappliestooursourcedlocalcommandsandtheirchildren.
- Currentcoverage34/49bestcheckpointsverified/reusable,2evaluationtasksinprogress,13awaitfinaltrainingselection. Bulk19/21tasksverified,ninejobscomplete,twojobsrunning4H100s. Remainingreadytasksoriginal4BhardRL560and14B→4BhardOPD140. Originaltraining4/20complete,16running66GPUs. Direct19:44:39census18Running/70H100s;borrowingfalse2jobs/16GPUs,true16jobs/54GPUs. NoobservedGPUfailuresorworkerreplacements.
- Latesttrainingchanges:1.7Beasy43@870=72.5%,2/5misses(best74.208333%@760);1.7Bmedium44@600=33.770833%,newrawbest,0misses;1.7Bhard44@670=11.833333%,1/5misses;4Bmedium44@340=64.75%,0misses(rawbest64.770833%@300). HardprimeOPD isvalidating260afterits250improvement/reset;donotstopbeforeagreedrule.
- Onlypendingtoolsession isobserver82840,due20:02:02UTC;pollsamehandle,renewonlyafteractualcompletion. Resultrefresh64003,78258,51095 andcompletionchecks84902,28495finished. Broaddu51725exited130afterSIGINT;1979finishedwithpermissiondeniedentries. Noexeccellpending. Continueall16trainingandtwoevaljobs;keep30Bteachers,Gemma,retiredveryhardandcompletedworkersstopped. Noapprovalorblocker.


## 2026-11-05 19:35 UTC — hard direct4B-prime evaluation and revised14B140 verified

- Previous goal turn made progress: verified three fresh checkpoint evaluations, hardprimeOPD250 improvement, and two completed evaluation workers. This turn continuously polled observer82840, completed a fresh20-jobSDK allocation/state audit, verified one further checkpoint evaluation and the revised14B140 training checkpoint, and updated the comparison report. Goal remains active.
- Direct4B-prime RL hard best750 n32 evaluation finished19:30:32 and fully artifact-verified19:33:41:pass@1=30.927083%,pass@32=77.0%,meanlength2387.3846,no truncation,ownNLL0.774841069 across2400sequences. Saved exact300×32 dataset/trace/grade/protocol evidence in jobs/q3-all32-hard-controls-20261105/result-verification-latest.json. Its containing job still runs original4Bhardteacher560;do not mark the whole job complete or repeat the direct4B-prime task. Updated the main prime-student OPD report with a separate hard n32 control table. Historical direct4B-primehard was manually stopped before plateau; preserve that qualification.
- Revised14Bveryhard140 fully verified at newbest11.8125%,zero stoppingmisses,all33checkpointfiles/eight-rank state and worker/W&B agreement. Evidence qwen3-very-hard-zero8-20261104/fourteen-b-very-hard-step140-complete-agreement.json. Workeradvanced141.1.7Beasy43@860=72.770833%,1/5misses(rawbest74.208333%@760).4Beasy43@730=88.75%,missesreset0;4Beasy44@680=89.416667%,zero misses,tying priorrawbest610. No trainingcompletion or stoppingtrigger.
- Fresh SDK audit active-sdk-allocation-audit-20261105-1929.json verifies all20 jobs IN_PROGRESS with exact GPUs,oneinstance,borrowing,highpriority,team egp andproduct train.enterprise_rlvr. Borrowingfalse2jobs/16H100s;true18jobs/58H100s. Direct19:34:32 census20Running/74H100s,no absentworkers or observedfailures. Lasthealthreceipt monitor-agreement-health-20261105-1931.json has16healthycleanupheartbeats andno agreementcontradictions; then-pending W&B rows resolved normally.
- Currentcoverage31/49bestcheckpointsverified/reusable,5evaluationtasksinprogress,13waitingforfinaltrainingselection. Bulk16/21tasksverified:sevenjobscomplete,fourrunning8H100s. Remainingtasks:14B→4Bmedium,14B→1.7Band4Bhard,two-stage4B→1.7Bhard,original4Bhardteacher560. Originaltraining4/20complete,16running66H100s. Mainall-eval32 CSV/JSON/Markdown refreshed.
- No GPU submissions,cancellations,restarts or code/config changes this turn. SDKsession45684 andresultrefresh66517 completed. Observer82840 remains the only open tool session,due20:02:02UTC;pollsamehandle. No exec cells pending. Continueall16trainingandfourpendingevaljobs;keepcompleted,Gemma,30Bteachers,andretiredveryhardstopped. Noapprovalorblocker.


## 2026-11-05 19:26 UTC — hard prime OPD improves; three more checkpoint evaluations complete

- Previous goal turn was progress: completed two batch audits and verified14B hard43@230. This turn maintained a live observation window, audited all22 then-active recovery supervisors (exactly one each), verified new training results, and completed three more checkpoint evaluation tasks. No GPU jobs were restarted or submitted.
- Hard4B-prime-student OPD250 is fully verified at a new raw/tracked best41.229167%, resetting stopping misses from8 to0. All21 files/four scheduler-RNG states and worker/W&B agree; evidence hard-step250-complete-agreement.json. Validation took1006.306s: start19:02:01,generation end19:17:58,grading/stopping state19:18:46,checkpoint upload and metric19:20:08. Quiet interval was normal validation/save activity. Worker continued251+. Local cleanup PID237015 removed22 oldrollingobjects after the worker's known S3DeleteObject deferral. Updated OPD comparison table/current narrative and training report. Do not preselect220 or stop at260; the reset changes the next stopping decision.
- New32-response evaluations fully artifact-verified: original4B RL→1.7B OPDv1 hard best280=18.53125%pass@1/74.0%pass@32,length3553.54,NLL0.681629259;14B RL→1.7B OPDv1 medium best340=33.479167%/85.0%,length3571.32,NLL0.920779661;historicaltwo-stage4B→1.7B medium best120=38.78125%/88.333333%,length2965.48,NLL0.589223958. All300questions×32responses,fulltrace/grade/data/protocol verification and2400-sequence ownNLL. The two-stage run has an additional1000off-policy steps before OPD.
- Hard-1 job_dbmceti6jud00884s100 finished19:21:41 andmedium-3 job_dbmck126jud007gk8700 finished19:23:19. Both now have full SDKCOMPLETED/workerSucceededexit0/PASSK32_DONE/supervisor-exited receipts. Medium-2 still runs its14B→4B checkpoint;onlyits1.7Btaskiscomplete. Do not equate that partial task with whole-job completion.
- Registry coverage now30/49verified/reusable,6tasksinprogress,13waitingforfinaltrainingselection. Bulk15/21tasksverified,sevenjobscomplete,fourrunningon8H100s. Originaltraining4/20complete,16running66H100s. Direct19:24:24census20Running/74H100s;borrowingfalse2jobs/16GPUs,true18jobs/58GPUs. All16cleanupheartbeatshealthy. No worker replacements or GPU failures observed.
- Other verified progress includes1.7Bmedium44@590=33.291667%,4Bmedium43@460=62.229167%,bothzero stoppingmisses;revised1.7Bveryhard540=4.333333%;14Bhard42@340=50.041667%,2/10misses(rawbest54.520833%@290). Current20-row report is figures/qwen3_active_training_20261105.md. Updatedmediumcomparison andcreatedhardcomparison figures/qwen3_hard_1p7b_eval32_20261105.md;all-eval32 CSV/JSON/Markdown refreshed.
- Observer82840 remains the only open tool session, due20:02:02UTC;pollsamehandle. Resultrefresh46168 and65847,completionchecks2697 and30928 allfinished. No exec cells pending. Goal remains active. Continuefourpendingevaljobs andall16trainingruns,thenverify/select/submitremainingcheckpoint evals. Keep30Bteachers,Gemma,retiredveryhardandcompletedGPUjobsstopped.


## 2026-11-05 19:07 UTC — medium and hard 4B-prime teacher evaluations verified

- Refreshed all 11 submitted non-30B evaluation batches. Two additional checkpoint tasks passed full artifact verification: 4B-prime RL to 1.7B OPD v1 medium best230 = 38.395833% pass@1 / 85.333333% pass@32; hard best250 = 17.364583% / 62.666667%. Both use the canonical 300-question validation split with 32 fresh responses per question. Their containing jobs remain IN_PROGRESS because the separate two-stage checkpoint tasks are unfinished; no claim of whole-job completion.
- Bulk completion is now 12 of 21 checkpoint tasks; five jobs completed, six running on 12 H100s. Full 49-checkpoint registry: 27 verified/reusable, nine evaluation tasks in progress, 13 awaiting final checkpoint selection. Refreshed the all-eval32 CSV/JSON/Markdown reports and the medium 1.7B comparison.
- Relative to direct 1.7B RL seed42, 4B-prime teacher OPD improves medium by 3.645833 pass@1 points and 1.333333 pass@32 points; hard by 3.770833 and 7.0 points. These remain validation-selected results, not an independent test evaluation.
- Observer82840 remains active through20:02:02 UTC. Direct19:06:10 census:22 Running/78 H100s, no missing workers. Training remains4/20 complete and16 running. Cleanup PID237015 exists. No GPU mutations, new submissions, or observed failures this turn. Keep all30B teachers excluded. Result-refresh session52172 completed normally; only observer82840 remains pending. Goal remains active.


## 2026-11-05 18:56 UTC — cleanup lifecycle repaired; medium4B→1.7B eval verified

- Previousgoalturnwasprogress:verifiedhardOPD240 andnormal17-minutevalidation,keptalltraining/evaluationsrunning. Thisturnfoundandfixeda real observer-replacement sideeffect:all16per-runrollingjanitors exited because they were tied to oldtmuxsupervisor sessions. GPUtraining and checkpointuploads were unaffected;stalerollingobjects accumulated temporarily.
- Added monitor_qwen_rolling_cleanup.py:onepersistent localprocess,per-runflocklocks,four concurrent cleanup calls,per-runheartbeats,60-secondpolling,independentof tmux. Uses the unchangedfull_checkpoint_s3.py nonfinalizingroutine;verifies durablepermanent/rolling checkpoints,preservesnewer/inflightstate,anddoesnotdeletepermanentcheckpoints. Exact16rootsmatchedactiveplansandliveadoptedsupervisorsbeforestartup. All16firstsweepssucceededwithACTIVEheartbeats;staleobjects reclaimed. Currentowner PID237015;deployment/config/verification in qwen3-all-eval32-20261105/{cleanup-monitor-deployment.json,active-cleanup-config.json,cleanup-first-sweep-verification.json}. Originalper-runtmuxjanitors arenolonger authoritative;do notstartduplicateowners whilethisprocessholdslocks. NoGPUjobsrestarted.
- Medium-1evaluationfinished18:53:07. New4BRL→1.7BOPDv1 best380 scores37.375%pass@1/88.66667%pass@32,meanlength2570.39tokens. Bothbatchtasksfullyartifactverified;SDK/workercompletionverification started separately. Totalcoverage25/49bestcheckpointsverified/reusable;11tasksinprogress;13awaittraining. Fivebulkjobscomplete,sixrunning12H100s;overall22Running/78H100s at18:55:23.
- Observer51652 is stillrunning,started18:51:18anddue19:01:18;pollsamehandle. No GPUworker failures orpreemptionsobserved. Sourcecode/S3cleanupchange islocalonly;submittedtraining/evalmanifestsremainunchanged.30Bteachersremainexcluded.

-18:58follow-up:medium-1 SDK/worker/artifact/supervisorcompletion allverified(job_dbmcdc274hdg07l251eg,two tasks),receipt completion-verified.json. Medium4B→1.7BOPD380=37.375%pass@1/88.66667%pass@32,NLL0.606113,length2570.39,truncation0.02083%;directRLseed42=34.75/84.0. Updated figures/qwen3_medium_1p7b_eval32_20261105.md. Cleanupmonitor PID237015completed all16initialsweeps andanothercycle;maxheartbeatage16.4s,noerrors. 4Bmedium44newbest63.79167%@330;4Bveryhard43011.79167%;14Bveryhard13011.22917%;allstilltraining. Observer51652stillrunninguntil19:01:18;nootherexecsessionspending. Continueverifyingnewevalcompletionsandtrainingcheckpoints;goalnotcomplete.

## 2026-11-05 18:44 UTC — medium seed43 evaluation complete, continued live monitoring

- Previous goal turn was progress: launched all ready non30B evaluations, repaired completion observations, prepared revised-zero8 evaluation code/data. This turn verified new completion and preserved fresh checkpoint evidence. Goal remains active; originaltraining4/20complete,16running.
- Medium seed43 best470 n32 evaluation job_dbmckhq74hdg07l251g0 finished18:41:28, workerexit0 andSDKCOMPLETED. Full300x32 trace/grade/protocol/NLL verification passed. pass@1=32.625%,pass@32=87.66667%,NLL0.37850215,meanlength1165.59,no truncation,2400NLLsequences. Repaired supervisor recognizedcompletion18:41:42 withzero relaunches. Completion/result receipts saved in jobs/q3-all32-medium-5-20261105.
- Current49-checkpoint coverage:23verified/reusable,13tasksinprogress,13awaitingfinaltrainingselection. Newbulk11jobs:threecomplete,eightrunningon16H100s. Direct18:42:39census24Running/82H100s overall:16training/66GPUs plus8eval/16GPUs. Borrowingfalse2jobs/16GPUs;true22jobs/66GPUs. No new worker failures or preemptions observed. Both hard-control tasks started under their original submittedID.
- Direct podlog confirmed hardprimeOPD quietperiodisvalidation240(start18:29:25);latestupdate239finite,not a demonstrated failure. Continuewatchingitsnormalvalidationduration. 4Bmedium43 advancedthrough450=62.29167%,stoppingmissesreset0;4Beasy43 newrawbest89.5%@700,zero misses. Both passed fullcheckpoint/worker/W&B agreement. Saved combinedevidence receipts and updated standalone20-run trainingreport figures/qwen3_active_training_20261105.md.
- verify_completed_replica.py now checks detached supervisors as well as tmuxsessions, matching the new recovery deployment. Livecheck identified exactlyone activeeasy43observer andzero observersforcompletedmedium43/easy44;noGPUactionsneeded.
- Observer54197completed18:40:03. Observer58721 is RUNNING18:40:37–18:50:37;pollthe samehandlebeforestartinganother. Resultrefresh4830,SDKcompletion30020,anddetached-observercheck90475finished. Nextverify anynewbulkoutputs,watchprimehard240,andpreparefutureevaluationsonlyafteractualcompletion. No30Bteacherjobs,Gemma,orretiredveryhardrestarted.

-18:47 update: easy-3 finished18:44:15 and fully verified, including SDKCOMPLETED,exit0,exitedsupervisor. 4B-primeRL→1.7B OPDv1 best330 easy scores75.36458%pass@1/96.66667%pass@32,meanlength1556.47;seed44directRL best570 scores73.20833/97.0. Nine fresh checkpoint evaluations finished in the newbulkbatch;24/49totalcoverage nowverified/reusable. Fourbulkjobscomplete,sevenrunning14H100s;overall23jobs/80H100s at18:46:41. Added readable easycomparisonreport qwen3_easy_1p7b_eval32_20261105.md. User asks which evaluations finished recently;provide table of nine with pass@1/pass@32 and steps. Observer58721stillrunninguntil18:50:37. No30B changes.

## 2026-11-05 18:37 UTC — exclude 30B teachers, submit ready evaluations, repair completion observations

- User correction: ignore all 30B experiments. Excluded the four 30B-teacher two-stage checkpoints before submission, preserving STOP guards for medium-4 and hard-4; neither has a launch intent or job ID. The remaining Qwen experiments still use their established Qwen3-30B-defined difficulty dataset. Registry now covers 49 best checkpoints, excluding intermediate-teacher FLOPs sweeps and retired data.
- Submitted ten new evaluation jobs for 19 checkpoint tasks on borrowing true/high, 19 H100s requested total (nine two-GPU batches and one one-GPU batch). All ten allocations, pinned code/manifests, image digest, TP1, n32, own-NLL and W&B destination passed SDK/runtime verification at18:31. IDs and receipts are in qwen3-all-eval32-20261105/jobs and submission-verification-latest.json. None are 30B-teacher runs.
- Easy-1 and easy-2 are completed and fully artifact-verified (four checkpoints). At18:34 the registry has22 verified/reusable bests,12 evaluation tasks in progress,three planned,12 waiting for training. A further ready two-GPU hard-controls batch was prepared and its supervisor started; job ID still pending at18:37. It contains original4B hard560 and direct4B-prime hard750, which need not wait for current prime-hard OPD. Add its exact separate-control reference to the hard handoff after submission so prime-hard preparation does not duplicate these controls.
- Existing medium prime-student comparison finished18:19:39, all four tasks verified18:23:34. SelectedOPD170:63.90625% pass@1/95.66667% pass@32;final270:64.13542/95.66667;teacher510:65.0/96.66667;direct4B-primeRL870:61.33333/92.33333. Updated the medium handoff and report to complete.
- Found a completion-observation bug: aws CLI timeouts were conflated with missing markers. Supervisor called cancellation on already-completed medium/easy-2 jobs and submitted one redundant medium replacement job_dbmck1274hdg08bpb3qg. Its worker reused all four existing S3 outputs and exited0 at18:27:01. Original and replacement both currently report COMPLETED, with successful worker exits; preserve this incident instead of treating it as a training failure.
- Fixed core supervisor completion reads to distinguish definite absence from unavailable reads; unavailable evidence now defers submission/cancellation/relaunch and cannot certify completion. Added persistent bounded boto3 reads to SDK/proxy wrapper to avoid repeated CLI import delays. All46 supervisor regression tests passed. Reattached eight active eval supervisors to their original IDs and deployed the same repair to16 active Qwen training observers, preserving GPU workers, original IDs, launch settings, and process environments. Deployment receipts record old/new local PIDs. Verify adoption has completed after imports. No GPU training was restarted.
- Added revised very-hard evaluator support: manifest-bound revision, canonical validation split, mandatory very-hard validation-file hash, and pre-generation hash check. Fifteen manifest tests and bash syntax check pass. Uploaded content-pinned artifact s3://scale-ml/genai/rl-distill/code/rl-distill-eval-zero8-e3813337b3f1b4dc.tar.gz, remote SHA-256 verified. Base code0773a137 plus only validator/entrypoint patches; generator/grader/NLL/template remain pinned. Readiness and correct300-question raw validation identity (SHA6ad7dd9d9415b83c79e113311bd4270d170a49431b741e81034f7fa54c5b750f) are in very-hard-support/. No very-hard eval GPU submission until final selection.
- New reusable local tools: verify_bulk_eval_submissions.py, refresh_all_eval32_results.py (writes CSV/JSON/Markdown comparisons), prepare_hard_controls_eval32.py, and prepare_very_hard_eval_support.py. Do not rerun preparation scripts blindly or overwrite submitted manifests. Reports: figures/qwen3_all_eval32_20261105.{md,csv,json}.
- Original training goal remains4/20 complete,16 running;easy/medium prime-student comparison complete,hard training running. Original goal remains active. Keep Gemma,retired very-hard,30B-excluded and completed runs stopped. Observer54197 is running until18:40:03;poll that same session before starting another. Further work: confirm hard-control ID/runtime;finish separate-control handoff;verify repaired observer adoption;refresh new eval results;then select/evaluate remaining replicas,prime-hard,and revised very-hard1.7B/4B as training completes.

-18:39 follow-up: hard controls submitted as job_dbmcpvq74hdg07l251gg and passed SDK/runtime/image verification at18:38:40. All11 new batches/21 tasks are submitted. Nine eval jobs remain Running (17H100s);two completed. Current coverage22 verified/reusable bests,14 tasks in progress,13 awaiting final training checkpoints (includingprimehard). Hard handoff and preparer now bind separate controls to prevent duplicate evaluation. All16 repaired training observers logged adoption of their exact original IDs and remain healthy; no GPU workers restarted. Direct18:38:26 census25Running/83H100s for this goal:16training/66GPUs plus9eval/17GPUs. Borrowingfalse2jobs/16GPUs;true23jobs/67GPUs. Updated registry and all-eval32 CSV/JSON/Markdown report. SDK21915 and result-refresh1082 completed. Observer54197 remains the only open observation handle, due18:40:03. Goal remains active.

## 2026-11-05 18:10 UTC — completed medium43 and expanded all-Qwen32-response evaluation goal

- User explicitly requested filling every missing32-response validation evaluation for1.7B/4B RL and OPD, using borrowingfalse ortrue whichever starts faster. Proceeding with main E/M/H comparisons,4B-prime anddistilled1.7B,completed two-stage comparisons,seed43/44 replicas and revisedvery-hard1.7B/4B after completion. Optional async question asks whether historical intermediate-teacher/FLOPs sweeps should also be included; no reply yet. Do not wait to launch primary gaps. Keep abandonedv2/8B attempts and retiredvery-hard data separate.
- Full checkpoint registry has53 selected-best models:14 verified/reusable,oneexistingrunning(original4B medium teacher),threeexistingplanned(primehardOPD andoriginal/directprimehardcontrols),12assignedinitialnewbatches,11additionalready,and12waitingfortraining. Registry:.scale_train_supervisors/qwen3-all-eval32-20261105/checkpoint-registry.json. Existing final-endpoint evaluations remain reported separately; newly missing evaluations target best checkpoints.
- Prepared all12 originalOPD best exports from fresh history audit, verified remote complete markers/files, pinned evaluator0773a1370993f53156237f8b303ef66c0a4e790f, unchanged code, dataset/prompt identities. Six2GPUtrue/high jobs each have two immutable tasks and the established recovery supervisor. prepare_all_qwen_eval32.py completed. submit_all_qwen_eval32.py is RUNNING in tool session55510, submitting sequentially after dry-runs and namespace/intent checks. Do not invoke a second submitter or edit its inventory.json concurrently. Confirmed IDs:easy1 job_dbmcc8a6jud007gk86ug;easy2 job_dbmccsi74hdg07l251e0;medium1 supervisor3016074 started,nextIDpending. Source commands and manifests are under group/jobs/*.
- Additional-primary-history-audit.json contains three4B-prime-to1.7B OPDs andsixhistoricaltwo-stage OPDs. All finished exceptq4bh-toq1p7b W&Bcrashed due authorizedmanualstop120, documented PROGRESS_LOG5277–5281;best110=19.6875%. NoGPUtraining restart required. Remaining ready tasks also include completed1.7B easy44best570 andmedium43best470. Prepare these11exports/batches next; avoid collisions with initialsix.
- Direct1.7B medium43 completed naturally520 at17:57:03,final31.3333%,best33.2083%@470. SDK17:57:51COMPLETED;supervisor cleanly recordedCOMPLETED_RECEIPTS17:58:07 andexited. New reusable verify_completed_replica.py initially rejected missingW&Bbaseline0; baseline-worker-metrics.json/checkpoint-agreement establish rejected-on-resume0=9.5417%. Verifier now accepts only this explicit audited baseline exception and passed fullcompletion. Receipt:runs/q3-1p7b-rl-medium-s43/completion-verification.json. No restart/submissionduplicate. Originaltraininggoal4/20complete,16running.
-14B hard43 newbest51.1458%@220 is fullyverified (up2.1875pp),zero misses. Savedhard43-step220-complete-agreement.json andupdatedreport. Currenthard42 remainsbest54.5208%@290/latestverified53.5417%@320. HardprimeOPD220rawbest40.6042%,6/10misses remainsrunning.
- Mediumdirect4B-primeRL870 evaluation completed18:03:13,verified18:09:34:pass@1=61.3333%,pass@32=92.3333%,NLL0.490229,2400sequences,length1834.00,truncation0.0625%. SelectedOPD170 scores63.90625/95.6667:observedgains2.5729/3.3333pp. Savedresult-verification-three-tasks-20261105-1809.json,updateddocsandobservationalhandoffs;originalsubmittedmanifestunchanged. Onlyoriginal4Bteacher510remainsrunning.
- Observer6098completed18:01:01. New observer25301 RUNNING18:06:51–18:16:51;pollsamehandle beforestartinganother. It now includes newbulkjobs once states containIDs. Lastpre-bulk census17Running/68H100s,fiveSucceeded:52GPUstrue,16false. Bulk adds allocations as admitted. SDKreceipt sdk-census-20261105-1758.json confirms originaltrackedstates. Tool sessions5811,99506,63244,89059,99700finished;pending55510submitter and25301observer. No exec cells pending.

## 2026-11-05 17:50 UTC — seed-42 base RL/OPD audit and continued monitoring

- Audited fresh complete W&B validation histories, configs and states for nine original seed-42 easy/medium/hard RL runs, the current 14B-hard seed-42 redo and twelve matching OPD v1 runs. Successful source: `.scale_train_supervisors/seed42-rl-opd-audit-20261105-1745.json`; the earlier1743 scan_history attempt failed on W&B's step-column schema and is superseded, not a training failure. Report with all scores, final steps, stopping judgments and W&B links: `figures/qwen3_seed42_rl_opd_status_20261105.md`.
- Corrected analysis replay to reset in-tolerance misses only when miss_tolerance is positive, matching implementation. Exactly two original RL runs hit their rule (1.7B medium760,4B medium590);four hit caps;three14B were manually canceled to distill. Original14B final counters easy2/10,medium4/10,hard4/10. All twelve OPDs finished. Final-config replay matches all six14B and three1.7B OPD endings;the extended historical4B-teacher OPDs need their operational config history and must not be interpreted from this replay alone.
- Current14B hard42 remains best54.5208%@290/latest verified53.5417%@320/0 misses,worker329. Existing hard14B OPDs use original50.2292%@160,not this stronger redo. Explained that cap/manual stop does not establish convergence;14B medium/hard are the weakest original-teacher convergence claims. No new launch or extension is authorized by this status question.
- New durable agreements saved for revised14B very-hard110=11.0417%,direct4B hard44@260=33.6875%,and current4B-to4B-prime hardOPD220=40.6042%. All worker/checkpoint/W&B records VERIFIED. HardOPD220 is a raw new maximum but only+0.3542pp above tracked40.25%,so six/ten stopping misses remain. Select raw best220 for eventual evaluation if it remains maximal. Revised4B very-hard400=11.9583% also verified this turn.
- Latest medium comparison artifact receipt still has two student tasks verified and teacher510/direct4B-primeRL870 pending in the original running job;do not duplicate or rerun completed tasks. Goal remains active,3/20 training complete and17 running,easy eval complete,medium running,hard waiting for training completion.
- Observer53074 completed normally17:49:13. Latest direct census17:47:17 showed18Running/70H100s,fourSucceeded,no missing active workers. Allocation remains borrowingtrue16jobs/54GPUs,false2jobs/16GPUs. No fatal failure,preemption,restart,cancellation or submission occurred. All tool sessions/exec cells now closed. Detached monitors and full-state recovery continue. Next watch1.7B medium43@520 (currently4/5 misses),hardOPD next validation,and medium control outputs;prepare hard evaluation only after durable completion. Keep Gemma,retiredvery-hard and completed jobs stopped.


## 2026-11-05 17:39 UTC — medium student evaluations verified; historical evaluation scope clarified

- Previous goal turn made progress by verifying both4B easy replica bests and the hard44 stopping state. This turn completed artifact verification for both medium OPD student checkpoints, verified new training checkpoints, reconciled all22 SDK job states, and answered the user's evaluation-scope questions. Full goal remains active:3/20 training runs complete,17 running;easy evaluation complete,medium two-of-four tasks verified with controls running,hard awaiting training completion.
- Medium OPD final270 completed17:26:20;selected170 completed17:28:02. Both passed exact300-question×32-response, dataset/prompt identity, complete traces/grades, recomputed pass@1/2/4/8/16/32 and2400-sequence own-NLL verification17:28:16. Selected170 pass@1=63.90625%,pass@16=93.422250%,pass@32=95.666667%,NLL=0.520324061;final270 pass@1=64.135417%,pass@16=93.570123%,pass@32=95.666667%,NLL=0.523940477. Both cap-hit rates0.041667%;lengths2341.96/2321.03. Retain original selection170. Saved result-verification-partial-20261105-1728.json and updated OPD report plus observational handoff copies. Submitted tasks.json and handoff-at-submission.json were not changed.
- Published logs establish generation took50m16s/48m53s at7453/7596 output tokens/s per GPU, with NLL scoring about95seconds. The earlier quiet interval was successful generation, not a failed worker. Teacher510 started17:26:52 and direct4B-prime RL870 started17:28:28 within the same job. Their outputs remain pending. Do not resubmit or rerun completed tasks; run the existing verifier again when new control artifacts arrive and separately verify final worker/SDK completion after allfour tasks finish.
- Direct1.7B medium43@510 is fully verified31.1458%,best33.2083%@470 and4/5 stopping misses. Saved one-p7b-medium43-step510-complete-agreement.json and updated report stopping state. No trigger yet;watch520. Direct4B medium43@430=62.1875% andmedium44@310=64.2083% are fully verified with zero misses; saved their complete-agreement receipts. Revised1.7B very-hard480=4.3333% and1.7B medium44@550=32.4583% also have zero misses. Revised14B110 and hardOPD220 were still in progress at last check.
- Fresh SDK census17:32:03 confirms18IN_PROGRESS/fourCOMPLETED, no errors, correct team/product/high priority/borrowing/allocation for all22 tracked jobs. Receipt:sdk-census-20261105-1733.json. Direct17:35:50 census agrees18Running/70H100s,fourSucceeded,no missing workers or observed failures. Allocation remains borrowingtrue16jobs/54GPUs,false2jobs/16GPUs.
- User asked what best-checkpoint evaluations are done, then whether other runs also had32 fresh responses. Checked historical reports and d06 completion/evaluation records: distilled1.7B RL-vs-OPD E/M/H all completed300×32 best/final/teacher comparisons;0.6B-to1.7B and1.7B-to4B/4B-to1.7B base matching had32-sample evaluations;selected completed Gemma OPD/control groups also did. Older broad Qwen math-suite evaluations used16 samples except32 on AIME. New seeds43/44,14B hard reruns and revisedvery-hard currently have training validation, not completed dedicated32-sample final evaluations. No new evaluation launches were authorized by these questions. Clarify fresh answers reuse validation questions and do not remove checkpoint-selection bias.
- Observer25152 completed normally17:37:46;verifier41622 and SDK12993 also completed. All tool sessions/exec cells are closed. Detached monitors/supervisors continue. Next start one bounded observer,watch1.7B medium43@520,check revised14B110 and hardOPD220,verify medium controls when available,and continue all remaining training/evaluation deliverables. Keep completed,Gemma and retiredvery-hard experiments stopped. No approval pending.


## 2026-11-05 16:36 UTC — medium OPD complete; four-checkpoint evaluation launched and verified

- Previous goal turn made progress by preparing both remaining evaluations' pinned validation inputs and observing the live workers. This turn completed a required training/evaluation handoff. The full goal remains active: **3/20 training runs complete, 17 still training; 1/3 evaluations complete, medium running, hard awaiting training completion.** No completion or blocked audit passes.
- Medium OPD triggered early stopping at270: final63.8333%, raw/tracked best65.3958%@170, ten misses. The full21-file/four-rank checkpoint passed, worker metrics and W&B agree, and replay of all28 validation records reproduces the first stop exactly at270. Best-HF and run-completion records were published at16:22:59/16:23:00. Worker UID74bdf686-5f4e-47ab-a410-0fbf11db14b4 exited0 at16:23:00; SDK reports COMPLETED and supervisor state is COMPLETED_RECEIPTS. Saved medium-step270-complete-agreement.json and medium-training-completion-verified.json. A CUDA allocator message followed RUN_OUTCOME_WRITTEN during teardown; successful exports, completion and exit0 followed, so no restart was needed.
- Prepared medium's immutable manifest with student best170/final270, original4B RL teacher510 and direct4Bprime RL870. All exact exports, final state, full validation history and identities passed. Manifest SHA25683f60909dbeeb7794e49e93361c60b7fee833b94c3a1f70d664074e91e202da2. The SDK duplicate scan examined5000 jobs spanning Oct31–Nov5 and found no medium evaluation; the output namespace was empty. Authentication was verified under ml-worker in us-west-2.
- The first local submission preparation uploaded the approved manifest, then caught missing WANDB_ENTITY in the per-band overrides before writing a launch intent or spawning a supervisor. It submitted no GPU job. Reused and verified the identical uploaded bytes, explicitly supplied all three W&B account fields, rechecked state/namespace, and started the supervisor once. This issue is resolved. Current handoff medium/hard overrides now explicitly include entity rl-distill, project DAPO and org jwwei-carnegie-mellon-university-org. The submitted medium manifest and handoff-at-submission remain unchanged.
- **Medium evaluation job job_dbmatqq74hdg08bpb3mg is Running**, under supervisor PID4080461. State directory: .scale_train_supervisors/q3-p4b-opd-eval-medium-20261105/. SDK and runtime verify one p5.48xlarge:2 allocation, two H100s, borrowing true/high, team egp, product train.enterprise_rlvr, 48h deadline, pinned evaluator0773a137 and expected image digest a353003dd6e36ac72f367be1593e958033127d0d4f3e6568f843ea82f1e4139e. All nine runtime command checks pass, including32 samples, TP1, own-NLL, manifest identity and W&B account. Worker UID05c0ea6a-092b-4bdb-848b-f7aee9c9e283 started16:29:36 with zero restarts. Student170/final270 tasks started16:32:00/16:32:22; teacher/control are queued inside the job. Results remain pending. Saved submission-verification.json and initial-runtime-verified.json. The observer discovers this job from its state file; no extra controller is needed.
- Current evaluation-handoff.json and its docs copy record two submitted evaluations, easy complete and medium running. Hard awaits training completion. Do not call prepare_completed_evaluation.py for medium again or mutate its submitted tasks.json/handoff-at-submission. Use verify_evaluation_results.py on the medium state directory after outputs appear, and independently verify successful job completion. Hard's local expected validation inputs are ready and its future per-band account overrides are corrected.
- Revised very-hard14B90 is a fully verified new best9.5625%, up0.2708pp over80, zero misses. Revised4B370=10.9583% resets one miss tozero;1.7B450=4.1250% has zero misses. Saved fourteen-b-step90-complete-agreement.json, four-b-step370-complete-agreement.json and one-p7b-step450-complete-agreement.json, plus preceding440 receipt. Updated very-hard report. All previous recovery cases remain closed.
- DirectRL new bests fully verified:1.7B hard43=12.3125%@520 and4B medium43=63.1667%@410; medium43's counter resets tozero. 4B hard43@250=34.6875% also resets tozero. 1.7B medium43@480=31.9792% now has1/5 misses; other running replica counters are zero. Saved all four specific full-agreement receipts and medium44@520 receipt. Updated replica table and validation-snapshot-20261105-1636.json. The newer1.7B hard44@590=12.2917% is checkpoint-verified but pending W&B in the1636 global snapshot; keep it labeled pending until agreement closes.
- Fresh SDK census sdk-census-20261105-1634.json confirms18IN_PROGRESS and4COMPLETED (three training, one evaluation), no errors. Direct16:35:44 census confirms18Running/70H100s, four successful workers, no missing active workers. Borrowingtrue16jobs/54GPUs; false2jobs/16GPUs (14B hard42/43). There are17 training workers plus one evaluation worker. status-20261105-1636.json records all current training results, per-source timestamps, medium launch/completion receipts, allocation and the single pending W&B gate.
- Observer21980 completed16:20:23; observer92737 completed16:30:44. SDK/metadata sessions1979,86719,98317,95415,40200, preparation51503, auth26414, failed local staging17110 and successful staging77019 all completed. **Only observer66943 is pending**, started16:31:26 for600seconds, expected completion16:41:26. Poll it before starting another observer. No training job was restarted or reloaded. No new preemption or actual training failure occurred. Detached monitoring/full-state recovery continue; keep Gemma, retired very-hard and completed runs stopped.
- Next monitor all four medium evaluation tasks and verify saved outputs/grades/pass@k/NLL, close1.7B hard44@590 agreement, watch hardOPD200 and14B hard320/210, and continue every unfinished training run. Launch hard's already-authorized comparison only after its durable training completion. Preserve all pins, teacher identities, raw-best/final selection and optimizer/resume state. No approval pending.


## 2026-11-05 14:46 UTC — completion race fixed and deployed; OPD hard resets stopping

- Full goal remains active:2/20 training jobs and1/3 required OPD evaluations complete;18 training jobs plus the eventual medium/hard evaluations remain. All three requested4B RL→pre-RL4B′ OPD runs were already launched borrowing true/high; no duplicate launch was made. Easy training/evaluation and direct1.7B easy44 remain completed and protected.
- Fixed the supervisor completion race by querying job status before checking durable completion in the inner loop, and persistingCOMPLETED_RECEIPTS while preserving identity in the outer completion guard. Four meaningful regression cases failed against the original code, then all27 relevant supervisor tests passed in1.63s. Scoped diff whitespace checks passed. Source SHA25634b9f698a60771d4e5356296f18fe4a1967e9c57c951e7231078bcaadcd9f245.
- Sequential local-supervisor deployment finished14:40:40. All18 supervisors adopted their original job IDs and pinned images; no GPU worker restarted. Independent aggregate verification14:43:14 checked actual process argument hashes, one supervisor per state file, old PIDs absent, currentIN_PROGRESS state, original job IDs and unchangedRunning worker UIDs. Evidence:`.scale_train_supervisors/supervisor-completion-fix-20261105/deployment-complete.json`, with18 individual VERIFIED receipts and`tests-passed.json`. Deployment session45319 completed successfully. The code/deployment issue is closed; no repeated reload is necessary.
- HardOPD160 is fully verified at a new best40.2500%, exceeding tracked39.3333%@100 by0.9167pp. Both raw/tracked best now160 and the stopping streak resets fromfive tozero. Receipt:`hard-step160-complete-agreement.json`. MediumOPD230 is fully verified63.8542%, best65.3958%@170, six/ten misses; receipt:`medium-step230-complete-agreement.json`. Both continue; no new evaluation is yet eligible. Updated OPD report and comparison, retaining the caveat that historical direct4B′ hardRL was manually stopped before established convergence.
- Hard14B seed42 step300 is fully verified48.2083%, down6.3125pp from best54.5208%@290, one/ten stopping misses. Receipt:`hard-redo-step300-complete-agreement.json`. Diagnostic receipt:`hard-redo-step300-diagnostics.json`: finite loss/gradients, LR1e-6, zero training clip ratio, validation length2950.75→2764.54 and overlong fraction1.125%→0.25%. No crash/nonfinite/cap explosion observed; cause is not established. Continue configured rule and watch310. Hard43 remains47.8542%@190/best48.1667%@170/zero misses. Updated14B report.
- Revised very-hard new fully verified bests:1.7B3.9375%@390,4B10.4792%@330,14B8.7292%@60, allzero misses. Saved/verified`one-p7b-step390-complete-agreement.json`,`four-b-step330-complete-agreement.json`,`fourteen-b-step60-complete-agreement.json`; updated report. All earlier recoveries remain fully closed.
- Direct replica new bests verified:4B medium44=63.6875%@270 and1.7B hard44=13.0000%@540; saved`four-b-medium44-step270-complete-agreement.json` and`one-p7b-hard44-step540-complete-agreement.json`. 4B easy43=89.0417%@550 is also fully verified. Latest replica table/`validation-snapshot-20261105-1445.json` conservatively keep previous verified medium43(1.7B) and hard43(4B) rows while their newer440/230 results await W&B only. Those newer scores have already passed checkpoint audits; no intervention is indicated.
- Fresh SDK census` sdk-census-20261105-1440.json` confirms18IN_PROGRESS and3COMPLETED (two training,one evaluation), no errors. Direct14:44 census:18Running/72H100s, no missing active workers or replacements. Borrowing true16jobs/56GPUs, false2jobs/16GPUs (existing14B hard42/43). `status-20261105-1445.json` records current results, allocation, pending agreement gates and the verified supervisor deployment. Latest source monitor PIDs remain live and snapshots show no errors.
- Tool sessions45319(deployment),42775(SDK),39971(observer),18941(aggregate verification) completed. Read-only observer18679 started14:44:35 for300seconds and remains pending; expected completion14:49:35. Its first census confirms18Running/72H100s and3successful pods. Poll it next; do not create duplicate observers. No new failure/preemption observed. Continue unfinished training and required evaluations; keep Gemma, retired very-hard and completed runs stopped.


## 2026-11-05 14:28 UTC — easy44 completes at680; completion race contained

- Previous goal turn made progress by verifying revised14B50 and new1.7B results. This turn completed the full easy44 training audit, corrected its stale supervisor status, verified14B hard43 step190 and OPD220, and observed all workers. Full goal remains active:2/20 training jobs and1/3 required OPD evaluations complete;18 training jobs and two eventual OPD evaluations remain unfinished. No full completion or blocked audit passes.
- 1.7B easy44 completed normally at680, final72.5208%, best73.6250%@570. Its last five validation scores (640–680) were72.5417%,72.5208%,72.4375%,72.2500%,72.5208%; all are more than1pp below best. All69 scheduled validation records were checked and the configured rule independently reproduces its first trigger exactly at680. Final permanent checkpoint/all15 files/two rank states and worker/W&B agree; `one-p7b-easy44-step680-complete-agreement.json` records triggered=true/five misses.
- Durable run completion was published14:21:50; best-HF has six verified remote files/4,074,944,691 bytes, matching the selected570 source-export file manifest. Both completion-marker identities, seed44/model/difficulty/W&B fields, final680/best570 and early_stopping outcome passed. Worker UID831c8a24-6716-4670-953e-aded2dee5827 exited0 at14:21:51; SDK confirmsCOMPLETED at14:24:29. Full receipt: `runs/q3-1p7b-rl-easy-s44/completion-verification.json`, statusCOMPLETION_VERIFIED. Supporting files: `completion-artifacts-verified.json`, `completion-pods.json`, `completion-sdk.json`.
- A supervisor completion race was caught: at14:22:12 it saw SDKCOMPLETED but reused the earlier missing-marker result, retired the already-finished job and wroteRELAUNCHING_MISSING_COMPLETION at14:22:24. Its outer-loop completion recheck at14:23:04 verified both markers and exited before another submission. No duplicate job was launched; attempt1/originaljob_dblngnsc4kr007k62gb0 and W&B identity remain. Added a durable STOP guard for the completed run, confirmed its supervisor tmux session exited, preserved `state-before-completion-correction.json`, then corrected its stale state toCOMPLETED_RECEIPTS after final verification. The live monitor picked up that corrected status.
- Underlying supervisor fixes remain necessary next turn: recheck completion after a terminal job-status read before retirement/relaunch, and persistCOMPLETED_RECEIPTS when the outer-loop completion guard exits. Current code checks durable completion before `_job_status`, allowing a stale pre-completion observation; the outer guard logs completion and returns without updating the state file. Read `supervise_borrowing_job.py` around675–689 and748–790, inspect existing tests/worktree, add meaningful regression tests, then ensure applicable live supervisors adopt the repair while retaining existing job IDs. Do not restart any completed training job or change optimizer/model/data state.
- 14B hard43 step190 is fully verified47.8542%, retaining best48.1667%@170/zero misses. All33 files/eight rank states passed14:10:38; W&B delay resolved normally. Receipt `hard43-step190-complete-agreement.json`. Revised4B320=9.8125% is fully verified, best10.1042%@280/zero misses; receipt `four-b-step320-complete-agreement.json`. Updated14B/very-hard reports.
- Medium OPD220 is fully verified63.5417%, best65.3958%@170/five of ten misses, audit14:16:10. Receipt `medium-step220-complete-agreement.json`; OPD report updated. Hard is still in160 validation after159, latest verified150=39.5000%/five misses. Easy OPD/evaluation remain complete. No new OPD evaluation is eligible or was submitted.
- Updated replica report/table and `validation-snapshot-20261105-1426.json`:eleven replica workers/34 H100s running and easy44 finished. Only active nonzero replica streak is4B medium43 at370=61.1458%, one of five misses. Easy43 has a verified new best73.6458%@670. Completed easy44's five misses are excluded from active stopping-watch counts. The table has no pending rows at that snapshot.
- SDK census1419 had19 IN_PROGRESS training jobs and two COMPLETED; easy44 was independently refreshedCOMPLETED14:24. `sdk-census-20261105-1424-mixed.json` preserves each row's observation time. Direct census14:27:08:18 Running/72 H100s, no missing active workers or replacements. Borrowing true16 jobs/56 GPUs; false2 jobs/16 GPUs. Successful completed jobs are excluded from running totals. Global `status-20261105-1427.json` records two finished training jobs and current results/allocation.
- Observer45581 completed14:21:25; follow-on60880 completed14:26:44. All inspection/verification/write tool sessions completed; none remain pending. No training crash/preemption occurred in this window. Detached monitors for unfinished jobs continue. Next fix/test the supervisor race/status persistence, then watch14B hard42 checkpoint300 and OPD160/230, continuing every unfinished training/evaluation deliverable. Preserve all identities/pins and keep Gemma, retired very-hard and both completed training runs stopped.


## 2026-11-05 11:24 UTC — Easy OPD evaluation complete; hard OPD reaches 39.33%

- Continued the existing authorized jobs without duplicate launches. The full goal remains active: one of 20 training jobs and its four-model evaluation are complete; 19 training jobs and the future medium/hard evaluations remain. No completion or blocked audit passes.
- Easy evaluation `job_dbm5pbi74hdg07l250r0` completed at 11:19:39. Its original worker UID eb1668fb-171c-4449-beb4-d4d44bc361e1 exited zero with no restarts and the final PASSK32_DONE marker. The SDK independently reports COMPLETED, borrowing true/high, two H100s. Its supervisor reached COMPLETED_RECEIPTS and exited. Do not restart or submit another easy evaluation.
- All four tasks passed full artifact verification at 11:21:08: exact model/source and immutable manifest, pinned validation content/template, 300 questions ×32 responses, complete traces/grades, recomputed pass@1/2/4/8/16/32 and diagnostics, and 2,400 own-NLL sequences each. Saved `result-verification-complete-20261105-1121.json`, terminal worker/SDK observations, and `completion-verified.json` in `.scale_train_supervisors/q3-p4b-opd-eval-easy-20261105/`. The original manifest and `handoff-at-submission.json` remain unchanged. Current handoff and documentation copy now mark easy COMPLETED_VERIFIED and the other bands waiting for training.
- Easy fresh evaluation: selected OPD210 pass@1 87.614583%, pass@16 97.450717%, pass@32 97.666667%, own NLL 0.195984753 nats/token; final OPD250 87.958333%, 97.765846%, 98.333333%, NLL 0.192556012; frozen original teacher500 88.697917%, 98.325204%, 99.000000%, NLL 0.191553918; direct 4B-prime RL930 89.000000%, 97.100031%, 97.666667%, NLL 0.308737364. All pass@k values are in the updated experiment table. Direct RL has the highest observed pass@1, while teacher has the highest pass@32. Original checkpoint selection remains OPD210 despite final250's slightly higher fresh-sample score. These use existing validation questions, not an independent test set.
- Direct RL930's historical response length at930 was retrieved through the W&B history fallback: 1,457.9967 tokens. Its completed evaluation averages 1,463.8482 tokens, versus 848–870 for teacher/OPD. Its 23m30s duration is consistent with longer responses but is not wholly attributed to that factor. The earlier scan_history schema error was a historical API lookup issue, not a failed evaluation. Receipt `direct-control-training-length-context.json`; direct NLL scored 3,517,103 tokens, cap-hit rate 0.0104167%.
- Hard OPD100 is fully verified at 39.3333%, improving over raw best38.0625%@90 and tracked37.9792%@70; stopping misses reset2→0. This is 8.0000 points above the best historical direct4B-prime hard RL reference31.3333%, whose run was manually stopped around780. Do not claim a comparison against fully converged hard RL. Receipt `hard-step100-complete-agreement.json`. Medium150 is fully verified63.6667%, four misses of10, raw best64.0208%@130 and tracked63.8125%@110; new `medium-step150-complete-agreement.json`. Both continue training on four H100s borrowing true/high.
- Replica updates fully verified: 1.7B easy44 best73.6250%@570; 1.7B medium44 latest30.0417%@400, four misses of5 versus best32.1667%@360; 4B hard44 best31.5833%@180; 4B easy43 best88.9583%@430; 4B medium44 best60.7708%@220. Their complete-agreement receipts are saved. 1.7B easy43 recovered to72.4792%@560 and reset its previous miss; hard44 latest11.4167%@450 remains within tolerance. All12 rows were VERIFIED in the archived `validation-snapshot-20261105-1123.json`. Later4B medium43 step310 was waiting only for W&B agreement in the global1124 snapshot; this is ordinary observation delay. Watch1.7B medium44's next validation: below31.1667% triggers its fifth miss, at/above that tolerance resets it. Do not stop manually.
- Revised very-hard1.7B best3.1458%@280 is fully verified, zero misses (`one-p7b-step280-complete-agreement.json`). 4B latest8.8542%@250 is fully verified, zero misses, best9.2083%@240 (`four-b-step250-complete-agreement.json`). Revised14B retains latest6.1250%@20/baseline best6.3333%, zero misses and verified completed warmup; do not repeat its startup/warmup audits. Both14B hard runs continue with prior verified scores48.1458%@270/one miss for42 and47.1458%@160/zero for43.
- Fresh all21-job SDK census completed11:22:47:19 IN_PROGRESS and2 COMPLETED, none queued, all policies/priorities unchanged. Active allocation is17 borrowing-true training jobs/58 H100s and2 borrowing-false14B hard jobs/16 H100s. Direct pod census agrees:19 Running/74 H100s, plus2 Succeeded workers. Saved `sdk-census-20261105-1124.json` and global `status-20261105-1124.json`; no fatal/nonfinite issues or unexpected replacements. All prior recovery follow-through checks remain complete.
- Updated OPD, replica, very-hard and14B docs. Observer31216 completed normally11:20:34; verifier79431, SDK60632/9070 and workspace read98341 completed. Follow-up observer99525 is still running until about11:29; it performs read-only observation and does not stop jobs at timeout. Next continue monitoring all19 unfinished training jobs and prepare medium/hard evaluations only after their own durable completion/checkpoint gates. Keep Gemma and retired very-hard jobs stopped and preserve all code/data/model pins and existing job/W&B identities.


## 2026-11-05 10:43 UTC — Easy OPD completed; required four-model evaluation launched and initialized

- Previous goal turn made progress by verifying the revised 14B first permanent checkpoint. This turn completed easy OPD's stopping/completion gates, selected its exact evaluation checkpoints and launched the required comparison. The full goal remains active: one of 20 training jobs is complete; 19 training jobs and the first required OPD evaluation are running. Medium/hard evaluations still await their training endpoints. No completion or blocked audit passes.
- Easy OPD reached nine misses at 240 = 87.0000%, then stopped at 250 = 87.3542%, ten misses. Its raw maximum remains 88.0208% at 210, while the thresholded stopping tracker remains 87.7708% at 150. Step250 full upload finished 10:32:37; the durable run completion receipt was published 10:33:20; the worker succeeded and W&B finished. Full 21-file/four-rank audit passed 10:34:33, and final worker/checkpoint/W&B agreement is saved in `easy-step250-complete-agreement.json`. ScaleTrain independently reported COMPLETED. Do not restart this training run.
- Added the read-only local `prepare_completed_evaluation.py` helper in the OPD monitor directory. It verifies completion identity/world size, matching best-HF marker, final saved-state audit, the complete W&B validation history, exact raw-best selection/tie handling, deduplication and selected export files/sizes. It performs no upload or submission. Its real first invocation waited for the final state audit; its second invocation prepared all four tasks successfully. Shared evaluator files still match commit 0773a1370993f53156237f8b303ef66c0a4e790f. Required credential names were present; no values were displayed.
- Easy evaluation selects OPD210 (raw best), OPD250 (final), frozen original 4B RL teacher500 and direct 4B-prime RL930. All four exports and full validation history passed. Manifest SHA-256 is 5312de36f4c40806179d7075e2f7745166817e309b944745ca7c41769fd9efd3. S3 upload was read back and hashed. Original handoff bytes are preserved as `handoff-at-submission.json` in the evaluation directory, matching the manifest's provenance hash. Do not reprepare/resubmit easy after its launch intent; use the existing state and immutable manifest.
- Duplicate checks: no matching name among the 5,000 jobs returned by the SDK, no local evaluation intent/state/task file, and an empty exact S3 output prefix, rechecked immediately before upload. Submitted `job_dbm5pbi74hdg07l250r0`, name `q3-p4b-opd-eval-easy-20261105`, via the existing proxy-backed recovery supervisor, tmux `rl-q3-p4b-opd-eval-easy-20261105`. State directory `.scale_train_supervisors/q3-p4b-opd-eval-easy-20261105/`; automatic retries after preemption/cancel/failure and completion markers for all four tasks are configured. No duplicate job or training restart was submitted.
- At10:41:35 the SDK verified IN_PROGRESS, p5.48xlarge:2, borrowing true/high, egp/train.enterprise_rlvr, pinned code, exact manifest hash/URI, EVAL_N32/TP1/own-NLL and rl-distill/DAPO settings. Worker UID eb1668fb-171c-4449-beb4-d4d44bc361e1, pod `q3-p4b-opd-eval-easy-20261105-ja-2026-2txqo-workers-0-0-lrxvp`, Running with two H100s/zero restarts and the required image digest a353003dd6e36ac72f367be1593e958033127d0d4f3e6568f843ea82f1e4139e. Runtime log confirms four tasks, two TP1 slots and n32; OPD210 and250 EVAL_START markers occurred10:40:54 and10:41:17. This proves task invocation, not completed samples/results. Controls remain queued within this job. `submission-verification.json`, `initial-pod-log-20261105-1042.txt` and `initial-runtime-verified.json` record startup. The evaluation was added to the local pod-census state registry.
- Medium OPD130 is fully verified at a new raw best64.0208%, but its gain0.2083 points over tracked best63.8125%@110 is below0.5, leaving two misses. Hard OPD90 is fully verified at new raw best38.0625%, with tracked37.9792%@70 andtwo misses. Saved complete-agreement and raw-versus-tracked/full-history receipts for each. Medium exceeds the best observed direct medium RL by2.0000 points; hard by6.7292 points, with the existing caveat that direct hard RL was manually stopped. These are validation-selected results; medium/hard training remains unfinished.
- Revised very-hard bests:1.7B3.1042%@260,4B8.8125%@230, both fully verified andzero misses; new receipts saved. Revised14B remains latest5.6667%@10/baseline best6.3333%, zero misses. All startup/first-checkpoint and previous recovery follow-through checks remain complete.
- 14B hard43 step160 fully agrees47.1458%, zero misses, best47.6875%@130; receipt saved. Hard42 remains latest51.5417%@260/best51.6458%@240, zero misses. Both retain borrowing false/high, eight H100s each.
- Replica comparison table refreshed from current agreement evidence; all latest rows at the10:43 snapshot were verified. Notable changes:4B easy44 best88.8333%@380;1.7B medium43 best30.9583%@340;4B medium44 best60.6250%@210;4B hard44 best29.8958%@170. Nonzero stopping counters:1.7B easy43 one,1.7B medium44 two,4B medium43 one; all other replicas zero. Snapshot records exact current steps/scores.
- Direct census10:42:07:20 Running workers/76H100s =19 training plus1 evaluation; one successful easy-training worker also remains visible. Running borrowing true18jobs/60GPUs, false2jobs/16GPUs; no queued workers. One transient pod-read timeout early in the turn resolved on re-poll without intervention. No new fatal/nonfinite issues or unexpected replacements in either observation window. Observer93612 ended normally10:31:43;89573 ended normally10:41:57. All tool sessions completed; detached supervisors/monitors remain live.
- Updated four experiment docs, evaluation handoff and its doc copy, and global `.scale_train_supervisors/status-20261105-1043.json`. Handoff now records one submitted evaluation. Next monitor the existing easy evaluation for per-task results and protocol/trace/NLL completeness, continue all19 unfinished training jobs, and prepare medium/hard evaluations only after their own completion gates. Keep Gemma and retired very-hard experiments stopped, and preserve the revised zero8 code artifact and existing job/W&B identities.


## 2026-11-05 05:12 UTC — All three 4B RL -> 4B-prime OPD jobs submitted and verified

- All three original submissions returned zero at05:09:34. Easy: `job_dbm0v3a74hdg08bpb1k0`; medium: `job_dbm0v3a74hdg07l24vu0`; hard: `job_dbm0v3a6jud007gk8580`. No relaunch or duplicate submission was needed.
- Direct SDK reads verify every job IN_PROGRESS, borrowing true/high, one p5.48xlarge:4 slice (four H100s), egp/train.enterprise_rlvr. The submitted command contains the exact selected teacher and pre-RL4B-prime student exports, unique output/W&B identity, OPDv1 PG-k1 without task rewards,1000steps,LR2e-6,warmup20,W&B entityrl-distill. All runtime checks pass. A JSON serialization issue in the local verifier was corrected; GPU jobs were untouched.
- At05:11:39, easy/hard workers were Running with zero restarts and had passed their environment checks; medium remained ContainerCreating with zero restarts. Model initialization, first validation/update, and first checkpoint remain to be verified. W&B had not initialized yet.
- All three recovery supervisors and janitors were directly verified alive at05:11:23. The batch pod/W&B observer and agreement monitor now produce fresh snapshots without errors. The read-only census registry includes all three new state paths. Counts at05:10:32:18Running/66H100s, one4GPU OPD worker ContainerCreating, one8GPU new14B very-hard queued. Other RL worker UIDs unchanged; two14Bhard jobs remain borrowingfalse/high.
- Evidence: batch `submission-verification.json`, `submission-supervisor-verification.json`, `startup-observation.json`, updated plan and experiment document. Continue startup/checkpoint monitoring of all20 authorized jobs; training is incomplete, so keep the goal active.


## 2026-11-05 05:08 UTC — 14B checkpoint agreement and approved 4B-prime OPD submissions

- The prior goal turn verified that the proposed OPD jobs remained unsubmitted; the subsequent user explicitly approved launching all three on borrowing true. This supersedes the earlier preparation-only restriction.
- Started the approved easy/medium/hard original 4B RL -> pre-RL 4B-prime OPD v1 supervisor commands at 05:05:08–05:05:09 UTC. Each requests four H100s, borrowing true/high, a 1,000-step cap, 20-step warmup and the approved OPD stopping rule. New runs use fresh Adam; recovery retains their full state and W&B identity. Sources, recipe, immutable code and namespaces match the verified proposal.
- All three live submission process trees reached the ScaleTrain train CLI. Shared-filesystem reads delayed local imports; no observer or training process was restarted because of this delay. Actual job IDs and remote admission remain pending at this entry. Recovery/cleanup workers and four batch-local monitoring processes are running. Monitoring reuses the established replica scripts with the new OPD plan and resolved runtime settings.
- AWS identity checks succeeded for the default devbox role and ml-worker; HF/W&B credential presence was verified without displaying values. Batch evidence: `.scale_train_supervisors/qwen3-4b-prime-student-opd-20261105/`.
- 14B hard42 step220 is fully verified at48.3541667%, new best/zero misses. Upload completed04:54:03; all33 files/eight rank states passed04:55:39; W&B agreed in the05:00:50 snapshot. Saved `hard-redo-step220-complete-agreement.json`; worker reached222. Hard43 reached117 after its verified45.6667%@110 best.
- Other completed checks since04:46: very-hard1.7B90 at2.2083%;4B80 at5.6042% (best5.9167%@70);1.7B medium44's240 score26.8125%, correctly resetting its miss count1->0. Full W&B history reproduces the stopping state. Earlier04:51–04:53 pod-read timeouts resolved using the original proxy; no GPU jobs or observers were restarted.
- Direct census05:06:20 found16 Running RL workers/58H100s, no UID changes, and only14B new very-hard absent/queued. Live observers showed no fatal errors. Existing RL training remains unfinished; Gemma and old very-hard runs stay stopped. Keep the goal active and finish verifying the new OPD submissions and startup.


## 2026-11-05 04:33 UTC — Four recoveries durable; new 4B-prime student OPD plan prepared only

- Four of the five 04:02 replacement recoveries now pass through fresh permanent checkpoints, all-rank state checks, same-current-worker upload logs, and W&B agreement: 1.7B easy44 step320 at69.8750%; 1.7B medium44 step230 at26.3125%; 4B easy44 step200 at86.5417%; 4B hard43 step70 at17.6042%. Medium44 has one stopping miss after its27.5208%@220 best; the other three retain zero. Per-run `readmission-0402-post-recovery-checkpoint-verified.json` and `worker-replacements-0402-permanent-followthrough.json` record checks. 4B hard44 still awaits fresh permanent80 and agreement. `verify_replacements_0402_permanent.py` checks current census UID, source runtime receipt, all rank files/scheduler/RNG, upload completion in the current worker log and worker/checkpoint/W&B agreement before updating recovery plans; it never operates GPU jobs.
- 14B hard seed43 permanent110 is fully verified at45.6667%, new best/zero misses. All33 files/eight rank states passed04:23:56; complete agreement is saved in `hard43-step110-complete-agreement.json` from04:31:46. All17 janitors were revalidated at04:24:26 through original process continuity and non-zombie state. Direct census04:32:12 remains16 Running workers/58H100s and only new14B very-hard queued; no new UID changes.
- The user requested setup and recap BEFORE approval for three new OPD runs: original 4B RL teachers -> pre-RL 4B-prime students, easy/medium/hard. This is not authorization to launch. Prepared `docs/QWEN3_4B_PRIME_STUDENT_OPD_20261105.md`, its JSON plan and offline planner `scale_train/plan_qwen3_4b_prime_student_opd.py`. New batch directory `qwen3-4b-prime-student-opd-20261105` contains read-only source/config verification and prepared SDK/proxy/cleanup scripts, with no running supervisors or jobs.
- Student is exactly the historical forward-KL1.7B-base->4B step1000 export. Historical W&B model path for all three4B-prime RL runs matches the entrypoint hash of this URI (`s3_96ef720170a9`). Teachers use original completed seed42 4B RL checkpoints500/510/560, with89.0625/65.8125/41.1667% best validation. Direct4B-prime RL references are89.8958%@930,62.0208%@870,31.3333%@750. The hard reference was manually stopped around780 (W&B last779), not trained to cap. S3 run outcomes and current W&B summaries agree; a full-history scan failed on an old run's missing `_step` column, so no full-history claim was made.
- Proposed new allocation: three4-H100 jobs,12 total, borrowing true/high (not yet approved). OPDv1:128x1,LR2e-6,warmup20,cap1000,patience10/min_delta0.005,validation/permanent saves every10,rolling5,seed42. Stable code pin d7ad26b4 and unchanged E/M/H dataset revision be4dcd8b. Each has a unique output prefix/W&B ID. Existing stopped Gemma and old very-hard work remain stopped.
- All4 source exports and3 historical reference exports were read-verified; new namespaces are empty and pinned code artifact exists. Offline checks resolved each actual OPD shell launcher through a capture stub and then actual ScaleTrain backend --dry-run with dotenv credentials disabled. Sources,4GPU,true/high,v1 settings,1000-step/stopping settings,W&B entity and full-state recovery argv passed. No new jobs, tmux sessions or remote artifacts were created. Await the user's approval for this new batch while continuing the already-authorized17 RL jobs. Goal remains active.

## 2026-11-05 01:05 UTC — New very-hard jobs switched to borrowing true with recovery

- The user requested borrowing true for the three new very-hard jobs and automatic resume after preemption. The installed API has no job-config update endpoint, so the three queued borrowing-false jobs were replaced. Their local supervisors were stopped first; all three cancellations returned success, API status became CANCELED, and Kubernetes confirmed no old pods before replacement submission.
- Replacement jobs: 1.7B `job_dbltbjl5a4qg08d8u0tg` (2 H100s), 4B `job_dbltbjl5a4qg08d8u0u0` (4), 14B `job_dbltbjgj9erg08b8kerg` (8/full node). API checks at 01:04 verified borrowing true/high, exact image, GPU presets, and every expected runtime environment value. Dataset revision, base models, seed42, code artifact, 1,000-step cap, stopping rules, checkpoint prefixes and W&B IDs are unchanged.
- All three remain QUEUED: the smaller jobs report insufficient schedulable capacity and 14B reports team GPU quota. The 01:05 direct census has fourteen other Running workers/52 H100s, no identity changes, and no new very-hard pod yet.
- Live supervisor command lines were checked against the revised plan, including borrowing true on future relaunches and durable-completion checkpoint roots. Full-state rolling checkpoints every5 steps retain model/Adam/scheduler/RNG/dataloader/stopping state. Checkpoint-cleanup watchers exited during the controlled supervisor switch; all three were restarted and their actual processes verified. Status and startup observers now track the replacement job IDs. Evidence: `qwen3-very-hard-zero8-20261104/borrowing-true-20261105/`.
- Separately, 14B hard43 step80 now fully agrees across worker/checkpoint/W&B at 43.8958%, zero misses (`qwen14-rl-20261104/hard43-step80-complete-agreement.json`). 4B medium44 is fully verified at 44.2708% at step60. Training remains unfinished and monitoring continues.

## 2026-11-04 22:58 UTC — Very-hard rebuilt from the entire original 0/8 pool; three fresh runs submitted

- User explicitly requested stopping old very-hard work, replacing the dataset with 3,300 randomly selected original 0/8 questions (3,000 train / 300 validation), publishing internal/HF updates, and fresh 1.7B/4B/14B RL on borrowing false/high.
- Old 14B `job_dblce5e5okag07nhh240` cancellation returned True, SDK status is CANCELED, and its worker is absent. Its supervisor and janitor were killed after a durable STOP marker. All 23 old very-hard jobs found by an account-wide SDK census (2,744 total user jobs) were terminal; old RL and distillation supervisor directories have STOP markers, including entries in the borrowing fallback watcher.
- The new builder verifies the original question/grade SHA-256 values, takes all 9,182 original 0/8 UIDs, hash-samples 3,300 using selection seed 42, and selects 300 validation UIDs with independent seed 43. Resample grades are never read. Actual split counts, original false flags, source-order independence, disjoint UIDs, schema and unchanged other bands passed. One whitespace-normalized cross-split question duplicate remains in the source pool; the manifest reports it without adding a selection filter.
- HF revision `5b9063e8f07fe022af825465038b9979ff8aebec` published both very-hard Parquets, README and manifest atomically. All four were downloaded and hash-verified. Internal prep now pins that revision and both new file hashes; local prepared data contains 3,000 training rows and 300 validation UIDs repeated 16 times. Dated local build is under `/mnt/efs/jasonwei/verl/data/deepscaler_easy_medium_hard_very_hard_qwen3_30b_a3b_base_zero8_20261104`.
- Fresh base initialization, seed 42, 1,000-step caps, 20-step warmup and existing stopping rules (patience 5 for 1.7B/4B, 10 for 14B; one-point tolerance) were retained. All checkpoint/artifact prefixes were empty before launch. The immutable code artifact is verified d7ad26b4 plus three dataset-file overlays, SHA-256 `4e90df7d6f00eeabc710d945e97e2e1997753fa1554e5204ef0978c487432835`.
- Submitted 1.7B `job_dblrgesamujg08f24f1g` (2 H100), 4B `job_dblrgeoj9erg07nukb6g` (4 H100), and 14B `job_dblrgesamujg07jqbptg` (8 H100, full node). API verification passed every expected environment value and borrowing false/high. All three were QUEUED with no pod at 22:57:54; no optimizer update or runtime validation is claimed yet.
- Each job has its own automatic recovery supervisor, five-step rolling checkpoint janitor, and shared status/checkpoint/rank-state/validation-agreement monitors. W&B remains organization jwwei-carnegie-mellon-university-org, entity rl-distill, project DAPO. Evidence and exact configurations: `.scale_train_supervisors/qwen3-very-hard-zero8-20261104/`; experiment document `docs/QWEN3_VERY_HARD_ZERO8_20261104.md`. Other hard/easy/medium jobs continue unchanged.

- 23:00 follow-through: all three remain QUEUED; all five monitor processes are live and have successful snapshots without errors. A local monitor startup issue (resolving the venv Python symlink and passing an unsupported --watch argument to the agreement monitor) was corrected without touching GPU jobs. The startup observer will verify the new dataset revision/hashes, base model, seed, warmup/stopping settings, first finite update, and baseline/W&B agreement as workers are admitted. Evidence: `monitor-startup-repair.json`, `monitor-validation.json`, `startup-verification.json`.


## 2026-11-04 18:25Z — All 12 Qwen3 base RL seed replicas submitted

The user approved launching the prepared Qwen3-1.7B/4B easy/medium/hard
seeds 43/44, with every new run capped at 1,000 training steps and automatic
preemption recovery. All 12 submissions have exact ScaleTrain job IDs; the
SDK verified every remote environment, seed, model, 2-/4-H100 allocation,
borrowing true, and priority high. All were QUEUED at 18:25:40 UTC, with no
worker pods at the initial admission check. Total requested capacity is 36 H100s.

The original early-stopping rule remains: five consecutive validation scores
more than one percentage point below best. Permanent saves every 10 steps,
rolling saves every 5; each job has an existing recovery supervisor and its
own checkpoint janitor. Four batch monitors cover status/W&B, checkpoint
manifests, rank state, and validation agreement. The 12 launch and supervisor
configs passed fresh dry-runs with the 1,000-step cap before submission.

Run IDs and W&B links: [Qwen3 base RL seeds](docs/QWEN3_BASE_RL_SEEDS_20261104.md).
Receipts and current status: `.scale_train_supervisors/qwen3-base-rl-seeds-20261104/`.
The three earlier Qwen14 jobs continue; the Gemma stop remains in force.

## 2026-11-04 — Qwen3 1.7B/4B seeds 43/44 prepared; launch not authorized

Prepared 12 fresh-base direct-RL configs: 1.7B and 4B × easy/medium/hard ×
data seeds 43/44. The user explicitly requested setup and recap only, without
launching. All prepared runs use borrowing true/high; 1.7B uses 2 H100s per
run and 4B uses 4 (36 total if all admitted). Six historical W&B configs were
read to preserve their batch, LR/warmup, validation, stopping, and final step
limits: 600 for 1.7B easy and all 4B bands, 1,000 for 1.7B medium/hard.

Each has separate W&B/S3/state identities, pinned base models/current verified
runtime, and prepared existing-supervisor commands for full-state preemption
recovery. Data splits and other RNG defaults remain fixed, following the
historical data-seed convention. Root/per-run STOP files are present; no new
GPU jobs or supervisors have been started. New W&B runs will use rl-distill/DAPO.

Plan and per-run environments/commands:
`.scale_train_supervisors/qwen3-base-rl-seeds-20261104/`.
Reviewable recap: [Qwen3 base RL seeds](docs/QWEN3_BASE_RL_SEEDS_20261104.md).
The existing three Qwen14 jobs continue under their earlier authorization;
the Gemma stop remains in force.

## 2026-11-04 18:06Z — Gemma 4 RL extensions (5 runs) and Gemma 4 OPD v1 (9 runs) (stopped)

- **Goal:** closing record for two Gemma 4 experiments that have launch entries and monitoring notes from 2026-11-02 to 2026-11-04 but no
  final numbers ("Gemma4 extensions: two submitted, three await original checkpoints", 2026-11-02; "Three E2B fresh-Adam continuations
  submitted", 2026-11-03 01:57Z; "Primary E4B/12B OPD v1 proposal", 2026-11-03 03:32Z; "All Gemma experiments stopped at the user's
  request", 2026-11-04 18:06Z). (a) Extend the seed-42 Gemma 4 RL runs by 100 updates to test whether they had converged. (b) OPD v1 from
  the E4B and 12B RL teachers into the E2B and E4B bases.
- **Config, extensions (authorized 2026-11-02):** runtime pin `d7ad26b46c5951a32bf4a9d0c94f647522fbd03e`; the seed-42 RL recipe of each
  source run is kept, patience is extended to 10 validations, validation and permanent checkpoints every 10 steps, rolling checkpoints
  every 5.
  - E4B hard 170 -> 270: exact full-state resume, 4 H100, borrowing true, `job_dbkfjf9juu4g07jqgv8g`.
  - 12B hard 160 -> 260: exact full-state resume, 8 H100 on one node, borrowing false. The first job `job_dbkfgr1juu4g07jqgv80` failed
    before its first update because `VERL_SKIP_VLLM_MM_WEIGHT_RELOAD=1` was omitted; the replacement is recorded as
    `job_dbkg9nkdqvrg07h9qms0`.
  - E2B easy 170 -> 270, medium 280 -> 380, hard 230 -> 330 could not be resumed exactly: the original full checkpoints were on a host
    that was no longer accessible. Instead, on 2026-11-03 01:57Z, three fresh-Adam continuations started from the available HF weights
    (easy step 130, medium step 280, hard step 230), 100 new updates each with step counters starting at zero, LR 1e-6, 64 prompts x 16
    responses, minibatch 32, 2 H100, borrowing true.
    First job ids easy / medium / hard `job_dbkjupqctmkg08egnqng` / `job_dbkjupsdqvrg07h9qna0` / `job_dbkjupqctmkg08egnqo0` (easy and hard
    were later replaced after an out-of-memory failure and a preemption; replacement job ids not re-read).
  - S3 (under `s3://scale-ml/genai/rl-distill/`): `gemma4-convergence-ext100-20261102-full-checkpoints/` (E4B and 12B),
    `gemma4-e2b-freshadam100-20261103-full-checkpoints/{band}` and `gemma4-e2b-freshadam100-20261103/{band}` (E2B). W&B run ids of the
    E2B continuations: `g4-e2b-{band}-freshadam100-s42-20261103`.
- **Config, OPD v1 (9 runs):** PG-k1, LR 2e-6 after a 20-step warmup, 128 prompts x 1 response, cap 500 steps, stop after 10 validations
  without a gain above 0.005, validation and permanent checkpoints every 10 steps, rolling every 5. Dataset
  `DeepScaleR-Easy-Medium-Hard-Gemma-26B-PT-10k` at `a0ba3c3dc07c7bc27e901670ceb1a0b0ceeaa8db`, 12-shot template
  `data/gemma3_it_fewshot_math.jinja`. Students `google/gemma-4-E2B@d29ff6b45f081a49ee2733a859c9c9c2d95d1a6f` (2 H100) and
  `google/gemma-4-E4B@411aa17b749aa952df1359d2dcea73917a544d9a` (4 H100). Teacher steps: E4B easy 100, medium 90, hard 120; 12B easy 70,
  medium 140, hard 170; teacher exports under `s3://scale-ml/genai/rl-distill/gemma4-difficulty-s42-20260819-full-checkpoints`. Six runs
  were submitted on 2026-11-03 04:22Z; the three hard pairings followed after the hard teacher extensions. Four E2B student jobs failed
  on memory and were repaired with eager rollout, a 1 GiB KV cache and a 5,120 MiB transfer buffer. W&B run ids
  `g4-opd-<pair>-v1-s42-20261103`.
- **Code:** runtime pin `d7ad26b46c5951a32bf4a9d0c94f647522fbd03e` for the extensions. OPD v1: the same pin for all 9 runs (`code_ref`
  of each run in `gemma4-opd-v1-20261103/plan.json`).
- **Scripts:** plan dirs `.scale_train_supervisors/gemma4-extensions-20261102/`, `gemma4-convergence-audit-20261102/`,
  `gemma4-opd-v1-20261103/`, `gemma-stop-20261104/` (`summary.json`, `cancellations.json`, `additional-cancellation.json`,
  `final-account-verification.json`).
- **Results, extensions** (saved validation, 300 questions x 16 responses; all five COMPLETED; `figures/gemma4_primary_opd_v1.md`,
  generated 2026-11-04T18:02:56Z, and `docs/GEMMA4_CONVERGENCE_AUDIT_20261102.md`):

| run | validation at last step | best validation |
|---|---:|---:|
| E2B easy, fresh Adam (new steps) | 41.04 % @100 | 42.06 % @60 |
| E2B medium, fresh Adam (new steps) | 23.10 % @100 | 23.75 % @50 |
| E2B hard, fresh Adam (new steps) | 12.48 % @100 | 14.37 % @60 |
| E4B hard 170 -> 270 | 9.42 % @270 | 15.90 % @120 (before the extension) |
| 12B hard 160 -> 260 | 26.44 % @260 | 28.35 % @170 |

- **Results, OPD v1 at the stop** (validation mean@16; `figures/gemma4_primary_opd_v1.md`). Only the two 12B -> E4B easy / medium runs
  finished by their own stopping rule; the other seven were cancelled mid-run.

| teacher -> student, band | state at stop | step (last checkpoint) | last validation | best validation |
|---|---|---:|---:|---:|
| E4B -> E2B easy | cancelled | 246 (245) | 41.00 % @240 | 42.48 % @180 |
| E4B -> E2B medium | cancelled | 227 (225) | 15.79 % @220 | 16.85 % @170 |
| E4B -> E2B hard | cancelled | 244 (240) | 12.90 % @240 | 13.92 % @180 |
| 12B -> E2B easy | cancelled | 203 (200) | 40.44 % @200 | 41.29 % @150 |
| 12B -> E2B medium | cancelled | 169 (165) | 18.67 % @160 | 19.33 % @140 |
| 12B -> E2B hard | cancelled | 144 (140) | 10.23 % @140 | 11.42 % @130 |
| 12B -> E4B easy | COMPLETED | 170 | 58.71 % @170 | 64.08 % @70 |
| 12B -> E4B medium | COMPLETED | 240 | 34.21 % @240 | 36.98 % @140 |
| 12B -> E4B hard | cancelled | 113 (110) | 17.08 % @110 | 18.81 % @80 |

- **Results, fresh x32 evals** (pass@1 / pass@32 in %, same figure doc): 12B -> E4B easy best 63.86 / 94.33, final 58.03 / 95.33, against
  direct E4B RL 69.62 / 97.00, the 12B teacher 83.66 / 98.67 and the E4B base 29.05 / 95.67. 12B -> E4B medium best 35.84 / 87.67, final
  34.75 / 86.33, against direct E4B RL 28.80 / 80.67, the teacher 52.74 / 93.67 and the base 8.48 / 74.00. E2B direct RL after the
  extensions: easy 42.01 / 81.00, medium 23.00 / 44.33, hard 14.20 / 27.00. E4B base on hard: 3.94 / 50.67. The figure doc has no x32
  eval of the seven cancelled OPD runs.
- **Status:** stopped at the user's request on 2026-11-04. Seven running OPD jobs were cancelled at 18:03:49Z
  (`job_dbkqnoactmkg07mhgipg`, `job_dblfboictmkg08egnun0`, `job_dbkqkrcdqvrg07h9qobg`, `job_dbl386qctmkg08egnsrg`,
  `job_dbl6kpm5okag07nhh1b0`, `job_dbl55rictmkg08egnsvg`, `job_dbl5a0actmkg07mhgk1g`), releasing 16 H100; one queued GKE job
  `job_d9l4hgurkvuh0qheo3rg` was cancelled at 18:05:09Z; a scan of 2,732 jobs at 18:06:19Z found no active Gemma job, and
  `gemma-stop-20261104/summary.json` records `VERIFIED_STOPPED` at 18:07:26Z. All five extensions had completed before the stop. E4B
  hard gained nothing from its 100 extra updates (its best validation stays at step 120, before the extension); the earlier best values
  of the other four runs were not re-read, so their gain is not stated here. The OPD v1 comparison is incomplete (2 of 9 runs finished)
  and was not resumed. Whether the cancelled runs' checkpoints are still on S3: not verified.
- **Sources:** `figures/gemma4_primary_opd_v1.md`, `docs/GEMMA4_PRIMARY_OPD_V1_PLAN_20261103.md`,
  `docs/GEMMA4_CONVERGENCE_AUDIT_20261102.md` (all three: untracked files of the live main checkout only, not in git),
  `.scale_train_supervisors/gemma-stop-20261104/*.json`.

## 2026-11-04 18:06Z — All Gemma experiments stopped at the user's request

Canceled all seven running Gemma OPDs (16 H100s) and the older queued GKE
Gemma E2B NeMo-RL reproduction job `job_d9l4hgurkvuh0qheo3rg`. Every cancel
returned `Result: True`. The seven worker pods were gone by 18:05:51 UTC;
the 18:06 account-wide scan of 2,732 jobs found no running or queued Gemma
experiment. Completed Gemma runs and evaluations remain completed.

Stopped Gemma relaunch supervisors and checkpoint janitors, disabled the
teacher-follow-up and evaluation launchers, and set durable STOP files for
the Gemma plans and individual runs. Automatic Gemma resumes or follow-up
launches are no longer authorized; wait for a new user instruction. Existing
S3 checkpoints/results and pre-cancellation status snapshots are retained.
Verification and cancellation receipts are under
`.scale_train_supervisors/gemma-stop-20261104/`.

All three Qwen14 jobs remain IN_PROGRESS on borrowing false, one full node
each. The active monitoring goal continues for Qwen; canceled Gemma runs
must not be restarted as failures or awaited for natural completion.

## 2026-11-04 17:30Z — Hard seed 43 submission and live monitoring verified

Qwen3-14B hard seed 43 was submitted at 16:02 UTC as
`job_dblle265okag08ceig3g`; the live ScaleTrain check still reports QUEUED,
waiting for team GPU quota. It reserves one full 8-H100 node with borrowing
false and priority high. Training settings, immutable code, model, and dataset
match the seed-42 hard rerun; only the seed and run identities differ. Its
supervisor preserves borrowing false, and it is excluded from the historical
automatic borrowing fallback. See [the run record](docs/QWEN3_14B_RL_20261104.md).

The live SDK census at 17:30 confirmed seven Gemma OPDs running on 16 borrowed
GPUs, two Qwen14 RL jobs running on 16 non-borrowed GPUs, and the seed-43 job
queued for eight non-borrowed GPUs. All five Gemma RL extensions and both
12B-to-E4B easy/medium OPDs are complete. The evaluation watcher reports all
14 selected Gemma evaluation tasks complete; the seven remaining OPDs still
await training completion before their final evaluations are selected.

Worker-log checks found no new fatal training errors. The 12B-to-E2B easy
step-200 validation finished generation at 17:30:04 after 23m11s, with GPU
activity observed throughout the last five minutes. Its permanent checkpoint
committed at 17:32:39 and passed the full-state audit at 17:33:05: 16 files,
both scheduler/RNG states, validation 40.4375%, and seven stopping misses.
The score agrees with the worker and report; W&B history visibility is pending.
Recovery supervisors, checkpoint janitors, and monitor process trees were
checked live. The monitoring goal remains active.
Evidence: `.scale_train_supervisors/gemma4-opd-v1-20261103/live-sdk-audit-20261104-1730.json`
and `12b-easy-to-e2b-gpu-activity-20261104-173001.json` in the same directory.
The seed-43 worker was subsequently scheduled at 17:31 UTC and began pulling
its image. By 17:34 it was Running with zero restarts and installing runtime
dependencies. The SDK reconfirmed borrowing false, high priority, and one
full node; initial validation and first-update verification remain pending.

## 2026-11-04 07:28Z — D06: direct RL versus OPD v1 from the distilled 1.7B initialization, 6 runs (done)

- **Goal:** closing record for the grid prepared and launched on 2026-11-01 (entries "Prepare distilled 1.7B RL vs same-size RL-teacher
  OPD", 21:11Z, and "Launch all six distilled-1.7B RL / OPD v1 runs", 21:39Z). Start from the 1.7B student that was distilled off-policy
  from the 0.6B base for 1,000 steps ("D06") and compare direct RL with OPD v1 from the same-size 1.7B RL teacher on easy, medium and hard.
- **Config:** initialization
  `s3://scale-ml/genai/rl-distill/qwen3-0p6b-base-distill-ckpts-v1/q0p6b-base-all-to-q1p7b-bs128-s1000-lr2e-6/global_step_1000/huggingface`.
  Dataset `DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k` (v1) at `be4dcd8b1fad7d5eb7bf721f0210baf78277aaa9`, 3,000 train and 300
  validation questions per band. Validation every 10 steps on 300 questions x 16 responses. Seed 42. Each job 2 H100, high priority,
  borrowing false.
  - RL: 64 prompts x 16 responses, 2 optimizer updates per step, LR 1e-6 after a 20-step warmup, token TIS threshold 2, stop after 5
    consecutive validations more than 1 point below the best, cap 1,000 steps.
  - OPD v1: 128 prompts x 1 response, LR 2e-6 after a 20-step warmup, clip +-5, IcePop mask [0.5, 2], stop after 10 validations without a
    gain above 0.5 points, cap 500 steps. Teachers are the original 1.7B RL checkpoints
    `s3://scale-ml/genai/rl-distill/qwen3-1.7b-base-rl-full-checkpoints/qwen30b-{easy,medium,hard}-es5/global_step_{470,680,910}/actor/huggingface`
    (validation mean@16 72.60 / 34.73 / 14.06 %).
- **Code:** pinned by git commit: runtime `a9c23926fee7bbb524ef888bb7067019cb4e314c`, launcher `f0f0d375c1cfd96ff74d890d1b67bac2f4b2e565`,
  evaluator `0773a1370993f53156237f8b303ef66c0a4e790f`, eval watcher `47ac20e570bd0142bf0ebb49b22cda828ab7677d`. S3 code archive name: not
  verified.
- **Scripts:** `scale_train/plan_qwen3_distilled_1p7b_rl_vs_opd.py` (plan), `scale_train/watch_qwen3_distilled_1p7b_evals.py` (x32 eval
  handoff, tmux `q3-d06-eval-handoff`), `analysis/qwen3_distilled_1p7b_report.py`, `analysis/qwen3_d06_flops.py`,
  `analysis/qwen3_d06_initial_flops.py`. Plan dirs `.scale_train_supervisors/d06-grid-20261101/` (`launch_record.json`,
  `eval_status.json`, `latest_report_audit.json`), `q3-d06-1p7b-{rl,opd}-*`, `q3-d06-eval-{rl,opd}-{band}-v1`.
- **Runs (6, submitted 2026-11-01 21:39Z):** `rl-{easy,medium,hard}` and `opd-{easy,medium,hard}`.
  - First job ids: RL easy / medium / hard `job_dbjr351juu4g08aqbce0` / `job_dbjr355saclg07ls0leg` / `job_dbjr35dsaclg089fm9ig`; OPD
    `job_dbjr351juu4g07jqgs1g` / `job_dbjr35dsaclg089fm9j0` / `job_dbjr359juu4g08aqbceg`.
  - W&B run ids `q3-1.7b-{band}-d06s1000-rl-es5-v1-s42-v1` and `q3-opd-q1p7b{e,m,h}-s{470,680,910}-to-q1p7b-init-d06s1000-pgk1-v1-s42`.
  - S3 (under `s3://scale-ml/genai/rl-distill/`): RL full checkpoints
    `qwen3-1p7b-d06s1000-rl-v1-full-checkpoints/qwen30b-{band}-d06s1000-rl-es5-v1`, RL exports
    `qwen3-1p7b-d06s1000-rl-v1/qwen3-1.7b-{band}-d06s1000-rl-es5-v1`, OPD
    `qwen3-1p7b-d06s1000-opd-v1-full-checkpoints/q1p7b{e,m,h}-s{470,680,910}-to-q1p7b-init-d06s1000-pgk1-v1`, x32 summaries
    `qwen3-1p7b-d06s1000-evals-v1/`.
- **Results, training** (validation mean@16; table in `figures/qwen3_distilled_1p7b_rl_vs_opd.md`):

| run | last step | validation at last step | best validation |
|---|---:|---:|---:|
| rl-easy | 710 (early stop) | 71.33 % | 72.77 % @660 |
| rl-medium | 1000 (cap) | 31.04 % | 32.71 % @890 |
| rl-hard | 1000 (cap) | 11.79 % | 12.35 % @990 |
| opd-easy | 350 | 72.12 % | 72.33 % @260 |
| opd-medium | 260 | 33.92 % | 33.92 % @260 |
| opd-hard | 270 | 12.98 % | 13.65 % @170 |

- **Results, fresh x32 evals** (300 validation questions x 32 responses, pass@1 / pass@32 in %; "Completed comparison" table in
  `docs/QWEN3_DISTILLED_1P7B_RL_VS_OPD.md`, same rows in `figures/qwen3_all_eval32_20261105.md`):

| band | direct RL, validation-selected | OPD v1, validation-selected | original 1.7B RL teacher | distilled init | original 1.7B base |
|---|---|---|---|---|---|
| easy | @660: 71.99 / 95.67 | @260: 71.53 / 98.00 | 72.18 / 96.33 | 10.23 / 73.67 | 31.20 / 92.67 |
| medium | @890: 32.06 / 78.00 | @260: 33.14 / 86.00 | 34.75 / 84.00 | 2.82 / 36.67 | 9.34 / 67.67 |
| hard | @990: 11.66 / 50.00 | @170: 13.28 / 57.67 | 13.59 / 55.67 | 1.52 / 27.33 | 3.67 / 44.00 |

  Final checkpoints: rl-easy @710 71.10 / 94.67, rl-medium @1000 30.80 / 75.67, rl-hard @1000 11.85 / 50.33, opd-easy @350 72.34 / 98.00,
  opd-hard @270 13.57 / 58.33 (opd-medium ended at its selected step 260).
- **Compute** (the doc's "essential EFLOP"): RL easy 9.4854 (to step 710), medium 17.0926, hard 8.3089; OPD easy 0.7020, medium 0.7870,
  hard 0.6933. Shared initialization 3.2355 (0.2394 trace generation + 2.9961 distillation training). The OPD teachers' own RL cost
  4.1484 (easy), 8.5860 (medium), 8.4345 (hard).
- **Status:** done. The last x32 eval (medium direct RL, `job_dblddam5okag07nhh27g`) exited at 07:28Z on 2026-11-04. At the
  validation-selected checkpoints OPD v1 is 1.1 and 1.6 points above direct RL in pass@1 on medium and hard and 0.5 points below on easy,
  with higher pass@32 on all three bands, for 0.69 to 0.79 EFLOP per student run against 8.3 to 17.1 EFLOP for direct RL (teacher RL
  cost not included). At the validation-selected checkpoints neither arm reaches the original 1.7B RL teacher's pass@1 on any band; the
  only checkpoint above it is the final opd-easy checkpoint (@350, 72.34 against 72.18).
- **Sources:** `docs/QWEN3_DISTILLED_1P7B_RL_VS_OPD.md` (tracked), `figures/qwen3_distilled_1p7b_rl_vs_opd.md` and
  `figures/qwen3_all_eval32_20261105.md` (untracked on 2026-12-04), `.scale_train_supervisors/d06-grid-20261101/*.json`.

## 2026-11-04 05:52Z — Qwen3-14B hard rerun and very-hard RL launched

Launched two fresh seed-42 Qwen3-14B-Base RL runs: hard rerun
`job_dblcfau5okag08ceieeg` and very hard `job_dblce5e5okag07nhh240`.
Each reserves one full 8-H100 EKS node, borrowing false, priority high.
Both have a 1,000-update cap, 20-update warmup, LR 1e-6, validation every
10 updates, and patience 10 with a one-percentage-point miss tolerance.
Their independent SDK checks verified the complete launch environment and
allocation. Both workers reached Running with zero restarts; initial model
loading and first-checkpoint checks remain in progress.

New W&B histories use `rl-distill/DAPO`. Full settings and run links are in
[the launch record](docs/QWEN3_14B_RL_20261104.md). Each job has automatic
full-state recovery and rolling-checkpoint cleanup; the dedicated
`q3-14b-rl-20261104-monitor` session records pod health and W&B metrics once
per minute. Existing 14B histories and checkpoints remain intact.

The [Qwen GPU-hour breakdown](figures/qwen_gpu_hours_20261104.md) records
training plus in-run validation time for 30 existing primary runs. Original
1.7B direct RL used 158.5 H100 GPU-hours and 4B direct RL 424.6 across
easy/medium/hard. These are logged-duration lower bounds, excluding startup,
unlogged retries, separate evaluations and separately timed checkpoint costs;
the corrupted cumulative W&B runtime counters were not used.

## 2026-11-03 03:32Z — Primary E4B/12B OPD v1 proposal

User narrowed the Gemma redo to primary seed-42 E4B and 12B teachers and
requested the run list/configs. Saved the review proposal in
[`docs/GEMMA4_PRIMARY_OPD_V1_PLAN_20261103.md`](docs/GEMMA4_PRIMARY_OPD_V1_PLAN_20261103.md).
Six runs use completed easy/medium teachers: E4B → E2B and 12B → E2B/E4B.
The three hard-band pairings wait for the teacher extensions. Proposed teacher
steps are E4B easy100/medium90 (published comparison pins) and 12B
easy70/medium140 (the latter supersedes old grid step120). The proposal records
the small E4B re-sampled-best discrepancy explicitly. All four source exports
were verified; 12B processor metadata needs staging from its pinned base.

Recipe: current normalized PG-k1 v1, LR2e-6/warmup20, batch128×1, cap500,
validation/save10, rolling5, patience10/min_delta0.005. Proposed high priority,
borrowing false; 2 GPUs per E2B student / 4 per E4B student, 16 total if
concurrent. Pair-specific memory layouts remain unvalidated. **No new Gemma
OPD job submitted and no automatic launch instruction created.**

Read-only status at03:30: all three Qwen RL workers and four Gemma extensions
running, E2B hard queued; expected borrowing/priority and supervisors verified.
Completed worker updates: E2B easy4/medium6, E4B hard193, 12B hard184,
all finite. Qwen newest validated steps630/600/750; hard750 is a new best
10.979167%. Existing monitoring and final-evaluation handoffs continue.

## 2026-11-03 03:01Z — E2B hard recovery saves tightened; Qwen hard new best

E2B hard was readmitted under its original job at 02:43Z, loaded the pinned
HF step-230 export, then was preempted a second time during initialization
around 02:48Z. Both output prefixes were still empty. To preserve progress
sooner after admission, replaced the queued job with identical training settings
and `ROLLING_CHECKPOINT_FREQ=1` instead of 5. Stopped its supervisor/janitor,
canceled `job_dbkjupqctmkg08egnqo0` (API success true), and verified CANCELED
with no pods before staging/submitting the replacement. No duplicate worker
was launched. The guarded procedure is
`.scale_train_supervisors/gemma4-extensions-20261102/repair_e2b_hard_checkpoint_cadence.py`.

New job `job_dbkkq24dqvrg08bf398g` was submitted around 02:55Z and is QUEUED.
All 71 expected environment values, the pinned code, 2 H100s, high priority,
and borrowing true passed direct API verification. Fresh Adam, warmup 20,
LR 1e-6, all batches and data/model revisions, cap 100, permanent saves every
10, and the W&B identity remain unchanged. State is in
`runs/e2b-hard-freshadam-save1/`; original logs, preemption/cancellation evidence,
and plan backup are retained. The first actual recovery checkpoint remains
pending. All 21 supervisor/monitor/janitor process trees were live at 02:58Z.

E2B easy completed update 2 at 02:53:25Z with finite loss 0.01503190,
gradient norm 3.06540, LR 1e-7, and duration 938.5s. Medium completed update 3
at 02:49:08Z with loss -0.00469794, gradient norm 7.42339, LR 1.5e-7,
and duration 747.2s. Both continue without a new crash; checkpoints are due at
update 5. E4B/12B reached 191/182 with finite metrics.

Qwen easy620 scored 70.708333%, versus best 71.6875%@610 (zero stopping
misses); medium600 scored 28.458333%, versus best 29.958333%@580 (one miss).
Hard740 set a new best of 10.770833% (zero misses). All three permanent full
checkpoints and stopping states passed direct S3 verification, with receipts
`rl-easy620-verified.json`, `rl-medium600-verified.json`, and
`rl-hard740-verified.json`. No stopping rule has triggered.

The comparison report rendered at 03:00:25Z passed audit at 03:00:34Z:
all six validation curves exactly match compute points, displayed compute
coverage is complete through 620/600/740, FLOPs are finite and monotonic,
no trailing missing compute rows remain in that snapshot, and all 17 evaluation
rows are retained. Automatic final RL evaluation remains enabled; all three
OPD runs and their final evaluations remain complete. Seven study workers
are Running, the hard E2B replacement is QUEUED, and the goal remains active.

## 2026-11-03 02:14Z — E2B easy OOM repair submitted; initial validations verified

E2B easy scored 41.25% at fresh step zero, then failed during its first actor
backward pass with CUDA OOM (roughly 57 GiB actor + 22 GiB resident vLLM on
79.19 GiB). No update completed and no full checkpoint was written. Stopped
its supervisor/cleanup sessions, canceled `job_dbkjupqctmkg08egnqng` with
Result True, and verified terminal job/pod state. Failure logs and the original
stage receipt remain in `runs/e2b-easy-freshadam/` under the Gemma controller.

Replaced it with `job_dbkk6lqctmkg07mhgi2g`, verified Running at 02:14Z,
2 H100s, high priority, borrowing true. Actor and inference microbatch sizes
are now 1 (from 8), with padded-token batching caps 4096 (from 12288).
This does not truncate long sequences; global/mini-batches and all statistical
training settings remain unchanged. The existing test command
`.venv/bin/python -m pytest tests/utils/test_prepare_micro_batches_fixed_length_sort.py -q`
passed all 5 tests. Runtime first-update verification remains pending.
The replacement uses `runs/e2b-easy-freshadam-repair1/state.json`, preserving
the W&B identity and automatic recovery. Stage, cancellation, and submission
receipts record the repair.

Medium and hard initial validations are 22.333333% and 13.395833%, respectively.
Both original workers remain active without reported failure. E4B/12B completed
189/179 with finite metrics. Qwen hard720 scored 10.166667% versus best
10.604167% at710; its permanent checkpoint and stopping state passed verification
at02:08Z (15 files, 24,722,918,152 bytes, zero misses, no stop trigger).

## 2026-11-03 01:57Z — Three E2B fresh-Adam continuations submitted

The user approved continuing from the available HF weights with fresh Adam state
and a 20-step warmup. Submitted easy130/medium280/hard230, each for 100 new updates,
2 H100s, high priority, borrowing true, with automatic full-state recovery after
preemption. Job IDs are `job_dbkjupqctmkg08egnqng`, `job_dbkjupsdqvrg07h9qna0`,
and `job_dbkjupqctmkg08egnqo0`, respectively. Direct API/pod verification at 01:57Z
found all three IN_PROGRESS with Running workers, zero restarts, and correct policies.
They are initializing; no completed training update is claimed yet.

Startup follow-up at 02:06Z: all three workers loaded the intended pinned HF
subfolders, reported no previous full checkpoint to restore, and constructed
100-step schedulers with 20 warmup steps. The new W&B runs are visible and their
actual actor configs match LR 1e-6, constant schedule, batch 64 × 16 responses,
mini-batch 32, patience 10, and world size 2. Initial validation and optimizer
results are still pending. Evidence is in the controller's
`e2b_fresh_adam_runtime_startup_verified.json` and
`e2b_fresh_adam_wandb_config_verified.json`. All eight study workers passed the
02:04Z pod check with zero restarts; all 21 required monitoring/supervisor/cleanup
sessions had live process trees at 01:59Z.

Pinned HF folders and empty output prefixes passed preflight. New run counters
start at zero, so scheduler warmup runs for the first 20 updates. Old optimizer,
RNG/data-loader, and stopping state are not imported. Recovery uses the new run's
full checkpoints, preserving Adam and warmup progress. The controller guards and
checkpoint watcher were updated for this explicitly authorized initialization mode;
the E4B/12B configurations were verified unchanged. Full details, W&B links,
source revisions, and the distinction from an exact resume are recorded in
`docs/GEMMA4_CONVERGENCE_AUDIT_20261102.md` and `docs/GEMMA4_RESULTS.md`.

Qwen easy600 and hard710 permanent full checkpoints passed S3 object-size and
stopping-state verification at 01:52Z. Easy scored 71.020833% (best 71.291667%
at570, zero misses); hard set a new best 10.604167% at710, zero misses. Medium580
also set a new best 29.958333%, verified at 01:38Z. The refreshed comparison report
generated at 01:55:50Z passed its audit at 01:56:11Z: all six curves match the FLOP
points, no displayed validations or compute records are missing, cumulative
FLOPs are finite and monotonic, and all 17 evaluation rows remain. RL compute
coverage is 602/584/713, covering validation600/580/710.

## 2026-11-03 01:48Z — JWei05 Hugging Face checkpoint search completed

Authenticated as JWei05 and checked all 97 model and 90 dataset repository
trees, plus 99 retained revisions of the exact E2B difficulty RL repositories.
Latest available weights: easy 130 (original terminal 170), medium 280
(terminal 280), hard 230 (terminal 230). No matching full resume state was
found. Easy 140–170 are absent from retained HF history. The separate
E4B-to-E2B distillation checkpoint with optimizer shards is a different
experiment and cannot substitute for these RL checkpoints. The three E2B
extensions remain unsubmitted. Full findings and provenance are recorded in
`docs/GEMMA4_CONVERGENCE_AUDIT_20261102.md` and
`.scale_train_supervisors/gemma4-extensions-20261102/hf_e2b_search_summary_20261103.json`.

The full historical ScaleTrain account scan also found an old July 29 job,
`job_d9l4hgurkvuh0qheo3rg` (`gemma4-e2b-nemorl-repro-10s-gke`), marked PENDING.
This is separate from the current extensions and was left untouched.

## 2026-11-02 22:03Z — 12B repair passed weight sync; E4B173; Qwen hard610 new best

Replacement 12B hard `job_dbkg9nkdqvrg07h9qms0` submitted/admitted21:47Z.
Verified all68 environment fields, pinned code, one8-H100 node, high priority,
borrowing false, and exactly one active12B extension. Weight-filter test passed
(1 passed,14 deselected). Complete169GB checkpoint restored21:55Z;
model/optimizer/RNG/scheduler loaded from160 by22:00Z. Patience2→10, misses0,
best27.666667%@140 retained. Initial FSDP→vLLM synchronization passed, verified
from the pinned trainer's post-sync marker; training loop entered160/260.
All35 checked recipe/revision fields match the original run. First update pending.

E4B hard completed173 at22:01Z: finite loss-0.00301825, gradient norm4.96199,
LR1e-6, step939.97s. No restarts. Persistent checkpoint watcher
`g4-ext100-checkpoints-watch` now verifies full recovery shards and early-stopping
state once per minute alongside status/metrics watchers. Current160/170 source
checkpoints pass; new extension recovery saves remain pending.

Qwen hard610 reached a new best10.083333%; medium520 scored27.125% versus
best27.8125%@510; easy530 scored69.9375% versus best70.166667%@520.
Medium520/hard610 permanent full checkpoints verified,15 files each (~24.72GB).
Report refreshed21:59Z and audited22:01Z: six curves and compute points match,
no omitted new-run validation steps or observation errors,17 completed eval rows.
Compute coverage534/520/611. Final RL evaluations await training completion.
The three E2B launches still await access to their exact full checkpoints.

## 2026-11-02 21:47Z — 12B startup failure repaired; E4B through 172

The first 12B extension restored full step-160 model/optimizer/RNG/scheduler
state, migrated patience 2→10, reset misses and retained best 27.666667%@140.
At 21:40:58Z it failed on the first FSDP→vLLM synchronization because the
controller omitted the established `VERL_SKIP_VLLM_MM_WEIGHT_RELOAD=1` flag:
`embed_vision.pos_embedding` is absent from the text-only rollout model. No new
training update completed. Supervisor stopped; exact job `job_dbkfgr1juu4g07jqgv80`
canceled with `Result: True`; terminal API state and worker disappearance verified.
The missing flag is restored in the plan/controller; the pinned runtime already
implements it. A replacement supervisor is starting from 160 with the same eight
H100s, high priority, borrowing false, W&B ID and checkpoint prefixes. Retry state
is isolated in `runs/12b-hard-repair1/`; original logs and cancellation/failure
evidence remain in `runs/12b-hard/`. Submission and first update remain pending.

E4B hard completed step172 at21:45Z: loss0.0001047344, gradient norm2.07282,
step930.8s, all finite. W&B metrics are delayed after an HTTP503, so progress is
confirmed from the persistent pod log. Qwen RL workers remain healthy, no
restarts, roughly steps533/519/607; final-evaluation handoff remains armed.
The three E2B runs remain unsubmitted pending exact full-checkpoint access.

## 2026-11-02 — Gemma4 extensions: two submitted, three await original checkpoints

Authorized continuations: E2B easy 170→270, medium 280→380, hard 230→330;
E4B hard 170→270; 12B hard 160→260. Preserve each full optimizer/RNG/data state,
seed 42 recipe, and prior best checkpoint. 12B uses one 8-H100 node, high priority,
borrowing false; E4B uses 4 H100 and each E2B 2 H100, high priority, borrowing true.
Patience is extended to 10 validations with a one-time streak reset at the source
terminal step; validation/permanent checkpoints every 10, rolling recovery every 5.

Controller and source configurations: `.scale_train_supervisors/gemma4-extensions-20261102/`.
The pinned remote runtime is `d7ad26b46c5951a32bf4a9d0c94f647522fbd03e`.
New checkpoint/artifact prefixes start with `gemma4-convergence-ext100-20261102`.
Status and W&B watchers run in `g4-ext100-{status,metrics}-watch`, once per minute.
Each submitted run gets an automatic preemption/failure supervisor and a rolling
checkpoint janitor; retries keep the requested borrowing policy.

12B hard and E4B hard source terminal full checkpoints verified (world sizes 8/4,
169.07/108.91 GB); both prior-best and terminal checkpoints were copied into
isolated prefixes and verified. 12B submitted20:54Z as `job_dbkfgr1juu4g07jqgv80`,
queued for team GPU quota with its requested borrowing-false policy. E4B submitted
20:59Z as `job_dbkfjf9juu4g07jqgv8g`, admitted; worker startup/resume verification
pending. Both have supervisors and checkpoint janitors. Fixed the initial 12B
janitor's zsh equals-expansion issue by explicitly running its loop under bash;
verified its first cleanup. Training was unaffected. See
[`GEMMA4_CONVERGENCE_AUDIT_20261102.md`](docs/GEMMA4_CONVERGENCE_AUDIT_20261102.md)
for the full continuation plan and links.
The three exact E2B sources remain unresolved: original local2gpu W&B runs
`b2s9vnvp` (terminal resume `mflycivt`), `py4wqfa7`, `3q3dfp5e` used
`/home/ubuntu/gemma4-e2b-difficulty-s42/{easy,medium,hard}/ckpts` on Lambda.
The existing generic E2B S3 checkpoints belong to different runs and must not be
substituted. Requested an accessible archive or SSH connection from the user.

Qwen D06 monitoring remains active: API/pods checked 20:41Z, all three RL workers
healthy, attempt 1, zero restarts, 2 H100 each, high, borrowing false. Report updated
20:44Z: easy 70.0208%@510 (new best), medium 26.8542%@500 (best 27.5417%@460),
hard 9.8958%@580 (best 9.9792%@560). All stopping miss counters 0. Compute ledger
covers 513/501/581, all displayed validation points match exactly, no observation
errors. Three OPD runs/evals remain complete; final RL eval handoff remains armed.

## 2026-11-02 18:52Z — Report diagnostics exposed; Gemma convergence question audited

Added the already-verified response lengths/truncation rates to the readable
Qwen d06 report, including the distinction between32 sampled responses/question
for diagnostics and8/question for own-sample NLL. Re-rendered cached scores at
18:42:56Z; all17 new table rows match the ledger exactly. Existing report tests:
` .venv/bin/python -m pytest -q tests/special_standalone/test_rl_distill_qwen3_d06_report.py`
passed10/10; scoped `git diff --check` passed. No training runtime changed.

The user asked whether Gemma experiments reached plateaus, then limited the
scope to Gemma4 E2B/E4B/12B. Fresh W&B histories/stopping summaries are saved in
`.scale_train_supervisors/gemma4-convergence-audit-20261102/wandb_histories.json`;
findings and exact E2B identities are in
`docs/GEMMA4_CONVERGENCE_AUDIT_20261102.md`. Most primary RL runs showed several
post-peak validations.12B hard stopped after only two misses and nearly recovered
at160, so its plateau evidence is weak. Exact local E2B runs ended170/280/230
with four misses each; published130/240/190 checkpoints stayed best. Earlier
same-name E2B runs are separate experiments. Fixed-step distillation budgets
are not blanket evidence of convergence. No Gemma launch/resume was authorized
or performed by this question.

Qwen monitoring stayed active during the read-only review: API/pods were refreshed
at18:48–18:49Z; no training failures/recoveries or new jobs. Latest inspected logs
show easy480 validation starting18:50:04Z and hard538 at18:49:54Z with finite
loss/gradient; medium's previous inspected step was469. No newer validation score
has been verified. Keep the original stopping rules and existing supervisors.
All one-shot processes have finished; no pending handles. Previous goal turn made
progress; this turn added planned report diagnostics and answered the Gemma audit
while verifying live training. Goal remains active for the three RL completions,
audited best/final evals and final comparison. Next: medium470, easy480, hard540.

## 2026-11-02 04:05Z — All OPD evaluations complete; direct RL continues

Medium eval **job_dbk0d4tsaclg089fmaf0** finished both tasks and emitted
PASSK32_DONE at03:58:04Z. At03:59:01Z all three OPD eval jobs were independently
confirmed COMPLETED/Succeeded, attempt1, zero restarts, correct two-GPU/high/
borrowing-false policy. All evaluation supervisors ended with
COMPLETED_RECEIPTS. Do not restart any OPD trainer or OPD evaluator.

At03:59:08Z, `audit_evals.py opd-medium` verified both published tasks and the
complete group: pinned checkpoint identities,300 questions×32 binary grades,
all grade-derived metrics,2,400 own-NLL sequences, exact NLL file equality, and
nonempty samples/grades/NLL/summary artifacts. Student260 serves both best and
final roles. Evidence is in evaluation_checks.jsonl and eval_summaries/opd-medium.
The same audit had already passed every easy/hard task. Thus all **eight unique
OPD student/teacher evaluation tasks** are complete and independently verified.

| Difficulty | Final OPD pass@1 | Teacher pass@1 | Final OPD pass@32 | Teacher pass@32 |
|---|---:|---:|---:|---:|
| Easy | 72.34375% | 72.17708% | 98.00000% | 96.33333% |
| Medium | 33.13542% | 34.75000% | 86.00000% | 84.00000% |
| Hard | 13.57292% | 13.59375% | 58.33333% | 55.66667% |

Final OPD closely matches teacher pass@1 on easy/hard. Medium retains an
observed **1.61-point pass@1 gap**, despite higher sampled pass@32. Medium
student/teacher own-sample NLL =0.409266/0.395274 nats/token. Do not generalize
the easy/hard matching conclusion to medium or claim statistically established
pass@32 improvements. Best-validation checkpoints are separately reported;
these comparison rows explicitly use final OPD checkpoints.

Report refreshed from W&B at03:59–04:01, then rebuilt from that score snapshot
at **04:04:23Z** with the final compute ledger. It contains six training curves
and **17 verified evaluation rows** (nine baselines plus eight OPD/teacher tasks),
with no observation errors. Every scored checkpoint has consecutive matching
compute. Coverage: RL easy/medium/hard **121/121/121**; OPD **350/260/270**.
Complete OPD student-phase costs easy/medium/hard =**0.701964/0.786999/0.693295
EFLOP**. Initialization and teacher costs remain separately accounted for.
Visually inspected the rebuilt FLOP figure; labels, legends and phase/full-
pipeline panels render correctly. Updated the experiment note with every
completed OPD comparison and medium's stopping/selection distinction.

Training API/pods at04:02:43Z: the three original RL jobs remain
IN_PROGRESS/Running, attempt1, zero restarts, high priority, borrowing false,
two GPUs each; supervisors live. The three OPD jobs remain COMPLETED/Succeeded.
Report snapshot's RL validation values are easy54.6458%@120, medium11.1458%@120
(best11.6042%@110), hard3.6042%@120 (best3.7292%@100). Later130-step results
must be collected separately. At04:01:33Z independently verified hard RL120's
permanent checkpoint:15 files /24,722,918,153 bytes. All observed actual
optimizer losses/gradients are finite. No recovery/runtime changes were needed.

All one-shot collectors, auditors and report writers are complete. The
persistent metrics observer and evaluation handoff remain live for **the three
unfinished RL runs**, their best/final evaluation jobs, and the full final
comparison. Goal stays active; OPD completion does not complete the experiment.
Preserve caps/ES and borrowing false. Next: RL130/120 observations and further
checkpoints; audit each eventual RL completion/evaluation through the existing
handoff. At final experiment completion, also review figure/report captions
that currently describe ongoing training. No new tests were required for
these observation/documentation changes; documentation diff checks passed.

## 2026-11-02 03:46Z — All OPD training complete; easy evaluation audited

Previous goal turn made progress through hard eval completion and easy training
completion. This turn continued all existing jobs. A Kubernetes credential
retrieval error at03:32 was resolved by retrying the read; API/W&B still showed
progress throughout. No credentials, runtime settings, or jobs were changed.
Fresh pod checks at03:34/03:38/03:42 succeeded with zero restarts.

Medium OPD250 scored32.8750% (ES9), then **260 scored33.9167%**, a new raw
maximum. Its improvement over tracked best160 (33.6875%) was below0.5 points,
so ES10 triggered normally. At03:41:40Z independently verified final260 and
best-HF completion receipts, identity/seed/world size, and all six best-HF
objects (4,074,944,691 bytes). The automatic alias retains ES-best160; final
evaluation correctly uses **raw-best260**. Permanent260 verified15 files /
24,722,918,180 bytes. At03:42:03Z all three OPD training jobs were confirmed
COMPLETED/Succeeded, attempt1, zero restarts; only the three RL trainers remain.

Existing watcher started medium eval supervisor at03:41:19Z and submitted
**job_dbk0d4tsaclg089fmaf0**. At03:42:43Z independently verified
IN_PROGRESS/Running, two GPUs, high priority, borrowing false, zero restarts.
Manifest has two tasks: student260 with both best/final roles, and frozen
teacher680. Independently recomputed selection from all27 validation rows
(0–260) and verified both exact HF exports at03:42:41Z. Training receipts,
checkpoint checks and export-selection checks are in the grid's audit JSONLs.
No duplicate evaluation was submitted. Medium results remain pending.

Easy eval **job_dbk04elsaclg089fmacg** is COMPLETED/Succeeded, attempt1,
zero restarts at03:42:43Z. All three tasks passed independent source/protocol,
grade-derived score, NLL and artifact audits by03:44Z:

| Easy policy | pass@1 | pass@32 | Own-sample NLL (nats/token) |
|---|---:|---:|---:|
| OPD best-validation260 | 71.53125% | 98.00000% | 0.220887 |
| OPD final350 | 72.34375% | 98.00000% | 0.221431 |
| Original-base RL teacher470 | 72.17708% | 96.33333% | 0.220796 |

Final OPD approximately matches teacher pass@1/NLL. Higher sampled pass@32
is not claimed as an established improvement. Both easy and hard comparisons
are now documented in the experiment note; medium's best/final deduplication
and the early-stopping/raw-best distinction are also recorded.

Added ignored read-only `audit_evals.py`: explicit run IDs only; validates
published summary identity/protocol, recomputes pass@k and pass_hat@k from300×32
binary grades, recomputes mean accuracy/length/boxed/truncation, verifies NLL
file equality and nonempty artifacts, and stores local evidence/summary hashes.
Validated it against the three completed hard tasks, then the easy tasks as
they appeared. It never launches or mutates remote work. Use it for remaining
evaluation groups; do not run it concurrently with report writes to the same
local eval-summary cache.

Direct RL latest known results: easy54.6458%@120 (new best), medium11.6042%@110,
hard3.6250%@110 (best3.7292%@100; within stopping tolerance). Verified hard
RL110 (15 /24,722,918,140), easy RL120 (15 /24,722,918,277), and medium RL120
(15 /24,722,918,280); medium120's score still needs collection. All actual
optimizer losses/gradients observed finite. One FLOP refresh is underway,
covering the three RL phases and final medium OPD260; rebuild the report after
it completes. Existing report snapshot is03:25 with12 eval rows; the next
refresh should include15 verified rows (nine baselines plus easy/hard groups).

Goal remains active through medium evaluation, all three RL completions and
their final evaluations/comparison. Preserve caps/ES, OPD v1, and borrowing false.
Persistent metrics/evaluation observers remain live. No training recovery was
needed and no remote runtime code changed.

## 2026-11-02 03:27Z — Hard evaluation complete; easy OPD finished and evaluation launched

Hard eval **job_dbjvp1tsaclg07ls0m90** is COMPLETED/Succeeded, attempt1,
zero restarts, verified at03:20:43Z. Its supervisor exited with
COMPLETED_RECEIPTS. At03:20:57Z independently audited teacher910's summary,
300×32 binary grades and recomputed all six pass@k scores, own-NLL file and
2,400 scored sequences, plus samples/grades/NLL/summary object sizes. All three
hard-task summaries pass the group's identity/protocol validator. Evidence is
in `evaluation_checks.jsonl` and `eval_summaries/opd-hard/`.

| Matched hard policy | pass@1 | pass@32 | Own-sample NLL (nats/token) |
|---|---:|---:|---:|
| OPD best-validation170 | 13.28125% | 57.66667% | 0.561308 |
| OPD final270 | 13.57292% | 58.33333% | 0.555370 |
| Original-base RL teacher910 | 13.59375% | 55.66667% | 0.558133 |

Final OPD approximately matches teacher pass@1/NLL; observed pass@32 is higher,
but no statistically established improvement is claimed. Final also slightly
exceeds the validation-selected checkpoint on these new samples. Added this
completed comparison and interpretation to the experiment document.

Easy OPD stopped normally at **350** (ES10), final **72.1250%**, raw best
**72.3333%@260**. Independently verified completion/best-HF receipts at03:23:23Z:
correct identity/seed/world size, final350, ES-selected best250, all six best-HF
files totaling4,074,944,691 bytes. Permanent350 verified15 files /
24,722,918,306 bytes. Its automatic best-HF step250 differs from raw-best260;
the evaluation manifest correctly selects **260,350,teacher470** with complete
validation history. Evidence is in training_completion_checks.jsonl and
checkpoint_checks.jsonl. Training API at03:23:52Z: COMPLETED/Succeeded,
attempt1, zero restarts; do not restart the finished supervisor.

Existing watcher started easy eval supervisor at03:23:03Z and submitted
**job_dbk04elsaclg089fmacg** at03:23:39Z. Independent API/pod check03:24:09Z:
IN_PROGRESS/Running, two GPUs, high priority, borrowing false, zero restarts.
Logs verify code archive hashc8221a4348a96ef0 and the manifest's three tasks
under two TP1 slots. Subsequent pod logs verify best260 started03:26:11Z on
GPU0 and final350 started03:26:30Z on GPU1. No easy evaluation summaries yet;
never duplicate this job.

Four trainers remain: direct RL easy/medium/hard and medium OPD. API03:23:52Z
confirms Running, attempt1, zero restarts, correct policy, supervisors live.
Latest observed validation: easy RL **52.1042%@110**, medium RL worker
**11.6042%@110**, hard RL **3.7292%@100**, medium OPD **33.5417%@240** (ES8;
raw best33.6875%@160). Medium OPD250 is evaluating. New independent permanent
checks also verified easy RL110 (15 /24,722,918,277), hard RL100
(15 /24,722,918,151), and medium OPD240 (15 /24,722,918,180).
At03:27:41Z verified medium RL110 (15 /24,722,918,279); the persistent W&B
observer has also received its step110 row. All one-shot handles are complete.

Report refreshed and generated03:25:00Z: six training curves, **12 verified
evaluation rows**, no observation errors. It includes both completed OPD runs
and all hard matched evaluations. Medium RL's later110 worker result is not
yet in that saved score snapshot. Consecutive compute coverage RL110/109/102,
OPD350/244/270 covers every scored point in the report. Easy's complete student
phase is **0.7019639623 EFLOP**; hard remains0.6932947992. No interpolation.
All FLOP/report writers completed. Only docs/generated artifacts changed; no
runtime changes or new tests were needed. Documentation diff checks passed.

Goal stays active through the remaining four trainers, easy eval, future
best/final/teacher evaluations, and final comparison. Preserve caps/ES and
borrowing false. Metrics and eval observers remain live. Next: verify easy
evaluation progress/summaries, monitor medium OPD250/260, and direct RL120.

## 2026-11-02 03:02Z — Hard OPD completed; matched final evaluation running

Hard OPD completed normally at **step 270**, triggering its ten-validation
patience rule. Raw best **13.6458%@170**, final **12.9792%@270**; all 28
validation observations (0–270 every ten steps) are present. At 02:58:10Z,
independently verified training completion and best-HF receipts, including run
identity/world size/seed/difficulty, final270, best170, and all six best-HF
objects (4,074,944,691 bytes). Final permanent checkpoint270 was also verified:
15 files / 24,722,918,191 bytes. Evidence is in the grid's
`training_completion_checks.jsonl` and `checkpoint_checks.jsonl`.

API/pods 02:59:29Z confirm hard OPD COMPLETED/Succeeded, attempt1, zero restarts;
its training supervisor and janitor exited normally. Do not restart them. Other
five trainers remain IN_PROGRESS/Running, attempt1, zero restarts, correct
two-H100/high-priority/borrowing-false policy. No training recovery was needed.
Easy OPD320 scored 70.4792% (ES7; raw best72.3333%@260); medium OPD220 scored
32.6458% (ES6; raw best33.6875%@160). Hard RL90 improved to 3.1875%.
Worker ES states subsequently show easy/medium RL100 at 49.1458%/10.7083%; their
full W&B rows/checkpoint receipts remain to be collected.

Existing eval watcher started hard-OPD evaluation supervisor at 02:57:50Z and
submitted **job_dbjvp1tsaclg07ls0m90**. At 03:02Z independently verified
IN_PROGRESS/Running, one worker requesting two GPUs, preset p5.48xlarge:2,
high priority, borrowing false, zero restarts. Manifest selects exact best170,
final270, and frozen original-base RL teacher910. Runtime0773a137, 300 questions
×32 samples, actual pass@1/2/4/8/16/32 and own-sample NLL on8/question. Pod logs
confirm two TP1 slots: best170 started03:01:39Z, final270 started03:01:58Z.
No final evaluation summaries exist yet; do not submit another evaluation.

Added an ignored read-only `evals_once.py` grid helper for existing evaluation
API/pods and per-task generation logs. Updated the experiment document to remove
stale pre-evaluation status. A single FLOP refresh and checkpoint verification
are underway; the report will be rebuilt after those observations complete.
Persistent metrics and evaluation observers remain live. Goal stays active
through the remaining five trainers and all verified final evaluations.

## 2026-11-01 21:39Z — Launch all six distilled-1.7B RL / OPD v1 runs; monitoring active

User approved execution and close monitoring/failure repair. Committed prepared
launchers as f0f0d375, verified sources/empty output namespaces, and submitted all
six supervised jobs at21:39Z. Actual ScaleTrain configs confirm borrowing false,
priority high, 2 H100s each (`p5.48xlarge:2`), EKS/team egp/product train.enterprise_rlvr.
Runtime remains pinned to a9c23926. The borrowing fallback watcher does not include
these names. All six currently QUEUED for team GPU quota, with no worker pods or
training failures yet. Do not duplicate submissions or switch to borrowing true.

Initial jobs: RL easy/medium/hard `job_dbjr351juu4g08aqbce0` /
`job_dbjr355saclg07ls0leg` / `job_dbjr35dsaclg089fm9ig`; OPD easy/medium/hard
`job_dbjr351juu4g07jqgs1g` / `job_dbjr35dsaclg089fm9j0` / `job_dbjr359juu4g08aqbceg`.
Live states: `.scale_train_supervisors/q3-d06-1p7b-*/state.json`; grid record:
`.scale_train_supervisors/d06-grid-20261101/launch_record.json`.

Prepared the existing pass@32 evaluator to accept a hash-pinned explicit task
manifest and optional own-sample NLL. This will evaluate exact best/final exports
after training; 6 CPU manifest validation tests and shell syntax passed. No eval
job submitted yet. Full setup/status: `docs/QWEN3_DISTILLED_1P7B_RL_VS_OPD.md`.
Goal remains active through training, recovery, evaluation and comparison.

## 2026-11-01 21:11Z — Prepare distilled 1.7B RL vs same-size RL-teacher OPD (NOT LAUNCHED)

User requested setup/recap only. Prepared six runs: direct RL on easy/medium/hard
from the 0.6B→1.7B off-policy step-1000 student, and OPD v1 into that same student
from the original 1.7B-base RL teachers at steps 470/680/910 respectively. All four
source exports/configs/tokenizers and completion receipts verified on S3; teacher
checkpoint validation states give 72.60%/34.73%/14.06% mean@16. New output prefixes
were empty. Fresh optimizer/data state in both arms; no dependency on the new RL.

Proposed RL cap1000, existing ES5/one-point miss tolerance; OPD cap500, v1 lr2e-6,
warmup20, ES10/min_delta0.005. All jobs borrowing false, priority high, 2 H100s each.
Added explicit S3-initialized OPD student mode and distinct supervisor/job names
without changing legacy defaults. Offline planner only prints a manifest/commands;
it has no launch mode. Runtime pinned to a9c23926. No jobs, supervisors, canaries,
eval watchers, uploads or commits started for this plan.

Setup, scientific interpretation, evaluation protocol and exact command manifest:
`docs/QWEN3_DISTILLED_1P7B_RL_VS_OPD.md` and its `.plan.json` sibling. Planner:
`scale_train/plan_qwen3_distilled_1p7b_rl_vs_opd.py`. Validation: 12 CPU tests passed
in `tests/special_standalone/test_rl_distill_qwen3_distilled_1p7b_plan.py`, including
all six supervisor→launcher paths with mocked tmux/submission; shell syntax and
`git diff --check` passed. GPU runtime behavior remains untested for the new runs.

## 2026-11-01 16:54Z — 0.6B→1.7B base matching COMPLETE; all 18 evals available

Verified ScaleTrain job `job_dbidl3ush7hg08dhc2qg` COMPLETED, supervisor COMPLETED_RECEIPTS,
and no active worker. Training finished at1000 steps onOct30 23:04Z; checkpoints250/500/750/1000
have complete S3 receipts. All18 eval summaries finished byOct31 03:39Z (300 held-out questions/band,
32 samples/question, actual pass@1..32 and own-sample NLL). No RL follow-up launched.

Easy/medium/hard pass@1 (%): teacher **11.65/3.14/1.57**, original1.7B **31.20/9.34/3.67**,
final1.7B **10.23/2.82/1.52**. Pass@32: teacher **75.00/40.67/25.67**, original1.7B
**92.67/67.67/44.00**, final1.7B **73.67/36.67/27.33**. This is approximate performance matching
without RL; own-sample NLL still remains below the teacher (final2.49/2.21/2.33 vs3.50/2.92/3.22).
Full checkpoint tables and metric definitions added to `docs/QWEN3_0P6B_TO_1P7B_BASE.md`.
All18 raw summaries copied to the r4 state directory as `final_eval_summaries.json`.

## 2026-10-30 17:58Z — All 0.6B traces generated; recover finalizer shutdown hang

Status check found streaming job `job_dbib1vhir1lg08a79feg` still IN_PROGRESS but silent since16:41:50Z.
All remaining **40,000 training responses** were generated15:07–16:18 (75,674,854 tokens in71min;
~17.7k combined output tokens/s, ~12x the previous ~1.47k/s), with zero writer backpressure.
All **900 validation responses** were generated by16:21Z. All **282 training shards /72,000 rows**
were graded, validated and saved to S3 by16:42Z, but no TRACE_FINALIZATION_DONE marker appeared.
No distillation checkpoints or eval results exist yet.

The finalizer uses a nested math-verifier ProcessPoolExecutor. A future timeout returns a score
without stopping the verifier, so abandoned work can hang outer-worker interpreter shutdown.
Runtime fix **`a9c23926`** explicitly terminates/kills only each finalizer's owned verifier workers
after the shard returns, and bounds manager cleanup. Scores/targets are unchanged. Restoration
skips raw responses when a complete final parquet/manifest pair exists, with four parallel downloads;
raw validation responses are retained because their final shards are not yet built.
**34 tests passed**, including a real nested pool with a verifier that ignores SIGTERM, proving
outer shutdown completes, plus raw restoration selection. Shell syntax and whitespace checks passed.

Stopped the old supervisor and canceled the stuck job (`Result: True`, API CANCELED, pod gone).
Verified and snapshotted all282 final training shards and900 raw validation responses in
`.scale_train_supervisors/q3-0p6bbase-dist-1p7b-20261030-g2-streaming-r4/preserved_snapshot.json`.
No generation needs repeating.

Replacement **`job_dbidl3ush7hg08dhc2qg`** submitted17:57:35Z, API IN_PROGRESS / pod Running.
Pod: `q3-0p6bbase-dist-1p7b-jasonwei-202610-n1pzq-workers-0-0-gwg8n`.
State: `.scale_train_supervisors/q3-0p6bbase-dist-1p7b-20261030-g2-streaming-r4/`.
Same tmux `rl-q3-0p6bbase-dist-1p7b`. `verified_job.json` confirms **2 H100s, borrowing false,
high priority, no canary**, streaming/resume flags and code `a9c23926`.
Recovery verified19:21Z: train finalizer exited18:05:31Z and validation finalizer18:06:27Z. Full trace bundle completed18:19Z with72,900 rows /135,982,921 response tokens. First optimizer step18:54:45Z; latest110/1000. Held-out KL fell0.125094 at step0 →0.091235 at110 (~27% reduction), with finite loss/gradients. Wall pace~14.6s/step including validation; first permanent checkpoint at250, approximately4h remaining training before offline evals. Still2 H100s /borrowing false /high priority; no checkpoint/eval artifacts yet.

Launch command is the previous streaming command with `CODE_REF=a9c23926` and
`SUP_TAG=-g2-streaming-r4`; every other override is unchanged.

## 2026-10-30 15:00Z — Continuous 0.6B trace collection; defer grading and eliminate per-shard drains

User authorized stopping/resuming the 0.6B→1.7B control to remove grading pauses and batch stragglers.
Stopped the r2 supervisor and canceled `job_dbi13hpir1lg08a79br0` (`Result: True`, API CANCELED,
worker gone). Preserved **125 complete S3 shards / 32,000 responses**; snapshot saved in the new state directory.

Runtime commit **`9a94e15f`** adds opt-in continuous request replenishment across logical shard boundaries,
vLLM flat logprobs, and skips unused alternative-token string decoding while preserving response decoding/stops.
Ungraded raw responses are atomically saved as primitive NPZ arrays and mirrored asynchronously to S3;
partial shards resume per response. Grading, rank/schema validation and parquet conversion run only after
both splits finish generation, with 8 CPU finalizers; full bundle validation still gates distillation.
Original shard identities, question/sample seeds, 8192 cap, top-128/tail bucket and 1000-step fit are retained.
Actual runtime/source changes are recorded in `engine_changes.jsonl` via `TRACE_PIN_ENGINE_IDENTITY=1`.

**31 focused CPU tests passed**, including continuous refill before stragglers finish, ungraded raw resume,
raw/legacy top-k equivalence, corrupt/missing-target rejection, deferred grading, and final parquet validation.
Shell syntax and whitespace checks passed. Installed vLLM FlatLogprobs layout independently verified without GPU work.

Replacement **`job_dbib1vhir1lg08a79feg`** submitted 15:00:14Z, API IN_PROGRESS and worker admitted.
State: `.scale_train_supervisors/q3-0p6bbase-dist-1p7b-20261030-g2-streaming-r3/`.
Tmux: `rl-q3-0p6bbase-dist-1p7b`. `verified_job.json` confirms **2 H100s, borrowing false, high priority,
DISTILL_CANARY=false**, streaming/resume flags and pinned code. No borrowing fallback.
Live verification at 15:08:23Z: both workers reused all 125 original shards (62+63); all 250 original parquet/manifest objects retain their S3 ETags. Both maintain **256 active requests** with **0.00 s write backpressure**. First minute saved **1,129 new responses**, at **8,033 + 8,450 = 16,483 output tokens/s**, versus ~1,467/s before (~11x initial observed throughput). A live raw response downloaded from S3 passes sampled-token/top-128 rank and logprob validation. These are initial measurements, not a settled completion ETA. Evidence: `verified_streaming_progress.json`.

Exact launch:
```bash
CODE_REF=9a94e15f TEACHER_SPEC=q0p6b-base-all STUDENT=q1p7b GPUS=2 ALLOW_BORROWING=false \
SUP_TAG=-g2-streaming-r3 MAX_RELAUNCHES=40 FAILURE_BACKOFF_SECONDS=900 MAX_FAILURE_BACKOFF_SECONDS=3600 \
EXTRA_ENV_VARS=TOPK_KL_TAIL_BUCKET=true,DISTILL_CANARY=false,EVAL_N=32,VERL_FAIL_ON_NONFINITE_GRAD=1,TRACE_STREAMING=true,TRACE_PIN_ENGINE_IDENTITY=1,TRACE_FINALIZE_WORKERS=8 \
bash rl-distill-scripts/scale_train/start_qwen3_30bm_to_4b_distill_supervisor.sh
```

## 2026-10-30 03:40Z — Repair 0.6B matching trace startup; supervised replacement

The two-GPU job `job_dbhv389ir1lg07nil9fg` was admitted03:19Z, downloaded the correct 0.6B base,
and prepared9000 train /900 validation questions. It failed03:22Z before emitting a trace because
`q0p6b_base_all_to_1p7b` was missing from the generator's argparse direction registry.
S3 confirms zero trace/checkpoint objects. Stopped its supervisor before the automatic retry.

Fixed the generator registry and the corresponding training-view allowed direction / Qwen sampling override.
The worker log filter now surfaces argparse errors. Added a CPU regression that exercises the actual
argument parser and training generation-contract validation. **17 focused tests passed**, shell syntax and
whitespace checks passed. Runtime commit **`f2817b1f`**.

Replacement **`job_dbi13hpir1lg08a79br0`** submitted03:40:56Z; a worker was admitted immediately.
Supervisor: `.scale_train_supervisors/q3-0p6bbase-dist-1p7b-20261030-g2-nocanary-r2/`.
Retains **2 H100s, borrowing false, high priority, DISTILL_CANARY=false**, the same 72000-trace /1000-step
recipe and18 evaluation summaries. Its `verified_job.json` records the submitted ID and live job config.

## 2026-10-30 01:24Z — Resize 0.6B → 1.7B base matching to two GPUs; skip canary

User changed the approved allocation to **2 H100s** and explicitly requested **no canary**.
Stopped the original supervisor with a persistent STOP marker, then canceled the still-queued
4-GPU job `job_dbhv05hir1lg07nil9e0` (ScaleTrain `Result: True`, API CANCELED, no pod).
Replacement **`job_dbhv389ir1lg07nil9fg`** was submitted01:23:45Z and is **QUEUED**.
Live API confirms `p5.48xlarge:2`, one instance, borrowing **false**, priority **high**,
and `DISTILL_CANARY=false`. Retry command retains these settings and runtime `3a311622`.
The 72000 traces, 1000-step forward-KL/tail-bucket fit, global batch128, and all18 eval summaries are unchanged.
No completed work needed migrating; the original job never acquired a worker.

- Replacement state: `.scale_train_supervisors/q3-0p6bbase-dist-1p7b-20261030-g2-nocanary/`.
- Old state/STOP retained at `.scale_train_supervisors/q3-0p6bbase-dist-1p7b-20261030/`.
- Verified old/new API metadata saved as `verified_resize.json` in the replacement state directory.
- Real two-GPU launcher dry-run passed. Current launch command updated in `docs/QWEN3_0P6B_TO_1P7B_BASE.md`.

## 2026-10-30 01:17Z — Qwen3 0.6B base → 1.7B base matching SUBMITTED (borrowing false)

User approved the complete base-matching proposal and explicitly requested borrowing false.
One supervised job **`job_dbhv05hir1lg07nil9e0`**, `q3-0p6bbase-dist-1p7b`, high priority,
four H100s on EKS; code pinned **`3a311622`**. At01:18Z ScaleTrain reports **QUEUED**, no pod yet.
The live job command confirms the 0.6B teacher, original 1.7B student, tail bucket, canary, n=32 evals,
and pinned code. Borrowing is false on retries; the job is not registered with the borrowing fallback watcher.

- Teacher `Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`; student
  `Qwen/Qwen3-1.7B-Base@ea980cb0a6c2ae4b936e82123acc929f1cec04c1`. Tokenizer identities match.
- One pooled easy/medium/hard dataset: 9000 training questions ×8 teacher samples =72000 trajectories.
  Existing Qwen prompt, seed42, temperature1, response cap8192; correctness is not a training filter.
- Off-policy top128 forward KL **with tail bucket**; batch128, 1000 steps, lr2e-6, warmup100,
  linear decay to2e-7. Validation KL every10; permanent resumable checkpoints/HF exports every250.
- After trace validation, an isolated one-step canary must verify finite train/val losses, positive
  gradient/LR/token count, and every registered checkpoint object before the production fit starts from base.
- Automatic evals: 0.6B teacher, 1.7B base, and student250/500/750/1000, each on300 held-out questions/band
  ×32 samples. True pass@1..32, average accuracy, own-sample NLL, response length/format/truncation.
  Supervisor requires all18 summaries. No RL follow-up is armed.
- Traces/checkpoints/evals use distinct `qwen3-0p6b-base-{traces-topk128,distill-ckpts,distill-evals}-v1`
  prefixes under `s3://scale-ml/genai/rl-distill/`. W&B project `rl-distill/qwen3-0p6b-base-distill-v1`.
- Validation: shell syntax and Python heredoc compilation, real ScaleTrain launcher dry-run, 33 focused
  checks passed across the canary/supervisor and existing top-k launcher tests after fixing completion-marker ordering.
- State/logs: `.scale_train_supervisors/q3-0p6bbase-dist-1p7b-20261030/`; tmux `rl-q3-0p6bbase-dist-1p7b`.
  Full recipe and reproducible launch: `docs/QWEN3_0P6B_TO_1P7B_BASE.md`.

## 2026-10-29 — Add best-teacher OPD result beyond an x-axis break in the medium FLOPs figure

Updated `analysis/qwen3_flops_matched_opd_vs_rl.py` and `figures/qwen3_flops_matched_opd_vs_rl_medium.{png,json}`
with the requested plain-language title and DeepScaleR medium label, plus a separate high-compute panel for
4B RL @510 -> fresh 1.7B-base OPD. Refetched the run's per-metric W&B history and all 480 generation tables;
reused the existing teacher FLOP ledger and the same per-sample attention / linear FLOP accounting.
- Best observed OPD: **38.2917% at step 380**, **32.8880 EFLOP** total (29.9710 teacher + 2.9170 OPD).
- Exact step 200: **36.00%**, **31.4789 EFLOP** total; best within steps 1–200: **36.9167% at step 190**.
- Direct 1.7B RL best: **34.7292%**, so full-run OPD improves by **3.5625 percentage points**.
- The star explicitly denotes the extended-run best; the original six sweep dots retain their first-200-step
  selection window. The diamond marks exact step 200. The 4B teacher's 65.8125% is labeled separately.
- Added `--from-json` for rendering the saved ledger. Verified uninterrupted scalar coverage through step 480,
  checked scores against history, confirmed all original curves/sweep points are numerically unchanged,
  and visually inspected the broken-axis figure. Analysis only; no training jobs changed.

## 2026-10-29 03:25Z — Stop 14B hard RL and distill checkpoint160 into both students

User approved stopping the last RL run and starting 14B-hard OPD into fresh 1.7B and 4B base students.
Use **borrowing true / high priority**, matching the teacher RL allocation per the user's most recent
borrowing-policy instruction. Existing medium/hard student runs retain their borrowing-false settings.

- Teacher RL `job_dbgiu944553g0894fnvg`: best **50.2292% mean@16 @160**; latest recorded validation
  before cutover **48.4375% @220**, training around230. Selected fixed checkpoint160 HF export verified
  by S3 HEAD/size, including its 29.54 GB weight file. No previous hard-teacher OPD jobs or output prefixes.
- Added STOP guard, stopped exact RL supervisor/janitor sessions, and received ScaleTrain **Result: True**
  for cancellation. Audit: `.scale_train_supervisors/q3-opd-14b-hard-cutover-20261029/`.
- New specs: `q14bh-s160-to-q1p7b-base` (2 H100s) and `q14bh-s160-to-q4b-base` (4 H100s).
  Both use `RUN_TAG=pgk1-base-v1`, runtime `a4626fec`, cap500, lr2e-6 / warmup20 / constant,
  batch128 x1, validation/save10, rolling5, ES patience10/min_delta0.005. Reuse the validated 14B
  teacher TP2/offloaded-student layouts. Both real launcher dry-runs passed.
- Supervised retries retain borrowing true, priority high, code/recipe and checkpoint prefixes.
  Retained production jobs: **`job_dbhbp47e9i0g088itvn0`** (1.7B) and **`job_dbhbp47e9i0g07i30qvg`** (4B).
  Live configs verified exact teacher/student, cap, optimizer, early stopping, runtime commit and borrowing policy.
- Submission incident: the supervisor did not extract an ID from successful CLI submissions, then retried,
  producing six submissions per student. Stopped both supervisors and cancelled all ten extras with verified
  `Result: True`, retaining the original pair. Inventory/cancellation IDs are in the local cutover audit directory.
  Fixed the host supervisor to accept an unambiguous printed ID field when the title is unavailable and to
  persist `LAUNCH_UNCERTAIN` + STOP instead of resubmitting an unidentified successful launch. Added regression
  coverage; **51 focused tests passed**. Restore supervision by adopting the retained IDs, without new submission.
- Final verification at03:30Z: exactly the retained pair is IN_PROGRESS with Running pods, CODE_BOOTSTRAPPED
  and active adopted supervisors. All ten duplicate jobs are CANCELED and their pods are gone. The teacher RL
  pod is also gone; no Qwen RL jobs remain active. Both new students are initializing, with no traceback seen.

## 2026-10-28 22:58Z — Cut over remaining selected RL teachers to OPD v1

User requested stopping all remaining selected RL teachers except **14B hard**, and starting their missing
distillations with borrowing matching the teacher allocation. Both newly selected teachers use borrowing false.

- Stop 14B easy (`job_dbfreflegg5g07kc3o00`), 14B medium (`job_dbfreflegg5g08bj7ckg`), and 4B' hard
  (`job_dbfnko0cdkag08afngt0`). STOP guards and exact supervisor/janitor shutdown prevent relaunch.
  Preserve **14B hard** (`job_dbgiu944553g0894fnvg`) and all four existing OPD jobs.
- Selected verified permanent HF exports: 14B medium **@460, 77.1458%**; 4B' hard **@750, 31.3333%**.
  New specs: `q14bm-s460-to-q1p7b-base` (2 H100s), `q14bm-s460-to-q4b-base` (4),
  `q4bph-s750-to-q1p7b-base` (2). All high priority, borrowing false, no borrowing fallback.
- Same previously canary-validated 14B/student layouts and OPD v1 runtime `a4626fec`; fresh base students,
  `RUN_TAG=pgk1-base-v1`, cap500, lr2e-6/warmup20/constant, batch128 x1, validation/save10, rolling5,
  early stopping patience10/min_delta0.005. All three real launcher dry-runs passed.
- Supersede the generic 4B' hard completion follow-up with the explicit @750 run and guard the generic spec
  against duplicates. Remove the remaining active 4B' easy OPD borrowing-fallback registration; all active
  OPD runs now stay borrowing false on retries. Other watcher entries are preserved.
- ScaleTrain returned `Result: True` for all three cancellations at22:57Z and reports all three CANCELED.
  All three worker pods were verified absent by22:59Z.
- Production jobs submitted22:58Z:
  - 14B medium @460 -> 1.7B: **`job_dbh7rsl7pc1g08b980hg`**.
  - 14B medium @460 -> 4B: **`job_dbh7rshju7t008am9qr0`**.
  - 4B' hard @750 -> 1.7B: **`job_dbh7rshju7t007lude00`**.
  All three are IN_PROGRESS with Running pods and CODE_BOOTSTRAPPED. Live job configs verified the exact
  teacher paths, fresh students, runtime commit, cap500, optimizer/early-stopping settings, high priority and
  borrowing false. The existing 14B easy / 4B' easy / 4B' medium distillations continue without restart.
- The 4B' completion watcher is retired with every band marked supervised; the hard entry records its explicit
  step750 job, so no generic hard OPD launches later. Only 14B hard RL remains active in this experiment set.
  Final allocation: seven OPD Running pods (18 H100s, borrowing false) plus 14B hard RL (8 H100s, borrowing true).
- Local execution audit, verified cancellations and sanitized live configs:
  `.scale_train_supervisors/q3-opd-teacher-cutover-20261028/`.

## 2026-10-28 20:04–20:29Z — Three full OPD v1 runs launched, borrowing false

User's final scope: **three** new OPD v1 runs: 4B' medium -> 1.7B, 14B easy -> 1.7B, and 14B easy -> 4B.
4B' hard RL keeps training; its existing after-completion OPD gate remains. All new jobs must stay **borrowing false,
priority high**, including all retries; no borrowing fallback for these runs. Removed the old medium/hard 4B' fallback entries.

- Teachers pinned to verified permanent HF exports: 4B' medium @870 (62.0208 mean@16), 14B easy @300 (93.625).
- Added 14B teacher tags `q14b{e,m,h}` for both base student sizes. Teacher TP2, utilization0.32,
  student actor offload and teacher/rollout sleep; existing 30B TP2 memory layout adapted to the smaller dense teacher.
  Runtime code pinned `a4626fec`.
- **4B' medium -> 1.7B production:** `job_dbh5aid7pc1g07glc8jg`, spec `q4bpm-s870-to-q1p7b-base`,
  `RUN_TAG=pgk1-base-v1`, cap500, 2 H100s. Admitted immediately; pod running after image pull at20:07Z.
- **14B easy -> 1.7B one-step canary:** `job_dbh5aid7pc1g07glc8k0`, 2 H100s.
- **14B easy -> 4B one-step canary:** `job_dbh5aid7pc1g08b980bg`, 4 H100s.
  Canary specs `q14be-s300-to-{q1p7b,q4b}-base`, `RUN_TAG=pgk1-base-v1-canary`. Both completed successfully.
  1.7B: loss0.183170, grad_norm3.88616, mean response637.81 tokens; 4B: loss0.124488, grad_norm2.04248,
  mean response838.66 tokens. All checkpoint and HF objects verified; both worker pods Succeeded / RUN_DONE rc=0.
- **14B easy -> 1.7B production:** `job_dbh5ked7pc1g08b980cg`, submitted20:25Z, 2 H100s.
- **14B easy -> 4B production:** `job_dbh5m9pju7t008am9qdg`, submitted20:29Z, 4 H100s.
  Both use their respective `q14be-s300-to-<student>-base` spec with `RUN_TAG=pgk1-base-v1`, cap500.
  At20:29Z all three full jobs are IN_PROGRESS with Running pods. Verified live job configs: pinned teacher paths,
  correct base student, v1 lr/warmup, ES10/min_delta0.005, borrowing=false, priority=high. 8 H100s total.
- Persistent tmux `q3-opd-14b-easy-promotion` runs `scale_train/run_qwen3_14b_easy_opd_after_canary.py`.
  Per student, it verifies one-step completion, all checkpoint/HF object sizes, finite loss, nonzero gradients/tokens,
  and successful worker exit, then starts the full cap500 run with `RUN_TAG=pgk1-base-v1` and the same pinned teacher.
  State/log: `.scale_train_supervisors/q3-opd-14b-easy-promotion/{state.json,watcher.log}`. Both students are now
  registered as supervised; the promotion watcher completed. Never switches borrowing on.
- Full recipe unchanged: fresh base student, lr2e-6 / warmup20 / constant, batch128 x1, validation/save10,
  rolling5, ES patience10 / min_delta0.005, seed42, EKS / egp / train.enterprise_rlvr.
- Marked the generic 4B' medium follow-up superseded by the explicit step870 run, with a STOP guard on the old
  generic spec. Restarted the completion watcher with medium registered as supervised and hard still waiting.
- Validation: 25 focused tests passed, shell syntax and three real ScaleTrain launcher dry-runs passed;
  both source HF exports verified by HEAD/size. ScaleTrain confirms borrowing=false / priority=high on all three allocations.

## 2026-10-28 04:19Z — Automatic 4B'-RL -> 1.7B-base OPD v1 follow-up armed

User authorized all three 4B' teachers to be distilled after RL reaches max steps or early stopping.
Started tmux `q3-opd-4bp-followup`, running `scale_train/run_qwen3_4bp_opd_followup.py` every 60 seconds.
State/log: `.scale_train_supervisors/q3-opd-4bp-followup/{state.json,watcher.log}`; code pinned `bdc90176`.
All easy/medium/hard entries are `waiting_for_teacher`; no student GPU job submitted yet.

- Each band launches independently after its `qwen30b-<band>-p4b1000-es10/run_complete.json` validates
  against the model, seed, W&B ID, world size 4 and complete terminal checkpoint (step <=1000), and the
  artifact `best_hf` passes object-size verification with matching final/best-step metadata.
- Teachers are the selected 4B'-RL best exports, not the original 4B RL. Added distinct launcher tags
  `q4bpe`, `q4bpm`, `q4bph` (also support explicit `-s<STEP>` checkpoints).
- Students: fresh Qwen3-1.7B-Base @ea980cb0, matching teacher band, seed42. Specs
  `q4bp{e,m,h}-to-q1p7b-base`, `RUN_TAG=pgk1-base-v1`; separate S3/W&B namespaces.
- Recipe: PG-k1 v1, lr2e-6 / 20 warmup / constant, batch128 x1, cap500, validation and permanent
  checkpoints every10, rolling every5; early stopping patience10 / min_delta0.005.
- EKS, team egp, product train.enterprise_rlvr, high priority, 2 H100s per student, borrowing false.
  Registered all three in the borrowing fallback watcher (same pinned code/config; >60 minutes queued
  switches to true) and restarted that watcher. It now requires `Result: True` before replacement.
- Persistent launch-intent state, an exclusive watcher lock, existing-supervisor detection and STOP guards
  prevent duplicate submissions or resuming explicitly stopped students.
- Validation: 13 focused CPU tests passed (teacher paths, v1 config, completion gating, duplicate/STOP
  handling, verified-cancel fallback), shell syntax checks, real ScaleTrain launcher dry-run passed.

## 2026-10-27 19:15Z — Full run inventory and final Gemma pre-distillation eval report

Read ScaleTrain's complete 2604-job inventory, current EKS pods, live supervisor logs and W&B per-metric histories.
Seven current runs have allocations, no current experiment is queued: 38 H100s (22 borrowing false, 16 true), all high priority.
- 14B easy: admitted 18:50Z, first training step at 19:14Z, borrowing true, 8 GPUs.
- 14B hard: admitted 19:04Z, initializing vLLM/CUDA graphs at snapshot, borrowing true, 8 GPUs. W&B's old `crashed`
  status predates this startup; current pod logs show initialization, no new traceback.
- 14B medium: step ~247, best 72.19 @240 (8B RL best 68.3; 4B 65.8), borrowing false, 8 GPUs.
- 4B' RL easy/medium/hard: steps ~656/561/489; recorded W&B best 88.54 @640 / 59.02 @540 / 28.21 @390.
  Each uses 4 GPUs, borrowing false. Plain 4B RL best is 89.1 / 65.8 / 41.2.
- Medium OPD v1 continuation: step ~439/560; new best 38.29 @380, up 0.31 from 37.98 @360. Latest recorded
  validation 37.44 @430; 5/10 early-stopping misses. 2 GPUs, borrowing false. All OPD v2 remains stopped.
- The full inventory also exposes legacy GKE records outside the current experiment set: July-29 E2B NeMo-RL repro
  `job_d9l4hgurkvuh0qheo3rg` is PENDING; July-25 GRPO jobs `job_d9i8101q1fpbsmkj2650`, `job_d9i7uhhq1fpbsmkj264g`,
  `job_d9i7s7s89ikadt8gnp20`, `job_d9i7prpq1fpbsmkj2640` are UNKNOWN. All report borrowing false / a3.megagpu.8g.
  Their live GKE resource status is unverified; no action taken on these records.

Gemma evals: all 9 reference/final-student band evaluations completed 16:15Z, none running or queued. Aggregated
own-sample NLL from all 86,400 root trace rows (DP duplicates excluded), verified 9600 responses per model/band,
and matched sampling settings plus per-band validation SHA256 across models. Final report, curves and JSON:
`figures/gemma4_12b_base_to_e4b_step1000_eval_20261027.{md,png,json}`; canonical summary in GEMMA4_RESULTS §4.6.
The E4B' student does not match the 12B teacher's accuracy; entropy/NLL increase above both base references.
Val KL 0.13568 -> 0.09873. E4B' RL is still gated on user inspection; no new runs launched for this status request.

Recommended next work: finish current run selection; OPD each 4B'-RL best into 1.7B base to finish the capacity/
pre-training ablation; then 14B-RL -> 4B/1.7B v1 grid and best-checkpoint math-suite evals. Diagnose the unsuccessful
12B-base -> E4B-base transfer before using E4B' RL as a clean pre-training control. Retire legacy GKE records separately.

## 2026-10-27 — All OPD v2 runs stopped at user request

At 17:25Z, disabled the remaining hard-band v2 supervisor and janitor, then cancelled
`job_dbfpia0cdkag08afnhjg` (4B hard @560 -> 1.7B base, `pgk1-base-lr1e6w50`, 2 H100s, borrowing true).
ScaleTrain returned `Result: True` and the worker pod disappeared. Easy/medium v2 had already completed;
all four 8B-teacher v2 jobs were verified CANCELED. All seven v2 supervisor directories have STOP markers.
No OPD v2 job remains active; the medium OPD v1 continuation supervisor remains active.

## 2026-10-27 — OPD v1 medium continuation SUBMITTED, student step 360 -> cap 560

User approved the audit's main recommendation. Same 4B medium RL @510 teacher, 1.7B student, PG-k1 v1 recipe
(lr 2e-6, 20 warmup, constant), batch 128 x1, validation/permanent checkpoint every 10, rolling every 5.
- Submitted 16:22:53Z: `job_dbgcvn860acg08d56e6g`; 2 H100s, EKS, priority high, **borrowing false**.
  Same `RUN_TAG=pgk1-base-v1`, S3 prefixes and W&B id. Supervisor state:
  `.scale_train_supervisors/q3-opd-q4bm-s510-to-q1p7b-base-pgk1-base-v1-to560/`; code pinned `c2241151`.
- Exact resume from step 360 (model + Adam + RNG/scheduler + data cursor). Early stopping retained at patience 10 /
  min_delta 0.005, with `EARLY_STOPPING_RESET_PATIENCE_AT_STEP=360`. Added forwarding of the existing trainer knob
  through the OPD supervisor and launcher; future preemption resumes past 360 retain their miss counts.
- Archived and size-verified old best_hf (step 260) + completion/outcome receipts: 10 S3 objects under
  `qwen3-opd-full-checkpoints/q4bm-s510-to-q1p7b-base-pgk1-base-v1/archive_extension_step360_20261027/`.
  Removed only the three old completion/outcome markers after verifying their copies; checkpoint 360 preserved.
- Added this run to the borrowing fallback watcher and restarted the watcher: if queued >60 minutes, switch to
  borrowing true with the same cap, reset step and pinned code. Standard supervised relaunch on preemption/failure.
- Validation: `bash -n`; isolated launcher/supervisor argument checks; replay of actual saved ES state at 360 and 370;
  6 existing resume/history tests passed; ScaleTrain's actual build manifest model validated.
- At 16:18Z, ScaleTrain configs confirm: 14B medium (8 GPUs) and 4B' RL easy/medium/hard (4 each) borrowing false;
  hard OPD v2 (2) borrowing true; 14B easy/hard (8 each) QUEUED on borrowing true. All priority high.
- Gemma E4B' step-1000 eval finished 16:15:32Z, all nine reference/student metrics + ALL_DONE on S3. Student
  mean@32 easy/medium/hard = 27.52 / 7.76 / 3.72; pass@32 = 92.67 / 69.33 / 51.33. No E4B' RL launched.
  Details and exact continuation command: [audit](docs/QWEN3_OPD_V1_CONTINUATION_AUDIT.md).

## 2026-10-27 — OPD v1 continuation audit after Claude session handoff

Question: which v1 runs stopped before plateauing? Re-fetched 18 from-base/control W&B histories with per-metric
`history()` (includes resumed segments), checked S3 completion/outcome receipts for the 3 main 4B-teacher runs and the
6 intermediate-teacher sweep runs, and verified all 15 files of the medium step-360 resume checkpoint by S3 HEAD/size.
- **Recommend continuing 4B medium @510 -> 1.7B base, student 360 -> ~510-560.** Actual best 37.98 at the final step;
  last 100-step mean 36.92 vs preceding 36.24 (10-step cadence). The run early-stopped because the gain over accepted
  best 37.48 @260 was exactly +0.50, while the implementation requires strictly greater than `min_delta=0.005`.
- Easy: actual best 74.19 @430, stop 440; window means 73.40 -> 73.39, leave stopped. Hard: best 19.54 @280, stop 350;
  late trend flat/down, leave stopped. Intermediate teacher steps 50/100/250 are secondary continuation candidates
  for the compute sweep. Same-size controls have little headroom. 8B remains excluded by the user's switch to 14B.
- Medium `best_hf` still points to accepted-best step 260, not actual-best step 360. A continuation needs completion
  receipt handling and an explicit stopping-state reset (the OPD wrapper does not yet forward the trainer's reset knob).
- Report: [docs/QWEN3_OPD_V1_CONTINUATION_AUDIT.md](docs/QWEN3_OPD_V1_CONTINUATION_AUDIT.md); raw histories and plot:
  `figures/qwen3_opd_v1_plateau_audit_20261027.{json,png}`. **Analysis only; no new runs launched or S3 artifacts changed.**
- Handoff status around 16:00Z: 14B medium / three 4B' RL / v2 hard OPD / E4B' eval pods Running; 14B easy/hard still
  queued. E4B' step-1000 easy and medium evals complete (mean@32 27.52 / 7.76; pass@32 92.67 / 69.33); hard in progress.
  The user gate before E4B' RL remains in force.

## 2026-10-25 — Pre-training vs RL ablation for the 4B -> 1.7B distillation gain (LAUNCHED stage 1)

Question: 4B-RL -> 1.7B-base OPD beats 1.7B RL (+1.3 / +2.6 / +5.4 easy / medium / hard). Is that from the 4B's better
pre-training behavior (P) or its larger capacity / better RL optimization (C)? 2x2 over teacher {P source} x {capacity}, every
teacher RL-trained on the band then on-policy distilled into the 1.7B base; baseline = direct 1.7B RL:
- (P 1.7B, C 1.7B) control: 1.7B RL -> 1.7B base (same-size self-distillation)
- (P 4B,   C 4B)   main result: 4B RL -> 1.7B base
- (P 1.7B, C 4B)   Exp 1: 4B' = 4B base on-policy distilled FROM the 1.7B base, then RL, then -> 1.7B base
- (P 4B,   C 1.7B) Exp 2: 1.7B' = 1.7B base on-policy distilled FROM the 4B base, then RL, then -> 1.7B base
All distillation = on-policy (PG-k1, user decision 10-25). Budgets: pre-distill 250 steps fixed (k1 closes 95% by step 37-111 in
every finished OPD run), per band; ablation RL cap 1000 with patience 10 evals + 1-pt tolerance (replay: never stops any of the 9
main RL curves before its best; patience 5 cut 8B med/hard 3.6-3.9 pts early); final OPD cap 500 with "+0.5 in 100 steps" ES.
**Stage 1 launched 2026-10-25 ~17:45Z** (launcher 2245bdd2: base teachers qb1p7b*/qb4b* from pinned Hub revisions, 1.7B RL
teachers q1p7b*), borrowing false, priority high:
- pre-distill (RUN_TAG pgk1-pre-v1, 250 steps, val + HF export every 10, no ES): qb1p7b{e,m,h}-to-q4b-base (4 GPUs) and
  qb4b{e,m,h}-to-q1p7b-base (2 GPUs).
- control (RUN_TAG pgk1-base-v1, cap 500, val every 10, ES patience 10 / min_delta 0.005): q1p7be-s470 / q1p7bm-s680 /
  q1p7bh-s910 -to-q1p7b-base (teacher = 1.7B RL best step).
**USER GATE: after pre-distillation, STOP and let the user inspect** (val by step vs the source base, k1, entropy, length) and pick
the checkpoint per band/direction; only then launch the ablation RL (needs an S3-init option in the Qwen RL launcher) and the
final OPD stage.
- ~18:30Z (user request: 2/3 of the queued borrowing-false jobs -> borrowing true, auto-resume on preemption): queued jobs cancelled by
  ID and relaunched by fresh supervisors (SUP_TAG -borrow, ALLOW_BORROWING=true; PREEMPTED -> immediate relaunch from the newest
  S3 checkpoint, MAX_RELAUNCHES=200): qb1p7b{e,m,h}-to-q4b-base (job_dbf49p8cdkag08afncug / job_dbf49pdegg5g07kc3kfg /
  job_dbf49p8cdkag08afncv0) and controls q1p7bm-s680 / q1p7bh-s910 (job_dbf49qocdkag08afncvg / job_dbf4a1ocdkag08afnd00) -- all
  IN_PROGRESS within minutes. qb4b{e,m,h}-to-q1p7b-base stay queued on borrowing false.
- 2026-10-26: **on-policy pre-distillation abandoned** (user): reverse KL to a high-entropy base teacher collapses the student's entropy
  (own-sample NLL/token ~0.9 -> ~0.5 in both directions within 50 steps, k1 plateau 0.05-0.07, best@16 well below the source base; on
  medium/hard 4B' and 1.7B' converge to the SAME mid-level accuracy ~14 / ~5.5) -> not a copy of the source base. Report:
  figures/qwen3_predistill_inspection.{md,png} (584619d2). The 2 unfinished runs were cancelled by ID; supervisors stopped.
- 2026-10-26: **off-policy forward-KL pre-distillation instead** (user): ONE run per direction over the union of the easy + medium + hard
  train splits (9000 q x 8 teacher traces = 72k, top-128, temp 1, 8192 tok; val 900 q x 1), batch 128, lr 2e-6 -> 2e-7 (100 warmup),
  1000 steps (= 1.78 epochs; the per-band runs were 3000 x 16 = 2.7 epochs), val KL on 300 teacher val generations every 10, permanent
  checkpoint + HF export every 250. Evals (stage 3): steps 0 (= student base) / 250 / 500 / 750 / 1000 on each band's 300-q val at n=32,
  pass@k for all k <= 32 + own-sample NLL (entropy estimate). Specs q1p7b-base-all -> q4b (4B') and q4b-base-all -> q1p7b (1.7B')
  (eb8b4e12); one 8-GPU borrowing job each (traces -> distill -> evals in one job, every stage resumable), supervisors
  rl-q3-1p7bbase-dist-4b / rl-q3-4bbase-dist-1p7b. USER GATE unchanged: report vs the teacher base, the user picks checkpoints.
- 2026-10-26: reference = the earlier 4B base -> 30B base top-128 forward-KL students (report figures/qwen3_distill_vs_teacher.md,
  34c2abd3): pass@1..32 converge to the teacher's (pass@32 90.3 vs 92.7 medium, 73.7 vs 72.0 hard @1000), fwd KL 0.062 -> 0.039 /
  0.098 -> 0.032, BUT own-sample entropy stays at the 30B base's (0.43-0.46 vs teacher 0.96-0.97). Cause: the loss is the top-128 sum
  only, minimized by the renormalized teacher head with ZERO tail mass (student top-128 mass 0.986 vs teacher 0.970); 46% of the 4B
  base's own-sample NLL (0.52 of 1.12 nats/tok) comes from the 5.3% of sampled tokens outside its top-128. Known bias (Sparse Logit
  Sampling, ACL'25 "ghost token"; TA-OPD; TAD). Fix (user): tail bucket p_tail log(p_tail/q_tail) (b9f594c7, TOPK_KL_TAIL_BUCKET,
  default on for the *-all specs). Jobs moved 2 GPUs -> 4 GPUs (user), then restarted on the tail-bucket code during stage 1 (trace
  shards resume from S3): supervisors *-20261026-dp4b, 4 GPUs, borrowing false.
- 2026-10-26 ~14:00Z: **forward-KL (tail-bucket) pre-distillations DONE** (traces 9000 q x 8, 1000 steps, evals n=32 on each band;
  figures/qwen3_distill_vs_teacher.md section B). Tail bucket worked: student mass on the teacher top-128 stays at / just below the
  teacher's (0.961 vs 0.964; 0.952 vs 0.957), unlike the 30B runs without it (0.986 vs 0.970).
  * 4B' (1.7B base -> 4B base): MATCHES the 1.7B-base teacher in pass@1..32 AND entropy on all bands (e.g. @750 easy 29.4 / pass@32 92.3
    / NLL 0.986 vs teacher 31.2 / 92.7 / 0.953; medium 8.7 / 63.7 / 1.033 vs 9.3 / 67.3 / 0.988; hard 3.9 / 44.7 / 1.049 vs 3.7 / 44.0
    / 1.012); fwd KL (incl. tail) 0.079 -> 0.048. Closest overall: step 750 (500 similar).
  * 1.7B' (4B base -> 1.7B base): copies the style (entropy / length) but NOT the ability -- accuracy stays at (slightly below) the
    1.7B base on every band (medium mean@32 8.7 vs base 9.3 vs teacher 20.6; hard pass@32 39.7 vs 44.0 vs 70.3); fwd KL only
    0.088 -> 0.073. Exp 2 therefore cannot separate pre-training from capacity (1.7B' ~ the 1.7B base). GATE: user picks checkpoints.
- 2026-10-26: user picked **4B' step 1000** (final checkpoint, lowest KL). **Exp 1 RL launched** on easy / medium / hard: init =
  s3://.../qwen3-4b-base-distill-ckpts-v1/q1p7b-base-all-to-q4b-bs128-s1000-lr2e-6/global_step_1000/huggingface (INIT_MODEL_S3_URI,
  e9f1158d), the 4B RL recipe (GRPO n=16, bsz 64 / mini 32, lr 1e-6), cap 1000 steps, early stopping patience 10 evals (100 steps) +
  1-pt tolerance, RUN_TAG p4b1000-es10 (own S3 prefixes / W&B ids q3-4b-<band>-p4b1000-es10-s42-v1), 4 GPUs, borrowing false, priority
  high; supervisors rl-q3-4b-rl-{easy,med,hard} (state *-p4b). Next: distill each 4B'-RL best into the 1.7B base (OPD, cap 500,
  +0.5/100-step ES) vs 1.7B RL. Exp 2 (1.7B') on hold pending the user's call.
- 2026-10-26: **8B RL ~= 4B RL after RL** (bases 57.0 / 27.6 / 12.6 vs 44.5 / 21.0 / 8.6, RL bests 91.3 / 68.3 / 40.8 vs 89.1 / 65.8 /
  41.2). No infra fault (trainer-vLLM log-ppl gap ~0.001). All runs collapse entropy to ~0.13-0.20 by step 50-150, then let it grow
  (no KL / entropy term, clip-higher 0.28); 8B hard is the outlier: entropy jumped 0.20 -> 0.48 at ~step 160-180 (training reward
  stalled ~60 steps, val 36.9 -> 33.9, per-seq ppl spikes up to 4.5k), recovered, then ran away 0.55 -> 0.93 at 340-400 with falling
  training accuracy. 8B easy fully stable; 8B medium no spike but overfits after ~450 (train acc up, val down). **8B hard RERUN**
  (user): same recipe + seed, RUN_TAG rerun-es10 (patience 10, 1-pt tolerance, cap 500), borrowing true, supervisor
  rl-q3-8b-rl-hard (state *-rerun). Recipe ablations (lr 5e-7 / symmetric clip) proposed, not launched.
- 2026-10-26: **OPD recipe v2 batch PREPARED, not launched** (user): from-base PG-k1 with a CONSTANT lr 1e-6 after a 50-step warmup
  (v1 2e-6 / 20 overshot in the first ~50 steps), 400 steps, no ES, val + ckpt every 10, borrowing true, priority high, RUN_TAG
  pgk1-base-lr1e6w50. 10 specs after the user trimmed to the 1.7B/4B/8B ladder (30B dropped; 8B hard teacher waits for its RL
  rerun): 4B -> 1.7B {e,m,h}; 8B -> 1.7B / 4B {e,m}; [30B dropped:]
  1.7B / 4B {m,h} (from-base counterpart of the two-stage 30B runs); 1.7B RL -> 1.7B control {e,m,h}. 36 GPUs (1.7B students 2,
  4B students 4; 28 GPUs after the trim). Start with `bash scale_train/launch_qwen3_opd_recipe_v2_batch.sh --launch` (no flag = dry run).
- 2026-10-26: **OPD recipe v2 LAUNCHED** (user): the 7 ladder runs only (same-size controls dropped): 4B -> 1.7B {e,m,h}, 8B -> 1.7B
  {e,m}, 8B -> 4B {e,m}; lr 1e-6 constant after 50 warmup, cap 400, early stopping = no +0.5 gain in 100 steps (patience 10,
  min_delta 0.005, val every 10), rolling ckpt every 5 + permanent (HF export) every 10, borrowing true, priority high,
  MAX_RELAUNCHES=200 (preemption -> relaunch from the newest S3 checkpoint). 8186d486. NOTE: with min_delta the rule's "best"
  lags the true max -> re-publish best_hf at the best saved checkpoint after the runs finish.
- 2026-10-26 ~20:20Z: **8B -> 14B switch** (user): stopped + cancelled (by ID) every Qwen3-8B run: the 8B hard RL rerun
  (job_dbfotj0cdkag08afnh9g, step ~2) and the four 8B-teacher OPD v2 runs (q8be/q8bm -> q1p7b-base / q4b-base; <= step 25). The
  4B-teacher OPD v2 runs and the 4B' RL runs continue. The 8B results above stay as recorded; new scale point = Qwen3-14B-Base.
- 2026-10-26: **Qwen3-14B-Base RL LAUNCHED** on easy / medium / hard: the same RL recipe (GRPO n=16, bsz 64 / mini 32, lr 1e-6,
  clip 0.2/0.28), cap 1000, early stopping patience 10 evals + 1-pt tolerance, RUN_TAG es10 (W&B q3-14b-<band>-es10-s42-v1; S3
  qwen3-14b-base-rl[-full-checkpoints]). Layout: 8 GPUs (whole p5 node), FSDP2 DP8 no offload (~30 GiB/GPU training state = the 8B
  on-4-GPU profile), vLLM 4 x TP2 with 16 GiB KV/GPU, 4 GiB sync buckets (0573540a). 8 vs 4 GPUs: at 4 GPUs the resident training state
  is ~59 GiB/GPU, so rollout would need phase offload + TP>=2 with a small KV cache and the update would run near the 80 GiB limit;
  8 GPUs costs about the same GPU-hours per step (~2x the GPUs at ~half the step time) with proven memory headroom. Medium on
  borrowing false (rl-q3-14b-rl-med), easy + hard on borrowing true (rl-q3-14b-rl-{easy,hard}); MAX_RELAUNCHES 200, 1-h failure backoff.
- 2026-10-27: **Gemma 4 E4B' pre-distillation LAUNCHED** (user): removes the RL confound in the medium E4B / 12B case (distillation
  beat RL there). Untrained Gemma 4 12B PT base (google/gemma-4-12B @023679ed) -> E4B base (@411aa17b), off-policy top-128 forward KL
  with the FIXED tail bucket (logsumexp over the head's complement, 7a3e1e56). Traces: spec 12b-base-all = union of the 26B-PT easy +
  medium + hard train splits (9000 q x 8 samples, 900 val q x 1), 12-shot Gemma prompt, temp 1, 8192 tokens, 4 TP-1 engines ->
  s3://.../gemma4-12b-base-traces-topk128-v1/12b-base-all. Distill (after the traces): batch 128, lr 2e-6 (100 warmup, linear ->
  2e-7), 1000 steps (~1.8 epochs), val KL every 10, permanent ckpt + HF export every 250 -> s3://.../gemma4-12b-base-distill-ckpts-v1/
  12b-base-all-to-e4b-bs128-s1000-lr2e-6. Both jobs 4 GPUs, borrowing false, priority high: supervisor rl-g4-12bbase-trace
  (job_dbg012degg5g08bj7dg0), then rl-g4-12bbase-dist-e4b, started by a detached follow-up watcher when COMPLETE.json lands. Scripts:
  scale_train/gemma4/{run,launch,start}_gemma4_base_all_distill*.sh (e84da0e5). GATE: user inspects the distillation results before
  any E4B' RL. Also fixed: the cleanup merge dropped `interactive_configs:` from st_config/build_manifest.yaml, so every real
  ScaleTrain launch failed validation (launch_st_job --dry-run does not run it); restored in 902eb080; no live run relaunched meanwhile.
- 2026-10-27: **OPD recipe standardized on v1** (user): lr 2e-6, 20-step linear warmup, constant (the OPD_LR / OPD_LR_WARMUP_STEPS
  defaults). The v2 ablation (1e-6 / 50) was slower at every matched step and never beat v1 (4B -> 1.7B best val: easy 73.9 vs 74.2,
  medium 36.1 vs 38.0, hard 18.4 vs 19.5 with v2 hard still running). Docs (README, RECIPES, QWEN3_RESULTS §5.5) and the v2 batch
  launcher header updated; v1 bests landed at steps 280-430, so new standard runs should get >= 400 steps.
- 2026-10-25 grid results: 8B medium @480 -> 1.7B base DONE 19:44Z best 33.5 @230 (4B-teacher student 37.3, 1.7B RL 34.7); 8B medium
  @480 -> 4B base DONE 20:39Z best 61.1 @245 (4B RL medium 65.8) -> on medium the 8B teacher is a worse teacher than the 4B for
  1.7B and distillation from base trails RL for the 4B student (like easy, -0.8). Controls (same-size 1.7B RL -> 1.7B base) reach
  their teacher's val within ~60-130 steps with k1 ~0.001-0.004.
  Controls early-stopped (no +0.5 in 100 steps): easy 1.7B RL @470 -> 1.7B base best 72.5 @130 (stop 230; teacher 72.6), hard @910
  best 13.7 @80 (stop 180; teacher 14.1) -> same-size distillation reproduces the RL teacher, no gain beyond it.
  Medium control @680 best 34.5 @90 (stop 190; teacher 34.7). 4B -> 1.7B extensions early-stopped: easy best 74.0 @340 (stop 440;
  was 73.9 @245), medium 37.5 @260 (stop 360; was 37.3 @210; two-stage 38.2) -> the step-250 slope was a tail, +0.1-0.2 only.
  Hard extension: no new best on the step-10 evals (19.1 @250; stop 350; best on any eval stays 19.5 @215) -> 250 steps was enough.
  8B medium RL 500 -> 800 continuation EARLY-STOPPED @610 with no new best (68.3 @480 stands) -> saturated; its two OPD students
  already used the final best teacher (step 480).
  8B hard @310 -> 1.7B base DONE 04:51Z: best 15.3 @225 (4B hard teacher's student 19.5; 1.7B RL hard 14.1) -> the 8B teacher
  is again the WORSE teacher for 1.7B (as on medium: 33.5 vs 37.3). 8B hard -> 4B base at step 210: 34.5 (4B RL hard 41.2).
  8B hard @310 -> 4B base DONE 07:10Z: best 34.5 @215 (4B RL hard 41.2). **Dense-ladder grid COMPLETE** (best val mean@16;
  RL diagonal / OPD-from-base below it):
  | band | RL 1.7B | RL 4B | RL 8B | 4B->1.7B | 8B->1.7B | 8B->4B |
  |---|---|---|---|---|---|---|
  | easy | 72.6 | 89.1 | 91.3 | 74.0 | 73.2 | 88.3 |
  | medium | 34.7 | 65.8 | 68.3 | 37.5 | 33.5 | 61.1 |
  | hard | 14.1 | 41.2 | 40.8 | 19.5 | 15.3 | 34.5 |
  4B -> 1.7B beats 1.7B RL everywhere (+1.4 / +2.8 / +5.4); 8B -> 1.7B ~ RL (+0.6 / -1.2 / +1.2); 8B -> 4B below 4B RL (-0.8 /
  -4.7 / -6.7). The bigger (8B) teacher is the worse teacher for both students.

## 2026-10-23 — FLOP-matched sweep: on-policy distillation from intermediate 4B medium RL checkpoints into the 1.7B BASE LAUNCHED

Goal (10-22 meeting): FLOP-vs-performance curves for distillation vs RL at 1.7B on medium. Direct-RL curve = the existing 1.7B medium
RL run; distillation points = 4B medium RL checkpoint at step k (teacher) -> on-policy distillation into the untrained 1.7B base, with
x = 4B RL FLOPs to step k + distillation FLOPs (essential FLOPs: no checkpoint recompute, padding, old-log-prob recompute, LM head on
prompts, validation; see the FLOP notes in the 10-23 discussion).
- Teachers: qwen3-4b-base-rl-full-checkpoints/qwen30b-medium-es5/global_step_{20,50,100,150}/actor/huggingface (val 30.5 / 43.2 / 51.2 / ~57).
- Student: Qwen3-1.7B-Base @ea980cb0 (no off-policy init). Same PG-k1 recipe as the 10-20 batch (128 x 1, one update / step, lr 2e-6,
  20 warmup, advantage clip [-5, 5], IcePop [0.5, 2]); 250 steps, NO early stopping, validation every 5 steps, permanent checkpoint
  (model + Adam + HF) every 10, rolling every 5; 2 GPUs; borrowing false, priority high. Code = HEAD (includes the distillation
  global_batch_info fix 07e9460f, unlike the pinned pgk1-v1 batch).
- SPEC=q4bm-s<STEP>-to-q1p7b-base, RUN_TAG=pgk1-base-v1 (launcher f1112b4d). Jobs: s20 job_dbdpc08cdkag08afn8f0, s50
  job_dbdpc08cdkag08afn8eg, s100 job_dbdpc08cdkag07kobajg, s150 job_dbdpc0degg5g08bj72bg; W&B q3-opd-<SPEC>-pgk1-base-v1-s42.
- Teacher steps 200 and 250 (checkpoints verified on S3) start automatically once 2 of the first 4 runs complete:
  `scale_train/run_qwen3_opd_sweep_followup.sh` in tmux `q3-opd-sweep-followup` (b3f3f7b8), same settings.
- 20:59Z (student steps 119/114/89/69): val ~18 / ~24 / ~28 / ~32 for teacher steps 20 / 50 / 100 / 150; k1 0.125/0.146/0.151/0.197 at
  step 1 -> 0.057/0.059/0.070/0.079; no divergence. Stronger teacher checkpoint -> stronger student.
- 2026-10-23 ~20:16Z -> 2026-10-24 ~07:00Z: ScaleTrain / k8s API outage (status polls `status_unavailable`, every pod-log stream
  ended 22:28Z with `http2: server sent GOAWAY`, kubectl hung). Jobs kept training; progress was tracked from S3 checkpoint pointers
  (rolling + permanent). The follow-up trigger was made to accept the S3 `run_complete.json` receipt (17ac6582) and launched teacher
  steps 200 / 250 at 01:24Z (jobs job_dbe10etegg5g08bj73h0 / job_dbe10eocdkag07kobbag, submitted 01:56Z; code tarball verified).
- Completed (supervisor-verified receipts, attempt 1): 4B easy RL, 1.7B easy RL (600 steps each), OPD teacher steps 20, 50, 100.
  Teacher-200 / 250 students run ~10-14 steps/h (long responses + validation every 5 steps).
- Best val (W&B) vs teacher step: s20 18.7@50, s50 25.5@225, s100 30.2@210, s150 34.0@180, s200 34.9@175 / s250 35.9@180 (both
  still running at ~180); 1.7B direct RL 33.8@520; two-stage (off-policy 1000 + OPD from the 4B @510 teacher) 38.2@120.
- 2026-10-24: anchor run with the best teacher, 4B medium RL @510 -> 1.7B base, same settings (job_dbecqqocdkag08afna50), to test
  whether the off-policy stage adds anything beyond speed at a fixed teacher.
  DONE 2026-10-25 06:57Z (250 steps): best **37.3 @210** (34.9 by step 120; final 36.3; flat ~35.5-37 over 180-250) vs two-stage
  38.2 @120 and 1.7B RL 34.7 @680 -> the off-policy stage is worth ~1 pt at this teacher (and ~2x faster in OPD steps).
- 2026-10-24: same OPD-from-base recipe with the best 4B RL teacher of the other bands: easy (4B easy RL @500, val 89.1;
  job_dbed39gcdkag08afna5g) and hard (4B hard RL @560, val 41.2; job_dbed39legg5g08bj74p0); launcher tag q4be added (5cfea86f).
  Compare against the two-stage (off-policy + OPD) students and direct 1.7B RL per band.
- TODO: best_hf of the finished OPD runs is the final step (no early stopping); re-publish the best-val step from W&B (the pod
  logs miss 22:28Z-07:00Z) before any math suite.
- 2026-10-24: FLOP ledger + plot (`analysis/qwen3_flops_matched_opd_vs_rl.py`, `figures/qwen3_flops_matched_opd_vs_rl_medium.{png,json}`).
  Accounting: essential FLOPs incl. attention scores (2*L*n_q*d_h*S^2 per forward); RL trains only mixed-correctness groups (all-0 /
  all-1 groups still pay generation); per-sample lengths from the per-step 100-trace W&B tables, rescaled to the logged batch means.
  Distill point: x = 4B RL to step k + OPD to its peak step, y = peak val in OPD steps 1-200; faint line = the whole OPD val
  curve offset by the teacher FLOPs (4B@510 dropped from the plot). Attention is only 5-12% of FLOPs (~1-2k-token
  responses); the zero-advantage exclusion cuts RL by 20% (1.7B: 9.4 -> 7.5 EFLOP over 600 steps).
  | 4B teacher step | 20 | 50 | 100 | 150 | 200 | 250 |
  |---|---|---|---|---|---|---|
  | EFLOP (teacher + OPD to peak) | 0.7+0.16 | 1.7+0.41 | 3.5+0.58 | 5.8+1.16 | 8.8+1.35 | 11.8+1.38 |
  | peak val (OPD step) | 18.7 (50) | 25.1 (120) | 30.0 (135) | 34.0 (180) | 34.9 (175) | 35.9 (180) |
  | 1.7B RL running best at same EFLOP | 20.2 | 26.8 | 30.9 | 33.8 | 33.8 | 33.8 |
  2026-10-25 01Z refresh (1.7B RL continuation at step 720 = 9.2 EFLOP): RL new best 34.7 @680 (8.6 EFLOP); 4B@200 (34.9, 10.1
  EFLOP) and 4B@250 (35.9, 13.2 EFLOP) are now past the end of the RL curve -- compare again when the run reaches 1000.
  2026-10-25 03:23Z: 1.7B medium continuation EARLY-STOPPED @760 (5 misses vs best **34.7 @680**, +0.9 over the first run; best_hf =
  step 680; first-run step-520 copy in archive_first_run/). Final RL curve = 9.8 EFLOP, plateau drawn dashed past it. Final matched
  comparison: RL leads by 0.9-1.7 below ~6 EFLOP, tie at 4B@150 (34.0 vs 33.8), OPD +0.2 (4B@200) / +1.2 (4B@250) over the RL plateau.
  1.7B RL best 33.8 @520 = 6.3 EFLOP. Below ~6 EFLOP direct RL is ahead; above it, teacher+OPD passes the RL plateau (+0.2 to +2.1).
- 2026-10-24 20:30Z: 1.7B medium RL **continued 600 -> 1000** (user request): it stopped on the 600-step cap, not early stopping
  (2 misses carried; val slope still ~+1 pt/100 steps over 300-600, 75% mixed groups), so the plot's flat RL line past 6.3 EFLOP was an
  extrapolation. Exact resume from global_step_600 (Adam + data cursor + ES state), same S3 prefixes / W&B id; first-run markers +
  a copy of best_hf (step 520, used by the math suite) in `<ckpt>/archive_first_run/{run_complete.json,run_outcome.json,
  best_hf_REMOTE_COMPLETE.json,best_hf_step520/}`. `QWEN_SIZE=1.7b BAND=medium TOTAL_TRAINING_STEPS=1000 SUP_TAG=-to1000
  ALLOW_BORROWING=false MAX_RELAUNCHES=200 FAILURE_BACKOFF_SECONDS=3600 MAX_FAILURE_BACKOFF_SECONDS=3600 bash
  start_qwen3_30b_a3b_medium_rl_supervisor.sh`; job_dbehaltegg5g08bj74tg (priority high, 2 GPUs); state
  `.scale_train_supervisors/q3-1p7b-rl-med-20261024-to1000`. Re-run the FLOP script when it finishes.
- 2026-10-24 ~21:00Z: plateau audit of the 9 Qwen RL runs (1.7B/4B/8B x easy/medium/hard). Plateaued / declining: 1.7B easy, 4B easy,
  4B medium (ES @590), 4B hard (peak 41.2 @560, then 36.4/38.7/36.2), 8B easy. Stopped while improving: 8B medium (ES @330, best 64.7
  @270) and 8B hard (ES @220, best 36.9 @170, 89% mixed groups) -- 8B led 4B at every common step but ended below 4B's final best
  (65.8 / 41.2) because a 5-eval dip inside the 1-pt tolerance tripped patience 5. 1.7B hard: slow climb (+0.5-0.8 pt/100 steps).
  Continued (user request; borrowing false, priority high, exact resume, same S3 prefixes / W&B ids; first-run markers + best_hf copy in
  `<ckpt>/archive_first_run/`): 8B medium 330 -> 500 (job_dbehjq8cdkag07kobcag) and 8B hard 220 -> 500 (job_dbehjq8cdkag07kobcb0) with
  the miss streak reset once via the new `EARLY_STOPPING_RESET_PATIENCE_AT_STEP=330|220` (fdfa6053; keeps the all-time best, patience 5
  afterwards); 1.7B hard 600 -> 1000 (job_dbehjqdegg5g08bj74u0, 0 misses carried, no reset). Supervisors
  `.scale_train_supervisors/q3-8b-rl-{med,hard}-20261024-ext`, `q3-1p7b-rl-hard-20261024-to1000`.
- 2026-10-25 03:51Z: **dense-ladder OPD-from-base grid** (user decision: Qwen sizes 1.7B / 4B / 8B only, bands easy / medium / hard;
  9 teacher->student pairs = 4B->1.7B, 8B->1.7B, 8B->4B; 4B->1.7B easy/medium/hard already done / running). Same recipe as the
  from-base sweep: PG-k1, 128 x 1, lr 2e-6, 250 steps, NO early stopping, val every 5, permanent ckpt every 10; 2 GPUs for a 1.7B
  student, 4 for a 4B student; borrowing false, priority high; RUN_TAG=pgk1-base-v1; teacher pinned to its RL best step.
  Launcher gained 8B teachers (dd5396c9: q8be/q8bm/q8bh, vLLM TP1, 0.32 util). Launched now: 8B easy @460 -> 1.7B base
  (job_dbenpjocdkag08afnb40) and -> 4B base (job_dbenpjocdkag07kobctg). Medium / hard start automatically when the 8B RL
  continuations finish (`scale_train/run_qwen3_opd_8b_teacher_followup.sh`, tmux q3-opd-8b-followup, log
  `.scale_train_supervisors/q3-opd-8b-followup.log`): it waits for the fresh run_complete.json, takes best_step from run_outcome.json
  once its final_step matches the receipt, then launches q8b<band>-s<best>-to-{q1p7b,q4b}-base.
  2026-10-25 09:25Z: 8B easy -> 1.7B base DONE: best 73.2 @240 (final 71.3) ~= 4B easy teacher's 73.9 and above 1.7B RL easy 72.6.
  8B easy -> 4B base DONE 10:03Z: best 88.3 @240 (87.8 by step 70, ~87 plateau after) vs 4B RL easy 89.1 @500 -> OPD -0.8.
  2026-10-25 10:25Z: 8B medium RL continuation DONE at the 500 cap: best **68.3 @480** (was 64.7 @270; 4B medium 65.8). Follow-up
  launched 8B medium @480 -> 1.7B base (job_dbetjalegg5g07kc3jqg) and -> 4B base (job_dbetjalegg5g08bj76b0) at 10:27Z.
  2026-10-25 11:41Z: 1.7B hard RL continuation DONE at the 1000 cap: best **14.1 @910** (was 12.6 @550; +1.5 over 400 steps).
  2026-10-25 15:50Z: 4B hard @560 -> 1.7B base OPD DONE: best **19.5 @215** (final 19.1) = two-stage 19.7 @110 (-0.2), vs 1.7B RL hard 14.1.
  2026-10-25 16:04Z: 8B hard RL continuation EARLY-STOPPED @390: best **40.8 @310** (was 36.9 @170; 4B hard 41.2). Follow-up launched
  8B hard @310 -> 1.7B base (job_dbf2jk0cdkag07kobe0g) and -> 4B base (job_dbf2jk5egg5g08bj7730) at 16:09Z; all 9 grid pairs now done or running.
- 2026-10-25 ~17:30Z: **continuations of the non-saturated finished runs** (user request; borrowing false, priority high, exact resume,
  same S3 prefixes / W&B ids; markers + best_hf copy archived): 8B medium RL 500 -> 800 (job_dbf2qmtegg5g07kc3kb0, normal ES: patience 5,
  1-pt tolerance; its two students keep the step-480 teacher); 4B -> 1.7B best-teacher OPD easy / medium / hard 250 -> 500
  (job_dbf2qmtegg5g08bj773g / job_dbf2qmocdkag08afncl0 / job_dbf2qmocdkag07kobe20) with early stopping ON = no +0.5 pt gain in 100 steps
  (patience 10, min_delta 0.005, val every 10 so every best has an HF export). Their checkpoints predate ES state, so the history is
  seeded from W&B via EARLY_STOPPING_LEGACY_STATE_B64 (`scale_train/build_es_migration_from_wandb.py`, 8e56b858; step-10 evals only):
  easy best 73.5 @240 (1 miss), medium 36.9 @190 (6 misses), hard 19.1 @250 (0 misses).

## 2026-10-23 — Qwen3-8B RL (easy / medium / hard) + 4B / 1.7B RL on easy LAUNCHED (borrowing on, priority high)

From the 10-22 meeting (`distill-vs-rl` notes doc): add a dense 8B to the Qwen ladder (replaces 30B-A3B MoE as the large dense
teacher) and fill in the easy band for the boundary condition. Same DAPO recipe as the other Qwen RL runs (GRPO n=16, 64 prompts /
mini 32, lr 1e-6 + 20 warmup, clip 0.2/0.28, token-mean, 8k + 2k overlong buffer, token TIS 2, val mean@16 every 10 steps).
- Early stopping: 5 validations in a row more than 1 point (0.01) below the best (patience 5, miss tolerance 0.01).
- Checkpoints: permanent every 10 steps (model + Adam + LR/RNG + dataloader + HF export), rolling every 5; supervisors relaunch
  on preemption / failure and the run-file resumes from the newest complete S3 checkpoint.
- Qwen3-8B-Base @49e3418f: 4 GPUs, FSDP2 DP4, no offload (training state resident), vLLM TP1 x4 with 16 GiB KV, 4 GiB weight-sync
  buckets, micro-batch 4 seqs / 8192 padded tokens; max 500 steps. 4B / 1.7B easy: 4 / 2 GPUs, micro-batch doubled (8 / 16384);
  max 600 steps.
- Launcher `scale_train/launch_qwen3_30b_a3b_medium_rl.sh` gained QWEN_SIZE=8b, BAND=easy and MBS / PADDED_TOKENS (f21cdf42).
- Jobs: 8B easy job_dbddma8cdkag08afn7n0, 8B medium job_dbddma8cdkag07koba1g, 8B hard job_dbddmadegg5g08bj71ig, 4B easy
  job_dbddmadegg5g07kc3gq0, 1.7B easy job_dbddmadegg5g08bj71i0; supervisors tmux `rl-q3-{8b-rl-easy,8b-rl-med,8b-rl-hard,4b-rl-easy,1p7b-rl-easy}`.
  W&B q3-{8b,4b,1.7b}-<band>-es5-s42-v1; S3 qwen3-{8b,4b,1.7b}-base-rl{,-full-checkpoints}.

## 2026-10-22 — Mode-covering (forward KL, off-policy) vs mode-seeking (reverse KL, on-policy): entropy + diversity analysis

Scripts: `analysis/qwen3_opd_entropy_from_logs.py` (student per-token entropy = NLL of its own T=1 samples, from the OPD pod logs'
`rollout_corr/training_log_ppl`; steps 1-10 = the off-policy student), `analysis/qwen3_answer_diversity.py` (distinct last-box answers
per question over 16 samples + answer entropy, math-suite samples). Teacher entropy = mean NLL of the teacher's own sampled tokens in
one train shard of its trace bundle (same band's train prompts).

Per-token entropy (nats): teacher | off-policy (FKL) student | after OPD (RKL, steps 111-120)
- 4B m/h/vh -> 1.7B: 0.52/0.58/0.60 | 0.76/0.96/1.05 | 0.47/0.64/0.85
- 30B m/h/vh -> 1.7B: 0.29/0.42/0.59 | 0.54/0.86/0.99 | 0.39/0.63/0.85
- 30B m/h/vh -> 4B: 0.29/0.42/0.59 | 0.36/0.58/0.76 | 0.28/0.41/0.64
FKL students are 1.2-2.3x the teacher's entropy (mode covering); RKL pulls them back toward (twice slightly below) the teacher.
Answer diversity (distinct answers / 16, hard val): off-policy 9.6-11.3 (1.7B), 6.9-8.0 (4B) -> OPD 7.7-9.4, 5.6-6.3 (~ the RL level:
1.7B RL 7.4-9.1, 4B RL 5.2-5.7); pass@16 - pass@1 shrinks on medium / MATH500 (e.g. 30B medium->4B medium 41.2 -> 34.6). Yet pass@16
still rises at 1.7B because pass@1 rises much more; at 4B pass@16 is ~flat (the classic trade-off shows there).

## 2026-10-20 — On-policy distillation (policy-gradient k1) of the 9 off-policy-distilled Qwen students LAUNCHED

Goal: continue each off-policy-distilled student (step 1000) with on-policy distillation from its own RL teacher (RL best_hf) on its
band. Recipe chosen from a literature survey (sampled-token reverse KL as a per-token advantage is what most frontier reports use —
Thinking Machines, MiMo/MOPD, GLM-5, Nemotron-Cascade 2 / Nemotron 3 Ultra, Kimi K3; MOPD 2606.30406 finds it ≈ top-k logit
distillation and more robust): Nemotron-Cascade 2 + MOPD's advantage clip.
- Advantage A_t = sg[log π_teacher(y_t) − log π_train(y_t)] (verl `k1` + `use_policy_gradient=True`, `use_task_rewards=False`), no
  normalisation, clipped to [−5, 5] (`loss_max_clamp=5`); `distillation/k1` and `distillation/k3` both logged.
- IcePop token IS mask [0.5, 2] between trainer and vLLM (`ROLLOUT_IS_THRESHOLD=0.5_2.0`); trainer-recomputed old log-probs.
- 128 prompts × 1 sample per step, one update per step (PPO ratio clip inactive), lr 2e-6, 20-step warmup, constant, token-mean,
  temp 1 / top-p 1 / top-k off, 8k responses, 150 steps, early stopping off.
- Validation / checkpoints = the Qwen RL contract: band val300 ×16 mean@16 before training and every 10 steps; permanent S3 checkpoint
  + HF export every 10, rolling every 5; best_hf at the end.
- vLLM TP 1 for students and 4B teachers; 30B-A3B teacher at TP 2 (util 0.45) with actor offload. 1.7B students 2 GPUs, 4B students 4.
- Scripts: `scale_train/launch_qwen3_onpolicy_distill.sh` (SPEC=<teacher><band>-to-<student>), `start_qwen3_onpolicy_distill_supervisor.sh`,
  `run_qwen3_onpolicy_distill_queue.sh` (≤ 8 GPUs in flight, in order 4B→1.7B ×3, 30B→1.7B ×3, 30B→4B ×3; tmux `q3-opd-queue`);
  run-file gained an S3 teacher source, Qwen-compatible S3 init and `ROLLOUT_IS_THRESHOLD` (e851ecc6, 520adcaa).
- Borrowing false, priority high. Outputs: s3://scale-ml/genai/rl-distill/qwen3-opd{,-full-checkpoints}/<SPEC>-pgk1-v1; W&B q3-opd-<SPEC>-pgk1-v1-s42.
- 2026-10-20 17:29Z q4bm-to-q1p7b (job_dbbq9utegg5g08bj6qug); 17:43–17:44Z q4bh-, q4bvh-, q30bm-to-q1p7b via the queue.
- 2026-10-20 20:47Z user: stop every run at **120 steps**. The four runs launched with 150 are stopped at 120 by
  `scale_train/stop_qwen3_opd_at_step.sh` (waits for the step-120 validation + complete permanent checkpoint, stops the supervisor,
  cancels the job, publishes best_hf = best val step <= 120 + run_outcome.json); new runs default to 120. q4bvh-to-q1p7b stopped at
  step 124 (best val 12.96 @110). q30bh-to-q1p7b had just been submitted with 150 (no steps) -> cancelled and resubmitted with 120.
- Stopped at 120: q4bm-to-q1p7b best val 38.25 @120, q30bm-to-q1p7b 34.98 @110, q4bvh-to-q1p7b 12.96 @110, q4bh-to-q1p7b 19.69 @110
  (1.7B direct RL re-evals: medium 33.1, hard 12.1, very_hard 12.1). W&B lost step 120 for q4bm / q30bm (job cancelled before the
  async uploader flushed) -> backfilled from the pod log (`scale_train/wandb_backfill_step_from_pod_log.py`); the stop script now
  waits for W&B to have the step before cancelling (3a6a36e0).
- Math suite on every OPD best_hf: watcher `scale_train/run_qwen3_opd_math_suite_watcher.sh` (tmux `q3-opd-math-watch`) starts a
  1-GPU SINGLE_PASS suite job (8 sets, borrowing false, priority high) per finished run; registry `suite_models opd`
  (`<spec>-opd120`). 2026-10-21 04:22Z started for q4bm/q4bh/q4bvh/q30bm-to-q1p7b.
- **Math suite, first 4 OPD students (done ~05:0xZ), mean@n avg over the 8 sets** (pass@n avg): 4B medium->1.7B OPD **39.7** (66.2) vs its
  off-policy start 33.7 (62.9); 4B hard->1.7B OPD **39.8** (68.0) vs 32.8 (61.2); 4B very_hard->1.7B OPD 35.9 (63.7) vs 31.3 (62.2);
  30B medium->1.7B OPD 36.9 (64.9) vs 32.1 (62.0). Best direct 1.7B RL: medium 36.0 (63.8). OPD (<=120 steps) beats direct RL on
  both mean@n and pass@n; per set e.g. 4B hard->1.7B OPD: easy 74.7 / medium 37.9 / hard 19.4 / very_hard 14.1 / GSM8K 85.5 /
  MATH500 73.1 vs RL medium 70.7 / 33.1 / 14.6 / 12.1 / 83.1 / 66.2. Caveat: best_hf was picked on the band's own val set.
- 2026-10-21 14:1xZ fixes: (1) the math-suite watcher had died at 04:22Z (`set -e` on `aws s3 ls` of a not-yet-published
  prefix) -> fixed (a6d31615). (2) Runs that finish on their own (q30bh/q30bvh-to-q1p7b, q30bm-to-q4b so far) got best_hf = the
  final step (run-file behaviour with early stopping off, best_score null), unlike the 4 manually stopped runs (best val <= 120).
  `scale_train/publish_qwen3_opd_best_hf.sh` re-publishes the best-val step (cp, not sync — sync kept the newer same-size final
  weights; verified byte-identical to the chosen step); the 3 suites started on step-120 weights were cancelled before writing
  anything and restarted. Best val steps: q30bh-to-q1p7b 19.0 @100, q30bvh-to-q1p7b 11.04 @100, q30bm-to-q4b 61.19 @110.
- All 9 trained (q30bh-to-q4b best val 42.19 @120, q30bvh-to-q4b 24.63 @100). Math suite mean@n avg (pass@n avg), off-policy start -> OPD:
  30B hard->1.7B 31.8 -> **39.2** (63.5 -> 68.1); 30B very_hard->1.7B 28.7 -> 34.3 (59.9 -> 62.5); 30B medium->4B 46.7 -> 50.0
  (73.8 -> 74.8); 30B very_hard->4B 43.4 -> 47.8 (71.3 -> 73.1); 30B hard->4B suite still running. 4B direct RL: medium 53.1 (74.9),
  hard 54.1 (79.4), very_hard 47.9 (72.1). Last suite (19:32Z): **30B hard->4B OPD 54.9 (77.7)** vs its start 50.1 (77.9) and
  4B RL hard 54.1 (79.4): easy 88.8 / medium 65.6 / hard 41.8 / very_hard 30.6 / GSM8K 93.0 / MATH500 85.1 / AIME 18.6, 16.0.
  -> at 4B, OPD from the 30B teacher ~ties the best direct 4B RL on the hard band (+0.8 mean@n, -1.7 pass@n) and trails it by
  ~3 on medium; at 1.7B every OPD student beats same-band RL.

## 2026-10-19 — Qwen math suite on all remaining RL-best / distilled / base models (+ very_hard val) DONE

User request: the full math suite (the Qwen analogue of the Gemma §8 math evals) for every new best-RL and distilled Qwen model. Same
protocol as the 2026-10-09 4B suite below (0-shot ChatML + boxed instruction, temp 1, 8192 tokens, strict last-box grading; n=16, AIME 32)
plus the `very_hard` validation split (300 q, dataset rev 9bec69ca). Sets: easy / medium / hard / very_hard val, GSM8K, MATH500, AIME25/26.
Model registry `scale_train/qwen3_math_suite_models.sh` (b7336bb1): RL best = run_outcome best_step best_hf, distilled = step 1000.
- `SUITE=q30b-4b` (8 GPUs, job_dbb339817jf007n6q20g) CANCELED 15:2xZ at the user's request (only 1.7B / 4B matter; no 30B evals
  finished). Replaced by `SUITE=q4b`, 4 GPUs, job_dbb3a4g17jf007n6q21g: 4B RL very_hard best (@620), 30B very_hard -> 4B s1000, + very_hard
  for the five 2026-10-09 models. 21 tasks.
- Prompt check: rendered prompts are the Qwen 0-shot ChatML (`qwen3_base_native_chat.jinja`) + "Please reason step by step, and put
  your final answer within \boxed{}." (e.g. 135 prompt tokens), not the Gemma 12-shot template.
- `SUITE=q1p7b`, 4 GPUs, job_dbb32vo17jf007n6q200: 1.7B RL best medium/hard/very_hard (@520/550/810), 1.7B base, 30B -> 1.7B and
  4B -> 1.7B s1000 x3 bands. 73 tasks (q30bm-to-q1p7b-s1000 already had 7 sets).
- Both priority high, borrowing false (not on the fallback watcher, per user), supervisors tmux `rl-q3-ms-{q4b,q1p7b}`, state
  `.scale_train_supervisors/q3-ms-*-20261019/`. Results: s3://scale-ml/genai/rl-distill/qwen3-math-suite-v1/<model>/<set>/summary.json.

**DONE 2026-10-19 17:46Z** (q4b 15:22-16:28Z, q1p7b 15:07-17:46Z, 4 GPUs each). Rows include the 2026-10-09 models; avg = plain mean over
the 8 sets; n = 16, AIME 32.

**4B mean@n**
| model | easy | medium | hard | very_hard | gsm8k | math500 | aime2025 | aime2026 | avg |
|---|---|---|---|---|---|---|---|---|---|
| q4b-base | 44.8 | 21.0 | 8.3 | 6.9 | 42.2 | 39.9 | 2.8 | 2.7 | 21.1 |
| q4b-rl-medium-best | 89.1 | 64.5 | 37.4 | 25.5 | 93.3 | 83.7 | 17.3 | 14.0 | 53.1 |
| q4b-rl-hard-best | 87.6 | 65.2 | 39.4 | 29.2 | 92.8 | 84.0 | 19.1 | 15.8 | 54.1 |
| q4b-rl-very_hard-best | 84.3 | 55.5 | 30.6 | 23.8 | 92.5 | 77.7 | 8.9 | 10.0 | 47.9 |
| q30bm-to-q4b-s1000 | 85.2 | 52.1 | 27.1 | 20.6 | 91.8 | 77.4 | 10.7 | 9.1 | 46.7 |
| q30bh-to-q4b-s1000 | 85.2 | 57.3 | 34.4 | 23.2 | 91.6 | 81.4 | 16.1 | 11.2 | 50.1 |
| q30bvh-to-q4b-s1000 | 79.9 | 46.8 | 22.3 | 19.6 | 90.5 | 73.5 | 7.7 | 6.6 | 43.4 |

**1.7B mean@n**
| model | easy | medium | hard | very_hard | gsm8k | math500 | aime2025 | aime2026 | avg |
|---|---|---|---|---|---|---|---|---|---|
| q1p7b-base | 31.4 | 9.6 | 3.8 | 3.3 | 40.3 | 30.1 | 1.0 | 0.5 | 15.0 |
| q1p7b-rl-medium-best | 70.7 | 33.1 | 14.6 | 12.1 | 83.1 | 66.2 | 5.4 | 2.5 | 36.0 |
| q1p7b-rl-hard-best | 66.4 | 28.4 | 12.1 | 11.2 | 80.9 | 62.6 | 2.7 | 3.3 | 33.5 |
| q1p7b-rl-very_hard-best | 62.5 | 27.8 | 10.4 | 12.1 | 80.4 | 60.1 | 2.0 | 2.0 | 32.2 |
| q30bm-to-q1p7b-s1000 | 64.2 | 25.9 | 11.5 | 8.8 | 80.2 | 61.4 | 2.9 | 2.1 | 32.1 |
| q30bh-to-q1p7b-s1000 | 61.8 | 24.9 | 11.3 | 9.0 | 79.1 | 62.3 | 3.8 | 2.4 | 31.8 |
| q30bvh-to-q1p7b-s1000 | 56.8 | 20.9 | 9.2 | 7.4 | 76.9 | 54.7 | 2.2 | 1.5 | 28.7 |
| q4bm-to-q1p7b-s1000 | 67.2 | 27.8 | 12.1 | 9.4 | 82.6 | 64.9 | 3.5 | 2.5 | 33.7 |
| q4bh-to-q1p7b-s1000 | 64.2 | 26.4 | 11.9 | 9.7 | 81.0 | 63.4 | 4.2 | 2.0 | 32.8 |
| q4bvh-to-q1p7b-s1000 | 61.1 | 25.3 | 10.9 | 10.0 | 78.6 | 59.7 | 2.5 | 2.2 | 31.3 |

**4B pass@n**
| model | easy | medium | hard | very_hard | gsm8k | math500 | aime2025 | aime2026 | avg |
|---|---|---|---|---|---|---|---|---|---|
| q4b-base | 97.3 | 83.3 | 52.3 | 50.7 | 97.3 | 90.4 | 30.0 | 16.7 | 64.8 |
| q4b-rl-medium-best | 98.7 | 95.3 | 78.0 | 68.7 | 98.3 | 93.4 | 36.7 | 30.0 | 74.9 |
| q4b-rl-hard-best | 98.3 | 94.7 | 83.7 | 74.7 | 98.4 | 95.4 | 53.3 | 36.7 | 79.4 |
| q4b-rl-very_hard-best | 98.0 | 89.7 | 71.7 | 63.7 | 98.0 | 92.6 | 30.0 | 33.3 | 72.1 |
| q30bm-to-q4b-s1000 | 99.7 | 93.3 | 73.7 | 67.7 | 98.2 | 94.2 | 40.0 | 23.3 | 73.8 |
| q30bh-to-q4b-s1000 | 99.0 | 96.7 | 86.7 | 73.0 | 98.6 | 95.8 | 43.3 | 30.0 | 77.9 |
| q30bvh-to-q4b-s1000 | 99.7 | 90.0 | 72.3 | 62.0 | 97.9 | 92.2 | 23.3 | 33.3 | 71.3 |

**1.7B pass@n**
| model | easy | medium | hard | very_hard | gsm8k | math500 | aime2025 | aime2026 | avg |
|---|---|---|---|---|---|---|---|---|---|
| q1p7b-base | 85.7 | 55.7 | 32.3 | 30.3 | 94.6 | 81.0 | 13.3 | 16.7 | 51.2 |
| q1p7b-rl-medium-best | 93.7 | 79.7 | 54.0 | 50.0 | 97.0 | 89.4 | 33.3 | 13.3 | 63.8 |
| q1p7b-rl-hard-best | 94.7 | 75.0 | 51.0 | 48.7 | 97.0 | 88.4 | 23.3 | 26.7 | 63.1 |
| q1p7b-rl-very_hard-best | 89.7 | 67.3 | 40.0 | 42.7 | 96.6 | 84.2 | 20.0 | 16.7 | 57.1 |
| q30bm-to-q1p7b-s1000 | 95.0 | 75.7 | 49.3 | 46.7 | 96.9 | 89.4 | 20.0 | 23.3 | 62.0 |
| q30bh-to-q1p7b-s1000 | 95.3 | 77.7 | 52.7 | 49.3 | 97.1 | 89.4 | 26.7 | 20.0 | 63.5 |
| q30bvh-to-q1p7b-s1000 | 92.0 | 69.0 | 48.3 | 40.0 | 97.0 | 86.6 | 23.3 | 23.3 | 59.9 |
| q4bm-to-q1p7b-s1000 | 95.3 | 74.7 | 49.7 | 44.0 | 96.7 | 89.2 | 30.0 | 23.3 | 62.9 |
| q4bh-to-q1p7b-s1000 | 93.7 | 74.7 | 54.0 | 47.7 | 97.0 | 89.2 | 20.0 | 13.3 | 61.2 |
| q4bvh-to-q1p7b-s1000 | 92.0 | 72.3 | 49.0 | 45.7 | 96.9 | 88.4 | 23.3 | 30.0 | 62.2 |

Direct RL wins mean@n at both sizes (4B: RL hard 54.1 vs best distill 30B-hard->4B 50.1; 1.7B: RL medium 36.0 vs 4B-medium->1.7B 33.7);
distillation ~matches RL on pass@n (4B 77.9 vs 79.4; 1.7B 63.5 vs 63.8). very_hard training (RL or teacher) is worst at both sizes,
even on very_hard val. For 1.7B the 4B teacher beats the 30B teacher. Vs Gemma (shared sets only; Gemma 12-shot, Qwen 0-shot):
MATH500 mean@16 base Gemma E4B 10.9 vs Qwen 4B 39.9 / 1.7B 30.1 (Gemma 26B base 27.2); best trained E4B 38.2 vs Qwen 4B 84.0 / 1.7B 66.2.

## 2026-10-19 — Gemma-4-26B-PT vs Qwen3-30B-A3B-Base difficulty bands: overlap analysis

Both band datasets come from the same 38,796-question DeepScaleR `dedup_v2` pool graded at n=8 with the same strict-boxed grader
(Gemma bands: `JWei05/DeepScaleR-Easy-Medium-Hard-Gemma-26B-PT-10k`; Qwen: `...-Qwen3-30B-A3B-Base-10k` incl. `very_hard`).
Script: `analysis/compare_gemma_qwen_band_overlap.py`.

- Qwen solves far more: mean pass rate 0.339 vs Gemma 0.104; Qwen > Gemma on 68% of questions, Gemma > Qwen on 6%; Spearman 0.48.
- Released 3,300-q sets, shared questions (Jaccard %), rows Gemma / cols Qwen easy, medium, hard, very_hard:
  easy 723 (12.3) / 87 / 16 / 14; medium 514 (8.4) / 250 (3.9) / 120 / 112; hard 357 (5.7) / 311 (4.9) / 375 (6.0) / 242 (3.8).
  Largest overlaps: G-easy∩Q-easy, then G-medium∩Q-easy, G-hard∩Q-hard, G-hard∩Q-easy. Released sets are random subsamples of each
  pool band, so the full-pool crosstab is the cleaner comparison.
- Full pool, where the other model places each band (row %): Gemma easy (3,314) -> Qwen easy 91%; Gemma medium (3,498) -> Qwen easy
  68%, medium 19%; Gemma hard (5,342) -> Qwen easy 46%, medium 27%, hard 14%, 0/8 13%. Reverse: Qwen hard (6,440) is 84% Gemma 0/8;
  Qwen medium 75% Gemma 0/8; Qwen easy 43% Gemma 0/8.
- Pass rate of the other model on each released band: Gemma hard -> Qwen 0.41; Gemma medium -> Qwen 0.55; Qwen hard / very_hard -> Gemma 0.03.
- Cross-val contamination is small (≤43 of 300 val questions in any other-model train band; e.g. G-medium val ∩ Q-easy train = 43).

## 2026-10-13 — very_hard RL teachers -> students: 30B -> 4B, 30B -> 1.7B, 4B -> 1.7B (traces + distill + evals) DONE

User request: make trace data from the best 30B and best 4B very_hard RL checkpoints and distill 30B -> 4B / 1.7B and 4B -> 1.7B,
same grid as medium/hard. New specs (c4e5d4b6): q30bvh-very_hard (teacher .../qwen3-30b-a3b-base-rl-full-checkpoints/qwen30b-very_hard-es5/
global_step_460, val 0.3946) and q4bvh-very_hard (.../qwen3-4b-base-rl-full-checkpoints/qwen30b-very_hard-es5/global_step_620, val 0.2444);
very_hard data at dataset revision 9bec69ca (traces + stage-3 val download). Same trace contract (3000 train q x 16 + 300 val q x 1,
top-128, temp 1, 8192 tokens), same §9 distill recipe (bs 128, 2e-6 -> 2e-7, 100 warmup, 1000 steps, ckpt every 250), n=16 evals of
steps 250/500/750/1000 on the very_hard validation split. Borrowing off + 60-min fallback watcher (tmux borrowing-fallback).
- q3-30bvh-dist-4b: 8 GPUs, traces on 8 x TP-1 engines (MAX_NUM_SEQS=48, util 0.92, pinned engine identity, as q30bh-hard), then 4B distill.
- q3-4bvh-dist-1p7b: 8 GPUs, traces on 8 x TP-1 engines, then 1.7B distill.
- q3-30bvh-dist-1p7b: 2 GPUs, reuses the q30bvh bundle; started by tmux `wait-q30bvh-1p7b` once its COMPLETE.json is on S3.
Outputs: traces s3://scale-ml/genai/rl-distill/<qwen3-30b-rl|qwen3-4b-rl>-traces-topk128-v1/<spec>/, ckpts .../<family>-distill-ckpts-v1/
<spec>-to-<q4b|q1p7b>-bs128-s1000-lr2e-6/, evals .../<family>-distill-evals-v1/<same>/step_*/summary.json. References on very_hard val
(mean@16): 30B teacher 39.5, 4B teacher / 4B RL best 24.4, 1.7B RL best 12.4, bases 11.2 / 6.7 / 3.1 (30B / 4B / 1.7B).
First launch failed (generate_gemma4_distill_traces.py --direction allow-list lacked the new names; fixed d15fb6e3), relaunched
as -r2 dirs. Traces: q30bvh done 23:31Z, q4bvh done 00:06Z; 30B -> 1.7B auto-started 23:33Z and skipped stage 1 (bundle reuse).
Results (very_hard val, 300 q x 16; mean@16 / pass@16):

| Student | step 250 | step 500 | step 750 | step 1000 | ref: student RL best | ref: teacher |
|---|---|---|---|---|---|---|
| 30B -> 4B | 14.9 / 62.7 | 18.1 / 65.3 | 18.9 / 66.3 | **19.6** / 61.7 | 24.4 | 39.5 |
| 4B -> 1.7B | 8.8 / 47.0 | 9.5 / 46.3 | 9.2 / 43.0 | **10.0** / 46.0 | 12.4 | 24.4 |
| 30B -> 1.7B | 6.5 / 40.7 | 6.7 / 40.0 | **7.5** / 42.3 | 7.3 / 40.0 | 12.4 | 39.5 |

Both finished distills land below direct RL on the same student (4B: 19.6 vs 24.4; 1.7B: 10.0 vs 12.4), as on medium/hard; still
rising slowly at step 1000 (mean@16), pass@16 flat-to-down after step 750.
30B -> 1.7B (done 02:49Z) is the weakest: 7.5 best vs 10.0 from the 4B teacher -- the bigger teacher is the worse 1.7B
teacher, same ordering as medium/hard (25.9 vs 28.6, 11.3 vs 11.9) but a wider gap on very_hard. All 3 runs COMPLETED_RECEIPTS.
pass@16 comparison (10-14): same stage-3 protocol run locally on GPU 5 for the RL best checkpoints + bases
(`eval/local/run_qwen3_band_val_evals_local.sh`, then named run_qwen3_very_hard_val_evals_local.sh; s3://scale-ml/genai/rl-distill/qwen3-very_hard-val-evals-v1/<tag>/summary.json;
RL logs only have mean@16 + bootstrap best@16). mean@16 / pass@16:

| Model | 30B | 4B | 1.7B |
|---|---|---|---|
| base | 9.2 / 68.7 | 6.8 / 50.7 | 3.3 / 30.3 |
| RL best (460 / 620 / 810) | 38.4 / 76.3 | 23.7 / 63.3 | 12.1 / 42.7 |
| best distill (by pass@16) | - | 30B->4B s750 18.9 / 66.3 | 4B->1.7B s250 8.8 / 47.0; 30B->1.7B s750 7.5 / 42.3 |

pass@16: distill ~= RL for 4B (+3.0) and for 1.7B (+4.3 from the 4B teacher, -0.4 from 30B); 1 SE on 300 q is ~2.8 pt, so
"comparable, not lower" rather than a clear win. RL raises pass@16 over base here (+8 / +13 / +12), unlike the usual pass@k
collapse -- very_hard has many base-0/16 questions RL can unlock. mean@16 RL lead unchanged (RL eval 38.4/23.7/12.1 vs logged 39.5/24.4/12.4).
Medium + hard re-evals (10-14, same script generalized to `BAND=`, GPUs 1 / 5 locally; s3://.../qwen3-<band>-val-evals-v1/):
base 30B / 4B / 1.7B medium 29.3/95.7, 21.4/83.3, 9.6/55.7; hard 13.8/84.7, 9.0/54.0, 3.8/32.3. RL best medium 74.3/96.3 (@320),
65.5/93.7 (@510), 33.1/80.0 (@520); hard 61.4/89.0 (@410), 40.6/85.7 (@560), 12.1/51.0 (@550). Every RL re-eval is 0.3-1.5 pt below the
logged best (max-of-~50-evals selection bias; one eval's sampling SE ~0.4-0.5). pass@16: RL >= distill on medium (4B 93.7 vs 93.3,
1.7B 80.0 vs 78.3), distill >= RL on hard (4B 86.7 vs 85.7, 1.7B 54.0 vs 51.0), all within noise. Within-1-SE checkpoint re-evals for
4B / 1.7B (`eval/local/run_qwen3_rl_ckpt_candidates_local.sh`) were started then stopped at the user's request (none completed).

---

## 2026-10-10 — Qwen3 30B-A3B / 4B / 1.7B DAPO RL on the new `very_hard` band LAUNCHED (borrowing on)

User request: run all three sizes on the `very_hard` config exactly as before, borrowing true. Same recipe as the medium/hard runs (GRPO
n=16, bsz 64 / mini 32, lr 1e-6, 8k responses + 2k overlong buffer, val mean@16 every 10 steps on the 300 very_hard validation q,
early stopping patience 5 / 1-point tolerance incl. step 0). Data prep now accepts `very_hard` (Hub revision 9bec69ca, pinned SHA-256s;
easy/medium/hard still read be4dcd8b) and the launch chain takes `BAND=very_hard` (job tag `vhard`) -- 6d498841.
- 30B-A3B: 8 GPUs, R3, max 500 steps, permanent ckpt every 10 + async S3 upload (no rolling), as the ckpt-fix runs.
- 4B: 4 GPUs, max 600 steps, rolling ckpt every 5. 1.7B: 2 GPUs, max 600 steps, rolling ckpt every 5.
`QWEN_SIZE=<30b-a3b|4b|1.7b> BAND=very_hard TOTAL_TRAINING_STEPS=<500|600> ALLOW_BORROWING=true MAX_RELAUNCHES=200 FAILURE_BACKOFF_SECONDS=3600
MAX_FAILURE_BACKOFF_SECONDS=3600 bash start_qwen3_30b_a3b_medium_rl_supervisor.sh` -> tmux rl-q3-{30b,4b,1p7b}-rl-vhard; checkpoints
s3://scale-ml/genai/rl-distill/qwen3-<size>-base-rl-full-checkpoints/qwen30b-very_hard-es5 (30B: qwen3-30b-a3b-base-rl-full-checkpoints/...),
W&B DAPO runs q3-{30b-a3b,4b,1.7b}-very_hard-es5-s42-v1.

**1.7B DONE 2026-10-11 12:19Z** (max steps 600, never early-stopped; job_db55td0c78j0089ltei0): very_hard-val mean@16 3.1 (step 0) ->
6.0 (90) -> 9.1 (250) -> 10.6 (490) -> **10.8 @550** (best), 10.0 @600. best_hf (step 550) at
s3://scale-ml/genai/rl-distill/qwen3-1.7b-base-rl/qwen3-1.7b-very_hard-es5/best_hf, run completion receipt verified.
**4B DONE 2026-10-11 18:51Z** (max steps 600, never early-stopped; job_db55td3mjdjg088cenjg): very_hard-val mean@16 6.7 (step 0) ->
15.2 (150) -> 19.7 (250) -> 23.75 (430) -> **24.3 @540** (best), 23.0 @600. best_hf (step 540) at
s3://scale-ml/genai/rl-distill/qwen3-4b-base-rl/qwen3-4b-very_hard-es5/best_hf, run completion receipt verified (the end-of-run
traceback is the usual harmless wandb teardown ConnectionResetError; RUN_DONE rc=0).
**30B-A3B DONE 2026-10-12 10:50Z** (max steps 500, never early-stopped; job_db55td3mjdjg088cenj0): very_hard-val mean@16 11.2 (step 0)
-> 20.4 (80) -> 27.8 (150) -> 33.5 (250) -> 38.5 (350) -> **39.5 @460** (best), 39.1 @500. best_hf (step 460) at
s3://scale-ml/genai/rl-distill/qwen3-30b-a3b-base-rl/qwen3-30b-a3b-very_hard-es5/best_hf, run completion receipt verified.
**very_hard summary (best val mean@16, step 0 -> best):** 30B 11.2 -> 39.5, 4B 6.7 -> 24.3, 1.7B 3.1 -> 10.8; on hard the same models
reached 62.5 / 41.2 / 12.6 from 13.6 / 8.6 / 3.8. All three still creeping up at the step cap (none early-stopped).
Progress vs hard at matched steps (own val sets): 30B +9.2 vs +16.2 by step 80, 4B +10.7 vs +22.4 by step 200, 1.7B +3.7 vs +5.1 by 200;
per-step wall clock equal or faster. 30B MoE router metrics (all bands): dead_expert_frac (per micro-batch, per layer) ~8% at step 1 ->
~11% by step 50-150 then flat; router entropy flat 4.21-4.24; no collapse (no balancing loss in RL).
Plateau check: val flat for the last 100-200 steps (30B 37.1-39.5 since 380, 4B 22.3-24.3 since 380, 1.7B 10.0-10.8 since 480) while
train acc kept rising (30B 57 -> 61, 4B 31 -> 42, 1.7B 10 -> 14 over the last ~250 steps) -- ~11-13 epochs over the 3,000 train q.
The 1-point tolerance resets the miss streak, so a flat plateau never trips early stopping.

**+100-step continuations LAUNCHED 2026-10-12 17:38Z** (user request: 100 more steps or until early stopping, borrowing true).
Same S3 prefixes / W&B ids, exact resume from the final full checkpoint (Adam, LR = constant 1e-6, dataloader cursor, early-stopping
history incl. the all-time best). The first-run `run_complete.json` (which makes the run-file exit RUN_ALREADY_COMPLETE) was moved,
with run_outcome.json and the best_hf marker, to `<ckpt prefix>/archive_first_run/`; best_hf is republished at the end (all-time best).
`QWEN_SIZE=<size> BAND=very_hard TOTAL_TRAINING_STEPS=<600|700|700> SUP_TAG=-ext100 ALLOW_BORROWING=true MAX_RELAUNCHES=200
FAILURE_BACKOFF_SECONDS=3600 MAX_FAILURE_BACKOFF_SECONDS=3600 [30B: ROLLING_CHECKPOINT_ENABLED=False ASYNC_CHECKPOINT_UPLOAD=True]
bash start_qwen3_30b_a3b_medium_rl_supervisor.sh`; state `.scale_train_supervisors/q3-*-rl-vhard-20261012-ext100`.
Jobs: 30B job_db6hm7oc78j0089lto80 (500 -> 600), 4B job_db6hm7rmjdjg088cf01g (600 -> 700, 2 misses carried), 1.7B
job_db6hm7oc78j007hgltsg (600 -> 700).
**Continuations DONE 2026-10-12/13** (all receipts verified; best_hf republished = all-time best):
- 30B: 38.2 / 37.4 / 37.7 / 37.9 / 38.3 @510-550 -> EARLY-STOPPED @550 (5 misses vs 39.5). Best unchanged **39.5 @460**.
- 4B: 23.8, **24.4 @620** (new best, +0.1), then 23.3 / 23.4 / 23.5 / 23.0 / 23.0 / 22.3 / 23.2 / 22.7 -> EARLY-STOPPED @700 (5 misses).
- 1.7B: 10.3 / 10.3 / 10.7 / 10.6 / 11.3 / 10.9 / 10.7 / **11.5 @680** (new best, +0.7) / 10.9 / 10.8 @700 (max steps, 0 misses).
Takeaway: confirmed plateau -- +0.0 / +0.1 / +0.7 for 30B / 4B / 1.7B; more gains need more (fresh) train questions, not steps.
(1.7B supervisor briefly logged RELAUNCHING_MISSING_COMPLETION -- it polled seconds before the receipt upload; it re-verified
COMPLETED_RECEIPTS 11 s later with no relaunch.)
**1.7B 700 -> 1000 DONE 2026-10-13** (user request; same procedure, step-700 receipt moved to `<ckpt>/archive_ext100/`; SUP_TAG=-to1000,
job via `rl-q3-1p7b-rl-vhard`, max steps 1000, never early-stopped -- longest streak 4 misses @870-900): best **12.4 @810** (best_hf),
11.3 @1000. Mean val per 100 steps: 10.8 (610-700) -> 11.0 (710-800) -> 11.3 (810-900) -> 11.5 (910-1000), i.e. ~+0.25/100 steps,
while train acc went 13.7 (551-600) -> 17.5 (701-750) -> 27.2 (951-1000) -- mostly memorizing the 3,000 train q (~21 epochs).

---

## 2026-10-10 — Resample of the 9,182 DeepScaleR questions Qwen3-30B-A3B-Base solved 0/8: 16 new samples each

User request: of the 38,796 deduplicated DeepScaleR questions, 9,182 (23.7%) were 0/8 in the 2026-10-05 30B n=8 run (their responses: mean 1,213 /
median 771 / std 1,458 / min 4 / max 8,192 tokens, 1.80% at the cap, vs 915 / 642 / 1,056 for the rest). Resampled each 16x with the identical
protocol (0-shot ChatML + boxed instruction, temp 1, top-p 1, 8192 tokens, same stops, vLLM 0.15.1) but seed 1042 (the default seed would
repeat the n=8 draws): 2 GPUs (DP 2 x TP 1, 64 seqs/engine), borrowing, job_db4ltvjmjdjg07lcrt20, 21:39 -> 08:16Z (~1,840 tok/s/engine).
`start_qwen3_30b_zero8_resample_supervisor.sh` + SEED/MAX_NUM_SEQS knobs in `run_deepscaler_samples_st.sh` (c70258af). The pod's final merge
asserted the full-set size (38,796) and failed after all chunks were done; merged locally (fix 66c01686).
Output: s3://scale-ml/genai/rl-distill/qwen3-deepscaler-samples/qwen3-30b-a3b-base-0shot-qwenmath-zero8-n16-seed1042-8k/ (`all.parquet`,
`grades_strict_n16.parquet`, `summary.json`). Strict boxed grading, k/16:

| k/16 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| questions | 5,548 | 1,785 | 833 | 471 | 250 | 142 | 71 | 38 | 29 | 6 | 6 | 2 | 1 |

**39.6% (3,634) are solved at least once in 16 new samples; 60.4% (5,548) stay 0/16**; mean per-sample accuracy 5.2%; half of the recovered
questions are 1/16. New responses: mean 967 / median 733 / std 981 tokens, 0.52% at the cap -- shorter than the same questions' original
0/8 samples (selection effect: "all 8 failed" over-selects long/truncated runaways).
**`very_hard` config added to the Hub dataset (2026-10-10):** user request -- from the 3,634 >=1/16 questions sample 3,300 and split
3,000 / 300, add to `JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k` like the other bands and document the methodology.
`data/build_deepscaler_qwen3_30b_very_hard_band.py` (f80144b6): same SHA-256 hash-rank selection (seed 42) / validation split (seed 43)
with band name `very_hard`, same verl schema, extra_info + `resample_{n_correct,n_samples,pass_rate,accs,seed}`; validated no overlap with
easy/medium/hard and the exact split sizes. Re-grade with per-trace flags matched the first grading exactly (grades:
`.../zero8-n16-seed1042-8k/grades_strict_n16_accs.parquet`). Train resample scores 1/16: 1,488, 2/16: 692, 3/16: 372, 4-13/16: 448;
validation 1/16: 138, 2/16: 69, 3/16: 49, 4-9/16: 44. Hub commit **9bec69ca** (parent be4dcd8b; README gains a "Very-hard configuration"
section, manifest gains `very_hard`). Local build: /mnt/efs/jasonwei/verl/data/deepscaler_easy_medium_hard_very_hard_qwen3_30b_a3b_base_20261010/.
Existing training/eval code pins revision be4dcd8b and is unaffected; use revision 9bec69ca for `very_hard`.

---

## 2026-10-09 — Gemma 4 medium-trained E4B models evaluated on a 300-question sample of the medium TRAIN split (local GPUs)

User request: for the E4B RL and distilled models trained on the medium band, eval on a random 300-question sample of the training
set (avg@16 / pass@16, normal Gemma 4 sampling). Sample: 300 text-deduplicated questions (seed 42) from
JWei05/DeepScaleR-Easy-Medium-Hard-Gemma-26B-PT-10k@a0ba3c3d medium/train.parquet (`data/prepare_gemma4_train_sample_eval_data.py`).
Protocol = the study's recorded eval config (eval/eval_math_passk.py: 12-shot template, temp 1, top-p 1, 8192 tokens, strict boxed, monte-carlo
pass@k, no logprobs, 2 vLLM slots/GPU at util 0.4 + 16 GiB KV), local GPUs 0/1/5/6 (`eval/local/run_gemma4_train_sample_eval_local.sh`, d90e6478),
~20-30 min. The registry URI for distill_26bw_lr2e6_medium_to_e4b_step1000 is empty; the reported 26bw student is the `-n8` run
(.../26bw-medium-to-e4b-bs128-s1000-lr2e-6-n8/global_step_1000), whose stored val scores match the doc. Results:
s3://scale-ml/genai/rl-distill/gemma4-train-sample-evals-v1/train_medium/<tag>/metrics.json.

| model | train sample avg@16 / pass@16 | medium val avg@16 / pass@16 | train - val |
|---|---|---|---|
| E4B RL seed 43 (step 120) | 32.4 / 80.7 | 31.1 / 78.3 | +1.3 / +2.4 |
| E4B RL 4x batch seed 46 (step 100) | 57.6 / 81.0 | 39.9 / 71.0 | +17.7 / +10.0 |
| Untrained 12B RL -> E4B (12br, step 1000) | 46.9 / 89.0 | 38.8 / 85.0 | +8.1 / +4.0 |
| Off-policy distilled 12B RL -> E4B (12bd, step 1000) | 53.5 / 87.7 | 36.6 / 82.3 | +16.9 / +5.4 |
| Untrained 26B RL -> E4B (26bw, step 1000) | 53.1 / **92.0** | 42.0 / 90.7 | +11.1 / +1.3 |
| Off-policy distilled 26B RL -> E4B (26bd, step 1000) | **65.4** / 89.7 | 42.6 / 85.3 | +22.8 / +4.4 |

The 64-prompt RL run barely separates train from val (~2.6 passes over the 3,000 train q); the 4x-batch run (~8.5 passes) and every
distilled student (16 teacher traces per train question) score much higher on train questions, and the gap is largest for the
distilled-lineage teachers (12bd, 26bd) whose traces are sharper. pass@16 gaps stay small (+1 to +5) except the 4x RL run.

---

## 2026-10-09 — Best 4B medium / hard RL ckpts -> Qwen3-1.7B-Base distillation (traces + distill + evals) LAUNCHED

User request: complete the teacher/student grid for both bands -- 30B RL -> 4B (done), 30B RL -> 1.7B (medium done, hard training),
and the new 4B RL -> 1.7B. New trace specs q4bm-medium (teacher = s3 .../qwen3-4b-base-rl-full-checkpoints/qwen30b-medium-es5/global_step_510,
val 0.6581) and q4bh-hard (.../qwen30b-hard-es5/global_step_560, val 0.4117), directions q4bm_medium_r510_to_1p7b / q4bh_hard_r560_to_1p7b,
same trace contract (3000 train q x 16 + 300 val q x 1, top-128, temp 1, 8192 tokens); pipeline family qwen3-4b-rl (d7c99a5c): traces
s3://scale-ml/genai/rl-distill/qwen3-4b-rl-traces-topk128-v1/<spec>/, ckpts .../qwen3-4b-rl-distill-ckpts-v1/<spec>-to-q1p7b-bs128-s1000-lr2e-6/,
evals .../qwen3-4b-rl-distill-evals-v1/<same>/step_*/summary.json, W&B qwen3-4b-rl-distill-v1. One 8-GPU job per band (borrowing off +
fallback watcher): 8 x TP-1 trace engines, then the same §9 1.7B distill recipe (bs 128, 2e-6 -> 2e-7, 100 warmup, 1000 steps, ckpt every
250), then n=16 evals of steps 250/500/750/1000 on the band's validation split. Supervisors rl-q3-4b{m,h}-dist-1p7b.
**Medium DONE 2026-10-10 03:38Z** (job_db4kik3mjdjg088ceklg): traces 48,300 rows / 111.1M tokens (TP1 x 8, ~1,050 tok/s/engine,
20:11-01:14Z); distill ~5.4 s/step on 8 GPUs, val KL 0.214 (10) -> 0.109 (100) -> 0.0997 (250) -> 0.0956 (500) -> 0.0940 (750) -> 0.0933 (1000).
Medium-val mean@16 / pass@4 / pass@16: step 250 25.9 / 49.7 / 73.7, 500 26.2 / 50.5 / 74.3, 750 **28.6** / 53.3 / **78.3**, 1000 27.7 / 51.1 / 74.0.
Same set: 1.7B base 9.1, 30B medium RL -> 1.7B 25.9 (@1000), 1.7B medium RL 29.6 (@280/310, running). The weaker 4B teacher (65.8) gives a
better 1.7B student than the 30B teacher (75.75) despite a higher KL to its teacher.
**Hard DONE 2026-10-10 05:40Z** (job_db4kik0c78j0089ltbl0): traces 48,300 rows / 150.1M tokens (20:08-02:51Z); distill ~6.4 s/step on 8 GPUs,
val KL 0.240 (10) -> 0.136 (100) -> 0.125 (250) -> 0.120 (500) -> 0.118 (750) -> 0.117 (1000). Hard-val mean@16 / pass@4 / pass@16:
step 250 10.3 / 27.0 / 52.3, 500 11.1 / 28.2 / 52.7, 750 11.5 / 28.8 / 53.0, 1000 **11.9** / 29.6 / **54.0**. Same set: 1.7B base 3.8,
30B hard RL -> 1.7B 11.3 / 53.0 (@1000), 1.7B hard RL 10.9 (@340, running).

**Teacher -> student grid complete (2026-10-10), in-distribution val mean@16 / pass@16 at the best distill checkpoint:**

| teacher -> student | medium | hard |
|---|---|---|
| 30B RL -> 4B | 52.2 / 93.3 | 34.4 / 86.7 |
| 30B RL -> 1.7B | 25.9 / 75.7 | 11.3 / 53.0 |
| 4B RL -> 1.7B | **28.6 / 78.3** | **11.9 / 54.0** |
| direct RL 4B (best) | 65.8 | 41.2 |
| direct RL 1.7B (running, 2026-10-10 05:40Z) | 30.9 | 10.9 |

The 4B RL teacher beats the 30B RL teacher for a 1.7B student on both bands, despite a weaker teacher (65.8 / 41.2 vs 75.75 / 62.5).

---

## 2026-10-09 — Qwen math suite (easy/medium/hard val, GSM8K, MATH500, AIME25/26) on 4B RL-best vs 30B->4B distilled LAUNCHED

User request: put the best 4B RL medium / hard checkpoints and the 30B medium / hard -> 4B distilled students through the extensive math
eval, AIME duplicated 32x. Models: q4b-rl-medium-best (step 510), q4b-rl-hard-best (step 560), q30bm-to-q4b-s1000, q30bh-to-q4b-s1000
(final distill step; there is no step-100 save), plus Qwen3-4B-Base as the reference. Sets: Qwen3-30B-band easy / medium / hard validation
(300 q each), GSM8K test (1,319), MATH500 (500), AIME 2025 / 2026 (30 each) at the Gemma 4 suite's pinned revisions; 16 samples/question,
AIME 32. Qwen RL prompt contract (0-shot ChatML + boxed instruction, temp 1, 8192 tokens, strict last-box math_verify) -> mean@n,
pass@k / pass^k. One 4-GPU ScaleTrain job, borrowing off (fallback watcher), one TP-1 engine per GPU on a shared (model, set) queue:
`run_qwen3_math_suite_st.sh` / `start_qwen3_math_suite_supervisor.sh` (192a3b9a). Results:
s3://scale-ml/genai/rl-distill/qwen3-math-suite-v1/<model>/<set>/summary.json.
**DONE 2026-10-09 19:19Z** (35/35; moved to borrowing at the user's request after 18 min queued, ran 16:06-19:19Z on 4 GPUs).
mean@n / pass@n (n = 16, AIME 32):

| model | easy | medium | hard | gsm8k | math500 | aime2025 | aime2026 | avg mean / pass |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B-Base | 44.8 / 97.3 | 21.0 / 83.3 | 8.3 / 52.3 | 42.2 / 97.3 | 39.9 / 90.4 | 2.8 / 30.0 | 2.7 / 16.7 | 23.1 / 66.8 |
| 4B RL medium best (@510) | **89.1** / 98.7 | 64.5 / 95.3 | 37.4 / 78.0 | **93.3** / 98.3 | 83.7 / 93.4 | 17.3 / 36.7 | 14.0 / 30.0 | 57.1 / 75.8 |
| 4B RL hard best (@560) | 87.6 / 98.3 | **65.2** / 94.7 | **39.4** / 83.7 | 92.8 / 98.4 | **84.0** / 95.4 | **19.1 / 53.3** | **15.8 / 36.7** | **57.7 / 80.1** |
| 30B medium RL -> 4B (s1000) | 85.2 / **99.7** | 52.1 / 93.3 | 27.1 / 73.7 | 91.8 / 98.2 | 77.4 / 94.2 | 10.7 / 40.0 | 9.1 / 23.3 | 50.5 / 74.6 |
| 30B hard RL -> 4B (s1000) | 85.2 / 99.0 | 57.3 / **96.7** | 34.4 / **86.7** | 91.6 / **98.6** | 81.4 / **95.8** | 16.1 / 43.3 | 11.2 / 30.0 | 53.9 / 78.6 |

pass^n (consistency): RL medium 62.3 / 23.0 / 5.3 / 81.1 / 63.0 / 3.3 / 0.0; RL hard 61.0 / 20.3 / 6.3 / 79.3 / 62.2 / 3.3 / 0.0;
distill medium 50.0 / 9.0 / 2.7 / 75.3 / 48.4 / 0 / 0; distill hard 50.3 / 13.3 / 2.3 / 71.6 / 53.0 / 3.3 / 0 (same set order). All trained
models box ~100% (base 70-81%). Direct 4B RL beats distillation from the 30B RL teacher on mean@n on every set (hard-RL best overall);
the hard-teacher distill has the best pass@16 on all five non-AIME sets but trails RL on AIME (30 q, 1 question = 3.3 pts of pass@32).
Hard-band training (RL or teacher) transfers down to medium / MATH500 / AIME better than medium-band training.
Grader note: a first-call math_verify pool cold start took 28 s locally (load ~70) vs the 30 s per-call timeout; re-grading the first
sample of all 59 finished eval sets with a warmed pool gave 0 mismatches, so pod results are unaffected; grade_band_eval_samples.py now
warms the pool first (c84c92fc).

---

## 2026-10-09 — Best 30B medium / hard RL ckpts -> Qwen3-1.7B-Base distillation LAUNCHED (2 GPUs each, borrowing off)

Same pipeline as the 4B students, student swapped (`STUDENT=q1p7b`, acbea94c): stage 1 skipped (reuses the q30bm-medium / q30bh-hard
trace bundles), stage 2 = §9 recipe (bs 128, 2e-6 -> 2e-7, 100 warmup, 1000 steps, 4 seqs/micro, KL chunk 4096, ckpt every 250) into
Qwen/Qwen3-1.7B-Base@ea980cb0 on FSDP2 DP2, stage 3 = n=16 evals of steps 250/500/750/1000 on the band's validation split.
`TEACHER_SPEC=<q30bm-medium|q30bh-hard> STUDENT=q1p7b GPUS=2 ALLOW_BORROWING=false MAX_RELAUNCHES=200 FAILURE_BACKOFF_SECONDS=3600
MAX_FAILURE_BACKOFF_SECONDS=3600 bash start_qwen3_30bm_to_4b_distill_supervisor.sh` -> tmux rl-q3-30b{m,h}-dist-1p7b; jobs
job_db4gaaoc78j007hglkgg (medium) / job_db4gaaoc78j0089ltagg (hard), p5.48xlarge:2. Ckpts .../qwen3-30b-rl-distill-ckpts-v1/<spec>-to-q1p7b-bs128-s1000-lr2e-6/,
evals .../qwen3-30b-rl-distill-evals-v1/<spec>-to-q1p7b-bs128-s1000-lr2e-6/step_*/summary.json.
**Medium DONE 2026-10-09 19:27Z** (job_db4gaaoc78j007hglkgg; ~8-9 s/step on 2 GPUs, val KL 0.109 (10) -> 0.0753 (250) -> 0.0731 (1000)).
Medium-val mean@16 / pass@4 / pass@16: step 250 22.8 / 46.5 / 71.3, 500 23.7 / 47.3 / 71.3, 750 25.3 / 49.7 / 74.7, 1000 **25.9** / 51.1 / 75.7
(boxed ~99.5%). Same set: 1.7B base 9.1, 1.7B medium RL 21.5 @100 (running), 30B teacher 75.75. Still rising at step 1000.
Step-1000 student also queued on the math suite (q3-ms-30bm-1p7b-s1000, 1 GPU, SINGLE_PASS=1 = all 7 sets in one vLLM generate call);
hard student step 500 on the math suite (q3-ms-30bh-1p7b-s500): hard 11.2 mean@16 / 50.0 pass@16.
Math suite, 30B medium RL -> 1.7B step 1000 (SINGLE_PASS, all 7 sets in one generate call, ~31 min wall on 1 GPU incl. prep/grading;
medium identical to the pipeline eval because each request carries the same fixed seed), mean@n / pass@n: easy 64.2 / 95.0,
medium 25.9 / 75.7, hard 11.5 / 49.3, GSM8K 80.2 / 96.9, MATH500 61.4 / 89.4, AIME25 2.9 / 20.0, AIME26 2.1 / 23.3.
**Hard DONE 2026-10-09 22:30Z** (job_db4gaaoc78j0089ltagg; ~20 s/step on 2 GPUs). Hard-val mean@16 / pass@4 / pass@16 (val KL):
step 250 9.8 / 25.7 / 49.3 (0.1238), 500 11.2 / 27.5 / 50.0 (0.1206), 750 11.1 / 28.2 / 52.0 (0.1190), 1000 **11.3** / 28.3 / **53.0** (0.1185).
Same set: 1.7B base 3.8, 1.7B hard RL 8.3 @180 (running), 30B teacher 62.5. KL to the 30B teacher stays ~1.6x the 4B student's (0.073).
Math suite, 30B hard RL -> 1.7B step 500 (sequential, ~1h40): easy 61.1 / 93.0, medium 24.1 / 77.7, hard 11.2 / 50.0, GSM8K 78.7 / 97.1,
MATH500 61.8 / 88.6, AIME25 4.8 / 26.7, AIME26 2.1 / 26.7 -- at half the steps it matches the medium-teacher step-1000 student (better
pass@16 on medium/hard/AIME, ~1-3 pts lower mean on easy/medium/GSM8K).

---

## 2026-10-09 — Qwen3-1.7B-Base medium + hard DAPO RL LAUNCHED (2 GPUs each, borrowing off, 600 steps)

Same recipe as the 4B / 30B Qwen runs (GRPO n=16, bsz 64 / mini 32, lr 1e-6, 8k responses, val mean@16 every 10 steps, early stopping
patience 5 with a 1-point miss tolerance incl. the initial validation), max 600 steps. New `QWEN_SIZE=1.7b` layout (738f26d4):
Qwen/Qwen3-1.7B-Base@ea980cb0, FSDP2 DP2 (no offload) + vLLM DP2 (TP 1, 24 GiB KV), Qwen3DecoderLayer wrap; launcher gained
`ALLOW_BORROWING=false`. `QWEN_SIZE=1.7b BAND=<b> ALLOW_BORROWING=false TOTAL_TRAINING_STEPS=600 MAX_RELAUNCHES=200 FAILURE_BACKOFF_SECONDS=3600
MAX_FAILURE_BACKOFF_SECONDS=3600 bash start_qwen3_30b_a3b_medium_rl_supervisor.sh` -> tmux rl-q3-1p7b-rl-{med,hard}; jobs
job_db4g91bmjdjg07lcrs2g (medium) / job_db4g91bmjdjg088cejmg (hard), p5.48xlarge:2. Checkpoints
s3://scale-ml/genai/rl-distill/qwen3-1.7b-base-rl-full-checkpoints/qwen30b-<band>-es5, best_hf under .../qwen3-1.7b-base-rl/qwen3-1.7b-<band>-es5/.
**Hard DONE 2026-10-10 13:08Z** (max steps 600, never early-stopped; ~2.2 min/step): hard-val mean@16 3.8 (step 0) -> 7.7 (110) -> 9.0 (250)
-> 10.9 (340) -> 12.3 (430) -> best **12.6 @ 550**, 12.2 at 600. best_hf (step 550) + run_outcome verified on S3; the trailing wandb teardown
ConnectionResetError is harmless (RUN_DONE rc=0). Beats both 1.7B hard distillations (30B RL -> 1.7B 11.3, 4B RL -> 1.7B 11.9).
**Medium DONE 2026-10-10 14:42Z** (max steps 600, never early-stopped): medium-val mean@16 9.1 (0) -> 14.0 (30) -> 20.25 (70) -> 25.1 (160)
-> 28.4 (250) -> 31.8 (380) -> best **33.8 @ 520**, 32.4 at 600. best_hf (step 520) + run_outcome verified on S3 (RUN_DONE rc=0).
Beats both 1.7B medium distillations (30B RL -> 1.7B 25.9, 4B RL -> 1.7B 28.6). Final Qwen3 direct-RL vs distillation (val mean@16):
4B: RL 65.8 / 41.2 vs best distill (30B teacher) 52.2 / 34.4; 1.7B: RL 33.8 / 12.6 vs best distill (4B teacher) 28.6 / 11.9 (medium / hard).

---

## 2026-10-09 — Qwen3-30B-A3B hard RL FINISHED (early stopping @500 = max steps)

`q3-30b-rl-hard` (job_db38lnjmjdjg088cefb0, ckpt-fix relaunch from 195) stopped at step 500, which was both the step cap and the 5th
consecutive miss: best val mean@16 **0.6252 @ step 410**; 490 scored 0.603, 500 scored 0.611. run_outcome early_stopping / final 500 /
best 410; best_hf (step 410) + _REMOTE_COMPLETE verified on S3 (s3://scale-ml/genai/rl-distill/qwen3-30b-a3b-base-rl/qwen3-30b-a3b-hard-es5/).
The 30B-hard -> 4B distill below already uses this step-410 checkpoint as its teacher.

---

## 2026-10-09 — Best Qwen3-30B-A3B *hard* RL ckpt (step 410, still training) -> Qwen3-4B-Base: traces + distill + hard-val eval LAUNCHED

User request: same pipeline as the medium one, from the current best 30B hard checkpoint (val mean@16 0.6252 @ step 410; the RL run keeps
going to 500), borrowing OFF. Spec q30bh-hard (teacher s3 .../qwen30b-hard-es5/global_step_410/actor/huggingface, hard band 3000 q x 16 +
300 val q x 1, TP2 x 2 engines) -> 4B distill (same recipe, ckpt every 250) -> n=16 eval on the hard validation split (the RL hard val set).
Supervisor `TEACHER_SPEC=q30bh-hard ALLOW_BORROWING=false bash start_qwen3_30bm_to_4b_distill_supervisor.sh` (tmux rl-q3-30bh-dist-4b).
Outputs: traces s3://scale-ml/genai/rl-distill/qwen3-30b-rl-traces-topk128-v1/q30bh-hard/, ckpts .../qwen3-30b-rl-distill-ckpts-v1/q30bh-hard-to-q4b-bs128-s1000-lr2e-6/,
evals .../qwen3-30b-rl-distill-evals-v1/q30bh-hard-to-q4b-bs128-s1000-lr2e-6/step_*/summary.json. References on the hard val set: 4B base
(RL step 0) 8.6, 4B hard RL best 41.2 (@560, still running), 30B hard teacher 62.5 (@410).
**Stage 1 DONE 2026-10-09 11:38Z:** bundle VALID, 48,300 rows / 143.2M response tokens (~2,970 tokens/response, 2.5x medium).
Moved to 8 GPUs, then cut over mid-run (06:0xZ) from TP2 x 4 to TP1 x 8 engines with `--pin-engine-identity` so the 24 finished TP2 shards
were kept; TP1 ran ~1,000-1,100 tok/s per GPU (vs ~435 per GPU at TP2), train split 94 shards done 11:17Z, validation split 11:24Z,
parallel bundle validation (16 procs) 14 min. Only incident: vLLM engine-init race (status 2) on 4/8 workers at the cutover and 1/8 at the
validation split, each self-healed by the supervisor's retry (per-worker caches + staggered start fix it for future pods, e67c511d).
Stage 2 (4B distill, 8 GPUs) started 11:38Z.
**DONE 2026-10-09 16:16Z** (job COMPLETED). Distill: 1000 steps at ~11 s/step (8 GPUs), val KL 0.1415 (step 10) -> 0.0813 (100) -> 0.0765 (250)
-> 0.0741 (500) -> 0.0731 (750) -> 0.0727 (1000). Hard-val eval (300 q x 16, temp 1, 8192 tok, strict boxed):

| student step | mean@16 | pass@2 | pass@4 | pass@8 | pass@16 | pass^4 | pass^16 | boxed | trunc | mean len |
|---|---|---|---|---|---|---|---|---|---|---|
| 250 | 29.5 | 44.4 | 60.2 | 73.7 | 83.0 | 6.4 | 1.7 | 99.5% | 0.1% | 2958 |
| 500 | 32.7 | 48.0 | 63.1 | 75.4 | 84.0 | 7.9 | 1.7 | 99.5% | 0.1% | 3116 |
| 750 | 32.3 | 47.5 | 63.0 | 76.1 | 85.3 | 8.2 | 2.0 | 99.6% | 0.1% | 3127 |
| 1000 | **34.4** | 49.7 | 64.7 | 77.3 | 86.7 | 9.5 | 2.3 | 99.8% | 0.0% | 3033 |

Same set, same metric (mean@16): Qwen3-4B-Base 8.6, **4B distilled from 30B hard RL 34.4**, 4B hard RL best 41.2 (@560), 30B hard RL teacher
62.5 (@410). Recovers ~48% of the base->teacher gap (medium: ~57%), ~7 pts below direct 4B RL; unlike medium it still rises to step 1000.

---

## 2026-10-08 — Qwen3-4B-Base medium RL FINISHED (400 -> 600 extension early-stopped @590)

`q3-4b-rl-med` (resumed from step 400 with Adam + data cursor) early-stopped at step 590 (5 consecutive misses after the best):
best val mean@16 **0.6581 @ step 510** (was 0.644 @350 / 0.649 @440); 590 scored 0.611. best_hf (step 510) + run receipts verified
on S3 (s3://scale-ml/genai/rl-distill/qwen3-4b-base-rl/qwen3-4b-medium-es5/; the step-400 best is kept under best_hf_at_step400/).
The trailing wandb teardown ConnectionResetError is harmless (run synced; RUN_DONE rc=0).

---

## 2026-10-08 — Best Qwen3-30B-A3B medium RL ckpt (step 320) -> Qwen3-4B-Base: traces + distill + medium-val eval LAUNCHED

User request: distill the best 30B medium RL checkpoint into 4B and eval on the medium val set, normal protocol. One 4-GPU ScaleTrain job
(`run_qwen3_30bm_to_4b_distill_st.sh`, supervisor `start_qwen3_30bm_to_4b_distill_supervisor.sh` -> tmux rl-q3-30bm-dist-4b, EKS, borrowing):
1. traces: spec q30bm-medium (teacher = s3 .../qwen3-30b-a3b-base-rl-full-checkpoints/qwen30b-medium-es5/global_step_320/actor/huggingface),
   3000 train q x 16 + 300 val q x 1, top-128, 2 vLLM engines x TP 2, per-shard S3 mirror -> s3://scale-ml/genai/rl-distill/qwen3-30b-rl-traces-topk128-v1/q30bm-medium/
2. distill into Qwen3-4B-Base@906bfd4b (STUDENT=q4b, Qwen3DecoderLayer wrap): §9 recipe (bs 128, 2e-6 -> 2e-7, 100 warmup, 1000 steps, val KL
   every 10) with the 26bd/12br micro-batching (4 seqs / 8192 cap, KL chunk 4096); permanent S3 checkpoint + HF export every 250 steps ->
   s3://scale-ml/genai/rl-distill/qwen3-30b-rl-distill-ckpts-v1/q30bm-medium-to-q4b-bs128-s1000-lr2e-6/
3. eval of steps 250/500/750/1000 on the medium validation split (300 q = the RL val set), Qwen band-eval protocol (n=16, temp 1, 8192
   tokens, strict boxed math_verify = the RL reward) -> mean@16 / pass@k / pass^k at s3://scale-ml/genai/rl-distill/qwen3-30b-rl-distill-evals-v1/.../step_*/summary.json.
   References on the same set/metric: 30B teacher 75.75 (RL val @320), 4B RL best 65.8 (@510, still running), 4B base 21.0 (RL step 0).
All three stages resume after preemption (S3 shards / S3 checkpoints / per-step eval markers).
**Stage 1 DONE 2026-10-08 18:15Z:** bundle VALID, 48,300 rows / 57.0M response tokens (~1,180 tokens/response; trace gen 07:21-16:52Z
uninterrupted after a broken-node day: i-0dc001458af0d6a38 rejected every 4-GPU pod until ~05:40Z; one borrowing preemption was misreported
COMPLETED -> supervisor --completion-marker-s3-uri). Stage 2 (4B distill, 4 GPUs) started 18:15Z.
**DONE 2026-10-08 21:24Z** (receipts verified). Distill: 1000 steps at ~9 s/step, val KL 0.0808 (step 10) -> 0.0495 (100) -> 0.0469 (250)
-> 0.0460 (500) -> 0.0456 (750) -> 0.0455 (1000), i.e. flat after ~250. Medium-val eval (300 q x 16, temp 1, 8192 tok, strict boxed):

| student step | mean@16 | pass@2 | pass@4 | pass@8 | pass@16 | pass^4 | pass^16 | boxed | trunc | mean len |
|---|---|---|---|---|---|---|---|---|---|---|
| 250 | 48.8 | 65.0 | 78.5 | 87.3 | 92.7 | 20.2 | 9.0 | 99.6% | 0.1% | 1253 |
| 500 | 51.9 | 68.0 | 81.2 | 90.0 | 95.0 | 23.4 | 11.0 | 99.6% | 0.3% | 1252 |
| 750 | 51.5 | 67.1 | 79.8 | 88.1 | 93.3 | 23.6 | 10.3 | 99.8% | 0.1% | 1252 |
| 1000 | **52.2** | 68.2 | 81.0 | 89.4 | 93.3 | 23.6 | 9.0 | 99.6% | 0.1% | 1244 |

Same set, same metric (mean@16): Qwen3-4B-Base 21.0 (RL step 0), **4B distilled from 30B-RL 52.2**, 4B RL best 65.8 (@510), 30B RL teacher
75.75 (@320). Distillation recovers ~57% of the base->teacher gap but stays ~14 pts below direct 4B RL; most of the gain lands by step 250.

---

## 2026-10-08 — Qwen3-30B-A3B medium RL FINISHED (early stopping @420); 4B hard resume moved to GKE

`q3-30b-rl-med` early-stopped at step 420 (5 consecutive validations > 1 point below the best; 360-420 after the ckpt-fix relaunch):
best val mean@16 **0.7575 @ step 320**; run_outcome early_stopping / final 420 / best 320, best_hf + receipts verified on S3
(s3://scale-ml/genai/rl-distill/qwen3-30b-a3b-base-rl/qwen3-30b-a3b-medium-es5/). 4B hard 400->600 extension moved to GKE at the user's
request (e9b1136c: ST_CLUSTER=gke passthrough, NCCL AF_INET on GKE): job_db3e9nsf8c4g07jroe1g (a3.megagpu.8g:4), supervisor
`.scale_train_supervisors/q3-4b-rl-hard-20261008-gke`; first GKE launch of this code -- S3 access / log capture unverified at launch.

---

## 2026-10-08 — Qwen3-4B-Base hard-band RL FINISHED (max steps 400)

`q3-4b-rl-hard` reached its 400-step cap at 00:02Z (not early-stopped): best val mean@16 **0.3819 @ step 390** (0.371 @ 400, 1 miss);
completion receipts verified by the supervisor; best_hf under s3://scale-ml/genai/rl-distill/qwen3-4b-base-rl/qwen3-4b-hard-es5/.
**Extended to 600 steps (user, 00:30Z 10-08)** as for 4B medium: run_complete.json -> run_complete.step400.json, best_hf copied to
best_hf_at_step400/, best_hf/_REMOTE_COMPLETE.json removed; supervisor `.scale_train_supervisors/q3-4b-rl-hard-20261008` (TOTAL_TRAINING_STEPS=600,
same ES rule, same W&B id) resumes the step-400 permanent checkpoint (Adam + data cursor + ES state). First pod rejected by a bad node
("GPU is lost" at admission); supervisor auto-relaunches after its 900 s backoff.
**4B hard 400 -> 600 DONE 2026-10-09 06:29Z** (max steps, receipts verified): best val mean@16 **0.4117 @ step 560** (was 0.3819 @390 before
the extension; 0.4096 @440, 0.4098 @550); step 600 scored 0.362. best_hf (step 560) on S3; the step-390 best kept under best_hf_at_step400/.

---

## 2026-10-07 — Qwen3-30B-A3B RL: checkpoint-overhead fix + relaunch to 500 steps

Measured share of wall-clock spent checkpointing: 30B medium 34%, 30B hard 29%, 4B hard 6%, 4B medium 4% (30B: rolling save at
every step-5 ~8 min = 2.5 local + ~5 upload; permanent every 10 ~12 min incl. HF export + vLLM sleep/wake; 366-427 GB each).
Fixes (958bb6f9): (1) ROLLING_CHECKPOINT_ENABLED=False -> permanent saves every 10 only; (2) ASYNC_CHECKPOINT_UPLOAD=True ->
dapo_ray_trainer uploads each checkpoint on a background thread, joined before the next save and before the run outcome (S3
commit marker last, so preemption mid-upload falls back to the previous step). Validation can't overlap the local save (both
need vLLM's GPU memory in opposite states; ES state saved in the checkpoint must include that step's validation); the upload
overlaps the next steps instead. Expected 30B overhead ~10%. Cutover (`cutover_qwen3_30b_ckptfix.sh`, detached): medium at
permanent step 350 (best 0.7575 @320, 1 miss; job_db38bg4f8c4g08flbe70), hard cut over early at the user's request from rolling step 195
(best 0.5154 @190; job_db38lnjmjdjg088cefb0) -> new supervisors `.scale_train_supervisors/q3-30b-rl-{med,hard}-20261007-ckptfix/`,
TOTAL_TRAINING_STEPS=500, same S3 prefixes / W&B ids, exact resume (Adam + data cursor + ES state). 4B runs unchanged.

---

## 2026-10-06 — Qwen3 medium-band DAPO RL LAUNCHED: 30B-A3B (8 GPUs) + 4B (4 GPUs), ScaleTrain borrowing

Supervisors `rl-q3-30b-rl-med` / `rl-q3-4b-rl-med` (+ `ckpt-janitor-*`), state `.scale_train_supervisors/q3-{30b,4b}-rl-med-20261006/`;
`start_qwen3_30b_a3b_medium_rl_supervisor.sh` (`QWEN_SIZE=4b` for 4B: FSDP2 DP4, vLLM DP4 TP1, no offload, no R3). W&B ids
`q3-30b-a3b-medium-es5-s42-v1`, `q3-4b-medium-es5-s42-v1`. Launch fixes on the way: VERL_FSDP2_LOCAL_LOAD per family (b9a57b31,
30B untied); torchcodec 0.15.0 pin (a9400d35/4467c8a9, PyPI 0.17 broke `import vllm` on cu129 pods); vLLM parked during checkpoint
saves (0c32176b) -- BOTH runs OOMed at their first permanent (HF-export) save at step 10 with vLLM awake after validation (63.75 /
66.15 GiB of 79 on GPU 0); after the fix both step-10 permanent saves completed. Step 0 -> 10 val mean@16: 30B 31.1 -> 32.8, 4B 21.0
-> 22.1 (30B val matches the teacher-band expectation 31.3). 30B: ~250 s/step (gen 80 / old-logprob 32 / update 113 / sync 16), R3
route agreement 98.6%, aux_loss 12.6 (balanced 8), 0.3% clipped; rolling ckpt 366 GB: local 2.5 min + upload 5.2 min (1.2 GB/s);
restore 17 min (0.36 GB/s download); permanent save ~13 min. 4B: ~150 s/step, 2.6% clipped, 48 GB checkpoints.

---

## 2026-10-06 — Qwen3-30B-A3B-Base medium-band DAPO RL: PREPARED, NOT LAUNCHED

Gemma 4 26B-A4B recipe (GRPO n=16, bsz 64 / mini 32, lr 1e-6 + 20 warmup, token-mean, clip 0.2/0.28, 8k + 2k overlong,
token TIS 2.0, val every 10 on the 300 x16 medium validation split, early stop patience 5 on mean@16, 400 steps max) on the
Qwen3-30B medium band (train 3,000 / val 300 of the new HF dataset; prompt = teacher's 0-shot ChatML + boxed instruction,
verified identical to the 30B sampler's prompt for all 3,300 questions). One p5 node, borrowing on, priority high.
Files: `scale_train/launch_qwen3_30b_a3b_medium_rl.sh`, `scale_train/start_qwen3_30b_a3b_medium_rl_supervisor.sh`
(supervisor + rolling-checkpoint janitor), `data/prepare_deepscaler_qwen3_30b_difficulty_rl_data.py`; the Gemma 4 run-file
gained a `Qwen/Qwen3-30B-A3B-Base` branch (Qwen3MoeDecoderLayer, qwen3 jinja, stop ids 151645/151643/151644 + "\nHuman:" /
"\nuser\n" via new `VERL_ROLLOUT_EXTRA_STOP_TOKEN_IDS` and `\n` escapes in `VERL_ROLLOUT_EXTRA_STOP`).
Deltas vs Gemma: GEN_TP=2, KV 12 GiB/GPU, MAX_ACTOR_CKPT_TO_KEEP=2. Update (same day): R3 router replay added for Qwen3-MoE
(`verl/models/transformers/qwen3_moe_router_replay.py`, CPU tests exact on native routes) and enabled; early stopping
`EARLY_STOPPING_MISS_TOLERANCE=0.01` (a miss = more than 1 point below the best; 5 consecutive misses stop; within 1 point
resets); rolling checkpoint every 5 steps, permanent every 10. MoE router metrics (monitoring only, not in the loss) on W&B as
`actor/moe/{aux_loss,z_loss,router_entropy,max_expert_load,max_expert_load_worst_layer,min_expert_load,dead_expert_frac,
r3_route_agreement}` from the actor-update forwards (padding masked, layer-averaged; aux_loss = top_k = 8 when balanced).
Checkpoints (original plan, superseded): rolling S3 slot after every step (~366 GB: fp32 shards + Adam) + permanent every 10; full_checkpoint_s3.py now
transfers files in parallel (16 files x 8 parts; devbox test 1.12 GB/s vs 0.69 single-file, devbox NIC-bound). Local
DRY_RUN composed the config end to end. Unvalidated on GPUs: memory layout, step time, checkpoint upload time on a pod.
S3: `s3://scale-ml/genai/rl-distill/qwen3-30b-a3b-base-rl{,-full-checkpoints}/…`; W&B id q3-30b-a3b-medium-es5-s42-v1.

---

## 2026-10-06 — HF dataset `JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k` (public)

Replica of `JWei05/DeepScaleR-Easy-Medium-Hard-Gemma-26B-PT-10k` with Qwen3-30B-A3B-Base (n=8 run above) as the teacher:
hard = 1/8, medium = 2-3/8, easy = 4-8/8 (pools 6,440 / 9,315 / 13,859); 3,300 per band by SHA-256 rank (seed 42), then
300 validation / 3,000 train (seed 43); same verl schema, manifest and README layout. Builder
`data/build_deepscaler_qwen3_30b_difficulty_dataset.py` (copy of the Gemma builder with teacher constants swapped);
grade source `/mnt/efs/jasonwei/verl/data/deepscaler_qwen3_30b_a3b_base_n8_dedup_v2_20261005/questions_with_current_rl_grades.parquet`
(sha 84965510…, also in the 30B S3 prefix); Hub commit be4dcd8b. Rows hold the plain problem (as in the Gemma version);
the teacher's 0-shot instruction is in `extra_info.teacher_prompt_instruction` and must be appended at tokenization.
Not the same questions as the 2026-10-05 300-q band eval sets (those used easy = 4-7/8 and a numpy RNG draw).

---

## 2026-10-05 — Qwen3-1.7B/4B-Base on 8B- and 30B-defined difficulty bands (n=16)

Bands from each teacher's own strict k/8 on full DeepScaleR: easy 4-7/8, medium 2-3/8, hard 1/8; 300 random questions
per (teacher, band), seed 42 (`data/build_qwen3_teacher_band_sets.py`; sets at
`s3://scale-ml/genai/rl-distill/qwen3-deepscaler-samples/band_sets/`). Students sampled with the identical protocol
(n=16) on ScaleTrain job `job_db1qvfpmen9g08cv9ih0` (4 GPUs, borrowing; `scale_train/run_qwen3_band_evals_st.sh`, ~37
min; a local attempt failed because other users' jobs held 72+ GiB on 7/8 GPUs). Strict grading
(`data/grade_band_eval_samples.py`, `data/summarize_qwen3_band_evals.py`); outputs + grades + `band_table.md` under
`.../qwen3-deepscaler-samples/band_evals/`. Teacher mean@8 is selection-biased (the sets were picked with those samples).

| set | teacher mean@8 | 1.7B mean@16 | 1.7B pass@16 | 4B mean@16 | 4B pass@16 |
|---|---|---|---|---|---|
| 8B easy | 64.6 | 29.2 | 88.3 | 39.4 | 98.3 |
| 8B medium | 30.5 | 11.7 | 63.7 | 21.2 | 90.7 |
| 8B hard | 12.5 | 4.0 | 37.7 | 9.4 | 68.0 |
| 30B easy | 65.9 | 26.2 | 84.3 | 34.7 | 97.3 |
| 30B medium | 30.6 | 8.3 | 54.3 | 16.6 | 82.0 |
| 30B hard | 12.5 | 3.7 | 35.7 | 7.6 | 58.3 |

pass^k (all k correct, C(c,k)/C(n,k)): pass^4 = 1.7B 2.7/0.4/0.0, 4B 4.6/0.9/0.1 on 8B easy/medium/hard and 1.7B 3.0/0.2/0.0, 4B 3.3/0.4/0.0 on 30B easy/medium/hard; pass^16 = 0 everywhere (best question 14/16; only 4-17 of 300
questions per set have all 16 samples boxed). Boxed ~74-78% for both students (teachers 88-89%), truncation 1-3%. 30B-defined bands are harder for both students
than 8B-defined bands at equal teacher accuracy (30B solves questions the 8B and smaller models don't).

---

## 2026-10-04 — Qwen3 base family chosen; Qwen3-8B-Base DeepScaleR sampling (n=8) on ScaleTrain

Switched the controlled student/teacher study to the Qwen3 Base family (1.7B / 4B / 8B; same 36T pretraining tokens
per the Qwen3 report). First job: Qwen3-8B-Base on the full deduplicated DeepScaleR set (38,796 questions,
`deepscaler_it_gen_dedup_v2.parquet`), 8 samples/question, temp 1.0, top_p 1.0, 8192 max response tokens, 0-shot native
ChatML prompt + "Please reason step by step, and put your final answer within \\boxed{}." (bare question boxed only 54%
in a smoke test, with Python-program/Chinese drift; the instruction gives ~87-89% boxed). Stops: `<|im_end|>` token id
plus plain-text "\\nHuman:" / "\\nuser\\n" turn starts. ScaleTrain 4 GPUs (borrowing, high), DP4 via
`scale_train/run_deepscaler_samples_st.sh` (S3-resumable chunk parquets, supervisor relaunch). Bugs fixed before the
real run: untracked generator not shipped; image .venv flash_attn.cute crash (pin TRITON_ATTN); `${VAR:-...}` default
mangled `\\boxed{}` to `\\boxed{.}`. First 1,024 questions: 89% boxed, strict mean@8 28.9%, pass@8 70.8%.
Output: `s3://scale-ml/genai/rl-distill/qwen3-deepscaler-samples/qwen3-8b-base-0shot-qwenmath-n8-8k/` (`all.parquet`,
`RUN_COMPLETE.json`). **Done 2026-10-05 05:05 UTC.** One prompt (source_index 32326, 3,320 tokens) exceeded the original 2048
prompt cap; cap raised to 4096 (resume accepts raised caps). Final strict (boxed-only) grading, 38,796 q x 8:
mean@8 28.52%, pass@8 71.10%, boxed 89.0%; per-question k/8 = 0: 28.9%, 1: 18.8%, 2: 13.4%, 3: 10.6%, 4: 8.9%, 5: 7.8%,
6: 6.2%, 7: 3.9%, 8: 1.4%. Lenient grading (whole-output extraction) agreed to within 0.3 pt; strict kept.
Qwen3-30B-A3B-Base (TP2 x DP2, same protocol) auto-launched 05:06 UTC, **done 10:22 UTC** ->
`.../qwen3-30b-a3b-base-0shot-qwenmath-n8-8k/`: strict mean@8 33.91%, pass@8 76.33%, boxed 87.7%, mean response 985
tokens; k/8 = 0: 23.7%, 1: 16.6%, 2: 12.6%, 3: 11.4%, 4: 10.0%, 5: 9.5%, 6: 8.0%, 7: 5.9%, 8: 2.3%. Per question vs 8B:
30B higher 42.5%, equal 33.5%, lower 24.0%; 4,570 solved only by 30B, 2,541 only by 8B; corr(k) 0.744.
30B response lengths (tokens; strict per-sample grades re-derived 2026-10-06 -> `grades_strict.parquet` in the same prefix):
all samples mean 985 / median 675 / std 1171 / p99 7574, 0.87% hit 8192; medium band (30B k=2-3, 9,315 q) mean 1026 /
median 725 / std 1128, 0.70% hit 8192 (correct samples 0.13%, incorrect 0.95%), 1.27% exceed 6144 (Gemma 4 RL's
overlong-penalty onset); ~60% of capped samples end in a low-entropy repetition loop (zlib tail ratio < 0.25).

---

## 2026-09-16 — devbox-008 restart backup

Infra is stop/starting devbox-008 (erases `/opt/dlami/nvme` = `/tmp` and `/dev/shm`). Everything of ours on `/tmp` that had no S3/Hub copy
was synced to `s3://scale-ml/genai/rl-distill/devbox-008-backup-20260916/` (≈62 GB): `gemma4_12bd_evals/passk`, `gemma4_distill_study_eval/results`,
`gemma4_e4b_val32`, `gemma4_stk50_kl`, `local_eval_raw`, `gemma4_distill_views`, `jasonwei_hf_stage/onpolicy_stk_step50`, the paper draft
(`tmax-research.*/paper`, `paper.tar`), two eval jsonl dumps and the local 12B-resume logs. Not uploaded (recoverable elsewhere): 26B checkpoint
copies (S3), Hub staging dirs (uploads finished), trace bundles (S3), HF/vLLM caches, agent scratch. `local_eval_models` (569 GB of Qwen2.5-3B
GRPO eval exports) was left for the user to decide. `/dev/shm` held only 238 MB of ours. The local venv `/tmp/.venv-gemma4` is rebuilt by
`setup_env_gemma4.sh` + `rl-distill-scripts/utils/patches/`. GitHub `main` pushed through `dd6647dc`.

## 2026-09-14 — 12B distilled RL (medium) finished
- `g4-12b-distill-rl-med` (RL on top of the E4B-base→12B off-policy distilled student, DeepScaleR medium, seed 42, ES patience 5): early stopping at step 240, best val mean@16 **0.497 @ step 190** (from ≈0.08 at step 0). Best HF snapshot + receipt on S3 (`gemma4-12b-from-e4bbase-distill-rl/gemma4-12b-medium-from-e4bbase-distill-es5/best_hf/`). Details: docs/GEMMA4_RESULTS.md (was DISTILLATION_EXPERIMENTS.md §9.0).
- On-policy distillation take 3 (student-top-128 reverse KL + tail bucket) running: job_dajtd33ns19g0896plog, step 40+, no flattening so far (§9.0f). Plain student-top-k run (take 2) collapsed by step 150 and was cancelled; its step-50 results stand (§9.0e).

## 2026-09-13 — Hugging Face Hub cleanup (user request)

**Rule:** delete model repos last modified before 2026-07-30 (datasets untouched; repos created before but modified after the cutoff kept); the two Gemma 4 `4of4strict-seed42` RL repos (2026-07-27/28) were explicitly kept. 37 repos deleted (irreversible), 77 model repos remain.

Earlier the same day: `JWei05/Distill-gemma4-e4b-base-medium-to-{12b,26b}-base` pruned to `step_001000` with the other steps' LFS blobs purged (0.47 TB + 1.01 TB); their `step_001000` exports copied to `s3://scale-ml/genai/rl-distill/gemma4-e4b-base-distill-final-exports/`.

Deleted repos (several are still referenced by legacy Gemma 3 launch/eval scripts, which now point at nothing):

- `JWei05/dapo-gemma3-1b-pt`
- `JWei05/gemma3-4b-pt-sft-nemotron-cascade2-16k`
- `JWei05/gemma3-4b-pt-sft-distill-from-27b`
- `JWei05/gemma3-4b-pt-sft-distill-from-12b`
- `JWei05/dapo-gemma3-4b-pt-sft-nc2-16k`
- `JWei05/gemma3-1b-pt-sft-distill-from-4b`
- `JWei05/gemma3-1b-pt-sft-distill-from-12b`
- `JWei05/gemma3-1b-pt-sft-distill-from-27b`
- `JWei05/gemma3-1b-pt-onpolicy-distill-from-dapo4b-step60`
- `JWei05/gemma3-1b-pt-onpolicy-distill-from-dapo12b-step80`
- `JWei05/gemma3-1b-pt-onpolicy-distill-from-dapo27b-step80`
- `JWei05/gemma3-4b-pt-onpolicy-distill-from-dapo12b-step80`
- `JWei05/gemma3-4b-pt-onpolicy-distill-from-dapo27b-step80`
- `JWei05/gemma3-4b-pt-moe-2e-top1-sft-16k`
- `JWei05/gemma3-4b-pt-moe-4e-top1-sft-16k`
- `JWei05/dapo-gemma3-4b-pt`
- `JWei05/gemma3-4b-pt-sft-distill-from-27b-rl-step40-seed43`
- `JWei05/gemma3-4b-pt-sft-distill-from-12b-rl-step20-seed43`
- `JWei05/gemma3-4b-pt-sft-distill-from-27b-rl-step40-seed43-all33296-n4`
- `JWei05/gemma3-4b-pt-sft-distill-from-12b-rl-step20-seed43-all33296-n4`
- `JWei05/qwen35-9b-swe-save-smoke`
- `JWei05/Qwen3-4B-Instruct-2507-Scalar-Critic`
- `JWei05/DAPO-Gemma3-4B-PT-RL-DAPO17k`
- `JWei05/Qwen3-4B-Instruct-2507-Hybrid-Scalar-Reasoning-Critic`
- `JWei05/Qwen3-4B-Instruct-2507-Reasoning-Critic`
- `JWei05/Qwen2.5-3B-Instruct-DeepScaleR-Canonical-Critic`
- `JWei05/dapo-gemma3-4b-pt-moe-2e-megatron-rl`
- `JWei05/DAPO-Gemma3-1B-PT-FewShotMath-seed43`
- `JWei05/DAPO-Gemma3-1B-PT-FewShotMath-seed44`
- `JWei05/DAPO-Gemma3-1B-PT-FewShotMath-seed42`
- `JWei05/DAPO-Gemma3-4B-PT-FewShotMath`
- `JWei05/DAPO-Gemma3-4B-PT-FewShotMath-seed43`
- `JWei05/DAPO-Gemma3-1B-PT-DeepScaleR`
- `JWei05/DAPO-Gemma3-4B-PT-DeepScaleR`
- `JWei05/DAPO-Gemma3-1B-PT-DeepScaleR-4of4-seed42`
- `JWei05/DAPO-Gemma3-1B-PT-DeepScaleR-4of4-seed43`
- `JWei05/DAPO-Gemma3-1B-PT-DeepScaleR-4of4strict-seed42-local`

---

## 2026-08-06 — Borrowing-enabled extra runs have durable full-checkpoint recovery

Three high-priority borrowing jobs were submitted: 12B Medium
`job_d9qhmp5cufhjo4csicv0`, E4B Medium `job_d9qhmp55herl6oiqnf6g`, and the
four-GPU E2B Easy continuation `job_d9qhpj55herl6oiqnf70`. All three were
accepted and initially `QUEUED` with no worker pod. Dedicated tmux supervisors
monitor pod phases and relaunch a failed/preempted attempt.

Every new step-20 checkpoint is uploaded to a run-specific S3 prefix with
model, Adam, scheduler/RNG extras, and `data.pt`; a completion marker is written
last and only manifest-complete checkpoints are restored. The old E2B Easy
step-200 full checkpoint was lost with its pod's `/tmp`, and the HF export is
weights-only, so its first extra-100-step attempt necessarily uses fresh Adam
plus a deterministic 200-batch dataloader fast-forward. Subsequent resumes are
exact after the first new full checkpoint. Focused checkpoint/recovery tests
pass (`4 passed`) and Ruff passes.

---

## 2026-08-05 — Repaired 12B production startup and step 1 passed

Replacement 12B production job `job_d9pibql5heri67n90crg` waited on its pinned
guaranteed-quota H100 node until 15:48 UTC, then started with zero pod restarts.
All eight vLLM servers initialized and the repaired text-only FSDP-to-vLLM sync
passed the exact point where the predecessor failed on
`embed_vision.pos_embedding`. W&B run `8t55mm42` started and the full initial
validation completed at 18.7375% in-distribution, 46.7887% GSM8K, and 16.7500%
MATH500.

The first real 12B optimizer update then completed in 824.7 seconds. Gradient
norm was finite at 12.94; token-TIS truncation was `9.9419e-06`; PPO ratio
metrics were present; and reward groups were 40/64 mixed, 24/64 all zero, and
0/64 all one. Generation took 90.8 seconds, old-log-probability computation
87.0 seconds, actor update 640.3 seconds, and weight synchronization 3.2
seconds. The repaired 12B verl path is therefore proven through step 1; its
required step-20 checkpoint/export remains under continuous monitoring.

Step 2 subsequently completed in 793.1 seconds and included an actual
8,192-token response. Gradient norm remained finite at 13.42, TIS truncation
was `8.3494e-06`, PPO ratio clipping was nonzero, and the pod still had zero
restarts. Reward groups were 35/64 mixed, 29/64 all zero, and 0/64 all one.

---

## 2026-08-05 — E4B production passed step-20 checkpoint/export

Replacement E4B production job `job_d9pht75cufhik662291g` completed step 20,
saved `global_step_20`, uploaded a new full HF export, completed the scheduled
in-distribution/GSM8K/MATH500 validation, and continued through step 21 with
zero pod restarts. The new HF commit is
`f5993c209242fca83cf42d271c9122763f18da78`; its `step_000020` tree contains
seven files totaling 17,366,959,359 bytes, including the 17,334,775,284-byte
`model.safetensors`. Step-20 validation reached 22.425% in-distribution,
50.634% GSM8K, and 20.425% MATH500. Token TIS, PPO ratio, and reward-group
metrics remained present; step 20 reported 37/64 mixed groups, 24/64 all zero,
and 3/64 all one.

---

## 2026-08-05 — Packed E2B production passed step-20 checkpoint/export

Both four-GPU children of `job_d9phvft5herivi4ihheg` completed the scheduled
step-10 in-distribution/GSM8K/MATH500 sweep and continued training. Easy changed
from 5.4125% to 5.7625% in-distribution, 7.7765% to 8.0797% on GSM8K, and
4.5625% to 5.0125% on MATH500. Medium changed from 3.2125% to 3.4000%
in-distribution and 8.1014% to 8.5888% on GSM8K; MATH500 was effectively flat
at 4.6875% versus 4.6500%.

Medium step 8 logged a non-finite pre-clip gradient norm while every loss,
rollout-correction, PPO-ratio, and reward metric remained finite. The active
FSDP engine's anomaly guard zeroed the gradients and skipped that optimizer
update, so weights were not corrupted. Steps 9 and 10 then completed with
finite gradient norms 5.19 and 5.29, respectively, including an 8,192-token
response at step 9. Easy continued through step 11 with finite metrics.

Both children later completed step 20, ran the second scheduled validation,
saved the local checkpoint, and uploaded a new full HF export. Easy's new commit
is `9ce950247f3e9e56df942f397b668a87a8dccb60`; Medium's is
`f329ac40b18154b4f46171145e31cb19eed008f4`. Each `step_000020` export has seven
files totaling 11,084,114,210 bytes, including the 11,051,930,326-byte
`model.safetensors` plus tokenizer, processor, config, generation config, and
chat template. Easy step-20 validation reached 6.3375% in-distribution, 10.0292%
GSM8K, and 5.8750% MATH500. Medium reached 3.7625%, 8.9028%, and 5.2125%,
respectively. Easy continued through step 21 after the save.

Both packed children subsequently reached step 40 and produced another full
HF export. Easy commit `a87df6d5c09abca1795fbbaf9089748b317b59f3`
landed at 15:34 UTC and Medium commit
`be22f986c8f7197521bb32177a599a77690da879` at 15:41 UTC. Each
`step_000040` tree contains seven files totaling 11,084,114,210 bytes, including
the 11,051,930,326-byte `model.safetensors`.

---

## 2026-08-05 — 12B text-only vLLM weight sync skips unused vision branch

The first replacement 12B job reached vLLM initialization but failed its
initial FSDP-to-vLLM synchronization because the training model emitted
`embed_vision.pos_embedding`, which vLLM's Gemma 4 Unified model intentionally
does not expose. The rollout is text-only, so the existing optional multimodal
reload filter now recognizes Gemma 4's `embed_vision` naming, and the 12B matrix
profile enables that filter explicitly. Language-model weights remain synced.
The failed job was `job_d9phq3t5herivi4ihhe0`; it was canceled successfully and
the tested replacement is `job_d9pibql5heri67n90crg` (borrowing disabled, high
priority). The focused vLLM-filter and matrix suite passes 22/22.

At 2026-08-05 13:46 UTC the replacement created worker pod
`g4-12b-easy-med-full-jasonwei-2026080-bsyyl-workers-0-0-vldn4`. The pod is
still `Pending` with zero restarts and no container startup: it is pinned to a
currently occupied H100 node, while the autoscaler reports max node-group size.
This is a capacity wait, not a recurrence of the weight-sync failure.

---

## 2026-08-05 — Replacement E4B step 1 confirms throughput improvement

E4B production job `job_d9pht75cufhik662291g` completed step 1 in 559.3
seconds, down from roughly 830–850 seconds/step on the preceding production
run. Generation took 26.2 seconds, old-log-probability computation 69.6 seconds,
and the actor update 454.8 seconds. The step processed 1,024 responses with
finite loss and gradient norm. TIS truncation was `1.51798e-05`, PPO ratio
metrics were present, and the reward-group split was 35/64 mixed, 29/64 all
zero, and 0/64 all one. After three completed steps, the new run's median is
562.9 seconds/step versus 837.9 seconds over 38 completed steps in its exact-name
predecessor W&B run `xlc5hevs`, a 32.8% step-time reduction.

---

## 2026-08-05 — Packed E2B microbatch-8 production step 1 passed

The Easy child of packed production job `job_d9phvft5herivi4ihheg` completed a
real four-GPU step 1 in 311.9 seconds with microbatch 8 and the 12,288-token
adaptive ceiling. It included an 8,192-token response, finite gradient norm
`4.90`, zero TIS truncation, and PPO clip fraction `2.96e-06`. Generation took
34.7 seconds, old-log-probability computation 37.1 seconds, and actor update
232.0 seconds. Reward groups were 18/64 mixed, 46/64 all zero, and 0/64 all
one. This is the production-scale confirmation of the local throughput canary.
The Medium child independently passed step 1 in 310.6 seconds with an 8,192-
token response, finite gradient norm `13.32`, zero TIS truncation, and a group
split of 10/64 mixed, 54/64 all zero, and 0/64 all one. The matched production
comparisons now establish the throughput gain beyond the one-step canary: Easy
has a 293.5-second median over its first six steps versus 893.3 seconds over 38
steps in exact-name predecessor `zcuagr1z` (67.1% lower), while Medium has a
299.6-second median over its first five steps versus 842.6 seconds over 38 steps
in exact-name predecessor `bsfow2oe` (64.4% lower).

---

## 2026-08-05 — E2B microbatch-8 / 12,288-token adaptive canary passed

A four-GPU Gemma 4 E2B canary completed a full optimizer update with compiled
vLLM rollout, an 8,192-token response limit, microbatch 8, and a 12,288 padded-
token adaptive ceiling. It wrote the complete `global_step_1` checkpoint and
ended with `RUN_DONE rc=0`. Step time was 140.0 seconds including 54.5 seconds
of checkpointing; generation took 46.7 seconds, actor update 31.0 seconds, and
old-log-probability computation 4.17 seconds. Token TIS, PPO ratio clipping, and
reward-group count/percentage metrics were present and finite. The E2B packed
production profile now uses microbatch 8 and the 12,288-token ceiling.

---

## 2026-08-05 — Math reward uses math_verify OR bounded Miles SymPy

The strict last-box reward now marks an answer correct when either Hugging Face
`math_verify` or the Miles/DeepScaleR SymPy equivalence grader accepts the same
extracted final box. `math_verify` runs first; SymPy runs only after a miss and
has a five-second worker-local timeout so pathological simplification cannot
stall the reward pool. A stratified 1,800-trace audit found 11 grader
disagreements, all manually valid equivalents; the OR recovered the one
SymPy-only case (`(15)x - 80.` versus `15x - 80`) while retaining the ten
`math_verify` acceptances. The verl focused suite passes 19/19 and the NeMo-RL
parity gate passes 8/8.

---

## 2026-08-05 — Math reward now grades the last well-formed box

The boxed-only `math_verify` path now grades the last balanced `\\boxed{}` or
`\\fbox{}` in a completion. A completion with no well-formed box still scores
zero, but an earlier boxed answer no longer invalidates a later correction. The
majority-vote prediction extractor and the NeMo-RL parity port use the same
selection rule. Historical results documented below retain the exactly-one-box
semantics used when those evaluations were run.

---

## 2026-08-05 — Production image repaired; E4B KV-cache failure fixed selectively

**Image repair.** The production image had excluded `verl/third_party` because
the Docker ignore rule `third_party` matched both the root dependency checkout
and the package directory. The rule is now scoped to `third_party/**`, and the
Dockerfile asserts that `verl/third_party/vllm/__init__.py` exists. A direct
container import verified the packaged module.

**E4B failure and recovery.** E4B job `job_d9p7utt5heri8vqpv6v0` failed at
vLLM startup because a 512 MiB explicit KV cache was too small for the
12,288-token window; vLLM required about 0.66 GiB. E4B and 12B now use a 1 GiB
explicit cache. The selectively relaunched E4B job is
`job_d9p8f4d5heri8vqpv720`; it passed the previous crash point, initialized all
eight vLLM servers and the agent-loop manager, and entered the 200-step trainer.
The focused matrix suite passes (`7 passed`).

**Current jobs.** Healthy jobs were not reset. The final monitored set is 12B
`job_d9p7ntd5heri67n90cd0` (`IN_PROGRESS`, worker capacity-pending), E2B packed
4+4 `job_d9p87355heri67n90ceg` (`IN_PROGRESS`, worker running), and E4B
`job_d9p8f4d5heri8vqpv720` (`IN_PROGRESS`, worker running). All retain EKS,
high priority, borrowing disabled, 200 steps, validation every 10 steps, and
checkpoint/Hugging Face export every 20 steps.

---

## 2026-08-03 — Local 8K gate passed; three production jobs launched

**Local gate.** Gemma 4 E2B Easy-10k completed ten real optimizer steps on four
H100s with the production 4,096/8,192 prompt/response window, microbatch 2, 64
prompts x16 responses, and explicit 512 MiB vLLM KV cache. All ten steps had
finite loss, gradient, and reward metrics; steps 1, 3, 4, 5, 8, 9, and 10 each
included at least one genuine 8,192-token response. Step 10 also completed the
full in-distribution/GSM8K/MATH500 validation sweep. The complete step-10 FSDP,
optimizer, extra-state, and Hugging Face checkpoint was written, the container
exited zero, and the log ended with `RUN_DONE rc=0`.

**Production topology.** Six logical 200-step runs resolve to three
borrowing-false, high-priority, full-node EKS jobs. One 12B job runs easy then
medium sequentially; one E4B job does the same; the E2B job runs easy and
medium concurrently on disjoint four-GPU halves. Validation remains every ten
steps and checkpoints/HF pushes every twenty. The three production jobs were
submitted after the local gate passed and were initially queued with no worker
pods admitted:

- 12B sequential: `job_d9o8g16rkvumpnejdjgg`
- E4B sequential: `job_d9o8hcurkvum8ubf6hn0`
- E2B packed 4+4: `job_d9o8i4ihu8ojb1b2cua0`

The previous remote smoke jobs were canceled successfully.

**Queue reset.** At the user's request on 2026-08-03, the three production jobs
above were canceled and immediately relaunched to move the matrix to the back
of the queue. Every cancellation returned `Result: True`; the briefly admitted
12B worker was still `Pending` and disappeared before relaunch. Replacement
jobs retain EKS, high priority, borrowing disabled, one full node per topology,
200 steps, validation every 10 steps, and save/export every 20 steps:

- 12B sequential: `job_d9oegh2hu8ojnqcvi9u0`
- E4B sequential: `job_d9oeimahu8ojnqcvi9ug`
- E2B packed 4+4: `job_d9oekfahu8ojnqcvi9v0`

All three replacements were initially `QUEUED` with no worker pods.

**Second queue reset.** At the user's request on 2026-08-04, those three
queued replacements were canceled and immediately resubmitted once more. All
three old job records now report `CANCELED`. The new jobs preserve the same
EKS/high-priority/borrowing-disabled production configuration and were
verified `QUEUED` after submission:

- 12B sequential: `job_d9ol3655hergioua77u0`
- E4B sequential: `job_d9ol47t5hergioua77ug`
- E2B packed 4+4: `job_d9ol4ut5hergioua77v0`

**Entry points.** The sequential 12B/E4B wrapper is
`scale_train/run_gemma4_easy_medium_sequential.sh`; E2B remains in
`scale_train/run_gemma4_e2b_easy_medium_packed.sh`. The matrix launcher resolves
all six runs into the three intended jobs, and focused tests pass.

---

## 2026-08-02 — Gemma 4 Easy-10k/Medium-20k six-run RL matrix prepared

**Scope.** Prepared but did not submit six seed-42 DAPO runs: Gemma 4 12B, E4B,
and E2B on both DeepScaleR Easy-10k and Medium-20k. The 12B/E4B runs reserve one
eight-GPU node each. The two E2B runs share one full node with four GPUs each,
isolated CUDA visibility, Ray directories, vLLM port ranges, caches, W&B dirs,
and checkpoint roots. This is five ScaleTrain jobs containing six logical runs.

**Validation contract.** Each run evaluates its matching 500-question
in-distribution validation set at x16 (8,000 rows), GSM8K's 1,319 questions at
x7 (9,233 rows), and MATH-500's 500 questions at x16 (8,000 rows), before
training and every ten steps. All repeated rows carry stable per-question UIDs.
The pinned preparation completed end to end and verified train/validation
non-overlap, exact row counts, uniform repeat counts, and a SHA-256 manifest.

**Training contract.** The matrix retains the current 8k Gemma 4 recipe:
64 prompts x16 responses, mini-batch 32, LR 1e-6 with 20 warmup steps, 4,096
prompt + 8,192 response tokens, 2,048-token soft-overlong buffer, strict boxed
reward, save every 25 steps, and a 500-step production horizon. 12B/E4B use
microbatch 1; E2B uses the validated configured microbatch 2 with adaptive
singleton splitting above a 4,096 padded-token ceiling. All use FSDP2 CPU
offload policy. The new 12B path selects `Gemma4UnifiedTextDecoderLayer` and is
gated behind a one-step canary because it has not previously trained in this
repository.

**Entry points.** See `GEMMA4_DIFFICULTY_RL_RUNS.md`,
`scale_train/gemma4/launch_gemma4_difficulty_matrix.py`, and
`scale_train/run_gemma4_e2b_easy_medium_packed.sh`. The default launcher action
is dry-run; `--launch` is required for submission. Focused tests pass, and all
five smoke-job commands resolve against the full-node EKS build configuration.

---

## 2026-07-31 — Finite Gemma 4 gradient spikes accepted; deterministic-cuDNN experiment withdrawn

**Operator decision.** Large but finite Gemma 4 pre-clip gradient norms are not a stop condition for
this experiment. The scoped `torch.backends.cudnn.deterministic=True` change and its report-v5
contract were withdrawn. Its clean eight-GPU gate produced a finite norm of `127.41`; this is now
retained as an observed Gemma 4 training value rather than classified as numerical corruption.

**Production contract.** Training returns to the normal verified stack from `9a3e103f`: cuDNN SDPA
for training target parity, non-cuDNN SDPA for interleaved validation, singleton microbatches, and
the 4,096 padded-token ceiling. The finite gradient-magnitude ceiling is disabled by default while
gradient norms remain logged. Non-finite loss, non-finite gradients, invalid probability masses,
crashes, stalls, checkpoint failures, and upload failures still fail closed and are monitored by the
supervisor. A fresh clean receipt is required because production receipts bind the repository
commit and audited source hashes.

---

## 2026-07-31 — Validation-interleaved cuDNN backward anomaly isolated and fixed

**Failure beyond singleton batching.** A clean-HEAD three-step W&B smoke (`5b475fb2`) used the
audited singleton-microbatch contract and still reached gradient norm `74.66` on step 3 after
validation ran at steps 0, 1, and 2. The fail-closed gate stopped before the optimizer update; no
checkpoint from that run is resumable.

**Isolation.** The same exact three train batches with only step-0 and final validation passed in
W&B run `0ea93c05` at gradient norms `14.78`, `21.02`, and `12.61`, proving that the third batch and
optimizer sequence are safe without an intervening validation forward. Disabling cuDNN SDPA for
all forwards also kept gradients finite (`14.73`, `18.63`, `23.20`) but failed target parity:
weighted log-probability drift `0.01826` and sampled-token p95 `0.09447`.

**Fix and gate.** Training retains cuDNN SDPA so it matches the immutable BF16 target overlay;
in-process validation uses the non-cuDNN SDPA backend so it cannot contaminate the next backward.
The audit now executes the real optimizer/scheduler sequence and exact validation cadence. The
mixed-backend diagnostic passed with exact ordered top-128 support, weighted drift `0.000168`,
sampled-token p95 `0.000864`, and sequential gradient norms `14.78`, `21.20`, `14.95`. A clean-HEAD
receipt and fresh three-step W&B checkpoint smoke remain required before production relaunch.

---

## 2026-07-31 — E2B-to-E4B paired-microbatch anomaly isolated; singleton production contract

**Failure.** Fresh W&B smoke `b50c8b0e` used the BF16-forward/FP32-master stack and the previously
authorized microbatch-2/5,120-padded-token policy. Gradient norms were `13.62`, `20.16`, then
`356.42`; layers 0-1 `per_layer_input_gate` dominated the third step. The supervisor stopped before
the anomalous optimizer update, so this run is not resumable.

**Isolation.** An exact replay of the same first three deterministic train batches with per-
microbatch diagnostics reproduced the third-batch failure at gradient norm `62.96`. The different
magnitude establishes nondeterminism in the bad backward path. Microbatch 1 on the same batches
produced `14.84`, `21.26`, and `16.10`, completed validation at loss `0.20946`, and saved a complete
step-3 checkpoint. Disabling activation checkpointing or vocabulary-projection chunk checkpointing
did not repair paired batches; the evidence points to BF16 cuDNN SDPA backward when two padded
sequences share a microbatch, not the earlier NeMoRL shared-KV/use-cache bug.

**Fix and gate.** Production now requires microbatch 1, keeps cuDNN SDPA for target parity, and uses
a defensive 4,096 padded-token ceiling. The training-engine receipt is upgraded to bind the exact
runtime contract and exercise all first three seed-42 batches (384 distinct rows) rather than only
the first batch. Focused audit/verifier/launcher tests pass (`34 passed`), and the broader Gemma 4
data, launcher, supervisor, checkpoint, batching, gradient-diagnostic, and engine suite passes
(`252 passed`). A clean eight-GPU receipt and fresh three-step W&B smoke are still required before
launching the 750-step run.

---

## 2026-07-31 — Gemma 4 source traces complete; cross-engine target policy and preparation tooling

**Scope.** Preparation only for the two Gemma 4 distillation-vs.-RL lines. No 750-step
distillation, benchmark production, post-distillation RL, or model training run was started. The
canonical status and ambiguity ledger are in
[`docs/GEMMA4_RESULTS.md`](docs/GEMMA4_RESULTS.md) (was GEMMA4_DISTILL_VS_RL_EXPERIMENTS.md).

**Complete local vLLM source bundles.** Both directions contain 48,615 train plus 1,000 validation
rows (1,216 train and 25 validation shards), five responses per registered question unit, exact
stored token IDs/response masks, and top-128 full-vocabulary-normalized vLLM targets:

| Direction | Dataset index | Experiment | Response tokens | Local root |
|---|---|---|---:|---|
| E4B-RL step 100 → E2B | `8b5712e0f5dea3388340a9bc91a6ceee40ff2ff990e66b7238090e240daeda6c` | `b515965fcdc31caebae1e71cf696731f4271182bdaca8af8326888d0b196af92` | 14,049,865 | `/lambda/nfs/Jason-scale/rl-distill-traces/gemma4-e4b-rl100-topk128` |
| E2B base → E4B | `d170166abad89588880f5c0a9eac43006f9a32bbe27cec28d7eb97c65288dbcc` | `f77e9dd611371030cc7752d4f4d0c92d4890448d9fe48594efdf3e223a5a409e` | 8,257,057 | `/lambda/nfs/Jason-scale/rl-distill-traces/gemma4-e2b-base-topk128` |

Both indexes preserve the historical 9,723-row train roster, 200 validation UIDs, 180 duplicate-text
train occurrences, and seven train/validation text overlaps. Clean evaluation must also report the
193-question non-overlap subset. Sampling is temperature/top-p 1.0, top-k disabled, with
4,096/8,192/12,288 prompt/response/context caps. The tokenizer and template hashes are
`f3ab24e73e9022f7b8d77113f543debd3779ef1e96c6452c68aaa9f3e6b81d17` and
`27b8801d8b61a413a9bb3b54b6f55e16217eff3e55f7c560377c8a162dd63c1c`.

**HF publication status.** Both source bundles are public and independently verified at immutable
commits:

| Direction | Public repository | Commit | Dataset index |
|---|---|---|---|
| E4B-RL step 100 → E2B | `JWei05/gemma4-e4b-rl100-topk128-traces` | `2b6e49a0a456ee9d67b16a1dc61785562bee90c9` | `8b5712e0f5dea3388340a9bc91a6ceee40ff2ff990e66b7238090e240daeda6c` |
| E2B base → E4B | `JWei05/gemma4-e2b-base-topk128-traces` | `e32aaa02681ae83b3d7256b1b155c9084da2f289` | `d170166abad89588880f5c0a9eac43006f9a32bbe27cec28d7eb97c65288dbcc` |

Each commit contains exactly 2,485 registered files. Independent remote verification compared every
path and size, LFS SHA-256 for every Parquet, and Git blob SHA-1 for every non-LFS file. The initial
private E2B upload had previously failed closed with `Private repository storage limit reached`, and
the corresponding early E4B upload-result log was empty; those facts remain historical rather than
current publication status.

**Cross-engine audit.** Expanded vLLM-versus-unsharded-HF diagnostics used exact stored sequences and
covered 32 traces per teacher: 1,870 E2B positions and 1,975 E4B positions. The two unsharded-HF
paths (native Gemma 4 forward and manual projection) had max absolute error 0. Tie-safe top-1 was 0.99572/0.99747,
top-128 overlap 0.98504/0.97654, weighted absolute log-probability delta mean 0.017996/0.010180,
probability-L1 mean 0.017343/0.010221, and sampled-token delta p95 0.09419/0.06082 for E2B/E4B.
Both pass the calibrated diagnostic thresholds, but the engines are not bit-identical.

**Target policy.** Keep each vLLM bundle immutable as the generation record. The intended primary
distillation path preserves the exact stored IDs and derives a separate unsharded-HF top-128 target overlay
with full-sequence teacher forcing, BF16+SDPA, causal predecessor scoring, Gemma 4 softcapping, and
FP32 full-vocabulary normalization. This remains offline precomputation: no online teacher and no
re-tokenization. A real FSDP2-engine target audit is still required before claiming numerical
equivalence to the distributed training forward.

**Prepared code.** Added the immutable-index-bound cross-engine audit, a disjoint resumable overlay
rescorer with exact chunked/native parity mode, focused CPU tests, and guarded operator documentation.
Added `preflight_gemma4_training_topk_overlay.py` and schema-based launcher routing: an overlay is
accepted only with its exact source index, parity receipt, target/student identities, and verified
one-to-one shard/row/token binding. The combined source/overlay/launcher suite passed 48 tests. The
trace generator now returns a distinct status for deterministic schema failures, and the supervisor
refuses identical-seed retries. The source-bundle uploader now commits only content-verified staged
snapshots to an otherwise empty destination branch, pins the observed parent commit, defaults to
private visibility, and suppresses raw provider exceptions so tokens cannot reappear in formatted
tracebacks. Bulk GPU rescoring, overlay generation/finalization, and overlay upload were not run.

**Status.** Both immutable source bundles are publicly published and remotely verified. Repository
review/test/commit/push remains preparation only. Integrated GPU audit, bulk rescore, student smoke,
both experimental lines, production evaluation, and post-distillation RL remain held.

---

## 2026-07-30 (fixed run, 100 steps) — verl val-curve parity EXACT; truncation bimodality does NOT reproduce

**Run.** `e1du1oyu` (`nemorl-dapo-gemma4-e2b-pt-DeepScaleR-4of4strict-seed42-8k-local4g-v2`), the
relaunch on the fixed stack (see ROOT CAUSE entry below), local 4×H100, ~4.5–6 min/step, ckpts at
25/50/75/100.

**Validation parity vs verl (`recbw9dcxso`) — every PARITY_CHECKLIST milestone matched:**

| step | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nemo (fixed) | 5.91 | 6.47 | 7.28 | 10.78 | 13.50 | 14.22 | 13.56 | 14.97 | 15.28 | 16.69 | **16.78** |
| verl ref | 6.16 | 6.00 | 6.78 | 10.0 | 12.59 | 14.19 | — | — | — | — | **16.59** |

Step-1 `probs_ratio` 1.000020; grad_norm sane throughout. The corrupted run (`ihdn67bj`) had
flatlined at 5.78 by step 30 — the fix is what unlocked learning, and the two frameworks now
agree to within mean@16 noise across the entire curve.

**Bimodality verdict (the repro's purpose), 99 training steps:** NeMo-RL clean steps (n=55)
grad_norm 0.25–3.81; truncated steps (n=44) 0.44–15.0. Spikes >3 concentrate on truncated steps
(7 vs 2), so a mild truncation-keyed heavy tail exists — but the regimes **overlap**, vs verl's
disjoint clean 1.3–6.8 / truncated 83–3108. `compare_grad_norms.py`: "regimes overlap — differs
from verl". With 44 truncated steps and zero events near verl's regime, on a run with exact val
parity, the evidence points to verl's extreme bimodality being **framework-specific behavior on
truncated sequences, not a property of the DAPO algorithm or the data**. Caveats: NeMo logs the
last of 2 mini-batch grad norms (hides ~half the candidate events, not all 44); vLLM sampler
numerics differ; distributional comparison only. (Supersedes the retracted `ihdn67bj` verdict —
same conclusion, but that one was measured on a corrupted objective and inadmissible.)

**Status.** Run continues open-ended past step 100 for curve extension; next verl-side step is
deciding whether to hunt the verl-only mechanism (e.g. rmpad/padded-path logit handling on at-cap
sequences) or accept the framework-specific classification.

---

## 2026-07-30 — NeMo-RL repro running LOCALLY on 4×H100 (gate PASSED 0.0591; 2 config/doc fixes)

**Goal.** Stand up the gemma-4 E2B NeMo-RL repro on a local 4×H100 box (192-222-53-241, driver 580 /
CUDA 13 — no cuda-compat needed) and get the full training run going, per the nemo_rl_repro README.

**Setup (fresh box, ~50 min end-to-end).** sudo apt cuda-toolkit-13-0 + cudnn9/libcudnn9-dev-cuda-13 +
librdmacm-dev; Kitware cmake 4.0.3; uv 0.12. Driver venv `/tmp/nemo-rl-venv`
(`UV_PROJECT_ENVIRONMENT=... uv sync --locked --extra automodel --no-install-package deep-ep`, torch
2.11.0+cu130, TE 2.15.0), worker venvs `/tmp/nemo-rl-worker-venvs`, HF cache `/tmp/hf-home` (E2B
prefetched), data via `prepare_deepscaler_4of4strict_rl_data.sh` → `/tmp/verl/data`. Launch wrappers
on the box: `/tmp/nemo-rl-local/{env.sh,build_venv.sh,run_gate.sh,run_train.sh}`. CPU gates re-passed
here: strict reward 6/6, tokenization 5/5 (via the real nemo_rl processor path in the py3.13 venv).

**Fixes (each root-caused).**
1. README prereq gap: `git submodule update --init third_party/nemo-rl` is not enough — the uv sync
   dies on `nemo-gym ... not a workspace member`. Nested submodules required: **`--recursive`**
   (Gym/Automodel/Megatron-Bridge). README updated.
2. `checkpointing.keep_top_k: null` in the committed repro yaml **fails MasterConfig pydantic
   validation** on nemo-rl 5f89b3ae (`CheckpointingConfig.keep_top_k` is `NotRequired[int]` — absent
   OK, explicit null not; the pod gate must have run a pre-commit working copy). Fixed in-config:
   `keep_top_k: 1000000` (keep-all intent, valid int).
3. First 4-GPU gate: val PASSED then the train step **OOM'd** (12.0 GiB fp32 alloc, 11.45 free).
   Root cause chain: at 4 ranks the FSDP shards are 2× the 8-GPU pod run's, and the 12 GiB transient
   is a **full fp32 [12288, 262144] logits tensor in train()** — upstream nemo-rl bug:
   `LossPostProcessor.__call__` (`nemo_rl/models/automodel/train.py`) never forwards `chunk_size` to
   `prepare_loss_input`, so `policy.logprob_chunk_size: 4096` is silently ignored in the training
   loss path (honored only in the logprob pass). Zero-edit fix: **`policy.dtensor_cfg.cpu_offload=true`**
   (CLI override in the local wrappers; gradient-identical, exercised in their own grpo-deepscaler
   recipes) — frees the static shard memory so the transient fits.

**Gate (4 GPUs, full 3200-sample val): PASSED.** step-0 `validation/accuracy = 0.0591` ∈ [0.045,
0.075] (pod 0.0550, old local 2-GPU 0.0508); reference policy auto-skipped; train step 1 completed:
loss 0.2581, avg reward 0.0576, mean gen length 194.7 tok, 346 s/step (81% policy_training — the
cpu_offload tax; generation 41 s).

**Run `ihdn67bj` (36 steps) — KILLED: training was silently corrupted from step 1** (see the
follow-up entry below). Its val curve (5.91→6.22→6.25→5.78 at 0/10/20/30 vs verl 6.16→6.00→6.78→10.0)
is a *no-learning* baseline, not a comparison point; step-25 ckpt is garbage-trained (discardable).

---

## 2026-07-30 (later) — ROOT CAUSE: act-ckpt + gemma-4 KV-shared layers = garbage training forward

**Symptom (user-flagged).** `train/probs_ratio` bulk 0.05–0.45 with min 0 / max up to 1.7e6, and
`train/probs_ratio_clamped` pinned at ~0.80 (the lower PPO clip bound) — deterministic from step 1
(gate + full run logged identical values), while `gen_kl_error`/`policy_kl_error` ≈ 8e-4 (tiny).
Since those two metrics compare prev↔generation (NOT curr), and the step-1 train-data dump shows
prev↔gen agreeing to −0.0008 ± 0.04 nats over 199k tokens, the **training forward (`curr`) was the
corrupted side** — and the loss consumes the same `ratios` tensor, so training optimized garbage.
(Step-1 LR is 1e-14 under LinearLR warmup: both mini-batches are at numerically identical weights,
so real policy movement is excluded.)

**Root cause (proven by offline CPU repro, `/tmp/nemo-rl-local/repro_curr_vs_prev.py`).** gemma-4
E2B has KV-shared layers (`num_kv_shared_layers > 0`). nemo-rl PR #2224 makes every trainer forward
request `use_cache=True` because on transformers < 5.5.2 the shared layers otherwise fall back to
untrained K/V projections (upstream **Automodel#1705** — the exact same bug, root-caused by NVIDIA in
April). But HF transformers 5.5.0 **force-disables the cache in grad-mode when gradient checkpointing
is on** (our worker logs: "`use_cache=True` is incompatible with gradient checkpointing. Setting
`use_cache=False`"). Repro on identical base weights, dumped step-1 sequence: use_cache=False forward
diverges from the dumped logprob-pass values by **−10.4 nats mean** (98.9% of loss ratios < 0.8, min
0 — the exact wandb signature); flipping only use_cache=True matches to **−0.0001 ± 0.04** (ratios
1.0007). So `activation_checkpointing: true` (the 07-29 pod OOM "fix") silently poisons ALL gemma-4
E2B training on the locked transformers 5.5.0; no pod run ever logged a train step, so it went unseen.
**The 8-GPU ScaleTrain config/image has the same poison — do not launch pods until fixed there.**

**Fix stack (local, all verified):**
1. transformers **5.5.0 → 5.5.4** in the driver + DTensor-policy-worker venvs (within nemo-rl's
   `>=5.5.0,<5.6.0` pin; HF #45312 in ≥5.5.2 dissociates KV sharing from the cache — nemo-rl's own
   TODO endorses this). Repro on 5.5.4: use_cache=False now matches (−0.0001 ± 0.04); tokenization
   parity re-passed 5/5. NOTE: a bare worker-venv rebuild reverts to the locked 5.5.0 — reapply.
2. Act-ckpt must stay ON for memory (without recompute, activations at 12288 seq = 75.1 GiB → OOM
   even with cpu_offload; measured). Now safe on 5.5.4.
3. **`nemo_rl_repro/sitecustomize.py` (new adapter file, zero vendored edits):** on ≥ 5.5.2 it
   disables nemo-rl's `_needs_kv_cache_for_shared_layers` workaround via a lazy meta-path hook
   (loads in every Ray actor through the PYTHONPATH the launcher already exports; also copied into
   the worker venv site-packages). Needed because the workaround's use_cache=True path CRASHES on
   5.5.4 (`modeling_gemma4.py` `shared_kv_states` KeyError 13 in `get_logprobs`); with the patch all
   passes run use_cache=False, which is now correct.
4. Also fixed en route: `keep_top_k: null` → int (pydantic), cpu_offload=true (4-rank static memory),
   and documented the (memory-only, numerically-inert) `LossPostProcessor` chunk_size gap — upstream
   fixed the Megatron twin in #2871/#2872 but never the automodel side.

**Cross-check vs upstream/PR #2224 (user question).** Our pin (5f89b3ae, 2026-07-27) already contains
PR #2224 (merged 2026-06-14) + follow-ups (#3297, #3124); config matches every gemma-4 correctness
knob in their E2B recipe; nothing in `5f89b3ae..origin/main` touches the affected files. NVIDIA's
recipe never hit this because it runs 4096-token sequences with act-ckpt OFF; their known-good recipe
also runs TIS on (we deliberately match verl: off).

**Two more landmines found while re-gating on 5.5.2+ (each root-caused, both defused by
`nemo_rl_repro/sitecustomize.py`, zero vendored edits):**
- 5.5.4's new KV-sharing passes anchor K/V between layers by MUTATING a plain `shared_kv_states`
  dict kwarg. **FSDP2's pre-forward input cast (`MixedPrecisionPolicy.cast_forward_inputs=True`
  default) rebuilds kwargs containers** (`_apply_to_tensors`), so each fully-sharded decoder layer
  receives a fresh COPY — anchors write into copies, shared layers read empty dicts →
  `modeling_gemma4.py` KeyError 13 in get_logprobs, with either use_cache mode, custom or stock
  class. Fix: force `cast_forward_inputs=False` (value-wise a no-op: model/activations already
  bf16; fp32 output cast gated separately on output_dtype).
- The Automodel custom gemma4 class predates the 5.5.2 mechanism entirely →
  `+policy.dtensor_cfg.automodel_kwargs.force_hf=true` (stock HF class; refit/generation validated
  through the gate). Dead ends tried and documented: TP=2 (E2B forward breaks under the dtensor TP
  plan: mixed Tensor/DTensor aten.where), act-ckpt off (75.1 GiB activations OOM).

**GATE PASSED end-to-end (run `4ndtkcry`): step-1 `probs_ratio = 1.000017`,
`probs_ratio_clamped = 1.000017` (was pinned 0.80), ratio min/max 0.795/1.298 (was 0/1.7e6),
grad_norm 0.74, val 0.0600 ∈ [0.045, 0.075], rc=0.** Full run relaunched as wandb
`DAPO/nemorl-dapo-gemma4-e2b-pt-DeepScaleR-4of4strict-seed42-8k-local4g-v2` (ckpts/logs
`/tmp/verl/{ckpts,logs}/...-local4g-v2`). Final local recipe = locked stack + transformers 5.5.4
(driver + policy-worker venvs; reverts on worker-venv rebuild — reapply) + sitecustomize (both
patches) + act-ckpt ON + cpu_offload ON + force_hf. verl-comparison caveats unchanged (vLLM venv
untouched; training math identical). Upstream-worthy reports: Automodel#1705-class bug reachable
via nemo-rl on the LOCKED stack whenever act-ckpt is on for E2B/E4B; the FSDP2
cast_forward_inputs dict-copy breaking 5.5.2+ gemma-4 KV sharing; `LossPostProcessor` chunk_size
gap (automodel twin of #2871).

---

## 2026-07-29 — NeMo-RL repro on ScaleTrain: parity gate PASSED at scale; baked image; OOM→act-ckpt

**Goal.** Run the 10-step NeMo-RL comparison (`MAX_STEPS=10`) on ScaleTrain to collect cross-framework
grad norms vs the verl reference (recovery `recbw9dcxso`, bimodal law: clean steps 1.3–6.8, ≥1
truncated response → 83–3108). Directive: keep relaunching, borrowing-true + borrowing-false pair.

**Headline result.** On 8×H100 with the full 3200-sample val, the step-0 GO/NO-GO gate returned
**validation/accuracy = 0.0550** — inside the verl baseline band [0.045, 0.075] and matching the local
2-GPU gate (0.0508). The whole parity stack (12-shot chat template byte-identical tokenization, strict
boxed-only reward port, PT model, sampling params, stop strings) is now validated at production scale.

**Pod-attempt ledger** (each fixed one blocker; all fixes in `scale_train/run_nemorl_gemma4_e2b_repro.sh`):
1. `job_d9kofjhq` — TE build: `cudnn.h` not found (pip cudnn wheel lands mid-`uv sync`) → apt
   `libcudnn9-dev-cuda-13` before the sync.
2. (launch killed) — docker context swept a stale multi-GB `third_party/nemo-rl/venvs/` from an early
   local run → dockerignored + deleted.
3. (launcher crash) — my `rm -rf` of that dir raced the launcher's repo staging copy → sequenced.
4. `job_d9kpfd1q` — data prep died on `python3: command not found` (pod login shell resets PATH; image
   venv dropped) and was non-fatal → gate crashed 1 h later on missing parquet. Fix: absolute venv
   python + hard fail-fast (`DATA_PREP_OK` marker).
5. `job_d9kqj9hq` — **GATE_PASS 0.0550**, then the first training step **OOM'd** (71.8 GiB PyTorch
   alloc / 80 GiB H100). Root cause: verl-parity `max_total_sequence_length=12288` is 3× NVIDIA's own
   E2B recipe (4096) with activation recompute off. Fix (parity-neutral, gradient-identical):
   `policy.dtensor_cfg.activation_checkpointing: true` (their 26B/31B recipes use it) +
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
6. Current pair on the fix: `job_d9l2cgpq` (borrow-on) + `job_d9l2huer` (borrow-off), queued 16:24Z.

**Baked image** (user: no more hour-long pod setup). New `st_config/Dockerfile.nemorl` + build config
`train-rl-distill-nemorl` (78.9 GB): CUDA-13 toolkit/compat/cuDNN-dev, Kitware cmake, driver venv with
TE compiled, and both worker venvs (`VllmGenerationWorker`, `DTensorPolicyWorkerV2`) prefetched to
`/opt/ray_venvs` via their `prefetch_venvs.py` (positional filters; deep-ep needs
`/usr/local/cuda-13.0/lib64/stubs` on `LIBRARY_PATH` in the GPU-less build). Heavy layers depend only
on `third_party/nemo-rl` → cached across launches; run script auto-detects baked artifacts and
fast-skips (startup ~95 → ~35–40 min, dominated by HF download + gate).

**Analysis prep.** `nemo_rl_repro/compare_grad_norms.py` — pulls the newest nemorl wandb run +
`recbw9dcxso`, tabulates `train/grad_norm` vs `train/truncation_rate`, prints a bimodality verdict.
Verified both frameworks log the same quantity (pre-clip global L2 per optimizer step; NeMo-RL:
`nemo_automodel scale_grads_and_clip_grad_norm`, no PP/EP scaling in our dense no-PP case).

**Status.** Attempt-6 pair queued; monitors on job status + pod logs. Next: gate re-pass → 10 steps →
run `compare_grad_norms.py` for the cross-framework verdict.

**2026-07-30 UPDATE — first 10 NeMo-RL steps (local 4×H100, run `ihdn67bj`).** Attempt-6 nb pod
crashed at vLLM init (`expandable_segments` incompatible with vLLM's memory pool — removed; act-ckpt
is the real OOM fix). Attempt-7 ScaleTrain pair queued for hours (cluster packed); meanwhile local
4-GPU gates (`m2jrli33` failed step 1, `b9b03y2f` finished: val 0.0591, grad_norm 2.43) proved 4-way
training fits with activation checkpointing (~346 s/step), and the full run `ihdn67bj` delivered
steps 1–10. **Result: verl's truncation bimodality does NOT reproduce** — grad norms 1.4–37.7 with
6/10 steps containing 1–2 truncated responses and zero spikes near verl's 83–3108 regime
(`compare_grad_norms.py` verdict: "regimes overlap"). Caveats: NeMo logs last-of-2 optimizer-step
grad norm (verl averaged both); truncated-in-all-wrong-group coincidence may not have occurred yet
at these truncation rates. ScaleTrain pair cancelled as redundant (jobs d9l8k5hq/d9l8tdpq); the
local run continues past step 10 to sharpen the test as responses lengthen. Env images published:
ECR `tmp:rl-distill-nemorl-cu130-20260729` (full) and hf.co/JWei05/nemorl-gemma4-cu130-env
(env-only, public).

> **⚠ RETRACTED (2026-07-30, see the ROOT CAUSE entry above): the bimodality verdict from
> `ihdn67bj` is INVALID.** That run's training forward was silently corrupted from step 1
> (act-ckpt × KV-shared layers on transformers 5.5.0 — `train/probs_ratio_clamped` pinned at
> 0.80), so its grad norms are gradients of a garbage objective, not the DAPO loss. The
> gate `b9b03y2f` cited here had the same poison in its train step (its VAL number remains
> valid). The bimodality test restarts from scratch on the fixed run `e1du1oyu` (`-local4g-v2`).

---

## 2026-07-28 — NeMo-RL exact-replication adapters for the gemma-4 E2B DAPO run (CPU gates green)

**Goal.** Reproduce `DAPO-gemma4-e2b-pt-DeepScaleR-4of4strict-seed42` (**8k variant**: 8192 max
response + 2048 overlong buffer) in NVIDIA NeMo-RL (`third_party/nemo-rl`, commit `5f89b3ae`) with
zero edits to the vendored checkout, so framework-level differences can be isolated from recipe
effects. Follows the verified interface study (workflow `wf_e4fa6102-3e1`).

**What was built** (all under `rl-distill-scripts/nemo_rl_repro/`):
- `rl_distill_nemo/deepscaler_dataset.py` — `DeepScalerStrictParquet`, verl-parquet → NeMo response
  dataset (dotted-path reference; no registry edit).
- `rl_distill_nemo/strict_math_env.py` — `math_strict` env: verbatim port of our strict boxed-only
  scorer from `verl/utils/reward_score/math_verify.py` (exactly-one-`\boxed{}`, LatexExtractionConfig
  only, spawn-pool verify with 30s timeout + pool pre-warm) wrapped in NeMo's
  `BaseMathEnvironment`/worker pattern.
- `run_grpo_repro.py` — wrapper that registers the env + `PY_EXECUTABLES.SYSTEM` actor entry and
  execs nemo-rl's `examples/run_grpo.py:main()`; exports PYTHONPATH so Ray actors import the adapters.
- `config/dapo_gemma4_e2b_pt_repro.yaml` — inherits their `grpo_math_1B.yaml` (NOT the gemma4-it
  recipe: its TE FusedAdam kwargs would merge into and crash `torch.optim.AdamW` — `_override_` is
  top-level-only in their loader); encodes every verl knob (64×16, gbs 512, token-mean, 0.2/0.28/c10,
  AdamW 1e-6/wd0.1, warmup 20, shaping 2048/1.0/**8192 explicit**, temp/top_p 1.0 top_k null, stops
  `<end_of_turn>/<start_of_turn>`, val 3200@10 + at-start, seed 42, save 25) + the recipe's gemma-4
  deltas (freeze towers, mbs/logprob 1, chunk 4096, packing off/dyn-batching on, gpu_mem_util 0.5
  flagged). Wandb: `DAPO/nemorl-dapo-gemma4-e2b-pt-DeepScaleR-4of4strict-seed42-8k`, entity rl-distill.
- `PARITY_CHECKLIST.md` — matched-knob table, unmatchable caveats (approx-entropy, grad_norm
  last-of-2, vLLM sampler numerics, stop-string in response length), go/no-go gate.

**Results (CPU gates).** `tests/test_strict_reward.py`: **PASS 6/6**, port and verl reference agree
(correct/wrong/two/no box, equivalent latex `1/2`≡`\frac{1}{2}`, malformed latex no-crash).
`tests/test_tokenization_parity.py`: **PASS 5/5** byte- and token-identical vs the verl reference
(12-shot template ~1.6k tok prompts, single BOS) — via the marked 3-line replicated processor path
(`import nemo_rl.models.policy` asserts transformers <5.12; our `.venv-gemma4*` has 5.14.1 — their
own uv venv is unaffected). Ran from `/tmp/.venv-gemma4-cu129` (EFS was RPC-saturated, load ~800).
Config verified end-to-end through their inheritance loader (all overrides + interpolations resolve).

**Status / next.** Adapters + gates done; **launch pending** the separately-built nemo-rl uv venv.
Launch: see `run_grpo_repro.py` header; then the PARITY_CHECKLIST go/no-go — step-0
`validation/accuracy ∈ [0.045, 0.075]` (verl baseline 6.16%@n=3200) with `grpo.max_num_steps=1`
before the full run. Deviation from the study: `grpo.max_num_epochs=100` (verl ran
`trainer.total_epochs=100`; study said 1, which would stop at ~151 steps).

**Goal.** Get verl DAPO RL working on `google/gemma-4-E2B`/`E4B` (PT), then land one production E2B
+ one E4B run: DeepScaleR strict-4/4 split, 12-shot prompt, 20k max response, seed 42, 1 node.

**Stack.** New `.venv-gemma4` (`setup_env_gemma4.sh`): torch 2.11 + vllm 0.25.1 + transformers 5.14.1,
**cu129 variant** (runs on the p5 fleet's CUDA-12.8 driver — gemma-4 does *not* need CUDA 13).
ScaleTrain runner: `scale_train/run_gemma4_pt_deepscaler_4of4strict_rl.sh` (reuses the
`train-rl-distill` image; builds the venv in /tmp at job start).

**Fix ladder (each root-caused; all in-repo, gemma-3 paths untouched).**
1. cu129 venv variant (driver compat).
2. `VERL_FSDP2_LOCAL_LOAD=1` — FSDP2 loader NCCL broadcast desync (rank0 +8 collectives) → deadlock.
3. `VERL_ROLLOUT_EXTRA_STOP` — gemma-4 has no `<end_of_turn>` token; without stop strings responses
   never terminate (20480-token rambles). With stops: mean response ~193 tokens, 87% single-boxed.
4. math-verify dep + `MATH_VERIFY_OK` fail-fast guard (missing dep silently scored 0.0).
5. flash-attn-free padding fallback in `verl/utils/attention_utils.py` (transformers `_unpad_input`).
6. Chunked entropy: flags on `actor_rollout_ref.actor.fsdp_config.*` + non-rmpad branch patch in
   `verl/workers/engine/fsdp/transformer_impl.py` (fp32 entropy blob was 21–40GB).
7. `use_dynamic_bsz=False` + all `*_micro_batch_size_per_gpu=1` (padded-forward logits OOM).
8. `free_cache_engine=False` + `enable_sleep_mode=False` (vLLM cumem sleep/wake broken on cu129);
   resident engine at util 0.25 (E2B/4×H100) / 0.3+OFFLOAD (E4B/8×H100).
9. v16: fused `F.cross_entropy` logprobs — killed `logprobs_from_logits_v2`'s fp32 autograd retention…
10. …but `F.cross_entropy` is on **autocast's fp32 cast-list**: one 21.5GiB fp32 upcast of the
    [22k, 262k] logits on any near-max-length sample (killed both v16 twins, steps 1–3). **v17:
    `_ChunkedLogprobsFromLogits`** in `verl/utils/torch_functional.py` — chunked fp32 gather−logsumexp
    forward, softmax-recompute backward (2GiB fwd transient, zero extra retention).
11. v17 died on its own backward's 10.8GB `empty_like` grad buffer → **v18: in-place backward**
    (grad written into the logits buffer; flash-attn `inplace_backward` contract).
12. v18 still ~51-53GB retained at step-1 backward → the non-rmpad NO_PADDING branch of
    `prepare_model_outputs` itself: `cat([logits.unbind()])` logits duplicate (+10.6GB) + its padded
    base-grad in backward (+10.6GB), unconditional `div_(temperature)` DivBackward full-vocab grad at
    temp 1.0, chunked entropy bypassing `entropy_checkpointing`, and graph-attached meta tensors across
    the accumulation loop. **v19 fixes all four** (padded-direct logprobs — bit-identical to packed;
    div skip at temp 1.0; checkpointed chunked entropy; detached metas). Composed update-flow peak at
    [22057, 262144]: base+3GiB. E2B arms also gain OFFLOAD=True for Adam headroom at steps ≥2.
13. v19 still died at step 1 — **gemma-4's own forward applies `final_logit_softcapping=30.0`**
    (`logits/cap → tanh → *cap`): 2-3 extra full-vocab tensors per forward, tanh retains its 10.8GB
    output for backward. Found in minutes by the new **local harness**
    `gemma4_local_update_memtest.py`, which runs the real TrainingWorker + prod config on
    a worst-case batch (4× 22,057-token samples) through old-logprob → update → post-Adam update, with
    memory-history snapshots and a 55.7GB budget check (79.19 − 23.5 resident vLLM). **v20: build_model
    nulls `text_config.final_logit_softcapping` and prepare_model_outputs re-applies it fused into the
    chunked logprobs (backward ×(1−tanh²), exact to 8e-6) or chunked in-place for no-grad passes; vLLM
    reads the untouched checkpoint config.** Harness green: old-logprob 26.4GB, update 44.1GB with real
    pg_loss (first-ever completed worst-case update), post-Adam 61.2GB at world-1 (optimizer term
    quarters at prod world-4 → ~33GB/rank projected). **Standing rule: no ScaleTrain submission without
    a green harness run.**

**Baselines (strict-4/4 val, temp 1.0, 12-shot, step-0; from authoritative single-line `step:0` logs
— earlier numbers parsed from wandb's wrapped pprint dumps were wrong).** E2B acc mean@16 5.2–6.1%,
best@16 26–30%, resp len ~170–185 tok (many reproductions); E4B acc mean@16 **12.4–12.6%**, best@16
41–45%, resp len ~250–270 tok (6×). Training confirmed healthy when it runs: E2B 4 steps (entropy
0.94–1.06, sane pg_loss), E4B 2 steps — pre-v19 durability was luck of batch lengths. ~8 min/step at
micro=1 (perf debt: flash-attn CE build / padding-aware budgets later).

**Update (2026-07-27 ~14:00Z): 8k runs learning fast.** E2B-8k (`bw9dcxso`): val 6.16→6.00→6.78→
10.0→**12.59%** (step 40) — >2× baseline; step-25 ckpt pushed (NOTE: same HF repo/path as the 20k
run's step-25 — superseded it; old snapshot only in HF git history. Add a config suffix to
HF_PUSH_REPO if configs must be kept separate). E4B-8k (`1tyrqscv`): val 12.06→13.97→**22.97%**
(step 20), step-25 ckpt pushed. 8k curves dominate the 20k config's early trajectory
(E2B-20k was 7.25% at step 20; E4B-20k 13.41% at step 10). ~3-4 min/step at 8k vs ~8-12 at 20k.

**Update (2026-07-27 ~06:55Z): restarted at 8k response length (user request).** The 20k v20 pair
trained cleanly (E2B: 26 steps, val 5.03→5.63→7.25%, step-25 ckpt pushed to HF
`JWei05/DAPO-gemma4-e2b-PT-DeepScaleR-4of4strict-seed42/step_000025`; E4B: 16 steps, val
12.97→13.41%) and was then replaced by a `MAX_RESPONSE_LENGTH=8192` + `OVERLONG_BUFFER_LEN=2048`
pair (env-only change, same image): E2B-8k job_d9jg45k89ikduq9ss6fg (4×H100), E4B-8k
job_d9jg4q9q1fpdvq22m7u0 (8×H100), borrowing false, priority high.

**Status (2026-07-27 ~01:15Z). v20 WORKS — production runs live.** The harness-validated v20 quad all
passed step 0 val at baseline and trained: E2B twins cleared steps 1–5+ (past v14's all-time record of
4 luck-steps; step-2 post-Adam regime included), E4B twins cleared steps 1–3. Consolidated per the
goal (one run per model, borrowing false): **E2B = job_d9j9k0c89ikd2e6dlipg / wandb `bo3fu4ow`
(4×H100, util 0.25, offload), E4B = job_d9j9kh9q1fpdkf56p82g / wandb `fsrp64mz` (8×H100, util 0.3,
offload)** — DeepScaleR strict-4/4, 12-shot, 20k max response, seed 42, priority high. -brw twins
cancelled healthy (flushed steps 5/3 on exit). Watchpoints: step-10 val, step-25 checkpoint + HF push.
Deferred: math-verify trace spot-check + response-length distribution; perf debt ~8 min/step (micro=1).
Full forensic detail in memory `gemma4-verl-rl-enablement.md`.

---

## Archived entries (out of scope after the 2026-10 repo cleanup)

Entries only about dropped work (Gemma 3 incl. the DeepScaleR 4/4 filtering and 1B/4B RL, the Ouro loop study, Qwen3-30B-A3B as a
distillation student) were removed from the log above; one line each, newest first.

- 2026-10-09 — pass@32 evals: Qwen3-30B-A3B-Base vs Qwen3-4B-Base vs 4B->30B distilled students — the 4B->30B students fall to the 4B teacher's level within 250 steps and stay flat (s1000 mean@32 medium 18.2 / hard 7.9 vs 4B base 20.8 / 8.6 and 30B base 27.9 / 13.0) — full text in git history (commit 55a95cce)
- 2026-10-07 — Qwen3-4B-Base -> Qwen3-30B-A3B-Base distillation (step 2): PREPARED, NOT LAUNCHED — later ran on 8 GPUs and finished both bands (val KL medium 0.0620 -> 0.0387, hard 0.0983 -> 0.0324 @1000); the untied-lm_head FSDP2 deadlock was fixed with VERL_FSDP2_WRAP_EMBED_LM_HEAD=0 — full text in git history (commit 55a95cce)
- 2026-10-07 — Qwen3-4B-Base -> 30B-A3B distillation, step 1: top-128 teacher traces (ScaleTrain, 1 GPU per band) — both bundles VALID (48,300 rows each; 56.7M / 60.6M response tokens medium / hard); the untrained 4B needed --restrict-to-tokenizer-vocab — full text in git history (commit 55a95cce)
- 2026-10-03 — Ouro looped-LM baseline evals (1 vs 4 loops, 12-shot vs 0-shot) — 24/24 done; 4-step 0-shot best (2.6B 68.6 / 55.5 / 41.0 mean@4 easy / medium / hard), 12-shot 20-29 pts worse, 1-step ~0-11 — full text in git history (commit 55a95cce)
- 2026-07-22 — 1B-PT RL relaunch on the strict 4/4 split + heavy wandb trace logging — Gemma 3 1B; added per-step `train/generations` W&B tables; launch blocked by Ray startup timeouts on the overloaded box (load-gated retry armed) — full text in git history (commit 55a95cce)
- 2026-07-22 — Strict boxed-only grading + full strict re-eval of GEMMA3_PT_EVAL_REPLICATION.md — strict boxed-only math_verify became the default; strict ~= lenient for greedy, lower for temp-1.0 sampling (DeepScaleR-250 4B 4.0 -> 1.6) — full text in git history (commit 55a95cce)
- 2026-07-22 — DeepScaleR 4/4-subset RL: 1B x2 seeds (local) + 4B x1 (ScaleTrain) — Gemma 3 RL on the 10,404-q 4/4 subset (train 10,204 / val 200, HF JWei05/DeepScaleR-4of4-RL); launched, then superseded by the strict 4/4 split — full text in git history (commit 55a95cce)
- 2026-07-21/22 — DeepScaleR difficulty filtering (via Gemma-3-4B-IT pass rate) + 4B-PT check — Gemma-3-4B-IT x4 over 40,315 q (mean@4 38.8%, pass@4 53.7%; 46.3% 0/4, 25.8% 4/4); Gemma-3-4B-PT greedy only 19% on the 4/4 bin — full text in git history (commit 55a95cce)
