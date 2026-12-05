# Eval index: run -> checkpoints -> x32 summary

Copies of the plan files of the two x32-eval plan directories of the Qwen3 v2 TIS runs, read on 2026-12-05 00:15 UTC. One file is
the plan of one 4-GPU eval job: the checkpoints it covers (run id, step, validation accuracy at that step), the S3 URI of each
checkpoint's `summary.json`, the task manifest (S3 URI and sha256) and the launch and supervisor commands.

| Folder | Source (under `<repo>/.scale_train_supervisors/`) | Written by | Files | Bytes |
|---|---|---|---|---|
| `rule_evals/` | `qwen3-v2-tis-pareto-eval32-20261201/plan-rule-*.json` | `../prepare_rule.py` | 14 | 179,210 |
| `opd_evals/` | `qwen3-v2-tis-opdrule-eval32-20261202/plan-b*.json` | `../prepare_opd_evals.py` | 20 | 196,743 |

The copies differ from the originals in one way: the checkout path is written `<repo>` and the home directory `<home>` (they occur
in `launch_argv` and `supervisor_argv`). The originals total 383,851 bytes. The files hold no token or key: `--env-vars` lists 12
job settings (cluster, eval size, S3 root, manifest URI and sha256, W&B entity / project / org, vLLM wheel URI and sha256), and
credentials reach the job through `--dotenv <repo>/.env`, which is named, not included. The task manifests (`tasks-*.json`), run
directories, `launch.log` and pod logs were not copied.

This is a dated snapshot, not a mirror: it holds every `plan-rule-*.json` and the OPD-evals batches b1 to b20 (b20 was
launched 2026-12-04 05:24 UTC), and later batches are not added here. The live plan directories keep changing while the watchers
run (`../watch_extra.py`, `../watch_opd_evals.py`): a new batch adds a file, a pool switch rewrites one. On 2026-12-05 04:05 UTC
the live OPD-evals directory also held `plan-b21.json` to `plan-b23.json` (group `r4`; 3, 3 and 2 students; launched 2026-12-05
01:12, 02:12 and 02:53 UTC), and the live rule-evals directory held the same 14 `plan-rule-*.json` files as this copy. On 2026-12-05
20:37 UTC it also held `plan-b24.json` to `plan-b28.json` (group `r3`; 3, 1, 1, 1 and 1 students) and, in the rule-evals directory,
`plan-rule-extra-q3-8b-v2tis-extreme-mb32-g16-s42.json` (5 checkpoints, launched 2026-12-05 13:22 UTC). Newer
plans are only in the two source directories of the main checkout (table above). The last column of the tables below is the
first 12 hex digits of the sha256 of the original file at the time of the copy; compare it with `sha256sum` of the live file to
see whether that plan changed since (all 34 were unchanged on 2026-12-05 03:55 UTC).

## What a file holds

- `rule_evals/*.json`: `candidates[]`, one per checkpoint, with `run_id`, `band` (dataset band id), `band_name` (board name),
  `size`, `mb`, `step`, `flops` (cumulative training FLOPs at that step), `validation` (mean@16 at that step), `name` and
  `summary_uri`. In the `plan-rule-*` files `optimal` marks the best-validation step of the run, the last step of the rule.
- `opd_evals/*.json`: `runs[]`, one per OPD student, with `run_id`, `band`, `size`, `best_step` and `candidates[]` (`step`,
  `validation`, `name`, `summary_uri`): the three checkpoints with the best validation accuracy (`k` = 3).
- Both: `group` (`r3` = dataset pin c958fae5, `r4` = 252cb245; `seeds` and `extra` are rule batches of single runs), `eval_root`,
  `manifest_s3_uri`, `manifest_sha256`, `n_tasks` (checkpoints this job evaluates), `launch_argv`, `supervisor_argv`,
  `prepared_at`, `launched_at`, `status`, `supervisor_pid`, `authorization`, `doc` (the planner's docstring at the time).
- `summary_uri` is `<eval root>/<name>/<band>/summary.json`. A checkpoint that already had x32 grades is listed with the
  `summary_uri` of that earlier eval and is not a task of the job ("reused" below = checkpoints - tasks). The earlier evals are
  the top-5 x32 evals under `s3://scale-ml/genai/rl-distill/qwen3-v2-tis-r3-eval32-topk-20261118` and
  `.../qwen3-v2-tis-r4-eval32-topk-20261120`, and for `plan-rule-r3` / `plan-rule-r4` also the every-50-step grid evals that
  ran under the same eval root before the rule (see "Not copied" below).
- A plan records what was planned and launched. Whether a `summary.json` exists is on S3 only and was not checked for this copy
  (not verified).

"Pool" is the pool of the launch command in the file: `borrowing` has `--allow-borrowing`, `dedicated` does not; "moved Nx" counts
the entries of `pool_history`, written by `../eval_switch.py` when it moved the queued job to the other pool.

## rule_evals/ (x32 evals of RL checkpoints)

145 rule checkpoints of 36 runs (the 24 group-16 seed-42 sweep runs, the 4 extreme seed reruns and the 8 smallest-rung runs),
106 tasks. 10 of the 145 summaries are under the two top-5 eval roots, 135 under
`s3://scale-ml/genai/rl-distill/qwen3-v2-tis-pareto-eval32-20261201`.

| File | Bytes | Group | Runs | Checkpoints | Tasks | Launched (UTC) | Pool | Original sha256 |
|---|---|---|---|---|---|---|---|---|
| `plan-rule-extra-q3-1p7b-v2tis-easy-mb32-g16-s42.json` | 9,137 | extra | 1 | 4 | 4 | 2026-12-04 00:34 | borrowing | `d9f9f89397fb` |
| `plan-rule-extra-q3-1p7b-v2tis-extreme-mb32-g16-s42.json` | 9,279 | extra | 1 | 4 | 4 | 2026-12-04 02:49 | borrowing | `0ab42779b065` |
| `plan-rule-extra-q3-1p7b-v2tis-hard-mb32-g16-s42.json` | 9,147 | extra | 1 | 4 | 4 | 2026-12-04 00:19 | borrowing | `72513f1a6be1` |
| `plan-rule-extra-q3-1p7b-v2tis-very_hard-mb32-g16-s42.json` | 9,345 | extra | 1 | 4 | 4 | 2026-12-04 09:35 | borrowing | `dfe3b164559d` |
| `plan-rule-extra-q3-4b-v2tis-easy-mb16-g16-s42.json` | 9,100 | extra | 1 | 4 | 4 | 2026-12-04 01:04 | borrowing | `f3bcb8e1b30c` |
| `plan-rule-extra-q3-4b-v2tis-extreme-mb16-g16-s42.json` | 9,238 | extra | 1 | 4 | 4 | 2026-12-04 03:35 | borrowing | `404e4946943c` |
| `plan-rule-extra-q3-4b-v2tis-hard-mb16-g16-s42.json` | 9,080 | extra | 1 | 4 | 4 | 2026-12-04 07:20 | borrowing | `df4c8bae16ca` |
| `plan-rule-extra-q3-4b-v2tis-very_hard-mb16-g16-s42.json` | 8,637 | extra | 1 | 3 | 3 | 2026-12-04 02:49 | borrowing | `b644ca376fea` |
| `plan-rule-r3.json` | 33,098 | r3 | 12 | 48 | 21 | 2026-12-03 02:13 | borrowing | `528e041e24d0` |
| `plan-rule-r4.json` | 32,868 | r4 | 12 | 44 | 32 | 2026-12-02 19:50 | dedicated | `f92777b37ad7` |
| `plan-rule-seeds-1p7b-s43.json` | 10,434 | seeds | 1 | 6 | 6 | 2026-12-03 10:57 | borrowing | `1bf8af53a0e2` |
| `plan-rule-seeds-1p7b-s44.json` | 10,400 | seeds | 1 | 6 | 6 | 2026-12-03 06:26 | borrowing | `00e049d03df8` |
| `plan-rule-seeds-4b-s43.json` | 9,681 | seeds | 1 | 5 | 5 | 2026-12-03 00:25 | borrowing | `9be75da7f339` |
| `plan-rule-seeds-4b-s44.json` | 9,766 | seeds | 1 | 5 | 5 | 2026-12-03 02:56 | dedicated (moved 1x) | `925434528a14` |

- Not copied: `plan-4b-r3.json` and `plan-4b-r4.json` of the same plan directory (original sha256 `ddeaa5fd3509` and
  `23a8bc6867d1`), the every-50-step grid evals of the 4B sweep runs, launched 2026-12-01 20:41 and 2026-12-02 17:51 UTC before
  the checkpoint rule replaced the grid. They list 93 checkpoints of 6 runs and 77 checkpoints of 5 runs, every `summary_uri`
  under this eval root; how many of those evals finished is not recorded in the files (not verified). The run board reads
  them in the plan directory only when it has no `plan-rule-*.json` there (`pareto_r3.results`). 37 of their checkpoints are
  rule checkpoints and are listed in `plan-rule-r3.json` (22) and `plan-rule-r4.json` (15) with the same `summary_uri`.
- `plan-rule-r4.json` has a `note`: its launch record was restored on 2026-12-02 after a re-prepare without `--launch` overwrote
  it; the manifest digest is the one that was launched.
- `plan-rule-extra-*`: one file per smallest-rung run (4B mb16, 1.7B mb32), planned by `../watch_extra.py` when the run finished.
  There is no file here for the Qwen3-8B extreme run: it finished after the copy (2026-12-05 13:14 UTC); its plan is in the
  live directory only.

## opd_evals/ (top-3 x32 evals of the OPD students)

52 students, 155 checkpoints, 146 tasks. The 9 reused checkpoints belong to three students (`q3-opdt3-*`) that were distilled
before the rule from a checkpoint that is also a rule teacher (medium mb64 step 550, hard mb256 step 450, extreme mb256 step
1050). Their earlier top-5 x32 evals are reused, cut to the top 3; the entries carry `reused_from` (the plan file of the earlier
eval) and `outcome_best_step`.

| File | Bytes | Group | Runs | Checkpoints | Tasks | Launched (UTC) | Pool | Original sha256 |
|---|---|---|---|---|---|---|---|---|
| `plan-b1.json` | 16,757 | r4 | 7 | 21 | 18 | 2026-12-03 04:41 | dedicated (moved 1x) | `2b60c5d79e1b` |
| `plan-b2.json` | 17,768 | r3 | 8 | 24 | 18 | 2026-12-03 06:11 | dedicated (moved 1x) | `f8b56487be74` |
| `plan-b3.json` | 7,313 | r4 | 1 | 3 | 3 | 2026-12-03 07:57 | dedicated | `43b487b50d25` |
| `plan-b4.json` | 7,293 | r4 | 1 | 3 | 3 | 2026-12-03 08:27 | dedicated | `8ed3b5fbb3e6` |
| `plan-b5.json` | 14,856 | r4 | 6 | 17 | 17 | 2026-12-03 08:42 | borrowing | `5559ad3a02cd` |
| `plan-b6.json` | 7,302 | r4 | 1 | 3 | 3 | 2026-12-03 09:22 | dedicated | `40846cde88fc` |
| `plan-b7.json` | 7,283 | r4 | 1 | 3 | 3 | 2026-12-03 10:17 | dedicated | `52aebcff6dfc` |
| `plan-b8.json` | 7,292 | r4 | 1 | 3 | 3 | 2026-12-03 11:33 | dedicated | `4d2a1d4b7926` |
| `plan-b9.json` | 7,271 | r4 | 1 | 3 | 3 | 2026-12-03 12:03 | dedicated | `57380a4093f0` |
| `plan-b10.json` | 7,314 | r4 | 1 | 3 | 3 | 2026-12-03 12:38 | dedicated | `c4d17f0875ee` |
| `plan-b11.json` | 13,876 | r3 | 5 | 15 | 15 | 2026-12-03 12:48 | borrowing | `45902daaa773` |
| `plan-b12.json` | 10,575 | r4 | 3 | 9 | 9 | 2026-12-03 13:23 | borrowing | `8510e420502a` |
| `plan-b13.json` | 7,317 | r4 | 1 | 3 | 3 | 2026-12-03 13:33 | dedicated | `da7a5391dc56` |
| `plan-b14.json` | 7,313 | r4 | 1 | 3 | 3 | 2026-12-03 13:38 | dedicated | `2b1bb3eca9b4` |
| `plan-b15.json` | 10,630 | r4 | 3 | 9 | 9 | 2026-12-03 14:08 | borrowing | `2a7ef36764c6` |
| `plan-b16.json` | 7,319 | r4 | 1 | 3 | 3 | 2026-12-03 15:28 | dedicated | `b8c54c449618` |
| `plan-b17.json` | 7,335 | r4 | 1 | 3 | 3 | 2026-12-03 16:23 | borrowing | `711f9ef36f3b` |
| `plan-b18.json` | 12,243 | r3 | 4 | 12 | 12 | 2026-12-03 16:49 | borrowing | `3e59d54a3f62` |
| `plan-b19.json` | 10,642 | r3 | 3 | 9 | 9 | 2026-12-03 18:14 | borrowing | `ace15195f634` |
| `plan-b20.json` | 9,044 | r3 | 2 | 6 | 6 | 2026-12-04 05:24 | borrowing | `246a51367fb4` |

- `plan-b1.json` has a `reuse_fix`: on 2026-12-03 its reused extreme mb256 student was corrected to the run distilled from the
  step-1050 teacher (the rule teacher); it had pointed at the step-990 one.
- In `plan-b5.json` the student `q3-opdr-4b-extreme-mb256-t200-to-1p7b` has two candidates (steps 250 and 245), so the batch has
  17 checkpoints for 6 runs. The planner takes up to three steps with a validation value; why it had only two for this run is
  not verified.
