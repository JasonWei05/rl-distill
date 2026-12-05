# Launch ledgers of the chess experiments

The record of what was launched from 2026-11-30 on: the files the launch scripts wrote next to themselves in the
devbox directory `figs/` (outside git), copied here with their modification times on 2026-12-05 00:28 UTC
(`fkl_b3/launched_ablation.json` again at 02:19; compared with the live file at 03:54: identical, 78 runs;
`sweep2/driver_state_20261205T1930Z.json` at 20:31, after the sweep's end). The
copies are byte for byte but for one change: a `plan` field that held the absolute devbox path of a local plan file
now holds its path under `figs/` (`bands/plans_b3/chess-b3-p0.json`), the directory in front of it removed; that is
438 values in six files (`bands/runs_b*.json`, `fiveb/runs.json`, `sweep2/runs.json`, `sweep2/driver_state_*.json`).
Each sub-directory is the `figs/` directory of the same name. No driver or page builder reads these copies by default:
each takes a ledger's path as an argument (`drivers/opd_waves.py --runs`, `drivers/pick_teachers.py --runs`,
`reports/*.py --runs / --teachers / --continued`). `tests/test_drivers_opd.py` reads them all.

**Plans are on S3, not here.** A ledger names runs and pods; a run's exact `fastrl.py` command line is in the plan of
its pod, which `launch_synth_st.sh` uploads as `s3://scale-ml/genai/rl-distill/synth/plans/<TAG>.json`, `<TAG>` being
the pod's tag (for a pod queued on both capacity pools, `<prefix>g<k>` and `<prefix>d<k>` hold the same plan). The
`plan` fields in the ledgers are the launch-time paths of the local plan files on the devbox, relative to `figs/`
(seven rows of `fiveb/runs.json` were written relative to `figs/fiveb/`). Run dirs are
`s3://scale-ml/genai/rl-distill/synth/runs/<data>/rls/<run>` (RL) and `.../runs/<data>/opd/<run>` (distillation), with
`<data>` = `chess_rlb_b<1-4>full`.

## Files

"code ref" is the commit the pods ran (`CODE_REF`). "status" is as of the copy: run counts are `COMPLETE.json` files in
the devbox's mirrors of the S3 run dirs, and the time is the newest of them. One file is a **snapshot of live state**
and is stale: `fkl_b3/launched_ablation.json`.

| file | experiment | runs | code ref | pods | launched (UTC) | status |
|---|---|---|---|---|---|---|
| `fiveb/runs.json` | 5B ladder on B1: 50m, 100m, 200m, each 2 rates x 8 batch sizes | 48 | 65f758d8 | `chess-5b<size>-b<k>`, one run per pod; seven 50m rows carry `chess-5b50m-ext4m`, the pod that continued them to 4M rollouts (ledger rewritten 2026-12-01 00:46) | 2026-11-30 06:02 | complete: 48 of 48, last 2026-12-01 12:10 |
| `bands/runs_b2.json` | B2 RL ladder: 20m, 50m, 100m, 200m, each 2 rates x 8 batch sizes | 64 | 7b7e8dac | `chess-b2-<size>-b<prompts>-<lo\|hi>`, one run per pod | 2026-12-01 08:25 | complete: 64 of 64, last 2026-12-02 13:23 |
| `bands/runs_b3.json` | B3 RL ladder, the same grid | 64 | 7b7e8dac | `chess-b3-p0..10` (`drivers/pack_ladder.py`) | 2026-12-02 06:16 | complete: 64 of 64, last 2026-12-03 18:13 |
| `bands/runs_b4.json` | B4 RL ladder, the same grid | 64 | 7b7e8dac | `chess-b4-p0..10` | 2026-12-02 06:16 | stopped 2026-12-02 16:30 at the user's request: 7 of 64 complete |
| `opd_b2/launched.json` | B2 distillation: the ladder's 50m, 100m and 200m checkpoints into the 5B base of every smaller size | 138 | b2897e13 | 13 waves `chess-opd-b2w0..12-<g\|d><k>` | 2026-12-02 04:02 to 13:46 | complete: 138 of 138, last 2026-12-02 17:27 |
| `opd_b2/teachers.json` | B2 distillation: the teacher picks | 35 picks | - | - | written 2026-12-02 18:37 | all 35 final |
| `opd_b3/launched.json` | B3 distillation, as B2's | 150 | b2897e13 | 20 waves `chess-opd-b3w0..19-`; queued pods relaunched as `chess-opd-b3s0-`, `chess-opd-b3s1-` | 2026-12-02 06:45 to 2026-12-03 17:11 | complete: 150 of 150, last 2026-12-03 18:34. 12 runs have a teacher that is not a final pick (picked before every ladder pod had started) |
| `opd_b3/teachers.json` | B3 distillation: the teacher picks; also the same-size control's teachers (its 50m and 100m) | 35 picks | - | - | written 2026-12-03 18:44 | all 35 final |
| `opd_b4/launched.json` | B4 distillation, as B2's | 102 | b2897e13 | 14 waves `chess-opd-b4w0..13-`; relaunches `chess-opd-b4w0r-`, `chess-opd-b4w1r-`, `chess-opd-b4s0-` | 2026-12-02 07:14 to 15:46 | stopped with the B4 ladder: 81 of 102 complete. Its picks were not final and are not kept |
| `fkl_b3/runs.json` | B3 RL ladder of the forward-KL students (`chess/bases/fkl20m_<size>_5B`): 50m, 100m, 200m, each 2 rates x 8 batch sizes | 48 | 7b7e8dac | `chess-fkl-b3-p0..9` (`drivers/pack_ladder.py --fkl`); queued pods relaunched as `chess-fkl-b3s-<g\|d>0..35` | 2026-12-02 22:33 | complete: 48 of 48, last 2026-12-04 15:31 |
| `fkl_b3/launched.json` | start-matched distillation: the forward-KL students' checkpoints into the 20m 5B base and the smaller forward-KL students | 138 | b2897e13 | 22 waves `chess-opd-b3fklw0..21-` | 2026-12-02 23:09 to 2026-12-04 15:40 | complete: 138 of 138, last 2026-12-04 17:18 |
| `fkl_b3/launched_same.json` | same-size control: the B3 ladder's 50m and 100m checkpoints into the forward-KL student of the same size | 48 | b2897e13 | 1 wave `chess-opd-b3samew0-<g\|d>0..23` | 2026-12-03 21:58 | complete: 48 of 48, last 2026-12-04 02:00 |
| `fkl_b3/launched_ablation.json` | under-training ablations of six same-size runs: 2,000 steps, reverse KL, off-policy then on-policy, cosine decay, 2x, 4x, 8x and 15x rate | 78 runs, 24 of them cancelled | by wave: w0 long b2897e13, w1 rkl 625bbc50, w2 hyb not recorded, w3 hyb 5252d9b3, w4 cos 86e2d561, w5 lr (2x, 4x), w6 lr (8x) and w7 lr (15x) 625bbc50 | `chess-opd-b3longw0-`, `chess-opd-b3rklw1-`, `chess-opd-b3hybw2-`, `chess-opd-b3hybw3-`, `chess-opd-b3cosw4-`, `chess-opd-b3lrw5-`, `chess-opd-b3lrw6-`, `chess-opd-b3lrw7-` | 2026-12-04 04:34 to 2026-12-05 01:27 | **snapshot of live state** at 2026-12-05 03:54 (copied 02:19, the live ledger unchanged since; counted in the mirror as synced at 03:39): 42 of 78 complete, last 2026-12-05 00:14; 24 are wave 2, cancelled 2026-12-04 07:00; the 12 of waves 6 and 7 were training. `drivers/opd_waves.py` (`ABLATIONS`) and `reports/ablation_report.*` hold the variants of this copy. The live ledger has moved on since: at 2026-12-05 20:31 it held 102 runs in 10 waves. Wave 8 (`chess-opd-b3lrw8-`, 19:42, 6 runs `_rkl_lr16x`) and wave 9 (`chess-opd-b3k1lrw9-`, 19:43, 18 runs `_lr4x`, `_lr8x`, `_lr16x`: the k1 loss at 4, 8 and 16 times the rate) are not in this copy, in `ABLATIONS` or in the page template |
| `fkl_b3/teachers.json` | start-matched distillation: the teacher picks | 35 picks | - | - | rewritten every 30 minutes by the wave loop; this copy is of 2026-12-05 00:00 | all 35 final (the ladder is complete) |
| `opd/node/c500/runs.json` | B1 distillation, the continuation to 500 steps: 104 runs continued from step 250 and 22 started new | 126 | not recorded | `chess-opd-c500-<g\|d>0..33` | 2026-12-01; its race watcher started 20:27 | complete: 126 of 126, last 2026-12-02 03:16 |
| `opd/teachers_200m.json` | B1 distillation, node 2: the 200m's teacher picks; `plans/opd_plan.py` `node2_plan` makes 66 runs of them | 11 picks | b2897e13 | `chess-opd-node2` | picked 2026-12-01 03:00, launched 03:01 | the 66 runs are complete (44 of them continued and 22 started by the continuation above) |
| `sweep2/runs.json` | even-validation sweep on B1, seed 0: 20m and 50m, each 9 batch sizes x 6 rates, with the pods of the first launch | 108 | 7b7e8dac | `chess-sw0-<g\|d>0..5`, `chess-sw0r-<g\|d>0` | 2026-12-03 21:41 | superseded 2026-12-03 22:21: those pods were cancelled and the runs handed to the driver (next row). Kept as the list of the sweep's 108 seed-0 runs and of the first launch's pods |
| `sweep2/driver_state_20261205T1930Z.json` | even-validation sweep: the driver's final state | 187 runs: 108 seed 0, 79 seed 1 | 7b7e8dac | `chess-swp0..96` | 2026-12-03 22:24 to 2026-12-05 13:03 | complete (the driver wrote `DONE` at 2026-12-05 19:30): of 97 pods, 42 done, 46 cancelled, 7 failed, 2 dead; 108 of 108 seed-0 and 79 of 79 seed-1 runs complete (`figs/sweep2/status.txt` of 19:30) |

Where a code ref is not in the ledger itself: the distillation waves' is the constant of the script that launched
them (`b2_wave.py`, `band_wave.py`, `fkl_wave.py`, `ablation_wave.py` in `figs/`), node 2's is in its launch log, and
the sweep driver's is the owning session's statement. Dates of stops come from that session's notes.

## The launches and the drivers

The scripts in `drivers/` are the versions in git of the `figs/` scripts that made these launches; how each driver
behaves differently from its `figs/` script is listed in `../README.md`, section Drivers. What the table above does not
say, and where a launch was made differently from what the driver does:

- **Ladders** (`drivers/pack_ladder.py`). B3, B4 and the forward-KL students' B3 ladder were packed onto pods as the
  driver packs them. B2's 64 runs went out as one-GPU pods, one per run, from `rl_scale_plan.band_plans`' own plans,
  launched inline. All four ran code ref 7b7e8dac, the commit that added `band_plans`.
- **Splits** (`drivers/split_pods.py`): queued pods of several GPUs, cancelled and relaunched as one-GPU pairs.

  | split (UTC) | pods of | prefix | plan stem | pairs | code ref | deadline |
  |---|---|---|---|---|---|---|
  | 2026-12-02 09:21 | B3 distillation waves | `chess-opd-b3s0-` | `b3s0` | 12 | b2897e13 | 48 h (the launcher's default) |
  | 2026-12-02 10:47 | B3 distillation waves | `chess-opd-b3s1-` | `b3s1` | 2 | b2897e13 | 48 h |
  | 2026-12-02 10:47 | B4 distillation waves | `chess-opd-b4s0-` | `b4s0` | 2 | b2897e13 | 48 h |
  | 2026-12-02 23:09 | the forward-KL students' B3 RL ladder (`chess-fkl-b3-p*`) | `chess-fkl-b3s-` | `split` | 36 | 7b7e8dac | 120 h |

- **Distillation waves** (`drivers/opd_waves.py`, `drivers/pick_teachers.py`). The driver takes the ladder's planned
  runs from its launch ledger, so a run that is still queued holds every bin of teacher picks open. B2's picker read
  the planned runs from the mirror (a queued run did not hold a bin open); its ladder was one pod per run and every one
  of the 138 runs has a final teacher. The B3 and B4 waves of 2026-12-02 before 15:19 were picked the same way: 12 of
  B3's 150 runs, and 26 of B4's when counted that day, have teachers that a later-starting ladder run beat. B3's waves
  0-3 and 6 and B4's 0, 1 and 3-6 went out as pods of several GPUs (the ledgers' "groups" are their GPUs), waves 0 and 1
  as single pods `chess-opd-<band>w<w>-p<k>`; pods that stayed queued were relaunched as one-GPU pairs (the splits
  above). One rule of the driver's picker differs from the three scripts that picked (`b2_wave.py`, `band_wave.py`,
  `fkl_wave.py`): for the 4,096-rollout teacher a complete ladder run counts as past 8,192 rollouts, where those scripts
  compared its last validation and a run that ended earlier would have held the pick open for ever. No ladder run that
  saves the 4,096-rollout checkpoint ended before 8,192 rollouts (the devbox mirrors of the B2, B3, B4, forward-KL B3
  and 5B ladders, read 2026-12-05), so no pick differs.
- **Ablations** (`fkl_b3/launched_ablation.json`). Wave 2 (runs `_fkl_off<N>` and `_rkl_off<N>`: one loss in both
  phases) was cancelled at 2026-12-04 07:00 and replaced by wave 3. The experiment was open at the copy: the ledger (78
  runs in 8 waves), the variants in `drivers/opd_waves.py` (`ABLATIONS`: the 54 runs of the other seven waves) and the
  page template `reports/ablation_report.html` are those of `figs/fkl_b3` at 2026-12-05 03:54, where the ledger, the
  wave script, the page builder and the template were last written at 01:27. They were written again at 19:42 to 19:46
  for waves 8 and 9 (the table row above), which this copy, `ABLATIONS` and the template do not have. A variant added there later needs
  `ABLATIONS`, this ledger and the template updated together (with fewer runs in the ledger than `ABLATIONS` makes,
  `opd_waves.py --launch` launches the rest).
- **Forward-KL students** (`drivers/fkl_local.py`; devbox GPUs, no ledger: `PROGRESS_LOG.md`, 2026-12-02). The driver
  prints the runs' commands; the runs were started by shell scripts in their work dir, `/tmp/jw_fkl`, with the band
  data in `/tmp/synth/data`, and their traces and students were uploaded under the study's S3 root. Two things ran
  differently from the commands the driver prints: round 2's n = 128 evaluations of the picked runs used
  `fkl_eval.py`'s default 60 GB cache budget (the driver prints `--mem-gb 48`), and the 200m run at lr 5e-4 was stopped
  by hand at step 2,500.
- **B1 node 2** (`opd/teachers_200m.json`). The 200m's picks were made once the sixteen 200m runs of the 5B ladder were
  complete; the 66 runs `node2_plan` made of them ran on 8 dedicated GPUs.
- **Even-validation sweep** (`drivers/ev_sweep.py`). The first launch (`sweep2/runs.json`) built its jobs with
  `rl_scale_plan.py` at b36ddc86 and packed them into pods by simulated makespan, each pod queued on both pools. The
  driver's launches (`chess-swp<n>`, from 2026-12-03 22:24) built theirs with `rl_scale_plan.py` at 5948948f. The
  driver that ran kept its cache in `/tmp/synth/sweep2_cache` and had no dry run; `drivers/ev_sweep.py` keeps the cache
  in the state dir and launches only with `--launch`. `reports/ev_sweep_report.py` and its template are the git
  versions of the sweep's page builder in `figs/sweep2` (`build_sweep.py`, `template_sweep.html`), which had not
  changed there since 2026-12-04 21:44 when checked at 2026-12-05 20:30, after the sweep's end.

## Formats

- Ladder ledgers (`fiveb/runs.json`, `bands/runs_b*.json`, `fkl_b3/runs.json`): `code`, `launched` and `runs`, one row
  per run with its pod `tag`, `run` name, `size`, `B` (16 x prompts: rollouts per update), `lr`, `budget` (rollouts)
  and `borrow` (borrowed or dedicated GPUs). `drivers/pack_ladder.py` writes this form. `sweep2/runs.json` has `code`,
  `runs` (each row with its pod number and `prefix`), `waves` and the `superseded` note.
- Wave ledgers (`launched*.json`): `runs`, the run dirs under the S3 root in launch order, and `waves`, each with its
  pod `prefix`, `pods`, `runs` (how many of the list are its) and `time`. `drivers/opd_waves.py` reads and extends
  this form (it also records each wave's `code`).
- Teacher picks (`teachers.json`): per teacher size, `[run or "BASE", rollouts, RL TFLOPs, pass@1 %, final]`
  (`drivers/pick_teachers.py`); `opd/teachers_200m.json` is one size's list without the last column.
- `opd/node/c500/runs.json`: `continue` and `fresh`, lists of distillation run names (`reports/opd_report.py
  --continued`).
- `sweep2/driver_state_*.json`: `drivers/ev_sweep.py`'s `driver_state.json` (pods, queue, flagged cells, seed-1
  budgets, pool failure times) as the driver in `figs/sweep2` wrote it.

## Not here

The B1 distillation's first two nodes have no ledger: their runs are the plans of `plans/opd_plan.py` (`node_plan`:
52 runs of `TEACHERS`; `node1_plan`: 16 runs of `EARLY_TEACHERS` and `EXT`). By the notes of the session that launched
them they ran as `chess-opd-node0d` on code ref 33d025d9 and `chess-opd-node1` on 04dff113, both 2026-11-30. Logs
(`driver.log`, `race_*.log`, `autorun.log`), status files and the local plan files stayed in `figs/`.
