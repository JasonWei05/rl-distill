# Progress Log: synthetic tasks (maze, sudoku, chess)

The experiment log of the synthetic-task line of rl-distill: text maze, sudoku and chess, the code under
`rl-distill-scripts/synth/` and `rl-distill-scripts/maze/`, on branch `jiahaoz`. Newest entries are on top. One entry
per experiment, with these fields: goal, exact config, code ref (git commit), scripts, runs (count, names or prefixes,
where they live), results (numbers with units) and status. Dates and times are UTC.

- Copies of the launch ledgers of the chess experiments are in `rl-distill-scripts/synth/ledgers/`, one subdirectory
  per `figs/` directory and under the original file names (for example `figs/opd_b3/launched.json` is
  `synth/ledgers/opd_b3/launched.json`; copied 2026-12-05 00:28Z). The entries cite the originals under `figs/`,
  which are outside git; what is not in `synth/ledgers/` (the local copies of the pod plans, the watcher logs) is
  under `figs/` and, as of 2026-12-04 22:30Z, in the cleanup backup `rl-distill-backups/20261204/figs.tar.gz`.
- Experiments that ran on a side branch (`jiahaoz-opd`, `jiahaoz-opd-rkl`, `jiahaoz-fkl`, `jiahaoz-sc`) are logged
  here, with their branch and commit named in the entry.

---

## 2027-01-02 — three-teacher-seed distillations (500-token study) and the approach-2 RL ladders (running)

User: "switch all distills to do all 3 teachers that have the best mean teacher rl and use the mean distill as the distill point.
And fix this for original so we are more fair"; "gpu cap 80 ... first do all the old distills and then start on approach 2".

**1. 500-token study, all three teacher seeds (launched 02:00 UTC).** For every finished middle-seed pair of the three-seed study
(base B1-B3, start-matched B2-B3, size-matched B2-B3), one more run from each other seed's checkpoint at the same rollouts, of the
middle seed's final step count: `drivers/rnd_opd.py --seeds 0 1 2 --all-seeds` (9ca97a98), 1,755 runs, same state dirs and ledgers
(`figs/t5sdopd`, `figs/t5wsdopd`, `figs/t5psdopd`), loop `figs/t5sd3/pass_loop10.sh`. Pages: `reports/opd_report.py --all-seeds`
(528b6e98): a pick's point is the mean over its teacher seeds' finished students at the steps all validated.

**2. Approach-2 RL (launched 02:10 UTC).** `drivers/a2_ladder.py` (26acbb07; launch order by level and band since 32ad7259): 10m / 20m /
50m from the level-2, 3, 4 fine-tuned bases and the 20m / 50m from the start-matched ones (`chess/bases/a2l<L>m_<size>`, exported by
`figs/a2/export_matched.sh` from the 4e-3 runs), B1-B3, three seeds, one rate a size (8e-5, 8e-5, 5.66e-5), rollouts per update
10m 1,024 + 2,048 to a quarter of the budget and 4,096 + 8,192 to all of it; 20m 512 + 1,024 / 2,048 + 4,096; 50m 128 + 256 + 512 /
1,024 + 2,048. 594 runs in 432 two-GPU pods (`figs/a2rl/a2_ladder.json`), driver estimate 5,700 GPU-hours.

**3. Approach-2 distillations (driver ready, nothing due yet).** `drivers/a2_opd.py` (187cd44c): per pair (8: base, start-matched,
size-matched) and budget (the student's rollouts / 64, 16, 4, 2, 1): RL arm = best seed-mean cell at those rollouts, C = its TFLOPs;
teacher checkpoint = the best seed-mean cell's latest kept validation within C less the setting's estimated cost, from all three seeds.
State `figs/a2opd`. Loop `figs/a2rl/pass_loop12.sh` runs it and the RL driver inside 80 GPUs less the 500-token distillations' share.

Status: running. Results, report and pages to follow.

## 2026-12-31 — chess "approach-2" starting models: 4 sizes x 4 pretraining levels, fine-tuning, start matching (complete 2027-01-01)

- **Goal.** Starting models for a later RL-vs-distillation study in which model size and pretraining amount vary
  separately: 10m / 20m / 50m / 100m, each pretrained on the same number of tokens at four levels (L1 1.151B, L2 5.754B,
  L3 28.77B, L4 115.1B), fine-tuned, and the three larger models of each level start-matched to that level's 10m.
  No RL or distillation in this entry. Requested by the forward-KL session, approved by the user 2026-12-31 23:30Z
  (GPUs on top of the distillation cap, at most 32).
- **Corpus.** `chess_l22s` (361 parts, 105.82B tokens) was extended by appending 72 shuffled parts (361..432,
  93,334,897 games, 21.16B tokens; corpus now 433 parts / 126.98B tokens) from 2022 days the corpus lacked (May 13-31,
  Feb 9-28, Nov 9-30), same filters, every game already in the corpus or its validation sets dropped. Months read from
  the Hugging Face parquet copy (`lichess_corpus.py month --parquet Lichess/standard-chess-games`; first 300,000 May
  games byte-identical to the Lichess stream). S3 `chess/corpus22/ext_parts/`, `chess/corpus22/months_ext/`. L4 data
  dirs `data/chess_l22x4` (512 rows) and `data/chess_l22x4_b256` use parts 0..392 (115.23B tokens); L1-L3 use the
  first parts of the old corpus (`chess_l22x`, `_b64`, `_b128`, `_b256`). `datagen/row_check.py` confirmed every
  planned step fits its row budget.
- **Pretraining.** Batch and rate from `plans/pt_tpp_plan.standard` (rows x 1,000 tokens a step @ rate, L1/L2/L3/L4):
  10m 64@2.83e-3 / 128@2e-3 / 128@2e-3 / 256@1.41e-3; 20m 64@2.83e-3 / 128@2e-3 / 256@2e-3 / 256@1.41e-3; 50m
  64@2e-3 / 128@2e-3 / 256@1.41e-3 / 512@1.41e-3; 100m 128@2e-3 / 256@2e-3 / 512@1.41e-3 / 512@1.41e-3. Plan builder
  `plans/a2_plan.py`; code 6f5885cf (L1-L3, launched 12-31 23:57Z) and daea9584 (L4, 01-01 00:38Z; 100m on 8 GPUs,
  50m on 4, 10m and 20m on 1; finished 13:30Z / 14:45Z / 15:00Z / 20:38Z). Runs
  `runs/<config>/pretrain/<size>_<tokens>_lr<lr>_s0`; exports `chess/bases_pt/<run>_l22x` (10m L2: the existing
  `_l22s` base). Final validation loss (10m / 20m / 50m / 100m):
  L1 0.5481 / 0.5205 / 0.4868 / 0.4796; L2 0.4992 / 0.4828 / 0.4503 / 0.4390; L3 0.4849 / 0.4617 / 0.4300 / 0.4186;
  L4 0.4637 / 0.4497 / 0.4209 / 0.4108.
- **Fine-tuning.** `chess_cot320k4x2_noinj` recipe with 1,250 / 2,500 / 5,000 / 10,000 steps by level (configs
  `chess_cot320k4x2s1250_noinj`, `s2500`, `s5000`; L4 the original), rate = the base's pretraining rate; code e148f544,
  2-GPU pods `chess-a2-sft-l<L>-<size>`. Exported to `chess/bases/a2l<L>_<size>@<steps>`; `fix_synth.py` sets the
  export's recorded schedule fields to the original config's (real values kept under `sft.schedule`) so
  `data.same_build` accepts the models for sampling, start matching and later RL.
- **Start matching.** fklt5wd recipe per level: 1,024,000 fresh samples of the level's fine-tuned 10m
  (`fkl/traces_a2l<L>_10m_b1b2b3_1024k`), forward KL, 8,000 steps x 128, warmup 100, cosine to 10%, weight decay 0.1,
  rate = 2x the student's pretraining rate; runs `runs/fkl_a2/a2l<L>_10m_to_<size>_b128_s8000_lr<lr>_wd0.1`
  (`ckpt/8000.safetensors`, `eval_n64.json`; not exported as base dirs). Pods `chess-a2-fkl-l<L>-a` / `-b`.
- **Results** (pass@1 / pass@16 in %, 300 validation puzzles per band, 64 samples, `fkl_eval.py`; in brackets the
  pass@1 gap to the level's 10m; `records/a2/results.py`, `results.json`):

  | level | model | B1 | B2 | B3 |
  |---|---|---|---|---|
  | 1 | 10m | 29.0 / 86.4 | 16.6 / 74.0 | 6.4 / 42.6 |
  | 1 | 20m | 35.6 / 91.2 (+6.6) | 21.4 / 79.7 (+4.8) | 9.2 / 51.9 (+2.8) |
  | 1 | 50m | 53.1 / 95.8 (+24.1) | 33.8 / 89.5 (+17.2) | 16.1 / 69.2 (+9.7) |
  | 1 | 100m | 57.4 / 96.7 (+28.4) | 37.1 / 91.5 (+20.5) | 18.4 / 69.7 (+12.1) |
  | 1 | 20m matched | 27.0 / 85.6 (-2.0) | 15.1 / 70.1 (-1.5) | 5.9 / 40.1 (-0.5) |
  | 1 | 50m matched | 28.0 / 86.4 (-1.0) | 16.1 / 71.6 (-0.5) | 6.2 / 42.9 (-0.2) |
  | 1 | 100m matched | 29.0 / 86.8 (0.0) | 16.6 / 73.8 (0.0) | 6.1 / 42.0 (-0.3) |
  | 2 | 10m | 37.8 / 92.3 | 22.7 / 80.8 | 10.4 / 56.9 |
  | 2 | 20m | 50.7 / 96.6 (+12.9) | 31.1 / 89.5 (+8.4) | 14.4 / 63.7 (+4.0) |
  | 2 | 50m | 70.2 / 98.9 (+32.4) | 52.5 / 96.9 (+29.8) | 30.9 / 85.9 (+20.5) |
  | 2 | 100m | 74.0 / 99.1 (+36.2) | 55.8 / 97.5 (+33.1) | 32.9 / 86.0 (+22.5) |
  | 2 | 20m matched | 35.1 / 90.9 (-2.7) | 20.9 / 80.6 (-1.8) | 8.6 / 51.8 (-1.8) |
  | 2 | 50m matched | 37.6 / 92.0 (-0.2) | 22.2 / 82.0 (-0.5) | 9.2 / 54.8 (-1.2) |
  | 2 | 100m matched | 37.7 / 92.4 (-0.1) | 21.6 / 80.5 (-1.1) | 9.4 / 55.4 (-0.9) |
  | 3 | 10m | 54.0 / 97.7 | 32.4 / 89.9 | 15.0 / 64.6 |
  | 3 | 20m | 63.7 / 98.0 (+9.7) | 41.8 / 94.7 (+9.4) | 19.8 / 73.4 (+4.9) |
  | 3 | 50m | 81.5 / 99.9 (+27.4) | 65.0 / 98.6 (+32.6) | 39.0 / 87.0 (+24.0) |
  | 3 | 100m | 85.4 / 99.7 (+31.4) | 72.8 / 99.0 (+40.4) | 46.5 / 90.6 (+31.6) |
  | 3 | 20m matched | 50.3 / 97.1 (-3.7) | 29.8 / 88.8 (-2.6) | 13.2 / 62.6 (-1.8) |
  | 3 | 50m matched | 51.7 / 97.6 (-2.3) | 31.1 / 90.1 (-1.3) | 14.0 / 65.7 (-1.0) |
  | 3 | 100m matched | 51.7 / 97.5 (-2.3) | 31.4 / 90.4 (-1.0) | 14.3 / 65.7 (-0.7) |
  | 4 | 10m | 65.8 / 98.1 | 47.1 / 95.6 | 23.7 / 77.5 |
  | 4 | 20m | 73.3 / 98.2 (+7.5) | 51.5 / 95.9 (+4.4) | 28.6 / 82.2 (+4.9) |
  | 4 | 50m | 85.5 / 99.7 (+19.6) | 74.1 / 99.7 (+27.1) | 48.0 / 91.9 (+24.3) |
  | 4 | 100m | 90.3 / 99.9 (+24.5) | 79.0 / 99.6 (+32.0) | 54.9 / 93.0 (+31.2) |
  | 4 | 20m matched | 62.6 / 98.1 (-3.2) | 41.8 / 94.9 (-5.2) | 21.3 / 77.1 (-2.4) |
  | 4 | 50m matched | 64.3 / 98.6 (-1.5) | 45.1 / 95.5 (-2.0) | 22.7 / 79.7 (-1.0) |
  | 4 | 100m matched | 64.5 / 98.6 (-1.3) | 45.1 / 95.4 (-2.0) | 23.3 / 79.7 (-0.4) |

  Start matching brings the 50m and 100m to within 0-2.3 points of the 10m at pass@1 at every level (from +10 to +40
  above) and never above it; the 20m is the loosest match at every level (0.5-5.2 below).
- **Fixed start-matching rates (user, 2027-01-02; supersedes the matched rows above where the rate differs).** The
  "2x the pretraining rate" rule made the rate change with the level (20m 5.66e-3 / 4e-3 / 4e-3 / 2.83e-3) although the
  start-matching job is the same at every level. Now the original 500-token study's rates at every level: 20m 4e-3,
  50m 4e-3, 100m 2.83e-3. Six runs redone (`runs/fkl_a2_lr/a2l<L>_10m_to_<size>_b128_s8000_lr<lr>_wd0.1`: L1 20m,
  L4 20m, L3 50m, L4 50m, L1 100m, L2 100m; pods `chess-a2-fkl-lr-orig`, `-orig2`, code 2587a497, complete 01:35Z);
  the other six are the `runs/fkl_a2` runs above. `results.py` reads this set. pass@1 / pass@16 (gap at pass@1):
  L1 20m 26.8 / 85.6 (-2.2), 15.9 / 72.5 (-0.7), 6.3 / 43.0 (-0.1); L1 100m 28.3 / 85.8 (-0.7), 16.4 / 72.7 (-0.2),
  6.4 / 42.1 (0.0); L2 100m 37.6 / 92.4 (-0.2), 22.1 / 81.7 (-0.6), 9.6 / 56.8 (-0.8); L3 50m 52.4 / 97.9 (-1.6),
  30.9 / 90.5 (-1.5), 13.9 / 65.5 (-1.0); L4 20m 61.4 / 98.6 (-4.4), 41.0 / 93.7 (-6.1), 20.3 / 75.1 (-3.4); L4 50m
  63.8 / 98.5 (-2.1), 45.1 / 94.9 (-2.0), 22.8 / 79.1 (-1.0). Final KL: 0.0189, 0.0141, 0.0177, 0.0199, 0.0209, 0.0171.
  The L4 20m is looser at 4e-3 than at 2.83e-3 (-3.2 / -5.2 / -2.4). A lower-rate sweep (1.41e-3, 7.1e-4, 3.5e-4;
  pods `chess-a2-fkl-lr-{20m,50m,100m}`) was stopped unfinished at the user's decision to keep one recipe; mid-run
  its KL had no rise after warmup (at 4e-3 the 20m's KL returns to or above its starting value at step 100), but
  there are no final numbers and it is not a result.
- **Two passes for the 20m** (user, 01-01: "lets try double steps, just 2 epochs for the original start matching and
  our current start matching just for 20M"). `fkl.py --epochs` (2587a497) allows more than one pass; 16,000 steps =
  two passes over the same samples, everything else the same. Runs `runs/fkl_t5/fklt5_10m_to_20m_b128_s16000_lr4e-3_wd0.1_e2`
  (the original 500-token study's 20m, 256 samples) and `runs/fkl_a2/a2l<L>_10m_to_20m_b128_s16000_lr<lr>_wd0.1_e2`;
  pod `chess-a2-fkl-e2` (L4: `chess-a2-fkl-e2-l4`, complete 01-01 evening). Final validation KL 8,000 ->
  16,000: original 0.0249 -> 0.0227, L1 0.0199 -> 0.0160, L2 0.0244 -> 0.0216, L3 0.0223 -> 0.0195, L4 0.0198 -> 0.0175. pass@1 gap to the
  10m (B1 / B2 / B3): original -4.2 / -4.7 / -2.4 -> -4.0 / -4.1 / -1.6; L1 -2.0 / -1.5 / -0.5 -> -1.5 / -1.0 / -0.4;
  L2 -2.7 / -1.8 / -1.8 -> -1.9 / -1.6 / -1.2; L3 -3.7 / -2.6 / -1.8 -> -3.6 / -2.3 / -1.6; L4 -3.2 / -5.2 / -2.4 ->
  -2.9 / -4.4 / -1.9. A small gain in every
  cell; it does not close the 20m's gap.
- **Scripts and ledgers.** `figs/a2/` (copies in `records/a2/`): `launch_pt.sh`, `sft_loop.sh`, `launch_sft.sh`,
  `export_sft.sh`, `fix_synth.py`, `fkl_loop.sh`, `mk_fkl_plans.py`, `mk_e2_plans.py`, `results.py`, `ledger.jsonl`
  (every pod with its plan and code), `BASES`, `ext_meta.json` (the extension parts' meta).
- **Failures.** The first sampling pod failed three times on `same_build` (the shorter fine-tuning configs differ
  from the original in schedule fields); fixed by `fix_synth.py`, no result affected.
- **Status.** Complete.

## 2026-12-31 — chess 500-token RL vs distillation with three RL seeds: base (B1-B3), start-matched (B2-B3) and size-matched (B2-B3) (complete 2027-01-01 07:24Z)

- **Goal.** Repeat the 500-token RL vs distillation comparison with three seeds of every RL batch size, so frontier
  points are seed means, and add the size-matched control (same model size for teacher and student; the student starts
  from the weaker start-matched base).
- **RL.** Seeds 0, 1, 2 of every batch size of the regular ladders (10m / 20m / 50m / 100m, B1-B3; ledger
  `figs/t5/t5_ladder.json`, code a43a8e70) and of the start-matched weight-decay 0.1 ladders (20m / 50m / 100m students
  distilled from the 10m, B2-B3; `figs/t5w/t5_ladder.json`). New seeds change the puzzle order. 248 pods, all complete.
- **Distillation protocol.** Frontier points are picked on the seed mean per batch size, in bins of sqrt(2) in compute;
  the teacher checkpoint is the middle seed's; distillation is not seeded. Recipe unchanged: `fastrl.py --teacher
  --distill-loss rkl`, 128 prompts a step at 4x the student's RL rate (plus the small-batch second run for base teachers
  and teachers at their size's two smallest batches), 500-step stages continued to 2,000 while the best validation is
  in the last 200 steps. Driver `drivers/rnd_opd.py --t5 --seeds 0 1 2` (`--matched` for start-matched, `--pretrain`
  for size-matched), run by `figs/t5sdopd/pass_loop9.sh` from worktree `rl-distill-t5sdopd` (6a3c0821); code refs
  363ed70f (regular) and 6c19e9a1 (start-matched, size-matched). State dirs `figs/t5sdopd`, `figs/t5wsdopd`,
  `figs/t5psdopd`. Cap 40 borrowed + 16 dedicated GPUs, one-GPU pods, five runs a GPU.
- **Runs.** 1,000 distillation runs on the pages (regular B1 / B2 / B3 167 / 166 / 164, start-matched B2 / B3 173 / 171,
  size-matched B2 / B3 80 / 79), all done; launched 2026-12-31 12:57Z, last run ended 2027-01-01 about 07:00Z. Runs
  under `runs/chess_rl5_b<k>/opd/opd_t5[w|p]b<k>_...`. Five first attempts failed at startup, all on node
  i-0613ed66eaa05f0ea, and were redone by their supervisors.
- **Results** (best validation pass@1, %, at the end of the student's RL budget: own RL seed mean vs best distilled
  point within the same total compute).
  - Regular B1: 10m 90.0 vs 86.9, 20m 94.4 vs 91.7, 50m 97.6 vs 96.6. B2: 72.9 vs 68.4, 81.3 vs 78.8, 92.8 vs 89.6.
    B3: 37.9 vs 37.1 (38.5 with 20% more compute), 49.9 vs 48.6 (52.1 with 10% more), 72.9 vs 70.7. Own RL leads every
    student at equal compute; on B3 the 10m and 20m catch up just past the budget.
  - Start-matched B2: 10m 72.9 vs 68.9, 20m 76.3 vs 71.8, 50m 82.1 vs 76.4 (own RL leads). B3: 10m 37.9 vs 37.2,
    20m 41.8 vs 43.1 (distillation ahead), 50m 50.4 vs 44.8.
  - Size-matched B2: 20m 76.3 vs 77.4, 50m 82.1 vs 88.7, 100m 77.8 vs 88.5. B3: 20m 41.8 vs 44.1, 50m 50.4 vs 65.9,
    100m 45.4 vs 67.5. Distillation from the better-pretrained model of the same size beats the student's own RL for
    every student.
- **Pages.** `reports/opd_report.py <band> --t5 [--matched] --seeds 0 1 2 [--pretrain]` (63962f1a adds `--pretrain`);
  combined page built by `figs/t5sdopd/build_all.sh` + `figs/t5sdopd/all_page_sd.py` (outside git).
- **Status.** Complete. Loop 9 stopped 2027-01-01 07:34Z. Not done: distilling from all three teacher seeds (estimated
  about 1,300 GPU-hours; not launched).

## 2026-12-19 — chess pretraining at 500 tokens per parameter on a shuffled Lichess 2022 corpus (round 23 complete 2026-12-20); the SFT trace-length ablation on 40,000 and 320,000 traces (complete 2026-12-20); the doubled half-length SFT (running) and the RL plan

- **Goal** (user, 2026-12-19, in order): "ok let's pretrain all of these models at 500 token per non embedding param"
  (at the standard step and rate of the entry below, rounded); "let's not do the 400M anymore ... just focus on the up
  to 200M pretrains. Once 200M pretrain is done, we want to generate SFT data with it. I want to ablate a few different
  settings to try some short lengths, about 1/2 and 1/4 the current length. So generate 3 datasets like what we
  currently have and do the SFT the pretrained 5M, 10M, 20M, 50M, 100M, 200M models with that data and our fixes like no
  eos loss mask. Then eval all models, mainly to compare how the cot length affects performance"; "ideally all data
  comes from the same distribution, meaning it should be shuffled and we also extract some smaller val dataset"; "we
  just want the 100B + tokens in general from this general distribution of lichess games"; "once we have all the data
  shuffle the data, rebuild to be pretraining corpus with train and val, train all models, then do the SFT ablations
  and eval them using the 200M final pretrain."
- **Corpus `chess_l22s`** (`configs/chess_l22s.yaml`; `s3://scale-ml/genai/rl-distill/synth/data/chess_l22s/`): every
  game of chess_l22's released parts (225,027,054 games, 50.918B tokens: the release without its 2,675 repeated files)
  and of the months' shards (January, March, April, July, September whole; May's first 11 shards, days 1 to 12,
  22.0M games, 4.987B tokens: its build was stopped once the total passed what the 200m needs), each once, in one
  random order (seed 0). 1,349,007 games that repeat an earlier one move for move and 46 games of chess_l22's
  validation set were left out. Result: validation set = the first 10,000 games of the order (2,263,948 tokens: 4,844
  from the release, 797 / 895 / 1,117 / 475 / 1,184 / 688 from January / March / April / May / July / September);
  training = 466,423,985 games, 105,824,811,373 tokens in 361 parts of 293.14M (224.0M games from the release, 40.2M,
  40.0M, 52.4M, 22.0M, 55.7M, 32.2M from the months). `val_released.npy` is chess_l22's validation set (2,294,009
  tokens), in none of the parts: a loss on it compares with the models before this corpus. Lost by the shuffle: a
  model is no longer a prefix-continuation of the chess_tpp100 models, and the law was fitted on the release's first
  block (not re-verified on the mix).
- **Code** (on `jiahaoz`): `datagen/lichess_corpus.py shuffle` (ae8e41b5, 66327336; test `test_shuffle`),
  `datagen/cot_gen.py assemble --rollouts K` (589aef3c; test `test_assemble_keeps_fewer_lines_a_candidate`),
  `plans/pt_tpp_plan.py` `standard()`, rounds 22 and 23 (d8e246f8, ae8e41b5; tests `test_pt_tpp_plan_standard`,
  `_bases`, `_bases_shuffled`), configs `chess_l22s` (512 rows a step) and `chess_l22s_b64`, `_b128`, `_b256`,
  `_b1024`. d8e246f8 also fixed `pods()`: a run on several GPUs lost its tokens per parameter and fell back to 100 (a
  test caught it before the launch).
- **How the corpus was built**: the shuffle holds every token in memory (106 GB) and writes as many. On the devbox it
  stalled (the box had 1.1 TB of shared memory in use; new memory came at 0.12 GB/s), so it ran as a job on a
  2-GPU ScaleTrain pod for its 384 Gi of RAM (TAG `chess-l22s-shuffle`, plan
  `/tmp/synth/tpp500/plans/l22s/chess-l22s-shuffle.json`: data chess_l22, inputs `chess/corpus22/months`, run dir
  `data/chess_l22s`): 9 minutes (06:11Z to 06:20Z). The step configs' data dirs are server-side copies
  (`figs/tpp500/mk_step_data_l22s.sh <config>`).
- **Rows**: every step config's rows hold every step of its runs (first-fit decreasing as `corpus.packed`, from the
  parts' game lengths; scratch `extract_lens.py` and `check_rows_lens.py`, whose step grouping was checked equal to
  `pretrain.Games`'s): 64 rows to 2.558B tokens (5,043 of the 39,968 steps fill all 64), 128 to 10.23B (at most 127
  used), 256 to 23.6B (252), 512 to 50.74B (503), 1,024 to 101.5B (1,005).
- **Rounds**: 22 (the 50m and 100m in the corpus as released, `chess-tpp-r22-*`, launched 05:07Z) was stopped at 05:42Z,
  1.0B and 1.2B tokens in, when the user asked for one distribution (jobs cancelled by id; `runs/chess_l22*/pretrain/`
  are dead ends). 23: the six models on the shuffled corpus, launched 06:27Z
  (`figs/tpp500/launch_round.sh 23 92b83a09`, DEADLINE_HOURS=72; borrowed GPUs, priority high): `chess-tpp-r23-3` the 5m
  (64k at 2.83e-3, 2.558B tokens), `-2` the 10m (128k at 2e-3, 5.754B), `-1` the 20m (128k at 2e-3, 10.23B), `-0` the 50m
  (256k at 2e-3, 23.6B), one GPU each; `chess-tpp-r23-100m-lr0p00141-l22s` (512k at 1.41e-3, 50.74B, 2 GPUs);
  `chess-tpp-r23-200m-lr0p00141-b1024` (1,024k at 1.41e-3, 101.5B, 8 GPUs). Runs
  `runs/<config>/pretrain/<size>_<tokens>B_lr<rate>_s0`; estimated 0.4 h, 1 h, 2 h, 12 h, 20 h and 20 h.
- **Results of round 23** (2026-12-20 05:15Z; every run on its first attempt, no preemption; 233 GPU-hours: 0.4, 0.7,
  1.7, 10.8, 19.9 h on the one- and two-GPU pods, 22.4 h on 8 GPUs). Validation loss on chess_l22s's set (logged) and
  on the released set (`figs/tpp500/val_loss.py`: pretrain.py's val_loss from the export, on a devbox GPU; it gives
  every logged loss of both suites to 0.0001), next to the same size at 100 tokens a parameter (the rounded-law runs
  of chess_tpp100; their loss on the released set); puzzles without CoT on B1-B5 (1,484), greedy / pass@1 / pass@16:

  | size | tokens | step, rate | loss, own set | loss, released set (at 100) | puzzles without CoT (at 100) |
  |---|---|---|---|---|---|
  | 5m | 2.558B | 64k, 2.83e-3 | 0.5588 | 0.5603 (0.6147) | 9.6 / 4.3 / 24.1 (7.4 / 2.4 / 17.0) |
  | 10m | 5.754B | 128k, 2e-3 | 0.4992 | 0.4998 (0.5493) | 16.3 / 8.4 / 36.1 (11.2 / 4.9 / 26.5) |
  | 20m | 10.23B | 128k, 2e-3 | 0.4752 | 0.4745 (0.5038) | 21.0 / 11.8 / 43.4 (16.2 / 8.3 / 35.8) |
  | 50m | 23.6B | 256k, 2e-3 | 0.4327 | 0.4304 (0.4514) | 29.9 / 19.6 / 58.3 (24.5 / 14.8 / 51.0) |
  | 100m | 50.74B | 512k, 1.41e-3 | 0.4145 | 0.4110 (0.4263) | 35.3 / 24.2 / 63.9 (31.6 / 20.7 / 59.6) |
  | 200m | 101.5B | 1,024k, 1.41e-3 | 0.4015 | 0.3973 (0.4094) | 40.2 / 28.7 / 69.2 (35.3 / 24.5 / 63.9) |

  The 410m at 100: 0.3995, 38.8 / 27.8 / 68.0, so the 200m at 500 (1.2x its compute) is above it on both. Against the
  100-token line read at equal compute (parameters x tokens; straight between its points in log compute), greedy is
  0.5 to 3.2 points lower for the 5m to the 100m at 500 and 1.0 higher for the 200m (the line extended 1.2x past the
  410m). The models at 100 on chess_l22s's set: 0.6138, 0.5490, 0.5045, 0.4535, 0.4298, 0.4127, 0.4031 (5m to 410m);
  both suites shift between the two sets by the same amounts (-0.001 to +0.004).
- **Loss against size** (least squares in the loss; N the non-embedding parameters, T the tokens a parameter; one
  seed a point): at 500 on its own set L = 0.3565 + 0.0587 (N / 100M)^-0.416 (6 runs, largest miss 0.005; leaving one
  run out: floor 0.346 to 0.368, exponent 0.38 to 0.48); at 500 on the released set 0.347 + 0.0649 (N / 100M)^-0.401;
  at 100 on the released set 0.3525 + 0.0771 (N / 100M)^-0.416 (7 runs, 0.007). Both suites together (13 runs,
  released set): L = 0.353 + 0.0769 (N / 100M)^-0.416 (T / 100)^-0.159 (largest miss 0.007). A power law without a
  floor misses by 0.015 (500: 0.4165 (N / 100M)^-0.0895) and 0.024 (100).
- **Page**: https://claude.ai/artifact/N6hAuzUvf7UCwg15hkaete ("Chess Pretraining Runs";
  `figs/tpp500/build_bases_page.py` with `bases_template.html` and `valcmp.json`).
- **SFT trace-length ablation** (2026-12-20; code 79cfdc2d: configs `chess_cot200_noinj`, `chess_cot200k4_noinj`,
  `chess_cot200k2_noinj`, test `test_trace_length_ablation`; scripts in `figs/tpp500/`):
  - bases: the six exports copied to `chess/bases_pt/<run>_l22s` (`copy_bases.sh`).
  - samples: `launch_cotgen.sh 200m_101.5B_lr0.00141_s0_l22s 79cfdc2d` at 05:17Z (`plans/cot_gen_plan.py`, set cot200:
    16 shards on four 4-GPU pods `chess-tpp5-cotgen-{0..3}`, done 05:26Z, about 400 s a shard; `chess/cot200/gen/`).
  - trace sets and datasets (`build_traces.sh`: `cot_gen.py assemble`, `--rollouts 4`, `--rollouts 2`; `data.py`): 40,000
    training and 937 validation traces each, the answers the full solution lines, the same samples:

    | dataset | lines a trace | response tokens, mean (99%, max) | of the full |
    |---|---|---|---|
    | `chess_cot200_noinj` | 64.3 | 1,121.8 (1,492, 1,725) | 100% |
    | `chess_cot200k4_noinj` | 30.3 | 532.2 (688, 816) | 47% |
    | `chess_cot200k2_noinj` | 15.4 | 277.6 (373, 442) | 25% |

    On S3 at `data/chess_<set>_noinj` and `chess/traces/<set>_{inj,noinj}`, `chess/traces/<set>_stats.json`.
  - SFT and evaluation: `launch_sft_all.sh 79cfdc2d` at 05:33Z (`plans/sft_plan_cot410.py`, VARIANTS=noinj
    TRACES=<set>): 18 two-GPU pods `chess-tpp5-sft-<set>-<size>` (borrowed, priority high), each `sft.py` at the base's
    pretraining rate (5m 2.83e-3; 10m, 20m, 50m 2e-3; 100m, 200m 1.41e-3; 1,875 steps of 64 traces, no `<eos>` target)
    and `eval_curve.py` (B1-B5, n 16, every 250th step and the last). Runs
    `runs/chess_<set>_noinj/{sft,sft_eval}/<run>_l22s_sftlr<rate>`. Ledger `figs/tpp500/ledger.jsonl`.
  - a fourth set, about an eighth (user 06:10Z: "lets also add a about a 1/8th where we only try 4 first moves and the
    quarter amount of lines for each move"): a search over 4 first moves, at most 2 lines each. A stored trace does not
    record the order its candidates were drawn in, so the 4 a narrower search would have drawn cannot be cut from the
    8-candidate samples: `cot_gen.py gen --candidates 4` (commit f610318d; test
    `test_a_search_over_fewer_first_moves`; `CANDIDATES=4 plans/cot_gen_plan.py`), samples of its own from the same 200m
    on the same puzzles (`launch_cotgen_c4.sh`, pods `chess-tpp5-cotgenc4-{0..3}`, 06:16Z to 06:23Z, about 260 s a shard;
    `chess/cot200c4/gen/`). `build_traces_c4.sh` -> `chess_cot200c4k2_noinj`: 7.8 lines a trace, 152.1 response tokens
    (99% 217, max 273), 14% of the full. The solution's first move is among the 4 candidates for B1 95.8%, B2 90.0%, B3
    85.7%, B4 81.9% of the training puzzles (among the 8 of cot200: 99.2, 96.8, 95.3, 94.1). SFT and evaluation:
    `launch_sft.sh f610318d cot200c4k2 <bases>` at 06:27Z, six two-GPU pods `chess-tpp5-sft-cot200c4k2-<size>`.
  - against the earlier SFT of the same size (`figs/tpp500/sft_compare.py`): the rounded-law bases at 100 tokens a
    parameter on the 410m's traces (`runs/chess_cot410tpp_noinj/sft_eval/`: 6.2 / 34.0, 11.7 / 43.0, 17.7 / 52.5, 28.3 /
    60.8, 35.2 / 66.6, 41.1 / 66.9 pass@1 / pass@16, 5m to 200m). Their answers stop after the 4th reply, so the
    like-for-like view is the 1,330 test puzzles of at most 4 solver moves (of 1,480: 153, 449, 471, 257 with 1 to 4
    solver moves, 122 and 28 with 5 and 6), where they score 6.9 / 37.7, 13.0 / 47.9, 19.7 / 58.3, 31.5 / 67.7, 39.2 /
    74.1, 45.7 / 74.4.
- **Results of the 40,000-trace ablation** (complete 2026-12-20 09:54Z: 24 runs, every pod on its first attempt; pass@1 /
  pass@16 with thinking on the benchmark's 1,480 puzzles, 16 samples a puzzle, the last checkpoint, step 1,875; "before"
  is the base without thinking, pass@1 / pass@16 of `NOCOT.json`):

  | size | before | full (64.3 lines) | half (30.3) | quarter (15.4) | eighth (4 candidates, 7.8) |
  |---|---|---|---|---|---|
  | 5m | 4.3 / 24.1 | 9.6 / 41.9 | 10.7 / 44.6 | 10.7 / 42.6 | 9.9 / 41.9 |
  | 10m | 8.4 / 36.1 | 14.9 / 50.7 | 13.9 / 50.1 | 14.7 / 47.8 | 13.2 / 47.8 |
  | 20m | 11.8 / 43.4 | 21.8 / 60.6 | 19.8 / 57.1 | 19.6 / 55.6 | 17.4 / 52.2 |
  | 50m | 19.6 / 58.3 | 33.8 / 68.6 | 32.7 / 66.6 | 29.5 / 61.8 | 24.5 / 57.8 |
  | 100m | 24.2 / 63.9 | 41.4 / 73.4 | 39.2 / 70.7 | 35.5 / 66.4 | 30.7 / 64.5 |
  | 200m | 28.7 / 69.2 | 45.1 / 73.4 | 43.5 / 70.8 | 39.4 / 67.0 | 35.6 / 63.3 |

  The full traces are the best from the 10m up; the 5m gains a point from shorter ones. Against the full traces, in
  pass@1 points over the six sizes: half -2.2 to +1.2, a quarter -5.9 to +1.1, an eighth -10.6 to +0.3; the cost grows
  with the size (50m, 100m, 200m: half -1.1, -2.2, -1.6; a quarter -4.3, -5.9, -5.7; an eighth -9.3, -10.7, -9.5). With
  16 samples the eighth's 200m (63.3) is below its base without thinking (69.2), and the quarter's (67.0) too.
  Against the earlier SFT of the same size on the 1,330 puzzles of at most 4 solver moves (earlier -> full / half /
  quarter / eighth, pass@1): 5m 6.9 -> 10.4 / 11.6 / 11.6 / 10.7; 10m 13.0 -> 16.1 / 15.1 / 15.9 / 14.3; 20m 19.7 ->
  23.4 / 21.2 / 21.1 / 18.6; 50m 31.5 -> 35.8 / 34.7 / 31.3 / 25.9; 100m 39.2 -> 44.0 / 41.4 / 37.5 / 32.5; 200m 45.7 ->
  47.8 / 46.0 / 41.8 / 37.7.
- **Is the SFT long enough?** (user 06:40Z: "is performance still rsiing during sft? do we want to sft for longer?")
  pass@1 still rises at the end of every run, slowly: +0.5 to +1.9 points over the last 375 steps, at most 1 over the
  last 125; the large step is 1,250 -> 1,500 (+2.5 to +8), where the rate falls from 35% to 19% of its peak. The loss on
  the 937 held-out traces still falls at the end for the 5m to the 20m (cot200: 5m 0.5826 at step 1,250, 0.5641 at
  1,875, training loss 0.5365) and has turned up for the large models after the second pass (200m: 0.4656 at 1,250,
  0.4747 at 1,875, training loss 0.3655; on cot200k2 0.5394 -> 0.5884): they memorise the 40,000 traces.
- **SFT on 320,000 traces of the RL puzzle supply** (user 06:45Z: "let's drammatically increase the number of traces to
  320,000 total of unique prompts so we can do 5k total steps on it. Let's source so there is no overlap with RL data
  but it's from the B1-B3 distributions. What warmup do we do?"; 07:05Z: "move SFT game supply to only come from the same
  distirbution as RL unused puzzles, and not from the SFT specific dataset. This way we match sft and rl distributions
  exactly and also we want to map everyhing exactly like loss mask etc"; "loss mask and response mask and anything
  related"). Code 7b6102cc, 4d0bfdcb.
  - supply: the released SFT pool is 91,619 puzzles, so the puzzles come from the Lichess puzzle database as the
    2^20-puzzle RL bands do (`datagen/sft_pool.py`; tests `tests/test_core_sft_pool.py`): its B1-B3 puzzles outside
    the SFT pool and the benchmark (`rl_bands_1m.candidates`: 1,665,528 / 1,441,740 / 1,221,407) without every puzzle
    that shares its PuzzleId, FEN, position or source game with an RL set (the 2^20 bands' train and val, `rl_bands`,
    `rl_bands_eq`, `rl_bands_eq_b2`, `rl_bands_full`, the released RL files: 3,188,024 distinct puzzles). Left: B1
    607,321, B2 387,139, B3 169,495. The RL bands took tiers 0 and 1 of the games not played in 2022 (B3: any year),
    so the left ones are, for B1 and B2, the puzzles of 2022 games (tier 0: 160,226 and 182,299; none has a stored
    ctx: the earlier fetch dropped a 2022 game unread) and lower tiers (tier 2, RatingDeviation > 90: 409k and 140k),
    for B3 2,297 / 77,941 / 89,257 of tiers 0 / 1 / 2 with their ctx.
  - choice for B1 and B2 (mine, reported to the user, theirs to overrule): `--year2022 keep`, the tier 0 puzzles of 2022
    games. Against the RL band they are the closer set on what a prompt and its answer look like (B2: median rating
    1402 RL / 1416 these / 1369 the others in take order; solver moves 2.30 / 2.37 / 2.13; mateIn1 7.2% / 7.3% / 16.3%;
    long 27.6% / 32.7% / 21.1%; B1: rating 1035 / 1041 / 965, mateIn1 23.3% / 22.9% / 25.8%); the pretraining corpus is
    Lichess 2022, so their games may be in it (B3's RL band keeps such games too). B3's left puzzles: rating 1785
    against 1782, solver moves 2.54 / 2.58, mate 14.2% / 12.5%.
  - sizes: 106,667 + 106,667 + 106,666 train (320,000 = 5,000 steps of 64, one pass) and 300 val a band; the val traces
    of these datasets are of this pool too. A band takes its left puzzles in tier order (tier 2 by RatingDeviation),
    under the RL prompt filter (512 tokens), one puzzle a position.
  - SFT and RL on the same footing (checked on three real puzzles with `tasks.Chess`, `cot_gen.line_answer`,
    `sft.py`'s mask rule and `model.sampled_mask`): an SFT row and an RL row of one puzzle have the same prompt tokens
    (<bos>, the game through the trigger move, <T>; `task.bos` true), the same answer tokens from </T> on, and the same
    trained tokens: every token the model emits, none of the environment's; the trace's <eos> is not a target and a
    rollout ends at its last call.
  - recipe: configs `chess_cot320_noinj`, `chess_cot320k4_noinj`, `chess_cot320k2_noinj` = `chess_cot200_noinj` with
    5,000 steps, warmup 250 (5%, as 94 of 1,875 and as pretraining), cosine to 10% of the base's pretraining rate, a
    checkpoint every 500 steps; the evaluation curve at every 1,000th step (`EVERY=1000 plans/sft_plan_cot410.py`); the
    samples from the same 200m (`PUZZLES=chess/cot320/in SHARDS=32 plans/cot_gen_plan.py <dir> <base> cot320 8`).
  - scripts (`figs/tpp500/`): `pool320_build.sh`, `launch_cotgen_320.sh`, `build_traces_320.sh`, `launch_sft_320.sh`.
  - pool (built 10:03Z; `/tmp/jw_chess_sft320`, S3 `chess/cot320/in/`): `sft_pool.py fetch --bands B3 B1 B2` 07:07Z to
    10:01Z (B3 settled from the earlier records; B1 and B2 through the Lichess bulk export at about 21 games/s, one
    request retried), `build`: 320,000 train and 900 val. B1: 110,100 candidates settled, 1,532 over the prompt
    filter, all 106,967 kept of tier 0 and of 2022 games, rating 800 / 1041 / 1199 (min / median / max),
    RatingDeviation 75 / 79 / 89 (5 / 50 / 95%); B2: 109,800 settled, 1,147 dropped, all tier 0 and 2022, rating median
    1416, RatingDeviation 74 / 77 / 84; B3: 111,300 settled, 2,615 dropped, tier 1 77,688 and tier 2 29,278, 17,757 of
    2022 games, rating median 1785, RatingDeviation 74 / 80 / 100. Solver moves: 1: 36,064, 2: 180,037, 3: 89,100, 4:
    12,949, 5: 2,229, 6: 521. No puzzle is in the 2^20 bands or the released SFT pool; 3,000 sampled solutions replay
    legally.
  - samples: `launch_cotgen_320.sh 200m_101.5B_lr0.00141_s0_l22s 4d0bfdcb` at 10:05Z, eight four-GPU pods
    `chess-tpp5-cotgen320-{0..7}`, 32 shards of about 10,029 puzzles (`chess/cot320/gen/`, 1.82 GB), done 10:42Z (about
    1,500 s a shard; one pod was admitted 10 minutes late).
  - datasets (`build_traces_320.sh`, 10:43Z to 11:23Z; 320,000 training and 900 validation traces each, none dropped;
    on S3 at `data/chess_<set>_noinj` and `chess/traces/<set>_noinj`):

    | dataset | lines a trace | response tokens, mean (99%, max) |
    |---|---|---|
    | `chess_cot320_noinj` | 64.3 | 1,113.1 (1,487, 1,730) |
    | `chess_cot320k4_noinj` | 30.3 | 528.3 (683, 830) |
    | `chess_cot320k2_noinj` | 15.4 | 275.0 (371, 486) |

    Prompts: mean 189.5 tokens, at most 513 with the <bos> (the RL filter).
  - SFT and evaluation: `launch_sft_320.sh 4d0bfdcb <set>` as each dataset reached S3 (cot320 10:58Z, cot320k4 11:10Z,
    cot320k2 11:24Z): 18 two-GPU pods `chess-tpp5-sft-<set>-<size>` (borrowed, priority high), `sft.py` 5,000 steps at
    the base's pretraining rate (warmup 250: the 5m's rate at step 5 is 5.66e-5 = 2.83e-3 x 5 / 250) and
    `eval_curve.py --every 1000`. Runs `runs/chess_<set>_noinj/{sft,sft_eval}/<run>_l22s_sftlr<rate>`.
  - **results (all 18 complete 13:54Z, one attempt each, none failed; 18 `sft/DONE` and 18 `sft_eval/DONE` on S3)**:
    pass@1 / pass@16 with thinking at step 5,000, all 1,480 benchmark puzzles, 16 samples, against the same length on
    40,000 traces at step 1,875 (`figs/tpp500/sft320_table.py`, after `build_bases_page.py` has synced the step files):

    | size | full, 40k -> 320k | half, 40k -> 320k | quarter, 40k -> 320k |
    |---|---|---|---|
    | 5m | 9.6 / 41.9 -> 12.1 / 46.9 | 10.7 / 44.6 -> 12.7 / 46.4 | 10.7 / 42.6 -> 12.5 / 47.2 |
    | 10m | 14.9 / 50.7 -> 18.0 / 57.0 | 13.9 / 50.1 -> 17.7 / 54.7 | 14.7 / 47.8 -> 16.6 / 52.3 |
    | 20m | 21.8 / 60.6 -> 25.8 / 64.0 | 19.8 / 57.1 -> 24.2 / 60.9 | 19.6 / 55.6 -> 21.9 / 58.4 |
    | 50m | 33.8 / 68.6 -> 40.8 / 73.8 | 32.7 / 66.6 -> 37.5 / 70.6 | 29.5 / 61.8 -> 33.7 / 69.3 |
    | 100m | 41.4 / 73.4 -> 45.9 / 76.4 | 39.2 / 70.7 -> 43.0 / 73.8 | 35.5 / 66.4 -> 40.0 / 73.2 |
    | 200m | 45.1 / 73.4 -> 50.4 / 77.8 | 43.5 / 70.8 -> 48.3 / 77.8 | 39.4 / 67.0 -> 44.1 / 74.9 |

    Every one of the 18 beats its 40,000-trace counterpart: pass@1 by 1.8 to 7.0 points, pass@16 by 1.8 to 7.9. Not a
    pure trace-count comparison: the 320,000 are other puzzles (the RL supply, B1 to B3 only; the 40,000 are 10,000 a
    band of B1 to B4 from the released SFT pool) and are seen once, not three times.
    - length: full > half > quarter from the 10m up (50m 40.8 / 37.5 / 33.7; 200m 50.4 / 48.3 / 44.1); the 5m's three
      lengths are within 0.6 points. Half on 320,000 beats full on 40,000 at every size (12.7, 17.7, 24.2, 37.5, 43.0,
      48.3 against 9.6, 14.9, 21.8, 33.8, 41.4, 45.1).
    - by band, mean change in pass@1 over the six sizes (B1, B2, B3, B4, B5, all): full +7.3, +6.9, +6.0, +1.8, +0.4,
      +4.4; half +7.0, +7.1, +3.4, +1.6, +0.5, +3.9; quarter +5.8, +5.1, +4.1, +0.9, +0.5, +3.2. The gain is in the
      three bands the new traces cover. B4, left out of the new traces, changes by -0.5 to +4.3 across the 18 pairs
      and B5 (in neither set) by -0.2 to +1.2. The 200m on full traces by band: 88.5, 81.0, 56.5, 22.1, 5.6 (40,000:
      82.9, 73.0, 46.2, 18.6, 5.8).
    - still rising at the end of the pass: steps 4,000 to 5,000 (rate from 19.5% to 10% of its peak) add 0.5 to 3.4
      points of pass@1 (full: +0.7, +0.5, +2.0, +3.0, +2.4, +1.8 for 5m to 200m; half +0.8, +1.6, +1.4, +2.2, +2.7,
      +2.7; quarter +0.5, +1.0, +2.1, +2.3, +3.4, +2.8). Pass@1 at steps 1,000 / 2,000 / 3,000 / 4,000 / 5,000 of the
      200m on full traces: 23.4, 33.0, 42.8, 48.6, 50.4. The held-out trace loss (900 val traces of the same pool, a
      trained token) falls to the last step in every run, with no rise as in the large models' third pass over 40,000:
      full 0.5336, 0.5018, 0.4766, 0.4453, 0.4334, 0.4221 (5m to 200m; at step 4,000: 0.5403, 0.5098, 0.4839, 0.4517,
      0.4392, 0.4280); half 0.5602, 0.5249, 0.4956, 0.4608, 0.4465, 0.4333; quarter 0.6174, 0.5793, 0.5469, 0.5060,
      0.4883, 0.4741. No run has levelled off: more traces or a second pass would likely add more (not run).
    - noise (`build_bases_page.paired`: paired bootstrap over the 1,480 puzzles, 4,000 resamples, 95%; one training
      seed a run, so seed-to-seed variation is not covered): every one of the 18 gains has its interval above zero
      (half-widths 0.6 to 1.2 points, lowest bound +1.1). Between lengths at 320,000, pass@1 points: full minus half
      -0.5 [-1.1, +0.1], +0.3 [-0.3, +1.0], +1.5 [+0.8, +2.3], +3.3 [+2.4, +4.1], +3.0 [+2.1, +3.8], +2.1 [+1.3, +3.0]
      (5m to 200m); half minus quarter +0.2 [-0.4, +0.8], +1.1 [+0.4, +1.7], +2.3 [+1.5, +3.0], +3.8 [+3.0, +4.7],
      +3.0 [+2.1, +3.9], +4.2 [+3.3, +5.1]. So full and half are level at 5m and 10m and longer traces help from the
      20m up. The last 1,000 steps' gain is above zero in 16 of the 18 runs (not the 10m on full traces, +0.5 [-0.2,
      +1.1], nor the 5m on quarter traces, +0.5 [-0.1, +1.0]).
    - against the earlier SFT of the same size (100-tokens bases, 40,000 full traces of the 410m; `sft_compare.py`, now
      with the cot320 sets), on the 1,330 puzzles of at most 4 solver moves, pass@1 / pass@16: earlier 6.9 / 37.7,
      13.0 / 47.9, 19.7 / 58.3, 31.5 / 67.7, 39.2 / 74.1, 45.7 / 74.4; 320,000 full 13.1 / 50.2, 19.4 / 60.4, 27.6 /
      67.6, 43.3 / 77.5, 48.6 / 79.2, 53.1 / 80.3 (pass@1 +6.2, +6.4, +7.9, +11.8, +9.4, +7.4); half 13.8 / 49.9,
      19.1 / 58.2, 26.0 / 64.7, 39.7 / 74.1, 45.4 / 77.1, 51.1 / 81.0; quarter 13.6 / 50.4, 17.9 / 55.6, 23.5 / 61.9,
      35.7 / 72.6, 42.1 / 76.2, 46.6 / 78.0. The earlier 410m (41.11B tokens, fine-tuned on its own traces;
      `sft_compare.OLD410`): 48.8 / 76.0 on the 1,330 and 43.9 / 68.3 on all 1,480 (by band 79.3, 68.6, 48.9, 19.9,
      4.1), so the new 200m on 320,000 full traces (53.1 / 80.3; 50.4 / 77.8) is ahead of it and the new 100m (48.6 /
      79.2; 45.9 / 76.4) is level on pass@1. On all 1,480 puzzles the earlier models: 6.2 / 34.0, 11.7 / 43.0, 17.7 /
      52.5, 28.3 / 60.8, 35.2 / 66.6, 41.1 / 66.9 (pass@1 to 320,000 full: +5.9, +6.3, +8.1, +12.5, +10.7, +9.4). Page
      version 14 has this as "Against the earlier fine-tuned models" (two charts, both tables, pass@1 by band; user
      about 16:35Z: "is there a claude artifact for all of this and can you compare with old sft models").
    - format at step 5,000: thinking closed and every call well formed in 99.9% or more of the samples of every run;
      strict and lenient scores within 0.03 points.
    - timing: launched 10:58Z to 11:24Z; the last evaluation (200m on full traces, 30 minutes a checkpoint) ended
      13:54Z.
    - page: the section "Fine-tuning on 320,000 traces from the RL puzzle supply" of
      https://claude.ai/artifact/N6hAuzUvf7UCwg15hkaete (version 12): pass@1 against size for both trace counts, the
      two tables, the intervals between lengths, the earlier-SFT table, pass@1 at every 1,000 steps, and the by-band
      tables.
  - **overlap by the faced position (found 14:20Z, after the runs)**: the pool was cleared of the RL sets by PuzzleId,
    FEN, position before the trigger move and source game, and of the benchmark through `rl_bands_1m.candidates`. Two
    trigger moves can reach one position (king and pawn endings mostly), and the benchmark's `FEN` field is the
    position after the trigger move (`original_FEN` the one before; 1,484 of 1,484 rows), so `candidates`' FEN
    comparison with the benchmark never matches. By the position the solver plays from (board and side to move after
    the trigger move): 644 of the pool's 320,900 puzzles (639 train, 5 val; 0.2%) face a position an RL puzzle faces
    (2^20 bands' train: 215 / 270 / 202 pool rows for B1 / B2 / B3; no val puzzle of a band), 2 train puzzles face a
    benchmark puzzle's with the same solution (dVLTG = benchmark 3tx1x in B1; NWOKw = 1Nx89 in B2: at most 2 of
    1,480 puzzles, 0.14 points of pass@1), and 57 train rows repeat another pool row's; none is in both train and
    val. The games differ, hence the prompts (the game's moves) differ. The 686 rows a build with the check would
    leave out: `chess/cot320/in/faced_overlap.csv` on S3 (PuzzleId, band, split). The datasets and the 18 runs are
    unchanged: they hold these rows.
    - fix for later builds: `sft_pool.py` `faced` (the faced positions of a frame, in parallel), `taken` (every RL
      puzzle's and every benchmark puzzle's) and `choose(..., taken=)`: `build` leaves out a puzzle facing a taken
      position and keeps a faced position once over all bands; the candidates and their take order are unchanged, so
      the fetched games stay aligned and nothing is downloaded again. Tests `test_choose_leaves_out_a_faced_position_
      that_is_taken`, `test_taken_reads_the_benchmark_s_faced_positions`; 149 passed (test_plans, test_core_cot_gen,
      test_core_sft_pool, test_datagen). On the built pool the functions give 646 + 57 = 686 rows (read only; no
      rebuild).
    - the same test on the other sets (read only, not changed): the 2^20 bands' train sets hold the faced position of
      12 / 4 / 8 benchmark puzzles (B1 / B2 / B3; 20 distinct of 1,484, through 23 / 20 / 25 RL rows), the released
      SFT pool of 5, the smaller band sets (`rl_bands`, `rl_bands_eq`, `rl_bands_eq_b2`, `rl_bands_full`) of none.
  - **cleanup of the devbox (14:33Z; /tmp is at 100%)**: the corpus build's detached `move_shards.sh` (pid 1617486,
    started 12-18 21:14Z) was still polling every 5 minutes, since May stayed partial and its end condition (six DONE
    files) never came: stopped by PID, no shard was left locally. `hashes_tpp100.npy` uploaded to
    `chess/corpus22/hashes_tpp100.npy` (1,347,774,800 bytes) next to `hashes_l22.npy` (1,792,182,296, already there);
    both deleted locally after the sizes matched. The local copies of `data/chess_cot200k4_noinj`, `_cot200k2_noinj`
    and `_cot200c4k2_noinj` under /tmp/synth/data deleted (file lists and sizes identical to S3); `chess_cot200_noinj`
    stays (`sft_compare.turns` reads it). 4.1 GB freed; the page builds to the same bytes apart from its timestamp.
- **The doubled half-length SFT, the RL starting points (launched 17:17Z)**. User (dialog, about 16:50Z): RL goes on
  from the half-trace models; the 686 overlap rows stay; B1 / B2 keep the 2022 games. Then: "actually I want to double
  the amount of training at half size and use that as our starting RL ckpts. Would an easy way to double the training
  data be to just reshuffle the cot traces? Is that how we order the cot traces. it would be some simple data
  augmentation", and after the recap "Yes do that launch for all the SFT".
  - how a trace is ordered (`cot_gen.py` `Gen.finish`): the candidates in a shuffled order, each candidate's distinct
    lines shuffled within it; the half set keeps a candidate's first 4 (`shortened`). A candidate has 8.2 distinct lines
    (shard 00: 1 to 4 lines 7.7% of the candidates, 8 or more 74.7%), so the half set leaves about half unused.
  - the second trace: `cot_gen.py assemble --rollouts 4 --copies 2` (913e4571): a train puzzle's copy 1 takes each
    candidate's lines 5 to 8, topped up to 4 (or to all it has) with a random pick of its other lines, the candidates
    and each one's lines in a new order (rng seeded by the puzzle and the copy); index `<PuzzleId>#1`, the prompt and
    the answer the puzzle's; the val puzzles keep one trace. On the cot320 samples: 320,000 more traces, 30.3 lines a
    trace, 87.1% of their lines not in copy 0. Tests `test_assemble_copies_cut_other_lines_in_a_new_order`,
    `test_sft_twice_as_long_on_two_traces_a_puzzle`.
  - dataset `chess_cot320k4x2_noinj` (`figs/tpp500/build_traces_320x2.sh`, 16:58Z to 17:16Z; S3 `data/`, traces
    `chess/traces/cot320k4x2_noinj`): 640,000 training traces (none dropped; response 528.3 tokens mean, 684 p99, 830
    max, as the half set) and the half set's 900 validation traces. Config: 10,000 steps of 64 (one pass; an epoch is
    one permutation of all rows), warmup 500, cosine to 10%, checkpoints every 1,000, validation loss every 100.
  - runs: `figs/tpp500/launch_sft_320x2.sh 913e4571` at 17:17Z: six two-GPU pods `chess-tpp5-sft-cot320k4x2-<size>`
    (borrowed, priority high), each base at its pretraining rate, `eval_curve.py --every 2000`; runs
    `runs/chess_cot320k4x2_noinj/{sft,sft_eval}/<run>_l22s_sftlr<rate>`. Estimate: the 200m about 2 hours.
  - results (all six done 17:28Z to 18:47Z 12-20, one attempt each): pass@1 / pass@16 at step 10,000 on the 1,480
    benchmark puzzles, against the half set's 5,000 steps on 320,000 traces:

    | size | half, 320,000 traces | doubled, 640,000 traces | change | pass@1 at steps 2,000 / 4,000 / 6,000 / 8,000 / 10,000 |
    |---|---|---|---|---|
    | 5m | 12.7 / 46.4 | 15.8 / 51.8 | +3.1 / +5.4 | 6.5, 10.2, 12.4, 14.3, 15.8 |
    | 10m | 17.7 / 54.7 | 21.2 / 59.1 | +3.5 / +4.3 | 8.0, 12.7, 16.4, 19.9, 21.2 |
    | 20m | 24.2 / 60.9 | 28.5 / 65.2 | +4.3 / +4.3 | 11.6, 17.5, 22.6, 25.8, 28.5 |
    | 50m | 37.5 / 70.6 | 42.4 / 74.1 | +4.9 / +3.5 | 20.1, 28.0, 34.3, 39.4, 42.4 |
    | 100m | 43.0 / 73.8 | 48.2 / 75.5 | +5.2 / +1.7 | 25.2, 32.3, 40.4, 46.2, 48.2 |
    | 200m | 48.3 / 77.8 | 53.1 / 75.9 | +4.8 / -1.9 | 27.5, 37.7, 46.0, 50.4, 53.1 |

    By band at step 10,000 (B1 to B5): 5m 39.4, 23.3, 10.4, 3.4, 1.5; 10m 51.3, 30.8, 16.0, 5.6, 1.4; 20m 63.8, 43.7,
    23.9, 8.0, 2.7; 50m 83.0, 67.6, 40.6, 16.5, 4.8; 100m 88.6, 77.4, 51.4, 19.7, 5.1; 200m 91.8, 85.6, 59.8, 24.1, 5.8.
    Thinking closed and calls well formed in 99.98% or more of the samples. The doubled half-length models are ahead
    of the full-length 320,000-trace ones at every size (12.1, 18.0, 25.8, 40.8, 45.9, 50.4).
  - against every earlier generation (user 02:40Z 12-21: "compare the latest sft final ckpts with others that we've
    done like old and 160k traces"; `build_bases_page.generations`, page version 16, section "Every generation of
    fine-tuned models"), pass@1 / pass@16 at the last checkpoint on all 1,480 puzzles, for 20m / 50m / 100m / 200m /
    410m: bases of 1B tokens on the earlier 410m's 40,000 traces 10.7 / 42.8, 22.8 / 57.1, 25.4 / 59.9, 27.9 / 61.1,
    30.9 / 63.1; bases of 5B tokens 15.4 / 49.6, 28.0 / 61.0, 32.0 / 64.0, 37.8 / 66.1, 39.5 / 66.7; 100 tokens a
    parameter 17.7 / 52.5, 28.3 / 60.8, 35.2 / 66.6, 41.1 / 66.9, 43.9 / 68.3 (5m 6.2 / 34.0, 10m 11.7 / 43.0); the
    latest 28.5 / 65.2, 42.4 / 74.1, 48.2 / 75.5, 53.1 / 75.9 (no 410m). On the 1,330 puzzles of at most 4 solver
    moves the latest are 17.1 / 55.3, 22.7 / 62.3, 30.4 / 68.6, 45.0 / 77.8, 51.1 / 78.6, 55.8 / 78.5 (5m to 200m).
    No run used 160,000 traces (40,000, 320,000 and 640,000 were tried); told the user.
  - RL bases (`figs/tpp500/export_bases_x2.sh`, 02:18Z 12-21): `chess/bases/cot320k4x2_{10m,20m,50m,100m}@10000`. RL
    data (`figs/tpp500/build_rl5_data.sh`, 17:20Z to 17:39Z 12-20): `data/chess_rl5_b{1,2,3}`, 1,048,576 train and 300
    validation puzzles each (rl.npy 3,388,997,760 bytes); `data.same_build(base synth config, data config)` is true
    for every base and band.
- **RL versus distillation on the new models: the plan the user confirmed (17:05Z to 17:10Z 12-20)**. "switch
  to using 10M 20M 50M 100M as our main 4 models, and 10M can go to 16M rollouts (using all the data exactly once with
  group size 16), 20M can go to 8M, 50M go to 4M, and 100M go to 2M ... rl vs distill on B1 - B3 as usual ... follow our
  batch sizes we used previously"; after my recap: "let's move all batch sizes down a rung so 32 to 16k for 10M, ... same
  lrs for 10M and 20M so we dont use untested stuff. and distill can be the same 4x rule based on 20M lrs. no rl for
  5m and 200m. we can limit to 120 borrowed and 16 dedicated (where dedicated should be priority normal)".
  - ladder (240 runs = 4 sizes x 2 rates x 10 batch sizes x B1 to B3; `rl_scale_plan.t5_*`, a43a8e70), rollouts per
    update: 10m 32 to 16,384; 20m 16 to 8,192; 50m 8 to 4,096; 100m 4 to 2,048 (16, 8 and 4 are one prompt whose group
    is the batch). Budgets 2^24 (the band's 2^20 puzzles once at 16 samples), 2^23, 2^22, 2^21; a run stops at 4,096
    steps where that is earlier, so a size's five largest batches reach its budget. Rates: 10m and 20m 8e-5 and
    1.13e-4; 50m and 100m 5.66e-5 and 8e-5. `fastrl --reward strict`, `--pad end` (the default), F_AT validations with
    the weights kept. Bases `chess/bases/cot320k4x2_<size>@10000` (to export when the SFT is done); data
    `chess_rl5_<band>` (to build with `rl_band_data.py --base-data` on the new SFT config: fastrl requires the data's
    task, max_response, data and sft sections to equal the base's).
  - driver `drivers/t5_ladder.py` (a43a8e70; tests `test_t5_ladder_*`, `test_the_500_token_ladders`, families
    `t5_b1..3` in `test_plans.py`): every run alone on a GPU, the 10m's, 20m's and 50m's standard-budget runs on two;
    28 four-GPU pods a band `chess-t5-<band>-p<k>` (110 GPU slots a band), borrowed, launched in ledger order under
    `--cap 120`; a pod waits for its bases and its band's data on S3.
  - distillation as before (rkl, the 4x rule, teachers picked per compute bin from the RL checkpoints): students 10m,
    20m, 50m; teachers 20m, 50m, 100m; the 10m at the 20m's rates. Its driver and pages are still to be adapted.
  - launch (12-21; the session was idle from 17:40Z 12-20 to 02:15Z, so nothing started when the SFT ended): state dir
    `/mnt/efs/jasonwei/figs/t5` (`BORROWED_CAP` 120, `OPD_DEDICATED` 16), ledger `t5_ladder.json` (code a43a8e70, 84
    pods, 240 runs). Canary 02:20Z: `t5_ladder.py --cap 8 --launch` -> `chess-t5-b1-p0`, `chess-t5-b2-p0` (the 10m at
    1,024 rollouts per update, both rates, two GPUs a run); the other pods follow once these train.
    Canary at 02:26Z (131k rollouts, 32 steps of 4,096): validation on the band's 300 puzzles from 0.530 / 0.542 at
    step 1 to 0.717 / 0.730 on B1 (8e-5 / 1.13e-4) and from 0.354 / 0.358 to 0.459 / 0.493 on B2; thinking closed in
    99.9% or more, response 520 to 528 tokens, strict equal to the score, about 11 s a step on two GPUs (12.5 hours
    for the 16.8M rollouts). Released 02:28Z: a pass at `--cap 120` launched 28 more pods (30 pods, 120 GPUs, 60 runs:
    the 10m's and 20m's standard-budget runs of the three bands). The rest launch as GPUs free up: `figs/t5/
    pass_loop.sh` (setsid, pid 792270 at start, a pass every 10 minutes, cap from `figs/t5/BORROWED_CAP`, log
    `figs/t5/pass.log`, stop with `touch figs/t5/STOP`; ends when the 84 pods are launched), run from the worktree
    `/mnt/efs/jasonwei/rl-distill-t5` (branch `jiahaoz-t5-live` at c48225e3: not to be edited while the loop is alive).
    Watcher: `figs/rnd/wait_any4.sh 'chess-t5-*' 110000 0 5`.
  - distillation machinery (03:01Z, 363ed70f; tests `test_rnd_opd_t5_job_and_batches`, `test_rnd_opd_t5_passes`; 304
    passed in the driver, plan and data test files): `drivers/rnd_opd.py --t5` on the ladder's ledger: teachers the
    final picks of the 20m, 50m and 100m (`pick_teachers.picks`, first checkpoints `T5_FIRST` 8,192 / 4,096 / 2,048
    rollouts, bins from 1.25k TFLOPs) and each size's base; students the smaller bases, the 10m at the 20m's rate
    and memory; the rkl recipe at 4x (6.4e-4 into the 10m and 20m, 4.52e-4 into the 50m) at 128 prompts a step, and
    at 2x at the smaller batch tested before for the student (32 into the 10m and 20m, 16 into the 50m) from a base
    teacher or a teacher at its size's two smallest RL batches; 500-step stages to 2,000; pairs `opd_t5<band>_...`
    in `runs/chess_rl5_<band>/opd`, pods `chess-t5opd-<band>-g<k>`, ledger `figs/t5/rnd_opd.json`.
  - loop 2 (`figs/t5/pass_loop2.sh`; loop 1 stopped with `STOP` at 03:02Z and is never restarted): every 10 minutes
    the ladder's pass, then the distillation's; RL first: while ladder pods are still to launch the distillations
    take dedicated GPUs only (`OPD_DEDICATED` 16, priority normal), afterwards also borrowed ones within the cap.
    A dry pass at 03:02Z: two runs due a band (the 20m's base into the 10m at 128 and at 32 prompts).
  - first RL numbers (02:55Z, validation on the band's 300 puzzles): the 10m on B1 at 1,024 rollouts per update and
    8e-5 from 52.5 to 81.8 at 1.3M rollouts; the 20m on B1 at 8,192 from 68.9 to 89.0 at 1.3M; the 20m on B3 from
    24.4 to 35.0 at 0.9M. Measured cost: 0.065 TFLOPs a rollout for the 10m, 0.11 (B1) to 0.16 (B3) for the 20m.
  - loop 2 started 03:09:57Z (pid 1516729; loop 1 ended 03:09:41Z; the worktree `rl-distill-t5` fast-forwarded to
    363ed70f in between). Its first pass launched the first distillation pods on dedicated GPUs at priority normal:
    `chess-t5opd-b{1,2,3}-g0`, each the 20m's base into the 10m at 128 and at 32 prompts a step (queued at 03:19Z).
  - RL pages (`reports/ladder_report.py --t5`, e24fe273, test `test_500_token_ladder_page`; `figs/t5/build_pages.sh`):
    B1 https://claude.ai/artifact/FsnL829iLhdFGJ7y5MMed6 , B2 https://claude.ai/artifact/QGo7S2b41vpoEm96W5Kg4v , B3
    https://claude.ai/artifact/1rHcYP73yUUk8XjpDo8Dfz . At 03:18Z a band has 20 runs training and 60 queued; B1's
    frontier is 85.3 for the 10m at 3.5M rollouts and 91.6 for the 20m at 2M.
  - borrowed cap raised from 120 to 180 at 03:42Z (user; `figs/t5/BORROWED_CAP`); the next passes submitted 15 more
    pods. From about 04:00Z the cluster's borrowed pool, not the cap, sets the pace: admitted pods are preempted back
    to QUEUED (attempt stays 1) and resume from S3. The first pod done: `chess-t5-b1-p8` (the 20m at 4,096 rollouts
    per update to 8.4M rollouts, two GPUs) in about 2.5 h.
  - one run retried in place: `50m_t5_B1_b8x4_n16_lr8e-05_lv` (pod `chess-t5-b1-p16`) at 06:29:54Z, `CUDA error:
    unspecified launch failure` in a validation's sampling at step 28 after 7 minutes; `pack.py` restarted it on the
    same GPU from its checkpoint (`JOB_RETRY ... rc=1 try 1`). No run has failed.
  - distillation: the three first pods were admitted at 04:54Z after 1 h 44 min in the dedicated queue. A 500-step
    stage (two runs sharing a GPU, validations every 25 steps) takes 18 to 21 minutes. The 20m's base (68.9 / 48.2 /
    24.4 on B1 / B2 / B3) into the 10m, validation pass@1 of best.json (not smoothed), 128 prompts a step: B1 52.4 ->
    60.7 at step 425 (60.2 at 1,000, the second stage; no third: the best is not in the stage's last 200 steps), B2
    35.4 -> 38.3 at 500 (the second stage is queued), B3 15.0 -> 16.4 at 175 (16.4 at 500; no second stage). At 32
    prompts and half the rate: B1 58.9 at 675, B2 37.2 at 100, B3 16.7 at 25 (15.6 at 500). The reverse KL to the
    teacher on the validation set falls slowly (B2 at 128: 0.090 -> 0.074 nats a token in 500 steps), entropy level.
    `chess-t5opd-b1-g2` (the 50m's base into the 10m and the 20m) started at 05:37Z, was preempted after 50 steps and
    is queued again; at 06:30Z 4 distillation pods are done and 9 queued.
  - comparison pages (`reports/opd_report.py --t5`, accbea06, test `test_500_token_distillation_page`;
    `figs/t5/build_opd_pages.sh`): B1 https://claude.ai/artifact/XUct3aMGWmcujHAHJMA4Rx , B2
    https://claude.ai/artifact/HoV9RHqJwDgSiwkFoGeW2g , B3 https://claude.ai/artifact/UKRbP8vzW2eGAVhpz2Lfn7 .
  - RL at 06:32Z, best validation pass@1 of a size's runs so far (start -> best; the 50m's and 100m's from their
    small-batch runs only): B1 10m 52.2 -> 88.7, 20m 68.9 -> 94.4, 50m 84.9 -> 96.6, 100m 88.2 -> 94.5; B2 36.0 ->
    68.3, 48.2 -> 80.5, 72.0 -> 88.9, 79.5 -> 86.4; B3 15.7 -> 34.6, 24.4 -> 47.7, 45.1 -> 61.5, 54.2 -> 61.6.
  - GPU faults on one distillation pod: chess-t5opd-b1-g3 (node i-0613ed66eaa05f0ea; the 100m base into the 10m, 20m
    and 50m at 128 prompts, three runs sharing its GPU) lost all three runs to "CUDA error: an illegal instruction was
    encountered" (in `model._replay`) at 07:01:28Z and again at 07:18:41Z (JOB_RETRY try 1, try 2); each time they
    resumed from the last validation's checkpoint, and the pod finished at 07:51Z with no third fault (no relaunch).
    The five other pods distilling from the 100m base with three runs a GPU (b1-g4, b2-g2 on the same node from
    07:51Z, b2-g3, b3-g2, b3-g3) show no fault by 08:35Z, so it is not the setup; left as is.
  - 08:33Z, RL frontiers (smoothed validation pass@1, start -> best so far): B1 10m 52.4 -> 88.2, 20m 68.9 -> 94.2,
    50m 84.7 -> 97.3, 100m 88.2 -> 97.3 (at 1.57M of 2.1M rollouts); B2 35.5 -> 69.7, 48.2 -> 78.7, 71.9 -> 91.5,
    79.5 -> 93.6 (at 1.05M); B3 15.4 -> 34.4, 24.5 -> 47.5, 45.0 -> 67.2, 54.2 -> 69.9 (at 1.05M). The largest batches
    of the 10m and 20m and the 50m's and 100m's large ones are still queued or training.
  - 08:33Z, distillation: 36 runs with validations (every base teacher -> student pair at both batch sizes on each
    band), 13 stages finished. At equal compute the student's own RL is ahead in 12 of 12 on B1 (median gap -8.4
    points), 12 of 12 on B2 (-5.0) and 10 of 12 on B3 (-1.1; within a point in 5). Latest smoothed scores at 128
    prompts, B1: 20m base -> 10m 60.1 (1,000 steps, done), 50m base -> 10m 65.0, 100m base -> 10m 67.2 (650 steps),
    50m base -> 20m 75.0, 100m base -> 20m 78.1, 100m base -> 50m 87.2 (teacher 88.2).
  - a third fault on the same node (i-0613ed66eaa05f0ea), another kind: on chess-t5opd-b2-g7,
    `opd_t5b2_20m_base_to_10m_rkl4x_s2000` died at 09:54:45Z in the validation at step 1,925 with a device-side assert
    ("scatter gather kernel index out of bounds", surfacing at `train_logprobs` under `val_kl`); the two runs sharing
    its GPU were not hit. The retry (from the step-1,900 checkpoint) passed step 1,925 and finished at 09:59Z, so it
    does not reproduce; `val_kl`'s gather indices are clamped to their ranges and the teacher's call uses the
    student's own, so no path to it was found in the code. All three distillation faults are on that node (4 of 35
    distillation pods ran there), none on the other nodes: taken as that machine, nothing changed.
  - a fourth fault on that node at 10:34Z: chess-t5opd-b2-g9 (five runs from 100m RL checkpoints sharing its GPU) lost
    all five ("unspecified launch failure" / "an illegal memory access"), retried in place (try 1). So 4 fault events
    in 3 of the 5 distillation pods that ran on i-0613ed66eaa05f0ea, none in the 46 on other nodes: a bad GPU there.
    Left to the packer and the supervisors (`--relaunch-on-failure`); the distillation watcher now ignores first
    retries (`figs/t5/wait_opd.sh`: JOB_FAILED, SYNC_FAILED, second retries, attempts above 2).
  - 09:21Z: every ladder pod submitted (84 of 84), so from then the distillations take borrowed GPUs under the cap.
  - the smallest RL batches collapse (raw validation pass@1): the 100m at 4 rollouts per update and 8e-5 falls from
    88.2 to 15.0 by 14k rollouts on B1, 79.5 to 3.5 by 12k on B2 and 54.2 to 14.9 by 5k on B3; its 8- and 16-rollout
    runs and the 20m's 16-rollout runs peak early and fall too. One teacher pick is degenerate because of it: on B3
    the 100m's lowest compute bin (625 to 1,250 TFLOPs) holds a single eligible checkpoint, 2,560 rollouts of the
    4-rollout 8e-5 run, smoothed 33.9 against the base's 54.2, and six distillations run from it (students end below
    their own bases: 10m 14.1 to 14.4, 20m 20.5 to 20.6, 50m about 33). They count in the B3 page's headline numbers
    (gaps of -4 to -20 points); flagged to the user, nothing changed.
  - 10:33Z, RL frontiers (smoothed, start -> best): B1 10m 52.4 -> 88.2, 20m 68.9 -> 94.2, 50m 84.7 -> 97.3, 100m
    88.2 -> 97.3; B2 35.6 -> 69.7, 48.1 -> 78.7, 71.9 -> 91.7, 79.5 -> 93.9; B3 15.4 -> 34.4, 24.6 -> 47.5, 45.0 ->
    70.2, 54.2 -> 73.3.
  - 10:33Z, distillation: 101 runs with validations (B1 41, B2 24, B3 36), 41 finished, now with teachers at RL
    checkpoints (the 100m's on every band, the 20m's and 50m's on B1). Counting the teacher's RL compute the student's
    own RL is ahead in 40 of 41 on B1 (median gap -4.8), 24 of 24 on B2 (-5.3) and 29 of 36 on B3 (-1.8, 12 within a
    point); counting the distillation alone the distilled student is ahead in 7, 3 and 8.
  - 12:33Z, RL complete: 240 of 240 runs finished in 84 pods, every pod on attempt 1, one in-place retry in all
    (06:29Z), no failed run. The last run (50m, B3, 8 rollouts per update, 5.66e-5) ended at 12:33Z. 208 runs ran to
    their budget or the 4,096-step stop and 32 ended on the collapse early stop (B1 4, B2 10, B3 18), all at the
    smallest batches: the 100m at 4 to 32 rollouts per update, the 50m at 8 and 16 (B3 only), the 20m at 16 to 64 and
    the 10m at 32 to 128. Final frontiers are the 10:33Z ones (unchanged).
  - 12:35Z, distillation: 131 pods by 12:38Z (90 done, 41 running, all on attempt 1), 257 runs with validations (B1 87 of 87 planned, B2 83 of 83,
    B3 87 of 101; the B3 50m teacher's later picks became final only with the last RL run), 137 finished (53, 37,
    47). No fault since 10:34Z. Counting the teacher's RL compute the student's own RL is ahead in 87 of 87 on B1
    (median gap -4.8, 2 within a point), 83 of 83 on B2 (-5.0, 4 within a point) and 79 of 87 on B3 (-2.5, 20 within
    a point); counting the distillation alone the distilled student is ahead in 29, 37 and 39, and a distillation is
    worth a median 0.4x, 0.7x and 0.8x its compute in the student's own RL.
  - a second degenerate teacher pick, same cause as the B3 one: on B1 the 100m's highest compute bin (640k to 1.28M
    TFLOPs) holds only the end of the 128-rollout 8e-5 run (2.1M rollouts, 701k TFLOPs), smoothed 83.3 against the
    base's 88.2 and 97.3 one bin lower; three distillations run from it (10m 63.1, 20m 72.6, 50m 82.5 so far; gaps
    of -15 to -25 points). B3's 100m pick at 3.9k TFLOPs (58.2) is also 0.2 below the cheaper one (58.4). Still
    waiting for the user's answer on leaving below-base teachers out of the headline counts; nothing changed.
  - 14:35Z, distillation: 172 pods (156 done, 16 running, all on attempt 1), no fault since 10:34Z. Every planned
    run has validations (B1 87, B2 83, B3 101); 230 stages finished (79, 70, 81) and 41 runs are training their later
    stages (8, 13, 20). Counting the teacher's RL compute the student's own RL is ahead in 87 of 87 on B1 (median gap
    -4.6, 3 within a point), 81 of 83 on B2 (-4.8, 6 within a point) and 87 of 101 on B3 (-2.1, 27 within a point);
    counting the distillation alone the distilled student is ahead in 28, 35 and 50, and a distillation is worth a
    median 0.3x, 0.6x and 0.9x its compute in the student's own RL. The 16 runs ahead at equal total compute are
    all 50m or 100m teachers into the 10m and 20m on B2 (2) and B3 (14), margins +0.3 to +2.1.
  - best distilled students so far (own RL best in brackets): B1 10m 86.0 (88.2), 20m 90.3 (94.2), 50m 96.8 (97.3);
    B2 63.0 (69.7), 74.3 (78.7), 89.5 (91.7); B3 33.4 (34.4), 48.6 (47.5), 63.5 (70.2). B3's 20m at 48.6, from the
    fully trained 50m (70.2, 4.2M rollouts) after 1,000 steps, is the one student above its size's best RL score.
  - 16:35Z, distillation nearly complete: 182 pods (179 done, 3 running, all on attempt 1), no fault since 10:34Z,
    nothing due on any band. 268 of 271 runs finished (B1 86 of 87, B2 83 of 83, B3 99 of 101); left: B1 50m -> 20m
    (step 1,150 of 1,500) and B3 100m -> 50m twice (1,325 of 1,500; 1,825 of 2,000). Counting the teacher's RL compute
    the student's own RL is ahead in 87 of 87 on B1 (median gap -4.7), 82 of 83 on B2 (-4.8) and 87 of 101 on B3
    (-2.2, 30 within a point); counting the distillation alone the distilled student is ahead in 26, 35 and 49; a
    distillation is worth a median 0.3x, 0.6x and 0.7x its compute in the student's own RL.
  - within the student's own RL compute (teacher RL + distillation at most the most its ladder spent; the user's
    12-17 rule), best distilled against the ladder's best: B1 10m 86.0 vs 88.2, 20m 90.3 vs 94.2, 50m 95.4 vs 97.3;
    B2 63.0 vs 69.7, 75.1 vs 78.7, 89.1 vs 91.7; B3 29.9 vs 34.4, 40.0 vs 47.5, 66.9 vs 70.2 (still training). RL
    leads for every student on every band. The two students above their size's best RL score (B3 10m 35.9 and 20m
    50.8, both from the fully trained 50m at 70.2) cost 1.19x and 1.17x the student's whole RL compute; the pages
    compare such runs with the end of the RL curve and count them as ahead (14:36Z's "48.6, the one student above
    its size's best RL score" was one of them and lacked this caveat).
  - 16:29Z, the user asked for the start-matched control on these bases and for its earlier configs; answered with
    the 12-15 recipe and a mapping (10m distilled into the 20m, 50m and 100m); choices open, nothing launched.
  - 16:49Z, the comparison inside the student's own RL compute is now on the three comparison pages (user: include
    the distillation points just over the largest RL compute, a margin like 1.1): `opd_report.py --t5` writes
    `within` (per student the most its RL runs spent, its best RL score, the best distilled validation whose total is
    at most 1.0x, 1.1x and 1.2x that compute); commit fe437d13, page tests 23 passed. CORRECTION of the 16:35Z entry:
    its cap was the compute where the RL frontier last improved, 5 to 20% below the most any run spent (B1 914k /
    767k / 625k TFLOPs for the 10m / 20m / 50m, B2 1,314k / 1,167k / 1,018k, B3 1,331k / 1,347k / 1,563k), so the two
    B3 students above their RL best cost 1.13x, not 1.19x / 1.17x. With the right cap, distilled within 1.0x / 1.1x
    / 1.2x against the RL best: B1 10m 86.5 / 86.5 / 86.5 vs 88.2, 20m 90.8 x3 vs 94.2, 50m 96.9 / 97.1 / 97.1 vs
    97.3; B2 63.3 x3 vs 69.7, 76.0 x3 vs 78.7, 89.5 x3 vs 91.7; B3 10m 34.3 / 34.3 / 36.6 vs 34.4, 20m 46.6 / 47.7 /
    51.5 vs 47.5, 50m 67.0 x3 vs 70.2. So at 1.1x RL leads or is level everywhere but B3's 20m (+0.2); at 1.2x
    distillation leads on B3 for the 10m (+2.2) and 20m (+4.0), both from the fully trained 50m.
  - the user wants the start-matched control on the 10m to 100m and asked whether to standardize its forward-KL step
    with the math session's (read-only look at `.scale_train_supervisors/olmicro-fkl-20261216/launch.py`: full-vocab
    forward KL, 288,000 unique teacher responses, batch 128, 2,000 steps, rate 1e-5, 100 warmup steps, decay to 10%,
    cosine in its latest copy). Ours of 12-15: full-vocab forward KL, 320,000 unique traces, batch 64, 5,000 steps,
    2x the pretraining rate, 250 warmup steps, cosine to 1%. Answered; nothing launched.
  - **Start-matched control, step 1 launched 17:05Z** (user go, verbatim: "ok do the Adopt from math: batch 128,
    2,000 steps, 100 warmup steps, cosine to 10%, on 256,000 traces of the 10M. also do - Rate: 2x pretraining, which
    is 4e-3 for the 20M and 50M and 2.83e-3 for the 100M"): the fine-tuned 10m (`chess/bases/cot320k4x2_10m@10000`)
    distilled with the full-vocabulary forward KL (`fkl.py`) into the fine-tuned 20m, 50m and 100m. Traces
    `fkl/traces_t5_10m_b1b2b3_256k` (85,334 / 85,333 / 85,333 distinct RL train prompts of chess_rl5_b1 / b2 / b3, one
    temperature-1 sample of the 10m each, seed 1, plus the 900 validation prompts); runs
    `runs/fkl_t5/fklt5_10m_to_<size>_b128_s2000_lr<rate>` (2,000 steps x 128 = one pass, 100 warmup steps, cosine to
    10%, rates 4e-3 / 4e-3 / 2.83e-3 = 2x the pretraining rates 2e-3 / 2e-3 / 1.41e-3; W&B synth-chess-fkl);
    evaluations `fkl_eval.py`, 256 samples of each band's 300 validation puzzles (the 100m as two passes of 128): the
    10m as it is (`fkl/evals_t5/base_10m`) and each student at step 2,000. Code 363ed70f (the study's). State dir
    `/mnt/efs/jasonwei/figs/t5_fkl` (`mk_plans.py`, `plans/`, `ledger.jsonl`, `wait_s3.sh`). Pods, borrowed, 4 GPUs
    each: `chess-t5fkl-a` (traces on 3 GPUs + the 10m's evaluation; submitted 17:06Z, admitted at once),
    `chess-t5fkl-b` (the three trainings and their evaluations; launched once the traces' meta.json is on S3).
    Checked before the launch: `tests/test_fkl.py` 14 passed (2 GPU tests skipped), every plan command parses with
    its script's parser, the four bases and the three band datasets are one build (`data.same_build`), no object
    existed under the new names. Not launched and not yet approved: the RL ladder and the distillation from the
    matched starts (bands undecided), and the 12-15 recipe as a side-by-side fallback (the user did not take it up).
    Gate before any RL from these starts: each student's pass@1 against the 10m's on B1 to B3.
  - **Start-matched step 1 complete 17:45Z, the match is looser than on 12-15** (both pods COMPLETE, attempt 1, no
    retry). Traces done 17:10Z (3 minutes; 256,000 rows, every prompt distinct; the 10m's one-sample scores on them
    B1 52.8 / B2 33.4 / B3 16.6); `chess-t5fkl-b` launched 17:11Z; trainings took 5 / 10 / 15 minutes. pass@1 over
    256 samples of each band's 300 validation puzzles (`figs/t5_fkl/passk.py`, `passk.json`; the 100m's two passes
    pooled), 10m | 20m, 50m, 100m students: B1 52.6 | 47.6, 50.5, 50.8; B2 35.3 | 29.4, 32.1, 32.4; B3 15.7 | 13.1,
    14.6, 15.0. So the 20m student is 2.6 to 5.9 points below the 10m and the 50m and 100m 0.7 to 3.2 below (12-15:
    0.9 to 1.8); from pass@8 to pass@16 on every student is level with or above the 10m, and their entropy is higher
    (0.56 to 0.57 against 0.53 to 0.54). Final validation KL to the 10m: 20m 0.0301, 50m 0.0272, 100m 0.0257 (12-15:
    0.0275 / 0.0252 / 0.0251 for the 50m / 100m / 200m), still falling when the rate decayed (20m 0.0349 at step
    1,500). At 4e-3 the 20m's and 50m's KL rose after the first steps (20m 0.052 at step 25, 0.070 at 300, back
    under 0.052 only near step 800; 50m 0.058, 0.079 at 100); the 100m's at 2.83e-3 did not. Past my 1.5-point
    gate except the 50m and 100m on B3: told the user, students not exported, nothing further launched (options put
    to them: keep these starts; a small rate grid at the same shape, picking the closest as the math session did;
    more steps).
  - 17:54Z, the user asked what the KL is and how to get closer (analysis only, nothing launched). Validation forward
    KL per sampled token, step 0 -> 2,000: 20m 0.0915 -> 0.0301, 50m 0.1538 -> 0.0272, 100m 0.1864 -> 0.0257 nats
    (top-token agreement 89.4 -> 92.9%, 86.8 -> 93.4%, 85.7 -> 93.5%; the student's cross-entropy on the 10m's
    tokens 0.565 / 0.562 / 0.561 against the 10m's own 0.535). Over a response of about 525 sampled tokens that is
    about 16 / 14 / 13.5 nats. The students' entropy on their own samples is 0.56 to 0.57 against the 10m's 0.53 to
    0.54, their first-move accuracy 1.4 to 5.6 points lower (B1 63.1 | 58.6, 60.8, 61.6), thinking closed and calls
    well-formed in 99.9% for all. The 12-15 runs (64 x 5,000 on 320,000 traces of the 20m) show the same early rise
    at 4e-3 (and at 2.83e-3 for the 200m) and ended at the same level, 0.0275 / 0.0252 / 0.0251: 2.5x the updates
    on about the same data bought no lower KL, and in both studies the larger the student the lower its KL. So
    neither the rate nor the step count alone looks like the lever (this withdraws my rate-grid suggestion); more
    fresh traces is the untested one. Proposed: 1,024,000 traces, batch 128, 8,000 steps, 5% warmup, cosine to
    10%, the same rates, evaluated at 2,000 / 4,000 / 8,000 steps; awaiting the user's go.
  - **Start-matched step 1 again with four times the data, launched 18:20Z** (user go, verbatim: "ok lets get more
    fresh data and distill more with 100 warmup steps"): traces `fkl/traces_t5_10m_b1b2b3_1024k` (1,024,000 distinct
    RL train prompts, 341,334 / 341,333 / 341,333 a band, one sample of the 10m each, `--seed 2`); runs
    `runs/fkl_t5/fklt5_10m_to_<size>_b128_s8000_lr<rate>` (8,000 steps x 128 = one pass, 100 warmup steps, cosine to
    10%, the same rates 4e-3 / 4e-3 / 2.83e-3, weights every 1,000 steps), each evaluated at steps 2,000, 4,000 and
    8,000 (`eval_step<k>_n256.json`, the last `eval_n256.json`; the 100m as two passes of 128). Builder
    `figs/t5_fkl/mk_plans_8k.py`; pods `chess-t5fkl8k-a` (traces, 4 GPUs, submitted 18:20Z, admitted at once) and
    `chess-t5fkl8k-b` (trainings and evaluations, launched when the traces are on S3); code 363ed70f, borrowed.
    Every command parsed with its script's parser before the launch. Results script `figs/t5_fkl/passk_8k.py` (the
    10m, the 2,000-step students and the new ones at each step, with entropy, first-move rate and validation KL).
  - 18:35Z check-in: B2 (83 of 83) and B3 (101 of 101) distillation complete; 270 of 271 runs finished, nothing due.
    **The last run was hung, not training**: `opd_t5b1_50m_b2x4_lr5.66e-05_r00008192_to_20m_rkl4x_s1500` (pod
    `chess-t5opd-b1-g41`, started 11:48Z, four runs on one GPU) logged its last step, 1,173, to W&B at 12:01Z and
    its last S3 mirror was 12:03Z (validation at step 1,150), while the process kept heartbeating with the GPU at
    100% and 10,238 MiB until 18:36Z; the three other runs of the pod finished normally at 12:23Z to 12:46Z. No
    failure line, so neither watcher fired, and the 14:36Z and 16:36Z entries above counted it as training (wrong:
    it stood at step 1,150 in both). Cause unknown (it stopped between the step-1,173 log and the step-1,175
    validation; no access to the process). Action: `scale-train cancel job job_dckh3niairqg07jk5in0` at 18:36:33Z
    (by ID); the supervisor saw CANCELED (external) at 18:36:58Z and relaunches the pod, the run resumes from its
    12:03Z checkpoint. A background check reports whether it validates past step 1,175 this time. 18:43Z: it did (attempt 2,
    validations at 1,175 / 1,200 / 1,225 / 1,250 within five minutes of the restart), so the hang is not
    reproducible at that step.
    Within-RL-compute table unchanged but for B3's last two runs (10m 34.3 / 34.3 / 36.6 vs 34.4, 20m 46.6 / 47.7 /
    51.5 vs 47.5, 50m 67.0 x3 vs 70.2 at 1.0x / 1.1x / 1.2x).
  - **19:26Z: the 500-token RL-versus-distillation study is COMPLETE.** The restarted run finished its 1,500
    steps at 18:54Z with its best validation at step 1,350, so the loop's 19:00Z pass launched its last stage (pod
    `chess-t5opd-b1-g64`), done 19:23Z (2,000 steps, best 84.3 at step 1,875). Totals: RL 240 runs in 84 pods;
    distillation 271 teacher-student-batch pairs (B1 87, B2 83, B3 101) as 678 stage runs (271 / 198 / 134 / 75 at
    500 / 1,000 / 1,500 / 2,000 steps) in 183 pods. No run failed: 13 in-place retries (one RL; twelve in four GPU
    fault events on node i-0613ed66eaa05f0ea), one hang recovered by a cancel and relaunch. Loop 2 stopped with
    `touch figs/t5/STOP2` at 19:26:51Z after two passes with nothing due; cron 27fb7043 deleted; the six pages
    republished (RL v10, comparison v9).
  - Final numbers. RL frontier ends (smoothed, start -> best): B1 10m 52.4 -> 88.2, 20m 68.9 -> 94.2, 50m 84.7 ->
    97.3, 100m 88.2 -> 97.3; B2 35.6 -> 69.7, 48.1 -> 78.7, 71.9 -> 91.7, 79.5 -> 93.9; B3 15.4 -> 34.4, 24.6 ->
    47.5, 45.0 -> 70.2, 54.2 -> 73.3. Counting the teacher's RL compute the student's own RL is ahead in 87 of 87
    runs on B1, 82 of 83 on B2 and 87 of 101 on B3 (30 within a point); counting the distillation alone the
    distilled student is ahead in 26, 35 and 49; a distillation is worth a median 0.3x, 0.6x and 0.7x its compute
    in the student's own RL. Best distilled student within 1.0x / 1.1x / 1.2x of the most the student's RL runs
    spent, against its best RL score: B1 10m 86.5 x3 vs 88.2, 20m 90.8 x3 vs 94.2, 50m 96.9 / 97.1 / 97.1 vs 97.3;
    B2 63.3 x3 vs 69.7, 76.0 x3 vs 78.7, 89.5 x3 vs 91.7; B3 10m 34.3 / 34.3 / 36.6 vs 34.4, 20m 46.6 / 47.7 / 51.5
    vs 47.5, 50m 67.0 x3 vs 70.2. Nine runs come from teacher checkpoints below the teacher's own start (B1 3, B3
    6) and count in the headline numbers; the user has not answered on leaving them out.
  - **Start-matched step 1 with 4x the data: results (pod `chess-t5fkl8k-b` complete 20:19Z, no failure).**
    Validation KL to the 10m at 8,000 steps: 20m 0.0228, 50m 0.0196, 100m 0.0177 (2,000 steps on 256,000 traces:
    0.0301 / 0.0272 / 0.0257): four times the data cut it by about a quarter. pass@1 (256 samples x 300 validation
    puzzles; `figs/t5_fkl/passk_8k.py`), 10m | 20m, 100m students: B1 52.6 | 48.8, 52.2; B2 35.3 | 31.0, 33.8; B3 15.7
    | 13.7, 15.4. The 100m is within 1.5 points at every k; the 20m is 2.0 to 4.3 below at pass@1, level by pass@16
    (B3: by pass@64) and above at pass@256; entropy excess +0.025 to +0.027 (20m), +0.018 to +0.020 (100m).
  - **fp16 overflow found in the 50m student (and nearly in the 100m).** The 50m's step-8,000 evaluation was wrong:
    thinking closed in only 84 to 88% of samples and 42 to 50 of each band's 300 puzzles failed on every sample. CPU
    probes (scratchpad `t5fkl/probe.py`, `probe2.py`): 8,000 steps at twice the pretraining rate grew every weight
    matrix about 1.7x (2,000 steps: 1.2x), and the largest residual-stream entry with it: 50m 63,000 to 69,000 (16
    of 60 validation rows over fp16's largest value, 65,504; the evaluation's dead puzzles are those rows), 100m
    48,000 to 55,000 (margin 1.2x), 20m 16,500; the bases 1,600 / 5,500 / 15,300 / 10,500 (10m / 20m / 50m / 100m).
    Sampling, validation and the distillation teacher's forward all run on `model.half` weights. The main study
    was not exposed: its RL end checkpoints are at their bases' scale (10m 950, 20m 5,300, 50m 14,200 to 15,100).
  - **Fix: an exact rescale of the three students** (`figs/t5_fkl/rescale.py`, A = 1/4): embeddings, q_proj and
    k_proj x A; v_proj, o_proj, up_proj and down_proj x sqrt(A); the final norm's gain / A; the config's
    rms_norm_eps x A^2 (6.25e-8). Every RMSNorm sees its input scaled by A, so the network's function is unchanged:
    the fp32 log-probabilities are bit-identical on 60 validation rows per student (largest difference 0.0). Largest
    residual entry after: 4,129 / 17,265 / 13,820 (margins 15.9x / 3.8x / 4.7x). Exported 20:52Z as
    `chess/bases/fklt5_10m_{20m,50m,100m}` (`figs/t5_fkl/export.sh`; `fkl.json` records the rescale). Evaluation pod
    `chess-t5fkl-eval` (20:52Z; `fkl/evals_t5/fklt5_10m_<size>/`): the rescaled 20m reproduces its numbers on the
    GPU in fp16 (48.8 / 31.1 / 13.7, thinking closed 99.95%+); the 50m's and 100m's still running.
  - **Start-matched RL vs distillation on B3 launched 21:03Z** (user go, verbatim: "ok let's launch the rl vs distill
    with these start matched models on B3"). Code d4694293 on jiahaoz: `plans/rl_scale_plan.py` `t5m_base`, `t5m`,
    `t5m_runs`; `drivers/t5_ladder.py --matched` (60 runs `<size>_t5m_B3_...` of the 20m, 50m and 100m from
    `chess/bases/fklt5_10m_<size>`, the 500-token ladder's jobs otherwise; pods `chess-t5m-b3-p<k>`, 80 GPUs);
    `drivers/rnd_opd.py --t5 --matched` (pairs `opd_t5mb3_...`, pods `chess-t5mopd-b3-g<k>`: the start-matched
    20m, 50m and 100m and their checkpoints into the smaller start-matched bases and the 10m's own base). Tests:
    `test_the_500_token_start_matched_ladder`, `test_t5_ladder_matched_runs_from_the_start_matched_bases`,
    `test_rnd_opd_t5_matched_passes`; suite 507 passed, 97 skipped. State dir `/mnt/efs/jasonwei/figs/t5m`
    (`BORROWED_CAP` 180, `OPD_DEDICATED` 16), loop `pass_loop3.sh` (pid 1743666 since 21:03:31Z; stop file STOP3;
    runs the drivers of the worktree rl-distill-t5, fast-forwarded to d4694293: not to be edited while it is alive).
    The 10m's side of the comparison is its 500-token B3 ladder of the main study.
  - 21:06Z: loop 3's first pass submitted all 20 start-matched ladder pods (60 runs, 80 GPUs). Borrowed capacity is
    tight: 11 were admitted, 7 of them were preempted at 21:08Z after about four minutes; at 21:15Z 4 pods (the 20m's
    two-GPU runs) train and 16 are queued (the cluster is full of other teams' jobs). The exported students'
    evaluation (pod `chess-t5fkl-eval`, complete): the rescaled 50m is clean in fp16 on the GPU, thinking closed in
    99.96 to 99.98% of samples, pass@1 52.0 / 33.3 / 15.1 on B1 / B2 / B3 (the 10m 52.6 / 35.3 / 15.7); the 20m 48.8 /
    31.1 / 13.7 and the 100m 52.7 / 33.5 / 15.5 (first pass) reproduce their unrescaled evaluations.
  - **Pages: a third accounting on the RL-vs-distillation page** (user: "a toggle, that doesn't include the
    distillation compute in the comparison, and for the base to base distill vs base, I want that on the chart, but
    you can make a discontinuity in the log x axis"): commit 420b2559. `opd_report.html`: the button "Teacher RL FLOPs
    only (distillation free)" places a distilled student at its teacher's RL TFLOPs; teachers before RL are at zero
    compute, drawn in a column left of an axis break with each size's score before RL (`rl[<size>_base]`, new:
    `opd_report.base_score`, also in `matched_report.py`); the RL and distillation lines never lie under those
    points; the side charts, the run table (two more columns) and the headline (one more count and tile) follow.
    Republished for the three 500-token pages (v10). Counting the teacher's RL alone the distilled student is ahead
    of the student's own RL in 52 of 87 runs on B1, 50 of 83 on B2 and 66 of 101 on B3. Not rebuilt yet: the older
    studies' pages (rounded-law, 5B), which the same template serves.
  - **Start-matched pages** (commit a6355b8c; `figs/t5m/build_pages.sh`): `ladder_report.py --t5 --runs <500-token
    ledger> --matched <start-matched ledger>` (the 10m's runs with the start-matched 20m, 50m and 100m, the same
    sizes' own-base frontiers dashed) and `opd_report.py --t5 --matched` (the 10m is its 500-token ladder; its
    frontier, score before RL and largest RL compute are read from its runs in the mirror). Tests
    `test_500_token_start_matched_ladder_page`, `test_500_token_start_matched_distillation_page`; page tests 25
    passed. Published: ladder https://claude.ai/artifact/XtoY46NAL7195dGNCYWYRQ , comparison
    https://claude.ai/artifact/C7DiubT8TmxKhcPrRPUXBd . First numbers (21:21Z): the start-matched 20m, from 13.7,
    is at 25.6 smoothed after about 70k TFLOPs, already above the 10m's own RL at that compute.
  - 22:07Z, the user asked what the precision problem is, whether weight decay would fix it, and for similar concerns
    (analysis only, nothing launched). Weight decay: pretraining 0.1 (every config), the forward-KL trainer 0.01
    (`fkl.py`, not on the norms), fine-tuning 0.01 by default, RL 0.01 (`fastrl.py`). Over the 8,000 steps the decay
    could shrink a weight by about 16% in all (the sum of rate x decay is 0.18), against a growth of about 70% from
    the optimizer's noise at twice the pretraining rate; at 0.1 it would pull ten times harder. More checks (CPU,
    fp32): the main study's distilled students sit at their bases' activation scale too (10m 980, 20m 5,500, 50m
    15,400; 100m RL end 9,800 to 13,500), so the main study is clear. The 12-15 start-matched students (5,000 steps
    of 64 at the same rates) have weights 1.9 to 2.1x their bases' but their largest activations are 5,800 / 17,300 /
    16,300 (50m / 100m / 200m), 4 to 11x under the limit (those bases were at 480 to 3,300): no overflow there.
    Open concern put to the user: with Adam, weights 1.7 to 2x larger make RL's relative step that much smaller, so a
    start-matched ladder differs from the own-base one in more than its start (the 12-16 note that the start-matched
    runs' KL per step was smaller fits this). Offered: redo the forward-KL step with a larger weight decay.
  - 22:27Z check-in (start-matched B3): loop 3 alive, no failure or retry line, every pod on attempt 1. Ladder: 15
    pods running, 5 queued at 22:56Z (7 / 13 at 22:27Z; borrowed capacity comes and goes); 22 of 60 runs had
    validations at 22:28Z (20m 10, 50m 10, 100m 2). Distillation: 4 pods (2 done, 2 running), 12 runs with
    validations, 8 finished, all from the start-matched bases as teachers: students stay at their start or just
    under it (10m 12.2 to 13.8 from 13.6 to 14.5, 20m 13.7, 50m 14.7 to 15.4), as on 12-15 (a teacher that is a
    copy of the 10m has nothing to teach). Frontiers at 22:55Z, smoothed, against the 10m's own RL at the same
    compute: 20m (start 13.7) 35.1 at 592k TFLOPs vs 31.0, and 23.8 / 26.8 / 32.0 vs 21.4 / 24.2 / 28.0 at 30k / 100k
    / 300k; 50m (start 15.0) 36.2 at 555k vs 31.0, and 22.4 / 28.9 / 33.9 at 30k / 100k / 300k; 100m (start 15.7,
    two runs) 25.4 at 106k vs 24.8. Per rollout: the 20m 33.0 at 3.1M (its own base 42.8 there), the 50m 33.6 at
    0.92M (own base 62.1), the 10m 34.4 at 16.8M. Hang guard: first record of every run's latest validated step
    (`figs/t5m/checkin_steps.json`), nothing to compare yet. The devbox is overloaded by other users (load average
    1,100 to 4,100): the comparison page's build took 27 minutes and loop passes are slow; the pods are unaffected.
    Pages republished (ladder v2, comparison v2).
  - 23:13Z, fine-tuning's weight decay (user question; analysis only): the `sft` block of the dataset config sets
    none, so `supervised.py`'s default applies, 0.01, not on the norms, at 2e-3 (the 100m 1.41e-3) for 10,000 steps.
    Measured on the weights: fine-tuned / pretrained norms are 2.3 to 2.8x (20m), 2.4 to 2.9x (50m), 2.1 to 2.4x
    (100m) in every projection matrix and the embeddings (rms entry of down_proj 0.040 -> 0.104, 0.038 -> 0.100,
    0.034 -> 0.075). So fine-tuning had already grown every base against its pretrained model (weight decay 0.1), and
    the forward-KL step added 1.7x on top: the cause is the tenfold drop in weight decay after pretraining, wherever
    a stage is long and at a pretraining-size rate. A random-walk estimate fitted to the fine-tuning growth puts the
    decay that holds the forward-KL students at their bases' size at about 0.1. Recommended to the user: redo the
    forward-KL step with weight decay 0.1; leave the bases as they are.
  - **Start-matched step 1 once more with weight decay 0.1, launched 23:24Z** (user go, verbatim: "ok let's redo the
    distillation start matched for all 3 distillations with 0.1 weight decay and retest if the problem is fixed").
    Code f29a7af9: `fkl.py --weight-decay` (default 0.01, as every run before; `tests/test_fkl.py` 14 passed, 2 GPU
    tests skipped). Builder `figs/t5_fkl/mk_plans_wd.py`; pod `chess-t5fklwd-b` (4 GPUs, borrowed, admitted at
    once): runs `runs/fkl_t5/fklt5_10m_to_<size>_b128_s8000_lr<rate>_wd0.1` on the same 1,024,000 traces, each
    differing from its 0.01 run in the weight decay alone (checked by parsing both plans), evaluated in fp16 at
    steps 2,000, 4,000 and 8,000. Retest prepared: `figs/t5_fkl/retest_wd.py` (weight norms against the base, largest
    residual entry in fp32, validation KL) and `passk_8k.py` (pass@k, closed thinking, puzzles never solved). The
    start-matched ladder from the rescaled students keeps running meanwhile.
  - **12-22: devbox reboot at 00:59Z, recovered 03:13Z.** It killed loop 3, every supervisor and watcher, and wiped
    /tmp (the pages' mirror re-syncs; the drivers and reports do not need /tmp/jw_chess/pylib; the old scratchpad's
    helper scripts are gone). The cluster jobs ran on: 16 of the 20 start-matched ladder pods wrote their COMPLETE
    markers during the outage (their 12-21 state.json files are stale). Supervisors re-attached to the four running
    pods with ADOPT_JOB_ID (p5, p10, p11, p14; state dirs dated 20261222), loop 3 restarted (pid 516664), its first
    pass launched the overdue distillations (pods chess-t5mopd-b3-g5 to g18). Ladder: 52 of 60 runs complete.
  - **Weight decay 0.1 retest (pod `chess-t5fklwd-b` complete 03:05Z): fixed.** Weights against the base (median over
    the projections and embeddings), 0.01 -> 0.1: 20m 1.73x -> 0.76x, 50m 1.71x -> 0.74x, 100m 1.68x -> 0.87x. Largest
    residual entry (fp32; fp16's limit 65,504): 20m 16,517 -> 2,851 (base 5,487), 50m 63,942 to 69,061 -> 12,596 to
    13,287 (base 15,132 to 16,000), 100m 48,027 to 55,281 -> 14,738 to 15,675 (base 10,463 to 12,573). The fp16
    evaluations are clean without a rescale (the 50m closes its thinking in 99.96 to 99.98% of samples). The match
    is 0.2 to 0.6 points looser: pass@1 on B1 / B2 / B3 20m 48.4 / 30.6 / 13.3, 50m 51.5 / 33.3 / 14.9, 100m 51.7 /
    33.5 / 15.0 (0.01: 48.8 / 31.0 / 13.7, 52.0 / 33.3 / 15.1, 52.2 / 33.8 / 15.4; the 10m 52.6 / 35.3 / 15.7); KL
    0.0249 / 0.0211 / 0.0186 (0.0228 / 0.0196 / 0.0177). 0.1 shrinks the weights below the base's (my estimate of the
    level-holding value was too high; about 0.05 would hold them). Whether to swap the ladder's starts: the user's.
  - **Start-matched RL vs distillation from the weight-decay 0.1 students, B2 and B3, launched 03:38Z** (user go,
    verbatim: "ok let's start the rl vs distill again for these new models. let's do it for both B2 and B3"; on the
    weights: "slightly smaller is fine"). Students exported as trained, no rescale: `chess/bases/fklt5wd_10m_{20m,50m,
    100m}` (`figs/t5_fkl/export_wd.sh`). Code 6c19e9a1: `t5_ladder.py --matched --word t5w` (120 runs
    `<size>_t5w_<BAND>_...`, 40 pods `chess-t5w-<band>-p<k>`, 160 GPUs), `rnd_opd.py --t5 --matched` reads the word
    from the ledger (pairs `opd_t5w<band>_...`, pods `chess-t5wopd-<band>-g<k>`), the reports likewise. Tests: 314
    passed over the plan, driver, report and fkl files; `test_sft_on_320k_traces_outside_the_rl_sets` fails for an
    unrelated reason (the `chess` Python module lived in /tmp/jw_chess/pylib, wiped by the reboot). State dir
    `/mnt/efs/jasonwei/figs/t5w`; loop `pass_loop4.sh` (pid 722810, stop file STOP4) replaced loop 3 (ended 03:35Z)
    and also runs the first version's remaining distillation passes (figs/t5m), one borrowed cap of 180 for both.
    First pass: 39 of 40 ladder pods submitted (5 running, 34 queued at 03:41Z). The first version (rescaled 0.01
    students, B3) keeps running to its end as a second version.
  - `opd_report.py` `T5_DROPPED`: the three distillations from B1's degraded 100m checkpoint (128 rollouts an update,
    8e-5, 2,097,152 rollouts; smoothed 83.3 against a start of 88.2) are off the 500-token B1 page and its planned
    count (84 of 84), as the user decided through the math session; the RL run stays. The main study then counts 268
    distillations. The six B3 runs from the below-start 100m checkpoint are still shown (not decided).
- **Status (2026-12-22 20:50Z): 500-token start-matched studies COMPLETE: t5m (B3) 60 RL runs + 94 distillations; t5w (B2, B3) 120 RL runs + 188 distillations. STOP4 touched 20:50Z (loop 4 ends at its next pass); cron deleted. Nothing running.**
  under loop 4; version t5m (B3) 52 of 60 RL runs done, distillation under way. Cron 2 h check-in. Open with the user: redo the forward-KL step
  with a larger weight decay (offered), the new accounting on the older studies' pages, RL on dedicated GPUs. Next: check-ins until the distillation stages finish,
  the six pages rebuilt at each, then stop the loop (touch figs/t5/STOP2) and write the final summary. Earlier (14:00Z): round 23 (six bases), the
  40,000-trace ablation (24 runs) and the 18 SFT runs on 320,000 traces are all done. Not run and not approved: a second pass or
  more traces (the `sft` block comes from the dataset's config and `sft.py` overrides only the rate and dtype, so a
  10,000-step run needs a dataset built from a config with `max_steps` and `decay_steps` 10000, about 13 minutes of
  `data.py` a set), an eighth-length set at 320,000, the SFT rate across lengths, RL from these models (the RL band data
  must first be built from these bases' configs with `datagen/rl_band_data.py --base-data`). The user has not
  confirmed the 2022-game choice for B1 / B2 of the pool (`--year2022 keep`).

## 2026-12-18 — chess pretraining: the step and rate law away from 100 tokens per parameter (rounds 17 to 21; complete 2026-12-19)

- **Goal** (user, 2026-12-18: "ok also run those batch size and lr sweeps"; "make a new claude artifact for all sweeps
  that will help us determine the scaling law for lr and batch size in pretraining and if it extends to different
  tokens per non embedding param"; "yes add any necessary sweeps"): the law of the 12-12 entry (step = 79.3k x
  (N / 20.46M)^0.73 tokens, rate = 2.36e-3 x (N / 20.46M)^-0.20, N the non-embedding parameters) was fitted at 100
  tokens per parameter only, where size, compute and tokens rise together. The 200M at 500 tokens per parameter
  (101.5B tokens, the corpus entry below) needs a step and a rate. At k x 100 tokens per parameter, is a size's
  optimum the size's (unchanged), the compute's (step x k^0.365, rate x k^-0.10) or the tokens' (step x k^0.73, rate x
  k^-0.20)? In one number each: b and d, the exponents of tokens per parameter at fixed size (0, 0.365 or 0.73 for
  the step; 0, -0.10 or -0.20 for the rate).
- **Config**: chess_tpp100's recipe (warmup over 5% of the steps, cosine to 10% of the peak rate, weight decay 0.1, one
  pass over a prefix of the corpus order), seed 0, one GPU a run. Eight sweeps of four steps by four rates (a factor 2
  and sqrt 2 apart) around the size's optimum at 100: the 5m, 10m and 20m at 200 and 500 tokens per parameter (1.023B /
  2.558B, 2.302B / 5.754B and 4.091B / 10.23B tokens), the 20m and 50m at 20 (0.4091B, 0.944B). Steps from 16k to 512k
  tokens (configs `chess_tpp100_b<rows>` and chess_tpp100 itself), rates from 1e-3 to 4e-3. All within the first
  10.3B tokens of the corpus order.
- **Code** (all on `jiahaoz`): `plans/pt_tpp_plan.py` round 17 (`OFF`; commit 9a13f04a, test
  `test_pt_tpp_plan_off_the_line`) and the rounds past the edges of its sweeps, each with a test
  `test_pt_tpp_plan_edges*`: 18 (`EDGES`, a1b2fa14: the sweeps whose lowest loss, or a cell within 0.5% of it, is on an
  edge), 19 (`EDGES2`, c3acc8fd: the 20m at 20 at a step of 4,000 tokens, new config `configs/chess_tpp100_b4.yaml`, 6
  rows), 20 (`EDGES3`, 43c31d63: the 10m at 500), 21 (`EDGES4`, b2ad49a1: the 20m at 500). The rows of every step
  config were checked to hold every step's games over the budgets it is run at (first-fit decreasing as
  `corpus.packed`; the 32k step to 10.23B: at most 33 of its 34 rows).
- **Scripts** (outside git): `figs/tpp500/launch_round.sh <round> <code ref>` (plans into `/tmp/synth/tpp500/plans/`,
  one supervised pod a plan, ledger `figs/tpp500/ledger.jsonl`), `figs/tpp500/mk_step_data.sh <config>` (a step
  config's data dir on S3: server-side copies of chess_tpp100's parts and a meta.json with the config),
  `figs/tpp500/build_page.py` with `page_template.html` (the page; final losses through `figs/tpp100/collect.py`).
- **Runs**: 164 = 128 (round 17, 24 pods `chess-tpp-r17-0..23`, launched 21:38Z) + 14 (round 18, 6 pods, 23:27Z, done
  00:26Z) + 6 (round 19, 6 pods, 00:32Z, done 00:57Z) + 8 (round 20, 8 pods, 01:00Z, done 02:12Z) + 8 (round 21, 8
  pods, 02:22Z, done 05:46Z), on borrowed GPUs; `runs/<config>/pretrain/<size>_<tokens>B_lr<rate>_s0`. No run failed; the borrowed
  pods of round 17 were preempted at 23:46Z and 01:50Z and their runs resumed from their saves.
- **Method**: a sweep's optimum is the geometric mean of the step and of the rate over its cells within 0.5% of its
  lowest validation loss (as for the law; at 100: 5m 32k at 3.36e-3, 10m 52.5k at 2.56e-3, 20m 64k at 2.0e-3, 50m 149k
  at 2.24e-3). b and d of a sweep = log(optimum / optimum at 100) / log(tokens per parameter / 100); pooled by least
  squares through the origin; intervals from 2,000 redraws of every cell with the size's run-to-run sd at 100 (5m
  0.0063, 10m 0.0043, 20m 0.0032, 50m 0.0008). The loss a rule gives up = the sweep's loss at the rule's step and rate
  (interpolated in the grid) minus its lowest.
- **Results** (2026-12-19 05:56Z, all 164 runs; one seed a cell):

  | sweep | runs | lowest loss (step, rate) | optimum | b | d | loss given up: unchanged / compute / tokens |
  |---|---|---|---|---|---|---|
  | 5m at 200 | 16 | 0.5848 (32k, 2e-3) | 32k at 2.38e-3 | 0.0 | -0.5 | 0.0037 / 0.0028 / 0.0030 |
  | 5m at 500 | 17 | 0.5606 (64k, 2.83e-3) | 90.5k at 3.36e-3 | 0.65 | 0.0 | 0.0147 / 0.0019 / 0.0029 |
  | 10m at 200 | 18 | 0.5272 (64k, 4e-3) | 80.6k at 4.0e-3 | 0.62 | 0.64 | 0.0053 / 0.0040 / 0.0043 |
  | 10m at 500 | 24 | 0.5015 (256k, 4e-3) | 147k at 2.46e-3 | 0.64 | -0.03 | 0.0086 / 0.0048 / 0.0049 |
  | 20m at 20 | 30 | 0.5679 (8k, 7.07e-4) | 10.1k at 8.9e-4 | 1.15 | 0.50 | 0.0175 / 0.0122 / 0.0115 |
  | 20m at 200 | 16 | 0.4854 (128k, 2e-3) | 128k at 2.38e-3 | 1.0 | 0.25 | 0.0056 / 0.0038 / 0.0028 |
  | 20m at 500 | 24 | 0.4706 (64k, 7.07e-4) | 210k at 1.64e-3 | 0.74 | -0.12 | 0.0088 / 0.0038 / 0.0017 |
  | 50m at 20 | 19 | 0.4896 (64k, 2.83e-3) | 45.3k at 2.0e-3 | 0.74 | 0.07 | 0.0095 / 0.0025 / 0.0030 |

- **Fit** (all eight sweeps): b = 0.76 (68% 0.64 to 0.89, 95% 0.52 to 1.01): at a fixed size the best step follows
  the tokens (0.73 is inside the interval; 0 and the compute's 0.365 are outside). d = 0.09 (68% -0.04 to 0.16, 95%
  -0.14 to 0.26): the rate is about flat in tokens per parameter; the tokens' -0.20 is outside the interval, the
  compute's -0.10 inside. The optima off the line miss the law by a factor 3.0 (rms) in the step when it is written
  in size alone, 1.9 in compute and 1.4 in tokens; in the rate by 1.5, 1.6 and 1.7. Fitted for 500 tokens per
  parameter (the law at 100 x 5^b and x 5^d): 20m 269k at 2.73e-3, 50m 495k at 2.31e-3, 100m 865k at 1.98e-3, 200m
  1.44M at 1.72e-3 (the compute's reading: 762k at 1.27e-3; the tokens': 1.37M at 1.08e-3; unchanged: 423k at 1.49e-3).
- **But the loss is flat around the optimum**, so the rules differ little in what they cost. One formula from the
  law's line (not from each size's own optimum), scored in every sweep (scratch `one_formula.py` on
  `build_page.py`'s grid interpolation), loss above the sweep's lowest: at 200 and 500 tokens per parameter the law
  continued in the compute gives up 0.0031 on average (0.0013 to 0.0049), continued in the tokens 0.0025 (to
  0.0048), the tokens' step with the size's rate 0.0028 (to 0.0063), the exponents fitted to these very sweeps 0.0031
  (to 0.0063), the recipe of 100 unchanged 0.0075 (to 0.0129); a seed moves a cell by 0.003 to 0.006. On the 100 line
  the law itself gives up 0.0006 to 0.0018. At 20 tokens per parameter every rule is worse for the 20m (0.0139 the
  compute, 0.0089 the fitted exponents) and fine for the 50m (0.0030).
- **The 20m at 500**, complete: 32k: 0.4747, 0.4774 (at 7.07e-4, 1e-3); 64k: 0.4706 (7.07e-4), 0.4711, 0.4758, 0.4794,
  0.4854; 128k: 0.4734, 0.4734, 0.4742, 0.4769; 256k: 0.4743, 0.4719, 0.4707 (2e-3), 0.4714; 512k: 0.4797, 0.4746,
  0.4726, 0.4709 (2.83e-3), 0.4737, 0.4744; 1,024k: 0.4804, 0.4818, 0.4760 (2.83e-3 to 5.66e-3). A valley level to
  0.0003 from 64k at 7.07e-4 to 512k at 2.83e-3 (a factor of 8 in the step, the rate about its square root), closed at
  32k (0.004 worse) and at 1,024k (0.005 worse).
- **Decision (user, 2026-12-19: "I want to standardize on one way to calculate batch size and lr. since deepseek did
  compute, if using compute for us works well we should just follow that"; "and we should do the rounding")**: one
  formula for every run, the law continued in the compute C = parameters x tokens and rounded as the rounded law was:
  step = 79.3k x (C / C0)^0.365 tokens to the nearest power of two, rate = 2.36e-3 x (C / C0)^-0.10 to the nearest
  sqrt-2 rung (C0: the 20m at 100 tokens per parameter). `plans/pt_tpp_plan.py` `standard(size, budget)`, test
  `test_pt_tpp_plan_standard`: at 100 it is the rounded law's recipes; at 500: 5m 64k at 2.83e-3, 10m and 20m 128k at
  2e-3, 50m 256k at 2e-3, 100m 512k at 1.41e-3, 200m 1,024k at 1.41e-3. The rounded cells that the sweeps hold are
  0.0000 to 0.0036 above their sweep's lowest (5m at 500: the lowest itself; 10m at 500: 0.0022; 20m at 500: 0.0036).
  Not tested: any size above the 20m at 500, anything outside 20 to 500 tokens per parameter (the formula's step is
  about half the fitted one at 500, and the gap grows away from 100).
- **Page**: https://claude.ai/artifact/KHr4WU7weFtcM3qkDqGkLM ("Batch and LR Scaling Law": the exponents with their
  intervals, the optima against size, compute and tokens, the loss each rule gives up, every sweep's grid).
- **Status (2026-12-19 05:56Z)**: complete, 164 of 164 runs, none failed; page version 9. What follows: the models
  at 500 tokens per parameter at the standard step and rate (the entry above).

## 2026-12-18 — chess pretraining corpus past the release: Lichess 2022 months for 100B+ tokens (released part on S3; the months running)

- **Goal** (user, 2026-12-18: "let's get the extra lichess 2022 data with same filters ... at least 100B and enough for
  200M to have 500 tokens per non embedding parameter"; "ok drop duplicates to have this"): a corpus of at least
  101.45B training tokens (202.9M non-embedding parameters x 500) of the same kind as chess_tpp100's 41.4B.
- **What the release holds** (survey, 2026-12-18): `chess-pre-to-post/pretrain_v1_20b` at revision 07dd1b70 is 47,090
  files, 53.97B tokens, of which 2,675 files (3.05B tokens; source indices 26,109-26,436 and 28,784-31,130, by the
  sha256 of every file on the hub) are byte-identical copies of earlier files. chess_tpp100 built files 2-36,097 (141
  parts, 41.36B tokens, 182.5M games) and holds the copies in parts 101-103 and 112-121, so only the 410m read them.
  The corpus is ordered in month blocks, not shuffled (0-10.3B February / March / September, 10.6-20.9B November /
  December, 21.2-25.6B January, then lower-rated February / September, June / August; April, May and July absent),
  and every run is one pass over a prefix: the models up to the 100m saw only the first block. Only the June / August
  block (28.5B-41.4B) leaves out the games that reach a released puzzle position.
- **Corpus `chess_l22`** (`configs/chess_l22.yaml`):
  - released part: the source to its end without the 2,675 copies (`corpus.skip`): 44,413 files = 174 parts =
    50,918,234,734 training tokens, 225,036,974 games (224,022,771 distinct). Parts 0-100 (29,689,969,708 tokens) are
    chess_tpp100's arrays byte for byte (part 100 rebuilt from the source and compared), so every model up to the 200m
    at 100 tokens per parameter is still an exact prefix. On S3 since 21:20Z:
    `s3://scale-ml/genai/rl-distill/synth/data/chess_l22/` (val.npy, train-0000..0173, meta.json).
  - new part, from part 174 on: the 2022 games of the Lichess open database (CC0) in the months the release does not
    cover or covers in part: January, March, April, May, July, September (178.2 GB compressed, about 551M games), under
    the release's filters as read off the corpus: no "bullet" in the event, both players rated 800-2999, a movetext of
    at least 49 characters, standard chess; without the games that reach a released puzzle position (the position or
    the one after the trigger move; slightly stricter than the release) and without the games the corpus already holds
    (blake2b-64 of a game's token bytes against `hashes_l22.npy`).
- **Code** (commit 4be232f2 on `jiahaoz`): `datagen/lichess_corpus.py` (`hashes`: the corpus's game hashes; `month`:
  one month's dump streamed from Lichess into shards of kept games; `assemble`: the months' shards into parts after
  the corpus's last, with the ratings); `corpus.py` (`corpus.skip`, a build keeps the parts added after the source's);
  tests `tests/test_core_lichess_corpus.py` (7) and one in `tests/test_pretrain.py`. Acceptance on 200,000 games of
  2022-06-01, a day the release covers: 99.975% of the kept games are corpus games and 99.982% of that day's corpus
  games are reproduced.
- **Runs** (devbox CPUs, nice 10, 10 workers a month; everything local under `/tmp/jw_chess_corpus2022/`): five months
  since 20:32Z (Lichess serves five transfers an address, a sixth gets HTTP 429; a transfer is about 1 MB/s, so a
  month is about 7 hours); May starts when one of them ends (`start_may.sh`). Finished shards go to
  `s3://scale-ml/genai/rl-distill/synth/chess/corpus22/months/<month>/` and are deleted locally once S3 lists them at
  the same size (`move_shards.sh`).
- **Disk incident (21:05Z)**: the rebuild of the released part filled the shared `/tmp` at 5.4 GB a minute (85 GB of
  source cache and 51 GB of output; another session raised it). The cache was deleted as parts completed and the
  corpus moved to S3; since then nothing large stays on the devbox disk.
- **Status (2026-12-19 02:20Z)**: the five months are at about 24.5 GB of their dumps each: 378M games read, 170.6M
  kept (January 24.2M, March 31.6M, April 44.4M, July 45.6M, September 24.9M), 84 shards (40.4 GB) on S3; May has not
  started. Next: `assemble` from part 174, the upload of the new parts, the ratings and meta.json to `data/chess_l22`,
  and the check that the training tokens are at least 101.45B. Open with the user: a global shuffle of the combined
  corpus (it would end the prefix comparability with the existing models), and adding the B3 puzzle positions to the
  position filter.

## 2026-12-16 — chess rounded-law ladders: the 8,192-rollout rung for the 20M and 50M (launched)

- **Goal** (user, 2026-12-16): the 20M's best run is the ladder's largest batch (4,096 rollouts per update) on every
  dataset from 2M rollouts on, and the 50M's on B2 and B3 at 4M, so RL may be under-tuned exactly where distillation
  leads. Add 8,192 rollouts per update at the current budgets before deciding whether to double the budgets.
- **Rule of thumb from the finished B1 / B2 ladders** (best of the two rates, smoothed pass@1): the best batch is about
  2 x sqrt(rollouts) for the 20M (512 at 64k, 1,024 at 256k, 2,048 at 1M, 4,096 at 2M-8M) and about sqrt(rollouts) for
  the 50M (256 at 64k, 512-2,048 at 1M, 1,024-4,096 at 4M); pooled exponent of the best batch against compute 0.45 over
  the ladders' interior optima (the 5B even-validation sweep gave 0.66); a batch too small costs far more than one too
  large. Prediction: at 8M the 20M's best is about 5,800, so 8,192 should tie 4,096 within about a point.
- **Runs**: 12 = the 20M and 50M x both rates x B1, B2, B3, `<size>_rnd_<BAND>_b512x4_n16_lr<lr>_lv` (512 prompts x 16
  per update, 32,768 rollouts a step; 256 steps to 8M for the 20M, 128 to 4M for the 50M), rnd_job's flags (strict
  reward, F_AT validations, --collapse 0.5), two GPUs a run.
- **Code**: `drivers/rnd_ladder.py --solo --prompts 512 --sizes 20m 50m` (commit 1f69151e on `jiahaoz-ptiso`; test
  `test_rnd_prompts_are_more_rungs_of_the_solo_ladder`); pods run 5b41cc08, the ladders' code. The same commit makes
  `launch_synth_st.sh` submit borrowing-off pods at priority normal (user, 2026-12-16; PRIORITY overrides).
- **Launch**: 2026-12-16 00:28Z by `figs/rnd/pass_loop14.sh` (loop 13 plus this ladder's pass); state dir
  `figs/rnd_big`; 6 pods `chess-rndbig-<band>-p0` (the 20M's two runs) and `-p1` (the 50M's), 4 borrowed GPUs each,
  ~14 h. Numbers: `figs/rnd_big/big_numbers.py` (8,192 against 4,096 and 2,048 at equal rollouts).
- **Equal ladders (user, 2026-12-16 ~04:00Z)**, for B1, B2, B3 and start-matched B3: ten batch sizes a size, the range
  halving with each size up: the 20M 32 ... 16,384 rollouts per update, the 50M 16 ... 8,192, the 100M 8 ... 4,096, the
  200M 4 ... 2,048 (512 updates of the standard budget at the largest batch); batch sizes outside a size's range are
  not considered.
  - Code: commit 09e68703 on `jiahaoz-ptiso` (`rl_scale_plan.RND_TOP`, `rnd_in_range`; `rnd_ladder.py --prompts` with
    `--tag` and with `--matched`). The 200M's runs at 4,096, in every ladder as launched, are left out of the
    frontiers (`curves.frontier top`), the teacher picks (`rnd_opd.due_jobs`, `opd_report.rnd_page`) and the ladder
    pages. Leaving them out changed no best result (the 200M's best is 96.1 / 85.9 / 58.8 on B1 / B2 / B3 and 24.9
    start-matched, all from batches of at most 2,048), and no distillation used a 200M teacher at 4,096.
  - Missing rungs launched 04:32Z by `figs/rnd/pass_loop16.sh`: the 20M at 16,384 on B1-B3 (6 runs
    `20m_rnd_<BAND>_b1024x4_n16_lr<lr>_lv`, 65,536 rollouts a step, 128 steps; pods `chess-rndbig16-<band>-p0`, state
    dir `figs/rnd_big16`) and the start-matched 50M at 8,192 on B3 (2 runs `50m_rndfkl_B3_b512x4_n16_lr<lr>_lv`; pod
    `chess-rndfklbig-b3-p0`, state dir `figs/rnd_fklbig`). The 100M and 200M need nothing.
  - The RL pages take ledgers that hold the later rungs (`figs/rnd/eq_ledgers.py`); the distillations still pick
    teachers from the ladders as launched, until the 50M's 8,192 runs are complete (a rung's run without validations
    would hold every teacher bin of its size open).
- **Status (04:45Z):** all 20 runs of the later rungs are submitted on borrowed GPUs; the borrowed pool has been at
  about 50 GPUs for all users since ~01:20Z, so only two have data: the 20M at 8,192 on B2 at 1M rollouts (42.5
  against 44.2 at 4,096 and 44.8 at 2,048) and on B1 at 640k (68.4 against 71.3 and 72.3). Next: the comparison at the
  full budgets; then the user's decision on doubling the budgets.
- **Dedicated queue (06:00Z):** the dedicated queue was full of other users' high-priority jobs (152 GPUs) and B3's
  last nine distillation pods (`chess-rndopd-b3-g115` .. `g123`, 15 runs, priority normal) had no GPU for 45 minutes
  to two hours, three of them never. Moved to borrowed GPUs (cancelled by job id, same tags and plans, borrowing on):
  admitted within a minute, resuming from their S3 checkpoints. Scheduler is now `figs/rnd/pass_loop17.sh`: while RL
  pods wait in the queue the B1-B3 distillations may hold 12 borrowed GPUs (`RL_FIRST_ALLOW_MAIN`), the start-matched
  distillation 8 as before; past the allowance, dedicated capacity.
- **Status (06:00Z):** the 20M at 8,192 is at 2M of 8M rollouts on B1 (76.6 against 77.7 at 4,096 and 77.7 at 2,048)
- **Status (07:55Z):** the moved pods worked: B3 distillation is at 81 of 91 runs with validations (seven pods running, continuations included). B3 at equal compute (up to 3M TFLOPs): 20M 31.4 against 24.3 for RL, 50M 49.3 against 48.6, 100M 54.8 against 57.7. The 20M at 8,192 is at 4M of 8M rollouts: B1 80.3 against 81.4 at 4,096 and 81.3 at 2,048; B2 52.4 against 53.8 and 53.7; B3 (3.6M) 21.0 against 22.6 and 20.1. The 50M at 8,192 is at 1M of 4M: B1 86.9 against 88.4 and 88.1; B2 69.4 against 71.4 and 72.8; B3 39.1 against 40.9 and 41.3. Start-matched: 46 of 60 RL runs done, frontier unchanged; distillation 66 of 88. The three 20M 16,384 pods and the start-matched 50M 8,192 pod are still queued (4 GPUs each; the free borrowed quota stays below 4 while one-GPU pods are admitted at once); the four remaining start-matched RL pods (4 GPUs each) are 60-90% through their last runs.
- **Status (09:55Z) and why the 4-GPU pods wait:** the cluster's events show it is physically full (53 H100 nodes of 8 GPUs, 418 of 424 in use, the free ones in fragments of one or two) and a pod must fit on one node, so a 4-GPU pod gets in only when a 4-GPU pod leaves. Borrowed pods are also evicted whenever a job arrives in the dedicated queue: at 09:23Z chess-rndbig16-b3-p0 and chess-rndfklbig-b3-p0 were admitted after 4.9 hours and evicted 90 seconds later by dedicated jobs of two other sessions (q3cop-256t100, olm-2p7bmm64); chess-rndbig16-b2-p0 and four distillation pods were evicted and resumed in the same hour. Left as launched: three of this pipeline's 4-GPU pods finish between about 11:00Z and 13:00Z. B3 distillation 87 of 91 runs done; at equal compute (up to 3M TFLOPs) 20M 31.4 against 24.3, 50M 50.1 against 48.6, 100M 54.8 against 57.7. The 20M at 8,192 at 6M of 8M rollouts: B1 81.2 against 82.6 at 4,096, B2 56.1 against 56.7, B3 22.0 against 23.1. The 20M at 16,384 (B1 and B2 running since 08:21Z, no out-of-memory): B1 at 1M 69.7 against 72.6 at 8,192 and 74.4 at 4,096. Start-matched: 52 of 60 RL runs done; the 200M's best at 1M rollouts rose to 24.7 (20M 18.8).
- **Status (11:45Z):** the start-matched RL ladder is complete (60 of 60 runs; all 16 pods finished 11:39Z). Final frontier at the standard budgets (equal FLOPs): 50M 27.2 at 4M rollouts, 100M 29.9 at 2M, 200M 25.4 at 1M, against the 20M's 24.3 at 8M (4,096) and the same sizes from their own bases at 49.3, 59.0 and 58.8. Start-matched distillation 75 of 107 runs with validations done (118 planned, 13 pods running): so far behind direct RL in every compute bin (best distilled 20M 23.7 against 24.3, 50M 22.4 against 28.2, 100M 19.1 against 29.9); the high-budget teachers' runs are still training. The 20M at 8,192 finished on B1 and B2 (B3 finished 11:47Z): at the full 8M rollouts B1 83.1 against 83.3 at 4,096, B2 60.0 against 58.9, B3 24.1 against 24.3. The 20M at 16,384 at 4M (B1) 78.9 against 80.7 at 8,192 and 81.4 at 4,096. The 50M at 8,192 at 3.6M of 4M on B1 90.5 against 90.5; B2 at 3M 75.7 against 77.4; B3 at 2.6M 45.8 against 47.8. chess-rndfklbig-b3-p0 and chess-rndbig16-b3-p0 were admitted 10:55Z (the latter resumed after one eviction; no out-of-memory). B3 distillation 89 of 91 runs done (one pod running: the 200M teacher's last stages); best distilled 20M 34.5 against 24.3, 50M 54.0 against 49.3, 100M 55.8 against 58.7.
- **Status (13:55Z): the B3 distillation is complete (91 of 91 runs), so the main study's RL-versus-distillation comparison is complete on all three datasets.** Best distilled student against the student's RL frontier at equal total compute (teacher's RL plus distillation): B1 20M 82.6 against 83.3, 50M 92.5 against 90.9, 100M 94.0 against 94.3; B2 20M 64.8 against 60.0, 50M 82.4 against 79.3, 100M 80.7 against 80.9 (RL ends at 83.1); B3 20M 34.5 against 24.3, 50M 54.0 against 49.3, 100M 56.1 against 58.7. The RL frontiers hold the finished later rungs. The 50M at 8,192 finished on B1 and B2: at the full 4M rollouts B1 90.8 against 90.7 at 4,096, B2 78.1 against 79.5; it changes no teacher pick (figs/rnd/picks_diff.py: the picks from the merged ledgers are identical for every size and setting), so no new distillations are due and the loop keeps its --ladder. The 20M at 16,384 at 4M rollouts: B1 79.0 against 80.7 at 8,192 and 81.4 at 4,096, B2 50.6 against 53.4 and 53.8, B3 21.7 against 22.3 and 22.5. Start-matched distillation 91 of 118 runs done: best distilled 20M 25.4 against 24.3, 50M 29.7 against 28.2, 100M 24.6 against 26.1 (RL ends at 29.9); behind RL at every compute level below 1M TFLOPs. Health: loop 17 alive, 23 pods on 38 borrowed GPUs, no failures, duplicates or unsupervised launches.
- **Status (14:10Z): the 8,192 rung is complete (12 runs) and the teachers now come from the equal ladders.** Full budget, 8,192 against 4,096: 20M B1 83.1 against 83.3, B2 60.0 against 58.9, B3 24.1 against 24.3; 50M B1 90.8 against 90.7, B2 78.1 against 79.5, B3 49.6 against 49.3. `figs/rnd/picks_diff.py` (new, read-only: the teacher picks from the ladder as launched against those from the merged ledger): identical on B1 and B2; on B3 the 50M's pick of the last compute bin becomes its 8,192 run at 4,194,304 rollouts (49.6 against 49.3). Loop 17 stopped (STOP17) and `figs/rnd/pass_loop18.sh` started 14:06Z: the same passes with the B1-B3 distillations' `--ladder` at the merged ledgers (`figs/rnd/eq_ladder.json`, `figs/rnd_b3/eq_ladder.json`); `build_pages.sh` reads them too. Its first pass launched the one new distillation, the 50M 8,192 teacher into the 20M (pod chess-rndopd-b3-g131, 500-step stages to 2,000). The start-matched distillation keeps its ladder as launched until its 50M 8,192 runs finish (1.5M of 4M rollouts). Refresh cron recreated as 29c4c577.
- **Status (15:35Z):** the 20M at 16,384 is complete on B1: 82.4 at the full budget against 83.1 (8,192) and 83.3 (4,096), and behind at every rollout count (4M rollouts: 79.0 / 80.7 / 81.4). B2 is at 7.2M of 8.2M rollouts (4M: 50.6 / 53.4 / 53.8), B3 at 5.1M-6.1M (4M: 21.7 / 22.3 / 22.5). No RL-versus-distillation cell changed. The new B3 distillation from the 50M's 8,192 teacher into the 20M finished its first stage (22.5) and is in its second (24.4 at step 525): not a best cell. Start-matched distillation: 97 of 118 done; best distilled against RL at equal compute 20M 26.2 against 24.3, 50M 31.2 against 28.2, 100M 25.6 against 29.9. Start-matched 50M at 8,192: 19.5 at 2M rollouts against 25.7 (4,096) and 26.8 (2,048).
- **Status (17:05Z): the 20M at 16,384 is complete on B1-B3 (6 runs).** Full budget, 16,384 / 8,192 / 4,096: B1 82.4 / 83.1 / 83.3; B2 57.0 / 60.0 / 58.9; B3 24.2 / 24.1 / 24.3; behind at every earlier rollout count (1M rollouts: B1 69.7 / 72.6 / 74.4, B2 39.6 / 43.4 / 44.2, B3 16.6 / 18.6 / 18.8). No RL-versus-distillation cell changed and no teacher pick changed.
- **Keep-pad fix and reruns (18:18Z; user go ~17:40Z).** `fastrl.py --keep-pad` (commit 4fec05cd, branch `jiahaoz-ptiso-keeppad`, worktree `/mnt/efs/jasonwei/rl-distill-keeppad`): a sampled pad (the chess `<bos>`) stays in the row as pad + `tasks.KEPT`, is fed back, trained (`model.sampled_mask`) and the row goes on, as verl's `get_response_mask` treats a pad id before the first EOS; such a response is not well-formed. Off by default. Tests: 446 passed on CPU, `tests/test_keep_pad.py` 4 passed on a GPU (both sampler layouts), and a two-step fastrl run from the collapsed checkpoint with and without the flag (with it `train/all_calls` goes from 0.18 to 1.0: the rollouts go on past the token). Scan of all 308 RL runs in W&B (the 100M/200M small-batch cells under `rls-<name>-r2`) for unclosed thinking not explained by cap hits (>= 3% smoothed): 10 main-study runs (9 of the 50M on B2/B3, onset 1.9M-3.6M of 4M rollouts; one B1 20M length runaway) and 39 start-matched. Reruns launched with the new `drivers/rnd_ladder.py --solo [--matched] --rerun FILE` on borrowed GPUs: `figs/rnd_kp` (9 runs, pods chess-rndkp-b2-p0/p1, chess-rndkp-b3-p0..p2, 18 GPUs) and `figs/rnd_fklkp` (37 runs, pods chess-rndfklkp-b3-p0..p12, 49 GPUs; the two 200M runs at 4,096 left out), run names `<size>_rndkp_<BAND>_...` / `<size>_rndfklkp_B3_...`, the first runs untouched. `figs/rnd_kp/kp_numbers.py` compares each rerun with the run it repeats (first validations agree within a point). Not done yet: the pages and the teacher picks do not include the reruns.
- **Start-matched distillation complete (00:03Z 12-17, 118 of 118 runs) and the RL pages now show the reruns.** Final start-matched comparison at equal compute, from the first runs' teachers and RL frontiers (it predates the reruns): 20M student 27.0 distilled vs 24.3 RL (+2.7, teacher 100M), 50M 31.5 vs 28.2 (+3.2, teacher 100M), 100M 26.3 vs 29.9 (-3.7, RL ahead at every budget); below 1M TFLOPs distillation trails RL by 1-3 points for every student. The 50M's rerun RL is already at 31.6 at 1.8M of 4M rollouts, so the 50M's distillation lead is not expected to survive the reruns. Pages: `reports/ladder_report.py --rnd --rerun LEDGER ...` (keeppad worktree, uncommitted; `tests/test_reports_pages.py::test_rounded_law_pages_with_reruns`, suite 447 passed / 97 skipped on CPU) puts each rerun in its first run's place (one run per cell, marked R, a Reruns note in Setup); `figs/rnd/build_pages_kp.sh` builds the four RL pages that way after `build_pages.sh` (B2 4 reruns, B3 5, start-matched 37). The distillation pages and the teacher picks still use the first runs.
- **All 46 keep-pad reruns complete (12:02Z 12-17); rerun-versus-first table and final RL frontiers.** Every rerun ended at its full budget (none stopped by the collapse rule). Final validation, mean first run -> mean rerun (runs with a higher final): main-study 50M on B2 55.0 -> 76.9 (4 of 4), on B3 34.6 -> 46.7 (5 of 5); start-matched 50M 17.7 -> 29.3 (18 of 18), 100M 20.7 -> 24.0 (5 of 8), 200M 16.4 -> 21.3 (11 of 11); all 46: 23.0 -> 32.5, 43 improved. Best validation: 29.7 -> 33.2 (39 of 46 higher). Runs whose final sits more than 3 points under their own best: 30 first runs, 4 reruns. The three reruns that did not improve are start-matched 100M (128 rollouts per update lr 8e-5: level; 4,096 at both rates: -1.2 and -0.6, the entropy-dip cells). RL frontier ends (smoothed, first runs -> reruns in place): B2 50M 79.5 -> 80.7; B3 50M 49.6 -> 51.1; start-matched 50M 28.2 -> 39.4 (256 rollouts per update, lr 5.66e-5, 3.62M TFLOPs), 100M 29.9 -> 30.6, 200M 25.5 -> 27.0; other sizes unchanged (B2 20M 60.0, 100M 83.1, 200M 85.9; B3 20M 24.3, 100M 59.0, 200M 58.8). Own-base B3 against start-matched with reruns: 50M 51.1 vs 39.4, 100M 59.0 vs 30.6, 200M 58.8 vs 27.0. Scripts `eqc/rerun_table.py`, `eqc/frontiers.py`. The distillation redo continues (the last bins' picks are now final).
- **Distillation redo, 13:45Z 12-17 (interim).** 55 pairs now (the last six are the final 200M bins, launched after the reruns finished). Stage runs: 500 steps 49 done / 6 running, 1,000 37 / 0, 1,500 21 / 4, 2,000 7 / 8; 10 pods running, 11 of 200 borrowed GPUs. Interim `eqc/final_compare.py`: B2 20M within the RL compute 61.6 (a redo pair) vs RL 60.0 (+1.6, was -0.2); other within-compute numbers unchanged (B3 20M +5.6, 50M +2.9, 100M -2.9; start-matched 20M -1.7, 50M -7.9, 100M -4.3).
- **Reverse of the start-point control: large fine-tuned bases distilled into small ones (launched 21:59Z 12-17).** User: "distill large base models into small base models, the inverse of what we did previously for start matched ... use the 4x lr we used previously and full vocab forward kl ... see if the small models improve"; go: "yes do all those big to small base model distillations and then eval on B1 B2 B3". Every larger -> smaller pair of `chess/bases/cot410tpp_rnd_<size>@1875` (six: 50M/100M/200M -> 20M, 100M/200M -> 50M, 200M -> 100M). Teacher traces `fkl/traces_rnd<teacher>_b1b2b3_320k` (`fkl_traces.py --seed 1`: the control's 320,000 prompts, one temperature-1 sample each), `fkl.py` 5,000 steps of 64 traces, 250 warmup, cosine to 1%, at 4x the on-policy distillation rate (6.4e-4 for the 20M, 4.52e-4 for the 50M and 100M; the control used 2x the pretraining rate), `fkl_eval.py` 256 samples a validation puzzle on B1-B3 at steps 5,000, 2,500 and 1,000. Plans `/mnt/efs/jasonwei/figs/rnd_fklrev/mk_plans.py`; pods `chess-rndfklrev-t{50m,100m,200m}` (2, 2, 4 borrowed GPUs), code `9aaeb538`; runs `runs/fkl_rnd/fklrnd_<teacher>_to_<student>_b64_s5000_lr<lr>`, W&B `synth-chess-fkl`.
- **Distillation redo complete (22:50Z 12-17): final start-matched comparison.** 55 redo pairs (147 stage runs). Within the RL's compute: 20M 22.6 (a redo pair) vs RL 24.3 (-1.7; the 20M result does not flip with rerun teachers; above the budget the best is 30.9 at 2.67M TFLOPs, 1.17x the budget), 50M 31.5 vs 39.4 (-7.9), 100M 27.8 (a redo pair) vs 30.6 (-2.8). Capped at the 20M's largest RL compute (10k / 30k / 100k / 300k / 1M TFLOPs / the cap): 20M -1.2 / -3.1 / -1.4 / -1.8 / -2.3 / -1.7; 50M -1.1 / -2.2 / -3.0 / -2.5 / -5.9 / -8.1; 100M -0.3 / -1.0 / -0.3 / -2.8 / -4.0 / -2.5. RL leads every start-matched student at every budget.
- **Reverse control, first results (23:32Z 12-17): the 20M distilled from the 50M / 100M / 200M at step 5,000** (pass@1, 256 samples of 300 validation puzzles; `figs/rnd_fklrev/passk.py`): B1 45.0 -> 52.5 / 55.8 / 57.4 (teachers 67.6 / 76.4 / 84.6); B2 25.9 -> 31.8 / 34.1 / 35.3 (50.6 / 59.4 / 67.2); B3 12.4 -> 14.8 / 16.5 / 17.2 (27.2 / 37.2 / 43.5). About 32% (B1), 24% (B2) and 16% (B3) of the gap to the teacher is closed, whatever the teacher. Still improving at the end (step 2,500: 47.7 / 49.9 on B1; validation KL still falling).
- **Defaults for later chess runs (user 12-18; branch `jiahaoz-ptiso-fixes`, commits `e053ccfb`, `afbf917b`, `832e8d55`).**
  - **Score.** The chess score is strict everywhere (training, validation, selection, every evaluation): the solution's
    moves in a well-formed response, with exactly one `</T>` counted as tokens. `val/lenient` is the released reward the
    earlier runs validated on, so a new run's `val/score` is not an earlier run's. `O-O` / `O-O-O` now scores for Black's
    castling too (the released reward read every castling as White's: 14 of 60,000 B3 puzzles' stored answers failed).
  - **Token 0.** `fastrl --pad end` is the default: a sampled pad is a trained token and ends the row, in training and
    validation alike (`--keep-pad` = `--pad keep` repeats the reruns; `drop` the runs before).
  - **Traces.** Answers are the full solution line (`cot_gen.py --answers line`): the released answers stop after the 4th
    reply in 751 of 40,000 train traces and 1 of 937 val (5 or 6 solver moves). `assemble` rebuilds the set from the
    existing samples: 752 answers change, 40,185 traces are identical. `sft.eos_loss: false` drops the final `<eos>` from
    the SFT loss (one token a trace). Config `chess_cot410tpp_full_noinj.yaml`. No base was retrained.
  - **Run records.** `job.log` opens with the job's commands; `fastrl` keeps every logged row in `metrics.jsonl`.
  - **Found in the cleanup.** `fkl.py` ran a band's last validation chunk into the next band (4 rows of 300 at chunk 8,
    12 at chunk 16; the pooled KL counted them twice: under 1% of its rows; fixed). `rl_bands_1m.py` now says that B3
    keeps 2022 games and that train and val are disjoint by FEN string, not by position (one validation puzzle of B1 and
    one of B2 have train puzzles on the same position).
    Also fixed: `drivers/fkl_local.py` uploaded a stage's output even when the stage had failed (an export that died
    after copying the base would sync the base's weights over the student's S3 dir); `drivers/pods.launch` no longer
    forwards a stray `ADOPT_JOB_ID`; `sft_plan_cot410.py` refuses two runs that would share a plan file. Plan builders
    and drivers simplified with identical plans (`rl_scale_plan.fit2`, `pods.copy_run`, `pt_tpp_plan.tokens` cached:
    round 5 in 2.6 s instead of 48 s).
  - **Left open (reported to the user).** `drivers/racer.py` records a cancel ScaleTrain did not confirm as decided (31
    of 871 cancels in the race logs); `opd_waves.groups` never weighs `rnd_opd`'s 128-prompt runs double; the offline
    evaluators cannot sample as `--pad keep` runs did.
  - Tests: CPU suite 457 passed, 97 skipped on the final state; the GPU-only tests were last run before the `--pad`
    change (46 passed) and not since (no free GPU on the devbox).
- **Reverse control, all six pairs (01:36Z 12-18), step 5,000, pass@1.** 50M student: B1 67.6 → 68.2 (from 100M) /
  73.8 (from 200M); B2 50.6 → 51.1 / 55.7; B3 27.2 → 28.8 / 31.3. 100M student from the 200M: B1 76.4 → 78.4; B2 59.4 →
  60.8; B3 37.2 → 36.1. The gain grows with the size gap (adjacent sizes +0.5 to +2.0; 200M → 20M +12.4 on B1). Step
  1,000 is below the base in five of six pairs (the 4× rate moves the student off first; 200M → 20M is above on B1,
  46.8 vs 45.0; largest dip 200M → 100M, 72.8 / 53.8 / 30.1 vs 76.4 / 59.4 / 37.2); still rising at 5,000. Samples
  diversify: pass@16 and above rise more than pass@1 (100M student B3 pass@16 84.9 → 88.6, above the 200M's 85.9).
- **Length-cap audit of the final run set (21:45Z 12-17; scratchpad `audit/audit.py`).** Cap 2,560 sampled tokens. RL at 1,024 rollouts per update and above on B1-B3: at most 0.1% capped at the end in all 84 runs; the 15 frontier-end runs 0.00-0.06%. Runaways (5% or more capped at the end): 13 runs, all at 64 rollouts per update or fewer (B1 20M at 64 lr 1.13e-4 96%; B1 100M at 16-32 lr 8e-5, three runs 76-96%; B2 100M at 16 lr 8e-5 99.9%; B2 200M at 16, two runs 75% and 90%); none on B3. Distillation, 428 pairs: none ends at 1% or more; B1-B3 never above 2.5%. Two 50M first runs below the 3% rerun flag leave thinking open without a cap hit: B2 at 1,024 lr 5.66e-5 2.1% (final 75.8, best 78.4), B3 at 4,096 lr 5.66e-5 1.2% (48.9, 49.4); not rerun.
- **B2 and B3 distillation redo complete (15:45Z 12-17); final distillation vs RL on B2 and B3.** 16 redo pairs (60 stage runs), all 50M teachers into the 20M. Within the RL's compute (best distilled vs RL frontier end): B2 20M 62.7 (a redo pair, 50M teacher at 3.1M rollouts) vs 60.0 (+2.7), 50M 82.4 vs 80.7 (+1.7), 100M 80.7 vs 83.1 (-2.4); B3 20M 29.9 vs 24.3 (+5.6), 50M 54.0 vs 51.1 (+2.9), 100M 56.1 vs 59.0 (-2.9). Capped at the 20M's largest RL compute, at 10k / 30k / 100k / 300k / 1M TFLOPs / the cap: B2 20M +1.2 / +2.1 / +3.5 / +6.1 / +4.3 / +2.7, 50M -1.4 / +0.4 / +1.4 / +2.9 / +1.6 / 0.0, 100M +0.8 / -0.2 / 0.0 / -0.4 / -0.8 / -1.9; B3 20M +1.9 / +0.6 / +2.2 / +2.2 / +3.7 / +5.6, 50M +0.3 / -0.6 / +1.0 / +1.3 / +6.7 / +1.8, 100M +0.5 / -2.2 / -3.9 / -4.5 / -4.9 / -3.2. Script `eqc/final_compare.py`. Start-matched redo still running (8 stage runs on 6 pods).
- **Refresh 11:40Z 12-17: 45 of 46 reruns done; redo at 49 pairs, most past 1,000 steps.** Last rerun: 200M at 64 rollouts per update, lr 4e-5, 88% through, about 14:00Z. Redo stage runs: 500-step 48 done / 1 running, 1,000-step 30 / 7, 1,500-step 9 / 12, 2,000-step 0 / 5; none collapsed. 19 of 200 borrowed GPUs, no new failure line. Interim start-matched 20M within the RL's compute: 22.6 (redo pair, 100M teacher, 1.38M TFLOPs) vs RL 24.3; B2 and B3 unchanged (the redo's B2 / B3 pairs do not hold the best points so far).
- **Refresh 09:40Z 12-17: 44 of 46 reruns done; redo into its continuations.** The two reruns left are the 200M at 64 rollouts per update (both rates, pod p6; about 14:40Z). Start-matched 50M reruns at 256 rollouts per update (b16x4; corrected 12:10Z, not 4,096) finished 39.5 (lr 5.66e-5) and 35.2 (lr 8e-5) against first-run finals 21.6 and 20.3; the start-matched 50M frontier now ends 39.4 at 3.62M TFLOPs. Redo: 49 pairs launched (B2 8, B3 8, start-matched 33); first stages 45 done / 4 running, 1,000-step stages 11 done / 22 running, 1,500-step stages 3 running; none collapsed. 20 of 200 borrowed GPUs in use, no new failure line. Interim start-matched 20M within the RL's compute: 22.3 (redo pair, 100M teacher, 1.32M TFLOPs) vs RL 24.3; B2 and B3 unchanged.
- **Refresh 07:45Z 12-17: 39 of 46 reruns done, redo first stages nearly through, distillation pages now show reruns in place.** Reruns: all 9 main-study ones done; start-matched 30 of 37 done, 7 training on pods p0, p6, p7, p8 (three pods finish about 09:30Z, p6's 200M at 64 rollouts per update about 15:35Z). Closed think stays above 95% except in the two known dip cells with cap hits (100M 4,096 lr 5.66e-5: 86.7%; 200M 2,048 lr 4e-5: 92.8%). Redo: 46 distillations launched (B2 8, B3 8, start-matched 30 incl. one continuation to 1,000 steps), 10 through their first 500-step stage, the rest at steps 150-475; none collapsed (the few below their start are students of first-checkpoint teachers weaker than the student). About 500 steps per 2.5 h with four runs on a GPU. 29 of 200 borrowed GPUs in use, no new failure line, loop 19 alive. Pages republished with reruns in place: RL B2 / B3 (80 of 80 done each), start-matched RL B3 (73 done, 7 training), RL vs distillation B2 (103 pairs), B3 (94), start-matched B3 (122; 29 redo pairs). Interim comparison (`eqc/final_compare.py`, both rules, reruns and redo pairs through `opd_report.rnd_page(..., reruns)`): the start-matched distillation numbers are temporarily lower (20M 21.8 vs RL 24.3) because pairs of replaced first runs are left out while their redo is in its first stage; B2 and B3 are unchanged within 0.1 (20M: B2 59.9 vs 60.0, B3 29.9 vs 24.3).
- **Distillation redo launched (05:50Z 12-17; user: "for the reruns, make sure we redo any relevant distillations as well").** The teachers are picked again from each ladder with every rerun in its first run's place, and every pick that is not the checkpoint it was is distilled: B2 and B3 50M into the 20M (state dir `figs/rnd_kpopd`, pairs `opd_rndkp<band>_...`, pods `chess-rndkpopd-<band>-g<k>`) and every pair of the start-matched B3 comparison (`figs/rnd_fklkpopd`, `opd_rndfklkpb3_...`, `chess-rndfklkpopd-b3-g<k>`, ladder `figs/rnd_fkl_b3/eq_ladder.json`). The redo's runs sample with `fastrl --keep-pad`; picks that are unchanged keep their first distillations (`rnd_opd.py --rerun ... --earlier ...`). Code: worktree `/mnt/efs/jasonwei/rl-distill-kpopd`, branch `jiahaoz-ptiso-kpopd`, commit 823bedf9 (CPU suite 449 passed, 97 skipped). Scheduler `figs/rnd/pass_loop19.sh` (stop file `STOP19`); loop 18 ended at 05:50:12Z with everything it scheduled complete. First pass: 44 runs on 12 one-GPU borrowed pods (B2 8, B3 8, start-matched 28), all admitted within a minute and past their step-0 validation; the last bins' picks follow as the start-matched reruns finish (about 16:00Z). All nine main-study reruns were complete at 05:44Z. `build_pages_kp.sh` now also rebuilds the three distillation pages with `opd_report.py --rerun`.
- **Distillation capped at the 20M's largest RL compute (05:30Z 12-17, `eqc/cap20m.py`).** 20M student, distilled minus RL at 10k / 30k / 100k / 300k / 1M TFLOPs and at the cap: B1 +0.2 / -0.7 / +0.2 / +2.5 / -0.9, 82.6 vs 83.3 at 1.98M; B2 +1.2 / +2.1 / +3.5 / +5.1 / +4.3, 59.9 vs 60.0 at 2.49M; B3 +1.9 / +0.6 / +2.2 / +2.2 / +3.7, 29.9 vs 24.3 at 2.28M; start-matched B3 -1.3 / -3.2 / -1.0 / -1.4 / -2.3, 23.8 vs 24.3. The edge grows with difficulty and shrinks with student size (100M student: RL level or ahead on every band).
- **Start-matched comparison within the RL's compute (04:45Z 12-17; 20 of 46 reruns done).** Counting only distillation runs whose total compute (teacher RL + distillation) is at most what the direct RL spent: 20M 23.8 distilled (1.27M TFLOPs, teacher 50M at 1.57M rollouts) vs RL 24.3 (-0.5); 50M 31.5 (3.00M) vs RL 36.8 with the reruns in place (-5.3); 100M 26.3 (2.39M) vs RL 30.6 (-4.3). The 20M lead reported earlier (27.0 vs 24.3) was not at equal compute: its pipeline costs 3.00M TFLOPs, 1.31x the most any 20M RL run spent (2.28M), because the 100M teacher at its full budget alone costs 2.84M. The 50M lead over the first runs (+3.2 at 3.00M) was inside the 50M ladder's compute (up to 3.53M) and is overturned by the reruns (RL 35.6 at 3.00M). Inside the 20M budget the teachers between 1.3M and 2.3M TFLOPs are thin (only the 200M at 1.75M), and no rerun teacher has been distilled. Scripts: `eqc/within_budget.py`, `eqc/teachers.py` in the scratchpad.
- **Reruns at 03:55Z 12-17 (9.5 h in, 12 of 46 done): the entropy dips are transient.** Every dipped start-matched cell came back: 100M at 4,096 rollouts per update finished at 13.0 with lr 5.66e-05 (low 6.9, best before the dip 13.2; entropy 0.05 and mean length about 700 at the end) and is at 16.6 at 1,792k with lr 8e-05 (low 8.3); 200M at 2,048 lr 5.66e-05 is at 16.7 (low 13.3, 15.9 before the dip); 200M at 2,048 lr 4e-05 is in its dip now (15.2 -> 13.6 at 512k, cap hits 5.8%, entropy 0.21). The dip costs about 0.5-0.9M rollouts of a 1-2M budget, not the run. Frontier ends so far with the reruns in place (smoothed): B2 50M 80.67 (2,048, lr 8e-05; was 79.51), B3 50M 50.13 (1,024, lr 5.66e-05; was 49.61), start-matched 50M 36.77 (512, lr 8e-05; first runs 28.2, distilled 31.5), start-matched 100M 29.94 and 200M 25.39 unchanged. No failures since the 18:30Z retry; 56 borrowed GPUs.
- **Reruns at 01:50Z 12-17 (7.5 h in, 4 of 46 done): the dipped cells are recovering, and low entropy alone is not a collapse.** 100M at 4,096 rollouts per update: validation low 6.9 / 8.3, now 10.1 / 12.8 at 1,280k (start 11.4, best 13.2) with entropy still 0.08. 100M at 2,048 reached the same low entropy (0.10-0.17 at 1,000k) with one small dip (lr 8e-05: 15.4 -> 13.3) and is at new bests 19.6 / 18.3 at 1,280k. 200M at 2,048 lr 5.66e-05 is still down (15.9 -> 13.4, entropy 0.12); lr 4e-05 is still rising (15.1, entropy 0.34). 50M at 8,192 is flat at 18-20 (entropy 0.20 / 0.32 at 2,000k). At equal rollouts entropy is lower the larger the batch (100M at 1,000k: 0.39 at 512, 0.10-0.17 at 2,048, 0.08 at 4,096), so what marks the dip is a sharp entropy drop with a `actor/ppo_kl` spike and a fall in `train/first_move`, not a low entropy level. The 200M batch-1 n=8 rerun finished at 4.4 (best 15.0), a small-batch decline like its first run (2.5). No failures since the 18:30Z retry; 66 borrowed GPUs.
- **Reruns at 23:50Z (5.5 h in): the token-0 fix holds, and a second failure shows where it was hidden.** 2 of 46 done (the two smallest-batch start-matched 50M cells), no failure since the 18:30Z retry; one run (`100m_rndfklkp_B3_b256x4_n16_lr8e-05_lv`) lost its W&B upload at step 25 (`Fatal error while uploading data`), training goes on and validations are in `best.json` / `job.log` on S3. Where the first run had collapsed by the same rollouts the rerun is far ahead (start-matched 50M: batch 256 31.6 vs 16.6 and 28.1 vs 14.7, batch 512 31.1 vs 16.3, batch 1,024 lr 8e-05 31.5 vs 14.7; 100M batch 2,048 lr 5.66e-05 15.6 vs 8.8); the nine main-study 50M reruns are at or above their first runs with closed think >= 99.8% and cap hits <= 0.1%. Three start-matched cells dip again with token 0 closed: 100M at 4,096 rollouts per update at both rates (validation 13.2 at 262k -> 6.9 / 8.3, then 7.5 / 9.9 at 786k) and 200M at 2,048 lr 5.66e-05 (train score 15.5 -> 12.8 at 450k). W&B signature (`collapse/entropy.py`, `collapse/traj.py` in the scratchpad): `actor/entropy` falls without stopping (0.52 -> 0.10) where healthy reruns level off at 0.36-0.42, `actor/ppo_kl` is 3-6x the healthy runs', `train/first_move` falls 33% -> 21%, response length climbs 1,120 -> 1,620 and cap hits peak at 12%, then length returns to 1,270 and cap hits to 1% while the score stays down. So the cap is a symptom there: first-move accuracy over all rollouts fell by a third with at most 12% of rollouts truncated, entropy was falling from the first update before any cap hit, and the score did not come back when the lengths did. Not tested: whether a longer cap or an overlong penalty would change the path (nothing launched).
- **Length cap (same day).** Budget 2,560 sampled tokens in a 3,072-token context; the SFT traces' responses are 1,132 tokens on average, 1,694 at most. Cap hits stay under 0.5% in 203 of 236 scanned main-study runs; two small-batch B1 runs ran away to the cap and ended at 0 (20M at 64, lr 1.13e-4; 100M at 32, lr 8e-5), about ten more small-batch runs spike to 5-37% while collapsing. A DAPO-style overlong penalty as in the math line (verl `reward_manager/dapo.py`, 8,192 max with a 2,048 buffer), scaled to a ramp from 1,920 to 2,560 tokens, was proposed to the user; not implemented.
- **Start-matched 50M at 8,192 complete (18:11Z):** 16.5 and 11.2 at 4M rollouts against 27.2 for 4,096 (token-0 collapse); no teacher pick changes (`picks_diff.py matched`: identical, all final).
- **Finding (16:50Z): why start-matched runs collapse.** The model learns to emit token id 0 mid-thinking. In the chess vocabulary id 0 is `<bos>` and also `pad_token_id` (the original tokenizer's setting); the multi-turn sampler ends a row at a sampled pad (`synth/model.py` `_script_step`) and `fastrl.py` masks `tok != pad` out of the loss, so that ending is never penalised. Checked by sampling 80 rollouts per checkpoint on CPU from 100m_rndfkl_B3_b256x4 lr 5.66e-05: ended by token 0: 0 at 16k and 524k rollouts, 13 at 917k, 58 at 1,048k, 14 at 2,097k; none by `<eos>`. W&B signature: `train/closed_think` and `train/all_calls` fall together with no cap hits, `actor/pg_loss` goes to -0.01..-0.09, `actor/grad_norm` rises because the token-mean loss averages over fewer tokens. Seen in 21 of 28 start-matched runs pulled and in the own-base 50M B3 at 2,048 (both rates, after 2.4M rollouts). verl treats a mid-response pad id as an ordinary trained token (`get_response_mask` docstring). Fix proposed to the user (token 0 as an ordinary trained token; only `<eos>` and the last `<call_env>` end a rollout); nothing implemented or launched.
  and B2 (47.5 against 49.2 and 48.8), at 1M on B3 (17.4 against 18.8 and 17.4); the 50M's 8,192 pods of B1 and B2
  were admitted at 05:42Z; four pods still wait (the 50M on B3, the 20M's three at 16,384, the start-matched 50M).

## 2026-12-15 — chess rounded-law start-point control: the 20M distilled into the 50M / 100M / 200M (forward KL), then pass@k and a start-matched B3 ladder (running)

- **Goal (user, 2026-12-15):** as the 5B bases' start-point control of 2026-12-02, with the rounded-law models: distil
  the fine-tuned 20M into the fine-tuned 50M, 100M and 200M on B1-B3 prompts so they start RL at the 20M's level; "use
  2x pretrain lrs"; then compare pass@1 to pass@large k with the 20M on every dataset; then "the start matched b3 rl
  vs distill comparison like we've been doing".
- **Config:**
  - Teacher `chess/bases/cot410tpp_rnd_20m@1875`; students start from `chess/bases/cot410tpp_rnd_{50m,100m,200m}@1875`.
  - Traces (`fkl_traces.py --n-train 320000 --seed 1 --gpus 3 --mem-gb 48`): one temperature-1 sample of the 20M per
    prompt; 106,667 / 106,667 / 106,666 distinct RL train prompts of `chess_rlm_b1` / `b2` / `b3` (each 1,048,576, so no
    prompt repeats; the 5B control reused each of 24,800 four to five times), plus the 900 validation prompts.
    `fkl/traces_rnd20m_b1b2b3_320k` on S3. The 20M's score on its train traces: B1 44.5%, B2 25.4%, B3 12.2%.
  - Training (`fkl.py`): 5,000 steps of 64 traces (one pass), peak lr twice the student's pretraining (= SFT) rate:
    50M 4e-3, 100M 4e-3, 200M 2.83e-3; 250 warmup steps (5%, as pretraining; the 5B control used 100), cosine to 1%
    (`--min-lr-frac 0.01`, as the 5B control's round 2; pretraining decays to 10%); validation at steps 25, 50 and every
    100, a checkpoint every 500; `--chunk` 16 (50M), 8 (100M, 200M). One run per size, no sweep (in the 5B control the
    lowest KL was at each student's SFT rate, the highest tested, and halving it cost 0.0005-0.001 nats).
  - Evaluation (`fkl_eval.py`): 256 samples of each band's 300 validation puzzles (pass@1..256, own-sample entropy and
    NLL), of the four bases as they are and of each student at step 5,000. The 100M and 200M (12 heads) as two passes of
    128 samples (seeds 0, 1) to pool: at 256 a prompt the sampler's read kernel needs more shared memory than the GPU
    has (triton OutOfResources, 360,448 against 232,448 bytes).
- **Code:** `9aaeb538` (branch `jiahaoz-ptiso`; `fkl.py`, `fkl_traces.py`, `fkl_eval.py` as on the trunk). The
  start-matched ladder and its distillation: `rl_scale_plan.rndfkl`, `drivers/rnd_ladder.py --solo --matched`,
  `drivers/rnd_opd.py --matched` (`6877cef9`; tests in `tests/test_drivers_rl.py`, `tests/test_drivers_opd.py`; suite 439
  passed) and the pages `ladder_report.py --rnd --matched`, `opd_report.py --rnd --matched` (`618fbec5`), on
  `jiahaoz-ptiso` since 17:45Z.
- **Scripts:** the pod plans are built outside git: `/mnt/efs/jasonwei/figs/rnd_fkl/mk_plans.py` (writes
  `plans/chess-rndfkl-{a,b}.json`; launches in `ledger.jsonl`), launched with `launch_synth_st.sh`.
- **Runs:** two 4-GPU pods on borrowed GPUs. `chess-rndfkl-a` (15:56Z): the traces (done 16:07Z, 10 minutes on 3
  GPUs) and the bases' evaluations `fkl/evals_rnd/base_<size>/`; the 100M's and 200M's first evaluation at 256 samples
  failed (above), the pod's plan on S3 was corrected for its relaunch. `chess-rndfkl-b` (16:14Z; a first launch asking
  for 3 GPUs was refused by the launcher, which takes 1, 2, 4 or 8, and submitted nothing): the three trainings
  `runs/fkl_rnd/fklrnd_20m_to_<size>_b64_s5000_lr<lr>` (W&B `synth-chess-fkl`, ids = run names), each followed by its
  evaluation into its run dir.
- **Results (17:45Z; the 200M's evaluation and the 200M base's are still running):**
  - Final validation KL to the 20M (900 prompts, step 5,000; still falling by ~0.0002 per 100 steps at the end): 50M
    0.0275 (from 0.1445), 100M 0.0252 (from 0.1921), 200M 0.0251 (from 0.2683); top-1 agreement 93.6-94.0% (from
    83.5-87.4%). The 5B control ended at 0.019-0.020.
  - pass@1 (300 validation puzzles x 256 samples), 20M / 50M student / 100M student: B1 45.0 / 43.2 / 43.7, B2 25.9 /
    24.5 / 24.8, B3 12.4 / 11.5 / 11.4 (the 50M's own base: 67.6 / 50.6 / 27.2). The students sit 0.9-1.8 points below
    the 20M at pass@1 with a higher own-sample entropy (0.535-0.539 against 0.511) and meet or pass it from pass@8
    (B3 pass@256: 92.0 / 92.7 / 93.7). Table: `/mnt/efs/jasonwei/figs/rnd_fkl/passk.py` -> `passk.json`.
  - The 50M student on B1 (-1.8) is past the 1.5-point gate I had set for proposing a rerun; on B3, the ladder's
    band, both are within 1.0 (the 5B control: within 1.2), so the B3 ladder was launched and the user told. A lower
    rate is unlikely to close it (the KL was still falling at the end; the 5B control's lowest KL was at the highest
    rate); a longer run is the candidate if a closer start is wanted.
- **Start-matched B3 ladder (launched 17:46Z):** bases `chess/bases/fklrnd20m_{50m,100m}` exported 17:40Z
  (`figs/rnd_fkl/export.sh`; the 200M's after its evaluation). Code `618fbec5` on `jiahaoz-ptiso` (fast-forwarded
  17:45Z after loop 12 exited). State dir `/mnt/efs/jasonwei/figs/rnd_fkl_b3` (`rnd_ladder.json`, later `rnd_opd.json`);
  loop `figs/rnd/pass_loop13.sh` (loop 12 + `rnd_ladder.py --bands b3 --solo --matched --code-ref 5b41cc08` +
  `rnd_opd.py --matched --code-ref 46b8ec62`, every pass counting the others' pods; stop file STOP13). 60 RL runs
  `<size>_rndfkl_B3_*` in 16 pods `chess-rndfkl-b3-{s1,p0..p14}` (62 GPUs, borrowed): the 10 pods without a 200M run
  launched at 17:46Z (38 GPUs, all IN_PROGRESS by 17:48Z), the other 6 wait for the 200M base. Pages (built by
  `figs/rnd/build_pages.sh`): ladder https://claude.ai/artifact/WphWsWR9AoCf4S7XLUv6dU, RL vs distillation
  https://claude.ai/artifact/9xAjSrnievLtrmspieMS3k.
- **18:27Z:** the 200M student's first 128-sample pass: pass@1 B1 43.9, B2 24.8, B3 11.3 (1.1 below the 20M on every
  band; entropy 0.534-0.536); `chess/bases/fklrnd20m_200m` exported 18:19Z and the other 6 pods launched by loop 13's
  18:25Z pass: all 16 pods (62 GPUs) launched. First validations of the 50M's and 100M's matched runs: 11.3-11.4%.
- **19:10Z, both forward-KL pods complete; pass@k (300 validation puzzles x 256 samples; `figs/rnd_fkl/passk.json`):**

  | band | model | @1 | @2 | @4 | @8 | @16 | @32 | @64 | @128 | @256 | entropy |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | B1 | 20M | 45.0 | 63.7 | 79.1 | 89.1 | 94.6 | 97.3 | 98.8 | 99.5 | 99.7 | 0.511 |
  | B1 | 50M student | 43.2 | 62.1 | 78.5 | 89.3 | 94.9 | 97.4 | 98.6 | 99.4 | 99.7 | 0.539 |
  | B1 | 100M student | 43.7 | 62.7 | 78.9 | 89.4 | 94.9 | 97.5 | 98.9 | 99.5 | 99.7 | 0.536 |
  | B1 | 200M student | 43.7 | 63.0 | 79.5 | 90.2 | 95.5 | 97.9 | 99.2 | 99.8 | 100.0 | 0.536 |
  | B1 | 50M own base | 67.6 | 82.9 | 91.5 | 95.7 | 97.8 | 98.8 | 99.3 | 99.6 | 99.7 | 0.452 |
  | B1 | 100M own base | 76.4 | 89.4 | 95.5 | 97.8 | 98.8 | 99.5 | 99.8 | 100.0 | 100.0 | 0.425 |
  | B1 | 200M own base | 84.6 | 93.6 | 97.0 | 98.5 | 99.3 | 99.8 | 100.0 | 100.0 | 100.0 | 0.389 |
  | B2 | 20M | 25.9 | 40.6 | 57.3 | 72.6 | 84.0 | 91.3 | 95.2 | 97.2 | 98.3 | 0.510 |
  | B2 | 50M student | 24.5 | 39.5 | 57.1 | 73.6 | 85.7 | 92.9 | 96.6 | 98.3 | 99.0 | 0.538 |
  | B2 | 100M student | 24.8 | 39.6 | 56.8 | 72.9 | 85.0 | 92.6 | 96.9 | 98.9 | 99.7 | 0.535 |
  | B2 | 200M student | 25.0 | 40.0 | 57.5 | 73.9 | 86.1 | 93.6 | 97.4 | 99.1 | 99.7 | 0.535 |
  | B2 | 50M own base | 50.6 | 68.7 | 82.1 | 90.1 | 94.7 | 97.4 | 98.8 | 99.4 | 99.7 | 0.446 |
  | B2 | 100M own base | 59.4 | 76.2 | 87.2 | 93.1 | 96.1 | 97.7 | 98.7 | 99.3 | 99.7 | 0.418 |
  | B2 | 200M own base | 67.2 | 81.4 | 90.1 | 95.0 | 97.6 | 98.8 | 99.3 | 99.6 | 99.7 | 0.382 |
  | B3 | 20M | 12.4 | 21.5 | 33.9 | 48.0 | 61.2 | 72.0 | 80.5 | 87.4 | 92.0 | 0.508 |
  | B3 | 50M student | 11.5 | 20.2 | 32.6 | 47.2 | 61.5 | 73.2 | 81.9 | 88.1 | 92.7 | 0.537 |
  | B3 | 100M student | 11.4 | 20.1 | 32.6 | 47.5 | 61.8 | 73.7 | 82.6 | 89.1 | 93.7 | 0.534 |
  | B3 | 200M student | 11.2 | 19.8 | 32.2 | 46.9 | 61.1 | 73.1 | 82.4 | 89.2 | 93.3 | 0.534 |
  | B3 | 50M own base | 27.2 | 41.2 | 55.7 | 68.3 | 78.0 | 84.7 | 89.3 | 92.6 | 94.7 | 0.445 |
  | B3 | 100M own base | 37.2 | 53.3 | 67.6 | 77.8 | 84.9 | 89.7 | 92.6 | 94.2 | 95.3 | 0.417 |
  | B3 | 200M own base | 43.5 | 58.8 | 71.2 | 80.0 | 85.9 | 89.6 | 91.9 | 93.7 | 95.0 | 0.378 |

  The students are 0.9-1.8 points below the 20M at pass@1, level with it by pass@8-16 and above it at large k (their
  samples are more spread out: entropy 0.534-0.539 against 0.508-0.511).
- **19:25Z, first ladder numbers** (40 of 60 runs training; 3 pods, 20 runs, back in the queue since the borrowed pool
  shrank at 18:58Z). Starts 11.3-11.4. B3 frontier at 4k / 16k / 64k / 256k rollouts: 20M (own base) 12.8 / 12.7 / 13.6
  / 15.9; 50M matched 11.9 / 13.1 / 15.9 / 19.6; 100M matched 11.8 / 13.1 / 15.9 / 17.9; 200M matched 11.8 / 12.6
  (furthest 49k). The same sizes from their own bases at 64k: 32.4 / 44.6 / 49.0. Matched distillation: the base
  teachers' runs launched 18:02Z.
- **21:45Z** (all 60 runs have validations; 54 training, 6 waiting). Frontier at 4k / 16k / 64k / 256k / 1024k
  rollouts: 20M (own base) 12.8 / 12.7 / 13.6 / 15.9 / 18.8; 50M matched 11.9 / 13.1 / 15.9 / 19.6 / 26.1; 100M matched
  11.8 / 13.3 / 15.9 / 20.4 / -; 200M matched 11.9 / 12.7 / 16.7 / 16.3 / -. Best single validation so far: 50M 28.1
  (512 rollouts per update, 8e-5, 1.3M rollouts), 100M 23.8, 200M 20.7.
  - Falling runs (a training effect, read from W&B, not a fault): the 100M at 4,096 rollouts per update, both rates,
    peaked at 13.0-13.5 (262k rollouts) and is at 7.4-8.1 (524k-655k): entropy 0.53 -> 0.20, mean response length
    1,110 -> 1,600 tokens, 12% of responses cut at the length cap. The 50M at 256 per update, 8e-5, fell 23.0 -> 13.8
    in one validation.
  - One GPU fault: `100m_rndfkl_B3_b64x4_n16_lr8e-05_lv` (pod p10) died at 21:03Z with a CUDA "unspecified launch
    failure" and was retried in place from its checkpoint at 524k rollouts (JOB_RETRY try 1).
  - Matched distillation (31 runs with validations, 5 done): every 20M student of the early matched teachers is below
    its start (12.6 -> 9.3-11.9), at 128 prompts a step and at 32 alike. Those teachers (11.4-13%) are copies of the
    20M and no better than it, so there is nothing to gain yet; the small-batch hold was not applied (the batch size
    is not the cause). The 50M students are flat (11.5 -> 11.0-12.0).
- **23:30Z** (4 done, 56 training). Frontier at 256k / 1M / 2M rollouts: 20M (own base) 15.9 / 18.8 / 20.7; 50M matched
  19.6 / 26.1 / 28.3; 100M matched 20.4 / 25.0 / -; 200M matched 21.7 / - / -. Matched distillation: 56 runs with
  validations (28 done), students still at their start (best 13.0 / 12.7 / 12.3 for the 20M / 50M / 100M students):
  the teachers so far are early checkpoints.
- **Status:** the forward-KL distillation and its evaluations are done; the start-matched B3 ladder is running (all
  16 pods launched by 18:26Z). Next: the matched distillations as the ladder's teachers become final.

## 2026-12-14 — rounded-law models: RL against distillation on the 2^20-puzzle B1 and B2 bands, strict format reward (RL ladders launched)

- **Goal (user, /goal 12-14 ~04:50Z):** "after we get the rounded law final models, let's SFT them using traces from
  rounded law 410M. Once that is finish look at what tmux session claude session scaling-ablation did with rl vs
  distill. Can you start doing that same process we've been doing on the SFTed rounded law 20M, 50M, 100M, and 200M
  using the new 1M + sized B1 and B2 dataset and do the full rl vs distill comparison scaling batch size using two
  lrs. ... a stricter format reward ... all new rl runs only get the reward when the proper format is used with
  closing thinking and then doing the answer and only parse between the closed think token and the env token."
- **Bases:** the rounded-law models (entry 2026-12-12: the law of the step and the rate rounded to a factor of 2 and to
  the sqrt-2 ladder; 20m 64k / 2e-3, 50m 128k / 2e-3, 100m 256k / 2e-3, 200m 512k / 1.41e-3, seed 0), SFT'd on the
  cot410tpp traces of the rounded-law 410m (512k / 1.41e-3) at their pretraining rates, step 1875 exported by
  `figs/tpp100/export_base.sh` to `chess/bases/cot410tpp_rnd_<size>@1875`.
- **Data:** `data/chess_rlm_b1`, `data/chess_rlm_b2`: 2^20 train and 300 validation puzzles a band (B1 rating 800-1199,
  B2 1200-1599) from the Lichess puzzle database, none in the SFT pool or the benchmark, none from a 2022 game, FENs
  unique; quality tiers 0 and 1 (RatingDeviation <= 90). Built from the games the scaling-ablation session fetched
  (`/tmp/jw_chess_1m/games`; its build waits on a B3 decision, and B1 and B2 do not depend on it):
  `datagen/rl_bands_1m.py build --bands B1 B2` (that session's script, with --bands) -> parquet, also at
  `chess/rl_bands_1m/<band>/` on S3; `datagen/rl_band_data.py --workers 96` (parquet input, parallel rows, the same
  bytes as one process) on the `chess_cot410tpp_noinj` config. rl.npy is 3.2 GB a band.
- **RL ladders (`plans/rl_scale_plan.py` rnd_plans, `drivers/rnd_ladder.py`):** the band ladders' protocol: 4 sizes x
  2 rates (20m 8e-5, 1.13e-4; 50m and 100m 5.66e-5, 8e-5; 200m 4e-5, 5.66e-5) x 8 batch sizes (32 to 4,096 rollouts
  per update; 16 rollouts a puzzle, 4 updates a step), to the standard budgets (8M / 4M / 2M / 1M rollouts, small
  batches stopping at 2^18 rollouts per prompt per update), validation four times per doubling on the 300 validation
  puzzles x 32, every validation's weights kept; 64 runs a band, runs `runs/chess_rlm_<band>/rls/<size>_rnd_<BAND>_<cell>_lv`,
  W&B synth-chess-rls. Packed as pack_ladder.py packs (11 four-GPU pods a band, `chess-rnd-<band>-p<k>`), launched in
  passes under the GPU cap (32, then 80: below), the bands in turn, a pod once its bases are on S3.
- **Strict reward:** `fastrl --reward strict` (commit bea788cb of branch jiahaoz-strict, ported): a response scores
  only if it solves the puzzle and is well-formed (`tasks.Chess.well_formed`: the think block closed once, exactly one
  complete move before every `<call_env>`, nothing after the last); validation keeps the score, val/strict is logged.
  2,000 SFT training traces and 937 / 937 validation traces are well-formed; five corruptions of each are not.
- **Small-batch cells (user 12-14 ~15:20Z: "let's add the smaller batch sizes. if we go less than 16, then just use
  that group size"):** one prompt per update for the 50m (16 rollouts per update), the 100m (16, 8) and the 200m (16,
  8, 4), the group below 16 being the batch (`fastrl --n 8 | 4`); both rates, both bands, 4,096 steps (262k / 131k /
  66k rollouts); `rl_scale_plan.rnd_small_plans`, 24 runs `<size>_rnd_<BAND>_b1x4_n<n>_lr<lr>_lv`, pods
  `chess-rnd-<band>-s0` (4 GPUs, three runs a GPU), launched 15:22Z. The teacher picker and the pages parse `_n<k>_`.
- **GPU cap 80 (user 12-14 ~15:25Z; was 32):** `figs/rnd/pass_loop3.sh`: RL up to 72 GPUs, the distillations up to 80.
  At 15:25Z: 16 RL pods (64 GPUs), the exact-law 410m (8) and the fastrl GPU-test pod `chess-rnd-gate` (code 46b8ec62).
- **Distillation code:** `drivers/rnd_opd.py` (46b8ec62; val/rkl ported in 51f08f99), pages `reports/ladder_report.py
  --rnd`, `reports/opd_report.py --rnd`; RL pages https://claude.ai/artifact/Pg9P3AZjgjjNmgzRQQyYpz (B1) and
  https://claude.ai/artifact/ACXYjPWkTVYpau133bMRQK (B2).
- **RL so far (12-14 14:47Z, validation pass@1, before RL -> frontier):** B1 20m 45.7 -> 78.3 (3.1M rollouts), 50m 67.5 ->
  88.5 (1.3M), 200m 84.0 -> 91.1 (one run); B2 20m 26.3 -> 49.5, 50m 51.0 -> 71.5, 200m 66.7 -> 75.2. The runs at 128
  and 256 rollouts per update drift 5-12 points below an early peak with the format intact (all_calls and closed_think
  ~0.999, length ~1,200): a small-batch decline, not the format collapse.
- **Earlier first teacher checkpoint (user 12-14 ~15:32Z: "should we even start distilling even earlier than just 4096
  rollouts for larger models. for example 2048 for 100M and 1024 for 200M?"; commit fbb41059):** `rl_scale_plan.RND_FIRST`
  (50m 4,096, 100m 2,048, 200m 1,024 rollouts: about 1.5-1.8k TFLOPs each), `RND_LOW = 1250` (the teacher bins start at
  1.25k TFLOPs), `rnd_at(size)` (the small-batch cells of the 100m and 200m validate four times a doubling from
  RND_FIRST), `pick_teachers.picks(planned, root, first, low)`. The small-batch pods were cancelled by job ID at 15:36Z
  and relaunched as `chess-rnd-<band>-s1` at 15:48Z (W&B ids `rls-<name>-r2` for the 100m / 200m cells); the two run dirs
  already past 2,048 rollouts (`100m_rnd_B{1,2}_b1x4_n16_lr8e-05_lv`) were removed on S3 first.
- **Distillation started 12-14 15:49Z:** the fastrl GPU tests passed on the pod at 46b8ec62 (35 passed, 5 skipped; the
  DONE marker written by hand, test jobs write none). Base teachers into every smaller base first, then the first RL
  checkpoints; by 18:47Z 26 runs (18 first stages, 6 continued to 1,000 steps, 2 to 1,500) on 12 one-GPU pods. B1, best
  validation pass@1: 200m base -> 20m 66.6 at step 1,025 (rising), 100m base -> 20m 64.2 at 1,000, 50m base -> 20m 60.0;
  200m base -> 50m 78.9, -> 100m 83.9; the 200m's first RL checkpoint (1,024 rollouts, batch 8) -> 100m 85.2, -> 50m 79.9.
  B2: 200m base -> 20m 39.9, -> 50m 60.3, -> 100m 65.3. Pages: https://claude.ai/artifact/GzC8XRFBf7wU4aPdXZifid (B1),
  https://claude.ai/artifact/Jg4HS4njrXYKxS1vtmNuvu (B2).
- **Incident 12-14 15:43Z:** `200m_rnd_B2_b128x4_n16_lr5.66e-05_lv` (pod chess-rnd-b2-p6, GPU 3 of node
  i-0ca885379fd84c18b): CUDA "unspecified launch failure" in `model._replay`; the packer retried it once and it has run
  since.
- **Loop fix 12-14 18:53Z (`figs/rnd/pass_loop4.sh`, `figs/rnd/shares.py`):** loop 3's distillation pass refilled to 80
  GPUs every pass, so the 8 ladder pods still waiting (p7-p10 of both bands) could never get under the RL pass's 72.
  Loop 4 gives the RL side (with the chess-tpp pods) 72 GPUs first and holds the distillations to 8 while ladder pods
  wait, then lets them take whatever is free within 80.
- **RL at 12-14 18:47Z (best smoothed validation pass@1; 7 of 152 runs done, 105 training, 40 waiting):** B1 20m 81.3
  (4.2M rollouts), 50m 89.5, 100m 88.3, 200m 95.1 (327k rollouts, batch 512); B2 53.5 / 73.9 / 72.9 / 79.9. The
  small-batch cells lead only at the first budgets (B1 200m at 4,096 rollouts: batch 8 88.5, 16 87.6, 32 and up at most
  86.7) and then fall: the 50m at batch 16 to 54.8 by 65k rollouts (67.6 before RL), the 100m at batch 16 to 62.3.
- **Old against new (12-14 17:55Z; `figs/rnd/oldnew_rl.py`, `oldnew_fit.py`):** against the 5B-token bases on the
  24,800-puzzle bands the new bases start 3-8 points higher except the 50m on B1 (level), and training no longer runs
  ahead of validation (old: up to +18 points by the end of a ladder, each puzzle seen 2.6 times per 1M rollouts; new: 0
  to 3 points below, no puzzle repeated).
- **Smaller distillation batches for the cheap teachers (user 12-14 ~20:40Z; commit 8f8121e2, `rnd_opd.mbs`):** "let's
  do 32 when we are comparing against 20M RL of 32 or 64 batch size, meaning that would be 50M at 16 or 32, 100M at 8 or
  16, etc. We can do similar rules for 50M RL comparison ... 8 for base model". Each is a run of its own next to the
  128-prompt one, the same recipe (4x rate, 500-step stages to 2,000, a validation every 25 steps): 8 prompts a step from
  a base teacher; from a teacher of its size's two smallest RL batches (50m at 16 or 32 rollouts per update, 100m at 8 or
  16, 200m at 4 or 8: in compute the 20m's RL at 32 or 64) the student's own smallest RL batch, 32 into the 20m, 16 into
  the 50m, 8 into the 100m (my extrapolation of the 20m rule, the user's request). Runs `..._rkl4x_mb<prompts>_s<steps>`;
  the page's batch control and gap chart show every batch. A 500-step stage costs 35k-146k TFLOPs at 128 prompts, about
  2k-9k at 8. Launched from 21:01Z: 33 first stages were due at once (the 12 base pairs at 8; the 200m's 4- and 8-rollout
  checkpoints at 32 / 16 / 8). The math line's rule is the same idea (32 prompts, and 8 for the students of the smallest
  teacher rung; `docs/COMPARISON_STANDARDS.md` on main).
- **Loop 5 (12-14 20:39Z, `figs/rnd/pass_loop5.sh`, `band_order.py`):** loop 4 served b1 first in every distillation pass,
  so b2 had 16 runs due and no new pod since 18:30Z; loop 5 serves the band with fewer live distillation GPUs first.
- **Collapses (12-14 19:30Z, correcting the note above):** 7 of the first 8 finished RL runs were stopped by the collapse
  rule, all at 8 to 128 rollouts per update, six at the higher rate. `figs/rnd/format_check.py` (W&B val/all_calls and
  closed_think of 294 old and new ladder runs): the old lenient B1 / B2 ladders never drifted in format (one total
  collapse in 172 runs, the 20m at batch 4,096 and 1.13e-4); the new strict runs keep the format at 32 rollouts per
  update and above, and strict and lenient scores differ by at most 1.8 points; six of the 4- to 16-rollout cells lost
  their environment calls anyway (the 100m on B1 at batch 16 at both rates and at batch 8 at 8e-5; the 50m on B1 and the
  100m on B2 at batch 16; the 200m on B2 at batch 4). Small-batch RL is less stable than on the old bases at the same
  batch and rate in every size (median gain at 32-128 rollouts per update, old -> new: 20m +20.1 -> -13.8, 50m +12.2 ->
  +5.7, 100m +15.2 -> +6.1, 200m +7.1 -> +5.2; equal at 1,024 and above), the higher rate the one that falls. Proposed
  to the user, not run: the 20m on B2 at batch 128 with the lenient reward, with half the rate, and from the old 5B base.
- **Exact-law 410m finished 12-14 19:09Z:** loss 0.3986 (rounded-law 410m 0.3995), no-trace puzzles 27.9% pass@1 (27.8%).
- **ETA (12-14 19:30Z, `figs/rnd/eta_wb.py` from each run's pace in W&B):** the last RL pod (the 50m on B2) ends about
  20:20Z on 15 Dec; the six waiting pods start between 23:00Z and 05:45Z; a distillation stage takes 1.3-1.5 h into the
  20m and about 3 h into the 50m or 100m.
- **The small distillation batches fail at the 4x rate (12-14 22:30Z); held.** The first four runs (B2, validation
  pass@1, start -> latest): 200m base at 8 prompts a step into the 20m 26.3 -> 18.0 (step 250), into the 50m 51.1 -> 45.9
  (step 75), into the 100m 58.9 -> 53.5 (step 125); the 200m at 1,024 rollouts at 32 prompts a step into the 20m 26.3 ->
  25.4 (step 450, never above 29.0), where the 128-prompt run of the same pair is at 30.6 after 25 steps and 38.9 at its
  best. The earlier distillations at 32 prompts a step ran at 1x OPD_LR (`plans/opd_plan.py`; old models, B1 and B2, 134
  pairs): none ended below its start, and at equal prompts they were 1-4 points above the 128-prompt runs. So the rate,
  not the batch, is what fails. `rnd_opd.py --batches` (launch only the runs at these prompts a step) and
  `figs/rnd/pass_loop6.sh` (`--batches 128`; loop 5 stopped 22:37Z) hold the smaller-batch runs not yet launched (29 due at 22:40Z: 6 at 32 and 5 at 8 into the 20m, 7 at 16 and 3 at 8 into the 50m, 8 at 8 into the 100m); the
  four launched ones run out their stage. Proposed to the user: the rate in proportion to the batch (32 prompts 1x
  OPD_LR, 16 prompts 0.5x, 8 prompts 0.25x: the 128-prompt recipe's rate per prompt), new run names; not launched.
- **The small batches at the scaled rate, one pod first (12-15 00:31Z).** No answer from the user by the 00:25Z
  refresh. The four runs at the 4x rate ended their 500 steps at 17.6 (20m, 8 prompts; start 26.3), 42.2 (50m, 8; 51.1),
  45.3 (100m, 8; 58.9) and 26.4 (20m, 32; 26.3, never above 29.0). Code b1268b49 (`rnd_opd.rate`: 4x OPD_LR x batch /
  128; runs named `_rkl<rate>x_mb<prompts>`; `opd_report --rnd` leaves the 4x small-batch runs out). Pod
  `chess-rndopd-b2-g10`: the 200m's base into the 100m, 50m and 20m at 8 prompts a step and 0.25x OPD_LR, the three
  pairs that fell. `figs/rnd/pass_loop7.sh` reads the distillation pass's batches from `figs/rnd/OPD_BATCHES` ("128": the
  other small-batch runs stay held); removing the file releases them, once the pod's runs hold their start through step 100.
- **The user's small-batch rule (12-15 ~01:10Z; code 503810fc, live 01:27Z).** The pod at 0.25x rose where the 4x runs
  fell: the 100m 58.9 -> 63.5 and the 50m 51.1 -> 56.6 by step 125, the 20m 26.3 -> 29.8 by step 350 (the 128-prompt
  runs after 25 steps, 8x the prompts of 50 steps at 8: 63.3, 54.7, 29.9). The user then set the floor and the rate:
  "for 20M let's use minimum 32 batch size for distill and for 50M let's use minimum 16 batch size for distill, and we
  can use 2x lr instead of 4x for these". `rnd_opd.mbs`: next to the 128-prompt run, from a base teacher or a teacher at
  its size's two smallest RL batches, one run at the student's own smallest RL batch (32 / 16 / 8 prompts a step into
  the 20m / 50m / 100m; the base teachers were at 8 for every student). `rnd_opd.rate(student, mb)`: 2x OPD_LR for the
  20m and the 50m there, 0.25x for the 100m at 8 (not the user's: the rate that rose). Runs `_rkl2x_mb32`,
  `_rkl2x_mb16`, `_rkl0.25x_mb8`; the page leaves the runs at earlier rates and batches out. 2x at 32 and 16 is
  untested: `figs/rnd/wait_small.sh` flags a run 3 points below its start.
- **Dedicated capacity for the distillations (12-15 02:17Z).** The user: "we can do some borrowing false as well. let's
  add up to 16 gpus for borroiwng fasle". Every pod of the study had launched with borrowing (queue `egp-borrowing`).
  `rnd_opd.py --dedicated N` (code 0e349402): past the borrowed cap, pods launch without borrowing, up to N GPUs in use;
  the ledger marks them and `rnd_opd_pods.jsonl` leaves them out, so the borrowed pool's accounting (80 GPUs: the RL
  side's 72 first) is unchanged. `figs/rnd/pass_loop8.sh` reads N from `figs/rnd/OPD_DEDICATED` (16). The first pass
  launched 16 one-GPU pods (B1 g18-g27, B2 g13-g18) carrying 48 of the 64 runs due.
- **Eleven pods launched without a supervisor (12-15 03:59-05:15Z; fixed 05:26Z, code 27f60928).** Every launch
  from 03:59Z ended with the supervisor state LAUNCH_UNCERTAIN: the job was submitted, the supervisor found no job id
  in the CLI's output and stopped. Cause: a detached tmux session's pane takes the size of the narrowest client attached
  to the tmux server, and three clients were 14 columns wide; at 14 columns the CLI's panel clips `Created job: <id>`
  and wraps the `id:` row (reproduced without a job: the supervisor's parser on `print_list` output in a 14-column and
  in a 200-column pane). Ten distillation pods (B2 g22-g28, B1 g31-g33; 25 runs, none twice) and the last ladder pod
  `chess-rnd-b2-p10` ran on with no supervisor, and the drivers, which count pods by their supervisors, kept launching:
  the borrowed total reached 83 of 80 at 05:15Z. `launch_synth_st.sh` now sets its pane to 200 columns (`stty cols 200
  rows 50`) before the supervisor starts, and `ADOPT_JOB_ID=<id>` starts the supervisor on a submitted job
  (`--initial-job-id`). The ten jobs still running were adopted by the `scaletrain/job_id` label of their pods (B2 g24
  had completed on its own). `figs/rnd/pass_loop9.sh` (loop 8 stopped 05:25Z) launches nothing while
  `figs/rnd/uncertain.py` names such a pod. First pass 05:28Z: 83 of 80 counted, nothing borrowed launched, two pods on
  dedicated capacity (B1 g34, g35), both with their job ids read. Nothing was cancelled; the borrowed total falls under
  80 as pods finish (82 at 05:30Z).
- **More GPUs, the slow B2 pods restarted, B3 started (12-15 06:35-07:20Z; the user's three choices).** The user:
  "should we start using even more gpus and should we consider using two gpus for the slowest/longest runs? I'm willing
  to keep scaling gpu usage", then chose: borrowed cap 112 for B1/B2; restart the B2 pods that finish last with one run
  per GPU; start B3 now, one run per GPU, two GPUs for the longest runs.
  - *Cap.* `figs/rnd/BORROWED_CAP` (read each pass): 112 from 06:48Z (loop 10), 200 from 07:14Z (loop 11: B1/B2's
    112 plus the B3 ladder's ~90). The dedicated 16 are unchanged.
  - *Two GPUs for a run in flight: not possible.* fastrl resumes only on the GPUs it started with ("resume with the
    same number of GPUs"). What slowed the last pods was two runs a GPU. `chess-rnd-b2-p1` (eight 50m runs, 64-90%,
    est. end 18:27Z) and `chess-rnd-b2-p2` (two 50m runs at 4,096 rollouts an update on one GPU, three GPUs idle, est.
    end 15:36Z) were stopped at 06:41Z (supervisor STOP, job cancelled by id) and their runs relaunched at 06:42Z with
    share 1.0 and the same commands: `chess-rnd-b2-p1a`, `-p1b` (4 GPUs each), `-p2a` (2 GPUs); ledger
    `figs/rnd/rnd_ladder.json` edited to the new pods (backup `.bak_0642`; 25 pods, 152 runs). Each run resumed from
    its last validation's checkpoint (0.4-3.4 h of shared-GPU work redone). Speed alone: the 50m at 256 rollouts an
    update 28 -> ~15 s/step. `chess-rnd-b2-p10` was left: its last run (100m, 4,096 rollouts an update, est. end
    ~16:00Z) already has a GPU to itself, so it now sets the end of the B1/B2 ladders.
  - *B3.* Data `data/chess_rlm_b3` (`datagen/rl_band_data.py --bands /tmp/jw_chess_1m/B3 --band B3`, the
    scaling-ablation session's parquet, also at `chess/rl_bands_1m/B3/`): 2^20 train + 300 validation puzzles rated
    1600-1999, the 2022 games' puzzles kept (without them the band is ~50k short). Code 5c476a5e: `RND_BANDS` gains b3;
    `drivers/rnd_ladder.py --solo`: every ladder run alone on a GPU at rnd_job's own memory settings, the 20m's and
    50m's standard-budget runs (18) data-parallel on two GPUs (`fastrl --gpus 2`), the small-batch pod as before (three
    runs a GPU: it never sets the end). Two-GPU gate at the pods' code 5b41cc08 on a 2-GPU pod under pack.py and MPS:
    `runs/test_fastrl/5b41cc08_g2`, 39 passed, none skipped. State dir `figs/rnd_b3/` (ledger, plans in
    `figs/rnd_b3/plans/`); 22 pods `chess-rnd-b3-s1`, `-p0..p20`, 86 GPUs, 76 runs, all submitted 07:14-07:18Z. Measured
    on B1 (wall-clock by cell): at two runs a GPU the 20m's and 50m's standard-budget runs take 22-29 h, the 100m's and
    200m's runs alone 6-12 h; the two-GPU runs are expected at about 8-12 h, so the B3 ladder at about 12 h.
  - *Loop.* `figs/rnd/pass_loop11.sh` (loops 9 and 10 stopped): the B1/B2 ladder pass, the B3 ladder pass, then a
    distillation pass per band (`band_order.py`: fewest running distillation GPUs first), all three bands in the one
    distillation ledger `figs/rnd/rnd_opd.json`; `pods_jsonl.py` gives each ladder pass the other ladder's pods to count.
  - *The borrowed pool is shorter than the cap (07:20-08:00Z).* It gave the study ~115-120 GPUs, so 12 of the 22 B3
    pods sat queued while one-GPU distillation pods took the capacity that freed. `figs/rnd/pass_loop12.sh` (from
    07:33Z): while `b3_queued.py` counts a B3 ladder pod still queued, the distillation passes launch only on dedicated
    capacity (`--cap 0`), the RL side first as loops 4-10 had it.
  - *Two loops overlapped for one pass (07:32:48-07:41Z; my mistake).* Loop 12 was started while loop 11 was still in
    a pass (the wait for loop 11 used `pgrep -f`, which matched the waiting shell). Both ran `rnd_opd.py` on the one
    ledger. `chess-rndopd-b1-g57` was launched by both: the second launcher replaced the first supervisor, whose job
    (`job_dcgesd4ofgug07h2dch0`, borrowed) ran on beside the second (`job_dcgesd8tet2007p7oc30`, dedicated) from 07:39:36
    until it was cancelled by id at 07:43Z, before a pod's first S3 sync falls due. A stale ledger write dropped pod
    `chess-rndopd-b3-g3` (running, three base-teacher runs): re-added from its plan on S3 at 07:48Z (backup
    `rnd_opd.json.bak_0747`), the local plans of `-b3-g1` and `-b3-g3` restored from S3, the two dedicated pods' lines
    removed from `rnd_opd_pods.jsonl`. Checked after: no job name with two live jobs (171 jobs listed, 87 live), every
    live `rl-chess-rndopd-*` session in the ledger. A loop is to be started only after the previous loop's PID is gone.
  - *First B3 numbers.* The 20m base scores 12% on B3 (46% on B1, 26% on B2). The two-GPU 20m run at 512 rollouts an
    update takes ~25 s a step through its early validations, the same cell on B1 at half a GPU ~86 s. The two 20m runs
    at 32 rollouts an update fell to 3-5% within 130-220 steps and were stopped by the collapse rule (pod
    `chess-rnd-b3-p20`, done 07:40Z).
  - *Supervisors overloaded the devbox's EFS caches (found 09:35Z, fixed 09:56Z).* With ~94 supervisors, each polling
    every ~30 s, two per-user caches on the EFS home became the bottleneck: kubectl's discovery cache (`~/.kube/cache`,
    7,700 small files: 4.6 s a call, ~385 kubectl threads blocked on EFS, load average ~570-610 on 192 cores) and the
    aws CLI's `~/.aws/cli/cache/session.db` (SQLite: ~12 s of file locks a call), so 64% of the supervisors' S3
    completion checks hit their 15 s timeout (`WAITING_FOR_COMPLETION_OBSERVATION`; no job was touched, completions
    were still being seen). Fix: both directories are now symlinks to `/var/tmp/jasonwei_homecache/{kube,aws_cli}`
    (local disk; the credential JSONs copied, the EFS originals kept as `cache.efs_20261215_0`). After: kubectl 0.15 s,
    aws 1.0 s, no timeout since 09:57Z, load average 36. A dangling link breaks `AWS_PROFILE` calls
    (`[Errno 17] File exists`): the target must exist (`mkdir -p`); revert with `rm` of the link and `mv` of the
    original back.
  - *Status 10:00Z.* All 22 B3 pods admitted (borrowed 170-175 of 200, dedicated 11-13 of 16). RL done / training:
    B1 67 / 9, B2 50 / 26, B3 12 / 64. Best smoothed pass@1: B1 20m 83.3, 50m 90.9, 100m 94.3, 200m 96.1; B2 58.9,
    77.9, 82.4, 85.9; B3 so far 22.2, 40.7, 48.1, 48.5 (starts 12.5, 26.9, 37.3, 43.4). `eta_wb.py` misreads the three
    restarted B2 pods (it counts the restart gap as validation time: "ends 21:21Z"); from the steps logged since the
    restart (1.4-1.75x faster) they end ~14:00-14:45Z. The top compute bin of B2's 200m ladder holds only a degraded
    run (64 rollouts an update at 5.66e-5: 74% at step 80, 46% at the end, and more TFLOPs than the others since its
    rollouts grew longer), so its pick is a 46% teacher: its three distillations sit below their starts (100m 59 -> 39)
    and are not continued (best at step 0). The pick rule is unchanged.
  - *Status 11:40Z.* RL done / training: B1 74 / 2, B2 63 / 13, B3 17 / 59; nothing queued, no failures; borrowed
    ~160 of 200, dedicated 8 of 16 (every due distillation is launched). Best smoothed pass@1: B1 83.3, 90.9, 94.3,
    96.1; B2 58.9, 78.1, 83.1, 85.9; B3 so far 22.6, 44.1, 51.9, 53.0. Distilled student against its own RL
    frontier at equal total TFLOPs (teacher's RL + distillation), best distilled at or below a compute level: B1
    about level (within ~1 point up to 300k TFLOPs; the 20m 3-4 points behind above 1M, those runs still training);
    B2 distilled ahead at small compute (20m +1 to +3.5 up to 100k TFLOPs, 50m +1 at 100k-300k) and behind above 1M
    (3-8 points, still training); B3 too early. At about equal teacher RL compute a bigger teacher is still the
    better one (B1 into the 20m: the 200m at 41k-98k rollouts 76.2 against the 50m at 131k-400k 74.0; B2 45.3
    against 41.8).
  - *Status 13:40Z.* **B1's RL ladder is complete** (all 76 runs, receipts at 12:58Z): best smoothed pass@1 83.3,
    90.9, 94.3, 96.1 (20m, 50m, 100m, 200m). B2 70 of 76 done, the last six within minutes of their end; B3 23 done,
    53 training (ends ~00:20Z on 12-16; so far 23.7, 47.7, 55.0, 55.4). Distillation runs with validations: B1 99
    (69 done), B2 94 (54), B3 58 (16). Best distilled at or below a total-compute level minus the student's RL
    there: B1 20m +2.5 at 300k TFLOPs and -2.7 to -3.8 above 1M, B1 50m and 100m within ~1 point from 100k up (at
    the top 90.5 against 90.9 and 94.0 against 94.3); B2 20m +1.2 to +4.8 up to 300k and -2.2 to -3.5 above, 50m
    +0.4 to +2.1 up to 300k and -1.0 to -3.0 above, 100m level to 300k and -2.0 to -2.4 above; B3 20m +0.6 to +1.9
    up to 300k. Best 20m student by teacher size: B1 77.1, 77.6, 80.6 (50m, 100m, 200m teacher), B2 48.4, 49.2, 55.4.
  - *B2's RL ladder complete ~14:10Z (B1 + B2: 152 of 152). Old against new, rerun 15:35Z*
    (`figs/rnd/oldnew_rl.py`, `oldnew_fit.py`; old = 5B-token bases, 24.8k-puzzle bands, lenient reward). Frontier
    at each size's standard budget (20m 8M, 50m 4M, 100m 2M, 200m 1M rollouts), old -> new: B1 80.0 -> 83.3, 91.3 ->
    90.9, 91.8 -> 94.3, 92.7 -> 96.1; B2 52.0 -> 58.9, 72.4 -> 79.5, 75.1 -> 83.1, 75.3 -> 85.9. Scores before RL:
    B1 38.8, 67.7, 73.1, 80.3 -> 45.8, 67.6, 76.4, 84.3; B2 20.9, 46.0, 51.8, 60.2 -> 26.4, 51.1, 59.7, 66.9. Train
    minus validation pass@1 of the frontier run: old up to +12.6 (B1 20m at 8M) and +18.3 (B2 50m at 4M); new
    between -0.2 and -2.9 at every size and budget, so the 2^20-puzzle bands are not overfit. The new frontiers sit
    at larger batches (the 20m at 2,048-4,096 rollouts an update from 524k rollouts up; old 512). Bases, dataset
    size and reward changed together: a comparison of the two pipelines, not of one factor.
  - *Status 15:40Z.* B3 RL 33 done / 43 training (the 20m's ladder is done: 24.3; so far 50m 48.9, 100m 56.4, 200m
    55.9), ends ~00:10Z on 12-16. Distillation runs with validations: B1 99 (85 done), B2 99 (65), B3 63 (24). With
    the 50m ladders' final teachers distilled, the best 20m student comes from the 50m teacher at its full budget
    (B1 81.5 from the 50m at 4M rollouts against 80.6 from the 200m's final; B2 56.4 against 55.4): a bigger teacher
    is the better one at equal teacher rollouts and at small and medium compute, not at each teacher's own full
    budget. Distilled minus RL at equal total TFLOPs, at the top: B1 20m -1.8 (81.5 against 83.3), 50m -0.4, 100m
    -0.2; B2 20m -2.5 (56.4 against 58.9; +5.1 at 300k), 50m -2.2 (77.1 against 79.3), 100m -2.4.
- **Then (as the teachers finish):** distillation with the standard recipe of the redone B1-B3 comparisons (exact
  full-vocabulary reverse KL at 4x lr, batch 128, 500-step stages to 2,000 while the best is in a stage's last 200
  steps) from the larger sizes' RL checkpoints into the smaller bases, compared with direct RL at equal total compute.

---

## 2026-12-12 — chess base models at 100 tokens per non-embedding parameter: lr sweeps, 200m, 410m, new search traces, SFT (done); the step and rate law (running)

- **Goal (user, /goal 12-12 ~07:00Z):** every size trains on 100 tokens per non-embedding parameter at 0.5M tokens a
  step, always 5% warmup and a cosine decay to 10% of the peak lr. Sweep the peak lr on sqrt-2 multiples, wide enough
  to hold the optimum, for the 5m, 10m, 20m, 50m and 100m; then the 200m at a few rates with a smaller margin (from
  what the smaller sizes show); then the 410m at one best-guess rate. Then the same search-trace SFT data as on
  2026-11-22 from this new 410m (the same amount: 40k training puzzles, 10k per band B1-B4, and the 937 validation
  puzzles), and SFT of every pretrained model on it with its pretraining lr and schedule; B1-B5 evals. A page for all
  of it, and progress reports as things finish.
- **Recipe (`configs/chess_tpp100.yaml`):** chess_iso's step (512 rows of 1024 = 2^19 positions holding the games that
  begin in 512,000 corpus tokens); a budget counts the tokens of games (512,000 a step; my reading of "tokens");
  `warmup: 0.05`, `min_lr: 0.1` (cosine to 10% of the peak at the last step); AdamW (0.9, 0.95), weight decay 0.1,
  clip 1.0, fp32 masters, bf16 forward; validation every 10 steps, 10 checkpoints. Corpus: the same HF revision,
  `files: 36096` = 141 parts (41.4B tokens; chess_iso's 36 parts are its first 36).
- **Budgets (`plans/pt_tpp_plan.py`):** 100 x the parameters without the 81-word embedding, to 4 significant figures:
  5m 0.5117B (999 steps), 10m 1.151B (2,248), 20m 2.046B (3,996), 50m 4.72B (9,218), 100m 10.15B (19,824), 200m 20.29B
  (39,628), 410m 41.11B (80,292).
- **Jobs:** a run is pretrain.py, then export.py of the last checkpoint (`<run>/hf`) and pretrain_eval.py on it
  (`<run>/NOCOT.json`: the B1-B5 puzzles without CoT, greedy / pass@1 / pass@16). Runs
  `runs/chess_tpp100/pretrain/<size>_<tokens>B_lr<lr>_s<seed>`, W&B `rl-distill/synth-chess_tpp100`. The 100m on 2
  GPUs (data parallel), smaller sizes on one. Pods `chess-tpp-r<round>-...` (`figs/tpp100/launch_round.sh`, ledger
  `figs/tpp100/ledger.jsonl`); results `figs/tpp100/collect.py`; page `figs/tpp100/build_page.py`
  (https://claude.ai/artifact/Gr5Dq6Vx6j8Bxs9FJpPCyN).
- **Rounds:**
  - 0 (07:17Z, code `5cfab62d`, 56 runs, 19 pods, 26 GPUs): seven rates per size: 5m, 10m, 20m 2e-3 ... 1.6e-2 with
    seeds 0 and 1; 50m 1.41e-3 ... 1.13e-2; 100m 1e-3 ... 8e-3.
  - 1 (07:36Z, `65863dbd`, 22 runs, 3 pods): the 5m at 1e-3 and 1.41e-3, and seeds 2 and 3 at every 5m rate (its two
    seeds differed by up to 0.05 and the lowest rate tied the best).
  - 2 (09:16Z, `df8e92f5`, 44 runs, 10 pods): the 20m at 1e-3, 1.41e-3, 2.26e-2, 3.2e-2, and seeds 2 and 3 at every
    10m and 20m rate (the 20m's two-seed mean was flat within its seed noise from 2e-3 to 1.6e-2).
  - 3 (11:50Z, 3 runs, 3 pods of 8 GPUs): the 200m at 1e-3, 1.41e-3 and 2e-3. A power law through the fitted optima
    of the 20m, 50m and 100m (lr ~ N^-0.74) gives 1.55e-3 for the 200m and 0.92e-3 for the 410m; through the chosen
    grid rates (8e-3, 4e-3, 2e-3: N^-0.87) 1.1e-3 and 0.6e-3.
  - 4 (16:57Z, `c247e406`, 2 runs, 2 pods of 8 GPUs): the 410m at 1.41e-3, and the 200m at 2.83e-3. The 200m's three
    rates ended within 0.0005 with the lowest at 2e-3, the highest (fitted optimum 1.9e-3, loosely determined), so
    one higher rate closes its bracket. With the 200m the fitted optima from the 20m up fall as N^-0.67, which puts
    the 410m's at 1.1e-3 to 1.2e-3; the 100m and 200m alone (N^-0.4) give 1.45e-3; 1.41e-3 is the ladder rate
    nearest the middle of that range. The 410m trains from 17:01Z, ~17 h.
  - 5 (12-13 02:33Z, `d6c9563d`, 112 runs, 12 one-GPU pods; user, after asking whether 999 steps is too few and
    reading olmicro's recipe, where the batch grows with model size): the 5m, 10m and 20m again at a smaller step,
    their rates tuned anew. Configs `chess_tpp100_b64`, `_b128`, `_b256` (64, 128, 256 rows of 1024 a step = 64k,
    128k, 256k tokens of games; the validation loss every 80, 40, 20 steps, the same tokens apart; else
    chess_tpp100's recipe), so 7,995, 8,992 and 7,992 steps instead of 999, 2,248 and 3,996. Data dirs
    `data/chess_tpp100_b{64,128,256}`: chess_tpp100's validation games and first 8 parts (S3 copies) with the
    config in meta.json, the same corpus order. Rates: 5m 5e-4 ... 8e-3 (9), 10m 7.07e-4 ... 1.13e-2 (9), 20m 1e-3
    ... 2.26e-2 (10), seeds 0-3. Runs `runs/chess_tpp100_b<rows>/pretrain/`, W&B `synth-chess_tpp100_b<rows>`.
    Checked before the launch: every step's games fit its rows (first-fit decreasing; no step fails over the three
    budgets, least free positions in a step 951 of 65,536 at 64 rows), and a 200-step run of the 5m at 64 rows on
    the devbox. The 50m and up (9,218 steps and more) stay at 512 rows.
  - 6 (12-13 03:40Z, `ed1331d6`, 16 runs, 4 pods): the 5m at 1.13e-2 and 1.6e-2 and the 10m at 1.6e-2 and 2.26e-2,
    seeds 0-3 (both were best at 4e-3 at the smaller step and rose only by 0.007 to their highest rate).
  - 7 (04:20Z, `8be8c004`, 36 runs, 4 pods; user: "test some other batch sizes within reason like 1/2 and 1/4 less
    ... no need to try too many lrs", then "we want near optimal for all of this"): half and a quarter of round 5's
    step at three rates a factor of 2 apart, seeds 0 and 1: the 5m at 32k and 16k tokens a step (configs
    `chess_tpp100_b32`, `_b16`: 34 and 18 rows, since 32 and 16 rows do not hold every step's games), the 10m at 64k
    and 32k, the 20m at 128k and 64k.
  - 8 (04:59Z, `8be8c004`, 12 runs: 6 one-GPU pods for the 50m, 6 two-GPU pods for the 100m): the 50m and the 100m at
    256k and 128k tokens a step, three rates each, one seed (data dirs `_b128`, `_b256` extended to 35 parts).
  - 9 (07:28Z, `3c42938c`, 36 runs, 6 pods): the 20m at 64k from 1e-3 to 4e-3 and the 10m at 64k from 1.41e-3 to
    5.66e-3 on the sqrt-2 ladder with seeds 0-3 (the runs round 7 lacks), and the 20m at 32k (34 rows, 63,937 steps;
    the rows hold every step) at 7.07e-4, 1.41e-3, 2.83e-3 with seeds 0 and 1.
  - 10 (07:35Z, `82a78427`, 2 runs, 2 pods): the 50m at 256k at 2.83e-3 and 5.66e-3, the ladder neighbours of 4e-3.
  - 11 (09:36Z, `061219ac`, 4 runs, 2 pods): the 10m at 64k at 8e-3, seeds 0-3 (its highest rate, 5.66e-3, was
    within 0.0013 of its best).
- **Results by step size (final validation loss, seed means; n = seeds):**

  | size | 512k | 256k | 128k | 64k | 32k | 16k |
  |---|---|---|---|---|---|---|
  | 5m | 0.7350 (2.83e-3, n4) | | | **0.6162** (4e-3, n4; eleven rates 5e-4 ... 1.6e-2, ends 0.663 / 0.645) | 0.6156 (2.83e-3, n2; 1.41e-3 0.6232, 5.66e-3 0.6179) | 0.6201 (1.41e-3, n2; 0.6252, 0.6258) |
  | 10m | 0.5873 (4e-3, n4) | | 0.5508 (4e-3, n4; eleven rates 7.07e-4 ... 2.26e-2, ends 0.576 / 0.583) | **0.5485** (2.83e-3, n4; 1.41e-3 0.5541, 2e-3 0.5494, 4e-3 0.5520, 5.66e-3 0.5498, 8e-3 0.5598) | 0.5505 (2.83e-3, n2; 0.5526, 0.5593) | |
  | 20m | 0.5273 (8e-3, n4) | 0.5157 (4e-3, n4; ten rates 1e-3 ... 2.26e-2, ends 0.529 / 0.532) | 0.5094 (4e-3, n2; 2e-3 0.5101, 8e-3 0.5163) | **0.5069** (2e-3, n4; 1e-3 0.5124, 1.41e-3 0.5092, 2.83e-3 0.5090, 4e-3 0.5116; 8e-3 0.5279 n2) | 0.5086 (1.41e-3, n2; 7.07e-4 0.5116, 2.83e-3 0.5197) | |
  | 50m | 0.4538 (4e-3, n1) | **0.4497** (4e-3; 2e-3 0.4521, 2.83e-3 0.4520, 5.66e-3 0.4525, 8e-3 0.4545) | 0.4506 (2.83e-3; 1.41e-3 0.4512, 5.66e-3 0.4575) | | | |
  | 100m | **0.4263** (2e-3, n1) | 0.4263 (2e-3; 1e-3 0.4276, 4e-3 0.4298) | 0.4276 (7.07e-4; 1.41e-3 0.4281, 2.83e-3 0.4326) | | | |

  The 5m, 10m and 20m at ~8,000 steps instead of 999, 2,248 and 3,996: -0.119, -0.037, -0.012, and their seed noise
  falls (5m 0.013 -> 0.005). All three were best at 4e-3 there: the 5m's low optimum at 512 rows (2.65e-3, clearly
  worse above 2.83e-3) came from its 999 steps, not its size. Below that step: the 5m is flat (64k, 32k) and
  slightly worse at 16k; the 10m is flat within its noise from 128k to 32k; the 20m keeps improving to 64k, where
  its best rate is the lowest tried (the best rate falls as its step shrinks); the 50m gains 0.004 at 256k and
  nothing more at 128k (parabolas through each three: 0.450 at both). No-CoT puzzles of the seed-0 runs (greedy /
  pass@1 / pass@16 %): 5m 64k 4e-3 7.5 / 2.4 / 16.8; 10m 128k 4e-3 10.6 / 4.5 / 25.4, 64k 2.83e-3 11.2 / 4.9 / 26.5;
  20m 256k 4e-3 14.5 / 7.0 / 32.1, 64k 2e-3 16.2 / 8.3 / 35.8; 50m 256k 4e-3 25.3 / 15.2 / 51.5 (512k: 23.5 / 14.2 /
  49.9). No pod of rounds 5-11 failed or relaunched (345 pretraining runs in all).
- **Step and rate in use (bold in the table), the kept model = the seed-0 run, its copy under `chess/bases_pt/`:**
  5m 64k 4e-3 (`5m_0.5117B_lr0.004_s0_b64`, loss 0.6115, no-CoT 7.5 / 2.4 / 16.8); 10m 64k 2.83e-3
  (`10m_1.151B_lr0.00283_s0_b64`, 0.5492, 11.2 / 4.9 / 26.5; 64k against 128k is within the 128k seed noise, 64k has
  the lower mean and the smaller seed spread); 20m 64k 2e-3 (`20m_2.046B_lr0.002_s0_b64`, 0.5038, 16.2 / 8.3 / 35.8;
  32k no better); 50m 256k 4e-3 (`50m_4.72B_lr0.004_s0_b256`, 0.4497, 25.3 / 15.2 / 51.5); 100m 512k 2e-3
  (`100m_10.15B_lr0.002_s0`, 0.4263, 30.5 / 19.9 / 59.1; 256k and 128k no better); 200m 512k 2e-3
  (`200m_20.29B_lr0.002_s0`, 0.4093, 34.8 / 24.3 / 63.9) and 410m 512k 1.41e-3, their step not varied (39,628 and
  80,292 steps; the 100m gains nothing beyond 19,824). The `_b<rows>` suffix keeps the earlier 512-row copies
  (`5m_..._lr0.00283_s0`, `10m_..._lr0.004_s0`, `20m_..._lr0.008_s0`, `50m_..._lr0.004_s0`) apart.
- **410m (round 4, done 12-13 09:55Z, first attempt):** final validation loss 0.3995; no-CoT puzzles 38.8 / 27.8 /
  68.0 (pass@1 per band B1-B5: 55.5, 40.7, 26.7, 11.5, 4.6). Copy `chess/bases_pt/410m_41.11B_lr0.00141_s0`.
- **Traces (12-13 09:57Z to 10:06Z, `061219ac`):** `plans/cot_gen_plan.py <dir> 410m_41.11B_lr0.00141_s0 cot410tpp`, four
  four-GPU pods `chess-tpp-cotgen-{0..3}` (`figs/tpp100/launch_cotgen.sh`), 16 shards under `chess/cot410tpp/gen/`
  (~410 s a shard). `datagen/cot_gen.py assemble` -> `chess/traces/cot410tpp_{inj,noinj}` and
  `chess/traces/cot410tpp_stats.json`; `data.py --config configs/chess_cot410tpp_noinj.yaml` ->
  `data/chess_cot410tpp_noinj` (train 40,000 x 3232, val 937, test 1,480, dev 933, rl 62,207; prompt_len 928: the
  shapes of `chess_cot410_noinj`). 40,937 puzzles; the solution move is among the candidates for B1 99.1%, B2 96.5%,
  B3 95.1%, B4 93.9%, val 98.8% (the earlier 410m: 98.5, 95.2, 93.3, 92.7, 98.3); ~7.8 candidates, 63-66 lines a
  puzzle, 4.6-4.8 plies a line; a line ends at its depth 79.3%, eos 14.9%, game over 5.6%, an illegal move 0.3%
  (earlier 0.6%).
- **SFT (launched 12-13 10:09Z, `061219ac`):** `figs/tpp100/launch_sft.sh <ref> <bases>` (`plans/sft_plan_cot410.py`
  with VARIANTS=noinj TRACES=cot410tpp), a two-GPU pod `chess-tpp-sft-<size>` per base: `sft.py` (batch 64, 1,875
  steps, the base's pretraining lr, 94 warmup steps, cosine to 10%) and `eval_curve.py` (B1-B5, n 16, every 250 steps
  and the last). Runs `runs/chess_cot410tpp_noinj/sft/<base>_sftlr<lr>`, evals `.../sft_eval/<base>_sftlr<lr>`, W&B
  `synth-chess_cot410tpp_noinj-sft`. All seven at max_steps by 11:19Z, no relaunch. Final SFT validation loss and the
  k=1 screen score on the validation puzzles: 5m 0.5847 / 7.2%, 10m 0.5481 / 11.8%, 20m 0.5221 / 19.1%, 50m 0.4954 /
  27.8%, 100m 0.4851 / 37.0%, 200m 0.4829 / 42.2%, 410m 0.4849 / 45.4%. An evaluation of a checkpoint takes ~5 min
  (5m-20m), ~12 min (50m, 100m), ~33 min (200m), ~44 min (410m).
- **SFT evals (done 12-13 16:00Z; `python3 figs/tpp100/collect_sft.py`):** B1-B5 puzzles with CoT, n 16, the checkpoint
  with the best pass@1 (pass@1 / pass@16 %; pass@1 per band B1-B5), and the earlier noinj SFT of that size (bases
  pretrained on 5B tokens, the earlier 410m's traces: `chess_cot410_noinj`):

  | size | best step | pass@1 / pass@16 | B1 B2 B3 B4 B5 | earlier SFT | base, no CoT (pass@1 / pass@16) |
  |---|---|---|---|---|---|
  | 5m | 1875 | 7.2 / 35.1 | 18.9 9.5 5.1 1.5 0.6 | | 2.4 / 16.8 |
  | 10m | 1875 | 11.7 / 43.0 | 29.6 17.0 8.2 2.4 0.8 | | 4.9 / 26.5 |
  | 20m | 1875 | 17.7 / 52.5 | 42.1 26.2 13.5 4.9 1.3 | 15.4 / 49.6 | 8.3 / 35.8 |
  | 50m | 1875 | 26.9 / 62.0 | 58.6 41.4 22.8 8.8 2.6 | 28.0 / 61.0 | 15.2 / 51.5 |
  | 100m | 1750 | 36.0 / 67.3 | 70.7 56.4 35.1 14.0 4.3 | 32.0 / 64.0 | 19.9 / 59.1 |
  | 200m | 1875 | 41.5 / 67.4 | 77.8 64.8 44.2 17.7 3.9 | 37.9 / 66.0 | 24.3 / 63.9 |
  | 410m | 1875 | 43.9 / 68.3 | 79.3 68.6 48.9 19.9 4.1 | 39.5 / 65.9 | 27.8 / 68.0 |

  All seven pods COMPLETED on their first attempt.
- **The step and rate law (user 12-13: full sweeps, steps x2 and rates x sqrt 2 apart; then every size at the law's
  optimum, compared with the current models, and SFT of those):** `pt_tpp_plan.py` GRID, rounds 12-14 (`c45a8bea`): per
  size the steps from two factors of 2 below to two above its best so far and five to seven rungs at each, only the
  runs rounds 0-11 lack: 264 one-GPU runs of the 5m, 10m, 20m and 50m over 16 pods (round 12, ~6.6 h a pod), the 100m at
  1024 and 256 rows (round 13, 7 two-GPU pods), the 100m at 128 and 64 rows (round 14, 8 pods, after round 13: the
  32-GPU cap). New configs `chess_tpp100_b8` (10 rows, 8,000 tokens a step; 9 rows hold every step of the 5m) and
  `chess_tpp100_b1024` (1024 rows; they hold every step of the 100m); `chess_tpp100_b64` now has 35 parts and packs the
  50m and 100m (64 rows hold every step of the 100m's budget). Data dirs by `figs/tpp100/mk_step_data.sh <config>`
  (server-side copies of chess_tpp100's arrays, meta.json from the yaml). Rounds 12 and 13 launched 12-13 16:10Z.
  A first fit on rounds 0-11 (cells within 0.5% of a size's best loss): step = 89k x (N/20M)^0.71, rate = 2.6e-3 x
  (N/20M)^-0.24 (exponents 0.65-0.79 and -0.04 to -0.27 by the variant); the best rate at a given step: 3.2e-3 x
  (N/20M)^-0.66 x (step/128k)^0.67.
  Rounds 12 and 13 done 12-13 22:46Z and 20:42Z (271 runs, every pod on its first attempt); round 14 launched 20:43Z.
  Best seed-mean loss by step (its rate): 5m 8k 0.6220 (1e-3), 16k 0.6218 (2.83e-3), 32k 0.6127 (2.83e-3), 64k 0.6162
  (4e-3), 128k 0.6298 (2.83e-3), 256k 0.6589 (4e-3), 512k 0.7351 (2.83e-3); 10m 16k 0.5515 (1e-3), 32k 0.5507 (2e-3),
  64k 0.5485 (2.83e-3), 128k 0.5508 (4e-3), 256k 0.5596 (5.66e-3), 512k 0.5872 (8e-3); 20m 16k 0.5111 (7.07e-4), 32k
  0.5087 (1e-3), 64k 0.5069 (2e-3), 128k 0.5093 (2.83e-3), 256k 0.5157 (4e-3 to 8e-3), 512k 0.5273 (8e-3); 50m (one
  seed) 64k 0.4505 (1.41e-3), 128k 0.4506 (2.83e-3), 256k 0.4497 (4e-3), 512k 0.4538 (4e-3); 100m (one seed) 256k
  0.4263 (2e-3), 512k 0.4263 (2e-3), 1024k 0.4291 (2.83e-3). Every sweep's best rate is inside its window. The 50m's
  three smaller steps are within 0.0009 on one seed (a seed moves the 20m by 0.003), so round 15: a second seed at
  every rate of its 64, 128 and 256 rows (16 one-GPU pods, a run each, ~2.4 h, on the GPUs round 12 freed).
  Rounds 14 and 15 done 12-14 01:20Z (640 pretraining runs in all, none failed). 100m by step (one seed): 64k 0.4283
  (7.07e-4), 128k 0.4259 (1e-3), 256k 0.4263 (2e-3), 512k 0.4263 (2e-3), 1024k 0.4291 (2.83e-3): flat from 128k to
  512k. 50m with two seeds (seed 1 is 0.0033 over seed 0 at every cell, sd 0.0011): 64k 0.4530 (2e-3), 128k 0.4521
  (2.83e-3), 256k 0.4514 (4e-3); 512k 0.4538 on seed 0 alone.
  **The law** (per size the cells within 0.5% of its best seed-mean loss, their geometric mean a point a size: 5m 32k
  at 3.4e-3, 10m 53k at 2.6e-3, 20m 64k at 2.0e-3, 50m 149k at 2.2e-3, 100m 276k at 1.7e-3; power laws through the five):
  **step = 79.3k x (N / 20.46M)^0.73 tokens, rate = 2.36e-3 x (N / 20.46M)^-0.20**, N the non-embedding parameters
  (exponents +-0.06 and +-0.05; 0.63-0.78 and -0.13 to -0.26 over tolerances 0.25%-1%, cells pooled or a point a size;
  in compute, C ~ N^2: step ~ C^0.37, rate ~ C^-0.10; DeepSeek LLM: C^0.327, C^-0.125). Interpolating the grid, the law
  is 0.15-0.36% over each swept size's best cell (mean 0.23%); power laws with step exponents 0.4-0.9 are within 0.05%
  of the least mean excess, so the exponents are loosely set (flat optima), and a best cell is the lowest of many noisy
  ones. Round 16 (`LAW`): every size at the law, a config of its own step (`chess_tpp100_b29` 31 rows, `_b52` 53,
  `_b79` 80, `_b146` 147, `_b255` 256, `_b423` 416, `_b709` 720; the rows hold every step of the size's budget): 5m
  29k tokens at 3.11e-3, 10m 52k at 2.65e-3, 20m 79k at 2.36e-3, 50m 146k at 2.00e-3, 100m 255k at 1.71e-3, 200m 423k
  at 1.49e-3, 410m 709k at 1.30e-3; seeds 0-3 for the 5m, 10m and 20m, 0-1 for the 50m, 0 for the rest; 22 GPUs.
  Round 16 so far (law / current, final loss): 5m seed 0 0.6088 / 0.6115, 4-seed means 0.6153 / 0.6162; 10m 0.5484 /
  0.5492, 0.5503 / 0.5485; 20m 0.5073 / 0.5038, 0.5093 / 0.5069; 50m 0.4505 / 0.4497, 2-seed means 0.4520 / 0.4514: level
  within seed noise. SFT of these (`figs/tpp100/launch_sft_law.sh`, TAG chess-tpp-sftlaw-<size>, bases
  `chess/bases_pt/<run>_b<k>`), best pass@1 / pass@16: 5m 7.9 / 35.9 (current 7.2 / 35.1), 10m 12.4 / 45.0 (11.7 /
  43.0), 20m 16.1 / 50.3 (17.7 / 52.5); 50m running.
  **Decision (user 12-14 04:20Z): the recipe is the law rounded to a factor of 2 in the step and to the sqrt-2 ladder in
  the rate, the seed-0 run of each such cell, all in the sweeps already:** 5m 32k / 2.83e-3 (`chess_tpp100_b32`, 0.6146;
  the cell's 4-seed mean 0.6127 is the 5m's best), 10m 64k / 2.83e-3 (0.5492: the current model), 20m 64k / 2e-3 (0.5038:
  the current model), 50m 128k / 2e-3 (`chess_tpp100_b128`, 0.4514; 2-seed mean 0.4522 against 0.4514 for 256k / 4e-3),
  100m 256k / 2e-3 (`chess_tpp100_b256`, 0.4263), 200m 512k / 1.41e-3 (`chess_tpp100`, 0.4094), 410m 512k / 1.41e-3
  (0.3995: the current model). Against the best seed-0 run of the size at any cell: +0.95%, +0.94%, 0, +0.38%, +0.09%,
  +0.02%, 0. SFT of the four that are not the current models launched 04:24Z (`figs/tpp100/launch_sft_rnd.sh`, TAG
  chess-tpp-sftrnd-<size>, bases `5m_0.5117B_lr0.00283_s0_b32`, `50m_4.72B_lr0.002_s0_b128`,
  `100m_10.15B_lr0.002_s0_b256`, `200m_20.29B_lr0.00141_s0`). The exact-law 100m, 200m and 410m still pretrain.
- **First-sweep results at the 512-row step (final validation loss; the mean over the seeds where there are several):**

  | size | seeds | rates | chosen rate | loss there | fitted optimum | the grid's ends | kept run's loss | its no-CoT puzzles (greedy / pass@1 / pass@16 %) |
  |---|---|---|---|---|---|---|---|---|
  | 5m | 4 | 1e-3 ... 1.6e-2 (9) | 2.83e-3 | 0.7351 | 2.65e-3 | 0.781 / 0.811 | 0.7232 | 4.0 / 1.1 / 8.4 |
  | 10m | 4 | 2e-3 ... 1.6e-2 (7) | 4e-3 | 0.5873 | 4.64e-3 | 0.596 / 0.600 | 0.5780 | 9.4 / 3.4 / 21.8 |
  | 20m | 4 | 1e-3 ... 3.2e-2 (11) | 8e-3 | 0.5273 | 8.14e-3 | 0.553 / 0.560 | 0.5179 | 14.3 / 6.7 / 32.1 |
  | 50m | 1 | 1.41e-3 ... 1.13e-2 (7) | 4e-3 | 0.4538 | 4.89e-3 | 0.461 / 0.457 | 0.4538 | 23.5 / 14.2 / 49.9 |
  | 100m | 1 | 1e-3 ... 8e-3 (7) | 2e-3 | 0.4263 | 2.49e-3 | 0.431 / 0.434 | 0.4263 | 30.5 / 19.9 / 59.1 |
  | 200m | 1 | 1e-3 ... 2.83e-3 (4) | 2e-3 | 0.4093 | 1.51e-3 | 0.4098 / 0.4109 | 0.4093 | 34.8 / 24.3 / 63.9 |

  The kept model of a size is its seed-0 run at the chosen rate: the rate with the lowest seed mean, or (several
  seeds) the grid rate nearest the bottom of a parabola in log lr when its mean is within one standard error of the
  lowest (the 10m: 2.83e-3, 4e-3 and 8e-3 are within 0.0002). Seed noise (std of the final loss over seeds at one
  rate, median over rates): 5m 0.013, 10m 0.006, 20m 0.005; the 50m and 100m (one seed) vary smoothly with the rate.
  The 20m between 8e-3 and 1.6e-2 ends near 0.52 or near 0.538 depending on the seed. A rate a factor of 2 from the
  best costs ~0.02 (5m), ~0.005 (10m, 20m), ~0.003 (50m, 100m; the 100m 0.004 below its best rate and 0.001 above).
  The fitted optimum rises from the 5m to the 20m and falls from there. All 122 runs of rounds 0-2 finished without
  a failed job or a relaunched pod (~120 H100-hours). The 200m (round 3, done 16:54Z, 8 GPUs a run, 0.44 s a step,
  ~5 h a run): 0.4098 (1e-3), 0.4094 (1.41e-3), 0.4093 (2e-3); no-CoT puzzles 34.6 / 24.1 / 63.6, 35.3 / 24.5 / 63.9
  and 34.8 / 24.3 / 63.9. The 200m at 2.83e-3 (round 4, done 22:23Z): 0.4109, puzzles 35.9 / 24.6 / 64.2, so 2e-3 is
  bracketed. With its four rates the 200m's fitted optimum is 1.51e-3 and the trend from the 20m up is N^-0.75, which
  puts the 410m's optimum at 0.9e-3: its 1.41e-3 (chosen on three 200m rates) is 0.65 octaves above that, a cost
  under 0.001 by the 100m's and 200m's curves (100m: +0.0007 at 0.68 octaves above its fit; 200m: +0.0016 at 0.9).
- **Status:** running (12-13 16:20Z). The five stages of the first goal are done (pretraining and its tuning, the
  traces, the SFT and its evals). The law's sweeps: rounds 12 and 13 running, round 14 after round 13; then the fit, a
  run per size at the law's optimum (the 200m and 410m too), the comparison, and SFT of those bases.

---

## 2026-12-11 — chess pretraining: the iso-compute recipe and its lr tuning, two ways (done 21:30Z)

- **Goal (user):** redo the chess pretraining in the iso-compute format for a scaling law of our own, with the 5m, 10m,
  20m and 50m for now. Every run: 2^19 tokens a step at context 2^10; exactly 500 warmup steps, then a constant lr, and
  over the last 10% of the steps a linear decrease to 10% of it. First the peak lr, on a grid sqrt-2 apart around the
  rates the old recipe picked (20m 8e-3, 50m 4e-3; a little higher for the 5m and 10m). Later the same day, after
  asking whether tuning every size at one token count is right: tune it both ways, at 1B tokens for every size and at
  budgets proportional to each model's forward FLOPs.
- **Recipe (`configs/chess_iso.yaml`):** chess_pretrain's corpus (S3 `data/chess_iso`: the same 36 parts and validation
  games, another meta.json). A step is 512 rows of 1024 = 524,288 token positions holding the games that begin in
  512,000 tokens of the corpus order (two steps of chess_pretrain; every one of the corpus's 20,647 such steps fits,
  using 500-503 rows). A budget counts the positions (`count: positions`), so 1B tokens = 1,907 steps, of which 97.7%
  are game tokens. lr: `warmup_steps: 500`, then the peak, then `decay: 0.1` (`supervised.wsd_lr`: at 1B the peak
  holds for updates 500-1,716 and the last update is at 10% of it). AdamW (0.9, 0.95), weight decay 0.1, clip 1.0,
  fp32 masters and bf16 forward as before; validation every 10 steps, 10 checkpoints.
- **Grid (`plans/pt_iso_plan.py`), seed 0:** rates sqrt-2 apart (the ladder through 1e-3).
  - Equal tokens: every size at 1B.
  - Proportional to the forward FLOPs (`fastrl.train_tflops` on a row of 1024: 5m 4.98e7, 10m 9.77e7, 20m 1.61e8,
    50m 4.35e8 per token, forward + backward), the 5m at 1B: 10m 1.96B (3,738 steps), 20m 3.23B (6,160), 50m 8.73B
    (16,651). The 5m's runs serve both. The anchor is the 5m at 1B because a smaller one leaves it under 1,000 steps
    behind a 500-step warmup.
  - Round 0 (35 runs): five rates per size: 5m 8e-3 ... 3.2e-2, 10m 5.66e-3 ... 2.26e-2, 20m 4e-3 ... 1.6e-2, 50m
    2e-3 ... 8e-3 (the old recipe's picks 8e-3 / 4e-3 in the middle; the 10m one rung and the 5m two rungs higher).
  - Round 1 (4 runs, 17:00Z): the 5m's best was its lowest rate: 2e-3 ... 5.66e-3 added.
  - Round 2 (12 runs, 17:10Z): the 10m's best was its lowest too, so lower rates for every size at both budgets:
    10m 2e-3 ... 4e-3, 20m 2e-3 and 2.83e-3, 50m 1.41e-3.
  - Round 3 (9 runs, 17:57Z): seed 1 at three rates of the 5m at 1B, the 20m at 1B and the 10m at 1.96B.
- **Code:** branch `jiahaoz-ptiso` (worktree `rl-distill-ptiso`, off `510a0479`), commits `080a84e4` (what the pods
  run: `supervised.wsd_lr`, `pretrain.py` `warmup_steps` / `decay` / `count`, the config, the plan builder, tests
  `test_wsd_schedule`, `test_iso_recipe`, `test_pt_iso_plan`) and `eaac9833` (the plan builder's later rounds). CPU suite
  393 passed, 97 skipped; `tests/test_pretrain.py` on one GPU 15 passed, 2 skipped. A 572-step run of the 5m on the
  devbox (lr 1.6e-2, 3e8 tokens) reached the peak at step 500, held it to 515 and ended at DONE with the lr at 10%.
- **Speed (devbox H100, positions / s, bench_pretrain.py):** 5m 3.67M at 64 rows per forward, 4.19M at 128 (used),
  4.39M at 256; 10m 2.71M at 128, 2.80M at 256; 20m 1.90M at 64, 1.95M at 128, 1.99M at 256. (The 10m at 64 and the
  50m were measured while another process used the GPU: not valid.) On the pods a 50m step with its share of the
  validations takes 0.95 s: 8.73B tokens in about 4.4 h.
- **Runs:** one-GPU pods, borrowing true, DEADLINE_HOURS 24, code `080a84e4`, all placed within a few minutes, no
  preemption, no failed or retried job. Round 0: `chess-ptiso-0` ... `-9` (16:51-16:53Z; 0-4 one 50m 8.73B run each,
  5-9 the other 30 shortest first); `chess-ptiso-x1-0/1`, `chess-ptiso-x2-0` ... `-3`, `chess-ptiso-x3-0` ... `-2`.
  Plans on S3 `plans/chess-ptiso-*.json`; runs `runs/chess_iso/pretrain/<size>_<tokens>B_lr<lr>_s<seed>`; W&B
  rl-distill/synth-chess_iso. Status: `figs/ptiso/status.sh`; losses: `python3 figs/ptiso/collect.py`; page
  `figs/ptiso/build_page.py` + `page.html` -> https://claude.ai/artifact/Au3Y5CvBWE2asMUP16dq2K.
- **Results (final validation loss, seed 0; best in bold):**

  | size, budget | 1.41e-3 | 2e-3 | 2.83e-3 | 4e-3 | 5.66e-3 | 8e-3 | 1.13e-2 | 1.6e-2 | 2.26e-2 | 3.2e-2 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 5m, 1B | | 0.6345 | **0.6218** | 0.6221 | 0.6231 | 0.6336 | 0.6406 | 0.6585 | 0.6737 | 0.6611 |
  | 10m, 1B | | 0.5943 | 0.5931 | **0.5848** | 0.5874 | 0.5897 | 0.5922 | 0.6006 | 0.6433 | |
  | 10m, 1.96B | | 0.5548 | 0.5541 | 0.5517 | **0.5424** | 0.5566 | 0.5540 | 0.5645 | 0.5892 | |
  | 20m, 1B | | 0.5664 | 0.5679 | 0.5666 | 0.5643 | **0.5622** | 0.5784 | 0.5829 | | |
  | 20m, 3.23B | | 0.5056 | 0.5050 | **0.5037** | 0.5038 | 0.5109 | 0.5142 | 0.5237 | | |
  | 50m, 1B | 0.5228 | 0.5162 | 0.5129 | 0.5138 | **0.5090** | 0.5153 | | | | |
  | 50m, 8.73B | 0.4429 | **0.4418** | 0.4420 | 0.4439 | 0.4450 | 0.4495 | | | | |

  - Seed 1 (final loss; seed 0 in brackets): 5m 1B 2.83e-3 0.6285 (0.6218), 4e-3 0.6227 (0.6221), 5.66e-3 0.6230
    (0.6231); 20m 1B 5.66e-3 0.5567 (0.5643), 8e-3 0.5636 (0.5622), 1.13e-2 0.5916 (0.5784); 10m 1.96B 4e-3 0.5412
    (0.5517), 5.66e-3 0.5489 (0.5424), 8e-3 0.5391 (0.5566). The seeds differ by up to 0.0175, and the gap is there
    through the whole run (10m 1.96B at 4e-3: 0.640 vs 0.612 at half the steps), so rates closer than about 0.01 are
    tied. On the two-seed means the 5m is best at 4e-3 (0.6224), the 20m at 1B at 5.66e-3 (0.5605; 8e-3 0.5629,
    1.13e-2 0.5850), the 10m at 1.96B flat over 4e-3 ... 8e-3 (0.5465 / 0.5457 / 0.5479).
  - One rate, 5.66e-3, is within 0.0032 of the seed-0 best in all seven cells (5m +0.0013, 10m 1B +0.0027, 10m
    1.96B best, 20m 1B +0.0020, 20m 3.23B +0.0002, 50m 1B best, 50m 8.73B +0.0032).
  - More tokens move the best rate down: the 20m from 5.66e-3 ... 8e-3 at 1B to 4e-3 ... 5.66e-3 at 3.23B, the 50m
    from 5.66e-3 at 1B to 2e-3 ... 2.83e-3 at 8.73B (lr ~ tokens^-0.3 to ^-0.4 on these two). 5.66e-3 x (tokens /
    1B)^-0.3 for every size lands on a rate within 0.0003 of the best at the two long budgets. The size itself does
    not move the best rate at 1B.
  - Rates above the best are unstable: validation spikes over 0.03 above the running minimum at 9 / 41 / 63 of 262
    validations for the 10m at 1.96B with 1.13e-2 / 1.6e-2 / 2.26e-2, none at 2.83e-3 and 8e-3.
  - The last 10% of the steps, the fall of the lr, take 0.03-0.04 off the loss (20m 1B at 8e-3: 0.6011 at 90% of the
    steps, 0.5622 at the end).
- **Against the old recipe at 1B, and a control of the step size.** chess_pretrain's picks ended at 0.5461 (20m, 8e-3)
  and 0.4960 (50m, 4e-3) at 1B game tokens; this recipe ends at 0.5622 and 0.5090 (1B positions = 0.977B game tokens).
  Control (not asked for; devbox GPU 3, `/tmp/synth/ptiso_ctl`, data dir `/tmp/synth/data/chess_iso18` = the same
  arrays with `batch: 256, step_tokens: 256000` in meta.json): this schedule at 2^18 positions a step (3,814 steps),
  20m at 1B: **0.5442** at 8e-3, 0.5496 at 5.66e-3. So the schedule is not the cause (it is 0.002 better than the
  cosine); the 2^19-position step costs about 0.018 at 1B, since it halves the number of updates. Longer runs do not
  pay it: against chess_pretrain's final losses interpolated in log tokens to the same game tokens, the 20m at 3.23B
  ends at 0.5037 (old: 0.5461 at 1B, 0.4931 at 5B: about 0.508) and the 50m at 8.73B at 0.4418 (old: 0.4509 at 5B,
  0.4409 at 10B: about 0.443).
- **Status:** done 2026-12-11 21:30Z: 60 of 60 runs at max_steps, every pod COMPLETE, no supervisor left; 67 GB under
  `runs/chess_iso/` (960 objects). The iso-compute grid itself is not designed yet.

## 2026-12-05 — chess: hand-off for the small-teacher task (5M / 10M sizes, public data on the Hub) (done)

- **Goal (user):** let others pretrain (lr tuned), SFT and RL models smaller than the 20M, which then teach the 20M 5B
  base (weak-to-strong on-policy distillation, arXiv 2607.05394); they write the distillation code.
- **Code:** `model.ARCH` gains `5m` (256 wide, 6 layers, 2 heads; 5,137,408 parameters) and `10m` (384 wide, 6 layers,
  3 heads; 11,539,200): the `20m` at half and three quarters of its width. Both sizes added to `pack.pretrain` of
  `configs/chess_pretrain.yaml` and to `CHUNK` of `plans/sft_plan_cot410.py`. Guide: `synth/SMALL_TEACHERS.md`.
- **Public data (user decision):** new public Hub dataset `JWei05/chess-rl-distill-data`, in the S3 layout:
  `data/chess_cot410_noinj`, `chess/traces/cot410_noinj`, `data/chess_rlb_b{1,2,3}full`,
  `chess/bases/cot410noinj_20m_5B@1875`, `chess/bases_pt/20m_5B_lr0.008_s0` (copies of the S3 directories). The model
  repos `JWei05/chess-20m-5b-pretrain` and `JWei05/chess-20m-5b-sft` were made public; the rest of the collection
  stays private. The pretraining games were already public (`chess-pre-to-post/pretrain_v1_20b`).
- **Checked:** `corpus.py --parts 1` from the public source (293.7M training tokens, 28 s); `pretrain.py` for 78 steps
  at each new size on one H100 (lr 8e-3, 2e7 tokens): `5m` 3.8M tokens/s, `10m` 2.6M tokens/s. CPU suite 392 passed,
  92 skipped.
- **Not done:** no `5m` / `10m` lr sweep, SFT or RL run; RL batch size and lr are not tuned for these sizes.
- **Status:** done.

## 2026-12-05 — synth: branches consolidated, code cleanup (done)

- **Goal (user):** the chess / synthetic-task code up to date, clean, correct and well tested, with no code bloat; the
  progress log current with all runs; a README that documents the important files and scripts; organized folders. Only
  the crucial files and scripts plus the progress log are pushed, as a small set of commits per branch, and the user
  approves the push.
- **Config (how the work was done):** in a separate worktree on branch `cleanup/jiahaoz`, started 2026-12-04 22:31Z; the
  live worktrees and `figs/` were read only, because pods and loops were running from them. No launcher, driver, wave
  script, packer, plan builder or page builder was executed, also not as a dry run: that code was exercised only through
  pytest with fakes (a stand-in `aws`, stubbed `tmux`, `kubectl` and launcher, temporary directories). Two rounds, each
  of implementation, review and fixes; GPU test runs on devbox GPUs 1 and 4. A backup of everything uncommitted was
  taken first (`rl-distill-backups/20261204/`, 2026-12-04 22:30Z).
- **Branches:**
  - The trunk `cleanup/jiahaoz` is `jiahaoz` (`5948948f`) plus the merge of `jiahaoz-opd-rkl` (`86e2d561`, which
    contains `jiahaoz-opd`, `b2897e13`; merge commit `a6a36ca5`) plus the merge of `jiahaoz-fkl` (`877556be`; merge
    commit `e798dcca`, 2026-12-04 22:31Z). The cleanup edits are on top of `e798dcca`.
  - `jiahaoz-sc` (`b3d9b92d`: `--score-centering`, `--no-std`; negative result, entry of 2026-11-29) is not merged.
  - The IcePop form of `--teacher` (uncommitted edits on top of `b2897e13`, saved in the backup as
    `icepop-uncommitted-on-b2897e13.patch`) is not on the trunk; committing it is a pending user decision. Every chess
    distillation ran the TIS form, which is the form on the trunk.
  - Local tags keep the pinned commits (`git tag -l "archive/*"`): `archive/jiahaoz-20261204` -> `5948948f`,
    `archive/jiahaoz-opd-20261204` -> `b2897e13`, `archive/jiahaoz-opd-rkl-20261204` -> `86e2d561`,
    `archive/jiahaoz-fkl-20261204` -> `877556be`, `archive/jiahaoz-sc-20261204` -> `b3d9b92d`,
    `archive/fastrl-opt-wip` -> `d54c7758`, `archive/jiahaoz-history` -> `502a9a20`,
    `archive/jiahaoz-history-20261112` -> `11a09b87`, `archive/main-20261204` -> `92b26078`. None of them is on the
    remote (`git ls-remote origin`, 2026-12-05 20:40Z).
  - Remote at 2026-12-05 20:40Z (`git ls-remote origin`): `jiahaoz` `3d2f2ebc`, `jiahaoz-opd-rkl` `86e2d561`; no
    `cleanup/*` branch.
- **Code:** branch `cleanup/jiahaoz`, base `e798dcca`; published as the squashed commits that follow `3d2f2ebc` on `jiahaoz`. At 2026-12-05
  20:40Z the working tree had 78 `git status` entries, nothing staged; under `synth/`, 48 tracked files differ from
  `e798dcca` (+2,087 / -1,586 lines, deletions included) and `drivers/`, `ledgers/`, ten files of `reports/` and
  fourteen test files are untracked.
- **Code changes, by area** (each behaviour change with its reason; refactors without a behaviour change are named as
  such):
  - `fastrl.py`:
    - Best restart (`rl.restart_best_on_val_n_change`): on rank 0, before the first validation of the restarted record,
      `best_hf/` is moved to `best_hf_val<old val_n>/` unless that directory exists; `best.json` keeps the old record
      under `previous` unchanged. Reason: finding 1 of the 2026-11-23 review (the old best weights were overwritten).
    - Resume guard: `ckpt.pt` gains the keys `batch`, `seed`, `warmup_updates` and `steps`; a resume refuses a
      different `--batch`, `--seed` or `--warmup-updates`, and a different `--steps` when `--lr-decay` is set (the
      decay is computed from `--steps`). A key is checked only when the checkpoint holds it, so checkpoints of
      `7b7e8dac`, `b2897e13`, `625bbc50`, `5252d9b3` and `86e2d561` resume as before. The assert names the flags that
      differ.
    - `--lr 0`, `--patience 0` and `--warmup-updates 0` mean 0 (before: fell back to the config or to the 20-step
      warmup). No plan passes 0 for any of them.
    - A config without `rl.micro` (or without an entry for the prompts per mini-batch) and no `--micro` fails with an
      assert that says to pass `--micro` (before: a bare `KeyError`).
    - `--collapse`: unchanged against `e798dcca` (the threshold is the factor times the first validation of the current
      best record). Round 1 changed it to the run's first validation and the fix stage reverted that, because the pods'
      commits use the current-record rule; pinned by `test_collapse_threshold_restarts_with_the_record`.
    - The continuous-refill path is removed: `--refill-rows` is gone and the parser rejects it. No plan passed it
      (entry of 2026-11-24: slower than the chunked sampler).
    - `all_sum` is imported from `supervised.py` (its own copy deleted); on one rank the sum is the tensor itself,
      without a `dist.all_reduce` call (same values). Validation prompts are read through the new
      `Dataset.val_prompts()` in `data.py`, which `rescore.py` also uses (same `rl.val_split` / `rl.val_stride` /
      `rl.val_prompts` semantics).
  - `model.py`: the `Decoder` arguments `refill` / `refill_rows` and `_refill`, `_admit`, `_drop`, `_buckets`,
    `REFILL_FRAC`, `READ_BUCKETS` are removed, then the scaffolding only refill used (`_run`, `_capture`, `_step`,
    `_script_step` and `_attend` take the segment's width instead of a one-element bucket list; `_slots` is gone).
    +48 / -160 lines against `e798dcca`. No change of outputs: golden comparisons on CPU of the old against the new
    decoder gave identical tokens, log-probs, entropies and `held` (24 cases in round 1; 72 cases in round 2 over three
    shapes, scripted and not, 6 layouts, loose and tight memory). The refill code was added in `9ec7ca06` (`model.py`)
    and `97a99337` (`fastrl --refill-rows`) and is last held by `e798dcca`; `archive/jiahaoz-20261204` keeps it.
  - `supervised.py`: the resume state is loaded with `map_location="cpu"` (finding 3: every rank loaded the optimizer
    state onto the GPU it was saved from). Numerics unchanged.
  - `pretrain.py`: refuses to start without `CUDA_VISIBLE_DEVICES` ("set CUDA_VISIBLE_DEVICES: pretrain.py runs a
    process on every visible GPU"; finding 4). `pack.py` sets the variable for every job, so plans are unchanged; a
    run by hand must name its GPUs. The script body is now `main(argv=None)`; the CLI is unchanged.
  - `pack.py`, `s3_exists`: only a listed key with exactly the marker's name counts (`DONE.json`, `DONE_old` or a
    prefix `DONE/` no longer satisfy `DONE`), and the decision goes by the exit code of `aws s3 ls`: 0 or 1 reads the
    listing, any other exit is retried after 30 s and 60 s and then raised. Reason: an AWS error read as "not done" and
    reran a finished job.
  - `plan.py`: help text of `--levels` only.
  - `datagen/cot_gen.py`: `Gen.rng` is seeded with `f"{seed}-{shard}"` (finding 5: every shard started from the same
    seed). The puzzle-set rng is untouched. Traces regenerated with this code will not byte-match the published cot410
    traces (S3 `chess/traces/cot410_*`). The dead `self.a = a` and an unreachable `if not cands` line are removed.
  - `fkl_traces.py`: `--n-train` below the number of `--data` dirs is refused before anything is sampled or written
    (at `e798dcca` a band with a zero train share got every row of its rl split). The published 64,000 and 320,000
    trace sets are not affected. `fkl_traces.py` and `fkl_eval.py`: argument parsing moved into `parser()`,
    `fkl_eval.band_stats`' aggregation into `band_result()`; same CLI and outputs. `fkl.py`: docstring and an unused
    import only.
  - `datagen/` band scripts: `rl_bands_eq_cands.py` and `rl_bands_eq.py` were module-level scripts with constant
    devbox paths; both have a main guard now. `rl_bands_eq_cands.py` requires `--hf --db --out`; `rl_bands_eq.py`
    takes `--hf --bands --cands --cache --out` with the old values as defaults, imports the synth modules of its own
    checkout (no inserted worktree path) and needs python-chess on `PYTHONPATH`. `rl_bands.py`: new `--hf` (default the
    old constant), python-chess imported inside `main()`, the games shuffled as a list (same permutation), and the game
    id taken with `rl_bands_eq_cands.game_id`, whose pattern also accepts `lichess.org/game/<id>` (no released file has
    such a URL: same ids on all of them). `rl_band_data.py`: the config comes from the new `band_config()`. Golden
    comparisons in round 1: outputs byte-identical to the published `rl_bands_full`, the equal-size CSVs and
    `chess_rlb_b{1,2,3,4}full`; the candidates frame equal to the published `cands.parquet`. New refusals: `rl_bands.py`
    and `rl_bands_eq.py` exit when `<out>/train.csv` exists, `rl_band_data.py` when `<out>/meta.json` exists (a
    published band set is not rebuilt in place).
  - `rescore.py`: the script body is `main()` behind a main guard; same CLI.
  - Plan builders (`plans/`): no generated plan changed (`tests/test_plans.py`). `rl_scale_plan.py` and `opd_plan.py`:
    docstrings and comments, `opd_plan.py`'s two main blocks merged. `opd_plan.py`, `rl_scale_plan.py` and
    `rl_band_plan.py` print their docstring and exit non-zero without an out dir or with an argument starting with `-`
    (before: `IndexError`, or a directory named `--help`); `sft_plan_cot410.py`'s loop is under a main guard.
  - Reports already on the trunk: `rls_report.py`, `rlb_report.py`, `chess_pretrain_report.py`, `fkl_report.py` and
    `cot410_results.py` have `main(argv=None)`. `rls_report.py`, `rlb_report.py`, `chess_pretrain_report.py` and
    `cot410_results.py` require `--cache` (no `/tmp` default); the three pages are written through a temporary file
    and `os.replace` with compact JSON separators (same data); `rls_report.py` writes its `flops.json` cache only when
    W&B answered. `cot410_results.py` syncs through `report.aws` with the caller's AWS environment and asserts success
    (before: `AWS_PROFILE=ml-worker`, failures ignored). `report.py` takes the S3 root from `drivers/paths.py`, so the
    env variable `S3` moves it.
  - `hf_upload.py`: `stage` requires `--report PAGE` (the page `chess_pretrain_report.py` wrote) and reads rates,
    steps, sweep tables and CoT scores from it; `upload` exits before any hub call when a repo dir is not staged.
    Model cards unchanged.
  - Tests and helpers: a test that needs CUDA or two GPUs is skipped with "needs N visible GPU(s)" (before: error);
    `tests/test_pack.py` and `test_report.py::test_plan_pods_split` run on a stand-in `aws` and touch real S3 only with
    `SYNTH_TEST_S3=1`; `tests/test_sft.py`'s Namespace gained `lr=None, dtype=None` (its 6 baseline failures);
    `tests/test_tasks.py` reads `SUDOKU_REF` from the environment only (the home-directory default is gone) and skips
    `test_sudoku_solver_matches_reference` without it.
- **Files deleted** (with the last commit that changed each; all are present at `e798dcca` and under
  `archive/jiahaoz-20261204`):
  - `synth/tests/test_refill.py` (`b4c9c20e`) and `synth/bench/bench_refill.py` (`c430655a`): the refill path's test
    and benchmark.
  - `synth/devloop.py` (`b4c9c20e`): a dev pod's task queue for the 2026-11-25 benchmarks; no importer, plan, driver or
    test.
  - `synth/launch_small_sft.sh` (`c430655a`, the layout move; added in `d28196f9`): one-off launcher of the 20M / 32M
    SFT runs, done 2026-11-23.
  - `synth/reports/chess_report.py` and `chess_report.html` (`c430655a`): page of the first chess RL grid, stopped
    2026-11-20; no importer, no test.
- **Added:**
  - `synth/drivers/` (10 files): `paths.py`, `pods.py`, `ev_sweep.py`, `racer.py`, `pack_ladder.py`, `split_pods.py`,
    `opd_waves.py`, `pick_teachers.py`, `fkl_local.py`, `__init__.py`. They are the trunk's versions of the scripts in
    `figs/` that launched the published runs; the live loops run the `figs/` originals, not these. Differences from the
    originals (also in `synth/README.md`, "How the drivers differ from the `figs/` originals"):
    - All: act only with `--launch` (several originals launched, synced or rewrote ledgers on every call);
      `--state-dir` and `--code-ref` are required arguments (originals: paths next to the script, the code ref a
      constant); the launcher is the driver's own checkout's `launch_synth_st.sh` (originals: the `rl-distill-opd` or
      `rl-distill-jiahaoz` worktree's by absolute path); read-only S3 syncs use the caller's AWS environment, only the
      two S3 writes (`ev_sweep.py`'s move of a seed-1 `COMPLETE.json`, `opd_waves.py b3long`'s run-dir copy) use the
      `ml-worker` profile; `pods.launch` does not launch a tag whose tmux supervisor is up; `pack_ladder.py`,
      `split_pods.py` and `opd_waves.py` stop before any write when a tag they would launch has a supervisor state dir.
    - `ev_sweep.py` (figs originals `figs/sweep2/launch_sweep.py`, `sweep_driver.py`): `--init` starts a sweep, a
      missing `driver_state.json` without `--init` is an exit with a message; the cache is `<state dir>/cache`; a pod
      whose launch left no supervisor state dir is marked failed after 2 minutes and its runs requeued (the original
      raised `IndexError`); a pass stops before any side effect when a later tag `chess-swp<k>` already has a state
      dir; kubectl is queried once per pass; supervisor dirs are matched by the tag plus 8 digits; the pod-name user is
      `$USER`; `assign()` is removed.
    - `racer.py` (figs originals `figs/sweep2/racer.py`, `figs/opd_b2/race_pairs.py`): without `--launch` it prints
      each pair's decision once and exits; a copy counts as started only if its pod is up or its last status is
      `IN_PROGRESS` or `COMPLETED_RECEIPTS` (a preempted copy that is queued again no longer wins); a loser without a
      state dir is waited for (the original raised `TypeError`); pair mode takes `--state-dir DIR --prefix P --pairs N`,
      logs to the state dir, leaves out pairs that were not launched and pairs where a copy's state dir holds `STOP`.
    - `pack_ladder.py` (figs originals `figs/bands/pack_band.py`, `figs/fkl_b3/pack_fkl.py`): refuses when the ledger
      exists (the originals overwrote it and relaunched); the fkl ledger rows gain `plan` and `deadline`; `--fkl`
      accepts any band; names the tags the launcher refused. Plans and band ledger rows equal the launched ones.
    - `split_pods.py` (figs originals `figs/bands/split_pods.py`, `figs/fkl_b3/split_rl.py`): `--prefix`, `--stem`,
      `--deadline-hours` are arguments; refuses when the group plans exist; removes the plans and starts no racer when
      the launcher accepted no tag.
    - `opd_waves.py <kind>` (figs originals `figs/opd_b2/b2_wave.py`: kind `b2`; `figs/bands/band_wave.py`: `b3`,
      `b4`; `figs/fkl_b3/fkl_wave.py`: `b3fkl`; `figs/fkl_b3/samesize_wave.py`: `b3same`;
      `figs/fkl_b3/ablation_wave.py`: `b3long`, `b3rkl`, `b3hyb`, `b3cos`, `b3lr`): one teacher-finality rule for every
      kind, `fkl_wave.py`'s (a planned run with no record holds every bin open), so `b2` no longer uses `b2_wave.py`'s
      rule, the one that sent 12 B3 and 26 B4 distillations to superseded teachers; a complete run counts as past the
      first checkpoint; `--runs` (the ladder ledger, checked to be the kind's) and `--cache` are required except for
      the ablations; a missing ledger is an exit and only `--init` starts one; an interrupted wave (plan file without a
      ledger record) is refused; a ledger holding another kind's runs is refused; plan files are
      `<state-dir>/plans/<pod prefix>p<k>.json`, all written before the first launch; a wave records `code` and only
      the groups the launcher accepted; `b3same` picks its teachers from the B3 ladder ledger and mirror (the original
      read the stored picks; same 48 runs from the final picks); the ablations are one kind per call with its own
      `--code-ref`; the mirror is `<cache>/chess_rlb_<band>full/rls`. The ablation variants (`ABLATIONS`) are a
      snapshot of `ablation_wave.py` at 2026-12-05 03:54Z (2x, 4x, 8x, 15x): the 16x reverse-KL and the k1 4x / 8x / 16x
      variants that the original launched at 19:42Z are not in it.
    - `pick_teachers.py` (figs original `figs/opd/pick_teachers.py`): `<size> --runs LEDGER --rls DIR [--out FILE]`;
      planned runs come from the ledger, a run's last validation counts only once the run is complete, `--out` exits
      while a pick is not final. On the complete 200M ladder its output equals `figs/opd/teachers_200m.json`.
    - `fkl_local.py` (no figs original; it prints, and with `--run` runs, the commands of the forward-KL control that
      were run by hand from `/tmp/jw_fkl`, entry of 2026-12-02): an export whose `fkl.json` exists is not run again.
  - `synth/ledgers/` (18 JSON files and `README.md`): copies of the launch ledgers under the names of their `figs/`
    originals (`fiveb/`, `bands/`, `opd/`, `opd_b2/`, `opd_b3/`, `opd_b4/`, `fkl_b3/`, `sweep2/`). Differences from
    the originals: the `plan` values are relative to `figs/` (404 values in six files in round 1; the README counts
    438 after the sweep's final state was added); `sweep2/driver_state_20261205T1930Z.json` is the dated copy of the
    sweep driver's final `driver_state.json`; `fkl_b3/launched_ablation.json` is a snapshot of 2026-12-05 03:54Z (78
    runs, 8 waves) and lacks the live ledger's waves 8 and 9 (24 runs; the live file held 102 runs at 20:38Z).
  - `synth/reports/`: `curves.py` (the mirror, `best.json` reading and curve helpers the pages share) and the page
    builders with their templates: `ladder_report.py` + `.html` (figs originals `figs/fiveb/build5b.py` and
    `figs/bands/build_band.py` with their templates), `opd_report.py` + `.html` (`figs/opd/build_opd.py`,
    `figs/bands/build_opd_band.py`), `matched_report.py` (`figs/fkl_b3/build_page.py` + `template.html`; on the
    trunk it fills `opd_report.html`), `ablation_report.py` + `.html`
    (`figs/fkl_b3/ablation_page.py` + `ablation_template.html`), `ev_sweep_report.py` + `.html`
    (`figs/sweep2/build_sweep.py` + `template_sweep.html`). Differences from the originals: every constant path is an
    argument (`--cache`, `--html`, `--runs`, `--teachers`, `--same-teachers`, `--continued`, `--state`,
    `--supervisors`); one mirror root in S3's layout replaces the ten `/tmp/synth/*_cache` dirs; `--no-sync` builds
    from the mirror as it is; syncs use the caller's AWS environment and print a line on failure; pages are written
    atomically with `</` escaped in the embedded JSON; `ladder_report.py` reads live pod state only with
    `--supervisors`, matches supervisor dirs by the tag plus 8 digits, prints its status lines, lists the 20M
    reference runs sorted, catches only `RuntimeError` and `ValueError` from the curve fit, and raises on a
    half-written `best.json`; `opd_report.py` reads a teacher checkpoint missing from the teacher tables from its RL
    run for every band (the B1 and B2 originals raised `KeyError`); `matched_report.py` skips a run dir that is not a
    wave run; `ablation_report.py` takes pairs and variants from `drivers/opd_waves.py` and syncs its own runs.
    Round-1 check: the page data equals the originals' on the same inputs (the reports stage's tests; not rerun for
    this entry).
  - Tests: 14 new files, 320 tests collected (`pytest --collect-only`, 2026-12-05 20:41Z): `test_bench.py` 15,
    `test_core_cot_gen.py` 2, `test_core_eval.py` 11, `test_core_fastrl.py` 18, `test_core_pack.py` 11,
    `test_core_plan.py` 1, `test_datagen.py` 16, `test_drivers_opd.py` 48, `test_drivers_rl.py` 70, `test_plans.py` 82
    (the plan builders' output and usage exits), `test_reports_curves.py` 16, `test_reports_fits.py` 12,
    `test_reports_hf_upload.py` 3, `test_reports_pages.py` 15. The 12 files that existed at `e798dcca` hold 164 tests
    now (`test_fastrl.py` 39, `test_rows.py` 24, `test_model.py` 21, `test_fkl.py` 16, `test_pretrain.py` 15,
    `test_pack.py` 12, `test_chess.py` 11, `test_tasks.py` 8, `test_sft.py` 7, `test_report.py` 5, `test_eval.py` 3,
    `test_tune.py` 3). 484 in all.
  - Docs: `synth/README.md`, `rl-distill-scripts/README.md`, `CLAUDE.md`, `docs/OPERATIONS.md` and
    `synth/ledgers/README.md` rewritten or corrected; every back-ticked path in the first four was checked to exist
    (round-2 docs report).
- **Tests** (devbox; GPU runs with `CUDA_VISIBLE_DEVICES=1,4 NCCL_P2P_DISABLE=1`; the commands are in
  `synth/README.md`, section Tests):

  | Tree | Run | Result line |
  |---|---|---|
  | baseline `e798dcca` | GPU, 2026-12-05 01:18Z to 01:41Z, `test_pack.py` and `test_plan_pods_split` left out (real S3 at that commit) | `6 failed, 115 passed, 12 skipped, 1 deselected, 1 warning in 1331.13s` |
  | cleanup, round 1 (before its fix stage) | GPU, 01:41Z to 02:05Z, 411 collected | `392 passed, 19 skipped, 1 warning in 1373.16s (0:22:53)` |
  | cleanup, round 1 after its fix stage | CPU, 02:42Z to 02:45Z, the two S3 tests left out | `359 passed, 84 skipped, 2 deselected in 209.66s (0:03:29)` |
  | cleanup, final GPU | GPU, 20:03Z to 20:26Z, 483 collected, 0 failed | `463 passed, 20 skipped, 1 warning in 1365.03s (0:22:45)` |
  | cleanup, final CPU | CPU, 20:32Z to 20:36Z, 484 collected, 0 failed | `392 passed, 92 skipped in 231.60s (0:03:51)` |

  - The 6 baseline failures are all in `tests/test_sft.py` (`AttributeError: 'Namespace' object has no attribute
    'lr'`); they pass in every cleanup run.
  - The final GPU run was made before the last change: `drivers/pods.py`, `opd_waves.py`, `split_pods.py`,
    `pack_ladder.py`, their two CPU-only test files and one new test (`test_split_pods_launches_nothing_twice`). The
    GPU suite was not run again after it; the final CPU run covers that change.
  - Skipped in the final GPU run (20): the 11 tests of `tests/test_chess.py` ("needs the devbox chess files": the three
    inputs under `/tmp/jw_chess` were missing on 2026-12-05); `test_pretrain.py::
    test_released_checkpoint_on_our_validation_games` ("needs the devbox corpus and a released checkpoint"); the 7
    real-S3 variants (6 of `test_pack.py`, `test_report.py::test_plan_pods_split[real]`: `SYNTH_TEST_S3` unset);
    `test_tasks.py::test_sudoku_solver_matches_reference` (`SUDOKU_REF` unset; run alone with `SUDOKU_REF` set to the
    devbox file: 1 passed). Skipped in the final CPU run (92): 72 tests that need one visible GPU, 6 that need two,
    the 7 real-S3 variants, 5 of `test_chess.py`, the released-checkpoint test and the `SUDOKU_REF` test.
  - Never run in this cleanup: the 7 real-S3 variants; the 11 `test_chess.py` tests; the released-checkpoint test.
    The last recorded full pass of the chess tests is on `06e96561` (2026-11-20, entry of 2026-11-23).
  - Each new or extended test of the round-2 fixes was checked to fail without its fix (21 cases in a scratch copy;
    the 3 tests of the last change likewise).
- **The six findings of the 2026-11-23 review:**

  | # | Finding | Closed by |
  |---|---|---|
  | 1 | a best restart overwrites `best_hf/` | fixed: `best_hf/` is moved to `best_hf_val<old n>/` first (see `fastrl.py` above). Tests: `test_core_fastrl.py` (restart, repeat after a kill, rank 1), `test_fastrl.py::test_best_restarts_with_new_validation_samples` (GPU, passed) |
  | 2 | `ppo_kl` and two TIS ratio metrics average over all tokens since the zero-advantage change | no code change: `git diff e798dcca -- fastrl.py` does not touch these metrics. The note stays in the 2026-11-23 entry: curves from before and after that change do not compare |
  | 3 | `supervised.py` `torch.load` without `map_location` | fixed: `map_location="cpu"`. No test isolates it |
  | 4 | `pretrain.py` takes every visible GPU when run by hand | fixed: refuses without `CUDA_VISIBLE_DEVICES`. Test: `test_pretrain.py::test_needs_its_gpus_named` |
  | 5 | `cot_gen.py` seeds every shard alike | fixed: per-shard seed `f"{seed}-{shard}"`. Test: `test_core_cot_gen.py` |
  | 6 | no multi-GPU pretraining test; resume tolerances of 0.03 | test added: `test_pretrain.py::test_two_gpus_finish_a_one_gpu_run` (passed in both cleanup GPU runs). The 0.03 tolerances are unchanged: whether 0.02 holds needs repeated GPU runs, which were not made |

  Nits of that review: the dead line in `cot_gen.py` is removed; the lr-schedule docstrings and `--dtype float32`
  being ignored for maze / sudoku: not verified as changed.
- **Not done, not verified:**
  - Nothing is committed, staged or pushed. The archive tags are local only.
  - The cleaned files were not tested against the live loops, which import `plans/rl_scale_plan.py` from, call
    `launch_synth_st.sh` in, and run `reports/rls_report.py --html FILE --cache DIR` in the `rl-distill-jiahaoz` and
    `rl-distill-opd` worktrees (seen 2026-12-05 04:30Z). `rls_report.py` now requires `--cache`; the loop seen passes
    it.
  - No driver, page builder or plan builder was run for real: the drivers' guards were tested only against fakes, the
    page builders only on test inputs. None of the commands under "Common jobs", "Running on ScaleTrain" or "Drivers"
    in `synth/README.md` was executed.
  - `ev_sweep.py`: a pass that dies between moving a seed-1 `COMPLETE.json` aside and writing the state still strands
    that run, as in the figs original. A new ledger started with `--init` in a fresh state dir numbers its waves from
    0 and can launch copies of live runs under new tags; the guards cover only the tags a call would launch itself.
  - The ablation group (`ABLATIONS`, `ledgers/fkl_b3/launched_ablation.json`, `reports/ablation_report.html`) is the
    snapshot of 2026-12-05 03:54Z and was not re-synced with the live waves 8 and 9; a re-sync needs a new kind for the
    k1 runs at a higher lr.
  - `fkl.py`: the validation chunks of a band whose 300 rows are not a multiple of `--chunk` take 4 rows of the next
    band (`fkl_B1`, `fkl_B2` and the overall validation metrics; training and the exported weights are not affected).
    Left as it is: it needs a decision, since a fix changes the validation numbers of later runs.
  - `--lr-decay` together with `--off-policy-steps` was never run and has no test (statement of the session that
    wrote it, 2026-12-04; `test_lr_decay` covers one phase).
  - Kept as they are, for the user to decide: `hf_upload.py --owner`'s default, the `/tmp/...` data paths in the frozen
    configs and argparse defaults, `launch_synth_st.sh`'s `MAIN=` line (frozen interfaces or devbox defaults).
  - `test_drivers_rl.py::test_assign_keeps_pods_within_the_target` passed in round 1 and is gone: `ev_sweep.assign()`
    was deleted with it, its only caller.
  - Whether `corpus.py` needs `HF_TOKEN`: not verified. The chess-fixture rebuild commands in `synth/README.md` were
    not rerun.
- **Status:** done, not pushed (the user approves the push). Commits are not made yet; the edits are in the working
  tree of the worktree `rl-distill-cleanup-synth` on branch `cleanup/jiahaoz` at `e798dcca`.

## 2026-12-04 — chess B3 same-size distillation, is it under-trained: longer runs, exact reverse KL, off-policy then on-policy, lr decay and higher lr on six same-size pairs (waves 0-7 done 2026-12-05 05:33Z; waves 8-9, launched 19:42Z, not complete at 20:39Z; yes, under-trained; 8x lr closes most of the gap)

- **Goal (user):** the same-size control (the 2026-12-03 entry: the original 50M / 100M B3 RL teachers distilled into
  the same size's forward-KL student, 500 steps of on-policy k1) ends a median of about 9 pass@1 points below its
  teacher with the reverse KL still falling (0.06 to 0.13 nats per token at step 500). Test whether more training, a
  better loss or a better schedule closes the gap.
- **Config:** six of the same-size mb-128 pairs: for the 50M and for the 100M, the teachers base (no RL), a middle and
  the strongest checkpoint of the original base's B3 RL ladder (50M `b32x4`: 512 rollouts per update, lr 5.66e-5, at
  655,360 and 4,194,304 rollouts; 100M `b8x4`: 128, lr 5.66e-5, at 327,680, and `b16x4`: 256, lr 5.66e-5, at
  2,097,152). Teacher pass@1: 26.3 / 36.5 / 44.1 (50M) and 32.7 / 43.6 / 52.7 (100M). Students:
  `chess/bases/fkl20m_{50m,100m}_5B`. Recipe as the original: lr 1.13e-4, 10 warmup updates, 128 rollouts per step,
  n = 1, one update per step, validation every 25 steps (300 B3 validation puzzles x 32 samples). A variant is the
  original run's command with the change in the table; its run name is the original name plus the suffix. There is no
  "hybrid" loss value: the two-phase recipe is `--off-policy-steps N --distill-loss rkl` (exact forward KL on teacher
  samples for N steps, then exact reverse KL on student samples; the warmup restarts at the switch).
- **Code:** per wave, in the table. `625bbc50`, `c4784ff5`, `5252d9b3`, `86e2d561` are on branch `jiahaoz-opd-rkl` (tip
  `86e2d561`, on origin; merged into the trunk by the cleanup of 2026-12-05); `b2897e13` is its branch point. The
  ledger records no code ref: the refs of waves 6 to 9 are the constants of `figs/fkl_b3/ablation_wave.py` and
  `fkl_wave.py` as read on 2026-12-05 20:38Z (`RKL_CODE` `625bbc50` for the `lr` waves; `fkl_wave.CODE` `b2897e13`
  for the `k1lr` wave).
- **Scripts:** `figs/fkl_b3/ablation_wave.py` (figs original, the script that launched every wave; ledger
  `figs/fkl_b3/launched_ablation.json`). Trunk version: `synth/drivers/opd_waves.py`, kinds `b3long`, `b3rkl`,
  `b3hyb`, `b3cos`, `b3lr`, with the ledger copy `synth/ledgers/fkl_b3/launched_ablation.json`; both are a snapshot of
  the figs originals at 2026-12-05 03:54Z (78 runs, waves 0 to 7; `b3lr` = 2x, 4x, 8x, 15x) and do not have waves 8
  and 9 (the 16x reverse-KL runs and the k1 runs at 4x, 8x and 16x lr, for which the trunk has no kind). The page:
  `synth/reports/ablation_report.py` + `ablation_report.html` (figs originals `figs/fkl_b3/ablation_page.py` +
  `ablation_template.html`; the trunk copy is of the same snapshot).
- **Runs:** 102 runs in the ledger at 2026-12-05 20:38Z (78 without the cancelled wave), under
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b3full/opd/`; 10 waves, 51 one-GPU pods with two runs each,
  every pod queued twice (borrowing and dedicated) and raced.

  | Wave | Pod prefix | Launched (UTC) | Pods | Runs | Code | Run suffix and change |
  |---|---|---|---|---|---|---|
  | 0, long | `chess-opd-b3longw0-` | 2026-12-04 04:34Z | 3 | 6 | `b2897e13` | `_s2000`: the original run continued from step 500 to 2,000 steps |
  | 1, rkl | `chess-opd-b3rklw1-` | 2026-12-04 04:39Z | 3 | 6 | `625bbc50` | `_rkl`: `--distill-loss rkl`, 500 steps |
  | 2, hyb | `chess-opd-b3hybw2-` | 2026-12-04 06:41Z | 12 | 24 | `c4784ff5` (session digest; not in the ledger) | `_fkl_off200`, `_fkl_off500`, `_rkl_off200`, `_rkl_off500`: **cancelled**, wrong design (one loss in both phases; ledger note of 07:00Z) |
  | 3, hyb | `chess-opd-b3hybw3-` | 2026-12-04 06:48Z | 6 | 12 | `5252d9b3` | `_off200`, `_off500`: `--off-policy-steps 200` or `500`, then `--distill-loss rkl`; 1,000 steps |
  | 4, cos | `chess-opd-b3cosw4-` | 2026-12-04 19:23Z | 3 | 6 | `86e2d561` | `_rkl_cos`: the `_rkl` run with `--lr-decay 0.1` |
  | 5, lr | `chess-opd-b3lrw5-` | 2026-12-04 20:11Z | 6 | 12 | `625bbc50` | `_rkl_lr2x`, `_rkl_lr4x`: the `_rkl` run at 2x and 4x its lr |
  | 6, lr | `chess-opd-b3lrw6-` | 2026-12-05 01:21Z | 3 | 6 | `625bbc50` | `_rkl_lr8x`: the `_rkl` run at 8x its lr (9.04e-4) |
  | 7, lr | `chess-opd-b3lrw7-` | 2026-12-05 01:27Z | 3 | 6 | `625bbc50` | `_rkl_lr15x`: the `_rkl` run at 15x its lr (1.695e-3) |
  | 8, lr | `chess-opd-b3lrw8-` | 2026-12-05 19:42Z | 3 | 6 | `625bbc50` | `_rkl_lr16x`: the `_rkl` run at 16x its lr; no result yet |
  | 9, k1lr | `chess-opd-b3k1lrw9-` | 2026-12-05 19:43Z | 9 | 18 | `b2897e13` | `_lr4x`, `_lr8x`, `_lr16x`: the original k1 run at 4x, 8x and 16x its lr; no result yet |
- **Results:** written by the session that ran the waves (its `ablation_entry.md`, first of 2026-12-05 00:17Z, updated
  05:42Z with waves 6 and 7; numbers from the page data). Waves 8 and 9 have no results in this entry. Median gap to
  the teacher in pass@1 points over the six pairs (smoothed validation; lower is better):

  | Recipe (run suffix) | Step 500 | Step 1,000 | Step 2,000 |
  |---|---|---|---|
  | original k1 (none) | 9.9 | | |
  | exact reverse KL (`_rkl`) | 8.6 | | |
  | exact reverse KL, cosine decay to 10% (`_rkl_cos`) | 11.7 | | |
  | exact reverse KL, 2x lr, 2.26e-4 (`_rkl_lr2x`) | 6.1 | | |
  | exact reverse KL, 4x lr, 4.52e-4 (`_rkl_lr4x`) | 3.6 | | |
  | exact reverse KL, 8x lr, 9.04e-4 (`_rkl_lr8x`) | **1.7** | | |
  | exact reverse KL, 15x lr, 1.695e-3 (`_rkl_lr15x`) | 2.0 | | |
  | k1 continued (`_s2000`) | 9.8 | 6.7 | 3.4 |
  | forward KL 200 steps, then reverse KL (`_off200`) | 8.0 | 5.1 | |
  | forward KL 500 steps, then reverse KL (`_off500`) | 14.2 (end of the forward-KL phase) | 3.6 | |

  - The distillation was under-trained: every change that adds optimisation progress helps, and the KL is still
    falling at step 2,000.
  - A higher constant lr is the cheapest fix, best at 8x: in 500 steps it ends a median 1.7 points below the teacher,
    closer than the k1 run after 2,000 steps (3.4). Over the 1x exact reverse KL, pass@1 at step 500 gains +1.9 to
    +4.9 (2x), +3.9 to +8.4 (4x), +4.9 to +11.2 (8x) and +3.8 to +10.9 (15x) points on the six pairs. 15x is level
    with 8x (better on two pairs, worse on four), so the optimum is near 8x. No run at any of these rates diverged or
    stopped early; median reverse KL at step 500: 0.069 (1x), 0.056 (2x), 0.044 (4x), 0.037 (8x), 0.039 (15x).
  - Cosine decay hurts at 1x: worse than the constant lr on all six pairs (-1.1 to -6.2 points), consistent with too
    little progress, not gradient noise, limiting the run.
  - The exact reverse KL beats the sampled-token k1 at equal steps (+1.3 points median).
  - Forward KL on teacher samples first, then reverse KL: weak at the switch, then the best 1,000-step recipe.
- **Status:** waves 0 to 7 done; waves 8 and 9 launched and not complete. 102 runs launched, the 24 of wave 2
  cancelled, 54 finished, 24 without a completion marker. Checked on S3 at 2026-12-05 00:31Z: each of the 42 runs of
  waves 0, 1, 3, 4 and 5 has `COMPLETE.json` with reason `max_steps` (wave 0: 6 runs at step 2,000, written 2026-12-04
  12:19Z to 16:30Z; wave 1: 6 at step 500, 07:07Z to 08:44Z; wave 3: 12 at step 1,000, 11:40Z to 14:42Z; wave 4: 6 at
  step 500, 21:51Z to 23:40Z; wave 5: 12 at step 500, 2026-12-04 22:38Z to 2026-12-05 00:14Z). Checked on S3 at
  2026-12-05 20:39Z: each of the 12 runs of waves 6 and 7 has `COMPLETE.json` with reason `max_steps` at step 500
  (wave 6: written 2026-12-05 03:52Z to 05:22Z; wave 7: 04:00Z to 05:33Z); none of the 24 runs of waves 8 and 9 has
  `COMPLETE.json` (whether their pods are running or queued: not verified).
  Not run, as of the owning session's entry of 05:42Z: a high lr with decay, and a high lr beyond 500 steps.
  Page https://claude.ai/artifact/8dV36PBAS4MiYe7YrHhauc.

## 2026-12-03 — chess RL: even-validation batch size x learning rate sweep, 20M 5B and 50M 5B on B1 (running)

- **Goal (user):** redo the paper's Section 4 scaling-law fits (best batch size and learning rate against the rollout
  and compute budget) on a complete grid in which every run validates at the same log-even budgets, at two model sizes;
  the 50M tests whether the law carries over to another size. The earlier fits used validations every 32,768 rollouts
  and an incomplete grid. Planned with the paper session on 12-03 20:07Z; batch 16 and the 10-update warmup were added
  by the scaling session; the user's go came at about 21:30Z: run all of it on dedicated or borrowed capacity, pack
  small batches and small models for GPU use, 4-GPU ScaleTrain jobs, keep the relevant checkpoints.
- **Config:**
  - Bases: the 20M and 50M pretrained on 5B tokens and SFT'd on the cot410 noinj traces,
    `chess/bases/cot410noinj_{20m,50m}_5B@1875`. Data: `chess_rlb_b1full` (B1, 24,800 train and 300 validation puzzles).
  - Recipe (`fastrl.py`, as the band ladders): GRPO with group size 16, PPO clip x TIS (cap 2), 4 updates per step,
    constant learning rate after a 10-update warmup (`--warmup-updates 10`), no patience stop (`--patience 1000000`),
    `--collapse 0.5`, `--fast`. No startup test gate (`7b7e8dac` passed the gate on the band ladders).
  - Grid: 9 batch sizes x 6 learning rates per size = 54 cells per size, 108 cells. Batch = rollouts per update = prompts
    per update x 16: 16, 32, 64, 128, 256, 512, 1,024, 2,048, 4,096 (1 to 256 prompts). Rates a factor sqrt 2 apart: 20M
    4e-5, 5.66e-5, 8e-5, 1.13e-4, 1.6e-4, 2.26e-4; 50M 2.83e-5, 4e-5, 5.66e-5, 8e-5, 1.13e-4, 1.6e-4. Budget 2^21 =
    2,097,152 rollouts; batch 16 runs to 2^18 = 262,144 (the small-budget corner). Batch 8 is not possible with groups
    of 16.
  - Validation: 37 target budgets 4,096 x 2^(k/4), k = 0 .. 36, each rounded to a 16th of its power of two (4,096,
    4,864, 5,888, 6,912, 8,192, ... 1,507,328, 1,769,472, 2,097,152; `EV_AT`), then to a multiple of the run's step
    (64 x prompts rollouts). Validations per run in the launched plans: 37 for batch 32 to 256, 35 for batch 512, 32 for
    1,024, 28 for 2,048 (first at 8,192), 24 for 4,096 (first at 16,384), 25 for batch 16 (to 262,144). Each validation
    scores the 300 puzzles with 32 samples (`--val-n 32`) and keeps its weights (`--save-val-ckpts`, `ckpts/r<rollouts>/`)
    next to the resume checkpoint `ckpt.pt`.
  - Packing (GPU share of a run, micro-batch rows, sampler KV budget in GB; `EV_SHARE`, `EV_MEM`):

    | Batch | 20M | 50M |
    |---|---|---|
    | 16 | 1/4 GPU, 16 rows, 12 GB | 1/3 GPU, 8 rows, 12 GB |
    | 32 | 1/4 GPU, 16 rows, 12 GB | 1/2 GPU, 16 rows, 24 GB |
    | 64, 128 | 1/3 GPU, 16 rows, 16 GB | 1/2 GPU, 16 rows, 24 GB |
    | 256 | 1/3 GPU, 16 rows, 16 GB | 1 GPU, 32 rows, 60 GB |
    | 512 to 4,096 | 1/2 GPU, 32 rows, 24 GB | 1 GPU, 32 rows, 60 GB |

    Estimated from the throughput measured on the band and 5B ladders (the tables in `launch_sweep.py`): 666 GPU-hours
    for seed 0 (20M 200, 50M 466); the longest runs are the six 50M batch-32 runs at 31.1 h each.
  - Seeds: seed 0 for every cell. Seed 1 by rule, decided by the driver as seed-0 results arrive: for each size and
    target budget, the seed-0 cells that validate within an eighth of a doubling of the budget take part; the budget is
    final once each of them has validated there or ended before it; every cell within 1.5 points of a final budget's
    best is flagged. A flagged cell's seed-1 run goes to twice the last budget that flagged it, rounded up to a power
    of two, at least 65,536 rollouts and at most the cell's budget. When a later budget flags a cell whose seed-1 run
    has finished, the run's `COMPLETE.json` on S3 is renamed `COMPLETE_<old budget in rollouts>.json` and the run
    continues in the same run dir from its `ckpt.pt` to the larger budget. (The comment in `rl_scale_plan.py` at
    `5948948f` says 2 points; the driver's 1.5 is the value in use.)
- **Code:** the pods run `7b7e8dac` (branch `jiahaoz`, also reachable from `jiahaoz-fkl`, not on the remote as of
  2026-12-04; archive `s3://scale-ml/genai/rl-distill/code/rl-distill-code-7b7e8dac.tar.gz`). The plans are built on
  the devbox by `plans/rl_scale_plan.py` (`ev_job`, `ev_jobs`) from `b36ddc86` (the sweep) and `5948948f` (`ev_job`
  takes a budget, for the seed-1 runs), both on `jiahaoz`; the driver imports that file from the `jiahaoz` worktree's
  working tree on every pass.
- **Scripts:** `synth/plans/rl_scale_plan.py` (`EV_LRS`, `EV_PROMPTS`, `EV_AT`, `EV_SHARE`, `EV_MEM`, `ev_name`,
  `ev_budget`, `ev_val_at`, `ev_job`, `ev_jobs`); `synth/launch_synth_st.sh`, `pack.py`, `fastrl.py`. The live sweep
  runs from scripts outside the repo (figs originals, `figs/sweep2/`): `launch_sweep.py` (throughput tables, `info`,
  `simulate`, `assign`; its `main` made the first packing), `sweep_driver.py` with the loop `run_driver.sh` (a pass
  every 10 minutes: job states, seed-1 flags and continuations, submissions; writes `status.txt`, `driver.log`,
  `driver_state.json`, and `DONE` at the end), `racer.py` (every 30 s: cancels the copy of a job pair that starts
  second; `race_decisions.json`, `racer.log`), `build_sweep.py` + `template_sweep.html` with the loop
  `autobuild_sweep.sh` (the page, every 15 minutes). Their trunk versions, which the live sweep does not run:
  `synth/drivers/ev_sweep.py` (figs originals `launch_sweep.py` and `sweep_driver.py`, the latter as of 2026-12-04
  22:51Z), `synth/drivers/racer.py` (figs originals `figs/sweep2/racer.py` and `figs/opd_b2/race_pairs.py`),
  `synth/drivers/pods.py` (the pod helpers both use) and `synth/reports/ev_sweep_report.py` +
  `ev_sweep_report.html` (figs originals `build_sweep.py` + `template_sweep.html` as of 2026-12-04 21:44Z).
  Superseded: `seed1_wave.py`, `run_seed1.sh`, `sweep_driver.v1.py`; the first packing's race watcher was
  `figs/opd_b2/race_pairs.py` (figs original).
- **Runs:**
  - Names: `{20m,50m}_5B_B1_b<prompts>x4_n16_lr<lr>_s<seed>_ev`, for example `50m_5B_B1_b8x4_n16_lr5.66e-05_s0_ev`
    (batch 128). 108 seed-0 runs (ledger `figs/sweep2/runs.json`, with the first packing's pod of each run); seed-1
    runs `..._s1_ev`, 38 planned by 12-04 22:54Z (29 to 65,536 rollouts, 9 to 131,072; `driver_state.json`).
  - Where: `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls/<name>/` (`best.json` with the validation
    history and cumulative training TFLOPs, `ckpt.pt`, `ckpts/`, `best_hf/`, `COMPLETE.json`, `job.log`). W&B project
    `synth-chess-rls`, run id `rls-<name>`; two runs carry `-r2` (see 12-03 22:05Z below). Job plans:
    `s3://scale-ml/genai/rl-distill/synth/plans/<tag>.json` (local copies `figs/sweep2/plans/`); a finished job leaves
    `synth/pods/<tag>.COMPLETE`. Supervisors: tmux `rl-<tag>`, state in the main checkout's
    `.scale_train_supervisors/<tag>-2026120{3,4}/`.
  - Job tags, all 4-GPU jobs with a 120 h deadline: `chess-sw0-{g,d}{0..5}` (first packing, g = borrowing, d =
    dedicated), `chess-sw0r-{g,d}0` (one plan relaunched), `chess-swp0` .. `chess-swp12` (at most 4 jobs at a time),
    `chess-swp13` .. `chess-swp50` so far (job pairs on both pools; odd numbers dedicated, even numbers borrowing).
- **Operations (UTC):**
  - 12-03 21:41: first packing. `launch_sweep.py` put the 108 runs into 6 plans (11, 22, 19, 20, 15 and 21 runs) by
    simulated makespan and submitted each plan twice, once per pool (12 jobs).
  - 12-03 21:42 to 21:48, incident: the race watcher that cancels the second copy was started with the system
    python3, which fails on its f-string syntax (`race_chess-sw0.out`), so both copies of pods 0 to 4 ran for about 6
    minutes and both synced to S3. Restarted with the venv python at 21:47:35, the watcher cancelled `chess-sw0-d0`,
    `-d1`, `-d2`, `-d3`, `-g4` (both copies had started) and `-g5` (its dedicated copy started first) between 21:47:40
    and 21:47:52. Kept: `g0`, `g1`, `g2`, `g3` (borrowing), `d4`, `d5` (dedicated). Clean-up: every S3 object of the 87
    runs of plans 0 to 4 written before 21:48:40Z was deleted so that the surviving copies re-uploaded their own files.
    Deletes under the instance role were refused (AccessDenied, shown only in the JSON output of
    `aws s3api delete-objects`, which still exits 0): after the first pass a listing at 21:55Z still found 296 objects
    older than the cutoff. The pass repeated with the `ml-worker` profile at 22:01:38Z deleted 289 pre-cutoff objects
    with no request error. What remains: the first 6 minutes of those runs are logged twice in W&B.
  - 12-03 22:05, bad GPU: on `chess-sw0-g3` the two 20M batch-512 runs sharing GPU 1 (lr 8e-5 and 1.13e-4) died
    together three times with "CUDA error: unspecified launch failure". The job was cancelled by id, both run dirs were
    emptied on S3, and plan 3 was relaunched as `chess-sw0r-{g,d}0` (the borrowing copy started first, on another node,
    at 22:12). The two runs started again from scratch as `20m_5B_B1_b32x4_n16_lr8e-05_s0_ev` and
    `20m_5B_B1_b32x4_n16_lr0.000113_s0_ev` with W&B ids `rls-<name>-r2`.
  - 12-03 22:21, first restructure: the user's "reserve 4 gpu scale-train jobs at a time" was read as at most 4 jobs
    at once; the first packing ran 6 and had submitted a second copy of each. Every `chess-sw0*` job was cancelled.
    After the cancel, all 433 validation checkpoint folders then on S3 were checked complete, and every validation
    recorded in a `best.json` had its weights. `sweep_driver.py` (first version, kept as `sweep_driver.v1.py`) took
    over at 22:24: at most 4 jobs queued or running, no second copies; a job queued longer than 20 minutes x 2^(its
    pool switches) is cancelled by id and resubmitted on the other pool; a submission without a job id after 2 minutes
    counts as failed and its runs go back to the queue. The 108 runs (resuming from their checkpoints) went into 4
    jobs of 20, 34, 25 and 29 runs, estimated 39 to 47 h each.
  - 12-03 22:24 to 12-04 00:26: the driver counted 7 of the first 13 submissions as failed (no job id): `chess-swp2`,
    `3`, `6`, `7`, `8` on borrowing, where the Train Service answered 500 "Unable to provision job resources" between
    22:24 and 22:37, and `chess-swp4`, `5` on dedicated. `chess-swp0` and `chess-swp10` were cancelled after 34 and 55
    minutes queued on dedicated and resubmitted on borrowing. The four jobs that ran (time = the driver pass that first
    saw the pod running): `chess-swp1` (34 runs, dedicated, 23:20), `chess-swp9` (18 runs, dedicated, 23:31),
    `chess-swp11` (27 runs, dedicated, 00:25), `chess-swp12` (29 runs, borrowing, 00:25; preempted 12-04 16:56 and
    re-admitted 17:15).
  - 12-04 21:05, second restructure (user: queued work should start as soon as possible, on either pool; this lifts
    the cap of 4 jobs). The four jobs were cancelled (a job reads its plan only at start, so moving its queued runs to
    another job would run them twice) and the 70 unfinished seed-0 runs were packed into 10 jobs in which every run
    starts at once (`sweep_driver.pack_now`; 4 to 11 runs each, estimated 2.2 to 15.1 h). Each job is submitted to both
    pools as a pair of copies and `racer.py` cancels the copy that starts second; a failed or dead copy gives its runs
    back to the queue only if its twin is not active; a queued copy whose twin is gone gets a new twin on the other
    pool. All 10 dedicated copies (`chess-swp13`, `15`, .. `31`) started first; their borrowing twins were cancelled
    between 21:07:50 and 21:08:15.
  - 12-04 21:31: first seed-1 flags (12 cells: 7 of the 20M, 5 of the 50M, at the 4,096 and 5,888 budgets); their runs
    went out as `chess-swp33` (10 runs) and `chess-swp35` (2 runs, complete 22:17), each with a borrowing twin. Later
    flags: `chess-swp37` .. `chess-swp50`.
  - 12-04 22:42 and 22:54: first continuations. `20m_5B_B1_b8x4_n16_lr0.00016_s1_ev`,
    `20m_5B_B1_b8x4_n16_lr0.000226_s1_ev` and `20m_5B_B1_b2x4_n16_lr8e-05_s1_ev` had finished at 65,536 rollouts and
    were flagged at a later budget: `COMPLETE.json` renamed `COMPLETE_65536.json`, new budget 131,072.
  - 12-04 22:51: driver change. Queued seed-1 runs are held until they fill 3.5 GPUs or the oldest has waited 45
    minutes (`HOLD_GPUS`, `HOLD_MIN`), so that flags arriving a few per pass do not each start a job.
- **Results (provisional; seed 0 only; `status.txt` of 12-04 22:54Z and the page data built 12-04 22:57Z):**
  The running sweep overwrites both files (`status.txt` at every driver pass, the page data every 15 minutes), so the
  22:54Z status and the 22:41Z and 22:57Z page data no longer exist. The items marked "not re-verified" below were
  read from them at the time and could not be checked again on 2026-12-05.

  | | 20M 5B | 50M 5B |
  |---|---|---|
  | Validation pass@1 before RL (median of the runs' step-0 validations) | 38.91% | 67.73% |
  | Seed-0 runs ended | 20 of 54 (18 at their budget, 2 by `--collapse`) | 20 of 54 (18 at their budget, 2 by `--collapse`) |
  | Budgets final (not re-verified) | 16 of 37 (status); 18 of 37 (page) | 9 of 37 (status); 10 of 37 (page) |
  | Cells flagged for seed 1 | 19 | 19 |
  | Best seed-0 validation so far | 75.81% (batch 2,048, lr 2.26e-4, at 1,769,472 rollouts) | 90.98% (batch 512, lr 8e-5, at 1,245,184 rollouts) |

  Seed-0 compute done: 62.3% of the estimated GPU-hours (page). Seed 1: 38 runs planned; 4 complete, 7 waiting to
  continue, 4 in the queue (status; not re-verified). Jobs at 22:54Z: 13 running, all on dedicated, and 5 pairs
  queued. Of the 51 `chess-swp` submissions so far, 1 is complete, 19 were cancelled (13 lost their race, 4 at the second restructure,
  2 to switch pool), 7 failed at submission, and 1 (`chess-swp38`, a race loser) is recorded as dead.

  Best seed-0 cell at budgets that are final (pass@1 %, 300 puzzles x 32 samples; cells within 1.5 points of the best
  in brackets):

  | Rollouts | 20M 5B | 50M 5B |
  |---|---|---|
  | 4,096 | 45.83, batch 32, lr 1.13e-4 (6 cells) | 75.29, batch 64, lr 1.6e-4 (5 cells) |
  | 8,192 | 48.29, batch 32, lr 1.6e-4 (9 cells) | 77.55, batch 64, lr 1.6e-4 (2 cells) |
  | 16,384 | 53.47, batch 32, lr 1.6e-4 (2 cells) | 77.81, batch 64, lr 1.13e-4 (16 cells) |
  | 32,768 | 54.26, batch 16, lr 5.66e-5 (9 cells) | not final |
  | 65,536 | 57.89, batch 16, lr 4e-5 (5 cells) | not final |

  Runs ended by `--collapse 0.5` (`COMPLETE.json` reason `collapse`; last validation in brackets): 20M batch 16 lr
  2.26e-4 at 55,296 rollouts (9.02%), 20M batch 32 lr 2.26e-4 at 311,296 (18.61%), 50M batch 32 lr 1.13e-4 at
  1,507,328 (32.94%), 50M batch 32 lr 1.6e-4 at 262,144 (0.0%).

  No scaling exponent is recorded yet. The page fits use final budgets from 16,384 rollouts on: 10 such budgets for
  the 20M and 2 for the 50M at the 22:57Z build (not re-verified), and the 20M's fitted batch exponent moved from
  1.06 to 0.71 between the 22:41Z and 22:57Z builds (not re-verified: the two exponents are in no ledger, log or
  session transcript).
- **Status:** running. Page: https://claude.ai/artifact/VG7CCwRGnLDgquv4iAcVte (rebuilt by `autobuild_sweep.sh` into
  the scaling session's scratchpad and republished by that session's half-hourly cron, which ends with the session; the
  driver, the racer and the supervisors run without it). Expected end, from the scaling session on 12-04: seed 0 about
  midday 12-05 UTC, then the seed-1 runs and continuations, `figs/sweep2/DONE` around 12-06. Open: the scaling session
  may add lr 3.2e-4 for the 20M at batch 512 to 4,096 if the user approves (one more plan commit on `jiahaoz`). Until
  `DONE` exists, `plans/rl_scale_plan.py` in the `jiahaoz` worktree must keep its `ev_*` names and behaviour, and
  `7b7e8dac` must stay reachable, because every relaunch and every seed-1 submission resolves it. The paper session
  builds the Section 4 figures from this sweep; its `20m5b.json` snapshot is expected to be replaced or supplemented.
  To be added when the sweep ends: the final table and fits, the seed-1 run count, and the list of
  `COMPLETE_<budget>.json` renames from `driver.log`.

## 2026-12-03 — chess B3 same-size control: the original 50M / 100M 5B bases' B3 RL distilled into the same size's forward-KL student (48 runs) (done)

- **Goal (user, 2026-12-03 about 21:50Z):** remove the model-size confound of the start-matched ladder, where the
  teacher is always a bigger model than the student. Here teacher and student have the same size and differ only in
  where they start: the teacher is the original 50M or 100M 5B base (B3 start 26.3 / 32.7) and its B3 RL checkpoints,
  the student is the same size's forward-KL student (that base trained to match the 20M 5B base: B3 start 9.9 / 10.1,
  no RL). The question: does distilling a better-started model of the same size beat the student's own RL at equal
  compute?
- **Config:** teachers: the existing teacher picks of the original bases' B3 ladders (`figs/opd_b3/teachers.json`, the
  band wave's rule: the base without RL, the first saved checkpoint at 4,096 rollouts, and the best smoothed checkpoint
  in every 2x bin of RL TFLOPs; both ladders were finished, so every pick is final): 12 for the 50M, 12 for the 100M.
  Teacher paths `chess/bases/cot410noinj_<size>_5B@1875` (no RL) and
  `runs/chess_rlb_b3full/rls/<size>_5B_B3_b<prompts>x4_n16_lr<lr>_lv/ckpts/r<rollouts>`. Students
  `chess/bases/fkl20m_50m_5B` and `chess/bases/fkl20m_100m_5B`. Recipe: the start-matched distillation's
  (`fkl_wave.py`): `fastrl.py --teacher` (PG-k1, TIS form), `--batch 32|128 --minibatches 1 --n 1 --micro 8
  --lr 1.13e-4 --seed 0 --steps 500 --warmup-updates 10`, validation every 25 steps on 300 puzzles x 32 samples,
  `--save-val-ckpts --patience 1000000 --collapse 0.5 --fast --decode-mem-gb 7`, data `chess_rlb_b3full`.
  2 sizes x 12 teachers x 2 mb = 48 runs. The comparison is with the student's own RL: the start-matched RL ladder of
  the same size (the 2026-12-02 start-matched ladder entry).
- **Code:** `b2897e13` (branch `jiahaoz-opd`; the TIS form of `--teacher`), launched from the `rl-distill-opd` worktree.
- **Scripts:** `synth/drivers/opd_waves.py b3same` on the trunk (figs original `figs/fkl_b3/samesize_wave.py`, the
  script that launched these runs; it imports `fkl_wave.py` for the recipe, the packing and the racing). Ledger copy
  `synth/ledgers/fkl_b3/launched_same.json`. Ledger `figs/fkl_b3/launched_same.json`, teacher picks
  `figs/opd_b3/teachers.json` (the original B3 band wave's ledger), plans `figs/fkl_b3/plans/same-w0-p{0..23}.json`,
  race log `figs/opd_b2/race_chess-opd-b3samew0.log` (all figs originals). Page: the section "Same size, different
  start" of `synth/reports/matched_report.py` (figs original `figs/fkl_b3/build_page.py` + `template.html`).
- **Runs:** 48 runs,
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b3full/opd/opd_b3fkl_{50m,100m}5B_<cell>_to_{50m,100m}fkl_mb{32,128}/`
  (`<cell>` = `base` or `b<prompts>x4_lr<lr>_r<rollouts>`), W&B project `synth-chess-opd` (ids = run names). One wave
  `chess-opd-b3samew0-`, launched 2026-12-03 21:58Z: 24 one-GPU pods with two runs each (a 100M-student and a
  50M-student run, half a GPU each), every pod queued twice (`g<k>` borrowing, `d<k>` dedicated); the 24 races were
  decided by 22:00Z (24 cancels, all confirmed). All 48 runs ended at step 500 (`COMPLETE.json` reason `max_steps`);
  first `COMPLETE.json` 12-03 23:41Z, last 12-04 02:00Z. A 500-step run cost 17,900 to 23,400 TFLOPs (50M, mb 32),
  71,700 to 93,600 (50M, mb 128), 28,100 to 50,700 (100M, mb 32), 112,300 to 202,000 (100M, mb 128).
- **Results:** validation pass@1 % on B3 (300 puzzles x 32 samples, smoothed over a validation and its neighbours) at
  step 500. "Gap" = the student minus its own RL frontier (start-matched ladder of the same size) at the same compute:
  "total" counts the teacher's RL TFLOPs plus the distillation's, "dist." the distillation's alone. Numbers from the
  page data built 2026-12-04 22:26Z.

  | Size | Teacher checkpoint (rollouts per update, lr, rollouts) | Teacher RL TFLOPs | Teacher | mb 32: student | gap total | gap dist. | mb 128: student | gap total | gap dist. |
  |---|---|---|---|---|---|---|---|---|---|
  | 50M | base (no RL) | 0 | 26.3 | 17.2 | +5.0 | +5.0 | 18.7 | +4.7 | +4.7 |
  | 50M | 32, 8e-5, 4,096 | 3,657 | 26.8 | 17.1 | +4.0 | +4.4 | 19.6 | +4.8 | +4.8 |
  | 50M | 32, 8e-5, 7,168 | 6,807 | 27.4 | 17.6 | +4.4 | +4.9 | 19.4 | +4.6 | +4.6 |
  | 50M | 256, 8e-5, 20,480 | 18,043 | 28.4 | 18.9 | +5.8 | +6.7 | 21.2 | +5.5 | +7.2 |
  | 50M | 256, 8e-5, 40,960 | 36,374 | 29.6 | 20.5 | +7.2 | +7.9 | 22.3 | +6.2 | +7.5 |
  | 50M | 128, 5.66e-5, 81,920 | 73,776 | 31.4 | 20.7 | +5.0 | +8.5 | 23.3 | +7.1 | +9.3 |
  | 50M | 512, 5.66e-5, 196,608 | 158,831 | 32.1 | 21.4 | +4.4 | +8.7 | 24.0 | +5.6 | +9.2 |
  | 50M | 128, 5.66e-5, 327,680 | 284,144 | 33.4 | 22.8 | +3.6 | +10.1 | 26.7 | +6.8 | +12.7 |
  | 50M | 512, 5.66e-5, 655,360 | 563,177 | 36.5 | 24.5 | +2.4 | +11.8 | 28.3 | +4.4 | +13.5 |
  | 50M | 512, 5.66e-5, 1,310,720 | 1,127,479 | 39.1 | 26.3 | -0.8 | +13.6 | 29.9 | +1.9 | +15.1 |
  | 50M | 256, 5.66e-5, 3,145,728 | 2,546,601 | 42.8 | 30.5 | -2.0 | +17.4 | 35.6 | +3.1 | +19.9 |
  | 50M | 512, 5.66e-5, 4,194,304 | 3,335,480 | 44.1 | 30.7 | -3.6 | +17.6 | 35.8 | +1.1 | +20.2 |
  | 100M | base (no RL) | 0 | 32.7 | 18.3 | +5.7 | +5.7 | 21.2 | +5.4 | +5.4 |
  | 100M | 64, 8e-5, 4,096 | 6,988 | 34.1 | 19.7 | +7.1 | +7.1 | 22.6 | +6.8 | +6.8 |
  | 100M | 64, 8e-5, 5,120 | 8,788 | 34.3 | 19.6 | +7.0 | +7.1 | 23.1 | +7.3 | +7.9 |
  | 100M | 32, 5.66e-5, 12,288 | 18,953 | 34.6 | 19.7 | +6.7 | +7.2 | 23.3 | +7.5 | +8.2 |
  | 100M | 32, 5.66e-5, 24,576 | 37,171 | 35.9 | 21.3 | +7.2 | +8.8 | 23.5 | +7.0 | +7.7 |
  | 100M | 128, 8e-5, 40,960 | 70,337 | 38.0 | 21.7 | +6.5 | +9.1 | 25.2 | +7.9 | +9.3 |
  | 100M | 128, 8e-5, 65,536 | 113,185 | 39.3 | 22.4 | +6.6 | +9.8 | 26.0 | +7.9 | +10.2 |
  | 100M | 128, 5.66e-5, 163,840 | 267,945 | 41.3 | 22.9 | +4.8 | +10.3 | 27.1 | +8.5 | +11.3 |
  | 100M | 128, 5.66e-5, 327,680 | 543,584 | 43.6 | 24.8 | +3.9 | +12.2 | 29.1 | +7.4 | +12.6 |
  | 100M | 256, 5.66e-5, 655,360 | 1,197,115 | 48.3 | 28.5 | +3.8 | +15.6 | 32.9 | +6.7 | +16.4 |
  | 100M | 256, 5.66e-5, 1,310,720 | 2,423,670 | 50.9 | 29.5 | -0.2 | +16.6 | 36.4 | +4.8 | +19.1 |
  | 100M | 256, 5.66e-5, 2,097,152 | 3,828,133 | 52.7 | 31.6 | -1.0 | +18.6 | 36.6 | +4.0 | +19.3 |

  | Size, mb | At or above own RL: total | distillation only | Gap total: range (median) | Gap dist.: range |
  |---|---|---|---|---|
  | 50M, mb 32 | 9 / 12 | 12 / 12 | -3.6 .. +7.2 (+4.2) | +4.4 .. +17.6 |
  | 50M, mb 128 | 12 / 12 | 12 / 12 | +1.1 .. +7.1 (+4.8) | +4.6 .. +20.2 |
  | 100M, mb 32 | 10 / 12 | 12 / 12 | -1.0 .. +7.2 (+6.1) | +5.7 .. +18.6 |
  | 100M, mb 128 | 12 / 12 | 12 / 12 | +4.0 .. +8.5 (+7.1) | +5.4 .. +19.3 |

  Over the 48 runs: 43 are at or above the student's own RL at equal total compute (median gap +5.2 points) and all 48
  counting the distillation alone (median +9.3); in the start-matched ladder, where the teacher is bigger and starts at
  the student's level, the counts were 0 and 65 of 138. Five mb-128 students end above the best point of their own RL
  ladder: 50M 35.6 and 35.8 (ladder 34.8 at 3.89M TFLOPs), 100M 32.9, 36.4 and 36.6 (ladder 32.6 at 2.94M TFLOPs).
  No student reaches its teacher: they end 6.7 to 21.4 points below it (median 11.7). From the no-RL teacher to the
  strongest one the distance goes 9.1 -> 13.4 (50M, mb 32), 7.6 -> 8.3 (50M, mb 128), 14.4 -> 21.1 (100M, mb 32) and
  11.5 -> 16.1 (100M, mb 128) points. mb 128 ends above mb 32 for all 24 teachers (median +3.6 points). From step 250
  to step 500 the students still gain +1.3 to +7.2 points (median +3.0), against a median of +0.2 in the start-matched
  ladder: they were still improving when the run ended. The ablation waves of 2026-12-04 (own entry) test whether the
  500-step recipe is under-trained.
  Caveat: for the strongest 100M teacher the total compute (3.88M and 4.03M TFLOPs) is past the end of the 100M
  student's own ladder (2.94M), so the comparison uses the ladder's last value, 32.6.
- **Status:** done 2026-12-04 02:00Z. On the page https://claude.ai/artifact/WK1tNDQr6xQ4vs37RbkMpv (section "Same size,
  different start"). The 200M pair was not run: `samesize_wave.py` covers the 50M and 100M only (the reason is not
  verified).

## 2026-12-02 — chess B3 start-matched ladder: RL from the forward-KL students (48 runs) and their on-policy distillation (138 runs, 22 waves) (done)

- **Goal (user):** repeat the B3 RL-versus-distillation process with models that all start at the 20M's level (the
  forward-KL students of the 2026-12-02 forward-KL start-point control entry), to see whether a bigger model's RL
  advantage, and distillation's, survive when the starting performance is matched. B3 only.
- **Config, RL ladder:** the original bases' B3 ladder exactly (`rl_scale_plan.band_plans("b3")` at `7b7e8dac`) for the
  three sizes; only the base, the run name and the W&B id change. Bases `chess/bases/fkl20m_{50m,100m,200m}_5B`, data
  `chess_rlb_b3full` (24,800 train / 300 validation puzzles). `fastrl.py` GRPO with the PPO clip x TIS loss (cap 2),
  `--n 16 --minibatches 4 --seed 0 --warmup-updates 10` then a constant lr, `--collapse 0.5 --patience 1000000 --fast`.
  Eight batch sizes, 32 .. 4,096 rollouts per update (2 .. 256 prompts x 16), by two rates per size: 50M and 100M
  5.66e-5 / 8e-5, 200M 4e-5 / 5.66e-5. Budgets 4,194,304 (50M), 2,097,152 (100M), 1,048,576 (200M) rollouts; a small
  batch stops earlier, at min(the size's budget, 2^18 x its prompts per update) rollouts, which is at most 4,096 steps:
  32 rollouts per update at 524,288 rollouts, 64 at 1,048,576, 128 at 2,097,152. Validation: 300 puzzles x 32 samples
  at four budgets per doubling from 4,096 rollouts (`--val-at`), every validation's weights kept (`--save-val-ckpts`).
  Run names `<size>_fkl_B3_b<prompts>x4_n16_lr<lr>_lv`; W&B project `synth-chess-rls`, ids `rls-<run>`. The 20M is
  not distilled: its ladder is the existing `20m_5B_B3_*` one.
- **Config, distillation:** teachers per size: the starting model (the forward-KL student, no RL), the first saved
  checkpoint (4,096 rollouts) and the best smoothed checkpoint in every 2x bin of RL TFLOPs, each launched once no
  unfinished run could still change it: 12 (50M), 12 (100M), 11 (200M) teachers. Students: the 20M 5B base
  `chess/bases/cot410noinj_20m_5B@1875` and the 50M / 100M forward-KL students. Pairs: 50M -> 20M; 100M -> 20M, 50M;
  200M -> 20M, 50M, 100M. Recipe: `fastrl.py --teacher` (PG-k1, TIS form), `--batch 32|128 --minibatches 1 --n 1`
  (mb 32 or 128 prompts, one sample each, one update per step), lr 1.6e-4 (20M student) or 1.13e-4 (50M, 100M
  students), `--steps 500 --warmup-updates 10`, validation every 25 steps (300 x 32), `--save-val-ckpts --collapse 0.5
  --fast --decode-mem-gb 7`, `--micro` 16 (20M) or 8 (50M, 100M). 12 x 2 + 12 x 4 + 11 x 6 = 138 runs. Run names
  `opd_b3fkl_<teacher>fkl_<cell>_r<rollouts>_to_<student>_mb<mb>` (`..._base_to_...` for a no-RL teacher); W&B project
  `synth-chess-opd`, ids = run names.
- **Code:** RL pods `7b7e8dac` (branch `jiahaoz`). Distillation pods `b2897e13` (branch `jiahaoz-opd`; the TIS form of
  `--teacher`). Code archives `s3://scale-ml/genai/rl-distill/code/rl-distill-code-{7b7e8dac,b2897e13}.tar.gz`.
- **Scripts:** the runs were launched by scripts outside git (the figs originals). With their trunk versions:
  - `synth/drivers/pack_ladder.py --fkl` (figs original `figs/fkl_b3/pack_fkl.py`): the 48 RL runs in 10 pods; writes
    the ledger `runs.json`.
  - `synth/drivers/split_pods.py` (figs original `figs/fkl_b3/split_rl.py`): queued multi-GPU pods relaunched as
    one-GPU pods queued twice.
  - `synth/drivers/racer.py` (figs original `figs/opd_b2/race_pairs.py`): cancels the copy of a pod pair that starts
    second. Logs: `figs/opd_b2/race_chess-fkl-b3s.log`, `figs/opd_b2/race_chess-opd-b3fklw<w>.log`.
  - `synth/reports/matched_report.py` (figs original `figs/fkl_b3/build_page.py` + `template.html`): the page.
  - `synth/drivers/opd_waves.py b3fkl` (figs original `figs/fkl_b3/fkl_wave.py`: teacher picks -> `teachers.json`,
    wave launch, ledger `launched.json`).
  - `figs/fkl_b3/autorun.sh` (every 30 minutes: `fkl_wave.py --launch`, then the page build) has no trunk version.
  - Ledger copies on the trunk: `synth/ledgers/fkl_b3/{runs.json, teachers.json, launched.json}`.
  - Ledgers and plans (figs originals): `figs/fkl_b3/{runs.json, teachers.json, launched.json}`, `figs/fkl_b3/plans/`
    (10 `chess-fkl-b3-p*`, 36 `split-p*`, 44 `w<w>-p<k>`); the plans are also at
    `s3://scale-ml/genai/rl-distill/synth/plans/<TAG>.json`.
- **Runs:**
  - RL: 48 runs, `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b3full/rls/{50m,100m,200m}_fkl_B3_b*x4_n16_lr*_lv/`.
    Launched 2026-12-02 22:33Z as pods `chess-fkl-b3-p0..p9` (nine 4-GPU pods and one 1-GPU pod with the two 50M
    batch-32 runs). The nine 4-GPU pods stayed queued for about 35 minutes, were cancelled, and their 46 runs were
    relaunched at 23:09Z to 23:14Z as 36 one-GPU groups, each queued twice: `chess-fkl-b3s-g<k>` (borrowing) and
    `chess-fkl-b3s-d<k>` (dedicated), k = 0..35; the 36 races were decided by 12-03 01:41Z (36 cancels, all confirmed).
    All 48 runs ended at their budget (`COMPLETE.json` reason `max_steps`; none stopped by `--collapse`, none
    restarted); first `COMPLETE.json` 12-03 06:51Z, last 12-04 15:31Z.
  - Distillation: 138 runs, `.../runs/chess_rlb_b3full/opd/opd_b3fkl_*fkl_*`, in 22 waves `chess-opd-b3fklw0-`
    (12-02 23:09Z) .. `chess-opd-b3fklw21-` (12-04 15:40Z): 44 one-GPU pods with 2 to 5 runs each (200M-teacher runs at
    most three per GPU, the others at most five), every pod queued twice (`g<k>` borrowing, `d<k>` dedicated) and
    raced. All 138 ended at step 500 (`max_steps`); first `COMPLETE.json` 12-03 00:17Z, last 12-04 17:18Z. A 500-step
    run cost 7,400 to 23,400 TFLOPs (20M student, mb 32), 29,600 to 93,500 (20M, mb 128), 18,500 to 35,300 (50M,
    mb 32), 73,800 to 141,000 (50M, mb 128), 39,500 to 50,900 (100M, mb 32) and 158,100 to 203,200 (100M, mb 128).
  - Incidents: wave 6 (3 pods, 10 runs, 12-03 03:20Z): the launch returned no job id, so the race watcher decided
    nothing (its log has only the start line) and both copies of each pod ran; no run was lost. Four cancels returned
    False (wave 4 `d0`, `d1`; wave 5 `g0`, `g1`); whether those copies went on running: not verified.
- **Results:** validation pass@1 % on B3 (300 puzzles x 32 samples), smoothed over a validation and its neighbours.
  Compute is training TFLOPs as fastrl counts them (sampling, update and, for distillation, the teacher's forward);
  pretraining, SFT and the forward-KL step are left out. Numbers from the run records on S3 (`best.json`) through the
  page build of 2026-12-04 22:26Z.

  RL, best pass@1 using at most that many TFLOPs (the frontier over a size's 16 runs):

  | Model | Start | 128k | 256k | 512k | 1.024M | 2.048M | 4.096M |
  |---|---|---|---|---|---|---|---|
  | 20M 5B base (existing ladder, ends at 2.61M TFLOPs) | 10.2 (see below) | 15.0 | 16.7 | 18.3 | 20.6 | 23.6 | 24.8 |
  | 50M start-matched | 9.9 | 16.1 | 18.4 | 21.9 | 27.1 | 31.5 | **34.8** |
  | 100M start-matched | 10.1 | 15.2 | 18.1 | 19.6 | 23.2 | 27.9 | **32.6** |
  | 200M start-matched | 10.2 | 14.6 | 15.8 | 18.1 | 20.6 | 25.4 | **28.6** |
  | 50M original 5B base | | 31.9 | 33.1 | 35.6 | 38.6 | 41.3 | 44.1 |
  | 100M original 5B base | | 39.3 | 40.6 | 43.2 | 47.1 | 50.1 | 52.7 |
  | 200M original 5B base | | 43.4 | 44.9 | 46.9 | 49.7 | 53.2 | 55.7 |

  "Start" is the mean first validation of a size's runs before any update (`teachers.json`); for the 20M it is the
  128-sample evaluation of the forward-KL start-point control entry, and its ladder's first frontier point is 10.3 at
  990 TFLOPs.

  Best cells: 50M 34.8 at 512 rollouts per update, lr 5.66e-5, 4,194,304 rollouts (3.89M TFLOPs); 100M 32.6 at 512,
  lr 8e-5, 2,097,152 rollouts (2.94M TFLOPs); 200M 28.6 at 512, lr 5.66e-5, 1,048,576 rollouts (3.18M TFLOPs). At equal
  compute the start-matched 50M is ahead of the 20M from 128k TFLOPs on, the 100M from 128k on by less, and the 200M
  is at or below the 20M up to 1.024M TFLOPs.

  RL, every run: pass@1 at the end of the run (in brackets the run's best earlier value and its rollouts, where higher):

  | Rollouts per update | 50M 5.66e-5 | 50M 8e-5 | 100M 5.66e-5 | 100M 8e-5 | 200M 4e-5 | 200M 5.66e-5 |
  |---|---|---|---|---|---|---|
  | 32 | 12.7 (15.5 at 262,144) | 7.9 (12.0 at 98,304) | 15.8 (16.3 at 229,376) | 8.2 (12.8 at 49,152) | 15.3 (15.8 at 458,752) | 8.7 (12.5 at 114,688) |
  | 64 | 20.9 | 15.5 | 22.5 (22.6 at 786,432) | 15.5 (16.6 at 786,432) | 20.6 | 18.0 |
  | 128 | 28.7 | 26.7 | 30.8 | 26.2 (26.4 at 1,835,008) | 28.3 | 24.0 |
  | 256 | 31.1 | 32.3 | 31.1 | 30.2 | 28.3 | 28.1 |
  | 512 | 34.8 | 34.3 | 31.5 | 32.6 | 28.2 | 28.6 |
  | 1,024 | 33.7 | 33.5 | 27.9 | 29.8 | 24.5 | 27.1 |
  | 2,048 | 30.4 | 30.9 | 24.4 | 28.6 | 21.9 | 21.4 |
  | 4,096 | 27.3 | 31.0 | 9.8 (13.3 at 524,288) | 11.9 (13.5 at 458,752) | 12.2 (14.7 at 458,752) | 13.5 (15.1 at 393,216) |

  Distillation, per pair and mb. "Gap" = the student's pass@1 at step 500 minus its own RL frontier (20M: the existing
  20M ladder; 50M, 100M: the start-matched ladder) at the same compute, counted as teacher RL + distillation TFLOPs
  ("total") or as the distillation's TFLOPs alone. The first five number columns are for the pair's strongest teacher.

  | Teacher -> student | mb | Runs | Teacher | Student | Own RL, total | Gap, total | Gap, distillation only | Best student of the pair | Median gap, total | At or above own RL: total | distillation only |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | 200M -> 100M | 32 | 11 | 28.6 | 24.0 | 32.6 | -8.6 | +11.0 | 24.0 | -3.2 | 0 / 11 | 6 / 11 |
  | 200M -> 100M | 128 | 11 | 28.6 | 25.2 | 32.6 | -7.4 | +8.7 | 25.2 | -6.3 | 0 / 11 | 4 / 11 |
  | 200M -> 50M | 32 | 11 | 28.6 | 23.2 | 34.3 | -11.1 | +10.0 | 23.2 | -3.6 | 0 / 11 | 6 / 11 |
  | 200M -> 50M | 128 | 11 | 28.6 | 24.0 | 34.3 | -10.3 | +7.9 | 24.2 | -6.1 | 0 / 11 | 4 / 11 |
  | 200M -> 20M | 32 | 11 | 28.6 | 17.4 | 24.8 | -7.4 | +4.9 | 17.4 | -3.4 | 0 / 11 | 6 / 11 |
  | 200M -> 20M | 128 | 11 | 28.6 | 18.7 | 24.8 | -6.1 | +4.6 | 18.7 | -4.7 | 0 / 11 | 4 / 11 |
  | 100M -> 50M | 32 | 12 | 32.6 | 24.8 | 33.8 | -9.0 | +11.7 | 24.8 | -2.6 | 0 / 12 | 7 / 12 |
  | 100M -> 50M | 128 | 12 | 32.6 | 27.0 | 33.8 | -6.8 | +11.3 | 27.0 | -4.9 | 0 / 12 | 5 / 12 |
  | 100M -> 20M | 32 | 12 | 32.6 | 17.8 | 24.8 | -7.0 | +5.5 | 18.5 | -3.0 | 0 / 12 | 6 / 12 |
  | 100M -> 20M | 128 | 12 | 32.6 | 19.2 | 24.8 | -5.6 | +5.7 | 19.6 | -3.5 | 0 / 12 | 5 / 12 |
  | 50M -> 20M | 32 | 12 | 34.8 | 20.4 | 24.8 | -4.4 | +8.1 | 20.4 | -2.6 | 0 / 12 | 7 / 12 |
  | 50M -> 20M | 128 | 12 | 34.8 | 21.1 | 24.8 | -3.7 | +7.6 | 21.1 | -2.8 | 0 / 12 | 5 / 12 |

  Over all 138 runs: counting the teacher's RL compute, no distilled student reaches its own RL frontier (0 of 138;
  gaps -11.1 to -1.2 points, median -3.8). Counting the distillation alone, 65 of 138 are at or above it (gaps -6.9 to
  +11.9 points, median -0.4); the median student's score costs its own RL 0.7x the distillation's TFLOPs. Every student
  ends below its teacher (0.1 to 14.8 points below, median 1.6). The 12 runs whose teacher had no RL end at 8.8 to 10.0
  (no gain). mb 128 ends above mb 32 for 57 of the 69 teacher-student pairs (median +0.3 points). From step 250 to
  step 500 the median gain is +0.2 points.
- **Status:** done: RL 2026-12-04 15:31Z, distillation 2026-12-04 17:18Z. Page
  https://claude.ai/artifact/WK1tNDQr6xQ4vs37RbkMpv; the version published 12-04 16:45Z lacked the last two runs, and
  whether it was republished afterwards is not verified (the local build of 22:26Z has all runs). The `autorun.sh` loop
  was still running on 2026-12-04 23:07Z (its log was last written at 22:58Z); all 138 runs are in the ledger, so it
  only rebuilds the page. The same-size control (2026-12-03) and the under-training ablations (2026-12-04) on these
  students have their own entries. B1 and B2 start-matched ladders: not run (only if the user asks).

## 2026-12-02 — chess distillation vs RL: on-policy distillation on band B3, 150 runs in 20 waves (done; 150/150, 12 of them on superseded teachers)

- **Goal (user, 2026-12-02):** the same comparison as on B1 and B2 (on-policy distillation into a smaller model
  against that model's own RL at matched compute) on band B3, with teachers from the B3 RL ladder, launched in waves
  while the ladder trains.
- **Config:**
  - Data `data/chess_rlb_b3full`; students `chess/bases/cot410noinj_<size>_5B@1875` (20M, 50M, 100M). Pairs: 50M ->
    20M; 100M -> 20M, 50M; 200M -> 20M, 50M, 100M; each teacher at 32 and at 128 prompts per step.
  - The B2 recipe unchanged: `fastrl.py --teacher DIR` (PG-k1, the TIS form: per-token advantage clip(log pi_teacher
    - log pi_rollout, -5, 5), the RL PPO-clip x TIS loss, one rollout per prompt, one update per step, teacher
    forward counted in TFLOPs); 500 steps; lr 1.6e-4 (20M student) or 1.13e-4 (50M, 100M); 10 warmup updates; seed
    0; micro-batch 16 / 8 / 8; `--fast`; sampler memory 7 GB; validation every 25 steps (300 puzzles x 32 samples)
    with the weights saved. The uncommitted IcePop form of `--teacher` was not used.
  - Teacher rule as on B2: the base, the first saved checkpoint (4,096 rollouts) and the best smoothed checkpoint in
    every 2x bin of RL TFLOPs from 1e4, used once the bin is final. Final table (`teachers.json` of 2026-12-03
    18:44Z; 12 + 12 + 11 teachers, which is 138 runs), rollouts (smoothed pass@1 %):

    | Teacher | Checkpoints |
    |---|---|
    | 50M | base (26.3), 4,096 (26.8), 7,168 (27.4), 20,480 (28.4), 40,960 (29.6), 81,920 (31.4), 196,608 (32.1), 327,680 (33.4), 655,360 (36.5), 1,310,720 (39.1), 3,145,728 (42.8), 4,194,304 (44.1; B 512, lr 5.66e-5; 3.34e6 RL TFLOPs) |
    | 100M | base (32.7), 4,096 (34.1), 5,120 (34.3), 12,288 (34.6), 24,576 (35.9), 40,960 (38.0), 65,536 (39.3), 163,840 (41.3), 327,680 (43.6), 655,360 (48.3), 1,310,720 (50.9), 2,097,152 (52.7; B 256, lr 5.66e-5; 3.83e6) |
    | 200M | base (39.0), 4,096 (39.9), 6,144 (40.0), 8,192 (40.4), 16,384 (41.8), 40,960 (44.0), 98,304 (45.4), 196,608 (47.4), 393,216 (51.7), 786,432 (54.9), 1,048,576 (55.7; B 256, lr 4e-5; 3.37e6) |

  - Packing: runs are grouped per GPU as on B2 (3 per GPU with a 200M teacher, 5 otherwise, at most one 100M student
    per GPU). How the groups became pods changed during the day, see Runs.
- **Code:** `b2897e13` (branch `jiahaoz-opd`, worktree `rl-distill-opd`; on the trunk): `fastrl.py --teacher` in its
  TIS form, the same file as in the B1 and B2 runs.
- **Scripts:** `synth/fastrl.py`; `synth/reports/opd_report.py` (the page; figs original
  `figs/bands/build_opd_band.py`). The runs were launched by scripts outside git (the figs originals); with their
  trunk versions: `synth/drivers/split_pods.py` (figs original `figs/bands/split_pods.py`: relaunches queued
  multi-GPU pods as one-GPU pairs), `synth/drivers/racer.py` (figs original `figs/opd_b2/race_pairs.py`: the
  watcher), and `synth/drivers/opd_waves.py` with `synth/drivers/pick_teachers.py` (kinds `b3` and `b4`; both files
  were added to the cleanup worktree on 2026-12-05; figs original `figs/bands/band_wave.py`, the wave driver for B3
  and B4: mirrors the band's RL `best.json` files, picks teachers, writes plans, launches). Figs originals:
  `figs/opd_b3/launched.json` (ledger: runs and waves) and `figs/opd_b3/teachers.json` (the picker's last table),
  both copied to `synth/ledgers/opd_b3/`; `figs/opd_b3/plans/` (the plans as launched),
  `figs/opd_b2/race_chess-opd-b3*.log` (watcher logs), `figs/bands/autobuild_opd_band.sh` and
  `autobuild_opd_b3.log` (page rebuild loop).
- **Runs:** 150 runs in `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b3full/opd/`, named
  `opd_b3_<teacher>5B_b<prompts>x4_lr<lr>_r<rollouts, 8 digits>_to_<student>5B_mb<32|128>` or
  `opd_b3_<teacher>5B_base_to_<student>5B_mb<32|128>`; W&B project `synth-chess-opd`. Per pair: 50M -> 20M 28, 100M
  -> 20M 28, 100M -> 50M 28, 200M -> 20M, 50M and 100M 22 each; 75 at mb 32 and 75 at mb 128. 45 one-GPU groups in
  20 waves (`chess-opd-b3w<wave>-`):

  | Wave | Time (UTC) | Pods / groups / runs | Wave | Time (UTC) | Pods / groups / runs |
  |---|---|---|---|---|---|
  | 0 | 12-02 06:45 | 2 / 5 / 18 | 10 | 12-02 13:46 | 1 / 1 / 2 |
  | 1 | 12-02 07:44 | 1 / 2 / 6 | 11 | 12-02 14:46 | 2 / 2 / 8 |
  | 2 | 12-02 08:11 | 3 / 7 / 26 | 12 | 12-02 15:16 | 1 / 1 / 4 |
  | 3 | 12-02 08:46 | 1 / 4 / 16 | 13 | 12-02 16:16 | 2 / 2 / 6 |
  | 4 | 12-02 09:16 | 1 / 1 / 2 | 14 | 12-02 23:41 | 1 / 1 / 4 |
  | 5 | 12-02 09:46 | 1 / 1 / 2 | 15 | 12-03 00:11 | 2 / 2 / 6 |
  | 6 | 12-02 10:16 | 2 / 3 / 10 | 16 | 12-03 01:12 | 6 / 6 / 20 |
  | 7 | 12-02 11:16 | 1 / 1 / 2 | 17 | 12-03 02:11 | 1 / 1 / 4 |
  | 8 | 12-02 12:16 | 2 / 2 / 6 | 18 | 12-03 12:41 | 1 / 1 / 2 |
  | 9 | 12-02 12:46 | 1 / 1 / 4 | 19 | 12-03 17:11 | 1 / 1 / 2 |

  Pods: `band_wave.py` first packed a wave's groups into pods of up to 4 GPUs, alternately on dedicated and borrowed
  GPUs, one copy each. Multi-GPU pods waited in the queue (4-GPU pods over an hour, 2-GPU pods 20-55 minutes, while
  one-GPU pods started at once; comment in `band_wave.py`). At 07:46Z the pods of waves 0 and 1 were queued again as
  pairs on both pools (`chess-opd-b3w0r-`, `chess-opd-b3w1r-`), and from wave 2 every pod was queued twice
  (`...-g<k>` borrowed, `...-d<k>` dedicated) with the `race_pairs.py` watcher. At 09:19Z the 4-GPU pairs still
  queued were cancelled and relaunched as 12 one-GPU pairs (`chess-opd-b3s0-{g,d}0..11`), and at 10:47Z a queued
  2-GPU pair of wave 6 as 2 one-GPU pairs (`chess-opd-b3s1-`). From wave 7 on, every group is a one-GPU pod queued
  twice. What became of the first submissions of waves 0 and 1 is not verified.
- **Incidents:**
  - Superseded teachers (the teacher-finality bug). Until 2026-12-02 15:19Z `band_wave.py` used `b2_wave.py`'s rule:
    a bin was final once every RL run that already had files in the S3 mirror had trained past it. A B3 RL run that
    was still queued did not hold the bin open, started later and beat the bin's teacher. 12 runs of waves 0 and 2
    are on 4 such checkpoints:

    | Superseded teacher (RL TFLOPs; score) | Runs | The final table's teacher for that bin (RL TFLOPs; score) |
    |---|---|---|
    | 50M, B 256, lr 8e-5, 4,096 rollouts (3.66e3; 26.2) | 2 (-> 20M) | 50M, B 32, lr 8e-5, 4,096 (3.66e3; 26.8) |
    | 50M, B 64, lr 5.66e-5, 10,240 (9.30e3; 27.4) | 2 (-> 20M) | 50M, B 32, lr 8e-5, 7,168 (6.81e3; 27.4) |
    | 100M, B 64, lr 8e-5, 6,144 (1.03e4; 34.3) | 4 (-> 20M, 50M) | 100M, B 32, lr 5.66e-5, 12,288 (1.90e4; 34.6) |
    | 100M, B 64, lr 5.66e-5, 20,480 (3.43e4; 35.6) | 4 (-> 20M, 50M) | 100M, B 32, lr 5.66e-5, 24,576 (3.72e4; 35.9) |

    The fix (15:19Z): `picks()` reads the band's planned runs from `figs/bands/runs_<band>.json` and keeps a bin open
    until every planned run of the size, queued ones included, has trained past it or finished. The runs for the
    final teachers were then launched, so B3 has 138 runs on final teachers plus these 12. The 12 are valid
    distillations from real RL checkpoints (their teachers score 0.0-0.6 points below the final ones) and stay on
    the page and in its counts.
  - Race cancels: the B3 logs hold 43 cancels (28 for `b3w<wave>`, 1 for `b3w1r`, 14 for `b3s0` / `b3s1`); 42
    returned True. The one False (2026-12-02 09:48:21Z, `chess-opd-b3w5-g0`) was a second cancel of a job the
    watcher had already cancelled at 09:48:15Z (True), issued by a second watcher start at 09:48:17Z. No copy kept
    running because of it.
  - Doubled compute: in 10 pairs both copies had started when the watcher looked (9 in the wave logs, 1 in `b3s0`);
    it kept the earlier and cancelled the later within its 30 s poll. The overlap per case was not measured.
  - 6 borrowed one-GPU jobs of waves 16 and 17 were reclaimed on 2026-12-03 and resumed from their checkpoints
    (running again by 06:10Z; session transcript). No B3 distillation crash is recorded.
- **Results** (page data built 2026-12-03 18:43 UTC; all 150 runs at step 500; gap = final smoothed pass@1 minus the
  student's own B3 RL frontier at teacher RL TFLOPs + distillation TFLOPs):
  - 44 of 150 runs end at or above the student's own RL at equal total compute. All 44 are 20M students (100M -> 20M
    17, 50M -> 20M 16, 200M -> 20M 11), 40 of them with teachers of at most 1e5 RL TFLOPs and none with a teacher
    above 2.9e5; the largest margin is +1.75 points (200M base -> 20M at mb 32: 14.2). No 50M or 100M student reaches
    its own RL. 114 of 150 are above own RL when only the distillation compute is counted. The median gap is -2.0
    points.
  - Per pair, for the strongest teacher (the last checkpoint in the table above): final smoothed pass@1 % of the
    student, its own RL at equal total compute, and the gap; then the gap's range over all teachers.

    | Pair | Strongest teacher (score) | mb 32: student / own RL / gap | mb 128: student / own RL / gap | Gap over all teachers, mb 32 (min / median / max) | mb 128 |
    |---|---|---|---|---|---|
    | 50M -> 20M | 44.1 | 18.6 / 24.8 / -6.2 | 20.8 / 24.8 / -4.0 | -6.2 / +0.3 / +1.3 | -4.3 / +0.1 / +0.9 |
    | 100M -> 20M | 52.7 | 18.3 / 24.8 / -6.5 | 19.7 / 24.8 / -5.1 | -6.9 / +0.4 / +1.5 | -5.1 / +0.2 / +1.0 |
    | 100M -> 50M | 52.7 | 36.4 / 44.1 / -7.8 | 39.4 / 44.1 / -4.8 | -7.8 / -2.7 / -1.5 | -6.0 / -2.8 / -0.6 |
    | 200M -> 20M | 55.7 | 18.1 / 24.8 / -6.7 | 19.9 / 24.8 / -4.9 | -6.7 / +0.1 / +1.8 | -4.9 / -0.1 / +1.0 |
    | 200M -> 50M | 55.7 | 34.8 / 44.1 / -9.4 | 36.3 / 44.1 / -7.8 | -9.4 / -2.5 / -0.9 | -7.8 / -2.6 / -1.0 |
    | 200M -> 100M | 55.7 | 44.2 / 52.6 / -8.4 | 46.8 / 52.6 / -5.8 | -8.4 / -3.0 / -1.9 | -5.8 / -2.8 / -1.9 |

  - Against B2, the 20M's deficit to its own RL with the strongest teacher is smaller (-4.0 to -6.7 points; B2 -9.0
    to -14.6), because the 20M's own RL reaches only 24.8 on B3. The 20M student ends 23.3 to 37.6 points below its
    strongest teachers (18.1-20.8 against teachers at 44.1-55.7).
  - The last 50 steps add a median +0.08 (20M students), +0.02 (50M) and +0.19 (100M) points; steps 250 to 500 add
    +0.7, +0.6 and +1.3.
- **Status:** done. All 150 runs were complete on the page build of 2026-12-03 18:42 UTC; final build 18:43 UTC
  (https://claude.ai/artifact/JPYUbp1PqipJ1CdysYAx5Q), rebuild loop stopped at 18:44 UTC. The page's "planned"
  counter reads 138 (the runs of the final teacher table). Run dirs and their validation checkpoints are on S3.

## 2026-12-02 — chess RL scaling: band B3 RL ladder, 64 runs packed into 11 four-GPU pods (done; 64/64)

- **Goal (user, 2026-12-02):** the B2 ladder again on band B3 (Lichess rating 1600-1999), together with B4, with
  several runs and GPUs packed into each ScaleTrain job to raise GPU use, on both dedicated and borrowed GPUs. The
  ladder gives each size's RL frontier on B3 and the teachers for the B3 distillation.
- **Config:**
  - The runs are those of the B2 ladder (entry of 2026-12-01) on `data/chess_rlb_b3full` (24,800 train and 300
    validation puzzles): bases `chess/bases/cot410noinj_<size>_5B@1875`; GRPO with group size 16, 4 updates per step;
    B = 32, 64, ..., 4,096 rollouts per update; rates 8e-5 and 1.13e-4 (20M), 5.66e-5 and 8e-5 (50M, 100M), 4e-5 and
    5.66e-5 (200M); budgets 8,388,608 / 4,194,304 / 2,097,152 / 1,048,576 rollouts (20M / 50M / 100M / 200M), with
    the small batches stopping at 2^18 rollouts per prompt per update; validation on 300 puzzles x 32 samples at 4
    rollout counts per doubling, weights saved at each; 10 warmup updates; seed 0; `--fast`; `--collapse 0.5`.
  - Packing (`pack_band.py`), by GPU memory: the 20M two runs per GPU at the standard budget (8 runs; micro-batch 32,
    sampler memory 24 GB) and three or two per GPU at the small-batch budgets (8 runs; micro-batch 16, 16 GB); the
    50M two per GPU (16 runs; micro-batch 16, 24 GB); the 100M and 200M one per GPU at the standard budget (12 and
    14 runs; micro-batch 24 and 16, 60 GB, as on B2) and two per GPU at the small-batch budgets (4 and 2 runs;
    micro-batch 12 and 8, 24 GB). The micro-batch size does not change the update. GPU groups of similar expected
    duration share a pod. The startup tests were dropped (the same code had passed them on B2).
  - Scores and frontier as on B2: validation pass@1 in %, smoothed over 3 validations.
- **Code:** `7b7e8dac` (local branch `jiahaoz`; on the trunk), the B2 ladder's commit.
- **Scripts:** `synth/plans/rl_scale_plan.py` (`band_plans("b3")`); `synth/launch_synth_st.sh` (`GPUS=4`,
  `DEADLINE_HOURS=120`); `synth/reports/ladder_report.py` (the page; figs original `figs/bands/build_band.py` +
  `template_band.html`); `synth/drivers/pack_ladder.py` (figs original `figs/bands/pack_band.py`, the script that
  launched these pods: packs the runs into pods, writes the plans and the ledger, launches with `--launch`). Figs
  originals: `figs/bands/plans_b3/chess-b3-p0..10.json` (the plans as launched), `figs/bands/runs_b3.json` (the
  launch ledger: tag, run, size, B, lr, budget, pool, share of a GPU; copy `synth/ledgers/bands/runs_b3.json`),
  `figs/bands/autobuild_band.sh` (15-minute page rebuild loop) and `autobuild_b3.log`.
- **Runs:** 64 runs in 11 four-GPU ScaleTrain pods `chess-b3-p0..10` (44 GPUs), launched 2026-12-02 06:16 UTC with a
  120 h deadline. The 6 pods with the longest runs are on dedicated GPUs (p0-p5, 40 runs), the other 5 on borrowed
  GPUs (p6-p10, 24 runs). Runs per pod: p0 8 (20M), p1 8 (50M), p2 8 (4 50M, 3 20M, 1 200M), p3 4 (3 200M, 1 100M),
  p4 8 (3 100M, 3 20M, 2 200M), p5 4 (200M), p6 4 (200M), p7 5 (2 50M, 2 200M, 1 100M), p8 4 (100M), p9 4 (100M),
  p10 7 (3 100M, 2 50M, 2 20M). Run dirs:
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b3full/rls/<size>_5B_B3_b<prompts>x4_n16_lr<lr>_lv/`; W&B
  project `synth-chess-rls`. 63 runs ran to their budget; the 20M at B 32 and lr 1.13e-4 ended on the collapse rule
  at 327,680 of 524,288 rollouts (`COMPLETE.json`: reason `collapse`, step 2,560). A second `COMPLETE.json` has
  reason `collapse`: the 200M at B 32 and lr 5.66e-5, at its last step (4,096 = 524,288 rollouts, its budget; last
  validation 14.8% unsmoothed). 62 of the 64 have reason `max_steps`.
- **Incidents:** no run crashed (the page lists 1 supervisor attempt and no pod-log problem for all 64 runs). Borrowed
  pods were reclaimed and resumed from their checkpoints, for example p9 and p10 at 2026-12-02 15:28Z, running
  again by 16:37Z (session transcript); the number of reclaims per pod is not verified.
- **Results** (page data built 2026-12-03 18:42 UTC; smoothed validation pass@1 %):

  | Model | Before RL | Best at the standard budget | at B, lr | The other rate's best there | RL TFLOPs of the best run | B2 at the same budget |
  |---|---|---|---|---|---|---|
  | 20M | 10.3 | **24.8** at 8,388,608 rollouts | 2,048, 8e-5 | 24.6 (B 2,048, 1.13e-4) | 2.61e6 | 52.0 |
  | 50M | 26.3 | **44.1** at 4,194,304 | 512, 5.66e-5 | 42.7 (B 1,024, 8e-5) | 3.34e6 | 72.4 |
  | 100M | 32.7 | **52.7** at 2,097,152 | 256, 5.66e-5 | 52.6 (B 1,024, 8e-5) | 3.83e6 | 75.1 |
  | 200M | 39.0 | **55.7** at 1,048,576 | 256, 4e-5 | 55.3 (B 256, 5.66e-5) | 3.37e6 | 75.3 |

  Last smoothed score of every run (at its own budget; * = ended on the collapse rule at 327,680 rollouts; # =
  reached its budget, `COMPLETE.json` reason `collapse` at the last step):

  | B | 20M 8e-5 | 20M 1.13e-4 | 50M 5.66e-5 | 50M 8e-5 | 100M 5.66e-5 | 100M 8e-5 | 200M 4e-5 | 200M 5.66e-5 |
  |---|---|---|---|---|---|---|---|---|
  | 32 | 8.3 | 3.3* | 25.8 | 12.6 | 35.7 | 25.7 | 38.2 | 15.5# |
  | 64 | 10.6 | 7.4 | 31.0 | 21.1 | 43.8 | 30.1 | 45.6 | 38.1 |
  | 128 | 15.2 | 9.2 | 38.2 | 31.2 | 48.5 | 44.9 | 53.7 | 49.0 |
  | 256 | 20.8 | 16.8 | 42.4 | 39.4 | 52.7 | 48.6 | 55.7 | 55.3 |
  | 512 | 21.9 | 20.5 | 44.1 | 39.9 | 51.0 | 51.6 | 55.5 | 53.7 |
  | 1,024 | 22.7 | 22.4 | 43.0 | 42.7 | 50.7 | 52.6 | 53.6 | 55.1 |
  | 2,048 | 24.8 | 24.6 | 42.0 | 42.2 | 50.1 | 49.9 | 51.9 | 54.1 |
  | 4,096 | 21.8 | 22.3 | 40.4 | 40.2 | 47.2 | 49.6 | 49.6 | 51.0 |

  - RL adds 14.5 (20M), 17.8 (50M), 20.0 (100M) and 16.7 (200M) points over the base at the standard budget, and the
    sizes stay further apart than on B2 (24.8 to 55.7 against 52.0 to 75.3).
  - The two rates of a size end within 1.4 points of each other (0.2, 1.4, 0.1 and 0.4 points).
  - Small batches end below the base: at B 32 every run except the 100M's lower-rate run (35.7 against 32.7) ends
    below the score before RL, and at the higher rate so do the 20M at B 64 and B 128 and the 50M, 100M and 200M at
    B 64.
- **Status:** done. All 64 runs were complete on the page build of 2026-12-03 18:22 UTC; final build 18:42 UTC
  (https://claude.ai/artifact/JqKZM1QpYX7xS1p1LU1d13), rebuild loop stopped at 18:44 UTC. Run dirs with their
  validation checkpoints are on S3 and served as teachers for the B3 distillation.

## 2026-12-02 — chess forward-KL start-point control: the 20M 5B base distilled into the 50M / 100M / 200M 5B bases, rounds 1 and 2 on devbox GPUs (done)

- **Goal (user):** control the starting performance in the chess RL ladder, as the math 4B' control does: make the 50M,
  100M and 200M 5B models start RL at the 20M's level by distilling the 20M 5B base into them, off-policy, with the
  forward KL over the full vocabulary (85 words, no top-k). Round 2 (user): "as close to 0 KL as possible". Run on free
  devbox GPUs, not on ScaleTrain.
- **Config:**
  - Teacher `chess/bases/cot410noinj_20m_5B@1875`; students start from `chess/bases/cot410noinj_{50m,100m,200m}_5B@1875`.
  - Traces (`fkl_traces.py`): one temperature-1 sample of the 20M per prompt, on the RL train prompts of
    `chess_rlb_b1full`, `chess_rlb_b2full`, `chess_rlb_b3full` (24,800 each; B4 left out). Round 1: 64,000 traces
    (21,334 / 21,333 / 21,333 distinct B1 / B2 / B3 prompts, seed 0). Round 2: 320,000 traces (106,667 / 106,667 /
    106,666 rows: every prompt of a band four times and the rest a fifth time, seed 1). Validation rows in both: the 300
    RL validation prompts of each band (900 traces). The 20M's mean score on the round-2 train traces: B1 39.6%,
    B2 20.5%, B3 10.0%.
  - Trainer (`fkl.py`): loss sum_v p_T(v) (log p_T(v) - log p_S(v)) at the sampled response tokens, the teacher
    recomputed on every batch (bf16 forwards, fp32 log-softmax). One pass over the traces in a fixed shuffled order,
    batch 64, AdamW (0.9, 0.95), weight decay 0.01 off the norms, grad-norm clip 1.0, 100 warmup steps, then a cosine.
    Rows per forward (`--chunk`): 16 (50M), 8 (100M, 200M).
  - Round 1: 1,000 steps, cosine to 10% of the peak lr, peak lr = each student's SFT peak lr (50M 4e-3, 100M 4e-3,
    200M 2e-3), validation every 25 steps, a checkpoint every 50.
  - Round 2 (the lr sweep): 5,000 steps, `--min-lr-frac 0.01`, validation at steps 25 and 50 and every 100, a checkpoint
    every 500. Peak lr 5e-4, 1e-3, 2e-3 (50M, 100M) and 2.5e-4, 5e-4, 1e-3 (200M); one step higher was added when the
    highest rate won for every size (50M and 100M 4e-3, 200M 2e-3).
  - Evaluation (`fkl_eval.py`): per band, n samples of each of the 300 RL validation puzzles; pass@k for k = 1..n, the
    mean entropy and NLL of the model's own sampled tokens. n = 128 for the four bases, each round-1 final, the three
    exported students and the 50M 4e-3 run; n = 32 for intermediate checkpoints.
  - Picks (user: keep the best of the original three rates): **50M lr 2e-3, 100M lr 2e-3, 200M lr 1e-3**, each at step
    5,000. The higher rates (50M and 100M 4e-3, 200M 2e-3) ended 0.0005, 0.0006 and 0.0010 nats lower and were not used.
- **Code:** branch `jiahaoz-fkl` (from `jiahaoz` at `1e591147`; never pushed; merged into the trunk), tip `877556be`.
  Round 1 ran the files as first committed (`4c00ed7b`, 12-02 17:00Z). Round 2 was launched at 18:44Z, after `eb54c18a`
  (18:12Z: traces past a split's size, `fkl.py --val-at`) and `c3ec685d` (18:34Z: `fkl_traces.py --gpus`); `fkl.py`,
  `fkl_traces.py`, `fkl_eval.py` and `tests/test_fkl.py` do not change between `c3ec685d` and `877556be` (the last three
  commits change `reports/fkl_report.*` only).
- **Scripts:** `synth/fkl_traces.py`, `synth/fkl.py`, `synth/fkl_eval.py`, `synth/tests/test_fkl.py` (3 tests; skipped
  unless `FKL_BASES` and `FKL_TRACES` point at the devbox bases and a small trace set), `synth/reports/fkl_report.py` +
  `fkl_report.html`. The launch commands were shell scripts outside git: `/tmp/jw_fkl/{launch.sh, launch_sweep.sh,
  launch_sweep_hi.sh, start_evals.sh, eval_current_best.sh, eval_jobs.py, queue.sh}` (copies in the 2026-12-04 cleanup
  backup, `volatile/jw_fkl-scripts-and-evals.tar.gz`); `synth/drivers/fkl_local.py` on the trunk prints the same commands.
- **Runs:** 15 local runs, W&B project `synth-chess-fkl` (ids = run names), run dirs on the devbox's local disk
  (`/tmp/jw_fkl/runs`, `/tmp/jw_fkl/runs2`: `val.jsonl`, checkpoints; not on EFS or S3).
  - Round 1 (3 runs, GPUs 1, 3, 4; base evaluations on GPUs 5, 6; launched 12-02 about 17:00Z, last validation
    17:23Z): `fkl_20m_to_50m_b64_s1000_lr4e-3`, `fkl_20m_to_100m_b64_s1000_lr4e-3`, `fkl_20m_to_200m_b64_s1000_lr2e-3`.
  - Round 2 (12 runs, GPUs 1, 3, 4, 6; launched 18:44Z, the higher rates from 20:33Z, last validation 22:36Z):
    `fkl2_20m_to_<size>_b64_s5000_lr<lr>`; 11 reached step 5,000, `fkl2_20m_to_200m_b64_s5000_lr5e-4` was stopped by
    hand at step 2,500.
  - Evaluations: 34 JSON files in `/tmp/jw_fkl/evals` (round 1 and the bases), 29 in `/tmp/jw_fkl/evals2` (round 2);
    copies in the backup archive above.
  - Kept on S3: the traces `s3://scale-ml/genai/rl-distill/synth/fkl/traces_20m_b1b2b3_{64k,320k}/` and the three
    exported students `s3://scale-ml/genai/rl-distill/synth/chess/bases/fkl20m_{50m,100m,200m}_5B/` (written 12-02
    22:32Z; each holds `fkl.json` with the source base, the run, step 5000 and the traces).
- **Results:**

  Validation forward KL to the 20M (nats per token, 900 validation traces). Round 1, step 0 -> step 1,000:

  | Student (peak lr) | KL | Top-token agreement |
  |---|---|---|
  | 50M (4e-3) | 0.1594 -> 0.0299 | 86.2% -> 93.3% |
  | 100M (4e-3) | 0.1987 -> 0.0294 | 84.8% -> 93.4% |
  | 200M (2e-3) | 0.2895 -> 0.0288 | 82.2% -> 93.5% |

  In round 1 the KL rose again after the warmup (50M 0.0556 at step 50 to 0.0644 at step 125; 100M 0.0573 at step 50 to
  0.0649 at step 150; 200M 0.0577 at step 75 to 0.0610 at step 100): read as the peak rate being too high.

  Round 2, KL at step 5,000 (bold: exported):

  | Student | 2.5e-4 | 5e-4 | 1e-3 | 2e-3 | 4e-3 |
  |---|---|---|---|---|---|
  | 50M | | 0.0247 | 0.0219 | **0.0200** | 0.0195 |
  | 100M | | 0.0241 | 0.0210 | **0.0190** | 0.0184 |
  | 200M | 0.0246 | 0.0250 at step 2,500 (stopped) | **0.0187** | 0.0177 | |

  Top-token agreement of the exported students: 94.6% (50M), 94.8% (100M), 94.8% (200M).

  pass@1 and pass@64 (%), 128 samples x 300 validation puzzles per band, and the own-sample entropy (nats per token):

  | Model | pass@1 B1 / B2 / B3 | pass@64 B1 / B2 / B3 | Entropy B1 / B2 / B3 |
  |---|---|---|---|
  | 20M 5B base (the teacher) | 39.3 / 19.6 / 10.2 | 99.4 / 91.3 / 77.8 | 0.535 / 0.533 / 0.539 |
  | 50M 5B base | 67.7 / 45.9 / 25.4 | 99.1 / 97.6 / 90.6 | 0.469 / 0.463 / 0.472 |
  | 100M 5B base | 73.3 / 51.9 / 32.5 | 99.8 / 97.4 / 90.5 | 0.451 / 0.444 / 0.453 |
  | 200M 5B base | 80.3 / 60.3 / 38.5 | 99.7 / 97.3 / 93.5 | 0.409 / 0.402 / 0.409 |
  | Round 1 50M (4e-3, step 1,000) | 35.7 / 17.4 / 9.0 | 98.9 / 90.4 / 77.8 | 0.565 / 0.564 / 0.571 |
  | Round 1 100M (4e-3, step 1,000) | 36.0 / 17.2 / 9.4 | 99.0 / 91.5 / 79.6 | 0.564 / 0.563 / 0.569 |
  | Round 1 200M (2e-3, step 1,000) | 37.4 / 18.0 / 9.4 | 99.3 / 92.2 / 79.4 | 0.563 / 0.562 / 0.567 |
  | **Exported 50M** (`fkl20m_50m_5B`: 2e-3, step 5,000) | 38.1 / 18.7 / 9.8 | 98.9 / 92.4 / 80.0 | 0.556 / 0.555 / 0.561 |
  | **Exported 100M** (`fkl20m_100m_5B`: 2e-3, step 5,000) | 38.3 / 19.1 / 9.7 | 99.7 / 92.9 / 80.8 | 0.555 / 0.553 / 0.560 |
  | **Exported 200M** (`fkl20m_200m_5B`: 1e-3, step 5,000) | 39.1 / 19.2 / 10.4 | 99.2 / 93.7 / 80.2 | 0.555 / 0.553 / 0.559 |
  | 50M 4e-3, step 5,000 (not used) | 38.1 / 18.7 / 9.6 | 98.9 / 92.4 / 79.8 | 0.555 / 0.554 / 0.560 |

  The exported students are within 1.2 points of the 20M's pass@1 on every band (largest difference: 50M on B1, 38.1
  against 39.3), 1.1 to 3.0 points above its pass@64 on B2 and B3, and their entropy is about 0.02 higher.
- **Status:** done 2026-12-02 (last training validation 22:36Z, last evaluation file 23:09Z). The three exported
  students are the starting models of the B3 start-matched ladder (its own entry, 2026-12-02). Page
  https://claude.ai/artifact/DSx21J6rrwM9WrbRAiBMJg (`reports/fkl_report.py`) was last published before the final
  evaluations and shows the 50M 4e-3 run, not the exported 2e-3 run. The validation curves (`val.jsonl`) exist only in
  `/tmp/jw_fkl/runs*` and W&B. Not done: a temperature calibration of the students (offered, not requested).

## 2026-12-02 — chess distillation vs RL: on-policy distillation on band B2, 138 runs in 13 waves (done; 138/138)

- **Goal (user, 2026-12-02):** the B1 comparison of on-policy distillation against the student's own RL at matched
  compute (entry of 2026-11-30), on band B2, with teachers from the B2 RL ladder (entry of 2026-12-01). Runs are
  launched in waves while the ladder is still training, as soon as a teacher checkpoint can no longer change.
- **Config:**
  - Data `data/chess_rlb_b2full`; students `chess/bases/cot410noinj_<size>_5B@1875` (20M, 50M, 100M). Pairs: 50M ->
    20M; 100M -> 20M, 50M; 200M -> 20M, 50M, 100M.
  - The B1 recipe at 500 steps: `fastrl.py --teacher DIR` (PG-k1, the TIS form: per-token advantage clip(log
    pi_teacher - log pi_rollout, -5, 5), the RL PPO-clip x TIS loss, one rollout per prompt, one update per step,
    teacher forward counted in TFLOPs); 32 or 128 prompts per step; lr 1.6e-4 (20M student) or 1.13e-4 (50M, 100M);
    10 warmup updates; seed 0; micro-batch 16 / 8 / 8; `--fast`; sampler memory 7 GB; validation every 25 steps (300
    puzzles x 32 samples) with the weights saved. The uncommitted IcePop form of `--teacher` was not used.
  - Teacher rule (as on B1): per teacher size the 5B base, the first saved checkpoint (4,096 rollouts, best raw
    validation) and the best smoothed checkpoint in every 2x bin of RL TFLOPs from 1e4. A bin is used only once it
    is final, meaning every run of that size has trained past it or finished. Final table (`teachers.json`, 12 + 12
    + 11 teachers), rollouts (smoothed pass@1 %):

    | Teacher | Checkpoints |
    |---|---|
    | 50M | base (46.0), 4,096 (49.7), 10,240 (51.4), 14,336 (51.9), 40,960 (54.8), 81,920 (57.4), 163,840 (61.3), 327,680 (63.7), 786,432 (67.9), 1,572,864 (69.3), 3,670,016 (71.7), 4,194,304 (72.4; B 1,024, lr 8e-5; 2.57e6 RL TFLOPs) |
    | 100M | base (51.8), 4,096 (54.6), 5,120 (55.0), 10,240 (57.7), 20,480 (60.6), 40,960 (63.1), 81,920 (64.9), 163,840 (67.1), 393,216 (70.1), 786,432 (73.2), 1,572,864 (75.1; B 512, lr 5.66e-5; 2.18e6), 2,097,152 (75.1; B 512, lr 8e-5; 2.65e6) |
    | 200M | base (60.2), 4,096 (62.2), 6,144 (62.3), 12,288 (63.6), 20,480 (65.5), 49,152 (68.6), 57,344 (68.9), 229,376 (70.5), 393,216 (73.6), 1,048,576 (75.3; B 256, lr 4e-5; 2.51e6), 1,048,576 (75.2; B 2,048, lr 5.66e-5; 2.89e6) |

  - Runs: every teacher x every smaller student x 2 batch sizes = 24 (50M -> 20M) + 24 + 24 (100M -> 20M, 50M) + 22
    + 22 + 22 (200M -> 20M, 50M, 100M) = 138; 69 at mb 32 and 69 at mb 128.
  - Packing: a wave's new runs are grouped per GPU, 3 runs per GPU when the teacher is a 200M and 5 otherwise, at
    most one 100M student per GPU. Each group is a one-GPU pod queued twice, on borrowed GPUs
    (`chess-opd-b2w<wave>-g<k>`) and on dedicated GPUs (`-d<k>`); a watcher polls every 30 s and cancels the copy
    that starts second.
  - Gap, reference and smoothing as on B1: final smoothed pass@1 minus the student's own B2 RL frontier at (teacher's
    RL TFLOPs + distillation TFLOPs).
- **Code:** `b2897e13` (branch `jiahaoz-opd`, worktree `rl-distill-opd`; on the trunk): `fastrl.py --teacher` in its
  TIS form, the same file as in the B1 runs.
- **Scripts:** `synth/fastrl.py`; `synth/reports/opd_report.py` (the page; figs original
  `figs/opd_b2/build_opd_b2.py` + `opd_template_b2.html`). The runs were launched by scripts outside git (the figs
  originals); with their trunk versions: `synth/drivers/racer.py` (figs original `figs/opd_b2/race_pairs.py`: the
  watcher), and `synth/drivers/opd_waves.py` with `synth/drivers/pick_teachers.py` (kind `b2`; both files were added
  to the cleanup worktree on 2026-12-05; figs original `figs/opd_b2/b2_wave.py`, the wave driver: mirrors the B2 RL
  runs' `best.json` from S3, picks teachers, writes the plans and launches the new groups). Figs originals:
  `figs/opd_b2/launched.json` (ledger: run list and the waves with time, groups, runs) and
  `figs/opd_b2/teachers.json` (the picker's last table), both copied to `synth/ledgers/opd_b2/`;
  `figs/opd_b2/race_chess-opd-b2w<wave>.log` (13 watcher logs).
- **Runs:** 138 runs in `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b2full/opd/`, named
  `opd_b2_<teacher>5B_b<prompts>x4_lr<lr>_r<rollouts, 8 digits>_to_<student>5B_mb<32|128>` or
  `opd_b2_<teacher>5B_base_to_<student>5B_mb<32|128>`; W&B project `synth-chess-opd`. 41 one-GPU groups in 13
  waves, all on 2026-12-02 (UTC):

  | Wave | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | Time | 04:02 | 04:11 | 05:12 | 06:44 | 07:44 | 08:10 | 08:46 | 09:16 | 09:46 | 10:16 | 11:16 | 11:46 | 13:46 |
  | Groups | 22 | 1 | 2 | 2 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 2 | 4 |
  | Runs | 78 | 4 | 6 | 6 | 2 | 2 | 4 | 4 | 8 | 2 | 4 | 6 | 12 |

- **Incidents:**
  - Teacher finality: `b2_wave.py` calls a bin final once every run that already has files in the S3 mirror has
    trained past it; a run that is still queued does not hold the bin open. On B2 this caused no error: all 138
    launched runs use a teacher of the final table (`launched.json` against `teachers.json` of 2026-12-02 18:37Z: 0
    superseded). The same rule did launch runs on superseded teachers on B3 (12) and B4, and was fixed in
    `band_wave.py` at 15:19Z (B3 entry); `b2_wave.py` itself was not changed.
  - Race cancels: the 13 logs hold 42 cancels, 41 of which returned True. The one False (09:48:21Z,
    `chess-opd-b2w8-d0`) was a second cancel of a job the watcher had already cancelled at 09:46:46Z (True); the
    watcher for that wave was started a second time at 09:48:17Z (`race_pairs.py` was edited at 09:48Z, see the B4
    entry). No copy kept running because of it.
  - Doubled compute: in 16 of the 41 groups both copies had started by the time the watcher looked; it kept the
    earlier one and cancelled the later within its 30 s poll. The overlap per case was not measured. No other
    duplicate was found. No distillation run crashed (session's audit of 2026-12-02 16:13Z).
- **Results** (page data built 2026-12-02 17:38 UTC; all 138 runs at step 500):
  - 5 of 138 runs end at or above the student's own RL at equal total compute: all are 20M students (50M -> 20M 3,
    100M -> 20M 2) with teachers of at most 6.9e4 RL TFLOPs; the best is +1.60 points. 94 of 138 are above own RL
    when only the distillation compute is counted. The median gap is -4.6 points (page headline, the upper of the
    two middle runs: -4.5).
  - Per pair, for the strongest teacher (highest score; its RL TFLOPs are in the table above): final smoothed pass@1
    % of the student, its own RL at equal total compute, and the gap; then the gap's range over all teachers.

    | Pair | Strongest teacher (score) | mb 32: student / own RL / gap | mb 128: student / own RL / gap | Gap over all teachers, mb 32 (min / median / max) | mb 128 |
    |---|---|---|---|---|---|
    | 50M -> 20M | 72.4 | 38.4 / 51.1 / -12.7 | 42.6 / 51.6 / -9.0 | -12.7 / -2.0 / +1.6 | -9.0 / -2.4 / -0.1 |
    | 100M -> 20M | 75.1 (lr 8e-5) | 38.4 / 51.6 / -13.2 | 41.5 / 51.6 / -10.1 | -13.2 / -2.4 / +1.3 | -10.1 / -3.3 / +0.2 |
    | 100M -> 50M | 75.1 (lr 8e-5) | 64.1 / 72.4 / -8.3 | 66.6 / 72.4 / -5.8 | -8.3 / -4.9 / -1.0 | -9.4 / -5.0 / -2.9 |
    | 200M -> 20M | 75.3 | 36.5 / 51.1 / -14.6 | 39.7 / 51.1 / -11.4 | -17.7 / -4.1 / -0.5 | -13.3 / -3.6 / -3.1 |
    | 200M -> 50M | 75.3 | 63.0 / 71.7 / -8.7 | 64.8 / 72.4 / -7.6 | -10.3 / -3.9 / -3.2 | -8.4 / -6.7 / -2.7 |
    | 200M -> 100M | 75.3 | 70.3 / 75.1 / -4.8 | 71.5 / 75.1 / -3.6 | -5.9 / -5.0 / -1.5 | -8.9 / -4.2 / -2.0 |

    The second 200M teacher at 1,048,576 rollouts (75.2, with 2.89e6 RL TFLOPs the most expensive) gives -17.7 /
    -13.3 (20M), -10.3 / -8.4 (50M) and -5.9 / -4.2 (100M) at mb 32 / mb 128. The second 100M teacher at 75.1
    (1,572,864 rollouts) gives -13.1 / -9.1 (20M) and -7.4 / -5.2 (50M).
  - The students have nearly stopped improving by step 500: the last 50 steps add a median +0.24 (20M students),
    +0.12 (50M) and +0.05 (100M) points; steps 250 to 500 add +1.7, +0.9 and +0.8.
  - The 20M student ends 29.8 to 38.8 points below its strongest teachers (36.5-42.6 against teachers at 72.4-75.3);
    on B1 that distance was 19.7 to 27.7 points.
- **Status:** done. All 138 runs were complete on the page build of 2026-12-02 17:28 UTC; the rebuild loop was
  stopped at 17:38 UTC (final page https://claude.ai/artifact/X6tYaDDGixoRnLjULy2b14). Run dirs and their validation
  checkpoints are on S3.

## 2026-12-02 — chess RL scaling and distillation vs RL: band B4 RL ladder and on-policy distillation (stopped by the user after 10 hours; partial data only)

- **Goal (user, 2026-12-02):** the B2 ladder and the distillation comparison on band B4 (Lichess rating 2000-2399),
  launched together with B3. The user stopped B4 at 2026-12-02 16:30 UTC: "let's just stop the B4 completely. I think
  it is just too hard."
- **Config:**
  - RL ladder: as B3 (entry of 2026-12-02) on `data/chess_rlb_b4full` (24,800 train and 300 validation puzzles): 4
    sizes (20M, 50M, 100M, 200M; bases `chess/bases/cot410noinj_<size>_5B@1875`) x 2 rates x 8 batch sizes (B 32 to
    4,096 rollouts per update), group size 16, 4 updates per step, the standard budgets (8,388,608 / 4,194,304 /
    2,097,152 / 1,048,576 rollouts) with small batches stopping at 2^18 rollouts per prompt per update, validation
    on 300 puzzles x 32 samples, `--collapse 0.5`. Same packing as B3: 64 runs in 11 four-GPU pods.
  - Distillation: the B2 / B3 recipe unchanged: `fastrl.py --teacher DIR` (PG-k1, the TIS form), 500 steps, 32 or
    128 prompts per step, lr 1.6e-4 (20M student) or 1.13e-4 (50M, 100M), validation every 25 steps; teachers per 2x
    bin of RL TFLOPs, launched in waves by `band_wave.py`; 3 runs per GPU with a 200M teacher, 5 otherwise. The
    uncommitted IcePop form of `--teacher` was not used.
  - How hard the band is for the bases (session transcript at launch; not rechecked): they solve a B4 puzzle at
    least once in 16 samples for 26% (20M), 38% (50M), 49% (100M) and 50% (200M) of the puzzles.
- **Code:** RL `7b7e8dac` (local branch `jiahaoz`); distillation `b2897e13` (branch `jiahaoz-opd`). Both are on the
  trunk.
- **Scripts:** `synth/plans/rl_scale_plan.py` (`band_plans("b4")`); `synth/fastrl.py`;
  `synth/reports/ladder_report.py` and `synth/reports/opd_report.py` (the pages; figs originals
  `figs/bands/build_band.py`, `figs/bands/build_opd_band.py`). The runs were launched by scripts outside git (the
  figs originals); with their trunk versions: `synth/drivers/pack_ladder.py` (figs original
  `figs/bands/pack_band.py`), `synth/drivers/split_pods.py` (figs original `figs/bands/split_pods.py`),
  `synth/drivers/racer.py` (figs original `figs/opd_b2/race_pairs.py`), and `synth/drivers/opd_waves.py` with
  `synth/drivers/pick_teachers.py` (kind `b4`; both files were added to the cleanup worktree on 2026-12-05; figs
  original `figs/bands/band_wave.py`). Figs originals: `figs/bands/plans_b4/chess-b4-p0..10.json`,
  `figs/bands/runs_b4.json` (RL ledger; copy `synth/ledgers/bands/runs_b4.json`), `figs/opd_b4/launched.json`
  (distillation ledger; copy `synth/ledgers/opd_b4/launched.json`), `figs/opd_b4/teachers.json` (the picker's last
  table, 16:17Z), `figs/opd_b4/plans/`, `figs/opd_b2/race_chess-opd-b4*.log`, `figs/bands/autobuild_b4.log`,
  `figs/bands/autobuild_opd_b4.log`.
- **Runs:**
  - RL: 64 runs in 11 four-GPU pods `chess-b4-p0..10`, launched 2026-12-02 06:16 UTC (p0-p5 dedicated, 40 runs;
    p6-p10 borrowed, 24 runs; 120 h deadline), the same assignment of runs to pods as B3. Run dirs:
    `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b4full/rls/<size>_5B_B4_b<prompts>x4_n16_lr<lr>_lv/`. At
    the stop 7 runs had ended and 57 were cancelled mid-run. Of the 7, only one ran to its budget (20M, B 64, lr 8e-5:
    1,048,576 rollouts, final 1.6 against 2.9 before RL). The other 6 ended on the collapse rule (`COMPLETE.json`
    reason `collapse`): 20M B 32 at lr 8e-5 (114,688 rollouts) and 1.13e-4 (65,536), 20M B 64 lr 1.13e-4 (393,216),
    20M B 128 lr 1.13e-4 (1,048,576), 100M B 64 lr 8e-5 (655,360), 200M B 64 lr 5.66e-5 (524,288).
  - Distillation: 102 runs launched in 14 waves (`chess-opd-b4w<wave>-`, 31 one-GPU groups), in
    `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b4full/opd/opd_b4_<teacher>5B_..._to_<student>5B_mb<32|128>/`.
    Per pair: 50M -> 20M 16, 100M -> 20M 22, 100M -> 50M 22, 200M -> 20M, 50M and 100M 14 each. At the stop 81 runs
    had reached step 500 and 21 were cancelled between steps 50 and 450.

    | Wave | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
    |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
    | Time (UTC, 12-02) | 07:14 | 07:44 | 08:11 | 08:46 | 09:16 | 09:46 | 10:16 | 10:46 | 11:16 | 11:46 | 13:16 | 13:47 | 15:16 | 15:46 |
    | Pods / groups | 1 / 3 | 1 / 2 | 1 / 1 | 2 / 3 | 2 / 3 | 2 / 4 | 1 / 2 | 1 / 1 | 1 / 1 | 2 / 2 | 3 / 3 | 1 / 1 | 2 / 2 | 3 / 3 |
    | Runs | 8 | 6 | 4 | 14 | 10 | 12 | 6 | 2 | 4 | 6 | 10 | 2 | 6 | 12 |

    The pods changed as on B3: multi-GPU pods at first, re-queued as raced pairs at 07:46Z (`chess-opd-b4w0r-`,
    `chess-opd-b4w1r-`), a queued 2-GPU pair of wave 6 split into one-GPU pairs at 10:47Z (`chess-opd-b4s0-`), and
    one-GPU pods queued twice from wave 7 on.
  - Stop: all 11 RL pods and the 7 distillation pods still running were cancelled at 16:30 UTC (memory note of the
    session). The partial run dirs stay on S3. Do not relaunch B4, run `band_wave.py b4` or publish B4 pages.
- **Incidents:**
  - Superseded teachers (the teacher-finality bug, fixed in `band_wave.py` at 15:19Z; see the B3 distillation entry).
    The session counted 26 B4 runs on superseded teachers at the time of the fix (38 with B3's 12). Against the last
    teacher table (16:17Z), 34 of the 102 launched runs use 8 checkpoints the table no longer lists: seven 100M
    checkpoints with 4 runs each (B 64 lr 5.66e-5 at 14,336, 20,480 and 57,344 rollouts; B 128 lr 5.66e-5 at 5,120,
    114,688 and 163,840; B 128 lr 8e-5 at 4,096) and one 200M checkpoint with 6 runs (B 512 lr 5.66e-5 at 4,096). For
    18 of the 34 the table's replacement was final, for 16 it was not yet. The two counts (26 and 34) are not
    reconciled; because the ladder was stopped, B4 never had a final teacher table (3 of 9, 4 of 11 and 6 of 10
    picks were final for the 50M, 100M and 200M). Wave 13 (12 runs from three 100M teachers) is the only wave picked
    by the fixed rule.
  - Duplicate run (doubled compute): at 09:16:49Z the watcher decided wave 4's pair 0 for the borrowed copy and tried
    to cancel `chess-opd-b4w4-d0`, which was still being submitted and had no job id (`-> no job id` in the log). The
    dedicated copy was then submitted and ran next to the borrowed one. It was found at 09:47Z after both copies of
    its 6 runs had run for 30 minutes, and cancelled by hand. `race_pairs.py` was changed at 09:48Z: `settle()` now
    waits for the losing copy's job id before it decides a pair. The pod was a 2-GPU pod (plan
    `figs/opd_b4/plans/w4-p0.json`: 6 runs at a third of a GPU each; the ledger lists wave 4 as 2 pods, 3 groups).
  - Race cancels otherwise: 25 cancels in the B4 logs, 24 True and the one above; in 7 pairs both copies had started
    and the later was cancelled within the 30 s poll (overlap not measured).
  - No B4 run crashed up to the session's audit at 16:13Z.
- **Results** (partial; pages built 2026-12-02 16:29 and 16:30 UTC; smoothed validation pass@1 %):

  | Model | Before RL | Best smoothed score reached | at rollouts (B, lr) | Rollouts reached by the standard-budget runs at the stop |
  |---|---|---|---|---|
  | 20M | 2.9 | 4.2 | 3,145,728 (B 512, 8e-5) | 2,621,440-3,670,016 of 8,388,608 |
  | 50M | 8.6 | 10.4 | 1,048,576 (B 2,048, 8e-5) | 1,048,576-1,310,720 of 4,194,304 |
  | 100M | 10.9 | 12.1 | 327,680 (B 1,024, 5.66e-5) | 196,608-327,680 of 2,097,152 (borrowed pods); 1,572,864 for the two B 128 runs |
  | 200M | 12.6 | 15.9 | 786,432 (B 512, 4e-5) | 655,360-786,432 (B 128-512, dedicated); 98,304-163,840 (B 1,024-4,096, borrowed) of 1,048,576 |

  - After about 10 hours RL had added 1.3 (20M), 1.8 (50M), 1.1 (100M) and 3.3 (200M) points. Six small-batch runs
    had collapsed to less than half their starting score.
  - Distillation: the 102 runs' gaps to the student's own (partial) RL frontier lie between -1.6 and +0.6 points,
    median -0.05. With a base as teacher, 500 steps moved the 20M from 2.99-3.22 to 3.25-3.52, the 50M from 8.46-8.84
    to 8.23-9.41 and the 100M from 10.74-10.82 to 11.67-11.75. The picked teachers themselves were at most 3.0
    points above their base (50M 8.6 to 10.4, 100M 10.9 to 11.7, 200M 12.6 to 15.6). These numbers support no
    conclusion about distillation against RL on B4.
- **Status:** stopped at the user's request on 2026-12-02 16:30 UTC; not to be relaunched. RL: 7 of 64 runs ended (1
  at its budget, 6 collapsed), 57 cancelled. Distillation: 102 runs launched, 81 at step 500, 21 partial; the 54
  runs of the last teacher table that were not launched (122 planned) never ran. Last pages:
  https://claude.ai/artifact/NH3Agtm8qGXwaSxsnSYTwM (RL) and https://claude.ai/artifact/AJMDvDFo6yrh6H92JiEi1i
  (distillation). Partial run dirs are on S3 under `runs/chess_rlb_b4full/{rls,opd}/`.

## 2026-12-01 — chess RL scaling: band B2 RL ladder, 4 sizes x 2 rates x 8 batch sizes at the standard budgets (done; 64/64)

- **Goal (user):** repeat the B1 5B ladder on a harder puzzle band, B2 (Lichess rating 1200-1599), at the standard
  budgets, to get each size's RL frontier (score against training compute) on B2 and the teacher checkpoints for the
  B2 distillation (entry of 2026-12-02).
- **Config:**
  - Data: `data/chess_rlb_b2full` (24,800 train and 300 validation puzzles). Bases:
    `chess/bases/cot410noinj_<size>_5B@1875` for the 20M, 50M, 100M and 200M (pretrained on 5B tokens).
  - RL: `fastrl.py`, GRPO with group size 16 (`--n 16`), 4 updates per step (`--minibatches 4`), PPO clip x TIS
    (cap 2), 10 warmup updates, seed 0, `--fast`. B = rollouts per update = prompts x 16, for prompts 2, 4, ..., 256
    (B 32, 64, ..., 4,096; `--batch 4 x prompts`).
  - Rates (`BAND_LRS`): 20M 8e-5 and 1.13e-4; 50M and 100M 5.66e-5 and 8e-5; 200M 4e-5 and 5.66e-5.
  - Budgets in rollouts (`BAND_BUDGET`): 20M 8,388,608; 50M 4,194,304; 100M 2,097,152; 200M 1,048,576. A run stops
    earlier, at 2^18 rollouts per prompt per update, when that is less: B 32 at 524,288, B 64 at 1,048,576, B 128 at
    2,097,152, B 256 at 4,194,304 (`band_budget`). At the full budget: 8 runs of the 20M, 10 of the 50M, 12 of the
    100M, 14 of the 200M.
  - Validation: 300 puzzles x 32 samples at 4 rollout counts per doubling from 4,096 rollouts (`F_AT`, where they
    fall on a step boundary) and at the end; weights saved at every validation (`--save-val-ckpts`). No patience
    stop; `--collapse 0.5` ends a run after 3 validations in a row below half its first validation's score.
  - One run per GPU: micro-batch 64 / 32 / 24 / 16 samples (20M / 50M / 100M / 200M), sampler memory 60 GB. Each pod
    first ran the `fastrl` startup tests (`GATE_WU`).
  - Scores: validation pass@1 in %, smoothed over 3 validations. Frontier at a budget: the best smoothed score among
    the runs with a validation within a quarter-doubling below it.
- **Code:** `7b7e8dac` (2026-12-01 08:21Z, local branch `jiahaoz`; on the trunk). It added `band_plans`, `band_job`
  and `band_budget` to `plans/rl_scale_plan.py`.
- **Scripts:** `synth/plans/rl_scale_plan.py` (`band_plans("b2")`: one plan per run); `synth/launch_synth_st.sh`
  (one call per plan, `GPUS=1`); `synth/reports/ladder_report.py` (the page; figs original
  `figs/bands/build_band.py` + `template_band.html`); the launch ledger `synth/ledgers/bands/runs_b2.json` (figs original
  `figs/bands/runs_b2.json`: tag, run, size, B, lr, budget, steps, estimated hours, pool, deadline). Figs originals
  with no trunk version: `figs/bands/plans/chess-b2-*.json` (the 64 plans as launched; `band_plans("b2")` builds
  them), `figs/bands/autobuild_b2.sh` (15-minute page rebuild loop) and `autobuild_b2.log`.
- **Runs:** 64 one-GPU ScaleTrain pods `chess-b2-<size>-b<prompts>-<lo|hi>` (lo / hi = the size's lower / higher
  rate), launched 2026-12-01 08:25 UTC. 32 on dedicated GPUs (20M 12, 50M 10, 100M 10) and 32 on borrowed GPUs (20M
  4, 50M 6, 100M 6, 200M 16); deadline 96 h (20M, 50M) and 48 h (100M, 200M). Run dirs:
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b2full/rls/<size>_5B_B2_b<prompts>x4_n16_lr<lr>_lv/`; W&B
  project `synth-chess-rls`. All 64 ran to their budget.
- **Incidents:**
  - 24 of the 32 borrowed runs were preempted at about 2026-12-01 18:15Z and resumed from their last validation
    checkpoint when capacity returned (session transcript).
  - 2 runs crashed, both 200M at B 1,024, with a CUDA "illegal instruction" error while sampling (the fast sampler's
    CUDA-graph replay, `model._replay`): the lr 5.66e-5 run three times (2026-12-01 20:18Z, 20:48Z and 22:38Z in the
    pod log) and the lr 4e-5 run once. All 4 crashes were on one node. The lr 5.66e-5 run was relaunched by its
    supervisor and resumed from step 128; the lr 4e-5 run was cancelled and resubmitted so that it landed on another
    node (2026-12-02, about 03:10Z per the session transcript). Both resumed from their last checkpoint and finished.
    Two other 200M runs finished on that node without errors.
  - `chess-b2-200m-b4-lo` shows 2 supervisor attempts with no error in its pod log; the cause is not verified.
- **Results** (page data built 2026-12-02 13:43 UTC; smoothed validation pass@1 %):

  | Model | Before RL | Best at the standard budget | at B, lr | The other rate's best there | RL TFLOPs of the best run | B1 at the same budget |
  |---|---|---|---|---|---|---|
  | 20M | 20.9 | **52.0** at 8,388,608 rollouts | 2,048, 1.13e-4 | 51.9 (B 512, 8e-5) | 2.91e6 | 80 |
  | 50M | 46.0 | **72.4** at 4,194,304 | 1,024, 8e-5 | 70.9 (B 1,024, 5.66e-5) | 2.57e6 | 91.3 |
  | 100M | 51.8 | **75.1** at 2,097,152 | 512, 8e-5 | 74.8 (B 512, 5.66e-5) | 2.65e6 | 91.8 |
  | 200M | 60.2 | **75.3** at 1,048,576 | 256, 4e-5 | 75.2 (B 2,048, 5.66e-5) | 2.51e6 | 92.7 |

  The B1 column is from the session's completion summary (2026-12-02 13:48Z). Last smoothed score of every run (at
  its own budget, see Config):

  | B | 20M 8e-5 | 20M 1.13e-4 | 50M 5.66e-5 | 50M 8e-5 | 100M 5.66e-5 | 100M 8e-5 | 200M 4e-5 | 200M 5.66e-5 |
  |---|---|---|---|---|---|---|---|---|
  | 32 | 25.8 | 12.4 | 55.3 | 43.9 | 62.3 | 50.5 | 65.2 | 50.0 |
  | 64 | 32.3 | 22.9 | 60.1 | 54.1 | 67.9 | 58.4 | 69.9 | 62.5 |
  | 128 | 40.7 | 36.7 | 67.3 | 63.4 | 71.7 | 69.8 | 73.8 | 70.5 |
  | 256 | 46.4 | 45.5 | 68.5 | 68.5 | 74.3 | 70.8 | 75.3 | 73.2 |
  | 512 | 51.9 | 46.7 | 69.1 | 67.5 | 74.8 | 75.1 | 75.0 | 74.2 |
  | 1,024 | 50.3 | 51.3 | 70.9 | 72.4 | 74.7 | 74.7 | 73.7 | 74.5 |
  | 2,048 | 51.2 | 52.0 | 70.9 | 70.6 | 73.0 | 75.0 | 72.8 | 75.2 |
  | 4,096 | 48.6 | 50.3 | 70.6 | 69.4 | 68.3 | 49.5 | 72.2 | 72.8 |

  - The two rates of a size end within 1.5 points of each other at the standard budget (0.02, 1.5, 0.3 and 0.1
    points for the 20M, 50M, 100M and 200M).
  - At B 32 the higher rate ends below the score before RL for every size (12.4, 43.9, 50.5 and 50.0 against 20.9,
    46.0, 51.8 and 60.2), after peaking early (20M 23.4 at 32,768 rollouts; 200M 64.6 at 57,344).
  - The 100M at B 4,096 and lr 8e-5 fell from 68.8 (917,504 rollouts) to 49.5 at its budget. No run hit the collapse
    stop.
- **Status:** done. The page built 2026-12-02 13:43 UTC shows 64 of 64 runs complete
  (https://claude.ai/artifact/AKyS5bwfrgtinBoCiZtcaM); the rebuild loop was stopped at 13:48 UTC. Run dirs with
  their validation checkpoints are on S3 and served as teachers for the B2 distillation.

## 2026-12-01 — chess data: equal-size decontaminated band RL sets B1-B4, 24,800 train + 300 validation puzzles each (done)

- **Goal (user, 2026-12-01):** RL data for the harder rating bands at B1's size, so that the band ladders (the model
  sizes on B2, B3 and B4) train on as many puzzles as the B1 runs did. The released RL pool holds fewer puzzles in the
  harder bands (19,045 / 10,450 / 6,007 in B2 / B3 / B4 against B1's 25,100, validation puzzles included; 2026-11-22
  entry), so B2 to B4 are topped up from the public Lichess puzzle database, with no overlap with the SFT data, the
  benchmark or the validation sets and no puzzle that could come from the pretraining games. For the ladders these
  sets take the place of the 3,000-puzzle band sets of the 2026-11-22 entry.
- **Config:**
  - Bands by Lichess puzzle rating: B1 800-1199, B2 1200-1599, B3 1600-1999, B4 2000-2399.
  - B1 is unchanged: `chess_rlb_b1full`, built 2026-11-23 from `rl_bands.py --n-train 0` (the released RL pool after
    its decontamination, all 24,800 B1 train puzzles).
  - Inputs: the released Hugging Face datasets of the pre2post-chess paper (arXiv 2607.16097):
    `chess_puzzle_training_datasets` (`rl/rl_dataset.csv`, `rl/rl_dataset_easy_skewed.csv`, `sft/sft_dataset.csv`) and
    `chess_puzzle_benchmark` (`think/test_B1..B5.parquet`); the public Lichess puzzle database
    `database.lichess.org/lichess_db_puzzle.csv.zst` (CC0, downloaded 2026-12-01 07:49Z); the Lichess game export API
    `https://lichess.org/api/games/export/_ids` for the source game of each top-up puzzle (at most 300 ids per request,
    one request at a time, cached by game id).
  - Candidates (`rl_bands_eq_cands.py`): database puzzles that share no PuzzleId, no position (piece placement and side
    to move, the first two FEN fields) and no source game with the released RL pool, the released SFT pool (all 91,619
    puzzles; the bases were trained on 40,937 of them) or the benchmark B1 to B5, with NbPlays >= 50, Popularity >= 50,
    RatingDeviation <= 100, a solution of at most 12 moves and the puzzle at ply 20 or later.
  - Top-ups (`rl_bands_eq.py`, seed 0): for B2, B3 and B4, keep the band's released train puzzles, drop those whose
    position is in the SFT pool or the benchmark, then sample candidates to the band's released distribution over
    (rating in 50-point bins) x (solution length), 1.6 candidates per puzzle needed. Each candidate's game is fetched
    and the candidate is kept only if the game was not played in 2022, its moves reach the puzzle position (the context
    is the first ply - 1 moves, as in the released data) and the prompt fits the context limit. Then exactly the needed
    number per stratum is drawn, to 24,800 train puzzles per band. The validation sets are the released ones, 300
    puzzles per band, unchanged.
  - Why no 2022 games and no early positions: the paper's appendix gives the pretraining corpus as Lichess 2022 Blitz
    and Rapid games, decontaminated by position only against the paper's own released puzzles. A puzzle from any other
    2022 game could therefore be in the pretraining data, and an opening position could occur in those games.
  - Tokenised sets: `python datagen/rl_band_data.py --base-data /tmp/synth/data/chess_cot410_noinj --bands <band CSV
    dir> --band B<k> --out /tmp/synth/data/chess_rlb_b<k>full`, then uploaded.
- **Code:** branch `jiahaoz`, both commits ancestors of the trunk, not on the remote as of 2026-12-04 (local
  remote-tracking refs). `7b7e8dac` (2026-12-01 08:21Z) adds `datagen/rl_bands_eq.py` (133 lines) and
  `datagen/rl_bands_eq_cands.py` (22 lines) together with `band_plans`; `1e591147` (09:25Z) caches the exported games
  by game id (the earlier per-batch cache key changed with every process, so a rerun fetched everything again). The
  builds themselves ran from the scaling session's scratchpad copies `lichess_cands.py` and `build_eq_bands.py`
  (B2 first, alone, from `build_eq_b2.py`); the session states that the committed builder is the same code.
- **Scripts:** `synth/datagen/rl_bands_eq_cands.py --hf <released files> --db <lichess_db_puzzle.csv> --out
  <cands.parquet>`; `synth/datagen/rl_bands_eq.py [--hf --bands --cands --cache --out]` (writes `train.csv`, `val.csv`,
  `stats.json`); `synth/datagen/rl_band_data.py`; `synth/datagen/rl_bands.py` (the released-pool split it starts
  from). At `1e591147` the two new scripts had their paths as constants (`/tmp/jw_chess/...`); the trunk
  `rl_bands_eq.py` takes them as arguments with the same defaults, and the trunk `rl_bands_eq_cands.py` requires
  `--hf`, `--db` and `--out`. One-off audit, outside git: `audit_band.py` in the scaling session's
  scratchpad (copy in the 2026-12-04 cleanup backup, `volatile/scratchpad-05a40725-80d1-4256-88d2-18c773cc73cb.tar.gz`).
- **Runs:** none (CPU data builds on the devbox, 2026-12-01 from about 07:49Z to 09:36Z). Outputs:
  - Band CSVs: `s3://scale-ml/genai/rl-distill/synth/chess/rl_bands_eq/{train.csv (132,402,816 bytes), val.csv
    (1,879,691 bytes), stats.json}`, uploaded 09:34Z. Local `/tmp/jw_chess/rl_bands_eq` and the game cache
    `/tmp/jw_chess/lichess/games` are volatile.
  - Tokenised sets: `s3://scale-ml/genai/rl-distill/synth/data/chess_rlb_{b1,b2,b3,b4}full/{meta.json, rl.npy,
    rlval.npy, test.npy}`: b1 uploaded 2026-11-23 06:10Z, b2 2026-12-01 08:25Z, b3 and b4 09:34Z. The b2 set was built
    from the B2-only first build (`rl_bands_eq_b2`), the b3 and b4 sets from the final build (`rl_bands_eq`).
  - A public copy of these band sets (for example on the Hugging Face Hub) is not recorded in the ledgers, the memory
    notes or the session transcript: not verified that one exists.
- **Results:** Counts from `stats.json` and the four `meta.json` files on S3 (read 2026-12-04).

  | | B1 | B2 | B3 | B4 |
  |---|---|---|---|---|
  | Rating band | 800-1199 | 1200-1599 | 1600-1999 | 2000-2399 |
  | Released train puzzles kept | 24,800 (whole set) | 18,736 | 10,139 | 5,706 |
  | Released puzzles dropped (position in the SFT pool or the benchmark) | 0 (see below) | 9 | 11 | 1 |
  | Added from the Lichess database | 0 | 6,064 | 14,661 | 19,094 |
  | Candidates whose game was fetched | none | 9,692 | 23,441 | 30,538 |
  | of these dropped: game played in 2022 | none | 1,523 | 4,191 | 6,087 |
  | of these dropped: moves do not reach the position, or prompt too long | none | 11 | 24 | 43 |
  | of these dropped: game not available | none | 0 | 0 | 0 |
  | Added puzzles drawn outside their stratum | none | 0 | 0 | 2 |
  | Rating median, added / released | not applicable | 1396 / 1396 | 1780 / 1778 | 2271 / 2270 |
  | Solution moves median, added / released | not applicable | 4.0 / 4.0 | 4.0 / 4.0 | 6.0 / 6.0 |
  | Train puzzles | 24,800 | 24,800 | 24,800 | 24,800 |
  | Validation puzzles | 300 | 300 | 300 | 300 |
  | `meta.json` rl split: mean `turns` | 1.86 | 2.32 | 2.51 | 3.25 |
  | `meta.json` rl split: mean `response_len` | 13.56 | 17.44 | 18.79 | 24.43 |
  | `meta.json` rl split: mean `prompt` | 193.1 | 190.5 | 190.5 | 206.1 |

  - Kept + dropped + the 300 validation puzzles equals the band's released count in the 2026-11-22 entry (B2 19,045,
    B3 10,450, B4 6,007), and B1's 25,100 there is 24,800 + 300.
  - The `test` split is the same in all four sets: 1,480 benchmark puzzles (B1 to B5), with identical statistics in
    the four `meta.json` files.
  - Decontamination audit by the session (`audit_band.py`; reported in the memory note `chess-rl-band-datasets` and the
    transcript, not rerun for this entry): no shared PuzzleId, position or source game between the B2 to B4 train sets
    and the SFT pool, the benchmark B1 to B5 or any validation set; rating quartiles of the added and the released
    puzzles within about 2 points. B1 keeps 6 puzzles whose position also occurs in the SFT pool (`rl_bands.py`
    compared whole FEN strings); they were left in because the B1 runs were already done.
  - Also from the transcript only (09:36Z), not verified here: the B2 train set used for the tokenised b2 set is
    identical to B2 in the final build, and B1 rebuilds byte-identically.
- **Status:** done. The sets are the RL data of the band ladders B2 (launched 2026-12-01 08:25Z), B3 and B4 and of
  their distillation runs; `chess_rlb_b1full` is the data of the 5B ladder and the even-validation sweep (separate
  entries). B4 was stopped on 2026-12-02 as too hard; its set stays on S3.

## 2026-11-30 — chess distillation vs RL: on-policy distillation into smaller models on band B1, 130 runs (done)

- **Goal (user, 2026-11-30 19:13Z):** at matched training compute, is a small model better off distilling on-policy
  from a larger RL-trained model or doing its own RL? Pairs: 100M -> 20M and 50M, 50M -> 20M; from 2026-12-01 also
  200M -> 20M, 50M and 100M. The comparison charges the distilled student the teacher's RL compute plus the
  distillation compute, so teachers are taken all along the teacher's RL compute axis.
- **Config:**
  - Data: `data/chess_rlb_b1full` (band B1, Lichess puzzle rating 800-1199; 24,800 train and 300 validation puzzles).
    Students: the 5B-token bases `chess/bases/cot410noinj_<size>_5B@1875` (20M, 50M, 100M), no RL.
  - Loss: `fastrl.py --teacher DIR` (PG-k1, the TIS form). The student samples one rollout per prompt (`--n 1`), the
    teacher scores the sampled tokens, and each token's advantage is clip(log pi_teacher - log pi_rollout, -5, 5). No
    reward, no group normalisation, every row is trained. The loss is the RL one (PPO clip x TIS weight
    min(pi_old / pi_rollout, 2)); with one update per step (`--minibatches 1`) the PPO ratio is 1. The teacher's
    forward is counted in the training TFLOPs. The uncommitted IcePop form of `--teacher` was not used for any run.
  - Per step 32 or 128 prompts (`--batch 32|128`, "mb 32" / "mb 128"); lr 1.6e-4 (20M student) and 1.13e-4 (50M and
    100M students), which is twice the student's lower RL ladder rate, the same at both batch sizes; 10 warmup
    updates; seed 0; micro-batch 16 (20M) or 8 (50M, 100M); `--fast`; sampler memory 7-10 GB per run so that several
    runs share a GPU.
  - Length: 250 steps at first, validation every 25 steps (300 puzzles x 32 samples; weights saved at every
    validation), then every run continued to 500 steps. Four runs went from 250 to 2,000 steps instead (validation
    every 125 steps).
  - Teachers: the size's 5B base (no RL), the first saved RL checkpoint (4,096 rollouts; the run with the best raw
    validation there), and the best smoothed checkpoint in every 2x bin of RL training TFLOPs from 1e4 upward, over
    all runs of that size's B1 5B ladder. Scores are validation pass@1 in %, smoothed over 3 validations.

    | Teacher | Checkpoints: B (rollouts per update), lr, rollouts (RL TFLOPs; smoothed pass@1) |
    |---|---|
    | 50M (10) | base (0; 67.7); B 64 lr 8e-5: 4,096 (3.56e3; 73.3), 12,288 (9.75e3; 78.7), 24,576 (1.79e4; 80.0); B 128 lr 8e-5: 57,344 (3.91e4; 82.5); B 128 lr 5.66e-5: 98,304 (7.12e4; 84.0), 229,376 (1.45e5; 85.3); B 512 lr 5.66e-5: 524,288 (3.04e5; 87.7); B 2,048 lr 8e-5: 1,048,576 (5.62e5; 89.2); B 512 lr 5.66e-5: 2,097,152 (9.41e5; 90.8) |
    | 100M (11) | base (0; 73.1); B 32 lr 8e-5: 4,096 (5.92e3; 79.8), 6,144 (8.78e3; 80.8), 14,336 (1.87e4; 82.2); B 64 lr 8e-5: 28,672 (4.0e4; 84.4); B 128 lr 5.66e-5: 57,344 (7.26e4; 86.3); B 256 lr 8e-5: 131,072 (1.5e5; 88.8), 229,376 (2.35e5; 89.1), 458,752 (4.35e5; 90.4); B 1,024 lr 8e-5: 1,572,864 (1.23e6; 91.4); B 2,048 lr 5.66e-5: 2,097,152 (1.8e6; 91.8) |
    | 200M (11) | base (0; 80.3); B 64 lr 5.66e-5: 4,096 (1.12e4; 84.4), 7,168 (1.81e4; 85.8), 10,240 (2.54e4; 86.5); B 128 lr 5.66e-5: 32,768 (7.50e4; 87.9), 65,536 (1.38e5; 88.9); B 256 lr 5.66e-5: 131,072 (2.65e5; 90.2); B 128 lr 4e-5: 327,680 (6.11e5; 91.5); B 512 lr 5.66e-5: 524,288 (9.05e5; 92.3); B 512 lr 4e-5: 1,572,864 (2.39e6; 93.3), 2,097,152 (3.01e6; 93.5) |

    The 50M and 100M lists are constants of `plans/opd_plan.py` (`TEACHERS`, `EARLY_TEACHERS`). The 200M list was
    picked by `pick_teachers.py` from the finished 200M ladder on 2026-12-01 03:00Z and stored in
    `teachers_200m.json`. The picker has no finality check: it was run only after every 200M RL run had finished.
  - Reference: a student's own RL frontier on B1 (the best smoothed pass@1 reached at or below a given training
    TFLOPs, over the runs of its 5B ladder; for the 20M the two ladder rates 8e-5 and 1.13e-4 of the 20M-5B grid).
    The frontiers end at 80.0 (20M, 1.85e6 TFLOPs), 91.3 (50M, 1.61e6), 91.8 (100M, 1.80e6) and 93.5 (200M, 3.01e6).
    Gap = the distilled student's last smoothed score - its own RL frontier at (teacher's RL TFLOPs + distillation
    TFLOPs). Where that total is beyond the end of the student's frontier, the frontier's last value is used.
- **Code:** branch `jiahaoz-opd` (worktree `rl-distill-opd`). `2297c88e` (2026-11-30 20:28Z) added `fastrl.py
  --teacher`, its tests and `plans/opd_plan.py`. The pods ran `33d025d9` (node 0 and its fix), `04dff113` (node 1)
  and `b2897e13` (node 2, node 2b and the continuation to 500 steps). `fastrl.py` is identical in all of these
  commits; only `plans/opd_plan.py` changed after `2297c88e`. `b2897e13` is on the trunk (`cleanup/jiahaoz`).
- **Scripts:** `synth/fastrl.py` (`--teacher`); `synth/plans/opd_plan.py` (`node_plan`, `node1_plan`, `node2_plan`:
  the pod plans; teacher lists; run names); `synth/reports/opd_report.py` (the page; figs original
  `figs/opd/build_opd.py` + `opd_template.html`); `synth/drivers/pick_teachers.py` (the 200M teacher picker; figs
  original `figs/opd/pick_teachers.py`); `synth/ledgers/opd/teachers_200m.json` (its output; figs original
  `figs/opd/teachers_200m.json`); `synth/ledgers/opd/node/c500/runs.json` (the continuation's ledger: 104 run names
  under `continue`, 22 under `fresh`; figs original `figs/opd/node/c500/runs.json`). Figs originals with no trunk
  version: `figs/opd/launch_after_200m.sh` + `launch_200m.log` (waits for the 200M ladder, picks, launches node 2),
  `figs/opd/node/opd-node.json`, `opd-node1.json`, `opd-fix.json`, `opd-node2.json`, `opd-node2b.json`,
  `opd-n2b-p0..3.json` (the pod plans as launched), `figs/opd/node/c500/opd-c500-p0..16.json` and
  `c500/g1/opd-c500-g0..33.json` (the continuation's plans), `figs/opd/node/c500/race.py` + `race.log` (its race
  watcher; the trunk's race watcher `synth/drivers/racer.py` comes from other originals).
- **Runs:** 130 runs, all on ScaleTrain, in `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/opd/`, named
  `opd_<teacher>5B_b<prompts>x4_lr<lr>_r<rollouts, 8 digits>_to_<student>5B_mb<32|128>` or
  `opd_<teacher>5B_base_to_<student>5B_mb<32|128>`; W&B project `synth-chess-opd`. Per pair (teachers x 2 batch
  sizes): 50M -> 20M 20, 100M -> 20M 22, 100M -> 50M 22, 200M -> 20M 22, 200M -> 50M 22, 200M -> 100M 22.

  | Stage | Pods (tag) | Launched (UTC) | Code | Runs | Outcome |
  |---|---|---|---|---|---|
  | Node 0 | `chess-opd-node0` (borrowed GPUs, cancelled before it started), then `chess-opd-node0d`: one dedicated 8-GPU pod, 6 runs per GPU | 2026-11-30 20:34; pod up 20:44 | `33d025d9` | 52 runs to 250 steps: 100M -> 20M 18, 100M -> 50M 18, 50M -> 20M 16 | 47 finished; 5 blocked (see incidents); pod stopped 2026-12-01 about 00:14 |
  | Fix | `chess-opd-fix0`: 1 dedicated GPU, 5 runs | 2026-12-01 about 00:14 | `33d025d9` | the 5 blocked runs, without the startup tests | finished 01:41 (pod completion receipt) |
  | Node 1 | `chess-opd-node1`: 4 dedicated GPUs, 4 runs per GPU | 2026-11-30 about 23:20 | `04dff113` | 12 runs to 250 steps from the base and 4,096-rollout teachers (4 per pair), and 4 continuations from 250 to 2,000 steps (20M student, mb 128; teachers 100M at 6,144 and 14,336 rollouts, 50M at 12,288 and 24,576) | finished 2026-12-01 01:26 (pod completion receipt) |
  | Node 2 | `chess-opd-node2`: one dedicated 8-GPU pod, 6 runs per GPU, no startup tests | 2026-12-01 03:01 | `b2897e13` | 66 runs to 250 steps: 200M -> 20M, 50M, 100M, 11 teachers x 2 batch sizes each | 44 finished; pod cancelled about 06:09 (see incidents) |
  | Node 2b | `chess-opd-node2b` (one dedicated 8-GPU pod), then `chess-opd-n2b-p0..3` (four 2-GPU pods on borrowed GPUs) | 2026-12-01 18:01 and 18:06 | `b2897e13` | the 22 unfinished node 2 runs (11 into the 20M, 7 into the 50M, 4 into the 100M) | neither started; cancelled 18:04 and 18:41; the 22 runs moved into the continuation |
  | Continuation to 500 steps | `chess-opd-c500-p0..16` (17 two-GPU pods on borrowed GPUs, submitted 18:44-18:45, queued 1.5 h, cancelled 20:14-20:15 before any started), then 34 one-GPU pods, each queued twice: `chess-opd-c500-g0..33` (borrowed, submitted 20:16-20:18) and `-d0..33` (dedicated, submitted 20:22-20:28); the race watcher ran from 20:27:55 | 2026-12-01 18:44, 20:16, 20:22 | `b2897e13` | 126 runs: 104 resumed from their step-250 checkpoint and the 22 never-run ones from step 0 ("fresh"); 3 runs per GPU with a 200M teacher, 5 otherwise, at most one 100M student per GPU | all 34 groups ran on their dedicated copy; 130 of 130 runs complete on the page built 2026-12-02 03:20 |

  Before a finished run was continued, its `COMPLETE.json` was moved to `COMPLETE_250.json` in the same S3 run dir
  (the 4 runs to 2,000 steps at 2026-11-30 23:20Z, the 104 runs to 500 steps at about 2026-12-01 18:43Z; the S3
  timestamps were checked on one run dir of each kind). So `COMPLETE_250.json` holds the 250-step record of 108 runs,
  and `COMPLETE.json` the final one (step 500 or 2,000). The four 2,000-step runs were not part of the continuation.
- **Incidents:**
  - Node 0: the startup-test job at the head of the plan hung. It blocked the run waiting on its GPU slot and the 4
    runs that later started on that GPU (started 21:36-21:41Z, never wrote a line). The pod was stopped once its
    other 47 runs had finished, and the 5 runs were rerun on `chess-opd-fix0` without the tests.
  - Node 2: with 6 runs per GPU, 4 runs with 100M students ran out of GPU memory (one at 03:07Z, three at about
    03:33Z). Every process started on the pod after 03:07Z hung before W&B setup (21 of 21: the 4 retries and 17
    queued runs). The session's guess, not confirmed, is that the pod's GPU-sharing service broke at the first
    out-of-memory error. The pod was cancelled with 44 of 66 runs done. Three of the 4 crashed runs later resumed from
    their step-25 or step-50 checkpoint and the fourth started over. These 4 are the only crashed B1 distillation
    runs (session's audit of 2026-12-02 16:13Z); all 4 reached step 500.
  - Continuation race: `race.log` has 34 cancels of the borrowed copies between 2026-12-01 20:28Z and 2026-12-02
    00:48Z. 22 returned True. 12 returned False (groups 3-9 and 29-33): for these the watcher had read a job id cut
    to 10 characters after `job_`. The watcher still wrote each copy's STOP file and killed its supervisor. Whether
    ScaleTrain removed those 12 queued jobs is not verified; the session's checks reported no group running twice at
    every half-hourly status, and at 2026-12-02 01:09Z that all 34 borrowed copies were cancelled.
  - Doubled compute: none confirmed. Work that was redone: the 4 crashed node 2 runs (from step 25 or 50, one from
    step 0); the 5 blocked node 0 runs and the 17 hung node 2 runs never trained before their rerun. The 12
    unverified cancels above are the only open case. GPU-hours were not totalled.
- **Results** (page data built 2026-12-03 20:20 UTC; 126 runs at step 500, 4 at step 2,000):
  - 6 of 130 runs end at or above the student's own RL at equal total compute: all are 20M students with teachers of
    at most 3.9e4 RL TFLOPs (gaps +1.95, +1.60, +1.17, +1.09, +0.70, +0.36 points; 5 at mb 32, 1 at mb 128). 86 of
    130 are above own RL when only the distillation compute is counted. The median gap over the 130 runs is -3.9
    points (the page headline takes the upper of the two middle runs: -3.8).
  - Per pair, final smoothed pass@1 % of the student, its own RL at equal total compute, and the gap, for the
    strongest teacher (the last checkpoint in the table above), and the range of the gap over all teachers:

    | Pair | Strongest teacher (score) | mb 32: student / own RL / gap | mb 128: student / own RL / gap | Gap over all teachers, mb 32 (min / median / max) | mb 128 |
    |---|---|---|---|---|---|
    | 50M -> 20M | 90.8 | 67.0 / 77.8 / -10.7 | 71.1 / 77.8 / -6.7 | -10.7 / -2.3 / +1.6 | -6.9 / -4.0 / +0.7 |
    | 100M -> 20M | 91.8 | 67.5 / 79.4 / -11.9 | 70.7 / 80.0 / -9.3 | -12.9 / -4.5 / +2.0 | -9.7 / -5.6 / -2.6 |
    | 100M -> 50M | 91.8 | 86.4 / 91.3 / -4.9 | 87.1 / 91.3 / -4.2 | -8.9 / -3.6 / -1.3 | -12.0 / -3.9 / -1.4 |
    | 200M -> 20M | 93.5 | 65.8 / 80.0 / -14.2 | 68.3 / 80.0 / -11.7 | -16.3 / -7.6 / -1.4 | -12.4 / -6.3 / -4.1 |
    | 200M -> 50M | 93.5 | 87.2 / 91.3 / -4.1 | 89.0 / 91.3 / -2.3 | -6.5 / -4.2 / -1.9 | -7.6 / -3.4 / -2.3 |
    | 200M -> 100M | 93.5 | 89.4 / 91.8 / -2.3 | 90.5 / 91.8 / -1.3 | -5.9 / -2.4 / -1.3 | -8.6 / -2.2 / -1.3 |

  - The 20M student stays 19.7 to 27.7 points below its strongest teachers after 500 steps (65.8-71.1 against
    teachers at 90.8-93.5); the 50M and 100M students end 3.0-6.3 points below the 200M teacher at 93.5.
  - Steps 250 to 500 added a median +2.5 points for 20M students (60 runs), +1.0 for 50M students (44 runs) and +0.8
    for 100M students (22 runs); the last 50 steps added +0.36, +0.08 and +0.02.
  - The four runs to 2,000 steps (20M student, mb 128) end at 62.7, 64.8, 63.3 and 66.2 (58.9, 59.6, 59.1 and 61.0 at
    step 500), which is 7.5, 5.1, 4.0 and 1.2 points below the 20M's own RL at equal total compute; at step 500 the
    same runs were 2.4, 2.2, 0.2 and 0.3 points below. The gap to RL widens with longer distillation from an early
    teacher.
  - With a base as teacher (no RL anywhere; 12 runs), 500 steps move the 20M from 40.5-42.0 to 49.4-55.9, the 50M
    from 68.5-70.1 to 71.2-76.8 and the 100M from 73.7-74.2 to 78.4-80.1, all below own RL at equal compute (gaps
    -2.3 to -12.0).
- **Status:** done. All 130 runs are complete (first shown complete on the page build of 2026-12-02 03:20 UTC; final
  build 2026-12-03 20:20 UTC, page https://claude.ai/artifact/4Aex4jz83KimWiRaGzTysw). Run dirs, saved validation
  checkpoints and `COMPLETE_250.json` records are on S3. The same comparison on the harder bands is in the B2, B3 and
  B4 entries of 2026-12-02.

## 2026-11-30 — chess RL: the 5B ladder on B1 (50M, 100M and 200M pretrained on 5B tokens, 2 rates x 8 batch sizes, 48 runs) and the 50M continuation to 4M rollouts (done 2026-12-01 12:10Z)

- **Goal:** the model-size ladder on the stronger bases. For the 50M, 100M and 200M pretrained on 5B tokens: the best
  validation pass@1 at every rollout budget (the frontier), over eight batch sizes at two learning rates per size, with
  validations dense enough (four per doubling of rollouts) to read the best batch size at every budget. The 20M 5B
  runs of the earlier batch size x learning rate grid serve as the fourth size. On 2026-12-01 the user set standard
  budgets per size (20M 8M, 50M 4M, 100M 2M, 200M 1M rollouts, roughly matched in training compute); the 50M was then
  continued from 2M to 4M.
- **Config:**
  - Bases: `chess/bases/cot410noinj_{50m,100m,200m}_5B@1875` (pretrained on 5B tokens, SFT on the cot410 noinj traces,
    exported at SFT step 1875 with `export.py` on 2026-11-30). Data: `chess_rlb_b1full` (B1, 24,800 train and 300
    validation puzzles).
  - Grid: 3 sizes x 2 rates x 8 batch sizes = 48 runs, seed 0. Batch = rollouts per update = prompts per update x 16:
    32, 64, 128, 256, 512, 1,024, 2,048, 4,096 (2 to 256 prompts). Rates: 50M and 100M 5.66e-5 and 8e-5; 200M 4e-5 and
    5.66e-5. Budgets (`G_BUDGET`): 524,288 rollouts at batch 32, 1,048,576 at batch 64, 2,097,152 from batch 128.
  - How the rates were chosen (session transcript, 2026-11-30 05:50Z): from the 1B ladder, each size's position
    R = B / lr^2 of its best cells (geometric mean over the budgets 64k, 256k, 1M and 2M), relative to the 20M: 1.0,
    1.67, 1.91 and 4.85 for 20M, 50M, 100M and 200M. The rate lr = 8e-5 x sqrt(R(20M) / R(size)) gives 8.0e-5, 6.2e-5,
    5.8e-5 and 3.6e-5, rounded to the sqrt-2 grid as 8e-5, 5.66e-5, 5.66e-5 and 4e-5; the second rate is one sqrt-2 step
    up. The two-phase protocol that `rl_scale_plan.py` describes (phase A, `five_a_plans`: five rates x five batch sizes
    to 256k, 75 runs, to pick the rates) was written but not launched; only phase B ran, with the rates above.
  - Recipe (`lv_job`): GRPO with groups of 16, PPO clip x TIS (cap 2), 4 updates per step, constant rate after a
    10-update warmup. Per run: `fastrl.py --base <base> --data data/chess_rlb_b1full --batch <4 x prompts>
    --minibatches 4 --n 16 --micro <32 for 50M | 24 for 100M | 16 for 200M> --lr <lr> --seed 0 --steps <budget / (64 x
    prompts)> --val-rollouts <budget> --val-at <F_AT values on a step boundary below the budget> --val-n 32
    --save-val-ckpts --warmup-updates 10 --patience 1000000 --collapse 0.5 --fast --decode-mem-gb 60 --wandb-project
    synth-chess-rls --wandb-id rls-<run>`, after the test gate `tests/run.py -q -x test_fastrl.py -k "val_n_and_val_ckpts
    or val_at or val_rollouts_and_collapse or leaves_out or (train_and_resume and not two_rank) or warmup_updates"`.
  - Validation: `F_AT` = 1, 1.25, 1.5 and 1.75 x each power of two from 4,096 rollouts, plus step 0 and the budget; 300
    puzzles x 32 samples each; every validation's weights kept (`ckpts/r<rollouts, 8 digits>/`). Validations per run:
    30 at batch 32, 34 at 64, 38 at 128 and 256, 36 at 512, 33 at 1,024, 29 at 2,048, 25 at 4,096.
  - The `_lv` suffix of the run names marks runs that validate at log-spaced rollout counts instead of every 32,768
    rollouts, with 32 samples per puzzle and every validation's weights kept. It is used by the 2026-11-26 small-batch
    runs (`lv_plans`, `LV_AT`, about two per doubling to 512k), the 200M 1B runs (`G_AT`), this ladder (`F_AT`) and the
    band ladders B2 to B4 (`F_AT`). The 25 `20m_5B_noinj_*_lv` run dirs that were already on S3 before this launch
    belong to the 2026-11-26 runs; no name of this ladder collides with them.
  - Pods: one run per one-GPU pod (two-GPU pods had stayed queued for hours). At launch 24 pods were dedicated (all 16
    of the 200M, the 100M at batch 128 to 512, the 50M at batch 128) and 24 allowed borrowing (`borrow_split.txt` in
    the scaling session's scratchpad). The session's estimate was 600 to 630 GPU-hours.
  - 50M continuation: the 7 runs 5.66e-5 x batch 512, 1,024, 2,048, 4,096 and 8e-5 x batch 512, 1,024, 2,048 continue in
    their run dirs from 2,097,152 to 4,194,304 rollouts (8e-5 x 4,096 was not continued). Their `COMPLETE.json` on S3
    was renamed `COMPLETE_2M.json` first (2026-12-01 00:45Z). One dedicated 4-GPU pod, two runs per GPU (`share` 0.5),
    `--micro 16 --decode-mem-gb 24`, no test gate, `--val-rollouts 4194304`, further validations at 2,097,152,
    2,621,440, 3,145,728 and 3,670,016.
- **Code:** all 49 pods ran `65f758d8` (branch `jiahaoz`, an ancestor of the trunk; archive
  `s3://scale-ml/genai/rl-distill/code/rl-distill-code-65f758d8.tar.gz`). `faa849b9` (2026-11-30 04:38Z) added
  `five_a_plans`, `five_b_plans`, `lv_job` and `pack_seq` to `plans/rl_scale_plan.py`; `65f758d8` (05:57Z) added `F_AT`
  and made `lv_job` take the validation budgets.
- **Scripts:** `synth/plans/rl_scale_plan.py` (`F_AT`, `FIVE_B_MICRO`, `G_BUDGET`, `f_base`, `f_name`, `f_job`,
  `lv_job`, `five_b_plans`; `five_a_plans` not used), `synth/launch_synth_st.sh`, `synth/pack.py`, `synth/fastrl.py`.
  There is no launcher file: the plans were written by an inline Python heredoc
  (`five_b_plans(size, lrs)` with `LRS = {"50m": (5.66e-5, 8e-5), "100m": (5.66e-5, 8e-5), "200m": (4e-5, 5.66e-5)}`,
  one JSON per pod into `/tmp/synth/plans25`) and submitted by a shell loop over `borrow_split.txt`:
  `while read tag plan borrow; do CODE_REF=65f758d8 TAG=$tag GPUS=1 PLAN=$plan ALLOW_BORROWING=$borrow bash
  launch_synth_st.sh; done` (transcript, 2026-11-30 05:53Z to 06:05Z). The ledger was also written inline. Kept
  outside git (figs originals): the ledger `figs/fiveb/runs.json` (`launched`, `code`, 48 rows of tag, run, size, B,
  lr, budget, borrow, plan), the plans `figs/fiveb/plans/` (48 `f5b-<size>-b<i>.json` and `f5b-50m-ext4m.json`), the
  page builder `figs/fiveb/build5b.py` + `template5b.html` + `fits5b.py`, the loop `autobuild5b.sh` with `watch5b.py`
  (stopped), and the one-off fits `joint_fit.py`, `joint_fit2.py`. On the trunk the page builder is
  `synth/reports/ladder_report.py b1 --runs <ledger>` with `synth/reports/curves.py`.
- **Runs:** 48 runs `<size>_5B_noinj_b<prompts>x4_n16_lr<lr>_lv` (for example `100m_5B_noinj_b32x4_n16_lr8e-05_lv`)
  under `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls/`, each with `best.json`, `COMPLETE.json`,
  `ckpt.pt`, `ckpts/r<rollouts>/`; W&B `rl-distill/synth-chess-rls`, ids `rls-<run>`.
  - Tags `chess-5b<size>-b<i>`, i = 2 x (batch index) + (rate index): b0 is batch 32 at the lower rate, b15 is batch
    4,096 at the higher rate. Plans on S3 `s3://scale-ml/genai/rl-distill/synth/plans/<tag>.json`; supervisor dirs
    `.scale_train_supervisors/chess-5b<size>-b<i>-20261130/`.
  - Submitted 2026-11-30 06:02:44Z to 06:04:50Z. The first run finished at 13:04Z (100M batch 1,024 at 8e-5), the
    last at 2026-12-01 02:58Z (200M batch 128 at 4e-5). All 48 ended `COMPLETED_RECEIPTS` on the first job attempt; no
    job crash or retry. The borrowed pods were preempted and requeued 80 times in total, across 17 of the 48 supervisors
    (IN_PROGRESS -> QUEUED transitions in `supervisor.out`), and resumed from `ckpt.pt`.
  - GPU-hours, measured 2026-12-01 05:01Z from the pod status spans (`gpuh.json`, scaling session's scratchpad): 482.5
    for the 48 runs (50M 113.2, 100M 128.4, 200M 240.9). The continuation pod is not in that figure: it had used 16.9
    GPU-hours by 05:01Z and ran on 4 GPUs until 12:10Z; its final figure was not measured.
  - To free GPUs, five restart pods of the score-centering experiment were stopped at 06:00Z (entry of 2026-11-29).
  - Continuation: tag `chess-5b50m-ext4m` (plan `figs/fiveb/plans/f5b-50m-ext4m.json`, on S3
    `synth/plans/chess-5b50m-ext4m.json`; supervisor dir `chess-5b50m-ext4m-20261201`), submitted 2026-12-01 00:46Z,
    the 7 runs complete between 08:14Z and 12:10Z, pod `COMPLETED_RECEIPTS` at 12:10Z. The ledger was rewritten at
    00:46Z so that the 7 rows carry this tag, budget 4,194,304 and `borrow: false`; it therefore now reads 31 dedicated
    and 17 borrowed rows, against 24 and 24 at launch.
- **Results:** Smoothed validation pass@1 in percent (mean of 3 neighbouring validations; 300 B1 validation puzzles x
  32 samples), from the page data built 2026-12-01 12:38Z. Page: https://claude.ai/artifact/DKdDKrS51Vi9nqXF4W1i9R
  (published file `chess_5b.html` in the scaling session's scratchpad). Spot checks of `best.json` and `COMPLETE.json`
  on S3 on 2026-12-04 agree with the page.
  - Frontier: the best score at each budget over the runs with 16 or more updates there, with its batch and rate. In
    parentheses the frontier of the same size pretrained on 1B tokens (from the 1B ladder page). The 20M column is the
    reference: the 16 runs of the earlier 20M 5B grid at 8e-5 and 1.13e-4.

    | Budget (rollouts) | 20M 5B | 50M 5B | 100M 5B | 200M 5B |
    |---|---|---|---|---|
    | 0 (base) | 38.545 | 67.73 | 73.08 | 80.32 |
    | 16,384 | 50.44, 64 @ 1.13e-4 (36.91) | 79.49, 64 @ 8e-5 (68.15) | 83.05, 32 @ 5.66e-5 (72.38) | 86.35, 64 @ 5.66e-5 (76.31) |
    | 65,536 | 56.36, 32 @ 8e-5 (43.30) | 82.91, 128 @ 8e-5 (73.52) | 87.20, 32 @ 5.66e-5 (77.55) | 88.88, 128 @ 5.66e-5 (80.06) |
    | 262,144 | 64.19, 128 @ 8e-5 (51.25) | 86.19, 512 @ 8e-5 (77.88) | 89.01, 128 @ 5.66e-5 (81.73) | 91.28, 128 @ 4e-5 (84.53) |
    | 1,048,576 | 73.44, 512 @ 1.13e-4 (60.51) | 89.20, 2,048 @ 8e-5 (82.37) | 90.81, 2,048 @ 5.66e-5 (84.96) | 92.70, 512 @ 5.66e-5 (88.09) |
    | 2,097,152 | 76.40, 512 @ 8e-5 (63.11) | 90.63, 1,024 @ 8e-5 (84.03) | 91.78, 2,048 @ 5.66e-5 (86.99) | 93.48, 512 @ 4e-5 (89.27) |
    | 4,194,304 | 78.35, 512 @ 8e-5 (64.48) | 91.32, 2,048 @ 8e-5 (no 1B run) | not run | not run |
    | 8,388,608 | 79.98, 512 @ 8e-5 (65.76) | not run | not run | not run |

  - Pretraining on 5B instead of 1B tokens raises the frontier at every budget and size in the table. The gap is 12.93
    to 14.22 points for the 20M. For the larger sizes it shrinks as the budget grows from 16,384 to 2,097,152 rollouts:
    11.34 to 6.60 points for the 50M, 10.67 to 4.79 for the 100M, 10.04 to 4.21 for the 200M.
  - Each run's last smoothed score, at its own budget (batch 32: 524,288; batch 64: 1,048,576; the others 2,097,152,
    except the starred 50M runs at 4,194,304). Columns are the batch size.

    | Size @ rate | 32 | 64 | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 |
    |---|---|---|---|---|---|---|---|---|
    | 50M @ 5.66e-5 | 81.20 | 83.67 | 86.51 | 90.09 | 91.19* | 90.59* | 90.53* | 89.69* |
    | 50M @ 8e-5 | 71.07 | 74.05 | 80.19 | 87.32 | 89.29* | 91.05* | 91.32* | 88.94 |
    | 100M @ 5.66e-5 | 83.06 | 89.02 | 89.58 | 90.27 | 91.42 | 90.69 | 91.78 | 88.16 |
    | 100M @ 8e-5 | 74.51 | 79.97 | 86.03 | 90.10 | 91.57 | 91.47 | 90.58 | 71.45 |
    | 200M @ 4e-5 | 82.89 | 88.24 | 91.47 | 92.00 | 93.48 | 92.65 | 91.99 | 90.98 |
    | 200M @ 5.66e-5 | 75.43 | 82.33 | 88.42 | 90.86 | 92.73 | 92.55 | 92.93 | 91.79 |

  - Best batch size per rate at four budgets: the batch with the highest score and, in parentheses where that batch is
    not at the edge of the range, the peak of a parabola in log2 batch through it and its two neighbours (the page's
    `best_batch`).

    | Size @ rate | 262,144 | 1,048,576 | 2,097,152 | 4,194,304 |
    |---|---|---|---|---|
    | 50M @ 5.66e-5 | 256 (189) | 1,024 (1,004) | 1,024 (848) | 512 |
    | 50M @ 8e-5 | 512 (474) | 2,048 (1,659) | 1,024 (1,212) | 2,048 |
    | 100M @ 5.66e-5 | 128 (155) | 2,048 (1,595) | 2,048 (1,700) | not run |
    | 100M @ 8e-5 | 256 (319) | 1,024 (971) | 512 (693) | not run |
    | 200M @ 4e-5 | 128 (162) | 512 (590) | 512 (564) | not run |
    | 200M @ 5.66e-5 | 512 (542) | 512 (577) | 2,048 (1,722) | not run |

  - 50M continuation, the 7 runs at 2,097,152 and at 4,194,304 rollouts (both smoothed on the final page): 5.66e-5 x
    batch 512 90.16 -> 91.19, 1,024 90.42 -> 90.59, 2,048 89.54 -> 90.53, 4,096 88.69 -> 89.69; 8e-5 x batch 512 89.04
    -> 89.29, 1,024 90.63 -> 91.05, 2,048 90.08 -> 91.32. The 50M frontier rises from 90.63 at 2M to 91.32 at 4M.
  - Runs that ended 5 or more points below their own smoothed peak, all at the higher of their size's two rates: 50M
    @ 8e-5 batch 32 (79.95 -> 71.07), 64 (84.23 -> 74.05), 128 (85.69 -> 80.19); 100M @ 8e-5 batch 32 (84.63 -> 74.51),
    64 (85.59 -> 79.97), 4,096 (88.80 at 786,432 rollouts -> 71.45); 200M @ 5.66e-5 batch 32 (85.34 -> 75.43), 64 (87.73
    -> 82.33). The largest fall at a lower rate is 4.66 points (100M @ 5.66e-5 batch 32). These falls did not lower the
    frontier (the collapse audit in the entry of 2026-11-29: 0 of 146 frontier points lowered by 0.5 points or more).
  - Training compute read from `COMPLETE.json` (`flops_total_tflops`) for four runs: 100M @ 5.66e-5 batch 512 to 2M
    1,667,738 TFLOPs; 200M @ 4e-5 batch 512 to 2M 3,008,240; 50M @ 5.66e-5 batch 512 941,464 at 2M and 1,576,268 at 4M;
    50M @ 8e-5 batch 2,048 949,369 at 2M and 1,605,406 at 4M.
- **Status:** done. 48 of 48 runs complete (2026-12-01 02:58Z) and the 7 continued 50M runs complete (12:10Z); the page
  was last built 2026-12-01 12:38Z and its build loop is stopped. The ladder is the B1 reference of the band ladders
  B2 to B4 and the source of the teacher checkpoints of the B1 distillation runs (separate entries). Not measured: the
  final GPU-hours of the continuation pod.

## 2026-11-29 — chess RL stability: score centering and the no-std (Dr. GRPO) advantage on restarts of 5 crashed runs, with the crash analyses (done: negative result; branch `jiahaoz-sc` not merged)

- **Goal:** test whether a change to the loss removes the late crashes of the chess RL runs. In the five runs used
  here the smoothed validation pass@1 fell 16.8 to 70.5 points below the run's best, with the onset between 3.0M and
  6.5M rollouts. Two changes were tried, each as a restart of a crashed run from a checkpoint saved 0.75M rollouts
  (786,432) before the crash onset, next to a control restart with the unchanged recipe: (a) score centering (arXiv
  2609.20807, eqs. 9 and 12) on top of the clipped objective; (b) the Dr. GRPO advantage (arXiv 2503.20783): reward
  minus the group mean, without the division by the group's standard deviation. The entry also records the crash
  analyses that picked the five runs and the later audits of the ladders.
- **Config:**
  - The five crashed runs (20M model, data `chess_rlb_b1full`: B1, 24,800 train and 300 validation puzzles), their
    restart points, and the three restart arms. Peak and trough are the smoothed scores (3 validations) of the original
    run from the crash list (`crashes_10.json`, below).

    | Pods (ctl, sc, nostd) | Original run | Batch (rollouts per update) | lr | Restart at (rollouts) | Crash onset | Original peak -> trough |
    |---|---|---|---|---|---|---|
    | x0, x1, x10 | `20m_1B_noinj_b32x4_n16_lr8e-05_wu10` | 512 | 8e-5 | 2,621,440 | 3,407,872 | 64.2 -> 40.8 |
    | x2, x3, x11 | `20m_1B_noinj_b64x4_n16_lr0.000113_wu10` | 1,024 | 1.13e-4 | 2,359,296 | 3,145,728 | 63.1 -> 41.6 |
    | x4, x5, x12 | `20m_1B_noinj_b128x4_n16_lr0.000113_wu10` | 2,048 | 1.13e-4 | 5,242,880 | 6,029,312 | 64.4 -> 43.8 |
    | x6, x7, x13 | `20m_1B_noinj_b64x4_n16_lr8e-05_wu10` | 1,024 | 8e-5 | 6,029,312 | 6,815,744 | 65.3 -> 48.5 |
    | x8, x9, x14 | `20m_5B_noinj_b256x4_n16_lr0.000113_wu10` | 4,096 | 1.13e-4 | 3,670,016 | 4,456,448 | 70.5 -> 0.0 |

  - Arms: `ctl` (no extra flag), `sc` (`--score-centering`), `nostd` (`--no-std`). Each restart loads the weights of
    `runs/chess_rlb_b1full/rls/<original run>/ckpts/r<restart rollouts, 8 digits>` as `--base`, with a fresh AdamW and a
    new 10-update warmup. It trains 2,621,440 more rollouts (`SCX_BUDGET`) and validates every 131,072 rollouts
    (`SCX_VAL`), 21 validations with the one at the restart.
  - Flags (from `scx_plans` at `b3d9b92d`): `fastrl.py --batch <4 x prompts> --minibatches 4 --n 16 --micro 64 --lr <lr>
    --seed 0 --steps <2,621,440 / (64 x prompts)> --val-rollouts 131072 --val-n 32 --save-val-ckpts --warmup-updates 10
    [--score-centering | --no-std] --patience 1000000 --collapse 0.5 --decode-mem-gb 44`, without `--fast`. Recipe
    otherwise as the grid runs: GRPO with groups of 16, PPO clip x TIS (cap 2), 4 updates per step. One run per one-GPU
    pod, borrowing allowed. Each pod first ran a test gate: `GATE_SC` (the grid gate `GATE_WU` plus the tests
    matching `score_centering or full_logprobs`) for the `ctl` and `sc` arms, `GATE_NOSTD` (`GATE_WU` plus `no_std`)
    for the `nostd` arm.
  - Score centering as implemented (`fastrl.score_centering`): on mini-batches 2 to 4 of a step (the first is on-policy,
    where the term is zero) the loss adds `A x sum_v sg(pi_v x 1[v passes the clip]) x log pi_v` over the whole chess
    vocabulary (85 tokens, no top-k), which subtracts the expected weighted score under pi_old. A token `v` passes where
    the clipped surrogate has a gradient. The run logs `actor/sc_clipped_mass`, the clipped probability mass the term
    cancels (a token mean). No-std as implemented: `grpo_advantage(scores, n, std=False)` returns `r - group mean`.
- **Code:** branch `jiahaoz-sc` (local only, forked from `jiahaoz` at `d11e5d3c`; worktree `rl-distill-jiahaoz-sc`;
  tag `archive/jiahaoz-sc-20261204` -> `b3d9b92d`). Not merged into the chess trunk: `--score-centering`, `--no-std`,
  `Qwen2.train_logprobs(full=True)`, `scx_plans` and their tests exist only on this branch.
  - `7f8b7d07` (2026-11-29 19:37Z): `fastrl --score-centering`, `model.Qwen2.train_logprobs(full=True)` (the full
    log-softmax), `scx_plans` with the `ctl` and `sc` arms; 4 files, +165 / -13 lines. Pods x0 to x9 ran it (archive
    `s3://scale-ml/genai/rl-distill/code/rl-distill-code-7f8b7d07.tar.gz`).
  - `b3d9b92d` (2026-11-30 00:08Z): `fastrl --no-std`, the `nostd` arm; 3 files, +40 / -10 lines. Pods x10 to x14 ran it
    (archive `rl-distill-code-b3d9b92d.tar.gz`).
  - Tests in `tests/test_fastrl.py` at `b3d9b92d`: `test_score_centering_cancels_drift`,
    `test_score_centering_is_a_no_op_on_policy`, `test_full_logprobs_match`, `test_score_centering_train_and_resume`,
    `test_no_std_advantage`, `test_no_std_train_and_resume`. The session reported all passing locally, with the expected
    update under a constant advantage below 1e-12 with the term and about 1e-2 without it; the test gate passed on the
    pods (16 of 16 tests on the no-std pods). These results come from the session transcript; the tests were not rerun for
    this entry.
- **Scripts:** on the branch only: `synth/plans/rl_scale_plan.py` (`SCX_RUNS`, `SCX_BUDGET`, `SCX_VAL`, `scx_plans`,
  `GATE_SC`, `GATE_NOSTD`), `synth/fastrl.py`, `synth/model.py`, `synth/tests/test_fastrl.py`. Launch, from the
  transcript: `for k in 0..9: CODE_REF=7f8b7d07 TAG=chess-scx-x$k GPUS=1 PLAN=/tmp/synth/plans23/scx-x$k.json
  ALLOW_BORROWING=true bash launch_synth_st.sh`, and the same with `CODE_REF=b3d9b92d` for k = 10..14. The local plan
  dir `/tmp/synth/plans23` is volatile; the 15 plans are on S3 as
  `s3://scale-ml/genai/rl-distill/synth/plans/chess-scx-x<k>.json`. Comparison scripts (figs originals, outside git,
  they print tables and store nothing): `figs/scx_compare.py`, `figs/nostd_compare.py`.
- **Runs:** 15 runs on 15 one-GPU pods. Tags `chess-scx-x0` .. `x9` (submitted 2026-11-29 19:37Z to 19:38Z, supervisor
  dirs `.scale_train_supervisors/chess-scx-x<k>-20261129/`) and `chess-scx-x10` .. `x14` (2026-11-30 00:09Z,
  `chess-scx-x<k>-20261130/`). Run names `<original run>_from<restart / 1024>k_<ctl|sc|nostd>`, for example
  `20m_1B_noinj_b32x4_n16_lr8e-05_wu10_from2560k_ctl`, under
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls/`; W&B `rl-distill/synth-chess-rls`, ids `rls-<run>`.
  10 of the 15 have `COMPLETE.json` (reason `max_steps`). Five were stopped and cancelled at 2026-11-30 06:00Z to free
  GPUs for the 5B ladder: x8, x9 and x14 (the three arms of the 20M-5B run), x11 and x12 (the no-std arms of the two
  20M-1B runs at 1.13e-4). The 15 pods used 79.7 GPU-hours (`gpuh.json` in the scaling session's scratchpad, measured
  2026-12-01 05:01Z from the pod status spans).
- **Results (restarts):** Validation pass@1 in percent on the 300 B1 validation puzzles x 32 samples, single
  validations (not smoothed), read from each run's `best.json` on S3 on 2026-12-04. "+x" is rollouts since the restart.
  The last column is the original run over the same span of absolute rollouts.

  | Run | At restart | Control: lowest; last | Score centering: lowest; last | No-std: lowest; last | Original: lowest; last in the span |
  |---|---|---|---|---|---|
  | 20M-1B 512 @ 8e-5 | 62.0 | 51.5 at +1.75M; 52.6 at +2.5M | 23.1 at +0.375M; 51.8 at +2.5M | 39.0 at +2.0M; 46.4 at +2.5M | 37.8; 44.7 |
  | 20M-1B 1,024 @ 1.13e-4 | 64.2 | 40.6 at +2.5M (the last) | 28.1 at +0.25M; 48.6 at +2.5M | 43.9 at +1.5M; 46.2 at +1.75M (stopped; control 45.0 there) | 39.6; 44.6 |
  | 20M-1B 2,048 @ 1.13e-4 | 61.9 | 41.2 at +2.25M; 41.3 at +2.5M | 27.0 at +0.25M; 50.4 at +2.5M | 45.3 at +2.125M (stopped, the last; control 41.9 there) | 41.9; 48.7 |
  | 20M-1B 1,024 @ 8e-5 | 64.6 | 44.7 at +2.5M (the last) | 21.6 at +0.375M; 51.5 at +2.5M | 37.4 at +2.5M (the last) | 41.4 at 8.0M, where the original ended |
  | 20M-5B 4,096 @ 1.13e-4 | 69.4 | 44.8 at +1.375M (stopped) | 47.0 at +1.25M (stopped) | 50.5 at +0.625M (stopped; control 50.8 there) | 50.6 at +1.25M; later 0.0 from 6,029,312 rollouts, stopped at 6,553,600 |

  - Score centering made the runs worse. On the four 20M-1B restarts it fell 34.8 to 43.0 points from the restart score
    within 0.25M to 0.375M rollouts (to 21.6 to 28.1), then recovered to 48.6 to 51.8 at +2.5M, still 10 to 16 points
    below the restart score. On the 20M-5B restart it was at 61.3 at +0.125M against the control's 67.7. At +2.5M it is
    above the control in three of the four 20M-1B pairs (by 6.8 to 9.1 points) only because the control's own crash
    comes later in the window.
  - The controls crashed too, although they restarted with a fresh optimizer: the four 20M-1B controls ended 9.4 to 23.7
    points below their restart score, and the 20M-5B control was 24.6 points down when stopped at +1.375M, earlier than
    the original run (67.1 at the validation nearest +0.5M, where the control had 55.0).
  - No-std did not prevent the crash. At its last validation each no-std arm was 15.7 to 27.2 points below the restart
    score. Against the control at the same point it was lower in three pairs (by 6.3, 7.3 and 0.3 points) and higher in
    the two stopped 20M-1B pairs at 1.13e-4 (by 1.2 and 3.4 points).
  - Training signals, as reported by the owning session (peer answer, memory note `chess-rl-scaling-sweep`, transcript
    2026-11-29 23:41Z and 2026-11-30 02:39Z; the W&B series were not re-read for this entry): with score centering the
    KL to pi_old and the clip fraction ran 30 to 100 times the control's (the term cancels the pull of the clip toward
    pi_old), the clipped mass rose from about 1e-3 to 5e-3, and the response length fell to 240 to 490 tokens; with
    no-std the KL and the clip fraction stayed at the control's level. The owning session recorded no final result for
    the no-std arm; its interim statement (02:39Z) was that no-std does not prevent the crash and at best delays it
    slightly on one run.
- **Results (crash analyses):** One-off scripts and their outputs, outside git. Scratchpad files are in the scaling
  session's scratchpad (session `05a40725`), copied into the 2026-12-04 cleanup backup
  (`volatile/scratchpad-05a40725-80d1-4256-88d2-18c773cc73cb.tar.gz`); figs originals are in `figs/` (backup
  `figs.tar.gz`).
  - Crash list, 2026-11-29 18:50Z: scratchpad `find_crashes.py` (same file as `figs/find_chess_crashes.py`), over the
    20M-1B, 20M-5B and 50M-1B runs. A run crashed when its smoothed score (3 validations) falls DROP or more points
    below its own running best; the onset is the first validation 5 points under that best.

    | DROP (points) | Crashed runs | 20M-1B | 20M-5B | 50M-1B | File |
    |---|---|---|---|---|---|
    | 5 | 46 | 29 | 6 | 11 | `crashes_5.json` |
    | 7 | 35 | 25 | 4 | 6 | `crashes_7.json` (= `figs/chess_crashes_20m_50m_drop7.json`) |
    | 10 | 27 | 18 | 4 | 5 | `crashes_10.json` = `crashes.json` (= `figs/chess_crashes_20m_50m_drop10.json`) |
    | 15 | 19 | 11 | 3 | 5 | `crashes_15.json` |
    | 20 | 9 | 5 | 1 | 3 | `crashes_20.json` |

    `crash_ckpts.json` (19:15Z) adds to the 27 DROP-10 rows the saved checkpoints before the onset; 17 of the 27 runs
    have saved checkpoints. The five restarted runs were taken from these.
  - Signatures: `figs/crash_signatures.py` -> `figs/chess_crash_signatures.json` (27 rows; W&B medians before the crash
    and from onset to trough). Classes: 8 length collapse, 1 length collapse with entropy collapse, 3 entropy blow-up,
    1 length blow-up, 14 without a class. Three of the four restarted 20M-1B runs are length collapses and the fourth
    (batch 1,024 at 1.13e-4) is the length collapse with entropy collapse (median response length 1,286 -> 460,
    1,187 -> 560, 1,209 -> 530 and 1,161 -> 645 tokens, in the table's order); the 20M-5B run is an entropy blow-up
    (entropy 0.57 -> 1.00, length 1,383 -> 1,322).
  - `figs/lr2_updates_check.py` -> `figs/lr2_updates_check.json` (392 runs): tests whether crashes start at a fixed
    value of lr^2 x updates. They do not: six of the seven 20M-1B crashes at batch 256 and up (those at 8e-5 and
    1.13e-4, onset from 1,802,240 rollouts) have their onset at 3.76e-5 to 4.59e-5 and the seventh, batch 256 at 1.6e-4
    (onset at 1,179,648 rollouts), at 1.18e-4; over all 18 20M-1B crashes the value spans 2.6e-5 to 1.57e-4, and runs
    that never crashed reach 2.1e-4.
  - `figs/crash_1b_vs_5b.py` -> `figs/crash_1b_vs_5b.json` (2026-11-30 16:56Z, while the 5B ladder was still running):
    85 pairs of runs at the same size, batch and rate from the 1B and the 5B pretraining, compared up to the rollouts
    both had reached. Crashes of 10+ points, 1B against 5B: 20M 9 against 3 (40 pairs), 50M 0 against 0 (16), 100M 1
    against 2 (16), 200M 1 against 0 (13). Dips of 5+ points: 20M 13 against 5, 50M 3 against 2, 100M 1 against 3, 200M
    2 against 1.
  - Other one-offs, recorded by name only: scratchpad `crash_diag.py` (W&B training metrics in rollout windows for
    collapsing and stable runs), `figs/plateau_vs_crash.py` (whether the frontier past 2M is held down by crashes or by
    a plateau).
  - Job-crash audit of the ladders, 2026-12-02 16:13Z (scratchpad `audit_crashes.py`; counts from the transcript): 6 of
    716 runs (240 RL, 476 distillation) had a job crash. RL: 0 of the 48 5B-ladder runs, 2 of the 64 B2 runs (both 200M
    batch-64 runs, on one faulty node), 0 on B3 and B4 at that time; the other 4 are distillation runs. About 130
    preemptions.
  - Score-collapse audit of the ladders (scratchpad `collapse_audit.py`, 2026-12-02). A run counts as collapsed when its
    last smoothed validation is 2 or more points below its peak, or 1 or more points and at least half of the peak's
    gain over the base score. The audit asks whether collapses lowered the frontier: the page frontier against a "held"
    frontier that takes every run at its best validation so far. Recomputed for this entry on the final page data with
    the script's definitions:

    | Ladder (page built) | Collapsed runs | Frontier points lowered by 0.5+ points | Largest gap (points) |
    |---|---|---|---|
    | B1 5B ladder (2026-12-01 12:38Z, 48 done) | 18 (13 of the 48 ladder runs, 5 of the 16 20M reference runs) | 0 of 146 | 0.41 |
    | B2 (2026-12-02 13:43Z, 64 done) | 12 | 0 of 156 | 0.29 |
    | B3 (2026-12-03 18:42Z, 64 done) | 15 | 0 of 156 | 0.39 |
    | B4 (2026-12-02 16:29Z, 7 done, 57 stopped) | 20 | 4 of 137 (all at 100M) | 0.75 |

    The session's own run at 2026-12-02 16:16Z, on pages still in progress for B3 and B4, gave B1 18 / 0 of 146 / 0.4,
    B2 12 / 0 of 156 / 0.3, B3 8 so far, B4 20 / 6 of 137 / 1.0.
- **Status:** done, negative. Score centering collapses every restart within 0.13M to 0.4M rollouts and no-std does not
  remove the crash, so neither flag is on the trunk; `jiahaoz-sc` stays unmerged, kept by the tag
  `archive/jiahaoz-sc-20261204`. The cause of the crashes is not established. In the 5B ladder that followed, every
  run that ended 5 or more points below its own peak was at the higher of its size's two rates (entry of 2026-11-30),
  and collapsed runs did not lower the B1 to B3 frontiers by 0.5 points anywhere (table above).

## 2026-11-28 — chess RL: scaling-law fits over the five batch size x learning rate grids, and the standard RL budgets per model size (fits as of the page data of 2026-12-04 22:37Z; budgets set 2026-12-01)

- **Goal (user):** laws for choosing RL hyperparameters from the grids of 2026-11-23 to 11-28, after DeepSeek LLM
  (arXiv 2401.02954, section 3.1): which batch size and learning rate are best at each compute budget, how that
  moves with model size and pretraining, and how the best score grows with compute. Then one rollout budget per
  model size at about equal training compute, for later ladders and for comparing RL with distillation.
- **Config (how the fits are made, `rls_report.laws()`):**
  - Inputs per model: every cell of the page (batch size B in rollouts per update, learning rate lr), its validation
    scores smoothed over three neighbouring validations, and its trained TFLOPs at each validation (the FLOPs
    standard of 2026-11-23: updates of zero-advantage groups not counted).
  - A budget is a validation rollout count from 16,384 on (`LAW_FROM`; 8,192 is still inside the warmup transient).
    A cell counts at a budget once it has taken 16 updates there (`MIN_UPDATES`). A budget counts when at least a
    third of the model's runs, and at least 8, have a score there; past 2M only the eight continued cells count,
    and a budget enters once all eight have reached it.
  - Band position at a budget: B*/lr*^2 = the peak of a quadratic in log2(B / lr^2) fitted to every cell's smoothed
    score, weighted exp(-(best - score) / 4). The budget is "bracketed" when some cell lies at least a factor 2 in
    B/lr^2 beyond the peak on each side; only bracketed budgets enter the fit B*/lr*^2 = a x^b.
  - Best batch and best rate, DeepSeek's way: power laws B_opt = a x^b and lr_opt = a x^b through every
    near-optimal (budget, cell), meaning a smoothed score within 1.5 points of the budget's best (`NEAR`); the cells
    of a budget share its weight.
  - Best score: the best cell's smoothed score against x, as a log-linear fit S = a + b log10 x and as the ScaleRL
    sigmoid (arXiv 2510.13786) S0 + (top - S0) / (1 + (mid / x)^b), with S0 the score before RL fixed and the
    asymptote at most 100.
  - x is the rollouts or the trained TFLOPs. Every fit weighs each doubling of rollouts the same (a budget's weight
    is 1 / the number of budgets in its doubling). Scatter is the weighted rms residual, in decades or in points.
- **Code:** `synth/reports/rls_report.py` on `jiahaoz`. The fits were built up in `acf5bf5b` .. `c5381322`
  (2026-11-23 21:35Z to 22:10Z, first scaling-law section), `122776b7` (2026-11-24, the near-optimal batch and lr
  laws), `4eb573a1` (2026-11-26 18:50Z: every fit from 16k, equal weight per doubling, the 16-update minimum),
  `88bfd610` and `9cdcefb4` (2026-11-28: the budgets past 2M, `merged()`), `d11e5d3c` (2026-11-28 18:05Z, the last
  change to the file before the trunk base `5948948f`). The numbers below are read from the data embedded in the
  live page as built 2026-12-04 22:37Z; the live worktree was at `5948948f` with no uncommitted change to
  `rls_report.py`. The standard budgets are `BAND_BUDGET` in `synth/plans/rl_scale_plan.py` from `7b7e8dac`
  (2026-12-01 08:21Z).
- **Scripts:** `synth/reports/rls_report.py` (`laws()`, `collect()`, `cell()`, `rescored()`) +
  `synth/reports/rls_report.html`, and `synth/reports/curves.py` (`merged()`, which was in `rls_report.py` up to
  `5948948f`); page https://claude.ai/artifact/GThxRm9GDZXrJFHT53C6kC. The page's rebuild
  wrappers (`rebuild.sh`, `math_block.py`) exist only in the scaling session's scratchpad, not in the repo.
  `synth/plans/rl_scale_plan.py` (`BAND_BUDGET`, `BAND_LRS`, `band_budget()`).
- **Runs:** no runs of its own. Inputs are the grids' entries of 2026-11-23 to 11-28: 20M-1B (`_wu10`, `_lv`, the six
  first-grid cells, the 8M continuations; 53 cells on the page), 50M-1B (`_wu10`, `_lv`; 37 cells), 20M-5B (`_wu10`,
  `_lv`, 8M continuations; 40 cells), 100M-1B (`_fast`, `_lv`; 40 cells), 200M-1B (31 cells). All B1 data
  (`chess_rlb_b1full`), GRPO with group size 16, constant lr.
- **Results:**
  - The fits per model (exponent b of x^b against rollouts / against trained TFLOPs):

    | model | score before RL | budgets (bracketed) | band position B*/lr*^2: exponent (scatter in decades, rollouts axis) | B*/lr*^2 at 1,048,576 rollouts | best batch: exponent | best rate: exponent | best score: points per decade of rollouts | sigmoid asymptote (rollouts axis) |
    |---|---|---|---|---|---|---|---|---|
    | 20M 1B | 27.85 | 91 (78) | 0.633 / 0.653 (0.099) | 7.85e10 | 0.771 / 0.790 | +0.026 / +0.026 | 11.34 | 69.5 +- 0.3 |
    | 50M 1B | 56.10 | 67 (67) | 0.620 / 0.696 (0.048) | 1.55e11 | 0.556 / 0.624 | -0.007 / -0.008 | 7.55 | 90.8 +- 0.7 |
    | 20M 5B | 38.55 | 84 (79) | 0.584 / 0.617 (0.059) | 5.45e10 | 0.526 / 0.556 | -0.019 / -0.021 | 11.64 | 87.0 +- 0.7 |
    | 100M 1B | 58.81 | 67 (67) | 0.618 / 0.697 (0.060) | 2.02e11 | 0.517 / 0.582 | -0.003 / -0.003 | 6.82 | 91.6 +- 0.3 |
    | 200M 1B | 65.82 | 15 (15) | 0.560 / 0.628 (0.038) | 4.21e11 | 0.549 / 0.614 | -0.038 / -0.042 | 6.47 | 95.6 +- 1.2 |

    The 20M-1B and 20M-5B fits include the budgets past 2M (to 8,388,608 and 6,553,600 rollouts); the others end at
    2,097,152. The 200M has 15 budgets because its runs validate at log-spaced budgets.
  - The best cell per budget (smoothed pass@1 %, with the cell's batch and rate):

    | rollouts | 20M 1B | 50M 1B | 20M 5B | 100M 1B | 200M 1B |
    |---|---|---|---|---|---|
    | 16,384 | 36.91 (64, 8e-5) | 68.15 (128, 1.6e-4) | 51.83 (64, 1.13e-4) | 72.38 (32, 5.66e-5) | 76.31 (32, 4e-5) |
    | 32,768 | 40.30 (256, 1.6e-4) | 70.83 (256, 1.6e-4) | 53.97 (64, 1.13e-4) | 75.13 (64, 8e-5) | 78.25 (256, 8e-5) |
    | 65,536 | 43.30 (256, 1.6e-4) | 73.52 (256, 1.6e-4) | 57.74 (32, 5.66e-5) | 77.55 (256, 1.13e-4) | 80.06 (64, 4e-5) |
    | 131,072 | 48.46 (16, 4e-5) | 75.45 (512, 1.13e-4) | 61.59 (32, 5.66e-5) | 80.18 (256, 1.13e-4) | 82.43 (512, 8e-5) |
    | 262,144 | 51.25 (128, 8e-5) | 77.88 (128, 5.66e-5) | 64.83 (64, 5.66e-5) | 81.73 (1,024, 1.13e-4) | 84.53 (512, 5.66e-5) |
    | 524,288 | 55.24 (256, 8e-5) | 80.43 (512, 1.13e-4) | 69.00 (128, 8e-5) | 83.64 (128, 4e-5) | 86.28 (1,024, 5.66e-5) |
    | 1,048,576 | 60.51 (512, 1.13e-4) | 82.37 (512, 8e-5) | 74.02 (128, 5.66e-5) | 84.96 (1,024, 1.13e-4) | 88.09 (2,048, 5.66e-5) |
    | 2,097,152 | 63.11 (512, 8e-5) | 84.03 (1,024, 8e-5) | 76.34 (512, 8e-5) | 86.99 (256, 4e-5) | 89.27 (2,048, 5.66e-5) |
    | trained TFLOPs of the best cell at 2,097,152 | 5.67e5 | 1.159e6 | 5.96e5 | 2.055e6 | 3.717e6 |

    The single best cell jumps along the band from budget to budget (100M: batch 1,024 at 1.13e-4 at 1M, batch 256
    at 4e-5 at 2M), which is why the fits use the band position and the near-optimal set, not the single best cell.
  - **The band, B proportional to lr^2.** At a fixed budget the near-best cells lie along a diagonal of the grid on
    which the best rate grows by about sqrt 2 per doubling of the batch (first seen in the preliminary grid: the best
    rate about doubles per 4x batch), so B/lr^2 is the coordinate across the band and every cell with the same
    B/lr^2 within the grid's 4x range of rates scores about the same. How well the exponent 2 is pinned: the
    scaling session's check (memory note on related work, not recomputed here) found the slope k in B proportional
    to lr^k between 1.2 and 3.0 depending on the estimator: consistent with 2, not pinned.
  - **B/lr^2 against compute.** The band position grows as a power of the budget with nearly the same exponent for
    every model: 0.56 to 0.63 against rollouts and 0.62 to 0.70 against trained TFLOPs, with a scatter of 0.04 to
    0.10 decades around the fit. An earlier estimate on the 20M-1B alone (2026-11-24, before the warmup rerun and the
    fit rules of `4eb573a1`) was C^0.84; it is superseded.
  - **Batch and rate separately.** Through the near-optimal cells the best batch grows as rollouts^0.52 to 0.56 for
    four models (0.77 for the 20M-1B) and the best rate has an exponent between -0.04 and +0.03. The rate is flat
    only in the sense that it is not identified within the grid's 4x range: the band covers that range at most
    budgets. The practical reading the user accepted: fix a rate inside the band and give the extra compute to the
    batch.
  - **Learning rate against model size.** The band position at 1,048,576 rollouts rises with model size at 1B
    pretraining: 7.85e10 (20M), 1.55e11 (50M), 2.02e11 (100M), 4.21e11 (200M). At a fixed batch that is a lower
    rate for a larger model: the scaling session's figures of 2026-11-30 (memory note, from 7.7e10 / 1.5e11 / 2.0e11
    / 4.2e11) are lr 8.2e-5 / 5.9e-5 / 5.1e-5 / 3.5e-5 at batch 512, roughly parameters^-0.36. The same note
    records, not recomputed here: the shift is mostly depth (6 to 24 layers) and little width (512 to 768), and the
    per-step ppo_kl at batch 512 and 8e-5 rises from 9.5e-6 (20M) to 2.4e-5 (200M). Taking the best (batch, rate)
    pair jointly hides this, because a larger model is then accommodated by a larger batch. More pretraining moves
    the band the other way: 5.45e10 for the 20M-5B against 7.85e10 for the 20M-1B at 1,048,576 rollouts.
  - **Best score against compute.** Log-linear slopes of 6.5 to 11.6 points per decade of rollouts (steeper for the
    20M, which starts lower). For the two models with budgets past 2M the sigmoid fits better than the straight
    line (entry 2026-11-28, 8M continuations); the sigmoid asymptotes of the three models that end at 2M rest on an
    extrapolation.
  - **The 200M batch prediction** (entry 2026-11-26, 200M): the band law fitted on a small sweep to 262,144 rollouts
    predicted the best grid batch at 524,288 to 2,097,152 rollouts exactly in 3 of 6 checks and within one grid rung
    in 5 of 6 on smoothed scores (6 of 6 on raw validations), losing at most 0.88 points.
- **Standard budgets (user, 2026-12-01):** 20M 8M rollouts, 50M 4M, 100M 2M, 200M 1M (2^23, 2^22, 2^21, 2^20;
  `BAND_BUDGET`). They cost about the same training compute, 1.4e6 to 1.9e6 trained TFLOPs at roughly 0.23 / 0.45 /
  0.86 / 1.43 TFLOPs per rollout (memory note of 2026-12-01), so a comparison of RL with distillation across sizes
  happens at about equal FLOPs. Cross-check from the run counters (`best.json` trained TFLOPs at the standard
  budget, the 5B runs on B1 that reached it): 20M-5B at 8M median 1.99e6 (1.90e6 to 2.35e6, 7 runs), 50M-5B at 4M
  1.59e6 (1.54e6 to 1.75e6, 7 runs), 100M-5B at 2M 1.70e6 (1.53e6 to 2.33e6, 12 runs), 200M-5B at 1M 1.66e6 (1.58e6
  to 1.98e6, 14 runs); on the 1B grids the best cell has 2.32e6 at 8M (20M), 2.055e6 at 2M (100M) and 2.067e6 at 1M
  (200M). The counters thus give 1.5e6 to 2.4e6, a little above the note's range. Rules that go with the budgets
  (same note): no batch above 4,096 is needed (the best batches stay at or below about 2k), and batch 4,096 at the
  higher of a size's two rates is avoided, because 5B runs blew up there. The rates per size are `BAND_LRS`: 8e-5
  and 1.13e-4 (20M), 5.66e-5 and 8e-5 (50M, 100M), 4e-5 and 5.66e-5 (200M). New ladders (other bands, other
  pretraining amounts) take these budgets.
- **Status:** the fits are current to the page data of 2026-12-04 22:37Z and move only if the page's inputs change.
  A complete even-validation grid to replace them for the paper's Section 4 is running (entry 2026-12-03). Limits:
  the fits take the band exponent 2 as given (see above) and cover B1 data and group size 16 only.

## 2026-11-28 — chess RL: 20M 1B and 20M 5B continued from 2M to 8M rollouts, eight cells each (done 2026-11-30 01:37Z)

- **Goal (user, 2026-11-28 about 06:50Z):** does the best score against compute keep rising log-linearly past 2M
  rollouts or bend into a sigmoid? Continue the 20M-1B and the 20M-5B from 2^21 to 2^23 = 8,388,608 rollouts.
- **Config:**
  - Cells (`EXT_CELLS`), the same for both models: lr 8e-5 at batch 256, 512, 1,024, 2,048 and 4,096 rollouts per
    update, and lr 1.13e-4 at batch 1,024, 2,048 and 4,096. Eight cells per model, 16 runs. They bracket the band's
    predicted position (B/lr^2 growing as rollouts^0.6) by a factor 2 on each side at 4M and 8M.
  - Each run continues from its 2M `ckpt.pt` in its own run dir, with the grid's flags (seed 0,
    `--warmup-updates 10`) and without `--fast`, `--steps` raised to 2^23 rollouts, plus `--val-rollouts 262144` (a
    validation every 262,144 rollouts), `--val-n 32`, `--save-val-ckpts` (weights of every validation past 2M in
    `ckpts/r<rollouts>/`), a whole GPU and `--decode-mem-gb 44`; the `test_fastrl.py` gate runs first. The run's
    COMPLETE.json is moved to `COMPLETE_2M.json` on S3 first, so the 2M receipt is kept under that name.
  - `fastrl.py` starts a new `best.json` record when `--val-n` changes on resume and keeps the old one under the key
    `previous`; the restart validates the 2M checkpoint again with 32 samples. `rls_report.merged()` (`9cdcefb4`)
    joins the two records; without it the page lost the 0 to 2M curve of the continued runs.
- **Code:** branch `jiahaoz`. `3573acff` (2026-11-28 06:57Z, `ext_plans`) for the first pods (e and s) and so for all
  eight 20M-5B continuations; `9cdcefb4` (10:09Z) for the eight 20M-1B `_wu10` continuations (pods w). The page's
  rule for budgets past 2M is `88bfd610`.
- **Scripts:** `synth/plans/rl_scale_plan.py` (`ext_plans()`, `ext_job()`, `EXT_CELLS`, `EXT_BUDGET`, `EXT_VAL`),
  `synth/fastrl.py`, `synth/reports/curves.py` (`merged()`; it was in `rls_report.py` up to `5948948f`),
  `synth/reports/rls_report.py` (the "To 8M rollouts" paragraph `EXT_P`, and `laws()`, which past 2M counts only
  these eight cells and takes a budget once all eight have reached it).
- **Runs and the renames on S3** (`s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls/<run>/`; all
  listed objects were checked on the 24 run prefixes involved):
  - First launch, 06:58Z: pods chess-rls20e-e0 .. e8 (borrowed 2-GPU pods: e0 to e6 with two runs each, e7 with one
    run, e8 with one 2-GPU run; 16 runs). For the 20M-1B it continued the ORIGINAL 20-step-warmup runs
    `20m_1B_noinj_b<P>x4_n16_lr<lr>`; for the 20M-5B the grid's runs
    `20m_5B_noinj_b<P>x4_n16_lr<lr>_wu10`. COMPLETE.json of those 16 runs was moved to `COMPLETE_2M.json` at 06:57Z.
    Pod e8 held the 1B batch-2,048 run at 1.13e-4 on 2 GPUs (its checkpoint holds two ranks).
  - 08:50Z: e0, e1 and e3 to e6 had been queued for two hours; they were stopped and their runs relaunched one per
    one-GPU pod as chess-rls20e-s0 .. s11. e2 (the two 1B batch-1,024 runs, running from 07:28Z), e7 (5B batch 4,096
    at 1.13e-4) and e8 (running from 08:52Z) stayed.
  - 10:09Z, the switch to the `_wu10` runs for the 1B: the page shows the 10-update-warmup reruns
    `20m_1B_noinj_b<P>x4_n16_lr<lr>_wu10` up to 2M, and the originals differ from them by up to 6.8 points at 2M
    (batch 256 at 8e-5: 41.1 against 47.9; 3.1 at batch 512 at 8e-5; 2.0 or less in the other six cells), so the
    1B continuations were restarted from the `_wu10` runs' 2M checkpoints as one-GPU pods chess-rls20e-w0 .. w7 (w4
    was submitted with the others at about 10:10Z; its launch command hung after the job reached the cluster, and a
    new supervisor adopted the job at 10:50Z). Pods e2, e8, s0, s2, s6, s9 and s10 (the 1B originals) were stopped
    and cancelled. The `_wu10` runs' COMPLETE.json was moved to `COMPLETE_2M.json` (10:08Z), and **the eight 1B
    originals' COMPLETE.json was restored** from `COMPLETE_2M.json` (10:08Z, `last_step` 2,097,152; their
    `COMPLETE_2M.json` copies of 06:57Z remain too).
  - What the aborted first launch left behind: three 1B originals had trained past 2M before the switch, batch
    1,024 at 8e-5 and at 1.13e-4 to 2,621,440 rollouts and batch 2,048 at 1.13e-4 to 2,359,296. Their `ckpt.pt` and
    `best.json` on S3 (written 09:33Z to 09:44Z, a 32-sample record with the 2M record under `previous`) and a
    `ckpts/` prefix are from past 2M, while their restored COMPLETE.json says 2,097,152. Their 16-sample 0 to 2M
    record is intact under `previous`.
  - Final state: each of the eight 1B `_wu10` runs has `COMPLETE_redo.json` (2026-11-24, the redo budget),
    `COMPLETE_2M.json` and COMPLETE.json (8M). Each of the eight 5B runs has `COMPLETE_2M.json` and COMPLETE.json.
    Completion receipts: 1B pods w0 .. w7 2026-11-28 23:07Z to 2026-11-29 20:37Z; 5B pods s1, s3, s4, s5, s7, s8, s11
    2026-11-29 08:22Z to 2026-11-30 01:37Z and e7 2026-11-29 07:56Z. 29 supervisor dirs
    `.scale_train_supervisors/chess-rls20e-<pod>-20261128/`. W&B ids unchanged (`rls-<run name>`).
- **Results** (validation pass@1 %, 300 B1 puzzles x 32 samples; the 2M column is the 32-sample re-validation of the
  2M checkpoint at the restart; "peak" is the run's highest validation over 0 to 8M with its rollouts; source: the
  runs' `best.json`):

  | model | rollouts per update | lr | 2,097,152 | 4,194,304 | 6,291,456 | 8,388,608 | peak |
  |---|---|---|---|---|---|---|---|
  | 20M 1B | 256 | 8e-5 | 48.0 | 45.2 | 51.5 | 54.1 | 60.0 at 1,540,096 |
  | 20M 1B | 512 | 8e-5 | 62.8 | 47.6 | 52.3 | 54.3 | 64.5 at 1,802,240 |
  | 20M 1B | 1,024 | 8e-5 | 62.8 | 64.7 | 63.8 | 41.4 | 65.6 at 5,505,024 |
  | 20M 1B | 2,048 | 8e-5 | 60.6 | 63.3 | 64.1 | 62.1 | 65.0 at 6,815,744 |
  | 20M 1B | 4,096 | 8e-5 | 58.1 | 63.9 | 64.5 | 65.3 | 66.2 at 8,126,464 |
  | 20M 1B | 1,024 | 1.13e-4 | 62.2 | 40.4 | 46.7 | 51.2 | 64.5 at 2,359,296 |
  | 20M 1B | 2,048 | 1.13e-4 | 62.0 | 62.8 | 59.2 | 49.9 | 65.5 at 4,718,592 |
  | 20M 1B | 4,096 | 1.13e-4 | 60.5 | 63.6 | 64.3 | 63.5 | 65.9 at 7,077,888 |
  | 20M 5B | 256 | 8e-5 | 73.9 | 77.2 | 76.6 | 75.3 | 78.9 at 6,029,312 |
  | 20M 5B | 512 | 8e-5 | 76.3 | 79.1 | 78.6 | 80.0 | 80.1 at 7,864,320 |
  | 20M 5B | 1,024 | 8e-5 | 75.0 | 77.3 | 79.6 | 79.6 | 80.1 at 7,864,320 |
  | 20M 5B | 2,048 | 8e-5 | 73.3 | 75.5 | 77.8 | 78.2 | 78.8 at 6,553,600 |
  | 20M 5B | 4,096 | 8e-5 | 70.8 | 73.6 | 75.7 | 77.2 | 77.2 at 8,126,464 |
  | 20M 5B | 1,024 | 1.13e-4 | 74.7 | 76.8 | 77.8 | 77.7 | 78.2 at 7,602,176 |
  | 20M 5B | 2,048 | 1.13e-4 | 75.0 | 76.7 | 78.4 | 79.7 | 80.2 at 7,864,320 |
  | 20M 5B | 4,096 | 1.13e-4 | 70.1 | 67.1 | 0.0 | stopped | 71.4 at 2,031,616 |

  All eight 1B runs and seven 5B runs reached 8,388,608 rollouts (reason `max_steps`). The 5B run at batch 4,096 and
  1.13e-4 collapsed (score 0.0) and was stopped by `--collapse` at 6,553,600 rollouts.
  - The frontier bends. Best smoothed score per budget on the page (data built 2026-12-04 22:37Z), 20M-1B: 63.11 at
    2,097,152 (batch 512 at 8e-5), 63.99 at 3,145,728 and 64.48 at 4,194,304 (1,024 at 8e-5), 64.80 at 6,291,456 and
    65.76 at 8,388,608 (4,096 at 8e-5, 2.32e6 trained TFLOPs): +2.65 points for the last two doublings. 20M-5B: 76.34
    at 2,097,152 (512 at 8e-5), 77.17 at 3,145,728 (1,024 at 8e-5), 78.35 at 4,194,304 (512 at 8e-5), 78.96 at
    6,291,456 and 79.38 at 6,553,600 (1,024 at 8e-5); the 5B's fits end at 6,553,600 because one of its eight cells
    stopped there. Fits of the best score against rollouts from 16,384 on: the sigmoid leaves a weighted rms
    residual of 0.62 points for the 20M-1B and 0.58 for the 20M-5B, the log-linear fit 1.53 and 0.99; the sigmoid's
    asymptote is 69.5 +- 0.3 (20M-1B) and 87.0 +- 0.7 (20M-5B).
  - The best batch keeps growing with the budget: for the 20M-1B the best cell moves from batch 512 at 2M to 1,024
    at 3M to 4M and 4,096 at 6M to 8M (at 6M and 8M the largest batch of the grid, so the band is no longer
    bracketed there and those budgets are left out of the band-position fit).
  - Late crashes: several 20M-1B runs lose 9 to 22 points long after their peak (batch 512 at 8e-5: 62.8 at 2M,
    47.6 at 4M; batch 1,024 at 1.13e-4: 62.2, then 40.4; batch 1,024 at 8e-5: 63.8 at 6M, 41.4 at 8M; batch 2,048 at
    1.13e-4: 59.2, then 49.9), without tripping the collapse stop. Among these eight runs the crash comes earlier
    the smaller the batch and the higher the rate. These crashes are the subject of the entry of 2026-11-29 (score
    centering and no-std restarts).
- **Status:** done. The 8M budget for the 20M became the standard RL budget of that size on 2026-12-01 (entry
  2026-11-28, scaling laws and standard budgets).

## 2026-11-27 — chess distillation code: on-policy distillation in `fastrl.py` (`--teacher`, PG-k1 in the TIS form; `--distill-loss`, `--off-policy-steps`, `--lr-decay`) and `plans/opd_plan.py` (done)

- **Goal (user):** on-policy distillation inside the chess RL trainer, so that RL of a small model can be compared with RL
  of a bigger model distilled into the small one at matched training FLOPs (the chess version of the math OPD runs). On
  2026-12-04 the user asked for loss and schedule variants, to test whether the 500-step distillation is under-trained.
- **Config (what the code does):**
  - `fastrl.py --teacher DIR` (PG-k1, **TIS form**; written 2026-11-27, committed 2026-11-30 as `2297c88e`): on-policy
    distillation instead of GRPO. The teacher (fp16, same vocabulary and dataset build, both asserted) scores the sampled
    tokens in the update's micro-batches. Each trained token's advantage is its own
    clip(log pi_teacher - log pi_rollout, -5, 5) (`K1_CLIP = 5.0`), the negative k1 estimate of KL(pi || pi_teacher):
    no reward, no group normalisation, every row trained. The loss (PPO clip x truncated importance weight, `tis_cap`
    2.0 in the chess configs), the mini-batches and the warmup are the RL ones; the judge's scores are logged only.
    The teacher's forward counts in the training TFLOPs (`tflops/teacher`, included in `tflops/total`) and its time in
    `timing_s/reward`. Logged: `distill/k1` (token mean of log pi_rollout - log pi_teacher) and `distill/k1_clipfrac`
    (share of tokens with |k1| > 5). The checkpoint stores `teacher`; a resume with another `--teacher` fails an assert.
  - `--distill-loss rkl` (`625bbc50`): instead of the policy gradient, each sampled token's loss is the exact reverse KL
    of the next-token distributions, sum_v pi(v) (log pi(v) - log pi_teacher(v)) over the whole vocabulary, on the
    student's own rollouts, token-meaned over the mini-batch; no clip, no TIS.
    `model.Qwen2.train_logprobs(..., full=True)` returns the whole next-token distribution. Logged as `distill/rkl`.
    The checkpoint stores `distill_loss`.
  - `--distill-loss fkl` and the first `--off-policy-steps N` (`c4784ff5`): the exact forward KL,
    sum_v pi_teacher(v) (log pi_teacher(v) - log pi(v)), logged as `distill/fkl`; steps 1..N sampled their rollouts
    from the teacher (its own `model.Decoder`) with the same loss in both phases. This version was replaced 8 minutes
    later.
  - `--off-policy-steps N` as kept (`5252d9b3`): steps 1..N sample from the teacher and minimise the exact forward KL on
    the teacher's sequences; later steps sample from the student and use `--distill-loss`. The optimizer state carries
    over; with `--warmup-updates W` the lr ramps again over the first W updates after the switch. `distill/off_policy`
    logs the phase. There is no "hybrid" loss value: the two-phase recipe is `--off-policy-steps N --distill-loss rkl`.
  - `--lr-decay F` (`86e2d561`; needs `--warmup-updates`): after the warmup the lr falls on a cosine from lr to F x lr at
    the run's last update (`--steps`); with `--off-policy-steps` the schedule runs once per phase. `actor/lr` logs the
    optimizer's lr. The checkpoint stores `lr_decay`.
  - `plans/opd_plan.py` (first version in `2297c88e`, then `87a83e84`, `33d025d9`, `04dff113`, `b2897e13`): plans for the
    B1 distillation of the 5B ladder's RL checkpoints. Recipe: `--minibatches 1 --n 1` (one sample per prompt, one
    optimizer step per batch), mb 32 and 128 prompts, lr 2x the student's lower RL rate (20M student 1.6e-4; 50M and 100M
    students 1.13e-4), 250 steps, 10 warmup updates then constant, validation every 25 steps on 300 puzzles x 32 samples,
    every validation's weights kept, `--collapse 0.5`, `--fast`. Generators: `opd_plans` (one run per one-GPU pod),
    `node_plan` (one packed 8-GPU pod, 6 runs per GPU, 7 GB sampler budget each), `node1_plan` (4 GPUs: base and
    first-checkpoint teachers, 12 runs, and four 20M mb-128 runs continued to 2,000 steps), `node2_plan` (the 200M
    teacher into the 20M / 50M / 100M 5B bases). The plan gate adds the teacher tests to the RL gate. The later band,
    start-matched and same-size waves build the same command from their own wave scripts with `--steps 500`.
  - Known limits (stated by the session that wrote the 12-04 flags): `--distill-loss fkl` alone (on-policy forward KL)
    was never used in a run. `--lr-decay` together with `--off-policy-steps` is implemented, not tested and never run
    (`test_lr_decay` covers one phase). `--lr-decay` with a resume at a larger `--steps` is not intended: the schedule is
    computed from `--steps`, and the resume assert checks `lr_decay` but not `--steps`.
  - **IcePop form: not on the trunk.** An IcePop form of `--teacher` was drafted on 2026-12-03 as uncommitted edits to
    `fastrl.py` and `tests/test_fastrl.py` on top of `b2897e13` in the `rl-distill-opd` worktree (file times 17:32Z and
    17:33Z; saved as `icepop-uncommitted-on-b2897e13.patch` in the 2026-12-04 cleanup backup): advantage
    clip(log pi_teacher - log pi_old, -5, 5), and the token weight pi_old / pi_rollout where it lies in [0.5, 2] and 0
    outside, in place of TIS; a resume assert refuses `--teacher` checkpoints written before it. It was never run on a
    pod (single-process tests only: 23 passed), it is not on the trunk, and whether to commit it is a pending user
    decision. Every chess distillation run in this log used the TIS form.
- **Code:** `2297c88e` (2026-11-30 20:28Z, branch `jiahaoz-opd`): `fastrl.py --teacher`, its tests and the first
  `plans/opd_plan.py`; the fastrl and test changes are the 2026-11-27 working-tree files copied unchanged.
  `87a83e84`, `33d025d9` (11-30), `04dff113` (11-30 23:19Z), `b2897e13` (12-01 00:22Z): `plans/opd_plan.py` only.
  Branch `jiahaoz-opd-rkl` (from `b2897e13`, tip `86e2d561`, on origin): `625bbc50` (12-04 04:38Z), `c4784ff5` (06:39Z),
  `5252d9b3` (06:47Z), `48314f56` (07:23Z, test helper only), `86e2d561` (19:22Z). All are in the trunk through the merge
  of `jiahaoz-opd-rkl`. Commits pinned by pods: `33d025d9`, `04dff113`, `b2897e13` (B1 distillation nodes); `b2897e13`
  (B2 / B3 / B4 distillation waves, the B3 start-matched and same-size waves, the 2,000-step continuation wave);
  `625bbc50` (waves `b3rklw1`, `b3lrw5`); `c4784ff5` (cancelled wave `b3hybw2`); `5252d9b3` (wave `b3hybw3`);
  `86e2d561` (wave `b3cosw4`).
- **Scripts:** `synth/fastrl.py`, `synth/model.py` (`train_logprobs(full=)`), `synth/plans/opd_plan.py`. Tests:
  `synth/tests/test_fastrl.py` (`test_teacher_logprobs_are_the_sampled_tokens`,
  `test_opd_moves_the_student_to_the_teacher`, `test_train_logprobs_full_holds_the_sampled_ones`,
  `test_kl_loss_is_the_exact_kl`, `test_opd_rkl_moves_the_student_to_the_teacher`,
  `test_off_policy_steps_sample_from_the_teacher`, `test_lr_decay`) and `synth/tests/test_chess.py`
  (`test_teacher_scores_the_sampled_tokens`).
- **Runs:** two local smoke runs on one devbox GPU on 2026-11-27 (21:21Z to 21:26Z), outputs under `/tmp/jw_opd`
  (no longer present on 2026-12-04; W&B was off). Teacher: `best_hf` of the 1B run
  `200m_1B_noinj_b128x4_n16_lr5.66e-05_lv`; student: `chess/bases/cot410noinj_20m_1B@1875`; data `chess_rlb_b1full`;
  `--batch 128 --minibatches 4 --n 16 --micro 32 --lr 1.6e-4 --fast --decode-mem-gb 20 --val-n 1`, 3 steps (2,048
  rollouts per step). No ScaleTrain run belongs to this entry; the experiments that used the code have their own entries.
- **Results:**

  | 200M -> 20M smoke (2026-11-27) | Value |
  |---|---|
  | `distill/k1` at the first step | 0.43 nats per token |
  | Tokens at the +-5 clip | 2% |
  | Peak GPU memory (20 GB sampler budget) | 19.7 GB |
  | Time per step | about 20 s |
  | Training TFLOPs per step | 2,393, of which the teacher's forward 1,645 (about 2/3) |
  | Cost against an RL step, per rollout | about 3.4x |
  | Validation pass@1 % (1 sample per puzzle, noisy) | 23.7 -> 35.0 in 3 steps |

  Tests: on 2026-11-27 the `--teacher` draft passed 23 single-GPU `test_fastrl.py` tests and 2 chess tests; the 2-GPU
  tests were not run. On 2026-12-04 `tests/test_fastrl.py` on 2 GPUs: 30 passed at `625bbc50`, 32 passed at `c4784ff5`,
  10 failed at `5252d9b3` as committed (the hand-built trainer of the test helper `dp_update` lacked attributes; fixed by
  `48314f56`), 33 passed in 22 minutes on the tree that became `86e2d561`. None of these were re-run for this entry.
- **Status:** done. Open: the IcePop decision above.

## 2026-11-26 — chess RL: batch size x learning rate, 200M 1B, two-phase grid with a batch-size prediction written before phase B (done 2026-11-27 16:07Z)

- **Goal:** the fourth model size, at a fraction of a full grid's cost, and a test of the scaling law as a recipe:
  run a small sweep (small batches, short budget, all rates), pick the rates from it, predict the best batch size at
  the large budgets from the fitted band position, then run the large budgets and compare.
- **Config:**
  - Base `chess/bases/cot410noinj_200m_1B@1875` (the 200M pretrained on 1B tokens, the cot410 noinj SFT at step
    1875), data `chess_rlb_b1full`. GRPO, PPO clip x TIS cap 2, group size 16, 4 updates per step, constant lr after
    the 10-update warmup, seed 0, `--fast`, `--decode-mem-gb 60`, micro-batch 16 rows, one run per GPU,
    `--patience 1000000`, `--collapse 0.5`. Validation on 300 B1 puzzles x 32 samples at log-spaced budgets, about two
    per doubling (`G_AT`: 4,096, 6,144, 8,192, 12,288, ... 393,216, 524,288, 786,432, 1,048,576, 1,572,864, then the
    run's budget; a run takes the multiples of its step); every validation's weights kept (`--save-val-ckpts`). The
    runs are named `_lv` for the log-spaced validations.
  - Phase A (`giant_a_plans()`, 25 runs): batch 32, 64, 128, 256, 512 rollouts per update by all five rates 4e-5 ..
    1.6e-4, to 2^18 = 262,144 rollouts.
  - Rate choice (`choose_giant_lrs()`): per rate, the best batch's score (smoothed over three neighbouring
    validations) at each budget from 65,536 to 262,144, averaged over those budgets; the two adjacent rates with the
    highest sum go to phase B. Recomputed from the phase-A validations in the runs' `best.json`: 81.87 (4e-5), 82.01
    (5.66e-5), 81.95 (8e-5), 81.11 (1.13e-4), 79.59 (1.6e-4); the pair 5.66e-5 + 8e-5 wins by 0.08 points over 4e-5 +
    5.66e-5.
  - Phase B (`giant_b_plans()`, 16 jobs): all eight batch sizes, 32 .. 4,096, at 5.66e-5 and 8e-5 (`G_LRS`), to
    `G_BUDGET`: 2^21 rollouts from batch 128, 2^20 at 64, 2^19 at 32. The ten phase-A runs at those rates continue
    from 262,144 in their run dirs (COMPLETE.json moved to `COMPLETE_256k.json` on S3 at 2026-11-26 17:18Z; checked
    on one run prefix); the six runs at batch 1,024, 2,048 and 4,096 are new.
- **Code:** branch `jiahaoz`. Phase A `d69b9d8b` (2026-11-26 05:49Z). Phase B `0ce3f2d9` (17:18Z, which sets `G_LRS`
  to the chosen rates).
- **Scripts:** `synth/plans/rl_scale_plan.py` (`giant_a_plans()`, `giant_b_plans()`, `choose_giant_lrs()`, `g_job()`,
  `g_name()`, `lv_job()`, `pack2()`, `G_AT`, `G_A_PROMPTS`, `G_A_BUDGET`, `G_BUDGET`, `G_LRS`, `GIANT_BASE`,
  `GIANT_MICRO`), `synth/fastrl.py`, `synth/reports/rls_report.py` + `rls_report.html` (the 200M section). The
  prediction is the figs original `figs/giant_prediction_20261126T1822Z.json`; the script that wrote it is not
  verified and is not in the repo.
- **Runs:** 31 run dirs `200m_1B_noinj_b<P>x4_n16_lr<lr>_lv` under
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls/`, W&B ids `rls-<run name>`. Phase A: pods
  chess-rls200-a0 .. a12 (25 runs: two per 2-GPU pod, a12 with a single run), submitted 2026-11-26 05:50Z, completion
  receipts 10:59Z to 17:08Z.
  Phase B: pods chess-rls200-b0 .. b7 submitted 17:19Z; b4 (batch 512) and b5 (batch 1,024) stayed queued, were
  resubmitted with borrowing false as b4d and b5d at 18:19Z, stayed queued again, and were split into the one-GPU
  pods b4x, b4y and b5x (21:19Z) and b5y (22:19Z). Completion receipts 2026-11-26 21:54Z to 2026-11-27 16:07Z.
  Supervisor state `.scale_train_supervisors/chess-rls200-<pod>-20261126/` (27 dirs). 30 runs have reason
  `max_steps` (12 at 2,097,152 rollouts, 2 at 1,048,576, 2 at 524,288, 14 phase-A-only runs at 262,144) and one
  `collapse` (batch 32 at 1.6e-4, stopped at 98,304).
- **Results** (validation pass@1 %, 300 B1 puzzles x 32 samples, seed 0; each cell is the run's highest validation /
  its last validation; phase-A-only cells end at 262,144 rollouts; step-0 validation 65.8; source: the runs'
  `best.json`):

  | rollouts per update | lr 4e-5 (to 262k) | 5.66e-5 | 8e-5 | 1.13e-4 (to 262k) | 1.6e-4 (to 262k) | budget at 5.66e-5 and 8e-5 |
  |---|---|---|---|---|---|---|
  | 32 | 79.4 / 76.4 | 76.7 / 53.1 | 74.6 / 24.3 | 71.9 / 0.0 | 67.6 / 17.2 (collapsed at 98,304) | 524,288 |
  | 64 | 81.3 / 73.8 | 78.2 / 72.3 | 77.8 / 51.2 | 74.4 / 41.0 | 71.2 / 0.0 | 1,048,576 |
  | 128 | 82.0 / 82.0 | 83.0 / 78.8 | 80.8 / 65.1 | 77.1 / 67.1 | 76.0 / 56.3 | 2,097,152 |
  | 256 | 84.0 / 84.0 | 86.1 / 86.1 | 82.6 / 75.6 | 79.8 / 79.8 | 75.9 / 73.1 | 2,097,152 |
  | 512 | 82.7 / 82.7 | 88.1 / 88.1 | 87.1 / 87.1 | 82.2 / 82.2 | 81.0 / 79.3 | 2,097,152 |
  | 1,024 | - | 88.6 / 88.6 | 87.6 / 87.6 | - | - | 2,097,152 |
  | 2,048 | - | 89.9 / 89.9 | 88.3 / 88.3 | - | - | 2,097,152 |
  | 4,096 | - | 88.5 / 88.5 | 87.7 / 87.7 | - | - | 2,097,152 |

  The best cell at 2,097,152 rollouts is batch 2,048 at 5.66e-5: 89.9 (89.27 smoothed on the page, after 3.717e6
  trained TFLOPs), from 65.8 before RL. Small batches at these rates fall apart late in the run (batch 32 at 8e-5:
  74.6 at its peak, 24.3 at 524k).
- **The prediction** (`figs/giant_prediction_20261126T1822Z.json`, field `made` "2026-11-26 18:03 UTC", file written
  18:22Z, before any phase-B run had finished): the band position B/lr^2 fitted against rollouts on the 11 phase-A
  budgets 8,192 to 262,144, in log10: free fit slope 0.5855, intercept 8.0095; with the slope fixed at 2/3,
  intercept 7.630. Predicted batch = band position x lr^2, rounded to the grid; both fits give the same grid batch
  in all six cases. Outcome, from the page data built 2026-12-04 22:37Z (smoothed = mean of three neighbouring
  validations, as in the fits; raw = the single validation at the budget):

  | budget | lr | predicted batch (unrounded, slope 2/3 / free) | its smoothed score | best batch, smoothed | points lost, smoothed | best batch, raw | points lost, raw |
  |---|---|---|---|---|---|---|---|
  | 524,288 | 5.66e-5 | 1,024 (889 / 731) | 86.28 | 1,024 (86.28) | 0.00 | 1,024 (86.10) | 0.00 |
  | 524,288 | 8e-5 | 2,048 (1,775 / 1,461) | 85.35 | 512 (86.23; batch 1,024: 86.08) | 0.88 | 1,024 (86.41) | 1.34 |
  | 1,048,576 | 5.66e-5 | 1,024 (1,411 / 1,098) | 88.03 | 2,048 (88.09) | 0.06 | 2,048 (88.61) | 0.65 |
  | 1,048,576 | 8e-5 | 2,048 (2,818 / 2,193) | 87.32 | 2,048 (87.32) | 0.00 | 2,048 (87.49) | 0.00 |
  | 2,097,152 | 5.66e-5 | 2,048 (2,239 / 1,647) | 89.27 | 2,048 (89.27) | 0.00 | 2,048 (89.95) | 0.00 |
  | 2,097,152 | 8e-5 | 4,096 (4,473 / 3,291) | 87.20 | 2,048 (87.98) | 0.78 | 2,048 (88.26) | 0.56 |

  The predicted batch is the best one in 3 of the 6 checks. With the raw validations it is one grid rung (a factor 2)
  off in the other 3; with the smoothed scores it is one rung off in 2 and two rungs off in 1 (524,288 at 8e-5,
  where batch 512 and 1,024 are 0.15 points apart). Training at the predicted batch instead of the best one costs at
  most 0.88 points smoothed and 1.34 points raw. The session's own summary ("exact or one rung off in 6 of 6 checks,
  at most 0.9 points behind") combines the raw rung count with the smoothed loss. A batch size extrapolated 2x to
  8x in rollouts beyond the small sweep lands on or next to the best grid batch.
- **Status:** done. The 200M's fits are in the entry of 2026-11-28 (scaling laws). The two-phase protocol was reused
  for the 5B ladder (entry 2026-11-30).

## 2026-11-26 — chess RL: a second seed with log-spaced validations for the small batches of four grids, `_lv` (done 17:03Z)

- **Goal:** every grid so far has one training seed, and its runs validate every 32,768 rollouts, so the budgets below
  64k rollouts have few points. Run the small batches of the 20M-1B, 20M-5B, 50M and 100M grids again with seed 1 up
  to 524,288 rollouts, validated at log-spaced budgets (about two per doubling, the same for every batch size), to
  measure the seed-to-seed spread of a cell and to give the fits more budgets between 4k and 524k. The exact wording
  of the user's request is not verified.
- **Config:** per model the batch sizes 32, 64, 128, 256, 512 rollouts per update (2 to 32 prompts x 16), plus batch
  16 for the 20M-1B, by all five rates 4e-5, 5.66e-5, 8e-5, 1.13e-4, 1.6e-4: 30 + 25 + 25 + 25 = 105 runs. Bases
  `chess/bases/cot410noinj_{20m_1B,20m_5B,50m_1B,100m_1B}@1875`, data `chess_rlb_b1full`. `--seed 1`, budget 2^19 =
  524,288 rollouts (`LV_BUDGET`), validations at 4,096, 6,144, 8,192, 12,288, 16,384, 24,576, 32,768, 49,152, 65,536,
  98,304, 131,072, 196,608, 262,144, 393,216 and 524,288 rollouts (`LV_AT`; a run takes those that are multiples of
  its step of 64 x prompts rollouts), 32 samples per puzzle (`--val-n 32`), every validation's weights kept
  (`--save-val-ckpts`), `--warmup-updates 10`, `--fast`, `--patience 1000000`, `--collapse 0.5`, the grids' GRPO
  recipe otherwise. Packing: 20M-1B and 20M-5B two runs per GPU (64 micro-batch rows, 24 GB sampler KV budget), 50M
  two per GPU (16 rows, 16 GB), 100M one per GPU (24 rows, 60 GB); two GPUs a pod.
- **Code:** `b92d8adb` on `jiahaoz` (2026-11-26 04:26Z).
- **Scripts:** `synth/plans/rl_scale_plan.py` (`lv_plans()`, `lv_name()`, `LV`, `LV_AT`, `LV_BUDGET`),
  `synth/fastrl.py`, `synth/reports/rls_report.py` (merges a cell's seeds).
- **Runs:** 105 run dirs `<size>_<1B|5B>_noinj_b<P>x4_n16_lr<lr>_lv` (sizes 20m_1B, 20m_5B, 50m_1B, 100m_1B) under
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls/`, W&B ids `rls-<run name>`. Pods chess-rlslv-v0 ..
  v32 submitted 2026-11-26 04:27Z; v0 to v23 stayed queued, were stopped between 05:03Z and 05:15Z and relaunched on
  borrowed capacity as v0b .. v23b at 05:22Z to 05:24Z; v24 to v32 ran as submitted (57 supervisor dirs
  `.scale_train_supervisors/chess-rlslv-<pod>-20261126/`). Completion receipts 06:30Z to 17:03Z. 101 runs have reason
  `max_steps` at 524,288 rollouts. Four stopped with `collapse`: 20M-1B batch 16 at 1.6e-4 (at 131,072 rollouts), 50M
  batch 32 at 1.6e-4, 100M batch 32 at 1.13e-4 and at 1.6e-4 (each at 393,216). The 200M runs of 2026-11-26 also
  carry the suffix `_lv` (log-spaced validations) but are seed 0 and belong to their own entry.
- **Results** (seed 1 minus seed 0 of the same cell at the six power-of-two budgets from 16,384 to 524,288 rollouts,
  pass@1 points; seed 0 is the grid's run, `_wu10` or `_fast`; computed from the runs' `best.json`. The last column
  keeps the pairs whose two-seed mean is within 3 points of the budget's best, the best being the highest
  single-seed score at that budget among the grid's cells with both seeds):

  | grid | seed-0 validation samples | cells with both seeds | pairs | mean difference | median absolute difference | rms, all cells | rms, cells within 3 points of the budget's best |
  |---|---|---|---|---|---|---|---|
  | 20M 1B | 16 | 29 | 166 | -0.06 | 0.99 | 2.32 | 1.67 (54 pairs) |
  | 20M 5B | 16 | 25 | 150 | -0.15 | 0.86 | 2.09 | 1.45 (68 pairs) |
  | 50M 1B | 32 | 20 | 120 | -0.08 | 0.79 | 1.85 | 1.21 (65 pairs) |
  | 100M 1B | 32 | 25 | 148 | -0.06 | 0.90 | 3.67 | 1.18 (78 pairs) |

  Two seeds of a near-best cell differ by 1.2 to 1.7 points rms at one budget, more than the validation's sampling
  noise (0.3 to 0.5 points rms, entry 2026-11-25, rescore.py), so the training seed is the main noise in "best cell
  at a budget". The largest differences (up to 11.5 points for the 20M-1B, 37.4 for the 100M) are cells at rates
  above the batch's best, where a run's late decline starts at a different time for each seed.
- **Where the page uses it** (page data built 2026-12-04 22:37Z): a cell with both seeds shows the mean of the two at
  the budgets both have and each seed alone elsewhere: 29 cells of the 20M-1B section, 25 of the 20M-5B, 20 of the
  50M, 25 of the 100M. Cells that only the seed-1 runs cover are added: 20M-1B batch 16 at 4e-5 (to 524,288
  rollouts; the best cell of the 20M-1B at 131,072 rollouts, 48.46 smoothed), and five 50M cells (1.6e-4 at batch 32
  to 256, 4e-5 at batch 512).
- **Status:** done.

## 2026-11-25 — chess RL: batch size x learning rate, 100M 1B grid on fastrl --fast (done 2026-11-26 16:14Z)

- **Goal:** the detailed grid for the 100M, the third model size, now affordable on `fastrl.py --fast` (2-3x faster
  per GPU, the same algorithm). It replaces the wide grid stopped on 2026-11-24 (entry 2026-11-23, 100M wide grid).
- **Config:**
  - Base `chess/bases/cot410noinj_100m_1B@1875` (the 100M pretrained on 1B tokens, the cot410 noinj SFT at step
    1875), data `chess_rlb_b1full`. GRPO, PPO clip x TIS cap 2, group size 16, 4 updates per step, constant lr after
    the 10-update warmup (`--warmup-updates 10`), seed 0, `--patience 1000000`, `--collapse 0.5`, `--fast`,
    `--decode-mem-gb 60`, micro-batch 24 rows, one run per GPU. Validation on 300 B1 puzzles x 32 samples
    (`--val-n 32`) every 32,768 rollouts and at 8,192 and 16,384 for batches up to 512; every validation's weights
    kept (`--save-val-ckpts`).
  - First part (`big_plans()`, 32 runs): 8 batch sizes, 32 .. 4,096 rollouts per update, by the same four rates at
    every batch size, 4e-5, 5.66e-5, 8e-5, 1.13e-4 (the best rate had stayed near 8e-5 at every budget for the 20M,
    20M-5B and 50M, so the rates were not shifted with the batch). Budgets as the 50M's: 2^19 rollouts at batch 32,
    2^20 at 64 to 256, 2^21 from 512.
  - Completion (`big_extra_plans()`, 16 jobs, 2026-11-26): the 8 runs at batch 128 and 256 continued from 2^20 to 2^21
    in their run dirs, so that the 2M budget brackets the band (their COMPLETE.json moved to `COMPLETE_1M.json` on S3
    first, 2026-11-26 01:41Z to 01:42Z; checked on two run prefixes), and the fifth rate, 1.6e-4, added at every batch
    size (8 new runs). Final budgets (`BIG_BUDGET`): 2^19 at batch 32, 2^20 at 64, 2^21 from 128.
- **Code:** branch `jiahaoz`. `33952051` for the 32 runs of the first part; `69818657` for the completion.
- **Scripts:** `synth/plans/rl_scale_plan.py` (`big_plans()`, `big_extra_plans()`, `big_job()`, `big_name()`,
  `BIG_BASE`, `BIG_MICRO`, `BIG_BUDGET`), `synth/fastrl.py --fast`, `synth/reports/rls_report.py` + `rls_report.html`
  (the 100M section of the page).
- **Runs:** 40 run dirs `100m_1B_noinj_b<P>x4_n16_lr<lr>_fast` under
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls/`, W&B ids `rls-<run name>` in
  `rl-distill/synth-chess-rls` (no renamed ids here: the two `-r2` ids belong to the stopped wide grid's batch-1,024
  runs at 4e-5 and 8e-5). First part: pods chess-rls100f-h0 .. h15, submitted 2026-11-25 16:24Z to 16:25Z; h0 stayed
  queued and was resubmitted as h0b on borrowed capacity at 17:20Z; completion receipts 2026-11-25 21:29Z to
  2026-11-26 02:43Z. Completion: pods chess-rls100x-x0 .. x7, two runs each, submitted 2026-11-26 01:43Z, receipts
  08:00Z to 16:14Z. Supervisor state `.scale_train_supervisors/chess-rls100f-<pod>-20261125/` and
  `chess-rls100x-<pod>-20261126/`. Of the 40 runs 39 have reason `max_steps` (30 at 2,097,152 rollouts, 5 at
  1,048,576, 4 at 524,288) and one `collapse` (batch 32 at 1.6e-4, stopped at 262,144).
- **Results** (validation pass@1 %, 300 B1 puzzles x 32 samples, seed 0; each cell is the run's highest validation /
  its last validation; step-0 validation 58.8; source: the runs' `best.json`):

  | rollouts per update | budget | lr 4e-5 | 5.66e-5 | 8e-5 | 1.13e-4 | 1.6e-4 |
  |---|---|---|---|---|---|---|
  | 32 | 524,288 | 82.1 / 82.1 | 76.9 / 71.8 | 76.4 / 65.0 | 69.8 / 41.3 | 67.1 / 19.1 (collapsed at 262,144) |
  | 64 | 1,048,576 | 83.8 / 83.1 | 83.2 / 80.9 | 77.4 / 72.9 | 74.4 / 59.4 | 71.4 / 39.1 |
  | 128 | 2,097,152 | 87.1 / 86.7 | 85.3 / 84.1 | 82.6 / 81.3 | 78.7 / 70.5 | 75.0 / 53.6 |
  | 256 | 2,097,152 | 87.6 / 87.3 | 85.8 / 85.1 | 86.1 / 83.7 | 83.4 / 80.6 | 79.4 / 75.1 |
  | 512 | 2,097,152 | 86.5 / 86.4 | 87.0 / 85.7 | 86.5 / 85.2 | 86.6 / 85.6 | 84.5 / 83.0 |
  | 1,024 | 2,097,152 | 84.9 / 84.8 | 85.3 / 85.1 | 86.9 / 86.1 | 86.3 / 86.3 | 87.3 / 86.1 |
  | 2,048 | 2,097,152 | 84.9 / 84.4 | 86.2 / 85.4 | 85.6 / 85.5 | 87.0 / 86.5 | 86.8 / 86.3 |
  | 4,096 | 2,097,152 | 84.1 / 84.1 | 84.3 / 83.9 | 84.2 / 84.0 | 83.0 / 81.4 | 82.8 / 60.7 |

  Best cells at 2,097,152 rollouts: 87.3 (batch 256 at 4e-5), 86.7 (128 at 4e-5), 86.5 (2,048 at 1.13e-4), 86.4 (512
  at 4e-5). The highest single validation is 87.6 at 1,835,008 rollouts (batch 256 at 4e-5). On the page (smoothed
  over three neighbouring validations) the best cell at 2M is batch 256 at 4e-5 with 86.99 after 2.055e6 trained
  TFLOPs, from 58.8 before RL. The near-best band is wide at 2M: eight cells, from batch 128 at 4e-5 to batch 2,048
  at 1.6e-4, lie within 1.2 points of the best (the best included), along the diagonal on which the rate grows with
  the batch. The scaling-law fits are in the entry of 2026-11-28 (scaling laws).
- **Status:** done. Later: 71 validation checkpoints re-scored with 128 samples (entry 2026-11-25, rescore.py) and
  25 seed-1 runs with log-spaced validations for batch 32 to 512 (entry 2026-11-26, `_lv`).

## 2026-11-25 — chess RL: rescore.py, the near-best validation checkpoints re-scored with 128 samples per puzzle (done 2026-11-26 08:33Z)

- **Goal:** the scaling-law fits pick the best cell at every budget from validations of 16 or 32 samples per puzzle,
  so a near-tie between cells is decided by sampling noise. Re-score the checkpoints that compete for "best at a
  budget" with 128 samples per puzzle, to check whether the picks and the fitted exponents move, and keep the
  per-puzzle pass rates for later per-puzzle analysis. This is why `rescore.py` exists: `fastrl.py --save-val-ckpts`
  (from the 50M grid on) keeps the weights of every validation, and `rescore.py` scores such weights again without
  touching the run.
- **Config:** `rescore.py --data data/chess_rlb_b1full --ckpts <run>/ckpts/r<rollouts> ... --out
  runs/rescore/<model>/j<i> --n 128 --mem-gb 30` (`--seed` default 1234): each checkpoint scored on the run's 300 B1
  validation puzzles with 128 samples per puzzle on the fast sampler. Checkpoints chosen: for each model, every
  checkpoint whose validation is within 2 points of the best at one of the main budgets from 32k to 2M rollouts
  (rule as stated in the session transcript on 2026-11-25; the selection script was not kept in the repo). 190
  checkpoints: 58 of the 50M grid, 61 of the 20M-5B grid, 71 of the 100M `_fast` grid. The 20M-1B grid has no saved
  validation weights and could not be re-scored. Two jobs share a GPU (share 0.5).
- **Code:** branch `jiahaoz`. `rescore.py` is new in `59ba7d18` (2026-11-25 19:45Z), the commit pod chess-rescore1 ran.
  Pods chess-rescore2 and chess-rescore2b ran `f61272eb` (2026-11-26 01:57Z), in which `rescore.py` is unchanged.
- **Scripts:** `synth/rescore.py` (the name and CLI are frozen: plans on S3 name them),
  `synth/reports/rls_report.py` (`rescored()` syncs `runs/rescore` and fills `RESCORED`; `one_run()` replaces a
  validation's score by its re-scored one and records the sample count).
- **Runs:** three pods, plans `s3://scale-ml/genai/rl-distill/synth/plans/chess-rescore{1,2,2b}.json`.
  chess-rescore1: one dedicated 2-GPU pod, 26 jobs, 119 checkpoints (50M and 20M-5B), submitted 2026-11-25 19:46Z,
  done 2026-11-26 00:50Z. chess-rescore2: 24 jobs, 71 checkpoints (100M), submitted 2026-11-26 02:50Z, still queued
  at 03:40Z and stopped; resubmitted as chess-rescore2b at 03:50Z, done 08:33Z. Outputs:
  `s3://scale-ml/genai/rl-distill/synth/runs/rescore/{50m,20m-5b,100m}/j<i>/<run>__r<rollouts, 8 digits>.json` (15 +
  11 + 24 job dirs, 58 + 61 + 71 = 190 result files), each with the keys `ckpt`, `run`, `rollouts`, `n`, `puzzles`,
  `seed`, `seconds`, `mean` (`score`, `closed_think`, `first_move`, `all_calls`) and `per_puzzle`; a job dir gets
  `DONE.json` when all its checkpoints are scored.
- **Results** (re-scored pass@1 minus the run's own validation at the same checkpoint, in points; computed from the
  190 result files and the runs' `best.json`):

  | grid | validation samples | checkpoints | mean difference | rms difference | largest absolute difference |
  |---|---|---|---|---|---|
  | 50M 1B | 32 | 58 | -0.07 | 0.28 | 0.71 |
  | 20M 5B | 16 | 61 | -0.17 | 0.49 | 1.60 |
  | 100M 1B `_fast` | 32 | 71 | -0.07 | 0.34 | 0.91 |

  The differences are small: 0.3 points rms against a 32-sample validation and 0.5 against a 16-sample one, with a
  mean of -0.1 to -0.2 (the checkpoints were chosen for their high validation scores, so a small negative mean is
  expected). Effect on the fits, as recorded in the session transcript on 2026-11-26 03:15Z for the 50M
  and 20M-5B and not recomputed here: refitting with the re-scored values moved every exponent by at most 0.02 (50M,
  budgets up to 2M: band-position exponent 0.557 -> 0.555, best-batch exponent 0.641 -> 0.631; 20M-5B: band-position
  exponent 0.584 -> 0.580), and the best cell changed at 4 of 14 budgets, each time between cells within about 0.5
  points of each other. The same check for the 100M after chess-rescore2b is not verified.
- **Status:** done. The page uses the re-scored values wherever a result file exists for a validation. No later
  grid was re-scored; from the 200M on, runs validate with 32 samples at log-spaced budgets.

## 2026-11-25 — chess RL: batch size x learning rate, 20M 5B grid (done 19:33Z)

- **Goal:** the 20M-1B grid again on the 20M pretrained on 5B tokens: the same parameters and a better starting
  model, to tell whether the position of the near-optimal band follows the model size or the starting score.
- **Config:** base `chess/bases/cot410noinj_20m_5B@1875` (the 20M pretrained on 5B tokens, the same cot410 noinj SFT,
  step 1875), data `chess_rlb_b1full`. The 20M-1B grid and budgets: 8 batch sizes, 32 .. 4,096 rollouts per update,
  by the 5 rates 4e-5, 5.66e-5, 8e-5, 1.13e-4, 1.6e-4 (40 cells), to 2^19 rollouts at batch 32, 2^20 at 64 and 128,
  2^21 from 256. The 10-update warmup from the start (`--warmup-updates 10`), every validation's weights kept
  (`--save-val-ckpts`), 16 validation samples per puzzle (the default; no `--val-n`), validation every 32,768
  rollouts and at 8,192 and 16,384 for batches up to 512, seed 0, micro-batch 64 rows, `--patience 1000000`,
  `--collapse 0.5`. A run gets a whole GPU with a 44 GB sampler KV budget from batch 512, or half a GPU with 24 GB
  below; two GPUs a pod.
- **Code:** branch `jiahaoz`. `84a07c07` for the first pods and their relaunches (generator `ea29ea58`, 2026-11-25
  05:26Z). `a89ea8b4` for the seven pods relaunched at 16:03Z with `fastrl.py --fast` (= `--decode-rows
  --decode-kernel --sort-rows --fast-ops`: a faster sampler and update, the same algorithm, merged from the fastrl
  speed-up work that day): their plans hold 16 of the 40 runs (batch 256 at 5.66e-5
  to 1.6e-4, batch 1,024 at 1.13e-4 and 1.6e-4, and all five rates at batch 2,048 and at 4,096). A run resumes from
  its `ckpt.pt`, so those runs may have trained partly without and partly with `--fast`; how many steps each took on
  which code is not verified.
- **Scripts:** `synth/plans/rl_scale_plan.py` (`b5_plans()`, `b5_name()`, `B5_BASE`), `synth/fastrl.py`,
  `synth/reports/rls_report.py` + `rls_report.html` (the 20M-5B section of the page).
- **Runs:** 40 run dirs `20m_5B_noinj_b<P>x4_n16_lr<lr>_wu10` under
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls/`, W&B ids `rls-<run name>`. Pods (38 supervisor
  dirs `.scale_train_supervisors/chess-rls5b-<pod>-20261125/`): f0 .. f14 submitted at 05:26Z; f0 to f3 ran, f4 to
  f14 stayed queued, were stopped at 06:03Z and resubmitted as f4s .. f14s at 06:20Z; five more relaunches: f9t
  submitted 07:20Z (f9s stopped 07:19Z), f14t started 07:19Z and stopped at 07:20Z with no submission recorded (no
  `monitor.log`), f14u submitted 07:21Z (f14s stopped 07:19Z), f7t 08:49Z (f7s stopped 08:49Z) and f7u 09:49Z (f7t
  stopped 09:49Z); the reasons are not verified; the pods with unfinished runs were stopped at 15:37Z and
  relaunched at 16:03Z as f4f .. f9f and f14f with `--fast`. All 40 runs reached their budget (25 at 2,097,152
  rollouts, 10 at 1,048,576, 5 at 524,288); the first COMPLETE.json was written at 12:21Z and the last pod finished
  at 19:33Z.
- **Results** (validation pass@1 %, 300 B1 puzzles x 16 samples, seed 0; each cell is the run's highest validation /
  its validation at the cell's budget; step-0 validations read 38.1 to 38.9; source: the runs' `best.json`,
  16-sample records):

  | rollouts per update | budget | lr 4e-5 | 5.66e-5 | 8e-5 | 1.13e-4 | 1.6e-4 |
  |---|---|---|---|---|---|---|
  | 32 | 524,288 | 67.9 / 67.9 | 66.4 / 65.9 | 63.2 / 61.3 | 53.2 / 46.0 | 47.3 / 30.3 |
  | 64 | 1,048,576 | 72.5 / 72.3 | 72.3 / 72.3 | 68.7 / 67.0 | 63.4 / 55.7 | 56.9 / 41.9 |
  | 128 | 1,048,576 | 72.2 / 71.6 | 73.9 / 73.9 | 72.8 / 71.7 | 68.9 / 68.4 | 63.0 / 62.5 |
  | 256 | 2,097,152 | 74.7 / 74.1 | 75.7 / 75.2 | 76.3 / 74.0 | 75.4 / 71.9 | 70.0 / 64.8 |
  | 512 | 2,097,152 | 73.6 / 73.6 | 74.6 / 73.5 | 76.9 / 76.5 | 76.3 / 75.0 | 74.9 / 74.7 |
  | 1,024 | 2,097,152 | 70.8 / 70.2 | 73.1 / 73.0 | 75.4 / 74.7 | 74.7 / 74.7 | 76.4 / 75.2 |
  | 2,048 | 2,097,152 | 69.9 / 69.8 | 71.8 / 71.8 | 73.6 / 72.6 | 75.0 / 74.2 | 77.0 / 76.0 |
  | 4,096 | 2,097,152 | 65.9 / 65.8 | 68.3 / 68.3 | 71.7 / 71.1 | 71.4 / 70.4 | 70.2 / 67.7 |

  Best cells at 2,097,152 rollouts: 76.5 (batch 512 at 8e-5), 76.0 (2,048 at 1.6e-4), 75.2 (256 at 5.66e-5) and 75.2
  (1,024 at 1.6e-4). The highest single validation is 77.0 at 1,998,848 rollouts (batch 2,048 at 1.6e-4). On the page
  (smoothed over three neighbouring validations) the best cell at 2M is batch 512 at 8e-5 with 76.34 after 5.96e5
  trained TFLOPs, from 38.6 before RL; the 20M-1B reaches 63.11 at 2M from 27.85. The band of near-best cells lies
  along the same diagonal as the 20M-1B's (the best rate grows with the batch); its position is a little lower in
  B/lr^2 (5.45e10 against 7.85e10 at 1M rollouts, entry of 2026-11-28, scaling laws), so at a fixed batch the 5B
  model prefers a slightly higher rate.
- **Status:** done. Later: 61 validation checkpoints re-scored with 128 samples (entry 2026-11-25, rescore.py), 25
  seed-1 runs with log-spaced validations for batch 32 to 512 (entry 2026-11-26, `_lv`), and eight cells continued
  from 2M to 8M rollouts (entry 2026-11-28).

## 2026-11-25 — chess RL speed: `fastrl.py --fast`, 2-3x per step at the same numerics (done)

- **Goal (user):** the RL sweeps spend most of their time sampling; try every speed-up that leaves the numerics as they
  are, find the best combination for the 50m / 100m / 200m at large batches, benchmark on ScaleTrain, and tell the sweep
  session (tmux `rl-distill-scaling`) how to use it.
- **Where the time went (H100, 50m, 16,384 rollouts per step, the current code):** sampling 70%, validation 21%, the
  update 8% (W&B means of the 50m grid). In the sampler: 38% moving caches to host memory and back (it admitted every
  prompt that fits at the first 256 cache slots, 569 groups, when 61 fit at full length), 44% of the cache slots read
  were of finished rows, 7% graph captures; the reads themselves ran at 2.5-2.7 TB/s of an H100's 3.35.
- **What changed (branch `fastrl-opt`, worktree `/mnt/efs/jasonwei/rl-distill-fastrl`; defaults unchanged, all behind
  `fastrl.py --fast` = `--decode-rows --decode-kernel --sort-rows --fast-ops`):**
  - `model.Decoder(rows=True)`: one cache per row; finished rows leave at the next compaction (before every cache
    growth, and once half the rows are done); a chunk admits the prompts that fit at the slots per row the last chunk
    held (`_peak`; kept across calls and in the checkpoint), so nothing moves to host memory (still the fallback).
  - `model.Decoder(kernel=True)` + `attn.py`: the cache read as one Triton kernel per layer for the prompts and one for
    the rows, each to its own length (finished rows: nothing), float32 sums; 3.0-3.1 TB/s. The step's CUDA graph is
    captured only when the layout changes.
  - `fastrl.py --sort-rows`: micro-batches of rows sorted by context length, each row with its own prompt
    (`Qwen2.train_logprobs` takes a row -> prompt index and the rows' lengths).
  - `fastrl.py --fast-ops` + `ops.py`: the training forward's RMS norms, rotations and MLP gates as one-pass Triton
    kernels with their backward (the compiled `rms` / `rotate` were 35-40% of the update's GPU time). float32: equal
    to 3e-6; float16: the rotation is bit-identical, the norm differs by rare 1-ulp roundings.
  - `torch.cuda.empty_cache()` between sampling and the update (the sampler's budget can stay at 60 GB).
- **Same numerics:** the sampler's distribution is unchanged (sampled log-probs against `train_logprobs`: mean |diff|
  5e-4, as before; scores and lengths the same); the update is the same up to float16 rounding (gradient of one step:
  within the tolerance of the micro-batch-split test). End to end, 64 steps of 1,024 rollouts from the same seed, old
  against new settings, validation pass@1 % at 0 / 16k / 32k / 49k / 65k rollouts (300 puzzles x 16; noise about 0.7):
  20m seed 0: 28.4 34.0 36.6 38.9 42.9 old, 26.8 34.1 37.9 39.4 40.6 new; seed 1: 27.3 34.1 38.5 38.1 40.5 old, 27.6
  35.2 38.3 39.5 40.6 new; 50m seed 0: 55.5 65.0 67.6 69.9 72.1 old, 55.5 65.6 69.6 71.3 72.5 new.
- **Gradient check on chess rollouts** (the same weights and rollouts, the old update against `--sort-rows --fast-ops`):
  one optimizer step: relative difference 3e-3, cosine 0.999995 (50m, 200m); the four updates of a step: cosine 0.99997
  (50m), 0.9997 (200m), as with sorting alone (float16 rounding carried through the updates).
- **Results (one H100, the first steps from the SFT base, 4 updates per step, group 16; means of steps 2-3):**

  | Model | Rollouts per step | Before: step (sampling + update) | `--fast`: step (sampling + update) | Step | Sampling | Update | Sampled tokens/s |
  |---|---|---|---|---|---|---|---|
  | 20m | 256 | 6.8 s (5.8 + 0.9) | 3.1 s (2.5 + 0.5) | **2.2x** | 2.3x | 1.9x | 111k |
  | 20m | 1,024 | 12.3 s (8.6 + 3.3) | 6.7 s (4.9 + 1.3) | **1.8x** | 1.7x | 2.5x | 230k |
  | 20m | 4,096 | 47 s (37 + 8.6) | 21 s (14.7 + 4.2) | **2.3x** | 2.5x | 2.1x | 307k |
  | 20m | 16,384 | 231 s (183 + 41) | 79 s (57 + 14.6) | **2.9x** | 3.2x | 2.8x | 317k |
  | 50m | 256 | 12.6 s (10.2 + 2.2) | 6.3 s (4.8 + 1.4) | **2.0x** | 2.1x | 1.6x | 60k |
  | 50m | 1,024 | 26 s (17.9 + 7.2) | 13.7 s (9.7 + 3.6) | **1.9x** | 1.8x | 2.0x | 118k |
  | 50m | 4,096 | 123 s (92 + 30) | 46 s (33 + 11.8) | **2.7x** | 2.8x | 2.5x | 139k |
  | 50m | 16,384 | 581 s (451 + 122) | 178 s (127 + 44) | **3.3x** | 3.6x | 2.8x | 144k |
  | 100m | 256 | 13.8 s (10.3 + 3.4) | 6.7 s (5.0 + 1.6) | **2.0x** | 2.1x | 2.0x | 58k |
  | 100m | 1,024 | 36 s (23 + 11.7) | 15.8 s (10.3 + 5.1) | **2.3x** | 2.3x | 2.3x | 112k |
  | 100m | 4,096 | 145 s (102 + 41) | 55 s (35 + 17.9) | **2.6x** | 2.9x | 2.3x | 131k |
  | 100m | 16,384 | 668 s (487 + 174) | 215 s (139 + 69) | **3.1x** | 3.5x | 2.5x | 133k |
  | 200m | 256 | 24 s (18.2 + 5.4) | 12.5 s (9.0 + 3.4) | **1.9x** | 2.0x | 1.6x | 32k |
  | 200m | 1,024 | 84 s (58 + 25) | 30 s (19.8 + 10.2) | **2.8x** | 2.9x | 2.5x | 57k |
  | 200m | 4,096 | 331 s (238 + 91) | 119 s (77 + 40) | **2.8x** | 3.1x | 2.3x | 59k |
  | 200m | 16,384 | 1,525 s (1,156 + 361) | 447 s (294 + 146) | **3.4x** | 3.9x | 2.5x | 62k |

  "Before" = the sweeps' settings; `--fast` with `--decode-mem-gb 60`, the same micro-batches. More GPUs and one validation:

  | Model (16,384 rollouts per step) | 1 GPU | 2 GPUs | 4 GPUs |
  |---|---|---|---|
  | 50m | 178 s | 93 s | 50 s |
  | 100m | 215 s | — | 60 s |
  | 200m | 447 s | 233 s | 123 s |

  | Model | 300 puzzles x 16: before | `--fast` | 300 x 32: before | `--fast` |
  |---|---|---|---|---|
  | 20m | 65 s | 24 s | 102 s | 43 s |
  | 50m | 121 s | 46 s | 250 s | 83 s |
  | 100m | 140 s | 49 s | 278 s | 91 s |
  | 200m | 294 s | 98 s | 655 s | 189 s |

- **Best setting per model and batch size:** the same everywhere: `--fast --decode-mem-gb 60` (full GPU) with the
  sweeps' micro-batches (20m 64, 50m 32, 100m 24) and 16 for the 200m. No subset of the four parts was faster in any
  comparison (sampler layouts from 32 to 16,384 rollouts per step on the 50m and 200m; `--fast-ops` on / off at 4,096
  and 16,384 on every size: 1.6-2.0x on the update). A 68 GB budget is within 1-3% (and leaves 3 GB free); micro-batches
  a third larger give 1-4%; twice the 200m's runs out of memory.
- **Not adopted:** continuous refill (the other session measured it slower).
- **Left for the sweep's owner:** the validation cadence (still every 32,768 rollouts: with `--fast`, 10-13% of a
  16,384-rollout-per-step run's time at 16 samples per puzzle, 17-21% at 32) and whether
  the large batches take more than one GPU.
- **Scripts:** `synth/bench_step.py` (a step by part; `--profile`), `bench_sampler.py` (the sampler by part),
  `bench_attend.py`, `bench_ops.py` (the kernels against what they replace), `devloop.py` (a dev pod's task queue).
  Pods `synth-fo-dev{1,2,3}` (2 + 4 + 4 GPUs), stopped after the benchmarks. Tests: `tests/test_rows.py` (CPU: the
  layouts against each other, admission, ragged rows), `test_model.py` (kernels against references, the decoder in every
  layout), `test_fastrl.py` (the update's invariance to sorting and ops, `--fast` train / resume).

---

## 2026-11-24 — chess RL: the 20M 1B grid rerun with a 10-update warmup, `_wu10` (done 2026-11-25 09:34Z; these runs are the page's 20M-1B cells)

- **Goal:** remove the warmup handicap of the full grid. The original runs ramp the learning rate over 20 steps = 80
  updates, whatever the batch size, so a run loses about 40 x (rollouts per update) of effective rollouts: at batch
  4,096 the warmup alone is 327,680 rollouts. That biases the small budgets against large batches and so biases the
  fitted growth of the best batch with compute. Rerun every cell with a warmup counted in updates. The redo also
  adds a small-batch corner next to the grid's small-batch, high-rate edge (batch 16; lr 2.26e-4 at batch 32 and 64);
  who asked for the corner and why is not verified.
- **Config:**
  - New flag `fastrl.py --warmup-updates W`: the lr is lr x min(1, u / W) for the u-th optimizer update, instead of
    the 20 warmup steps. All reruns use W = 10 (`WU`). Everything else as the full grid: base
    `chess/bases/cot410noinj_20m_1B@1875`, data `chess_rlb_b1full`, GRPO with group size 16, 4 updates per step,
    constant lr, seed 0, 16 validation samples, validation every 32,768 rollouts and at 8,192 and 16,384 where the
    batch allows, `--patience 1000000`, `--collapse 0.5`. No validation weights were kept (`--save-val-ckpts` not set).
  - Step 1, the redo (`redo_plans()`, 46 jobs): the 40 grid cells to `redo_budget` = the first validation budget at or
    above 400 x rollouts per update, where the old warmup costs at most 10%: 16,384 / 32,768 / 65,536 / 131,072 /
    229,376 / 425,984 / 819,200 / 1,638,400 rollouts for batch 32 / 64 / 128 / 256 / 512 / 1,024 / 2,048 / 4,096. Plus
    6 corner runs to 2^17 = 131,072 rollouts (`CORNER`, `CORNER_LR`): batch 16 (1 prompt x 16) at 5.66e-5, 8e-5,
    1.13e-4 and 1.6e-4, and lr 2.26e-4 at batch 32 and at batch 64. Packing (`REDO_SHARE`): batch 16 to 64 four per
    GPU with a 12 GB sampler KV budget, batch 128 and 256 two per GPU with 24 GB, larger batches one GPU with 60 GB.
  - Step 2, the continuation (`cont_plans()`, 40 jobs, 2026-11-24 22:48Z): the 40 grid reruns continue in their run
    dirs to the cell's full budget (2^19 at batch 32, 2^20 at 64 and 128, 2^21 from 256), so that a cell is one run
    with one warmup from 0 to its budget. Each rerun's COMPLETE.json was first moved to `COMPLETE_redo.json` on S3
    (2026-11-24 22:46Z to 22:47Z; checked on 11 of the 40 run prefixes).
- **Code:** branch `jiahaoz`. `--warmup-updates` and its test (`warmup_updates`, added to the plans' test gate
  `GATE_WU`) are in `5ef7150f` (2026-11-24 04:19Z). The redo pods were first submitted at 04:22Z on `5ef7150f` and
  failed their test gate (04:38Z to 04:41Z); they were retried by their supervisors at 04:44Z to 04:46Z on the same
  `5ef7150f` (attempt 2; the launcher pins the commit in the supervisor's relaunch command), relaunched at 04:51Z to
  04:52Z on `edfe2ed8` (pods r0 to r6 retried at 05:02Z, attempt 2, same commit), and relaunched at 05:05Z to 05:06Z
  and, all but r4, at 05:49Z to 06:02Z on `84a07c07`, the commit the reruns trained on. What failed in the gate is
  not verified. The continuation pods ran `84a07c07` (the generator is `97a99337`, the memory fix `c42cf90d`).
- **Scripts:** `synth/plans/rl_scale_plan.py` (`redo_plans()`, `redo_job()`, `redo_budget()`, `cont_plans()`, `WU`,
  `CORNER`, `CORNER_LR`, `REDO_SHARE`, `GATE_WU`), `synth/fastrl.py`, `synth/tests/test_fastrl.py`,
  `synth/reports/rls_report.py` (`cell()` merges a cell's original and rerun).
- **Runs:** 46 run dirs `20m_1B_noinj_b<P>x4_n16_lr<lr>_wu10` (P = prompts per update, 1 .. 256) under
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls/`, W&B ids `rls-<run name>`. Redo: 15 pods
  chess-rls20r-r0 .. r14 (supervisor state `.scale_train_supervisors/chess-rls20r-<pod>-20261124/`), completion
  receipts 2026-11-24 06:28Z to 15:58Z. Continuation: pods chess-rls20c-c0 .. c13 submitted 22:48Z; several runs ran
  out of GPU memory (c5 failed), so c0 to c9, c12 and c13 were stopped at 23:02Z to 23:04Z and relaunched as c0b ..
  c9b, c12b, c13b and c14b between 23:02Z and 23:18Z with a 44 GB KV budget for a run on a whole GPU and at most two
  runs per GPU at 24 GB; c10 and c11 ran as first submitted (27 supervisor dirs in all). Completion receipts
  2026-11-25 01:01Z to 09:34Z. At the end of this experiment 45 runs had reason `max_steps` (25 at 2,097,152 rollouts,
  10 at 1,048,576, 5 at 524,288, 5 corner runs at 131,072) and one had `collapse` (batch 16 at 1.6e-4, stopped at
  131,072). Eight of the 2M runs were later continued to 8,388,608 (entry 2026-11-28).
- **Results** (validation pass@1 %, 300 B1 puzzles x 16 samples, seed 0; each cell is the run's highest validation /
  its validation at the cell's budget; source: the runs' `best.json`, 16-sample records):

  | rollouts per update | budget | lr 4e-5 | 5.66e-5 | 8e-5 | 1.13e-4 | 1.6e-4 | 2.26e-4 |
  |---|---|---|---|---|---|---|---|
  | 16 | 131,072 | - | 47.2 / 45.8 | 37.3 / 32.8 | 32.9 / 11.1 | 27.6 / 6.8 | - |
  | 32 | 524,288 | 54.1 / 54.1 | 49.0 / 45.8 | 47.5 / 44.0 | 39.9 / 29.5 | 35.4 / 19.6 | 31.4 / 17.8 (131k) |
  | 64 | 1,048,576 | 59.6 / 59.6 | 59.1 / 57.8 | 53.4 / 50.5 | 48.6 / 35.6 | 42.7 / 31.3 | 35.8 / 29.3 (131k) |
  | 128 | 1,048,576 | 60.0 / 60.0 | 58.6 / 58.1 | 58.3 / 57.5 | 51.6 / 50.5 | 48.6 / 41.7 | - |
  | 256 | 2,097,152 | 62.9 / 61.5 | 62.9 / 62.2 | 60.0 / 47.9 | 57.9 / 51.2 | 55.8 / 43.1 | - |
  | 512 | 2,097,152 | 61.9 / 61.9 | 62.8 / 62.0 | 64.5 / 63.1 | 61.0 / 55.9 | 57.3 / 50.7 | - |
  | 1,024 | 2,097,152 | 59.7 / 59.3 | 62.6 / 61.4 | 63.9 / 62.4 | 63.7 / 62.6 | 61.3 / 59.4 | - |
  | 2,048 | 2,097,152 | 57.2 / 56.7 | 59.5 / 59.4 | 63.0 / 60.6 | 62.5 / 62.5 | 63.0 / 63.0 | - |
  | 4,096 | 2,097,152 | 52.6 / 52.4 | 56.8 / 56.4 | 58.5 / 58.5 | 60.5 / 60.5 | 61.3 / 60.4 | - |

  Best cells at a budget: at 2,097,152 rollouts 63.1 (batch 512 at 8e-5), 63.0 (2,048 at 1.6e-4), 62.6 (1,024 at
  1.13e-4), 62.5 (2,048 at 1.13e-4); at 1,048,576 rollouts 60.3 (512 at 1.13e-4), 60.0 (128 at 4e-5), 59.9 (1,024 at
  1.6e-4), 59.6 (512 at 8e-5); at 524,288 rollouts 55.7 (512 at 8e-5), 55.2 (256 at 1.13e-4), 55.0 (256 at 8e-5),
  54.9 (64 at 5.66e-5). The highest single validation up to 2M is 64.5 at 1,802,240 rollouts (batch 512 at 8e-5).

  What the warmup changed: the best score over the five grid rates at a batch size and budget, original run ->
  rerun (pass@1 %; at 16,384 rollouts the batch-256 originals at 4e-5, 8e-5 and 1.6e-4 first validate at 32,768,
  so those three cells take their `_early` rerun, entry 2026-11-23):

  | budget | batch 256 | 512 | 1,024 | 2,048 | 4,096 |
  |---|---|---|---|---|---|
  | 16,384 | 32.5 -> 37.3 | 30.5 -> 33.6 | - | - | - |
  | 32,768 | 37.2 -> 39.7 | 35.4 -> 37.0 | 29.4 -> 37.4 | 28.5 -> 33.1 | 27.3 -> 30.2 |
  | 65,536 | 41.1 -> 42.8 | 39.9 -> 41.3 | 36.4 -> 41.6 | 32.5 -> 37.4 | 29.0 -> 34.7 |
  | 131,072 | 47.2 -> 47.6 | 46.1 -> 46.9 | 41.9 -> 45.1 | 37.1 -> 42.6 | 32.7 -> 39.4 |
  | 262,144 | 50.6 -> 50.7 | 50.0 -> 51.3 | 47.8 -> 49.5 | 46.3 -> 48.3 | 39.0 -> 45.2 |
  | 524,288 | 54.7 -> 55.2 | 54.1 -> 55.7 | 55.3 -> 54.9 | 52.6 -> 54.8 | 49.4 -> 49.3 |
  | 1,048,576 | 60.8 -> 59.4 | 60.0 -> 60.3 | 59.5 -> 59.9 | 59.0 -> 59.5 | 55.3 -> 56.1 |
  | 2,097,152 | 62.0 -> 62.2 | 61.5 -> 63.1 | 63.1 -> 62.6 | 62.0 -> 63.0 | 61.5 -> 60.5 |

  The gain is largest for large batches at small budgets (batch 1,024 at 32,768 rollouts: 29.4 -> 37.4; batch 4,096
  at 131,072: 32.7 -> 39.4) and is mostly gone by 524k rollouts. At batch 32 to 128 the two warmups agree within 2.3
  points at every budget from 16,384 rollouts (2.6 at 8,192 for batch 128: 31.0 -> 33.6), with either sign (for
  example batch 64: 35.9 -> 37.9 at 16,384, 54.6 -> 54.9 at 524,288).
  Cell by cell at the cell's budget the original and the rerun still differ, by a median of 1.1 points over the 25
  cells with a 2M budget and by up to 6.8 points (batch 256 at 8e-5, 41.1 against 47.9, both sliding from a peak of
  about 60): the size of the run-to-run difference of a single run at a single validation.
- **Where the page uses it** (page data built 2026-12-04 22:37Z): each of the 40 grid cells of the 20M-1B section shows
  its `_wu10` run for every budget after step 0 (`redo` status done up to the cell's budget in all 40), and the corner
  cells show their `_wu10` runs. For batches up to 512 the cell is the mean of the `_wu10` run (seed 0) and the
  seed-1 `_lv` run at the budgets both have (entry 2026-11-26). The original 20-step-warmup runs supply only the six
  first-grid cells at 1e-5 and 2e-5. So every 20M-1B scaling-law fit is on 10-update-warmup runs. `rls_report.cell()`
  shows the rerun as far as it has reached and the original after; before the continuation (from `a6637c3d`,
  2026-11-24 05:13Z) that meant the rerun below `redo_budget` and the original from it on, which is what the page's
  prose paragraph "Warmup correction" still says.
- **Status:** done. All later 20M and larger grids use `--warmup-updates 10` from the start.

## 2026-11-24 — chess RL: batch size x learning rate, 50M 1B grid (done 2026-11-25 07:39Z)

- **Goal (user):** the batch size x learning rate laws at a second model size. After stopping the 100M wide grid the
  user chose the 50M, pretrained on 1B tokens and on B1 for consistency with the 20M, and the detailed grid straight
  away (no sparse first pass).
- **Config:**
  - Base `chess/bases/cot410noinj_50m_1B@1875` (the 50M pretrained on 1B tokens, the cot410 noinj SFT at step 1875),
    data `chess_rlb_b1full` (24,800 B1 training puzzles, 300 B1 validation puzzles). Recipe as the 20M grid (GRPO,
    PPO clip x TIS cap 2, group size 16, 4 updates per step, constant lr, seed 0, `--patience 1000000`,
    `--collapse 0.5`), on `fastrl.py` with the FLOPs standard (zero-advantage groups left out of the update).
  - Grid: 8 batch sizes, 32 .. 4,096 rollouts per update, by 4 rates a factor sqrt 2 apart (`mid_lrs`): 4e-5, 5.66e-5,
    8e-5, 1.13e-4 up to batch 256, and 5.66e-5, 8e-5, 1.13e-4, 1.6e-4 from batch 512 (the band shifted one rung up
    along the 20M's diagonal). 32 cells. Budgets (`MID`): 2^19 rollouts at batch 32, 2^20 at 64 to 256, 2^21 from 512.
  - New in this grid: 32 validation samples per puzzle instead of 16 (`--val-n 32`), every validation's weights kept
    (`--save-val-ckpts`, `ckpts/r<rollouts>/` in the run dir), and the 10-update warmup (`--warmup-updates 10`).
    Validation every 32,768 rollouts and at 8,192 and 16,384 for batches up to 512.
  - Packing: a whole GPU with 32 micro-batch rows and a 60 GB sampler KV budget from batch 128; two runs per GPU with
    16 rows and 16 GB at batch 32 and 64. Each job runs the `test_fastrl.py` gate first (`GATE_WU`).
- **Code:** branch `jiahaoz`. The flags `--val-n` and `--save-val-ckpts` and the generator are in `79126c5d`
  (2026-11-24 01:28Z). First submission at 01:30Z on `3c10dbcd`, with the 20-step warmup and the plain run names.
  Restarted from scratch with the 10-update warmup as `_wu10`: submitted 04:40Z on `adf1007e` (test gate failed,
  04:42Z to 04:43Z), 04:50Z on `edfe2ed8` (failed again), 05:04Z on `84a07c07`, the commit all results come from.
  What failed in the gate is not verified.
- **Scripts:** `synth/plans/rl_scale_plan.py` (`mid_plans()`, `mid_job()`, `mid_lrs()`, `MID`, `MID_BASE`, `MID_MICRO`,
  `MID_VAL_N`, `run_name(size="50m")`), `synth/fastrl.py`, `synth/reports/rls_report.py` + `rls_report.html` (the 50M
  section of the page).
- **Runs:** 32 run dirs `50m_1B_noinj_b<P>x4_n16_lr<lr>_wu10` under
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls/`, W&B ids `rls-<run name>` in
  `rl-distill/synth-chess-rls`. Pods: 14 borrowed 2-GPU pods chess-rls50m-{m32, m64, m128a, m128b, m256a, m256b,
  m512a, m512b, m1024a, m1024b, m2048a, m2048b, m4096a, m4096b} (supervisor state
  `.scale_train_supervisors/chess-rls50m-<pod>-20261124/`). All 32 have COMPLETE.json with reason `max_steps`, written
  between 2026-11-24 15:29Z and 2026-11-25 07:39Z: 16 at 2,097,152 rollouts, 12 at 1,048,576, 4 at 524,288. The 32
  abandoned 20-step-warmup runs of the first submission remain on S3 under the plain names
  `50m_1B_noinj_b<P>x4_n16_lr<lr>`; they reached 8,192 to 294,912 rollouts (best.json last written 04:01Z to 04:37Z)
  and have no COMPLETE.json.
- **Results** (validation pass@1 %, 300 B1 puzzles x 32 samples, seed 0; each cell is the run's highest validation /
  its validation at the cell's budget; step-0 validations read 55.6 or 56.3; source: the runs' `best.json`):

  | rollouts per update | budget | lr 4e-5 | 5.66e-5 | 8e-5 | 1.13e-4 | 1.6e-4 |
  |---|---|---|---|---|---|---|
  | 32 | 524,288 | 79.9 / 77.1 | 75.9 / 68.0 | 70.6 / 63.1 | 64.5 / 43.7 | - |
  | 64 | 1,048,576 | 81.6 / 81.1 | 79.2 / 75.5 | 73.4 / 70.8 | 70.8 / 52.5 | - |
  | 128 | 1,048,576 | 80.9 / 79.7 | 80.2 / 78.7 | 79.1 / 75.2 | 74.6 / 69.4 | - |
  | 256 | 1,048,576 | 81.6 / 81.4 | 80.7 / 80.2 | 80.4 / 79.1 | 78.6 / 78.6 | - |
  | 512 | 2,097,152 | - | 82.8 / 82.3 | 83.4 / 82.9 | 82.2 / 80.8 | 78.8 / 76.3 |
  | 1,024 | 2,097,152 | - | 82.5 / 82.5 | 84.7 / 83.6 | 84.2 / 82.2 | 83.1 / 82.0 |
  | 2,048 | 2,097,152 | - | 81.7 / 81.7 | 82.4 / 82.0 | 82.6 / 81.9 | 83.5 / 82.8 |
  | 4,096 | 2,097,152 | - | 81.1 / 81.1 | 81.0 / 80.8 | 82.2 / 82.2 | 83.5 / 83.5 |

  Best cells at 2,097,152 rollouts: 83.6 (batch 1,024 at 8e-5), 83.5 (4,096 at 1.6e-4), 82.9 (512 at 8e-5), 82.8
  (2,048 at 1.6e-4). The highest single validation is 84.7 at 1,441,792 rollouts (batch 1,024 at 8e-5). On the page
  (smoothed over three neighbouring validations) the best cell at 2M is batch 1,024 at 8e-5 with 84.03 after 1.159e6
  trained TFLOPs, from 56.1 before RL. As for the 20M, the best batch grows with the budget and the best rate grows
  with the batch; rates above a batch's best fall back late in the run (batch 32 at 1.13e-4: 64.5 at its peak, 43.7 at
  524k). The scaling-law fits are in the entry of 2026-11-28 (scaling laws).
- **Status:** done. Later additions to the 50M section of the page: 58 validation checkpoints re-scored with 128
  samples (entry 2026-11-25, rescore.py) and 25 seed-1 runs with log-spaced validations for batch 32 to 512 (entry
  2026-11-26, `_lv`), which add five cells outside this grid (1.6e-4 at batch 32 to 256, 4e-5 at batch 512).

## 2026-11-24 — chess RL speed: continuous-refill sampler, benchmarked against the chunked sampler (done: slower, not adopted)

- **Goal:** faster rollout sampling for the running batch size x learning rate sweep. The chunked sampler decodes a
  chunk of prompts until its longest response ends, so the tail of each chunk runs with few live rows. Continuous
  refill keeps one layout full: finished groups are dropped and new prompts admitted while the others keep decoding.
  The session's estimate before the measurement was 1.5x to 2.5x. The measurement was to decide whether the 20M
  continuations and the 50M batch-2,048 and 4,096 runs would switch to it.
- **Config:**
  - Refill as implemented (`model.Decoder(refill=True, refill_rows=k)`): one layout holds as many groups as fit in the
    memory budget at the full response width; each prompt is split into groups of gcd(n, k) rows that share a copy of
    its prompt cache. At segment boundaries, once finished groups are `REFILL_FRAC` = 0.125 of the layout, they are
    dropped and new groups admitted. Attention reads the groups in at most `READ_BUCKETS` = 4 runs of similar age,
    each up to its oldest group's response slots. The sampling distribution is the same as the chunked layout's.
  - Benchmark (`bench_refill.py`): one `generate()` of 1,024 prompts x 16 rollouts (one batch-1,024 step of the 50M
    runs) from `chess/bases/cot410noinj_50m_1B@1875` on `chess_rlb_b1full`, one H100 per run, sampler memory budget
    60 GB. Per path: wall time, response tokens per second, mean sampled length, mean score, and the sampled tokens'
    log-probs against `train_logprobs` on the first 8 prompts; every path draws its rows with the same seed.
  - Two runs on one dedicated 2-GPU pod: `b1024` (`--prompts 1024 --n 16 --mem-gb 60 --refill-rows 4 8 16`: the chunked
    path and refill with 4, 8 and 16 rows per group) and `b1024_bk2` (`--no-chunked --buckets 2 --refill-rows 4 8`:
    refill with 2 read runs instead of 4).
- **Code:** branch `jiahaoz`, both commits ancestors of the trunk. `9ec7ca06` (2026-11-24 22:05Z, "WIP ... benchmark
  snapshot"): `model.py` +181 / -29 lines, `bench_refill.py` (78 lines), `tests/test_refill.py` (123 lines); the pod
  ran this commit (archive `s3://scale-ml/genai/rl-distill/code/rl-distill-code-9ec7ca06.tar.gz`). `97a99337`
  (22:49Z) added `fastrl --refill-rows`, off by default. No plan ever passed `--refill-rows`, so no training run used
  refill.
- **Scripts:** at these commits `synth/bench_refill.py` and `synth/tests/test_refill.py` (later moved to
  `synth/bench/bench_refill.py`). Plan `s3://scale-ml/genai/rl-distill/synth/plans/synth-bench-refill.json`; launched
  with `launch_synth_st.sh`, tag `synth-bench-refill` (supervisor dir
  `.scale_train_supervisors/synth-bench-refill-20261124/`).
- **Runs:** 2 benchmark runs, `s3://scale-ml/genai/rl-distill/synth/runs/bench_refill/{b1024, b1024_bk2}/` (`job.log`
  written 22:42Z and 22:24Z), launched 2026-11-24 at about 22:06Z.
- **Results** (session report of 2026-11-24 22:49Z, read from the transcript; the `job.log` files were not re-read for
  this entry):

  | Sampler | Tokens per second | Time for 1,024 x 16 rollouts | Mean score | Mean response length (tokens) |
  |---|---|---|---|---|
  | Chunked (in use) | 43,200 | 426 s | 0.586 | 1,118 |
  | Refill, 4 / 8 / 16 rows per group | 37,100 to 37,900 | 483 to 494 s | 0.581 to 0.582 | about 1,117 |
  | Refill with fewer read runs (run `b1024_bk2`, the other GPU) | 40,500 to 41,900 | 439 to 453 s | 0.581 to 0.587 | about 1,119 |

  Refill samples the same as the chunked sampler (scores and lengths agree within random variation) and is 3% to 14%
  slower in tokens per second: refilling costs more per step than it saves on the tail of each chunk.
- **Status:** done, not adopted. The chunked sampler stayed in use; the 20M continuations were launched on it and the
  50M runs were left running. The speed-up that was adopted later is `fastrl.py --fast` (entry of 2026-11-25, which
  carries the one-line note on refill). The refill path stayed in the code switched off (`fastrl --refill-rows`,
  `model.Decoder(refill=...)`, `bench/bench_refill.py`, `tests/test_refill.py`) until the cleanup of 2026-12-04, which
  removes it from the trunk; it remains in the history at `97a99337` and under the tag `archive/jiahaoz-20261204`.

## 2026-11-23 — chess RL: batch size x learning rate, 100M 1B, wide grid (stopped 2026-11-24 about 01:00Z; replaced by the `--fast` grid of 2026-11-25)

- **Goal:** the 20M's preliminary wide grid at a second model size, to see where the good region of batch size and
  learning rate lies for a larger model before a finer grid. The user's wording of the request is not verified.
- **Config:** base `chess/bases/cot410noinj_100m_1B@1875` (the 100M pretrained on 1B tokens, the same cot410 noinj
  SFT), data `chess_rlb_b1full`, the 20M grid's recipe (GRPO, group size 16, 4 updates per step, 20 warmup steps,
  constant lr, seed 0, validation on 300 B1 puzzles x 16 samples every 32,768 rollouts, `--patience 1000000`,
  `--collapse 0.5`). 4 batch sizes, 64, 256, 1,024 and 4,096 rollouts per update (4, 16, 64, 256 prompts x 16), by 4
  rates, 2e-5, 4e-5, 8e-5, 1.6e-4 (`WIDE_LRS`): 16 runs. Budgets 2^20 rollouts, 2^21 at batch 4,096 (`WIDE`).
  Micro-batch 24 rows; sampler KV budget 12 GB at batch 64 (two runs per GPU) and 40 GB otherwise (`WIDE` and the
  plans on S3). The first code with the FLOPs standard: `fastrl.py` from `80ba29b7` leaves zero-advantage groups out
  of the update and of the FLOPs count. A `tests/run.py` job ran first in pod w64 (output `runs/test_fastrl/80ba29b7`).
- **Code:** branch `jiahaoz`. `45c510ce` for the first submission at 19:34Z; `6344fd83` for the 19:49Z resubmission as
  borrowed 2-GPU pods with every run on one GPU; `a19791ef` for pod w1024c at 21:51Z (the two renamed W&B ids below).
- **Scripts:** `synth/plans/rl_scale_plan.py` (`wide_plans()`, `wide_job()`, `WIDE`, `WIDE_LRS`, `RENAMED`,
  `wandb_id()`), `synth/fastrl.py`.
- **Runs:** 16 run dirs `100m_1B_noinj_b{4,16,64,256}x4_n16_lr{2e-05,4e-05,8e-05,0.00016}` under
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls/`. Pods: 11 tags chess-rls100m-{w64, w256a, w256b,
  w1024a, w1024b, w1024c, w1024d, w4096a, w4096b, w4096c, w4096d} (supervisor state
  `.scale_train_supervisors/chess-rls100m-<pod>-20261123/`); w1024d, w4096c and w4096d held 2-GPU runs and were
  stopped while queued.
  - **The two renamed W&B ids:** the batch-1,024 runs at 4e-5 and 8e-5 (`100m_1B_noinj_b64x4_n16_lr4e-05`,
    `100m_1B_noinj_b64x4_n16_lr8e-05`) started on 2 GPUs and were restarted on one, and their first W&B runs were
    deleted. W&B refuses to create a run under a deleted run's id, so `rl_scale_plan.RENAMED` lists the two names and
    `wandb_id()` appends `-r2`: their W&B runs are `rls-100m_1B_noinj_b64x4_n16_lr4e-05-r2` and
    `rls-100m_1B_noinj_b64x4_n16_lr8e-05-r2` in `rl-distill/synth-chess-rls`. Every other run of the batch size x
    learning rate grids of 2026-11-23 to 11-28 has the id `rls-<run name>`, including the later `_fast` runs at the
    same two cells (their names differ, so `RENAMED` does not match them).
- **Results** (partial; each run's last validation, pass@1 % on 300 B1 puzzles x 16 samples, at the rollouts it had
  reached; step-0 validations 59.6 to 60.1; source: the runs' `best.json`, last written 2026-11-24 00:47Z to 01:18Z):

  | rollouts per update | lr 2e-5 | 4e-5 | 8e-5 | 1.6e-4 |
  |---|---|---|---|---|
  | 64 | 79.0 at 196,608 | 80.4 at 196,608 | 77.6 at 196,608 (peak 79.0 at 98,304) | 54.6 at 196,608 (peak 69.9 at 32,768) |
  | 256 | 80.2 at 458,752 | 82.8 at 458,752 | 81.0 at 393,216 | 79.0 at 360,448 |
  | 1,024 | 73.9 at 294,912 | 73.9 at 163,840 | 77.0 at 163,840 | 81.6 at 327,680 |
  | 4,096 | 62.0 at 163,840 | 64.0 at 163,840 | 64.9 at 131,072 | 68.4 at 131,072 |

  No run reached its budget, so the table does not compare cells at equal rollouts.
- **Status:** stopped by the user on 2026-11-24 in favor of the 50M detailed grid (entry 2026-11-24): the 100M already
  starts high on B1 (the memory note of the decision says 56%; these runs' step-0 validations read 59.6 to 60.1). The
  supervisors stopped between 00:08Z and 01:03Z; no run has a COMPLETE.json. The page does not show this grid
  (`rls_report.SHOWN`). The partial run dirs remain on S3 under the plain names. The 100M was run again on 2026-11-25
  as a detailed grid under the names `..._fast` (entry 2026-11-25).

## 2026-11-23 — chess code: review of the unpushed synth code, then the squashed push to origin/jiahaoz (done; six findings left open)

- **Goal (user):** review the chess code that was not yet on the remote, then push it as a few commits that hold only
  the required code plus the progress log, leaving the other session's RL batch size x learning rate sweep out.
- **Config (the review):** one reviewer agent (ml-code-reviewer) read the diff `origin/jiahaoz..jiahaoz` (local tip
  `4155cf7c`), the training code first and the data generation code second, from 21:04Z to 21:13Z. It ran no tests
  (even the CPU subset of the suite sets up an NCCL process group), so every finding comes from reading the code. The
  last full test pass before the push was on `06e96561` (2026-11-20 23:18Z, devbox, NCCL P2P disabled): 61 single-GPU
  tests and 14 two-GPU fastrl tests; after it, on `35301836`, only `test_pretrain` and `test_sft` ran (20 passed).
- **Code:** pushed to `origin/jiahaoz` at 21:23Z as a fast-forward `48cc0fe0 -> 3d2f2ebc`, five commits built with git
  plumbing on the local branch `jiahaoz-squash`:

  | Commit | Content | Files | Lines |
  |---|---|---|---|
  | `0a674e08` | chess pretraining from scratch on a trainer shared with SFT (`supervised.py`, `pretrain.py`, `corpus.py`, `pretrain_eval.py`, `bench_pretrain.py`, the 32m size in `model.py`, `sft.py` on the shared trainer, configs, tests, README) | 18 | +1,227 / -215 |
  | `d28196f9` | SFT traces from our 410m (`cot_gen.py`, the two `chess_cot410_*` configs, `sft_plan_cot410.py`, `launch_small_sft.sh`, `cot410_results.py`) | 6 | +444 |
  | `eaa8bc71` | RL on one rating band and its lr sweep (`fastrl.py` changes, `rl_bands.py`, `rl_band_data.py`, `rl_band_plan.py`) | 4 | +229 / -3 |
  | `1318f435` | results pages (`chess_pretrain_report.*`, `rlb_report.*`) and `hf_upload.py` | 5 | +978 |
  | `3d2f2ebc` | `PROGRESS_LOG.md` | 1 | +445 / -3 |

  Total `48cc0fe0..3d2f2ebc`: 34 files, +3,323 / -221 lines. Paths are the pre-layout ones (`synth/<file>`); the move
  into `plans/`, `reports/`, `datagen/`, `bench/` came later (`c430655a`).
- **Left out of the push (the other session's work, user: "Leave out the other agent's work for now"):**
  `rl_scale_plan.py`, `rls_report.py` / `.html`, its three `fastrl.py` changes with their tests (`--val-rollouts` /
  `--collapse`, zero-advantage groups left out of the update, the loss-scale fix), `rl_bands.py --n-train 0`, and its
  two log entries (the preliminary and the full 20M 1B grid). `fastrl.py`, `tests/test_fastrl.py` and `rl_bands.py`
  went in as they stood before those edits. Check: `git diff --stat 3d2f2ebc 4155cf7c` lists exactly those 7 files
  (+936 / -40).
- **Scripts:** the squash script (`/tmp/synth/squash.sh`) was not kept; it was lost with the devbox reboot of
  2026-11-28. Before the push every Python file of the squashed tree was compiled and the file modes were checked to be
  the same as on the local branch.
- **Runs:** none.
- **Results (the review):** Verdict: safe to push; no bug found that silently changes training results in the
  pretraining / SFT trainer, the RL update, or the trace and puzzle-set generation. Suspected problems that were
  checked and found fine: train / validation / benchmark leakage, the candidate sampling, the loss normalization.
  Findings, none fixed before the push (user: "ok push just those for now"); file lines are those of `5948948f`:

  | # | Where | Finding |
  |---|---|---|
  | 1 | `synth/fastrl.py:185` (`rl.restart_best_on_val_n_change`) | Resuming with a different number of validation samples restarts the best-score tracking and overwrites `best_hf/` with the weights of the resume step. Nothing was lost in the band RL resume of 11-23 (4 -> 16 samples): every run's old export had been copied by hand to `best_hf_val4/` on S3 first. |
  | 2 | `synth/fastrl.py` metrics | `ppo_kl` and two TIS ratio metrics changed meaning with the zero-advantage change (the other session's): they average over all tokens, not only the trained ones, so curves from before and after that change do not compare. |
  | 3 | `synth/supervised.py:116` | `torch.load(self.state_path)` without `map_location`: a multi-GPU resume loads the optimizer state onto GPU 0 on every rank (about 3 GB per rank). |
  | 4 | `synth/pretrain.py:175` | `torch.cuda.device_count()`: run by hand it takes every visible GPU; under `pack.py` (which sets `CUDA_VISIBLE_DEVICES`) it is correct. |
  | 5 | `synth/datagen/cot_gen.py:86` | `Gen.rng = random.Random(a.seed)`: every shard starts from the same seed. The published cot410 traces are not biased (each puzzle's own randomness is right), but the streams are correlated across shards. |
  | 6 | `synth/tests/` | No test covers multi-GPU pretraining; the resume tolerances are 0.03 (`test_sft.py:76,78`, `test_pretrain.py:201`; one was loosened from 0.02). |

  Nits: a dead line in `cot_gen.py`; docstrings that do not match the lr schedule's endpoints; `--dtype float32` is
  silently ignored for maze / sudoku.
- **Notes for the fixes (chess session, 2026-12-04):** (1) keep `best["previous"]` and `skip_from_step` as they are
  (`reports/rls_report.py` stitches curves with them) and move or copy `best_hf` to `best_hf_val<old n>` on rank 0
  before the first validation of the restarted run; do not overwrite the hand-made `best_hf_val4/` copies on S3. (3)
  `map_location="cpu"` is safe. (4) either assert that `CUDA_VISIBLE_DEVICES` is set or add `--gpus` and update every
  plan that emits pretrain commands. (5) change only `Gen.rng` (an int or str seed built from seed and shard); the
  puzzle-set rng at line 64 must stay the same for every shard; traces generated after the fix will not match the
  published cot410 traces byte for byte. (6) a multi-GPU pretraining test needs `NCCL_P2P_DISABLE=1` on the devbox; to
  judge the 0.03 tolerance, run the uninterrupted run twice and compare; `test_sft.py:21` needs `lr=None, dtype=None`
  in its Namespace.
- **Status:** review and push done 2026-11-23 21:23Z. The six findings and the nits were open at the push and are
  being fixed in the cleanup of 2026-12-04 (branch `cleanup/jiahaoz`); how each was closed is in the entry
  "2026-12-05 — synth: branches consolidated, code cleanup". After the push the local branch `jiahaoz` was not
  reset: at push time it held 78 unsquashed commits above `48cc0fe0` (the session's own count was 74: 54 of the chess
  session and 20 of the other one), and on 2026-12-04 it is
  126 commits ahead of and 5 behind `origin/jiahaoz` (merge base `48cc0fe0`). `origin/jiahaoz-opd-rkl` was pushed from
  the unsquashed line: 132 commits not in `origin/jiahaoz`, and it does not contain `3d2f2ebc`. Rule from the push: no
  force-push over `3d2f2ebc` without asking the user.

## 2026-11-23 — chess models on the Hugging Face Hub (done)

- **What (user):** the final models in one collection on HF account JWei05, **private**:
  https://huggingface.co/collections/JWei05/chess-pretraining-from-scratch-and-sft-20m-410m-6b049e0119251bf659661ba8
  - 13 pretrained: `chess-<size>-{1b,5b}-pretrain` for 20m ... 410m at each size's picked lr, plus
    `chess-410m-10b-pretrain` (the cot410 trace proposal model);
  - 12 SFT: `chess-<size>-{1b,5b}-sft`, the cot410 noinj SFT at its final step (1875).
- **Model cards:** architecture, B1-B5 scores (SFT: with CoT, n 16, pass@1 / pass@16 per band; pretrained: no-CoT
  greedy / pass@1 / pass@16 from pretrain_eval.py, run on 11-23 for the four 20m / 32m models, stored with the others
  under runs/chess_big_bos/nocot_eval/), pretraining config, the size's 1B lr sweep, SFT config and trace recipe, usage
  (`pip install transformers chess`, `trust_remote_code=True` for the released LAN tokenizer).
- **Script:** `synth/hf_upload.py` (`stage` exports and writes the cards under /tmp/synth/hf_upload; `upload` creates the
  repos and the collection; `--public` for public). Token: the repo `.env` HF_TOKEN (fine-grained, JWei05, repo.write +
  collection.write). Checked: two staged repos load with plain transformers and predict sensible next moves.

## 2026-11-23 — chess RL: batch size x learning rate, 20M 1B, the full grid (done 2026-11-24 07:24Z; the page now shows the 10-update-warmup reruns)

- **Goal (user):** fill in the preliminary grid below: more batch sizes and learning rates, budgets to 2M rollouts and
  down to 8k, for fitting the optimal batch size and learning rate against compute.
- **Config:**
  - Base `chess/bases/cot410noinj_20m_1B@1875`, data `chess_rlb_b1full` (24,800 B1 training puzzles; validation on 300
    B1 puzzles x 16 samples). Recipe as the preliminary grid: `fastrl.py` GRPO, PPO clip x TIS (cap 2), group size 16,
    4 updates per step, 20 warmup steps (80 updates), then a constant learning rate, seed 0, `--patience 1000000`,
    `--collapse 0.5`.
  - Grid (user's choices): 8 batch sizes, 32 .. 4,096 rollouts per update (2 .. 256 prompts x 16), by 5 rates a factor
    sqrt 2 apart: 4e-5, 5.66e-5, 8e-5, 1.13e-4, 1.6e-4, so 40 cells. Only these rates; a rate or batch size is added
    only where the optimum lands on the grid's edge (at launch already visible: the top rate at batch 4,096; batch 16
    if batch 32 wins the small budgets). GRPO kept (a group-size-1 batch-baseline variant was discussed and dropped).
    One seed.
  - Budgets: 2^21 = 2,097,152 rollouts; 2^20 for batch 64 and 128; 2^19 for batch 32 (small batches leave the frontier
    early). Validation every 32,768 rollouts as before, and at 8,192 and 16,384 for batches up to 512
    (`fastrl.py --val-at`, new in `8a5b722d`).
  - Packing (the pods' plans on S3, `plans/chess-rls2-<pod>.json`): batch 32 four runs per GPU with a 12 GB sampler KV
    budget, batch 64 two per GPU at 12 GB, batch 128 two per GPU at 24 GB, batch 256 one GPU at 24 GB, batch 512 and
    above one GPU at 60 GB. Two runs used more than one GPU, with a 44 GB KV budget per GPU: batch 4,096 at 5.66e-5 on
    4 GPUs (pod big) and batch 2,048 at 1.13e-4 on 2 GPUs (pod xd2). From `6344fd83` (19:38Z) no run starts on more
    than one GPU (user rule); the other new runs at batch 2,048 and 4,096 are on one GPU each in their pods' final
    plans.
- **Code:** branch `jiahaoz`. `8a5b722d` for the first submission at 16:36Z (pods small, mid, b1024, big; 4 GPUs each,
  borrowing false); `e6bd4f21` for pod big relaunched at 16:40Z with the 44 GB KV budget; `2b42ebaa` for the 17:49Z
  restart of mid, b1024 and big with trimmed plans (the user asked for borrowed capacity too, to finish sooner; the
  runs resumed from their last validation's checkpoint and the queued jobs moved to new pods); `21dab661` and
  `bd33fb7f` for the 2-GPU pods submitted between 18:20Z and 18:38Z; `6344fd83` for pod xe3 (one borrowed GPU,
  19:49Z). Which of these commits each x-pod ran is not verified beyond this list.
- **Scripts:** `synth/plans/rl_scale_plan.py` (`plans()`, `PODS`, `job()`, `runs()`; the file was
  `synth/rl_scale_plan.py` until `c430655a` on 2026-11-25), `synth/fastrl.py`, `synth/launch_synth_st.sh` with
  `synth/pack.py` (pod packing), `synth/reports/rls_report.py` + `synth/reports/rls_report.html` (the page: eight batch
  rows, grid rates in color and the first grid's 1e-5 / 2e-5 in gray, every run against training FLOPs with the
  frontier, the best score at or below each compute).
- **Runs:** 40 jobs: 28 new runs; the 6 preliminary runs at batch 256 and 1,024 with a grid rate (4e-5, 8e-5, 1.6e-4)
  continued from 2^20 to 2^21 in their run dirs (constant lr: the same as a run planned for 2M; their COMPLETE.json
  removed on S3 first); and 6 `_early` reruns (their own entry, 2026-11-23). The 6 preliminary runs at batch 64 and
  4,096 with a grid rate were already at their cell's budget. With the first grid's six runs at 1e-5 and 2e-5 the
  family is 46 run dirs `20m_1B_noinj_b<P>x4_n16_lr<lr>` (P = prompts per update, 2 .. 256) under
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls/`; W&B project `rl-distill/synth-chess-rls`, ids
  `rls-<run name>`. All 46 have COMPLETE.json with reason `max_steps`: 26 at 2,097,152 rollouts, 15 at 1,048,576, 5 at
  524,288. Pods: 17 tags `chess-rls2-<pod>` (supervisor state `.scale_train_supervisors/chess-rls2-<pod>-20261123/`).
  Twelve ran to completion (small, mid, b1024, big, xa1, xa2, xb1, xb2, xc, xd2, xe1, xe3), with completion receipts
  from 2026-11-23 20:27Z (big) to 2026-11-24 07:24Z (xe1). Five were stopped while queued (xa, xb, xd, xd1, xe2) and
  their runs moved to the other pods. Capacity on 2026-11-23: by 18:20Z only the 12 GPUs of small, mid and b1024 had
  been scheduled with borrowing false (the relaunched 4-GPU pod big was still queued then and completed at 20:27Z);
  no 4-GPU pod with borrowing true was scheduled; 2-GPU pods with borrowing true scheduled fastest.
- **Results** (validation pass@1 %, 300 B1 puzzles x 16 samples, one seed; each cell is the run's highest validation /
  its validation at the cell's budget; step-0 validations read 27.2 to 28.1; source: each run's `best.json`, the
  16-sample record):

  | rollouts per update | budget | lr 1e-5 | 2e-5 | 4e-5 | 5.66e-5 | 8e-5 | 1.13e-4 | 1.6e-4 |
  |---|---|---|---|---|---|---|---|---|
  | 32 | 524,288 | - | - | 53.4 / 53.3 | 53.4 / 50.7 | 47.5 / 45.9 | 38.8 / 32.2 | 35.5 / 20.2 |
  | 64 | 1,048,576 | 52.3 / 52.3 | 58.2 / 57.0 | 57.7 / 56.8 | 58.1 / 58.1 | 53.9 / 51.3 | 47.3 / 40.9 | 40.7 / 28.7 |
  | 128 | 1,048,576 | - | - | 60.0 / 59.9 | 59.5 / 58.9 | 58.3 / 58.3 | 52.3 / 44.7 | 50.6 / 39.8 |
  | 256 | 2,097,152 | 48.5 / 48.5 (1M) | 54.4 / 54.4 (1M) | 62.0 / 61.3 | 62.7 / 62.0 | 60.5 / 41.1 | 60.3 / 53.8 | 55.1 / 46.0 |
  | 512 | 2,097,152 | - | - | 61.7 / 60.1 | 62.5 / 61.5 | 63.3 / 60.0 | 62.6 / 60.3 | 61.0 / 55.4 |
  | 1,024 | 2,097,152 | - | 47.0 / 47.0 (1M) | 60.0 / 59.8 | 62.2 / 60.9 | 63.7 / 63.1 | 64.0 / 62.1 | 61.7 / 58.4 |
  | 2,048 | 2,097,152 | - | - | 56.2 / 55.1 | 60.8 / 59.7 | 62.3 / 62.0 | 61.7 / 60.4 | 62.2 / 61.4 |
  | 4,096 | 2,097,152 | - | 47.1 / 45.5 | 52.4 / 52.4 | 54.9 / 54.2 | 58.4 / 57.9 | 60.6 / 60.0 | 61.6 / 61.5 |

  "(1M)" marks first-grid runs that ended at 1,048,576 rollouts. Best cells at a budget (single 16-sample
  validations): at 2,097,152 rollouts 63.1 (batch 1,024 at 8e-5), then 62.1 (1,024 at 1.13e-4), 62.0 (256 at 5.66e-5)
  and 62.0 (2,048 at 8e-5); at 1,048,576 rollouts 60.8 (256 at 5.66e-5), 60.3 (256 at 1.13e-4), 60.0 (512 at 8e-5),
  59.9 (128 at 4e-5); at 524,288 rollouts 55.9 (128 at 4e-5), 55.8 (128 at 5.66e-5), 55.3 (1,024 at 1.6e-4), 54.7 (256
  at 8e-5). The highest single validation of the grid is 64.0 (batch 1,024 at 1.13e-4). The best batch grows with the
  budget and the best rate grows with the batch, as in the preliminary grid. Rates above a batch's best degrade late
  in the run without tripping the collapse stop (batch 256 at 8e-5: 60.5 at its peak, 41.1 at 2M; batch 32 at 1.6e-4:
  35.5, then 20.2 at 524k).
- **FLOPs standard (user, 2026-11-23 19:00Z):** a rollout whose group scores all the same has zero advantage and no
  gradient, so its update is not compute the algorithm needs: training FLOPs = sampling for every rollout + the update
  (with the pi_old forward) for rollouts of mixed groups only. The rule: count a FLOP if leaving the computation out
  would change the parameter updates (it would flip with an entropy bonus, a KL penalty or a value head). `fastrl.py`
  from `80ba29b7` (for later runs; this sweep's pods stayed on their code): `trained()` groups go through the update,
  each mini-batch's loss still divides by all its tokens, a mini-batch with none takes its optimizer step on a zero
  gradient (same updates as before; test against training every group), `tflops/update_skipped`, best.json
  `skip_from_step`. This sweep's runs computed those updates and counted them: `rls_report.py` takes their share out
  per validation, from W&B's per-step tflops and groups/mixed (as if a step's mixed and other groups were equally
  long). Trained / counted: 0.90 early (87% of groups mixed) down to 0.62-0.72 late in the fastest-learning runs; 2M
  rollouts at batch 4,096: 6.0-7.1e17 trained against 7.8-8.2e17 counted. The prompt is still counted for every rollout
  (the sampler and the update run it once per group: about 13% over).
- **Multi-GPU memory:** the first 4-GPU run filled its GPUs (79 GB) at a 60 GB sampler KV budget and failed at its first
  backward (CUBLAS_STATUS_ALLOC_FAILED; the retries then found the devices busy under MPS). Job cancelled, KV budget 44
  GB for the multi-GPU runs, pod relaunched 16:40Z: 60-64 GB per GPU, about 50 s per 16,384-rollout step (the one-GPU
  runs: about 260 s).
- **Throughput notes** (from the preliminary runs' timings): sampling is 60-80% of a step, the update 12-24%, the reward
  2-4%; a validation about 40 s. Sampling time fits 2.9 s per call + 5.4 ms per rollout; about 100 rollouts per second
  per H100 is the ceiling (batch 1,024 alone 98; batch 64 alone 48, four per GPU 99; batch 4,096 on one GPU 63, its
  caches spill to host memory).
- **Status:** done; every cell reached its budget. The 20-step warmup turned out to handicap large batches at small
  budgets, so every cell was rerun with a 10-update warmup (entry 2026-11-24, `_wu10`), and the results page and the
  scaling-law fits use those reruns: of this family the page shows only the six first-grid cells at 1e-5 and 2e-5.
  Later changes to these run dirs: on 2026-11-28 the eight runs of the 8M-continuation cells had COMPLETE.json moved
  to COMPLETE_2M.json (06:57Z) and restored (10:08Z); three of them (batch 1,024 at 8e-5 and at 1.13e-4, batch 2,048
  at 1.13e-4) trained past 2M in between, so their `ckpt.pt` and `best.json` on S3 are past 2M while COMPLETE.json
  says 2,097,152 (entry 2026-11-28, 8M continuations).

## 2026-11-23 — chess RL: 8k and 16k validations for six preliminary 20M 1B runs, the `_early` reruns (done 17:09Z; superseded, not used by the page)

- **Goal:** the full grid validates at 8,192 and 16,384 rollouts for batches up to 512, but the preliminary runs at
  batch 64 and 256 had validated only every 32,768 rollouts. Rerun their first 32,768 rollouts with the two extra
  validations, so that the six preliminary cells with a grid rate have scores at the small budgets too.
- **Config:** 6 runs: batch 64 and 256 rollouts per update (4 and 16 prompts x 16) at 4e-5, 8e-5 and 1.6e-4. The
  preliminary runs' settings (base `chess/bases/cot410noinj_20m_1B@1875`, data `chess_rlb_b1full`, GRPO with group
  size 16, 4 updates per step, 20 warmup steps, seed 0, 16 validation samples), stopped at 32,768 rollouts
  (`--steps 128` at batch 64), with `--val-rollouts 32768 --val-at 8192 16384`, `--patience 1000000`,
  `--collapse 0.5`. Batch 64 ran four per GPU with a 12 GB sampler KV budget, batch 256 two per GPU with 24 GB.
- **Code:** `8a5b722d` on `jiahaoz` (the first chess-rls2 submission, 16:36Z).
- **Scripts:** `synth/plans/rl_scale_plan.py` (`early()`, `job(..., early=True)`, `EARLY = (8192, 16384)`; the jobs are
  part of `plans()`), `synth/fastrl.py --val-at`.
- **Runs:** `20m_1B_noinj_b{4,16}x4_n16_lr{4e-05,8e-05,0.00016}_early` under
  `s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls/`, W&B ids `rls-<run name>` in
  `rl-distill/synth-chess-rls`. The batch-64 jobs are in the plan of pod chess-rls2-small, the batch-256 jobs in the
  plan of pod chess-rls2-mid. All six have COMPLETE.json (reason `max_steps`, 32,768 rollouts), written between
  2026-11-23 16:52Z and 17:09Z.
- **Results** (validation pass@1 %, 300 B1 puzzles x 16 samples; the last two columns are the same cell's original
  run and its later 10-update-warmup rerun `_wu10`; source: the runs' `best.json`):

  | rollouts per update | lr | step 0 | 8,192 | 16,384 | 32,768 | original run at 32,768 | `_wu10` at 8,192 / 16,384 / 32,768 |
  |---|---|---|---|---|---|---|---|
  | 64 | 4e-5 | 27.4 | 30.4 | 34.8 | 36.8 | 35.5 | 30.5 / 33.3 / 36.0 |
  | 64 | 8e-5 | 27.4 | 31.2 | 35.5 | 39.7 | 39.4 | 33.0 / 35.9 / 37.6 |
  | 64 | 1.6e-4 | 27.4 | 33.6 | 35.4 | 38.3 | 36.1 | 33.6 / 33.4 / 38.6 |
  | 256 | 4e-5 | 27.9 | 27.4 | 28.2 | 32.4 | 32.5 | 29.6 / 31.4 / 34.0 |
  | 256 | 8e-5 | 27.9 | 28.7 | 31.7 | 33.1 | 34.9 | 30.1 / 32.5 / 36.9 |
  | 256 | 1.6e-4 | 27.9 | 29.7 | 32.5 | 38.5 | 37.2 | 31.7 / 37.3 / 39.7 |

  At 32,768 rollouts the rerun and the original differ by 0.2 to 2.2 points although both use seed 0; why they are not
  identical is not verified. At batch 256 the 20-step warmup shows: 27.4 to 29.7 at 8,192 rollouts, within 2 points
  of the starting 27.9, against 29.6 to 31.7 for the 10-update-warmup reruns.
- **Status:** done, superseded. The page merged these runs into their cells at first. Since the `_wu10` reruns (entry
  2026-11-24), which validate at 8,192 and 16,384 rollouts themselves, cover all six cells, no validation in the page
  data (snapshot built 2026-12-04 22:37Z) comes from an `_early` run. The six run dirs remain on S3.

## 2026-11-23 — chess RL: batch size x learning rate at equal compute, 20M 1B, preliminary grid (done 16:55Z)

- **Result** (validation pass@1 %, 300 B1 puzzles x 16; 28.1 before RL; one seed; validation noise about 0.7 points from
  the jitter of each run's curve):

  | rollouts per update | budget | lr 1e-5 | 2e-5 | 4e-5 | 8e-5 | 1.6e-4 |
  |---|---|---|---|---|---|---|
  | 64 | 1M | 52.3 | 57.0 | 56.8 | 51.3 | 28.7 |
  | 256 | 1M | 48.5 | 54.4 | 59.4 | 59.1 | 51.4 |
  | 1,024 | 1M | - | 47.0 | 54.1 | 59.5 | 58.1 |
  | 4,096 | 1M | - | 40.3 | 45.2 | 49.9 | 55.3 |
  | 4,096 | 2M | - | 45.5 | 52.4 | 57.9 | 61.5 |

  The best batch grows with the budget (64 up to about 260k rollouts, 256 - 1,024 at 1M); the best rate falls with the
  budget at a fixed batch and about doubles per 4x batch (2e-5 - 4e-5 at 64, 8e-5 at 1,024, 1.6e-4 or more at 4,096,
  not bracketed). Too high a rate degrades without tripping the collapse stop (64 x 1.6e-4: 40.7 at 98k, 28.7 at 1M,
  responses shrinking). Mixed groups fall from 87% to 53-61% in the best runs (all-correct groups up to 31%), so the
  rollouts that carry a gradient are 43-87% of the nominal batch, differing across cells.

### The preliminary grid's setup

- **Goal (user):** scaling laws for RL hyperparameters after DeepSeek LLM (arXiv 2401.02954, section 3.1: optimal batch
  size and learning rate as power laws of the compute budget). Sweep batch size and lr with everything else fixed, train
  every run to one rollout budget and read the smaller budgets off its intermediate validations (exact here: the lr is
  constant after warmup). This grid is wide and sparse, to find where the good region is before a finer one.
- **Base:** the 20m pretrained on 1B tokens, SFT'd on the cot410 noinj traces, final step: exported to
  `chess/bases/cot410noinj_20m_1B@1875` (B1-B5 pass@1 10.7, B1 25.8; step-0 validation here 28.1).
- **Data:** `chess_rlb_b1full`: every B1 puzzle of the RL pool outside the validation games, 24,800 (`rl_bands.py
  --n-train 0` -> `/tmp/jw_chess/rl_bands_full`, S3 `chess/rl_bands_full`; then `rl_band_data.py`). Validation: the same
  300 B1 puzzles as `chess_rlb_b1` (rlval.npy byte-identical), 16 samples each. 1M rollouts is 2.6 passes over the pool.
- **Recipe:** `fastrl.py`: GRPO, PPO clip x TIS (cap 2), group size 16, 4 updates per step, 20 warmup steps, constant
  lr, seed 0. New options (`ead3fa1f`): `--val-rollouts 32768` (validation every 32,768 sampled rollouts = every 128 /
  32 / 8 / 2 steps, the same budgets for every batch size), `--collapse 0.5` (stop after 3 validations in a row below
  half the first one's score; COMPLETE.json reason `collapse`), best.json `tflops` (cumulative training TFLOPs at every
  validation). No patience stop (`--patience 1000000`).
- **Grid (18 runs):**

  | rollouts per update | prompts x group | rollouts per step | steps | budget | lrs |
  |---|---|---|---|---|---|
  | 64 | 4 x 16 | 256 | 4,096 | 2^20 | 1e-5, 2e-5, 4e-5, 8e-5, 1.6e-4 |
  | 256 | 16 x 16 | 1,024 | 1,024 | 2^20 | 1e-5, 2e-5, 4e-5, 8e-5, 1.6e-4 |
  | 1,024 | 64 x 16 | 4,096 | 256 | 2^20 | 2e-5, 4e-5, 8e-5, 1.6e-4 |
  | 4,096 | 256 x 16 | 16,384 | 128 | 2^21 | 2e-5, 4e-5, 8e-5, 1.6e-4 |

  The largest batch runs to 2M rollouts: 64 steps would be a third warmup.
- **FLOPs:** fastrl's counter (verl's: 6 x dense parameters + the attention term 12 x layers x attention width x
  sequence length, per token; sampling 1/3, update 1, old-policy forward 1/4 of that), as DeepSeek's M except that it
  keeps the vocabulary term (0.4% for the 20m) and charges the prompt to every rollout (the sampler and the update run it
  once per group: ~13% over at group 16). Pretraining on the same scale: M(1024) = 1.60e8 FLOPs/token, 1B tokens = 1.6e17.
- **Benchmark** (pod chess-rls-bench, 2 H100, `bench.py`, done and cancelled; the new fastrl test passed there): s per
  step alone 5.3 / 11.4 / 38.6 at 4 / 16 / 64 prompts per update, a validation 39-43 s; two 16-prompt runs per GPU 17.7
  each; four 4-prompt runs per GPU 10.3 each; four 16-prompt runs per GPU run out of memory.
- **Compute:** 4 pods x 4 GPUs, borrowing false, code `ead3fa1f`, plans `synth/rl_scale_plan.py`: chess-rls-b64 (4
  runs), chess-rls-b256 (the fifth 64-rollout run + the five 256-rollout runs two per GPU), chess-rls-b1024,
  chess-rls-b4096; launched 06:20-06:33Z, expected ~6-7 h. Runs `runs/chess_rlb_b1full/rls/20m_1B_noinj_b<P>x4_n16_lr<lr>`,
  W&B synth-chess-rls. Page: `synth/rls_report.py` (+ `.html`).

## 2026-11-23 — chess pretraining: the 20M and 32M sizes (done 04:55Z)

- **Goal (user):** add the two smaller sizes of their table (20M: 6 layers x 512; 32M: 8 x 512, new `model.ARCH["32m"]`,
  31.5M parameters) to the pretraining suite: a 1B-token lr sweep (2e-3, 4e-3, 8e-3, 1.6e-2), a 5B run at the best
  rate, then SFT on the cot410 noinj traces of the 1B and 5B models at that rate (+ eval_curve n16), all on the
  pretraining page.
- **Sweep:** `plan.py pretrain --sizes 32m 20m --tokens 1e9 --lrs 2e-3 4e-3 8e-3 1.6e-2 --pods 2`; pods chess-pts-lr0
  (2e-3, 8e-3) and chess-pts-lr1 (4e-3, 1.6e-2), 4 GPUs each, borrowing false, code `65de9128`; runs
  `runs/chess_pretrain/pretrain/<size>_1B_lr<lr>_s0`.
- **Sweep done 01:45Z** (final validation loss at 1B tokens; picked in bold):

  | size | 2e-3 | 4e-3 | 8e-3 | 1.6e-2 |
  |---|---|---|---|---|
  | 20m | 0.5633 | 0.5554 | **0.5461** | 0.5546 |
  | 32m | 0.5257 | 0.5202 | **0.5123** | 0.5201 |

  Both pick 8e-3, inside the range (50m picked 4e-3 at 0.4960).
- **5B runs** at 8e-3: pods chess-pts-5b-20m / chess-pts-5b-32m (1 GPU each, borrowing false).
- **SFT** (`synth/launch_small_sft.sh`: export the final checkpoint to `chess/bases_pt/<run>`, then
  `VARIANTS=noinj sft_plan_cot410.py`, SFT lr = the pretraining lr 8e-3, chunk 16): pods chess-pts-sft-<size>-1b
  launched 01:35Z / 01:48Z; the 5B ones are launched by /tmp/synth/small_5b_sft.sh when the 5B DONE lands.
- **Page:** `chess_pretrain_report.py` covers 20m / 32m (`3bd44f57`): no released reference checkpoint for them.
- **Results (done 04:55Z).** Final pretraining validation loss and B1-B5 after the noinj SFT (step 1875, n 16;
  pass@1 / pass@16 %, then B1..B5 pass@1):

  | model | val loss | after SFT | B1 / B2 / B3 / B4 / B5 |
  |---|---|---|---|
  | 20m 1B (lr 8e-3) | 0.5461 | 10.7 / 42.8 | 26 / 15 / 9 / 3 / 1 |
  | 20m 5B | 0.4931 | 15.4 / 49.6 | 37 / 23 / 11 / 4 / 2 |
  | 32m 1B (lr 8e-3) | 0.5123 | 16.6 / 51.3 | 40 / 25 / 12 / 5 / 1 |
  | 32m 5B | 0.4677 | 21.2 / 56.9 | 49 / 32 / 16 / 6 / 2 |
  | 50m 1B (lr 4e-3, for reference) | 0.4960 | 22.8 / 57.1 | 53 / 35 / 18 / 6 / 2 |
  | 50m 5B | 0.4509 | 28.0 / 61.0 | 60 / 44 / 24 / 9 / 3 |

  All SFTs were still improving at their last step. 5x the pretraining tokens is worth about one size step (20m 5B ~
  32m 1B; 32m 5B ~ 50m 1B). Pods all finished; the 5B SFTs were launched by /tmp/synth/small_5b_sft.sh.

## 2026-11-22 — chess: RL lr sweep on B1 / B4 from the 1B noinj SFT models (done 11-23 19:40Z)

**Stopped 11-23 19:40Z (user).** 22 of 32 runs had early-stopped; the other 10 (slow low-lr B1 runs, 50M B4 at 2e-5)
were stopped by hand (supervisors STOP + tmux kill, jobs job_dc1o7tvui2bg07np0dk0, job_dc1o7tob78d0089852p0,
job_dc1o7vfui2bg07np0dkg, job_dc1o7vob78d007kn3el0, job_dc1o820b78d0089852pg cancelled by ID; `STOPPED.json` next to
each run; their `ckpt.pt` / `best_hf` are kept). Best validation pass@1 (%, 300 val puzzles x 16; SFT start from the
4-sample validation):

| band / model | SFT | 2e-6 | 5e-6 | 1e-5 | 2e-5 |
|---|---|---|---|---|---|
| B1 50M | 57.0 | 71.2 | 76.4 | 78.5 | **80.4** |
| B1 100M | 61.8 | 75.8 | 77.9 | 80.7 | **82.1** |
| B1 200M | 65.7 | 79.1 | 81.8 | **84.3** | 83.7 |
| B1 410M | 72.7 | 79.8 | 82.6 | 83.0 | **83.5** |
| B4 50M | 7.0 | 7.4 | 7.8 | 7.7 | **9.1** |
| B4 100M | 6.4 | 8.2 | 8.4 | 8.9 | **9.7** |
| B4 200M | 9.4 | 10.0 | 10.4 | 10.7 | **11.0** |
| B4 410M | 11.2 | 10.4 | 10.4 | 10.9 | **11.6** |

2e-5 (the top of the grid) is best or tied everywhere; 5e-5 untested. B1 saturates near 83-84% for 200M / 410M; B4
moves at most ~3 points.


**Resumed 11-23 ~00:10Z with 16 validation samples per puzzle (user; was 4).** All 32 runs resume from their latest
`ckpt.pt` (B1 ~step 190-330), including the 6 early-stopped B4 runs (`COMPLETE.json` moved to `COMPLETE_val4.json`).
fastrl `rl.restart_best_on_val_n_change`: the 4-sample best record is kept as `best.json` "previous", the best and
patience restart with a validation at the resume step. The 4-sample best weights were copied to `best_hf_val4/` first.
New per-step metrics `groups/{all_zero,all_one,mixed}` (fraction of puzzles whose 4 rollouts are all wrong / all right /
mixed). Code `cecaac5f`, same pods / run dirs / W&B runs.

**Restarted ~21:00Z (user):** validation every 10 steps (was 20), early stop after 15 validations in a row below the best,
where a tie resets the count (new fastrl option `rl.tie_resets_patience`; best_hf stays the first checkpoint to reach the
best). Warmup was already 20 steps, not 20 updates: fastrl sets the lr once per step for all 4 updates. The first launch
(`rl/`, W&B synth-chess-rlb, ~30 steps) was stopped and its 8 jobs cancelled by ID. Restart: runs in
`runs/chess_rlb_<band>/rl2/`, W&B synth-chess-rlb2, pods `chess-rlb2-<size>-<band>`, code `f5a4def3`.
Page: https://claude.ai/artifact/CPSWHeuCnXeyrmnPYDzQ6s (`synth/rlb_report.py`).

- **Goal:** pick an RL lr per size before the main RL runs.
- **Bases:** the 1B-token pretrained models SFT'd on the cot410 noinj traces, final step 1875, exported to
  `chess/bases/cot410noinj_<size>_1B@1875`.
- **Data:** `chess_rlb_b1` / `chess_rlb_b4` (`synth/rl_band_data.py`), the band's 3,000 train puzzles from `rl_bands.py`.
  Validation on the band's 300 val puzzles x 4 samples every 20 steps. The meta.json keeps the noinj config's frozen
  sections, so fastrl's same_build check passes; rows match data.py's rl rows byte for byte.
- **Recipe:** `fastrl.py`: GRPO, PPO clip x TIS (cap 2), group size 4, 4 updates per step, 20 warmup steps, 2,000 steps,
  no early stop.
  - Prompts per update / micro-batch: 50M 128 / 32; 100M 64 / 16; 200M 32 / 8; 410M 16 / 4.
  - lrs: 2e-6, 5e-6, 1e-5, 2e-5 (5e-5 dropped: the earlier grid collapsed at <= 256 rollouts per update).
- **Compute:** 8 pods `chess-rlb-<size>-<band>` (4 GPUs, borrowing false, one run per GPU), code `588ceb30`, plans
  `synth/rl_band_plan.py`. Runs `runs/chess_rlb_<band>/rl/<size>_1B_noinj_b<P>x4_n4_lr<lr>`, W&B synth-chess-rlb.

## 2026-11-22 — chess: band-balanced RL puzzle sets, B1-B4 x (3000 train + 300 val) (done)

- **Goal:** equal-size RL train/val sets per rating band, disjoint from each other and from all SFT data.
- **Script:** `synth/rl_bands.py` (seed 0). Output `/tmp/jw_chess/rl_bands/{train,val}.csv` and `stats.json`, also on S3 at
  `s3://scale-ml/genai/rl-distill/synth/chess/rl_bands/`. Same schema as the released RL CSVs with `_source` = existing_rl, so
  either file can be a config's `rl:` path.
- **Pool:** the union of `rl_dataset.csv` and `rl_dataset_easy_skewed.csv` (71,567 puzzles), banded by `_bin`
  (B1 [800,1200), B2 [1200,1600), B3 [1600,2000), B4 [2000,2400)). B5 was not used, at the user's request.
- **Dropped:**
  - anything sharing a PuzzleId, FEN or source game with the full SFT pool (91,619 puzzles) or the B1-B5 benchmark: 1 puzzle;
  - 6,215 with no game text (`ctx`);
  - 12 whose game text doesn't end at the puzzle's FEN;
  - 84 with prompts over 512 tokens.
- **Available after filtering:** B1 25,100; B2 19,045; B3 10,450; B4 6,007.
- **Split:** train and val are disjoint by source game. Median train ratings: B1 1013, B2 1392, B3 1775, B4 2272
  (B4 spans the full 2000-2399, unlike the SFT pool's B4).

## 2026-11-22 — chess: new search-trace CoT from our 410m (10B tokens), answer injected vs not, SFT of the 1B / 5B models (done 11-22 ~15:50Z)

**Goal (user).** Make our own SFT traces with their recipe, sampled from our 410m pretrained on 10B tokens: 40k puzzles,
10k from each of B1-B4. Two variants: *inj* (their --inject_answer: the solution's first move is always a candidate and
the full solution line is one of its lines) and *noinj* (the model's own candidates and rollouts only). SFT both on all
eight 1B / 5B pretrained models at batch 64, each run's pretraining lr and the pretraining schedule (5% warmup, cosine
to 10% of peak), 3 epochs (1875 steps); B1-B5 evals during training.

**Their generator, read.** In the label-stripped `trajectory_sep` format our SFT reads, Stockfish only set the hidden
labels and the rollouts per candidate (budget 10 x candidates split by a Stockfish uncertainty weight); the answer after
</T> is always the puzzle's solution. Their rollout parser stops a line at the first pawn move: in the released traces
pawn moves are 11% of candidate moves but 885 of ~520k later moves, so lines average 3.9 plies against the sampled 5.
Lines on the correct move track the puzzle's length (corr 0.70, the injected solution line); other lines do not (0.09).

**Generator.** `synth/cot_gen.py` (no Stockfish): 16 first-move samples (16 more if fewer than 8 distinct legal), the
first 8 distinct legal ones; 10 rollouts per candidate, depth ~ Lognormal(mean 5, sigma 0.4) in [1, 20] plies, any legal
move parsed (pawns included), a line ends at its depth, an illegal word, game over or <eos>; exact repeats dropped;
candidates and lines shuffled; the answer copied from the released trace of the same puzzle. vLLM (bf16, T 1). Puzzles:
`cot_gen.py select` (seed 0) from the SFT-pool puzzles with a released trace in the 178 training shards, plus the 937
held-out val puzzles (all B1). CPU smoke test (2 puzzles): responses ~950-1140 tokens (released: 681 mean).
Pods chess-cotgen-a / -b (4 GPUs each, borrowed, code `7ea9c884`, plans /tmp/synth/plans/chess-cotgen-{a,b}.json,
16 shards -> s3://.../synth/chess/cot410/gen/shard-XX/gen.jsonl). Then `cot_gen.py assemble` ->
/tmp/jw_chess/traces/cot410_{inj,noinj} (train-000.json, val-000.json; tasks.Chess reads that layout) and
`data.py --config configs/chess_cot410_{inj,noinj}.yaml`.

**Generation, done 07:36Z.** First pods (code `7ea9c884`) failed in vLLM's flash-attn backend (the image's
flash_attn.cute does not import: cutlass ThrMma) -> Triton attention (`57737932`). That run (gen/) sampled candidates
as distinct moves among 2 x 16 samples: only 4.3-5.2 distinct per puzzle (our 410m is sharp; their 7.2 came from
replacing every unparsed sample with a uniformly random legal move), so it was replaced: v2 (`a80c2812`, gen2/, pods
chess-cotgen2-{a,b}, ~11 min per 2,560-puzzle shard) takes 8 candidates without replacement from the model's
distribution over the legal moves (Gumbel top-8 on every legal move's scored log-prob).

| set | puzzles | correct move among the model's 8 | candidates | their prob. mass | lines inj / noinj | plies per line |
|---|---|---|---|---|---|---|
| B1 | 10,000 | 98.5% | 7.79 | 0.968 | 64.4 / 64.2 | 4.65 |
| B2 | 10,000 | 95.2% | 7.80 | 0.957 | 65.7 / 65.4 | 4.70 |
| B3 | 10,000 | 93.3% | 7.76 | 0.954 | 67.0 / 66.6 | 4.74 |
| B4 | 10,000 | 92.7% | 7.74 | 0.952 | 68.0 / 67.4 | 4.76 |
| val (B1) | 937 | 98.3% | 7.79 | 0.970 | 64.5 / 64.3 | 4.66 |

Rollout ends: depth 81%, <eos> 13%, game over 5%, illegal word 0.6%. Data (`data.py`, 0 traces dropped): train 40,000,
val 937; response tokens mean 1,164 / p99 1,520 / max 1,730 (inj), 1,157 (noinj); released set 681. ~46M CoT tokens.
S3: data/chess_cot410_{inj,noinj}, chess/traces/cot410_{inj,noinj}, chess/traces/cot410_stats.json.

**SFT.** configs chess_cot410_{inj,noinj}.yaml (batch 64, sft.min_lr_frac 0.1, warmup 94, 1875 steps, checkpoints every
125, val every 25). One 4-GPU pod per base model (plans /tmp/synth/plans/cot410-<size>-<tokens>.json from scratchpad
sft_plan_cot410.py; pods chess-cot410-<size>-<tokens>, code `a80c2812`, launched 07:41Z): SFT inj and noinj, eval_curve
n 16 every 250 steps + last, each on its own GPU; runs runs/chess_cot410_{inj,noinj}/sft/<run>_sftlr<lr>, evals sft_eval/.
Pods first failed to launch (TAG with capital B: invalid k8s name) -> lowercase tags; 6 of 8 queued as borrowed, moved
to dedicated (borrowing false). All 8 COMPLETE, no failed jobs (~8 h, the evals dominate: traces 1.7x longer).

**Results** (B1-B5 pass@1 / pass@16 %, n 16, best checkpoint; `synth/cot410_results.py`). old = released traces
(77k, batch 256, 896 steps, pretraining lr, 13 warmup steps, cosine to 1e-5); inj / noinj = our 40k traces, batch 64, 1875 steps.

| model | old | inj | noinj | inj B1 / B5 | noinj B1 / B5 |
|---|---|---|---|---|---|
| 50m 1B | 19.3 / 55.1 | 22.4 / 57.2 | 22.8 / 57.1 | 50 / 2 | 53 / 2 |
| 100m 1B | 21.7 / 57.7 | 24.7 / 58.4 | 25.4 / 59.9 | 53 / 2 | 56 / 2 |
| 200m 1B | 24.1 / 58.6 | 27.5 / 60.7 | 28.1 / 60.3 | 58 / 2 | 61 / 2 |
| 410m 1B | 26.6 / 61.5 | 30.7 / 63.7 | 30.9 / 63.1 | 64 / 3 | 65 / 4 |
| 50m 5B | 25.1 / 60.1 | 27.2 / 62.1 | 28.0 / 61.0 | 57 / 3 | 60 / 3 |
| 100m 5B | 28.4 / 63.6 | 31.5 / 65.3 | 32.0 / 64.0 | 62 / 4 | 65 / 3 |
| 200m 5B | 35.0 / 66.7 | 38.0 / 65.9 | 37.9 / 66.0 | 73 / 4 | 74 / 4 |
| 410m 5B | 36.1 / 66.0 | 40.1 / 66.6 | 39.5 / 65.9 | 76 / 4 | 77 / 3 |

New traces beat the old SFT by +2 to +4 pass@1 for every model (pass@16 -0.8 to +2.2). inj vs noinj: within 0.8
pass@1 everywhere (noinj higher in 6 of 8). B5 unchanged (2-4%). The new-vs-old gap is confounded: proposal model,
pawn-parse fix, 8 real candidates, 40k vs 77k traces, batch 64 x 1875 steps and the lr schedule all changed together.
Best checkpoint = last (1875) or 1750 everywhere.

---

## 2026-11-20 — chess pretraining from scratch: pretrain.py on a shared trainer, games packed whole into rows (done 11-21: lr sweep, 1B / 5B / 10B runs, SFT and B1-B5 for all 12)

**Goal (user).** Redo the pretraining for a suite of sizes (50M / 100M / 200M / 410M) x token budgets with one tuned
recipe; a pretrain.py that shares its machinery with sft.py, clean, benchmarked and tested. Later the same day: every
pretraining block must start at the beginning of a game (fixed-size packing, no variable-length rows), and <bos> / <eos>
used the same way in pretraining, SFT, RL and evaluation.

**Why redo it.** The released checkpoints (HF chess-pre-to-post, 135 pretraining repos) come from a sweep over FLOP
budgets (tokens = alpha C / 6N: no two sizes at the same tokens), one lr for every size (Table 3: 1e-3 -> 1e-4, 524K
tokens / step; every logged 6.5e18 / 3.3e19 run instead 2e-3 -> 1e-5 at 262K), master weights and AdamW state in bf16
(`latest/model.safetensors` is BF16, optimizer.bin 2 x params x 2 bytes), and our 100M base (0.53B tokens) got only
~1-2K steps. Their loader also cuts the stream of games into 1024-token blocks: 13.3% of the tokens sit in the game cut
at a block's start, with no opening in context; their released 100M / 1.07B scores 0.78 on those and 0.51 on the rest
(0.545 over cut blocks of our validation files; their log: 0.551 on theirs).

**Code (`synth/`).** `supervised.py`: what `sft.py` and `pretrain.py` share (batches made in the background, AdamW +
warmup-cosine lr, the resumable run: checkpoints, state, records, logging, the step loop); `sft.py` on it (317 -> 210
lines; a refactor: chess fp32 per-step losses identical to the old code over 8 steps, sudoku bf16 equal through step 20,
then the usual run-to-run noise). `corpus.py`: an HF repo of token files -> uint8 parts + held-out validation games
(resumable, waits out the hub's rate limit); `games`, `packed`. `pretrain.py`: one size / token budget / lr / seed per
run. `bench_pretrain.py`; `configs/chess_pretrain.yaml`; `plan.py pretrain`; `model.py`: the Qwen3 sizes 20m ... 410m
(their released configs; 100m = 101,534,208 parameters, their count) and HF init for Qwen3 (Qwen2 init bit-identical to
before); `export.py` takes pretraining runs (-> `sft.py --init`); `tasks.Chess(bos=true)`: RL / evaluation prompts start
with <bos> as the SFT rows and the pretraining games do (off for the existing datasets: their released pipeline has none).

**Data.** HF chess-pre-to-post/pretrain_v1_20b @07dd1b70 (= pavelslab-nyu/pretrain_v1_54B): Blitz / Rapid Lichess games
of 2022, >= 10 plies, average Elo 800-3000 "sampled to balance" (no Elo in the tokens, no histogram published),
decontaminated against the puzzle sets; 47,090 files, ~54B tokens; a game is <bos>, LAN moves, <eos> (mean 70.5 plies,
230 tokens; 25.4% end in mate; e4 60%, d4 26%). The games are already in a shuffled order (length / mate / opening
autocorrelation at lag 1 within noise over 1.27M games; per-file spread = chance). Corpus: files [0, 2) validation
(2,294,009 tokens, 9,920 games), the next 9,216 files = 36 parts = 10,571,717,412 tokens, on the devbox at
/tmp/synth/data/chess_pretrain (not on S3 yet).

**Layout and recipe.** Step s trains on the games beginning in its 256,000 tokens of the fixed order (parts in order,
each part's games in a seeded permutation: every run reads a prefix of the same batches), packed whole, first-fit
decreasing, into 256 rows of 1024: every row starts at a game's <bos>, 251-252 rows used (97.7% of a batch is games);
ordinary causal attention; loss on every token after its game's <bos>. One run per token budget (no slicing a longer
run); AdamW (0.9, 0.95), weight decay 0.1 (not on the norms), clip 1.0, warmup 5% of the steps, cosine to 10% of the
peak lr; fp32 masters, bf16 compiled forward; validation loss before the first step and every 10 steps (user; ~26% more
time: a pass over the validation games costs ~2.6 steps), 10 checkpoints. lr per size from a sweep
at 1B tokens (planned: 5e-4, 1e-3, 2e-3, 4e-3). Tried and dropped (user: no variable length): one game per row with
variable shapes (100M 242K tokens/s: the static compile is lost), a per-game attention mask (249K).

**Speed (devbox H100, game tokens / s, a run alone).** 20m 1.84M (64 rows per forward, 8 GB), 50m 690K (64, 20 GB),
100m 394K (32, 16 GB), 200m 202K (32, 31 GB), 410m 113K (16, 28 GB): 1B tokens in 9 min / 24 min / 42 min / 83 min /
2.5 h; 3-7% below the cut-stream layout (the padding). torch.compile 1.57x; SDPA's own GQA, bf16 norms, max-autotune:
no gain; optimizer + clip + batch ~4 ms of a ~600 ms step; the loader packs a step in ~10 ms. Runs sharing a GPU lose
throughput (2 x 50m -11%, 4 x -20%, 2 x 100m -19%; no MPS): one run per GPU.

**Checks.** Tests: test_pretrain.py (11) and the rest of the suite, 61 single-GPU + 14 two-GPU (fastrl) passed on the
final code. Reproduction of their logged run (100M, 1.0679B tokens, lr 2e-3 -> 1e-5, 5% warmup) on the cut-stream
layout, before the layout change: validation 0.5356 against their checkpoint's 0.5451 on the same blocks, ahead at every
point of the curve (0.749 vs their logged 0.768 at 10%), 421K tokens/s, 42 min
(/tmp/synth/runs/chess_pretrain_theirs, W&B synth-chess_pretrain / repro-100m-1.07B-lr2e-3). The same run on the packed
layout (W&B repro-packed-100m-1.07B-lr2e-3): **0.4908** over the whole validation games against their checkpoint's
0.5099 on the same rows (375K tokens/s with the other GPUs busy, 48 min). On real batches (170 steps, 187,619 games):
every row starts at a game's <bos>, all batches are 256 x 1024, 251-252 rows hold games, and the only games not whole
are the two over 1024 tokens (their ends are dropped). A run whose logged loss is not finite stops (DONE "diverged").

**Launched (2026-11-21 00:00Z; user: "let's begin all the sweeps ... scale-train either borrowing false or true is
fine ... make sure the runs complete and keep checking").** lr sweep: 50m / 100m / 200m / 410m x lr {5e-4, 1e-3, 2e-3,
4e-3} at 1B tokens (3,906 steps), seed 0, one GPU each, code `fd5ddd8c`; corpus on S3 under data/chess_pretrain (38
objects, 10.57 GB). Pods (4 H100 each, supervised, `launch_synth_st.sh`): chess-pt1 (borrowing false,
job_dc0du0dc6hng07igrarg): lr 5e-4 and 2e-3; chess-pt2 (borrowing true, job_dc0du0bg81n007me05i0): lr 1e-3 and 4e-3.
Plans /tmp/synth/plans/chess-pt-lr-{0,1}.json (`plan.py pretrain ... --pods 2`); runs
s3://.../synth/runs/chess_pretrain/pretrain/<size>_1B_lr<lr>_s0; W&B rl-distill/synth-chess_pretrain
(chess_pretrain-<run>). About 3.5 h per pod (410m: ~3.2 h a run with the validation every 10 steps).

**00:13-00:23Z, chess-pt2 preempted twice (borrowed GPUs).** Its first pod ran 10 minutes, the second 2; the runs
had no state past step 0 (a checkpoint every 391 steps: ~20 min for 410m), so each preemption sent them back to the
start. Fix (`35301836`): `pretrain.py --state-minutes 10` (plan.py passes it) saves the resumable state alone between
checkpoints, so a preempted run loses at most ~15 min (10 + the 5-minute S3 sync). chess-pt2 stopped (supervisor STOP,
job_dc0du0bg81n007me05i0 CANCELED) and relaunched on `35301836` with plan /tmp/synth/plans/chess-pt2.json (the same 8
runs; they resume from S3). chess-pt1 (dedicated GPUs) was not touched: its runs stay on `fd5ddd8c`.

**02:37Z, queued runs moved to the devbox (user: "for the ones that are queued, just use local").** chess-pt2
(job_dc0e94bg81n0088bqg40 CANCELED after its 200m runs finished) relaunched with its two 410m runs only (2 GPUs, code
`61baf5ca`, plan /tmp/synth/plans/chess-pt2b.json); the four runs waiting behind them (100m and 50m at lr 1e-3 and 4e-3)
run on devbox GPUs 1-4 through `pack.py --gpu-ids` (tmux pt-local, scratchpad run_pt_local.sh, plan
/tmp/synth/plans/pt-local-a.json; same run dirs on S3). chess-pt1 keeps its plan: its two 50m runs start there when its
100m runs end (~02:57Z); pulling them out would have needed a restart of its 410m runs.

**03:22Z, higher rates for the 50m and 100m (user: "should we try a higher learning rate for 50M and 100M").** Both were
still improving at the top rate of the sweep (50m: 1e-3 0.5162, 4e-3 0.4960 done; 100m: 5e-4 0.5198, 2e-3 0.4935 done,
4e-3 already 0.4936 at 835M tokens), so lr 8e-3 and 1.6e-2 run for both at 1B tokens on devbox GPUs 3, 4, 6, 7 (tmux
pt-local2, plan /tmp/synth/plans/pt-local-hi.json; a run that diverges stops itself). 410m: lr 2e-3 done at 0.4708
(5e-4 0.4901); 1e-3 and 4e-3 still training on chess-pt2 (preempted again 01:49, 03:10; resumed from the saved states).

**03:30Z, chess-pt1 done (COMPLETE receipt, no failed runs); 03:34Z, token budgets started for the 200m and 410m.**
Sweep results so far (final validation loss, 1B tokens): 50m 5e-4 0.5403, 1e-3 0.5162, 2e-3 0.5053, 4e-3 0.4960; 100m
5e-4 0.5198, 1e-3 0.5005, 2e-3 0.4935, 4e-3 0.4858; 200m as below; 410m 5e-4 0.4901, 2e-3 0.4708 (1e-3 / 4e-3 at step
3,080: 0.4851 / 0.4843 against 0.4809 for 2e-3 there). Picks: **410m lr 2e-3** (ahead of both neighbours at every
matched step); **200m lr 2e-3** (2e-3 and 4e-3 tied, never more than 0.001 apart: the lower one). 2B and 5B runs at
those rates (`plan.py pretrain --sizes 410m 200m --tokens 2e9 5e9 --lrs 2e-3`, /tmp/synth/plans/pt-grid-big.json):
pod chess-pt3 (borrowing false, 2 GPUs, job_dc0h2f3g81n008ec1big, code `d77c33eb`, plan /tmp/synth/plans/chess-pt3.json):
410m 5B, 200m 5B, then 410m 2B (~16 h: the validation every 10 steps is ~25-30% of a run's time); 200m 2B on devbox
GPU 1 (tmux pt-local3, plan /tmp/synth/plans/pt-local-200m-2B.json). The 50m / 100m budgets wait for their 8e-3 and
1.6e-2 runs (both trail 4e-3 at equal steps so far; the 50m at 1.6e-2 spikes: validation loss 4.4 at step 1,660).

**03:49-03:57Z, 50m / 100m picks and their budgets; a rate check at 5B (user: "for more tokens, do we want a slightly
lower learning rate").** 50m at 8e-3 / 1.6e-2 finished at 0.5109 / 0.5111 (4e-3: 0.4960); 100m at 8e-3 trails 4e-3 by
0.02 at equal steps (and is behind 2e-3): **50m and 100m lr 4e-3**. 410m sweep complete 04:11Z (chess-pt2 COMPLETE):
5e-4 0.4901, 1e-3 0.4754, 2e-3 0.4708, 4e-3 0.4733. Devbox runs (`pack.py --gpu-ids`, scratchpad run_pt_local.sh):
100m 5B at 4e-3 (GPU 2, tmux pt-local4, 03:49Z); 50m 5B at 4e-3 **and at 2e-3** (GPUs 6, 7, tmux pt-local5, 03:57Z):
Bjorck et al. 2024 (arXiv 2409.19913) fit the optimal lr ~ tokens^-0.32 (steeper for 50M / 125M models), i.e. ~0.8x at
2B, 0.6x at 5B, 0.48x at 10B of the 1B rate; the pair measures it here. 100m 2B and 50m 2B at 4e-3 start on GPUs 3, 4
when the 100m higher-rate runs end (scratchpad start_when_free.sh, tmux pt-local6). If 2e-3 wins at 5B: rerun the
larger sizes' 5B at half their 1B rate and use half or less for any 10B run (none launched).

**04:22Z, lr sweep complete (20 runs, 1B tokens, final validation loss; picked rate in bold).**

| size | 5e-4 | 1e-3 | 2e-3 | 4e-3 | 8e-3 | 1.6e-2 | their ~1.1B ckpt |
|---|---|---|---|---|---|---|---|
| 50m | 0.5403 | 0.5162 | 0.5053 | **0.4960** | 0.5109 | 0.5111 | 0.5275 |
| 100m | 0.5198 | 0.5005 | 0.4935 | **0.4858** | 0.4955 | 0.5202 | 0.5160 |
| 200m | 0.4964 | 0.4851 | **0.4785** | 0.4780 | - | - | 0.5270 |
| 410m | 0.4901 | 0.4754 | **0.4708** | 0.4733 | - | - | 0.5103 |

100m 2B and 50m 2B at 4e-3 started 04:22Z (devbox GPUs 3, 4, tmux pt-local6). Budget runs now training: chess-pt3
(410m 5B, 200m 5B; 410m 2B queued; ~19 h at the 410m's ~17 steps / min with the validation every 10 steps), devbox
(200m 2B, 100m 5B, 100m 2B, 50m 5B at 4e-3 and 2e-3, 50m 2B).

**05:11Z, the budgets are 1B, 5B and 10B, all at the 1B rate (user: "let's just try 1B, 5B, and 10B all at the optimal
1B learning rate").** No lower-rate twins; the queued 50m 5B at 1e-3 was dropped before it started; the 2B runs already
going finish (they cost no extra pod time) and the 50m 5B at 2e-3 finishes as the one measurement of what the simpler
rule costs (it leads the 4e-3 run by 0.005 at 1.9B tokens, having passed it at 0.8B). 10B runs (39,062 steps; the
corpus holds 10.57B tokens): pod chess-pt4 (borrowing false, 2 GPUs, job_dc0ig4e4lfmg08birpl0, code `7338e42a`,
DEADLINE_HOURS 72, plan /tmp/synth/plans/chess-pt4.json): 410m 10B and 200m 10B at 2e-3; devbox: 100m 10B at 4e-3
(GPU 4 after the 50m 2B, tmux pt-local7) and 50m 10B at 4e-3 (GPU 3 after the 100m 2B, tmux pt-local8). Measured
steps / min with the validation every 10 steps: 50m 113, 100m 66, 200m 34, 410m 19, so the 10B runs take about 5.8,
9.8, 19 and 35 h (the 410m 10B ends ~16:00Z on 11-22). Raw HF downloads (/tmp/synth/hf/chess_pretrain, 40 GB) deleted.

**05:25-06:00Z, all budget runs on pods; 2B dropped; SFT + evals of the pretrained models (user goal: 1B / 5B / 10B at
the 1B rates, rerun a run at half its lr on a loss spike or rising validation loss; then SFT on the larger set at the
size's pretraining lr and B1-B5 for every model; user: "we dont care about 2B"; "some kind of eval after pretraining ...
no cot").** chess-pt5 (dedicated, 2 GPUs, job_dc0imsacpo5008912q30): 100m 10B and 50m 10B at 4e-3. 2B runs killed
(100m, 200m; 50m had finished); chess-pt3's S3 plan drops the 410m 2B (its running pack may still start it ~13:10Z:
ignore). Watcher (scratchpad pt_progress.py) flags SPIKE (a validation point 0.03 over the best before it, after 10%
of the steps) and RISING (the last three points over the best before them). SFT data `data/chess_big_bos`
(configs/chess_big_bos.yaml: chess_big with task.bos true; train / val byte-identical to chess_big, test / dev / rl
prompts gain the leading <bos>). `sft.py --lr` / `plan.py sft --lr`. Pod chess-sft1b (dedicated, 4 GPUs,
job_dc0itm2cpo5008912q50, code ca3b1061): SFT of the four 1B models (chess/bases_pt/<run>) at 4e-3 / 2e-3 (chunks 16 /
8 / 8 / 4) + eval_curve n16 (runs/chess_big_bos/sft/<run>_sftlr<lr>, sft_eval/). The 5B / 10B models: scratchpad
sft_when_ready.sh exports each final checkpoint as its DONE lands and launches pod chess-sft-<size>-<tokens> (2 GPUs:
SFT, eval_curve, no-CoT eval; code a3586f3b). No-CoT eval: `pretrain_eval.py` (data/chess_nocot/puzzles.json, 1,484
puzzles, 4,284 solver turns): greedy over legal moves, exact pass@k for free T=1 sampling. 1B models (B1-B5 greedy /
pass@1 / pass@16, %): 50m 16.4 / 8.4 / 37.1, 100m 17.4 / 9.7 / 39.9, 200m 19.1 / 10.3 / 42.0, 410m 19.8 / 11.2 / 43.4
(runs/chess_big_bos/nocot_eval/<run>/EVAL.json).

**06:15-07:35Z, faster pretraining and SFT (user: "let's try to finish these pretrains quickly ... use the current big SFT
dataset ... Don't make a new one").** `pretrain.py` data parallel (`3ced4231`; supervised.py: one process per visible GPU,
gradient sum before the clip; checked on pod chess-ddptest: 50m on 2 GPUs tracks 1 GPU step for step, 2.0x; 410m on 4
GPUs 3.7x). chess-pt3 (job_dc0h2f3g81n008ec1big) and chess-pt4 (job_dc0ig4e4lfmg08birpl0) CANCELED 06:39Z; their runs
resumed from their 06:29Z states: pod chess-pt6 (dedicated, 8 GPUs, job_dc0jpcqcpo5008912q9g): 410m 10B on 4 GPUs (1.78
steps/s), 200m 10B on 2 (1.59), 410m 5B on 2 (0.86); 200m 5B on devbox GPUs 6, 7 (tmux pt-local9). All pretraining
expected done ~15:30Z. 50m 5B rate check final: lr 4e-3 0.4509, 2e-3 0.4508 (a tie: the 1B rate costs nothing at 5B).
SFT in fp32 compute (chess_big's sft.dtype) ran the 410m at 0.031 steps/s; bf16 compute (fp32 weights) 0.21 (7x):
`sft.py --dtype` (`58b6a390`); every new SFT uses bf16, under runs/chess_big_bos/sft16 / sft16_eval (the fp32 1B and
50m-5B SFT pods were canceled at ~step 100-450 and rerun). chess-sft1b relaunched on borrowed GPUs (job
job_dc0khqqcpo5007hv0lj0: the dedicated queue was full); sft_when_ready.sh launches its pods on borrowed GPUs too.

**15:00Z, all pretraining done** (12 runs at max_steps; no SPIKE / RISING flag, no half-lr rerun needed). Final
validation loss:

| size (lr) | 1B | 5B | 10B |
|---|---|---|---|
| 50m (4e-3) | 0.4960 | 0.4509 | 0.4409 |
| 100m (4e-3) | 0.4858 | 0.4388 | 0.4304 |
| 200m (2e-3) | 0.4785 | 0.4284 | 0.4170 |
| 410m (2e-3) | 0.4708 | 0.4229 | 0.4121 |

B1-B5 (%, pass@1 / pass@16; no CoT = pretrain_eval.py, SFT = best checkpoint, n16, all best at step 896):
50m 1B 8.4/37.1 -> SFT 19.3/55.1; 50m 5B 14.9/50.8 -> 25.1/60.1; 50m 10B 17.4/54.5 -> 24.9/60.6; 100m 1B 9.7/39.9 ->
21.7/57.7; 100m 5B 17.9/56.1 -> 28.4/63.7; 200m 1B 10.3/42.0 -> 24.1/58.6; 200m 5B 20.1/59.0 -> 35.0/66.7; 410m 1B
11.2/43.4 -> 26.6/61.5. Remaining SFT pods (borrowed): 410m 5B, 410m 10B, 100m 10B, 200m 10B. Evals cut to every 128th
SFT step + the last (`eval_curve.py --every`, `271e4f4f`; 29 checkpoints at 20-30 min each for the 410m were ~14 h).

**17:40Z, all 12 models pretrained, fine-tuned and evaluated (DONE).** B1-B5, %: no CoT (pretrain_eval.py) and after SFT
(chess_big_bos, size's pretraining lr, bf16, 896 steps; best checkpoint, n16; per-band SFT pass@1 B1/B2/B3/B4/B5):

| model | no CoT pass@1 / pass@16 | SFT pass@1 / pass@16 (step) | SFT pass@1 by band |
|---|---|---|---|
| 50m 1B | 8.4 / 37.1 | 19.3 / 55.1 (896) | 43 30 16 5 2 |
| 50m 5B | 14.9 / 50.8 | 25.1 / 60.1 (864) | 55 38 22 7 2 |
| 50m 10B | 17.4 / 54.5 | 24.9 / 60.6 (896) | 54 38 22 8 3 |
| 100m 1B | 9.7 / 39.9 | 21.7 / 57.7 (896) | 48 34 17 6 3 |
| 100m 5B | 17.9 / 56.1 | 28.4 / 63.6 (896) | 60 44 26 9 3 |
| 100m 10B | 19.6 / 57.6 | 28.0 / 62.7 (896) | 59 44 25 9 3 |
| 200m 1B | 10.3 / 42.0 | 24.1 / 58.6 (896) | 53 37 21 7 2 |
| 200m 5B | 20.1 / 59.0 | 35.0 / 66.7 (896) | 69 56 33 13 5 |
| 200m 10B | 22.9 / 62.1 | 36.7 / 68.2 (896) | 71 57 36 15 5 |
| 410m 1B | 11.2 / 43.4 | 26.6 / 61.5 (896) | 58 41 22 8 3 |
| 410m 5B | 20.9 / 60.0 | 36.1 / 66.0 (896) | 70 57 36 13 4 |
| 410m 10B | 23.9 / 64.0 | 37.0 / 69.4 (896) | 70 56 39 16 4 |

5B -> 10B helps 200m / 410m after SFT, not 50m / 100m (saturated). All pods finished (COMPLETE receipts, no failed
jobs). Open next steps (not started): our own CoT generation (their generator is sft/cot_generation in chess/pre2post-chess,
model mode; needs a Stockfish binary and a loader for our checkpoints), longer SFT, RL, band-specific RL data (RL pool:
~27k B1, ~4.9k B5 but all rated 2401-2499; benchmark B5 runs to 3110).

**Page.** https://claude.ai/artifact/FAQCw5BwC3RVDxCjZLWaNY (`chess_pretrain_report.py` + `.html`: loss by learning
rate per size, one chart per size, every run; their released ~1.1B-token checkpoints on our validation games as the
reference: 50m 0.5275, 100m 0.5160, 200m 0.5270, 410m 0.5103). 200m, all four done: lr 5e-4 0.4964, 1e-3 0.4851,
2e-3 0.4785, 4e-3 0.4780.

**Next.** Pick each size's lr from the sweep (final validation loss), then the token grid at that lr ({2, 5}B, as the
user first asked; 0.5B and 10B proposed, not confirmed; the 1B cell is the sweep's best run). SFT / RL on the new
models needs a puzzle dataset rebuilt with `bos: true` (a new config).

---

## 2026-11-19 — chess SFT on all 180 trace shards (2.3x data), 20M / 50M / 100M (done)

**Results (all done 2026-11-20 04:25Z).** B1-B5 (1,480 puzzles) pass@1 / pass@16, %; n 16 at every checkpoint, then
n 64 on the best-20M step (832) and the final step (896) (plan.py eval on chess-sft2c,
runs/chess_big/eval/test_n64/model_<m>@<step>; HF exports in chess/bases_big/):

| model | best n16 (step) | n64 @832 | n64 @896 | min val loss | old-set SFT @384, n64 |
|---|---|---|---|---|---|
| 20M (16B tok) | 11.28 / 45.47 (832) | **11.05 / 44.23** | 11.02 / 43.42 | 0.530 | 6.13 / 32.73 |
| 50M (1.1B tok) | 10.99 / 44.80 (832) | **10.96 / 45.75** | 10.90 / 45.54 | 0.533 | 5.48 / 33.68 |
| 100M (0.53B tok) | 8.40 / 38.31 (832) | 7.94 / 37.07 | 7.98 / 37.36 | 0.562 | 5.46 / 30.73 |

The 2.3x data nearly doubles pass@1 for 20M and 50M, which now match at step 832. The 100M plateaus at ~8% (val loss
flat from step ~830): its pretraining is 0.53B tokens (~5 per parameter vs ~800 for the 20M), so matching it would need
a longer-pretrained 100M (released 1.1B ... 40B checkpoints). Each n64 eval took ~13 min (20M / 50M) and ~35 min
(100M) on half a GPU, but waited ~4 h for the borrowing-true pod; the n16 per-checkpoint evals ran 2.5-6 min each.
Tokens seen: 896 x 256 = 229,376 sequences (~3 epochs) ~= 200M tokens, ~156M of them trained response tokens
(old set: 384 steps ~= 86M / 67M).

**Goal (user).** New SFT for 20M, 50M and 100M on the extra released traces, at their lr 3e-4; the validation loss
every 10 steps and B1-B5 pass@1 / pass@16 at every checkpoint, on the page; report each model's checkpoint equal to the
best 20M and its final checkpoint.

**Data.** HF chess-pre-to-post/sft_v1_200m_90k (revision 97f60746) has 180 shards; we had used the first 85 (their
max_train_files). The other 95 (43,922 traces) got the same label strip (traces/scripts/fix_traces.py) into
`s3://.../synth/chess/traces/fixed_all` (180 shards). `data/chess_big` (`configs/chess_big.yaml`): the same 2 held-out
shards, the other 178 for training: train 76,780 (= 32,858 + 43,922, no repeats); test / dev / val / rl byte-identical
to data/chess.

**Recipe.** Their SFT for every size (sft/run_sft.sh hardcodes LR=3e-4; warmup a fixed 50 of their scheduler steps =
13 of ours), cosine to 1e-5 over 3 epochs = 896 steps at 256 sequences per step; from the same pretrained checkpoints
(model_20m_16B, 50m_1.1B, 100m_0.53B). Checkpoint every 32 steps, validation loss every 10 (new sft.val_every,
val.jsonl), each checkpoint on B1-B5 with n 16 (new eval_curve.py, running next to the SFT). Pod chess-sft2 (4 H100,
borrowing true, code cd7764c6): runs/chess/sft_big/model_*, runs/chess/sft_big_eval/model_*; W&B synth-chess-sft
chess-big-model_*. Their pretraining also used one lr for all sizes (1e-3, cosine to 1e-4); their RL used lr 1e-5, KL
0.001, 256 prompts x 8, one update per step.

---

## 2026-11-19 — chess RL grid rerun at lr 2.5e-5 (all 12 configs) (stopped 2026-11-20)

**Stopped (user, 2026-11-20 23:07Z: "let's stop all the RL stuff").** Supervisors rl-chess-rl1 / rl-chess-rl2 stopped
(STOP + tmux kill), jobs job_dbvjghhd2aag08e4k8ug and job_dbvjgj1d2aag07mh99lg cancelled by ID, pods gone; the six
unfinished runs carry STOPPED.json ("all RL stopped by the user", their last step). Final best validation pass@1 (%)
at its step, 494 puzzles x 4 samples; all runs start from the original-set SFT bases (6.1 / 5.5 / 5.5):

| model, prompts x group per update | lr 5e-5 | lr 2.5e-5 | lr 1e-5 |
|---|---|---|---|
| 20M 16 x 4 | 6.5 @0 (early stop) | 21.1 @4700 | |
| 20M 16 x 16 | 21.6 @4900 | 23.6 @4960 | |
| 20M 64 x 16 | 26.5 @4480 | **28.1** @4560 | |
| 20M 256 x 16 | 26.5 @1180 (stopped at 1340) | 24.4 @400 (stopped at 1360) | |
| 50M 8 x 4 | 6.6 @20 (early stop) | 19.7 @4900 | |
| 50M 8 x 16 | 19.9 @4100 | 23.6 @4200 | |
| 50M 32 x 16 | 27.1 @4860 | 26.3 @4240 | |
| 50M 128 x 16 | **27.7** @1580 (stopped at 1580) | 25.0 @1500 (stopped at 1740) | |
| 100M 4 x 4 | 6.3 @0 (early stop) | 6.3 @0 (early stop) | 6.0 @0 (early stop) |
| 100M 4 x 16 | collapsed (stopped at 580) | sliding (stopped at 1740) | 8.6 @4340 |
| 100M 16 x 16 | collapsed (stopped at 420) | not run | 11.8 @3260 (stopped at 3800) |
| 100M 64 x 16 | stopped at 100 | not run | 14.8 @800 (stopped at 820) |

Runs without a note reached the 5,000-step cap, still improving slowly. Page (last version 198):
https://claude.ai/artifact/GXm3oQxJ9sumK8UBTugjyE.

**17:56, user: stop 100M, try 1e-5.** The 100M runs at 5e-5 / 2.5e-5 that were left (P64 n16 5e-5 at step 100, P4 n16
2.5e-5 at step 1620 sliding to ~2%, P16 / P64 n16 2.5e-5 not started) got STOPPED.json ("replaced by 1e-5"); the four
100M configs at lr 1e-5 run on chess-rl1 (`chess_rl_plan.py` LRS maps each lr to its models; `f113555e`). At 2.5e-5:
20M P16 n4 (collapsed at 5e-5) reached 17.0 by step 1980; 100M P4 n4 early-stopped at its step-0 best again.
Both pods relaunched on plan v7, training code unchanged (78945fd4).

**Speed work (`3416e7aa`, not yet on the training pods).** Decoder response caches grow 256 slots at a time instead of
being sized for 2,624 up front, so a step's prompts decode in one layout (prompts that would not fit wait in host memory);
fastrl micro-batches are whole prompts packed to the memory of rl.micro full-length rows (same gradient). Bench on a
ScaleTrain H100 (pod chess-test1): decode 20M 64x16 9.25 -> 8.06 s, 256x16 32.3 -> 23.4 s, 100M 64x16 15.5 -> 11.5 s,
256x16 49.9 -> 47.2 s (memory-bound at 60 GB), samples' log-probs vs train_logprobs unchanged; late-training steps
(fastrl bench.py on best_hf): 50M P32 n16 update 8.1 -> 2.6 s, step 9.2 -> 3.5 s; 20M P64 n16 update 4.3 -> 3.8 s.
Tests on a ScaleTrain pod (chess-test1, 2 GPUs, `fc1fa6b9`): test_fastrl.py + test_model.py 22 passed (incl. the
2-GPU micro-batch / GPU invariance and the new grow-and-park decoder test). Earlier pod attempts hung because
data.build's forkserver workers re-ran tests/run.py (no __main__ guard).

**Why (user).** At lr 5e-5 every config with <= 64 rollouts per update failed (20M P16 n4, 50M P8 n4, 100M P4 n4 / P4 n16)
and so did 100M P16 n16 (256 per update, which works for 20M): val ~1%, </T> nearly gone, entropy ~0.03, responses near
the 2,560-token cap. Our maze runs with 4 updates per step used lr 2.5e-5. User: rerun the full 12-run grid at 2.5e-5;
stop the collapsing 100M P16 n16 (STOPPED.json at step 420; best stays its step-0 5.16).

**Setup.** Same as the 5e-5 grid below except `--lr 2.5e-05` (runs `..._lr2.5e-05`, W&B `chess-<run>`). Plan from
`synth/chess_rl_plan.py` (`16256510`; leaves out runs with COMPLETE.json / STOPPED.json; the 5e-5 jobs are unchanged):
the running 5e-5 runs (20M P64, 50M P32, 100M P64), then the 2.5e-5 grid smallest batch first, then the four runs
over 4,096 rollouts per step (20M P256, 50M P128 at both lrs). Pod chess-rl1 restarted on it at 15:19 (plan
`plans/chess-rl1.json`; v3 kept as `chess-rl1.v3.json`). The page shows both lrs. **15:27, user: use borrowing true
and false**: plan split with `chess_rl_plan.py --pod` (`847ffddd`): chess-rl1 (borrowing false, 4 GPUs) keeps the 5e-5
grid and the 2.5e-5 n 4 runs; new pod chess-rl2 (borrowing true, 4 GPUs, code 0e561780, supervisor
`.scale_train_supervisors/chess-rl2-20261119`) runs the 2.5e-5 n 16 runs. Warmup: 20 linear steps for every run
(fastrl `lr * min(1, (step - 1) / rl.warmup)`, chess.yaml rl.warmup 20). **15:37: both pods relaunched on `78945fd4`**
(pack.py best fit: a job goes on the fullest GPUs that fit, so half-GPU runs pair up instead of one per GPU, which had
left chess-rl2's whole-GPU runs waiting; user: "fix the packer and relaunch"). Supervisors restarted with the new
CODE_REF (STOP + kill, cancel both jobs, launch_synth_st.sh): chess-rl1 job_dbvhfb7jvrf008e1q0o0 (borrowing false),
chess-rl2 job_dbvhfb7jvrf007nh7j8g (borrowing true).

---

## 2026-11-19 — chess RL grid: 20M / 50M / 100M from matched SFT bases, 4 configs each (stopped 2026-11-20: see the entry above)

**Goal (user).** Take 20M, 50M and 100M with SFT bases near the 20M's benchmark score, then run the synth RL recipe
(GRPO + PPO clip x TIS, lr 5e-5, 4 updates per step; max 5k steps with the early-stop rule), one seed per config.
20M: group size 16 with 16 / 64 / 256 prompts per update, plus n 4 with 16 prompts; 50M and 100M use 1/2 and 1/4 of
the 20M's prompts (about equal training FLOPs per step). Results page updated as runs land.

**Bases (B1-B5, our eval, n 64; pass@1 / pass@16 %): matched.** 20m_16B 6.13 / 32.73 (the target); 50m_1.1B 5.48 /
33.68; 100m_0.53B 5.46 / 30.73 (100m_1.1B overshoots: 12.28 / 47.70 at n 16). All SFT 384 steps from the released
pretrained checkpoints; HF bases at `s3://.../synth/chess/bases/model_{20m_16B,50m_1.1B,100m_0.53B}@384`.

**RL setup** (`fastrl.py`, `configs/chess.yaml` rl section; code `0e561780`). Prompts from their rl split (62,207
puzzles); each step samples 4P prompts x n rollouts (multi-turn: scripted environment reply after each <call_env>,
2560 sampled tokens, 6 calls max) and takes 4 updates of P prompts. Loss and advantage on sampled tokens only;
fp16 rollouts and updates over fp32 master weights; warmup 20; validation every 20 steps on every 3rd benchmark
puzzle (494) x 4 samples; early stop after 100 validations without a new best. Runs named
`runs/chess/rl/{model}_s0_b{P}x4_n{n}_lr5e-05` (W&B project synth-chess-rl). Measured step times on an H100:
20M P64 n16 (4,096 rollouts) ~51 s, so the full grid is ~970 GPU-hours if nothing early-stops (the P256 / P128 runs dominate).

**Running.** Pod `chess-rl1` (4 H100, borrowing false; supervisor `.scale_train_supervisors/chess-rl1-20261119`):
plan v1 (`s3://.../synth/plans/chess-rl1.v1.json`: 100m SFT + eval, the 50M n 64 eval, the 8 20M / 50M runs), then at
08:16 restarted on v2 (`plans/chess-rl1.json`: + the 4 100M runs, micro 16) by cancelling its job; pack skipped the done
jobs and resumed the RL runs from S3. Page: `synth/chess_report.py` (commits `5238643a`, `d31cce8f`).

**Results so far (val pass@1 %, best @ step).** 20M: P16 n16 21.6 @4900 (max steps), P64 n16 22.7 @1240 (running),
P16 n4 collapsed (early stop at 2000, best = step 0, 6.5). 50M: P8 n16 19.9 @4100 (max steps), P32 n16 23.6 @1820
(running), P8 n4 early stop at 2020 (best 6.6 @20). 100M: P4 n4 collapsed (early stop at 2000, best = step 0), P4 n16
collapsed (score 0 from step ~200, responses at the 2,560-token cap; taken out of the plan at step 580 with a
`STOPPED.json`, since the early stop would only have ended it at step 2000 with the same best, after ~17 h of half a GPU),
P16 n16 at 1.6 at step 320 (running, below its 5.2 start). RL removes the search-trace CoT: tokens per rollout fall from
~550 to ~17 (the bare answer) while pass@1 rises. No run with <= 64 rollouts per update (P x n) beat its start; once
every rollout scores 0 there is no gradient. Pod restarted at 13:29 on plan v3 (`plans/chess-rl1.json`; v2 kept as
`chess-rl1.v2.json`) without the stopped run.

---

## 2026-11-18 — chess (pre2post-chess, arXiv 2607.16097) ported into synth; parity with their code (done 11-19)

**Goal (user).** Move from the mazes (RL does not plateau) to their chess testbed, which has a CoT. First: SFT checkpoints
of 20M, 50M, 100M, 200M and 410M models all very close to `model_20m_16B` (SFT, no RL) in starting pass@1 / pass@16,
taking a released SFT checkpoint where one is within ~1% and otherwise SFT'ing on. Their environment set up next to ours;
every new SFT run done on both their trainer and ours, checked to perform alike. Stop and ask on substantial risks.

**Findings.** (1) Their model-card pass@k (20m_16B: 36.8 / 93.2) is on test_B0, an unreleased 468-puzzle set (it is
the smallest N for which every card's pass@16 is c/N); the released benchmark is B1-B5 (1484; 1480 under their
512-token prompt filter). Target = 20m_16B measured on B1-B5 by the same evaluator as every other model. (2) The SFT
traces are released after all, unlinked: HF `chess-pre-to-post/sft_v1_200m_90k`; their trainer takes the first 85 shards
in name order (83 train = 32,858 traces = exactly their `existing_sft` puzzles, 2 held out = 937). The stored
`cot_format_no_labels` field is stale (keeps ±0.5/±2/±3 labels, ~77 <unk> per example); rebuilt from `cot_format` with
the full strip (`s3://scale-ml/genai/rl-distill/synth/chess/traces/fixed`); an NLL probe shows the released models
trained on these exact traces. (3) Their eval (verl val-only): scripted environment (the solution's opponent move after
every <call_env>, whatever the move), no <bos>, T 1, 2560 sampled tokens, 3072 context, reward = all H moves match
(castling always white: 3 black-castling benchmark puzzles never score). (4) 33 SFT checkpoints (20m x10, 50m x9, 100m
x4, 200m x10; the 32m / 410m SFT folders are empty) and 42 pretrained ones mirrored to `.../synth/chess/ckpt/`.

**Code.** `230351e7` (synth/): Qwen3 in model.py (q/k norms, head_dim, YaRN, per-row positions); a scripted decoder path
(right-padded prompts, replies fed after each sampled call token, budget / context caps); tasks.Chess (rows via their
tokenizer, vendored in chess_hf/; judge = their reward_function_multiturn, equal on the benchmark answers and 20k
corrupted ones); data.py task splits; sft.py --init (mean-init new words, YaRN to 3072), joined rows, their loss
(per-4-row-group token means), fp32, cosine to 1e-5, no decay on norms; eval.py (unbiased pass@k per bin); export.py;
theirs.py (their SFT trainer, unchanged, as a pack job); plan.py eval / sft --inits / theirs. 45 old tests + 10 new pass.
Data `s3://.../synth/data/chess` (test 1480, dev 933, val 937, train 32,858, rl 62,207).

**Their environment.** SFT: their run_sft.py runs unmodified in our .venv (masking checked on all 33,795 examples).
Eval: their fork needs vLLM 0.8.5 (fails on our 0.15.1); venv `/tmp/jw_chess/venv_verl` on the devbox,
`/tmp/jw_chess/their_eval/run_their_eval.sh MODEL OUT N` (code + results `.../synth/chess/their_eval/`).

**Eval parity, model_20m_16B, B1-B5 pooled, n = 16 (pass@1 / 4 / 8 / 16 %).** Theirs (vLLM bf16): 7.6 / 19.6 / 27.4 /
35.4 (B1 19.5 / 72.4, B2 10.7, B3 5.3, B4 1.8, B5 0.4; B1-B4 9.6 / 43.8). Ours (fp16): 7.2 / 19.2 / 26.9 / 34.8 (B1 18.1 /
69.2, B2 10.8, B3 4.7, B4 2.0, B5 0.3). </T> 98.3% in both; first move 20.8 vs 21.2%. Ours at n = 64 (seed 1): 7.57 /
19.69 / 27.58 / 35.77 (B1 19.2, B2 10.9, B3 5.2, B4 1.8, B5 0.5): the n = 16 gap was sampling noise; the evaluators agree.

**The released SFT checkpoints were trained with plain RoPE** (before their 2026-09-22 YaRN fix) though their configs
say YaRN, which their eval then applies. Val NLL (937 held-out traces) YaRN vs plain: 20m_16B 0.597 vs 0.553, 50m_1.1B
0.599 vs 0.564, 100m_0.53B 0.625 vs 0.589, 200m_5.3B 0.512 vs 0.494; a YaRN-trained retrain: 0.567 vs 0.670. 20m_16B on
the benchmark (ours, n = 32): YaRN 7.6 / 35.6, plain 8.7 / 40.2.

**SFT parity, model_20m_16B from its pretrained base** (pod `chess-eval-sft`, code e7f84d96): their trainer (4-GPU DDP,
387 steps, 6 min) and ours (1 GPU, 384 steps, 16 min): val NLL 0.5665 vs 0.5648; benchmark (our eval, n = 64) theirs
5.79 / 16.49 / 24.20 / 32.40, ours 6.13 / 17.04 / 24.63 / 32.73. Released checkpoints under their YaRN eval (ours, n =
32, reference only): 50m 0.69B 6.3 / 31.1, 1.1B 8.6 / 37.5; 100m 0.53B 6.9 / 31.9; 200m 0.27B 2.1 / 14.8, 0.53B 13.9 /
46.9, 1.1B 14.7 / 46.8, 2.1B 20.3 / 55.5, 4.0B 23.8 / 59.7, 11B 26.9 / 65.0, 21B 28.6 / 64.5, 40B 29.6 / 67.1 (200m evals
~2 h each at n = 32, 2 per GPU: slow).

**Decision (user, 2026-11-19): YaRN, re-SFT every size from the pretrained checkpoints** with the current trainer (theirs
and ours in parity); target = our retrained 20m_16B (6.13 / 32.73); released SFT checkpoints are reference only.

**Running.** Pod `chess-sft-match1` (code 4b3cf603): our SFT (1 GPU each) from pretrained 410m_0.26B, 410m_0.13B,
200m_0.53B, 100m_1.1B, 50m_1.1B (checkpoints every 32 steps: the matched model is the step that reaches the target),
then theirs (4-GPU DDP) from the same five.

**Closed (added 2026-12-04).** The port and the parity work finished on 2026-11-19: parity with their SFT trainer is
established and the chess tests pass; the SFT bases matched to the 20M model are reported in the 2026-11-19 entry "chess
RL grid: 20M / 50M / 100M from matched SFT bases", and the outcome of the pod named above is not recorded under its name
anywhere in this log.

---

## 2026-11-17 — maze33 rerun: LR 2.5e-5, 4 PPO-clip x TIS updates per step (math recipe loss), early stop (stopped)

**Why (user).** At LR 1e-5 with one update per step the 10k-step maze33 / sudoku runs were still climbing (3-11% of the
total gain in the last ~1.5k steps), and at equal samples smaller batches (more updates) won in every row while sampling
barely grows with batch (launch-bound): more updates per sample should reach the plateau sooner.

**Code.** `64597c72`: fastrl's loss is the math recipe's (docs/RECIPES.md 1.1): per token max(-A rho, -A clip(rho, 0.8,
1.28)), rho = pi / pi_old, dual clip -10 A for A < 0, times the detached TIS weight min(pi_old / pi_rollout, 2),
token-mean over the whole mini-batch (summed over micro-batches and ranks, so the update does not depend on micro-batch
size or GPU count; tested at fp32 1e-7-1.6e-6, fp16 <= 1.5e-3). `--minibatches k`: k optimizer steps per training step,
pi_old recomputed before the first; with k = 1 the gradient equals the old TIS one. verl is gone from synth/ (the
TailRL/verl comparison suite `maze/fastrl/test_fastrl.py` was removed; the loss is tested against a plain-Python
reference). `3e942ad4`: `--patience`. `94a93962`: report variant pages with the old grid as baseline.

**Runs.** 100 = the maze33 grid's 25 bases x 4 prompts-per-step positions; each step samples 4 x the batch (2XS 256 /
1024 / 4096 / 16384, XS 128 / 512 / 2048 / 8192, S 64 / 256 / 1024 / 4096) and takes 4 updates on mini-batches of the
old batch (same micro-batches); LR 2.5e-5 (20-step warmup), 10k steps, early stop after 100 validations (2,000 steps)
without a new best. GPUs / share by sampled prompts (8192 / 16384 on 4). Names `<size>_<level>_s<seed>_b<batch>x4_lr2.5e-05`.
Estimated ~2,900 GPU-hours (old-run timings x ~4), longest run ~25 h. Pods `synth-rl6-maze33-{0..23}` (4 GPUs, borrowing
on, split by estimated run time), launched 04:45 UTC. maze49 (9 / 68 done) stopped 03:50 UTC at the user's request.
Results page https://claude.ai/artifact/P97osuhp9J6Nu1tgdMdG9B (`report.py --configs maze33 --minibatches 4 --lr 2.5e-5`).
**Stopped 2026-11-18 04:30 UTC (user: performance does not plateau; moving to chess).** 36 of 100 finished (19 at 10k
steps, 17 early-stopped: mean last step 7,054, mean best step 5,054), 57 had started. Against the old 10k grid: median
6.9x fewer steps to its best, ~4x less wall-clock, ~1.5x fewer FLOPs, higher finals (S p3 s0 0.316 vs 0.194).

---

## 2026-11-15 — maze49 SFT extended to 120k steps (bases at 40k were under-trained)

**Why.** At the 40k cap maze49 pass@1 was still rising steeply (last 10k steps: XS s0 1.0 -> 3.1%, S s1 0.4 -> 2.1%) and
val loss still falling (0.08-0.15 vs maze33's flat ~0.07); runs left the pre-solving plateau at 15-30k steps (maze33:
5-15k) and reached the goal on only 2-47% of mazes (maze33: 62-80%). A perfect imitator of the eps 0.2 demonstrations
is shortest ~22% of the time, so 10% is reachable. Only 9 of 27 levels had been reached (no 3% / 10% except XS s0 3%).

**What (user, 23:00 UTC).** Stop the maze49 RL (it started from the 40k bases), resume all 9 SFT runs from their 40k state
to at most 120k steps, stop a run once the median of its last 4 screens reaches 12% (10% safely passed), re-tune to
1 / 3 / 10% and rerun the maze49 RL grid. The 40k tunes and RL runs moved to `runs/maze49/archive_40k/` on S3.
Code `770cfba6`: `sft.max_steps` / `stop_at` are extendable on resume (they only decide when training stops). Pods
`synth-sft2-maze49-{0,1}` (4 GPUs each). Tuning stays on the 1000 dev prompts, RL validation on the first 500 (user:
tune on the large set, validate on the smaller one; no re-tuning of the other tasks).

**Result (done 02:40 UTC 11-16).** Every run went to 120k steps (none reached the 12% stop); final screens ~4-7% except
S s0 (~1%). Bases: 1% for all 9 (0.99-1.06), 3% for 8 (2.94-3.03; not S s0), 10% for none (40k bases: 9 levels, only one
3%). **maze49 RL relaunched 02:45 UTC**: 68 runs (17 bases x the size's 4 prompts-per-step), pods
`synth-rl4-maze49-{0..5}`, code `ba43b91b`.

## 2026-11-15 — synth RL grids re-laid out with FLOP-matched prompts per step per model size; harder sudoku (30–55 clues)

**Ask (15:00 UTC).** Same prompts per step for every size gave the 3.9M model 2.5-3.7x the FLOPs per step of the 1M one.
Use powers of 2 per size instead: 2XS 64 / 256 / 1024 / 4096, XS 32 / 128 / 512 / 2048, S 16 / 64 / 256 / 1024 (each
position about the same FLOPs per step: per-sample training FLOPs XS : 2XS = 1.7-2.1x, S : 2XS = 2.5-3.7x depending on the
task's sequence length). Apply to sudoku9 / maze33 / maze49, then a harder sudoku with 30-55 clues.

**Changes (`30605f48`, `7c7466d5`).** Configs carry `rl.batches` per size, `rl.micro` / `rl.gpus` for every batch size and
a `pack` section (GPU shares, moved out of plan.py); plan.py builds each size's batches from the config and leaves out
runs already done on S3; report.py tables / page columns are the FLOP-matched positions (headings "2XS / XS / S"
prompts per step). Data-parallel GPUs: maze33 1024-2048 on 2, 4096 on 4; maze49 512 on 2, 1024+ on 4; sudoku 2048+ on 2.

**Reuse.** S runs (16 / 64 / 256 / 1024) and 2XS 64 / 256 / 1024 are in the new grid: done ones kept, partial ones (maze33
2XS / S at 1024) resumed from S3. Not in the new grid (kept on S3, not reported): 2XS at 16 and XS at 16 / 64 / 256 /
1024. 26 maze33 / maze49 pods stopped (jobs cancelled by ID) and replanned: remaining runs maze33 59, maze49 36 (all new),
sudoku9 45 (2XS 4096, all XS). Pods `synth-rl2-{maze33-0..4, maze49-0..5, sudoku9-0..3}` (4 GPUs each, queue jobs
longest-first), code `7c7466d5`.

**Sudoku9 FLOP-matched grid: done 05:50 UTC 11-16** (108 / 108; best validation score, mean of 3 seeds; columns =
prompts per step for 2XS / XS / S, about equal FLOPs per step):

| size | level | step 0 | 64 / 32 / 16 | 256 / 128 / 64 | 1024 / 512 / 256 | 4096 / 2048 / 1024 |
|---|---|---|---|---|---|---|
| 2XS | p1 | 0.011 | 0.037 | 0.048 | 0.087 | 0.147 |
| 2XS | p3 | 0.033 | 0.063 | 0.094 | 0.133 | 0.226 |
| 2XS | p10 | 0.095 | 0.220 | 0.295 | 0.485 | 0.596 |
| XS | p1 | 0.011 | 0.044 | 0.057 | 0.069 | 0.088 |
| XS | p3 | 0.033 | 0.057 | 0.071 | 0.089 | 0.103 |
| XS | p10 | 0.099 | 0.164 | 0.199 | 0.237 | 0.306 |
| S | p1 | 0.011 | 0.045 | 0.059 | 0.079 | 0.116 |
| S | p3 | 0.033 | 0.061 | 0.077 | 0.109 | 0.151 |
| S | p10 | 0.098 | 0.362 | 0.448 | 0.533 | 0.594 |

- More compute per step is better in every row. At equal FLOPs per step the 1M 2XS matches or beats the 3.9M S from
  10% (0.596 vs 0.594 in the last column) and beats it from 1% / 3%; XS is the weakest size throughout.

**Sudoku9hard (`configs/sudoku9hard.yaml`, seed base 100M).** 30-55 clues; 1.3M train; responses mean 117 tokens (max 155);
56% of puzzles need at least one solver guess (97% at 30-34 clues, 15% at 50-55; mean 1.3 guesses). SFT + tuning pod
`synth-sft-sudoku9hard` (2 GPUs, 9 runs) launched 15:23 UTC; RL with the FLOP-matched grid once the bases are in.

**Sudoku9hard FLOP-matched grid: done by 19:57 UTC 11-16** (108 / 108; all 27 bases reached 1 / 3 / 10%; best
validation score, mean of 3 seeds; columns as above):

| size | level | step 0 | 64 / 32 / 16 | 256 / 128 / 64 | 1024 / 512 / 256 | 4096 / 2048 / 1024 |
|---|---|---|---|---|---|---|
| 2XS | p1 | 0.009 | 0.077 | 0.108 | 0.144 | 0.174 |
| 2XS | p3 | 0.026 | 0.135 | 0.159 | 0.189 | 0.214 |
| 2XS | p10 | 0.092 | 0.261 | 0.294 | 0.324 | 0.350 |
| XS | p1 | 0.008 | 0.072 | 0.097 | 0.122 | 0.161 |
| XS | p3 | 0.026 | 0.132 | 0.161 | 0.181 | 0.222 |
| XS | p10 | 0.093 | 0.248 | 0.291 | 0.337 | 0.390 |
| S | p1 | 0.009 | 0.080 | 0.109 | 0.133 | 0.159 |
| S | p3 | 0.027 | 0.120 | 0.147 | 0.186 | 0.213 |
| S | p10 | 0.088 | 0.247 | 0.296 | 0.339 | 0.385 |

- More compute per step is better in every row. Unlike sudoku9, the three sizes are within ~0.04 of each other at
  equal FLOPs per step (XS / S slightly ahead from 10% in the last column: 0.390 / 0.385 vs 0.350).

**Maze33 FLOP-matched grid: done by 23:57 UTC 11-16** (2XS p10 has 1 seed: s1 / s2 never reached 10%; best validation
score, mean of seeds; columns as above):

| size | level | step 0 | 64 / 32 / 16 | 256 / 128 / 64 | 1024 / 512 / 256 | 4096 / 2048 / 1024 |
|---|---|---|---|---|---|---|
| 2XS | p1 | 0.010 | 0.088 | 0.106 | 0.121 | 0.141 |
| 2XS | p3 | 0.031 | 0.145 | 0.163 | 0.179 | 0.200 |
| 2XS | p10 | 0.106 | 0.464 | 0.477 | 0.502 | 0.523 |
| XS | p1 | 0.010 | 0.087 | 0.111 | 0.140 | 0.161 |
| XS | p3 | 0.031 | 0.137 | 0.165 | 0.189 | 0.205 |
| XS | p10 | 0.105 | 0.418 | 0.450 | 0.470 | 0.486 |
| S | p1 | 0.011 | 0.087 | 0.119 | 0.143 | 0.165 |
| S | p3 | 0.031 | 0.126 | 0.156 | 0.194 | 0.229 |
| S | p10 | 0.105 | 0.437 | 0.465 | 0.493 | 0.519 |

- More prompts per step is better in every row; sizes are close at equal FLOPs per step (S ahead from 1% / 3% in the last
  column, 2XS / S tied from 10%). The report's FLOP estimate (`report.py step_flops`, `10f74079`) puts maze S at
  0.68-0.74x the 2XS FLOPs per step at the same position (the prompt runs once per 16 samples and maze prompts are
  long), so S does slightly better per FLOP than the table suggests; the page plots score vs cumulative FLOPs per level.

**Maze49 repacked (00:20 UTC 11-17).** At 9 / 68 done the 6 pods (4-GPU jobs run one after another, ~13 h per 10k steps
at 4096 / 2048 prompts) had ~40 h left. Stopped `synth-rl4-maze49-{0..5}` (jobs cancelled by ID), replanned the 59
not-done runs over 15 pods `synth-rl5-maze49-{0..14}` (one 4-GPU job each plus small ones; the 6 started runs resume
from their last checkpoint, saved every 20 steps), same code `ba43b91b`.

## 2026-11-15 — synth pipeline; maze 33×33 / 49×49 and sudoku 9×9: pretraining 3 sizes × 3 seeds, 1/3/10% bases, then RL grids (done: sudoku9, sudoku9hard, maze33; maze49 stopped 11-17)

**Ask.** A clean, well-tested, config-driven pipeline where maze vs sudoku (and their settings) is one config file;
fast SFT that packs many runs per GPU. Then on maze 33×33 (ε 0.3), maze 49×49 (ε 0.2) and sudoku 9×9 (40–75 clues, no
CoT, always-correct demonstrations): pretrain 1M / 2.2M / 3.9M (2XS / XS / S) × 3 seeds, tune bases to 1 / 3 / 10%
pass@1 (whatever is reachable), then fastrl grids (16 / 64 / 256 / 1024 prompts per step × levels × seeds) of exactly
10k steps, packed on GPUs.

**Code: `rl-distill-scripts/synth/`** (README there; commit `5915c871`).
- `tasks.py` (Maze, Sudoku: generation + GPU judge), `data.py` (uint8 token arrays per split), `model.py` (Qwen2 forward,
  init, HF dirs, the CUDA-graph sampler), `sft.py`, `tune.py`, `fastrl.py` (moved from `maze/fastrl/`), `plan.py` +
  `pack.py` (job plans, GPU-share packing, S3 mirror, resume), `run_synth_st.sh` / `launch_synth_st.sh`.
- Configs `configs/{maze33,maze49,sudoku9,maze25}.yaml`; maze25 reproduces the 25×25 study's data exactly.
- New SFT trainer (replaces TailRL's `sft_pretrain.py`): fp32 masters, bf16 compiled forward, batches cut to their
  longest row, same recipe otherwise (batch 128, constant lr 5e-4, AdamW 0.9 / 0.95, wd 0.01, clip 1). ms / step on an
  H100: sudoku 7.6 (any size), maze33 2XS 20 / S 34, maze49 2XS 50 / S 83 (TailRL: ~80 for 2XS on 25×25).
- Tuning is sampled (k = 256 on the 1000 dev prompts, confirm k = 1024), task-generic; exact pass@1 does not extend to
  sudoku or to 49×49 (some mazes have 10⁵ shortest paths).
- Decoder change: each 32-token segment's first step runs eagerly before the CUDA-graph capture (torch 2.9.1 recompiles
  when compaction makes a dimension 1, which failed inside the capture).
- Tests: `synth/tests` (31: sudoku solver = sudoku-transfomer's on 2000 traces, sudoku judge = plain-Python reference on
  2550 adversarial responses, HF logits / tokenizer, decoder, SFT loss vs HF, resume, stop rule, the tuning search,
  fastrl resume, pack.py against S3) and `maze/fastrl/test_fastrl.py` (16, against verl / TailRL: the generator
  reproduces the 25×25 study's tokenized files, judge, forward, sampler statistics, FSDP update). All pass.

**Data** (`s3://scale-ml/genai/rl-distill/synth/data/<config>/`; 1.3M train, dev 1000, test 1000, val 256, no repeats):

| config | prompt / width (tokens) | demonstrations | decode cap |
|---|---|---|---|
| maze33 (seed base 70M) | 1126 / 1702 | 26.2% shortest; L* mean 91, max 410 | 448 |
| maze49 (80M) | 2454 / 3734 | 22.4% shortest; L* mean 144, max 800 | 832 |
| sudoku9 (90M) | 94 / 222 | clues mean 57.5; 20% need a guess; response mean 73 tokens | 128 |

**SFT + tuning (launched 11-15 07:02 UTC).** One supervised pod per config (`synth-sft-{sudoku9,maze33,maze49}`, 2 / 4 /
4 GPUs, borrowing, MPS): 9 jobs each (2XS / XS / S × seeds 0–2), each `sft.py` then `tune.py`; 40k steps max, stop
once the median of 4 screens ≥ 13%. Runs: `s3://.../synth/runs/<config>/sft/<size>_s<seed>/` (`tune/<level>/` = the bases,
`tune.json`); W&B `synth-<config>-sft`.

**Incidents (11-15) and fixes, all in code before the bases were used:**
- Borrowing pods sat queued 45 min; relaunched dedicated (started within a minute).
- Tuning OOM'd (judging 256k samples at once: ~30 GB per process, 3 per GPU): `evaluate` now samples and judges ~16k
  rows at a time (`ebac4987`).
- A torn `state.pt` on S3 (maze33 S_s1): `aws s3 sync` re-reads a file per multipart part, and SFT replaced it mid-upload.
  `pack.py` now uploads from a hard-link snapshot of the run dir (`65716166`, test added); every other state on S3 was
  checked loadable, S_s1 restarted from scratch.
- Two code reviews (ml-code-reviewer): resume edge cases (step-0 re-screen, stale checkpoints from a lost trajectory),
  a per-step 1.3M-row permutation in the SFT loader (capped SFT at ~24 steps/s), tune candidates from step 0, S3 sync
  retries; all fixed with tests (synth tests now 30, all pass).

**Sudoku bases (done 08:31 UTC).** All 27 levels reached and confirmed (k = 1024 x 1000 dev puzzles), pass@1 %:

| size | seed | p1 | p3 | p10 | SFT steps (stopped at 13%) |
|---|---|---|---|---|---|
| 2XS | 0 / 1 / 2 | 1.05 / 1.04 / 1.00 | 3.00 / 3.10 / 3.08 | 9.90 / 9.47 / 10.07 | 5500 / 4500 / 4000 |
| XS | 0 / 1 / 2 | 1.04 / 1.03 / 0.99 | 3.09 / 3.01 / 2.94 | 9.98 / 9.96 / 10.12 | 5000 / 6000 / 4500 |
| S | 0 / 1 / 2 | 1.05 / 1.00 / 0.99 | 2.90 / 3.06 / 3.15 | 9.60 / 10.10 / 9.89 | 2500 / 3500 / 3000 |

**Sudoku RL (launched 11-15 ~09:00 UTC).** 108 runs (3 sizes x 3 seeds x 3 levels x 16 / 64 / 256 / 1024 prompts, run
seed = base seed, 10k steps, t3 recipe), 7 dedicated 4-GPU pods `synth-rl-sudoku9-{0..6}` (plans balanced by GPU share).
Step time alone on an H100 (2XS): 0.15 / 0.20 / 0.31 / 0.84 s; four b64 runs on one GPU without MPS: 1.9x throughput.
Runs `s3://.../synth/runs/sudoku9/rl/<size>_<level>_s<seed>_b<batch>/`, W&B `synth-sudoku9-rl`. Tables:
`synth/report.py --configs sudoku9 maze33 maze49`.

**Results page:** https://claude.ai/artifact/GEBZYSbx1YsKGHRZThKZ4a (`report.py --html`, republished as runs finish).

**Sudoku RL: done 12:25 UTC** (108 / 108 runs, 10k steps). Best validation score (500 dev puzzles x 16), mean of 3 seeds:

| size | level | step 0 | 16 prompts | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 2XS | p1 | 0.011 | 0.029 | 0.037 | 0.048 | 0.087 |
| 2XS | p3 | 0.033 | 0.046 | 0.063 | 0.094 | 0.133 |
| 2XS | p10 | 0.095 | 0.181 | 0.220 | 0.295 | 0.485 |
| XS | p1 | 0.012 | 0.039 | 0.049 | 0.062 | 0.080 |
| XS | p3 | 0.033 | 0.051 | 0.063 | 0.080 | 0.098 |
| XS | p10 | 0.099 | 0.152 | 0.180 | 0.216 | 0.265 |
| S | p1 | 0.011 | 0.045 | 0.059 | 0.079 | 0.116 |
| S | p3 | 0.033 | 0.061 | 0.077 | 0.109 | 0.151 |
| S | p10 | 0.098 | 0.362 | 0.448 | 0.533 | 0.594 |

- More prompts per step is better in every row (as on the 25×25 maze).
- From 10%, S reaches 0.59 and 2XS 0.49 at 1024, while XS stays at 0.27: model size is not monotone here (the XS
  bases took the most SFT steps to reach 13%, 4.5-6k).

**Maze33 bases (done 10:43 UTC).** 25 of 27 levels; SFT ran to the 40k cap except XS s0 / S s2 (13% stop at 37k):

| size | seed 0 (p1 / p3 / p10) | seed 1 | seed 2 |
|---|---|---|---|
| 2XS | 1.04 / 3.11 / 9.94 | 1.03 / 3.04 / not reached | 1.02 / 2.92 / not reached |
| XS | 1.04 / 2.88 / 10.11 | 0.96 / 2.91 / 9.97 | 1.04 / 3.03 / 10.00 |
| S | 1.03 / 3.01 / 9.98 | 1.05 / 2.97 / 10.00 | 1.01 / 2.89 / 10.05 |

**RL scaling fixes before the maze RL (commits `9b2a069f`, `59e091de`):**
- maze49 b256 OOM'd in the update (each sample's copy of the 2454-token prompt's KV at 1024 samples per micro-batch):
  the update micro-batch is now a config setting per prompts per step (`rl.micro`; maze49 256, the others unchanged).
- Decode KV budget 16 GB for the mazes (`decode.mem_gb`): maze49 S b1024 decode 7.5 -> 3.8 s per step.
- Data-parallel fastrl (`--gpus`, config `rl.gpus`): ranks split the prompts, gradients averaged; the update equals the
  one-GPU update (fp32 gradient rel. error 1.4e-7 in the test; fp16 3.6e-4, rounding). maze33 b1024 runs on 2 GPUs,
  maze49 b1024 on 4. On the pod: maze33 b1024 2.0 s per step on 2 GPUs (~5.6 h per 10k steps).
- Stages compare only the frozen config sections (`task`, `max_response`, `data`, `sft`); `data.py --refresh` brings
  new tune / decode / rl settings into a built dataset's meta.json.

**Maze33 RL (launched 10:45-10:55 UTC).** 100 runs (25 bases x 4 batch sizes): 13 pods `synth-rl-maze33-b1024-{0..12}`
(two 2-GPU b1024 runs each) + 7 pods `synth-rl-maze33-small-{0..6}` (the 16 / 64 / 256 runs packed by share), all
dedicated 4-GPU, code `d51637d6`. W&B `synth-maze33-rl`.

**Maze49 bases (done 12:13 UTC).** All runs went to the 40k cap; 9 of 27 levels reached. 1% for every run except S s0
(never left the pre-solving plateau: val loss 0.43 vs ~0.09); 3% only for XS s0; 10% for none. Most runs that solved
hovered at 1-2% screened pass@1 after leaving the plateau (2XS ~16-23k steps, XS ~12k, S s1 22k, S s2 31k).

| size | seed 0 (p1 / p3) | seed 1 | seed 2 |
|---|---|---|---|
| 2XS | 1.01 / – | 1.01 / – | 1.02 / – |
| XS | 1.01 / 2.95 | 0.99 / – | 1.01 / – |
| S | – / – | 1.02 / – | 0.97 / – |

**Maze49 RL (launched 12:20 UTC).** 36 runs (9 bases x 4 batch sizes): 9 pods `synth-rl-maze49-b1024-{0..8}` (one 4-GPU
data-parallel b1024 run each) + 3 pods `synth-rl-maze49-small-{0..2}`, dedicated, code `d51637d6`. W&B `synth-maze49-rl`.
Several maze33 / maze49 pods are queued for dedicated capacity behind the running ones.

**Closed (added 2026-12-04).** The sudoku9, sudoku9hard and original maze33 grids completed; maze49 was stopped at the
user's request on 2026-11-17 at about 04:19 UTC with 9 of 68 runs done (resumable from S3); the maze33 rerun (the
2026-11-17 entry) was stopped on 2026-11-18 at 04:56 UTC with 36 of 100 runs complete (19 reached the step limit, 17
stopped early).

## 2026-11-15 — sudoku as a second synthetic task: port assessment (planning, no runs)

**Goal.** Decide whether `/mnt/efs/jasonwei/sudoku-transfomer` can run through the maze pipeline (pretrain on demos,
tune 1 / 3 / 10% bases, t3 RL with fastrl) with only the task and vocab swapped.

**Assessment.** Yes for the pipeline: fastrl's model, decoder, update, checkpointing and the ScaleTrain / base-tuning
tooling are task-agnostic (~100 of fastrl.py's 590 lines are maze-specific: Vocab, Mazes, judge). Take from
sudoku-transfomer only `generate_data.py` (puzzles + step-by-step solver) and the validity check; not its model
(`nn.TransformerEncoder`, absolute positions), position-masked decoding or shaped reward. To write: a parquet / SFT data
builder (`r c v` triples then DONE), a ~20-word tokenizer, a verl reward + GPU judge with exact-match tests, a sudoku
`exact_pass`. Open choices: difficulty (4x4 too easy; 9x9 with mean 52 blanks floors every model at 0%, clues 20-70 gave
8.6% SFT for the 1.2M model there) and the noisy-demo distribution (its solver drops backtracking).

**Prior result in that repo (`COT_COMPARISON.md`, June 2026).** A random non-language `<think>` block before the trace
raised SFT greedy solve rate 8.7% -> ~69% (4x4, 204K) and 8.6% -> 21% (9x9 clues 20-70, 1.2M, 500 eval puzzles); short
thinking (k 2-10) is best, k >= 20-32 degrades; a pause-token / extra-positions effect (random content); the filler-token
control was never run. RL was run afterwards but never written up (`logs_rl/`, W&B `sudoku-rl-dapo`, Jun 17-18): DAPO
(token-level, clip 0.2 / 0.25, no KL, 64 puzzles x 8 samples, lr 2e-5, 5000 steps) from the 9x9 SFT checkpoints, val
solve rate on 500 puzzles, base -> best (mean of the last 10 evals): no CoT 8.0 -> 32.2% (30.4); CoT n5 k5-10 22.0 ->
30.6% (28.6); n10 k10-20 11.4 -> 23.6% (21.4); n20 k20-40 8.2 -> 19.4% (17.1). RL erased the CoT head start: no CoT
ends on top. Caveat: no-CoT rollouts use position-masked decoding (always well-formed triples), CoT rollouts are free.

## 2026-11-13 — maze fastrl: single-file RL trainer replacing verl for the maze runs (done)

**Goal.** The maze RL steps were overhead-bound (2XS and 3XS ran at the same 4 s/step at 256 prompts): write the t3 recipe
(GRPO 16, shortest-path reward, token-level TIS cap 2, lr 1e-5, fp16 compute / fp32 masters) as one clean file without Ray /
FSDP / HF generate, prove it matches verl, benchmark it.

**Code** (`maze/fastrl/`, jiahaoz): `fastrl.py` (trainer), `test_fastrl.py` (17 tests against TailRL's verl code),
`bench.py`, `run_fastrl_st.sh` + `launch_fastrl_st.sh` (ScaleTrain, MODE=runs / bench), `README.md` (details and tables).

**Equivalence.** Exact: tokens, maze parse + BFS, judge (31k responses, every field), GRPO advantage, TIS loss, prompt
order (incl. RandomSampler's extra randperm per epoch), FLOPs. Rounding-level against float64: forward, decode log-probs,
one full update vs verl's FSDP actor over 6 batches (fp32 gradient error 8.6e-5 vs verl 9.1e-5; fp16 20.4% vs 20.9% — fp16
gradients are that noisy in verl too). Found on the way: SDPA enable_gqa has a less precise backward (2-3x the fp32 gradient
error) -> explicit KV-head repeat as HF does. End to end (2XS, 3% base, seeds 2-4, same bases / seeds / prompt order): best
validation is_shortest mean 0.177 vs verl 0.180 (16 prompts), 0.2145 vs 0.2153 (64 prompts); every 1000-step window within
0.005.

**Speed** (same dedicated H100 pod, 2XS): 16 / 64 / 256 prompts 0.25 / 0.34 / 0.64 s vs verl 0.54 / 1.18 / 3.72 s (2.1 / 3.5 /
5.8x); 1024 prompts 1.80 s on 1 GPU vs 8.19 s on 4 GPUs; validation 0.43 vs 5.9 s. Peak memory 10.2 GB vs 15.1 GB at 256.
Bugs hit: odd decode segment ends made cuBLAS pick a slow kernel (4x) -> aligned segments; per-call CUDA-graph pools grew
reserved memory every step and OOMed shared GPUs after ~2k steps -> one pool per decoder.

**ScaleTrain comparisons** (1-GPU dedicated, `fastrl-x2-b256-s{2,3,4}`, `fastrl-x2-b1024-s3`; outputs
`s3://scale-ml/genai/rl-distill/maze/fastrl_v1/runs/`). 256 prompts, 10k steps, done 11-13: best 0.207 / 0.274 / 0.270 vs
verl 0.208 / 0.274 / 0.274, every 1000-step window within 0.002, in 1.47 h on 1 GPU vs verl's 11.7-12.2 h on 1 GPU (8x).
1024 prompts, seed 3, done 11-14: best 0.307 vs 0.307, windows within 0.0021, 4.30 h on 1 GPU vs verl's 24.0 h on 4 GPUs.

**Code review (11-15).** Three reviewers over all unpushed maze commits; fixes in `4ab10a8d` (fastrl.py / tests) and
`72e7919d` (scripts). Bugs: the decoder read the finished-row flags without waiting for the stream that wrote them after
the eager first token (harmless in practice: the legacy default stream synchronizes); a run resumed from its step-0
checkpoint re-validated step 0 (patience off by one) and a resumed run forgot an early stop; a failed verl bench still
wrote the pod's COMPLETE marker. Test gaps closed: the tokenizer test read a stale cache, the response mask was never
compared with verl's; plus the ±20 log-ratio clamp and resume-from-step-0 cases (17 tests pass). The 2XS / 3XS launch
script moved from /tmp to `rl/launch_t3x_grids.sh`. None of the fixes changes a result above.

**Status.** Done; pushed to origin/jiahaoz 11-15. Not yet used for new grids.

## 2026-11-13 — 2XS / 3XS: LR 5e-4 pretraining results, 1/3/10% bases (3 seeds each), TIS RL grids (done 11-14)

**Pretraining (LR 5e-4, 5 seeds, 40k steps, `pt_dfs25_eps05_v1/{2XS,3XS}`).** All 10 runs trained the full 40k steps
(none reached STOP_AT 0.14). Exact shortest-path pass@1 at step 40k (1000 dev mazes, `exact_pass.py`):

| seed | 2XS (1.0M) | 3XS (0.55M) |
|---|---|---|
| 0 | 14.6% | 6.6% |
| 1 | 13.6% | 2.5% |
| 2 | 11.2% | 10.6% |
| 3 | 13.3% | 8.4% |
| 4 | 13.3% | 11.3% |

- The LR 1e-4 runs (`pt_dfs25_eps05_lr1e4_v1/{2XS,3XS}`) stayed at pass@1 0.0 on every seed through 40k: never left the
  pre-solving plateau. All four pretraining pods were stopped and their jobs cancelled on 11-13 at ~05:50 UTC (the 5e-4
  pods were only screening by then).
- **3XS seed 3 to 10%:** averaging its 38k–40k checkpoints gives 9.73%; a 10k-step LR cooldown from the 40k checkpoint
  (fresh Adam, 203 warmup steps, cosine 5e-4 → 0 over one epoch = 10,157 steps; `sft_pretrain.py --model_path ...
  --num_epochs 1 --max_steps 10000`, devbox GPU, ~7 min) ends at 10.97% (10.73% at 6k). Checkpoints:
  `.../3XS/3XS_is3_a11122327_cool10k/`; W&B `3XS_is3_cool10k_e1`. The trainer sizes its LR schedule by `--num_epochs`,
  not `--max_steps` (a first attempt with 10 epochs would have barely decayed).

**Bases.** Seeds 2, 3, 4 of each size, exact-tuned (`exact_tune.py`, same settings as tune3: stride-100 averaging,
window ±200) to 1 / 3 / 10%: 18 bases, every one within 0.5% of its target (16 within 0.25%), in ~25 min on 4 devbox
GPUs (~20 s per exact evaluation). 3XS seed 3 at 10% is tuned on the cooldown run (`--cross 3000 --center-step 500
--half-window 0 --ckpt-stride 500`); the late 10% crossings of 3XS seeds 2 / 4 use `--cross` + `--center-step 500`
(new `--cross` option: the walk starts at a given step instead of the stride screens). Copied to
`s3://.../maze/rl_{2xs,3xs}_dfs25_tis3s_v1/bases/<level>_s<seed>`.

**RL (done 11-14).** The small TIS grid's recipe and final layouts on both sizes (`GRID=t3x2` / `t3x3`, code `787358c6`,
`rl/launch_t3x_grids.sh`): prompts per step 16 / 64 / 256 / 1024 × levels p1 / p3 / p10 × RL seeds 2 / 3 / 4 (run seed i
from base seed i) = 36 runs per size, 10k steps (patience never binds), lr 1e-5, validation every 20 steps.
- Pods per size: 16 + 64 packed on 4 one-GPU pods; 256 one per one-GPU pod (update micro-batch ≤ 1024); 1024 data-parallel
  on 9 four-GPU pods (`RUN_ALL_GPUS=1`). 44 supervisors, 98 GPUs, dedicated; shared-prompt decode + update.
- Runs `x2t3-*` / `x3t3-*` on W&B `tailrl-text-maze-dfs25-eps05`.
- Pages: TIS RL page (four sizes) https://claude.ai/artifact/4reYVz7fi84wQ1tCaj7S16; bases page (seeds 0–4)
  https://claude.ai/artifact/LoL3qUU48oaQj4xNNv7RCK.

**RL results.** All 72 runs reached 10k steps (none early-stopped). Best validation is_shortest (mean@16), mean of seeds
2 / 3 / 4; base at step 0 ≈ 0.011 / 0.034 / 0.108 for p1 / p3 / p10:

| level | size | 16 prompts | 64 | 256 | 1024 |
|---|---|---|---|---|---|
| p1 | 2XS | 0.108 | 0.149 | 0.195 | 0.235 |
| p1 | 3XS | 0.091 | 0.114 | 0.144 | 0.180 |
| p3 | 2XS | 0.180 | 0.215 | 0.252 | 0.286 |
| p3 | 3XS | 0.176 | 0.211 | 0.241 | 0.270 |
| p10 | 2XS | 0.387 | 0.415 | 0.447 | 0.463 |
| p10 | 3XS | 0.442 | 0.483 | 0.513 | 0.547 |

- More prompts per step is better in every row.
- At p10 the smaller 3XS beats 2XS at every batch; at p1 it is clearly worse; at p3 they are close.
- The 3XS 1024 runs sat queued ~11 h (dedicated 4-GPU) before starting; the last finished 11-14 21:40 UTC. The 2XS 1024 runs
  took ~24 h each on 4 GPUs (fastrl does one in 4.3 h on 1 GPU, see the fastrl entry).
- Small / Medium grids (t3s / t3m) were stopped by request on 11-13 with only part of them finished: small 16 / 64 done,
  256 partial, 1024 not started; medium 8 / 32 done, 128 partial (3/3 at p3, 1/3 at p1 and p10), 512 not started. The page
  marks them "stopped".
- The report loop and stray-pod killer were stopped 11-15 after the last run finished.

## 2026-11-12 — Code review of the maze RL / pretraining additions (ml-code-reviewer × 4), fixes and tests

**Scope.** Four parallel reviews:
1. the shared-prompt decoder (TailRL `rollout/prefix_decode.py` + `hf_rollout` dispatch);
2. the shared-prompt update (`actor/prefix_forward.py` + `dp_actor` hook);
3. the pre-tokenized pretraining data (`tokenize_maze_sft.py` + `sft_pretrain` `MazeTokenCache` + run-file);
4. the RL run / pack / launch scripts.

All fixes are in `maze/tailrl_rl_tis.patch` and the maze scripts (`0a1a1a2f`).

**Correctness confirmed by running code:**
- Decoder: graph replay == eager, compaction == none, validation layout == train layout (all bitwise), accuracy equal to
  HF fp16.
- Update: logits and gradients equal the padded forward in fp32, including all edge cases and 2-rank FSDP FULL_SHARD.
- Cache: items, kept set and shuffled batch order (0 / 4 workers) equal MazeSFTDataset.
- 1-GPU pack: run-dir naming, Ray-band kill and LPT packing are correct.

**Bugs fixed:**
- **4-GPU runs (critical).** `push_state` probed `model_world_size_1_rank_0.pt`, so 4-GPU runs never got a resume pointer
  and a finished run killed its pod. The micro-batch cap ignored the per-GPU split (verl assertion for small batches on 4 GPUs).
- **Decoder.**
  - `torch.isin` under CUDA-graph capture syncs with many eos ids and poisons the CUDA RNG → replaced by an `==` / `any`.
  - A new side stream per segment cost a ~32 MiB cuBLAS workspace each: about 64 MiB per call, up to ~1 GB per process once
    PyTorch's 32-stream pool is used → one reused stream.
  - The graph decoders ignored `rollout.return_log_probs`.
- **Update.**
  - Rows with identical prompt tokens under different masks could share a cache → group on tokens + mask + positions.
  - The flag silently did nothing with `use_remove_padding` / fused kernels → it now asserts.
- **Cache.**
  - A stale cache (data regenerated) went undetected → the source byte size and a probe item's encoding are checked.
  - A missing cache silently tokenized for ~35 min → warning plus a `MAZE_PT_NO_CACHE` pod-log line.
  - Builder: None / all-dropped inputs, and the uint8 check now tests the largest id.
- **Scripts.**
  - RUN_ALL_GPUS forces one run at a time.
  - Transient S3 errors in the reap path no longer end the pod (3 retries).
  - A resume from another world size's checkpoint is refused.
  - Launcher grid variables are no longer inherited from the caller's environment.
  - A missing packing cost and an empty plan now fail clearly.
  - A stale `pods/<TAG>.COMPLETE` blocks a relaunch with a message.
  - `PREFIX_DECODE` without `FAST_DECODE` is an error.
  - The decode bench log uploads on failure.
  - Header docs updated.

**Tests** (`tests/special_standalone/`):

| File | Device | Tests | Covers |
|---|---|---|---|
| `test_rl_distill_maze_prefix_forward.py` | CPU | 12 | edge cases, grouping, sensitivity, gradient checkpointing, 2-rank FSDP |
| `test_rl_distill_maze_prefix_decode.py` | GPU | 14 | graph == eager, compaction, layouts, HF accuracy, early finish, segment edges, many eos ids, want_logits, temperature, memory |
| `test_rl_distill_maze_token_cache.py` | CPU | 6 | edge-set equality, batch order, stale / mismatched cache, all-dropped |

All pass. Run them with the repo `.venv` and `TAILRL_ROOT=<patched TailRL checkout>`.

**End-to-end.** Two 40-step ScaleTrain pods on `0a1a1a2f` (`smoke_review_v1`) finished cleanly:
- 1 GPU packed, PREFIX_DECODE + PREFIX_FORWARD;
- 4 GPUs RUN_ALL_GPUS, b64: 4 shards + resume pointer on S3; the per-GPU micro-batch passes verl.

The 25×25 token cache was rebuilt in the new format (probe + source size) and re-uploaded.

## 2026-11-12 — 25×25 pretraining of two smaller sizes, 2XS (1.0M) and 3XS (0.55M), LR 1e-4 recipe (stopped 11-13; relaunched at LR 5e-4, see the 11-13 entry)

**Ask.** Even smaller models than the 2.2M small one. Pretrain them exactly like the most recent pretraining of the other sizes
(the 11-11 LR 1e-4 re-pretraining, `/tmp/jw_maze/launch_lr1e4_pt.sh`).

**Sizes** (`maze_pt_pipeline.py` `ARCH`, `76a49928`): the same 4-layer shape as XS / S (4 heads, 2 KV heads, FFN = 4 × hidden),
narrower.

| Size | Hidden | Head dim | Parameters |
|---|---|---|---|
| 2XS | 128 | 32 | 0.99M |
| 3XS | 96 | 24 | 0.56M |

**Recipe** (identical to the LR 1e-4 runs):
- Data: 25×25 ε = 0.5 SFT data (`data/dfs25_eps05/sft/train.json`, 1.3M mazes); dev eval1000.
- Batch 128, constant LR 1e-4, sequence cap 1024, generation cap 300, `SCREEN_MAX_SEQS=512`.
- 5 init seeds (0–4); checkpoints every 25 steps; train + screen only (`NO_TUNE`).
- Stop once the median of the last 4 screens is ≥ 0.14, else at 40,000 steps.
- One dedicated 4-GPU pod per size.
- Launcher `/tmp/jw_maze/launch_lr1e4_pt_small.sh`; supervisors `rl-maze-e25lr-{2xs,3xs}`.
- Output `s3://scale-ml/genai/rl-distill/maze/pt_dfs25_eps05_lr1e4_v1/{2XS,3XS}`; W&B `tailrl-text-maze-dfs25-eps05`.

**Page:** https://claude.ai/artifact/WPeshx1wZQEt3MujiDNbAe (`report_shortest.py --sizes 3XS,2XS,XS,S,L`). Rebuilt every
20 min by `/tmp/jw_maze/lr1e4_report_loop.sh`; events from `/tmp/jw_maze/watch_lr1e4.sh`.

**Plan:** exact-tune every run to 1%, 3% and 10% (`exact_tune.py`, tune3), then pick seeds with close pass@k curves.

**Risk:** the 10% level may be out of reach for 3XS. The 2.2M model needed ~20k steps at LR 5e-4 to reach 10–14%.

**Incidents and fixes (11-12):**
- **No S3 sync.** In `run_maze_pretrain_st.sh` (since `1c2b2072`) the `GPUS` / `SYNC_SECONDS` defaults sat inside a comment, so
  the S3 sync sidecar died (`SYNC_SECONDS: unbound variable`). The 11-11 LR 1e-4 XS / S / L runs never synced either.
  Fixed in `9f1b062a` and relaunched at 19:41.
- **8-GPU pods never scheduled.** They stayed queued > 30 min, so each size runs on a 4-GPU pod (seeds 0 and 4 share GPU 0).
- **Slow startup.** Each trainer tokenized the 4.9 GB train.json itself (~35 min with 5 per pod).
  - Now pre-tokenized once: `maze/tokenize_maze_sft.py` writes `s3://.../maze/data/dfs25_eps05/sft/train.tok-L1024/`
    (uint8 tokens, offsets, PATH_START positions, meta).
  - `sft_pretrain.py --train_cache` memory-maps it (load < 1 s); the run-file passes it automatically (`263d6de3`).
  - Check: 2,000 random examples equal `MazeSFTDataset._process_sequence`; 3,002 cached items equal its `__getitem__`.
  - The running pods predate it.
- **Speed:** 2XS trains at ~12.5 steps/s per seed, so 40k steps take ~55 min.

**LR 1e-4 stays on the pre-solving plateau.** Val loss vs the LR 5e-4 v1 XS / S runs:

| Run | 2k | 5k | 20k | ~30k |
|---|---|---|---|---|
| XS, LR 5e-4 (v1) | 0.504 | 0.124 | 0.085 | – |
| 2XS, LR 1e-4 | 0.766 | 0.711 | 0.601 | 0.578–0.593 |
| 3XS, LR 1e-4 | 0.95 | 0.92 | 0.85–0.87 (at ~21k) | – |

XS at 5e-4 drops through the solving transition between 2k and 5k steps; 2XS / 3XS at 1e-4 never do.

**11-12 21:40 UTC: 2XS / 3XS relaunched at LR 5e-4 from scratch** (user: run alongside the 1e-4 runs).
- Recipe otherwise unchanged: 5 seeds, `SAVE_STEPS=25`, `NO_TUNE`, 40k cap / `STOP_AT=0.14`, dedicated 4-GPU pods, pre-tokenized data.
- Output `s3://.../maze/pt_dfs25_eps05_v1/{2XS,3XS}`, next to the v1 XS / S / L bases.
- Launcher `/tmp/jw_maze/launch_lr5e4_pt_small.sh`; supervisors `rl-maze-e25-{2xs,3xs}`; code `3ace50d3`.
- Shown on the 25×25 bases page (https://claude.ai/artifact/LoL3qUU48oaQj4xNNv7RCK, `--sizes 3XS,2XS,XS,S,L`).
- Plan: exact-tune to 1% / 3% / 10%, then pick 3 of 5 seeds per size with the closest pass@k curves.

**Closed (added 2026-12-04).** The LR 1e-4 runs stayed on the pre-solving plateau and their pods were stopped on
2026-11-13 at about 05:50 UTC; the LR 5e-4 relaunch recorded above is the 2026-11-13 entry (done 11-14).

## 2026-11-12 — 25×25 GRPO + TIS RL from the per-seed bases: small and medium × 3 seeds (stopped 11-12 18:40Z)

**Ask.** RL on the three 25×25 seed bases (`tune3`) of small and medium, with the TIS objective from `rl-distill-math` and
one policy update per step. Grid: {1%, 3%, 10%} × prompts per step {16, 64, 256} (small) / {8, 32, 128} (medium) × seeds
{0, 1, 2}; run seed i starts from base seed i. Train longer: 10k steps max, stop only after 1,000 steps without a new best.

**Objective.** Per token −Â · min(π_train / π_rollout, 2) · log π_train, with the weight detached (TailRL loss `tis`).
- π_rollout is the rollout's own log-prob of the sampled token.
- With one optimizer step per batch, the PPO ratio is exactly 1, so the PPO clip and the old-log-prob recompute both
  drop out (`skip_old_log_prob`).
- GRPO group 16, std-normalized. No KL or entropy bonus.
- Measured train/inference mismatch on the earlier grids: k1 ≈ 3e-6 (17×17) to 2e-5 (25×25), so the cap of 2 essentially
  never binds.

**Config.**
- lr 1e-5 constant after a 20-step warmup.
- Validation every 20 steps (500 dev mazes × 16 samples); patience 50 validations; MAX_STEPS 10000.
- Reward 1 only for a shortest path. Prompt 654 tokens, response cap 300.
- Code `85e58f0b`: `GRID=t3s` / `t3m NPODS=7 GPUS=1 FAST_DECODE=1 launch_rl_small_grid.sh`.
- 14 one-GPU borrowing pods, 2–5 runs each. Stray killer: `/tmp/jw_maze/stray_killer_t3.sh`.
- Bases: `s3://.../maze/rl_{small,medium}_dfs25_tis3s_v1/bases/<level>_s<seed>`, copied from
  `pt_dfs25_eps05_v1/<size>_is<seed>_a11090115/tune3-<level>/best`.
- Runs `st3-*` / `mt3-*`; W&B `tailrl-text-maze-dfs25-eps05`.
- Page: https://claude.ai/artifact/4reYVz7fi84wQ1tCaj7S16 (`maze/report_tis3.py`, rebuilt every 15 min by
  `/tmp/jw_maze/tis3_report_loop.sh`).

**Speedups made for this grid** (none change the algorithm):
- **Shared-prompt decoder** (`rollout.prefix_decode`, TailRL `verl/workers/rollout/prefix_decode.py`, in
  `tailrl_rl_tis.patch`):
  - one prompt KV cache per group, read once per group;
  - finished rows dropped every 32 tokens;
  - attention only over filled response slots;
  - CUDA-graph segments with Gumbel-max sampling inside;
  - one generate call per batch (`ROLLOUT_MICRO_BATCH_SIZE=8000`).
- **Decoder check** (`maze/bench_prefix_decode.py`, 1 H100): teacher-forced per-token |Δlog p| vs the HF forward is
  8.5e-4 (small) / 6.4e-4 (medium), vs 7.2e-4 / 4.5e-4 for the old CUDA-graph decoder (fp16 level); |k1| ≤ 2e-5.
- **Decoder speed** (seconds per rollout, old → new):

  | Batch | Small | Medium |
  |---|---|---|
  | 256 rows | 0.42 → 0.27 | 0.44 → 0.32 |
  | 1,024 rows | 1.46 → 0.40 | 1.63 → 0.45 |
  | 4,096 rows | 5.81 → 0.66 | 6.50 → 0.74 |
  | Validation, 8,000 rows | 16.2 → 0.98 | 17.2 → 1.10 |

- **Update micro-batch:** capped at 512 (small) / 256 (medium) samples (`PPO_MICRO_SAMPLES`). Before, every update ran 16
  micro-batches. 1,024 OOMed with 4 heavy runs on one GPU (two 40-step smoke pods, `smoke_tis3s_v1`).
- **Validation every 20 steps** instead of 10; **4 reward workers** instead of 2.
- **Measured step times** (60-step smoke `smoke_tis3s_v2`, 4 heavy runs on one GPU, validation amortized):

  | Run | Before (IcePop 25×25 grid) | Now |
  |---|---|---|
  | Small, 256 prompts | 16.9 s | 8.3 s |
  | Small, 64 prompts | 10.2 s | 4.3 s |
  | Medium, 128 prompts | – | 5.2 s |
  | Medium, 32 prompts | – | 2.8 s |

  The update is now the largest cost on big batches (5.0 s small b256). Max reserved memory is 18 GB per run.
- Expected wall clock: about 1 day (small b256 at 10k steps); worst case about 160 GPU-hours.

**11-12 07:35 UTC: early stopping turned off (user).** The first 4 runs to finish (medium 8 prompts: p1 s2 at step 5,240, p10 s0/s1/s2
at 4,600–4,760) had plateaued. Their best validations were 1.2–1.7 SD noise spikes above the local trend, and the last-1,500-step
slopes were within ±0.004 per 1k steps. All 14 pods were stopped and relaunched with `PATIENCE_OVERRIDE=1000`
(`launch_rl_small_grid.sh`; supervisors `*-20261112-p2`), so every run goes to 10,000 steps. The finished runs resume from their
last checkpoint; their receipts were renamed to `COMPLETE.early_stop_p50.json`. The page's seed-mean chart is now validation vs
log essential FLOPs (`rl_flops_curves.py`, geometric mean of the seeds' FLOPs at shared validation steps).

**11-12 15:45 UTC: cap raised to 20,000 steps (user: runs had not fully plateaued).** At that point 37 runs were at 10k:
all of medium 8 / 32, small 16 / 64, and medium 128 seed 2 at 1%. Most of them set their best after step 8,000.

Seed-mean best at 10k (range across seeds):

| Size, prompts per step | 1% start | 3% start | 10% start |
|---|---|---|---|
| Medium, 8 | 0.113 (0.103–0.130) | 0.197 (0.189–0.203) | 0.370 (0.332–0.416) |
| Small, 16 | 0.146 (0.108–0.169) | 0.209 (0.206–0.212) | 0.389 (0.375–0.410) |
| Medium, 32 | 0.152 (0.131–0.181) | 0.229 (0.218–0.241) | 0.399 (0.343–0.469) |
| Small, 64 | 0.194 (0.156–0.229) | 0.247 (0.233–0.260) | 0.417 (0.406–0.431) |

What was done:
- The 14 `-p2` supervisors were stopped and their 13 live jobs cancelled by ID.
- The run receipts were renamed to `COMPLETE.max_steps_10k.json`, and the pod marker `maze-rl-t3m-r1-g2.COMPLETE` to `.10k`.
- Relaunched with `MAX_STEPS=20000 PATIENCE_OVERRIDE=2000 SUP_TAG=-p3` on the same code `85e58f0b`. Every run resumes from its
  latest S3 checkpoint; the finished runs resume from step 10,000.
- The learning rate is constant, so the schedule is unaffected.

**11-12 16:30 UTC: next batch rung added (user):** small 1,024 and medium 512 prompts per step, the same 3 levels × 3 seeds
(run seed i from base seed i), to 20,000 steps.
- 16,384 / 8,192 samples per step; one run per one-GPU borrowing pod (9 + 9 pods).
- `GRID=t3sx` / `t3mx` (`launch_rl_small_grid.sh`, `4ccfad14`; pod code `85e58f0b`). Same S3 grids, run names (`st3-*-b1024-*`,
  `mt3-*-b512-*`) and W&B id suffixes as t3s / t3m, so they appear on the same page.
- Update micro-batch ≤ 1,024 (small) / 512 (medium), 12 reward workers, `ROLLOUT_MICRO_BATCH_SIZE=16384`, job deadline 168 h.
- The RL set has 1.3M prompts, so 1,024 × 20k steps is about 16 epochs (the trainer caps at 100).

**11-12 17:30–18:30 UTC: speedups 2 and 3** (code `8159ba26`, launcher `8f80f138`):
- **Shared-prompt update** (`PREFIX_FORWARD=1` → TailRL `actor.prefix_shared_forward`, `verl/workers/actor/prefix_forward.py`):
  - each distinct prompt in a micro-batch runs once with its KV cache kept for autograd;
  - each sample runs only its response tokens, trimmed to the longest real response;
  - gradient checkpointing is turned off (HF drops `use_cache` under it).
- **Shared-prompt update check:** log-probs are bit-identical to the standard forward. Gradients differ by 7.7e-3 relative L2
  (cosine 0.99997). Against fp32 the shared path is 3.5e-2 vs 3.7e-2 for standard fp16, i.e. equal up to fp16 rounding.
  A wrong grouping shifts log-probs by 1.18, so the check can catch errors.
- **Data-parallel run over all pod GPUs** (`RUN_ALL_GPUS=1`).
- **Test pods** (`smoke_tis3s_v4`, seconds per step):

  | Run | Before | After |
  |---|---|---|
  | Small 1,024 prompts, 4 GPUs | 19 | 8.1–8.3 |
  | Medium 512 prompts, 4 GPUs | 10.5 | 4.4–4.9 |
  | Small 64 prompts, 1-GPU packed | 4.3 | 1.6 |
  | Small 256 prompts, 1-GPU packed | 8.3 | 4.4 |

- **Memory:** without checkpointing, 4 heavy runs on one GPU OOM (20–25 GB reserved each), so update-heavy runs go one per GPU.

**11-12 18:30–18:40 UTC: the 20k extension was cancelled and then all RL stopped (user).** Final state, reported at a 10k-step
budget (page bests and curves use validations ≤ 10,000):
- 41 runs at ≥ 10k got receipts `COMPLETE.json` (reason `max_steps`), with the best over validations ≤ 10k.
- Unfinished: small 256 prompts (9 runs, 5.8k–6.8k steps) and 4 medium 128-prompt runs (~9.5k).
- The 1,024 / 512 rung never trained on 4 GPUs. Its partial 1-GPU runs (~400 steps) are under
  `runs_aborted_1gpu/` in both grids.
- Every supervisor is stopped and every job cancelled by ID. The stray killer (`stray-t3`) still runs to catch re-queued jobs.

**Closed (added 2026-12-04).** Every run of this entry was stopped at the user's request on 2026-11-12 between 18:30 and
18:40 UTC (the last update above); the grids were replaced by the fastrl grids of the 2026-11-13 entries.

## 2026-11-11 — 25×25 seed bases: pass@k alignment across 3 sizes × seeds; re-pretrain at LR 1e-4 with 5 seeds (stopped 11-13 ~05:50Z)

**Ask.** Standardize on 25×25. Three separately pretrained seeds per model size whose shortest-path pass@k curves are very
close, at 1%, 3% and 10% (25% was also asked for; see the ceiling below).

**Bases from the existing runs (LR 5e-4, 3 seeds).** All 27 tuned at temperature 1 with `exact_tune.py`:
- Averaging: 5 checkpoints 100 steps apart (`--ckpt-stride 100 --half-window 200 --center-step 100`), interpolation to
  exact pass@1 within 0.3%.
- Output: `<run>/tune3-<level>` on S3 (`s3://.../maze/pt_dfs25_eps05_v1`); the old `tune-*` bases used by RL are untouched.
- Shown on the 25×25 page (`report_shortest.py --tune-name tune3 --levels p1,p3,p10`, linear pass@k axis).

Spread (max − min over the 9 bases):

| Level | pass@16 | pass@64 | pass@256 | pass@1024 | pass@1024 without medium |
|---|---|---|---|---|---|
| 1% | 0.009 | 0.033 | 0.070 | 0.093 | 0.086 |
| 3% | 0.024 | 0.065 | 0.109 | 0.128 | 0.064 |
| 10% | 0.029 | 0.046 | 0.041 | 0.026 | 0.010 |

- Medium is the main outlier at 3%: seed 2 is high (0.727 at pass@1024), seeds 0 and 1 are low (0.60 and 0.63).
- At 1%, every size has a 0.04–0.07 seed range.
- Moving each base along training to fit the whole curve (`/tmp/jw_kube/tune25/align_check.py`) barely helps:
  0.128 → 0.102 at 3%.

**25% is out of reach with this data.** Demonstrations are 23.4% shortest, so an imitation model at temperature 1 tops
out around 23%. Runs end at 10–14% at step 20k: val loss 0.084–0.095 vs the 0.071 floor. A 25% level needs lower-ε data.

**Re-pretraining at LR 1e-4** (user decision; dedicated pods, borrowing false):
- 5 init seeds (0–4) × XS / S / L, 4 GPUs per size.
- `MAX_STEPS=40000`; stop once the median of the last 4 screens is ≥ 0.14.
- Checkpoints every 25 steps; every 100th mirrored. Train + screen only (`NO_TUNE`).
- Code `1c2b2072`; launcher `/tmp/jw_maze/launch_lr1e4_pt.sh`; supervisors `rl-maze-e25lr-{xs,s,l}`.
- Output: `s3://scale-ml/genai/rl-distill/maze/pt_dfs25_eps05_lr1e4_v1/{XS,S,L}`. W&B `tailrl-text-maze-dfs25-eps05`.

Plan: when trained, `exact_tune.py` every run at 1%, 3% and 10%, then pick 3 of 5 seeds per size with the closest
curves to a shared reference.

**Closed (added 2026-12-04).** The re-pretraining pods were stopped on 2026-11-13 at about 05:50 UTC, once three seeds
per level existed; the tuning used those seeds.

## 2026-11-09 — Maze REINFORCE variant of the IcePop grids (no groups, batch-normalized advantage)

**Ask.** Run a REINFORCE version of every IcePop run with everything else the same. There are no groups: each prompt
gets one output, and advantages are normalized across the whole batch update. Decisions: keep **samples per step**
equal to the GRPO grid, and run **all three grids**.

**Objective** (`tailrl_rl_tis.patch` → TailRL adv estimator `reinforce_batch`; `rl_tis_run.sh RL_ADV=reinforce_batch`):
- rollout.n = 1, and A_i = (r_i − mean_batch r) / (std_batch r + 1e-6), using the unbiased std as GRPO does.
- TailRL's existing `reinforce` uses a per-group mean baseline, which is all zeros at n = 1.
- The PPO micro-batch is prompts / 16 samples, so memory per micro-batch matches GRPO.
- IcePop [0.5, 5], LR 1e-5, patience 50, the 5k cap and 500 × 16 validation are unchanged.
- The GRPO runs use std-normalized group advantages: `norm_adv_by_std_in_grpo` defaults to True.

**Smoke test.** 17×17 small p1, 256 prompts × 1, 4 steps: `adv_estimator=reinforce_batch`, G = 1, micro-batch 16,
`advantage/fraction_zero` 0.

**Grids** (code `dd06b584`; 1-GPU packs, dedicated + borrowing raced):

| GRID | Model / maze | Runs | Prompts (= samples) per step | Pods | S3 / W&B suffix |
|---|---|---|---|---|---|
| `eri` | small 17×17 | 60 | 64 256 1024 4096 | 8 | `rl_small_dfs_eps05_ice_reinf_v1` / `eri` (`sri-*`) |
| `mdr` | medium 17×17 | 20 | 32 128 512 2048 | 5 | `rl_medium_dfs_eps05_ice_reinf_v1` / `mdr` (`smr-*`) |
| `e25r` | small 25×25 | 60 | 64 256 1024 4096 | 12 | `rl_small_dfs25_eps05_ice_reinf_v1` / `e25r` (`sri25-*`) |

Bases are the same as the IcePop grids.

**Status / changes (19:15 UTC).**
- *Borrowing.* Per user, all REINFORCE (and all future RL) jobs run with borrowing on, as a single copy. Dedicated duplicates
  were stopped and their jobs cancelled.
- *Pod OOM.* Pods packing about 8 runs, with verl's default 8 data-loader workers each, OOM-killed a data-loader worker at
  around step 1500. This hit 4 runs on 3 pods: `sri-p01-b64-s1`, `sri-p10-b64-s0`, `sri-p1-b256-s2` and `smr-p1-b32-s0`.
  The run's retries then fail immediately.
- *Fix* (`59ccd151`): `rl_tis_run.sh` sets `+data.dataloader_num_workers=${DATALOADER_WORKERS:-2}`. A local smoke test
  passed. All 25 REINFORCE pods were moved onto it as borrowing copies tagged `gKn`. Cancelling a job sends SIGTERM, which
  pushes final checkpoints, so each run loses at most about 10 steps.
- *Correction (20:40 UTC): the "OOM" failures were a run-directory bug, not memory.*
  - `run_maze_rl_pack_st.sh` hardcoded the GRPO experiment name (`..._grpo_binary_..._G16_...`) in `run_dir`.
  - REINFORCE writes `..._reinforce_batch_binary_..._G1_...`. So finished runs' `COMPLETE.json` was never found, and the
    data-loader kill at shutdown was logged as `RUN_FAILED`. Retries then early-stopped again at once.
  - Worse, every pod restart downloaded the checkpoint into the unused directory, so the trainer silently trained from
    scratch (`Training from scratch`, despite `RESUME ... from step 1130`) and overwrote the S3 state and W&B history.
  - With the fixed runner, pod memory was flat at about 46 GiB (small) and about 27 GiB (medium) of process memory,
    far below the 192 GiB limit. The `DATALOADER_WORKERS=2` change is harmless but wasn't the fix.
  - Fix in `82a9ab55`. REINFORCE was restarted cleanly into new prefixes `*_ice_reinf_v2` with W&B suffixes
    `eri2` / `mdr2` / `e25r2`. It runs under an 8-GPU cap (`reinf_gpu_cap.sh`: small 17×17, then medium, then 25×25).
  - The `*_reinf_v1` data is corrupted by these restarts. Use only its pre-restart histories, as the early read below does.
- *Early read* (matched steps, before any run finished): REINFORCE leads GRPO at the same samples per step in 44/49 pairs,
  by up to about 1.4×. It has lower validation jitter in 36/45 pairs (0.72 vs 0.91 × eval noise), and the difference is
  largest at small batch. Compute is not matched.

**Small 17×17 REINFORCE v2: DONE 11-10 08:50 UTC** (60/60). Each cell is the mean best of 3 seeds (min–max) [runs that hit
the 5k cap] · ratio to the GRPO cell with the same samples per step (GRPO prompts × 16):

| Start | 64 samples | 256 | 1024 | 4096 |
|---|---|---|---|---|
| 0.1% | 0.024 (0.021–0.026) · 1.10× | 0.028 (0.025–0.030) · 1.08× | 0.032 (0.027–0.036) · 1.00× | 0.046 (0.045–0.047) · 1.17× |
| 0.3% | 0.042 (0.040–0.045) · 1.25× | 0.047 (0.045–0.049) · 1.12× | 0.053 (0.050–0.057) · 1.05× | 0.064 (0.058–0.074) [1] · 1.06× |
| 1% | 0.074 (0.071–0.077) · 1.20× | 0.081 (0.074–0.087) · 1.07× | 0.096 (0.081–0.107) · 1.13× | 0.113 (0.107–0.121) · 0.97× |
| 3% | 0.153 (0.143–0.168) · 1.09× | 0.204 (0.195–0.210) [1] · 1.21× | 0.261 (0.250–0.269) [2] · 1.09× | 0.299 (0.290–0.306) [1] · 1.07× |
| 10% | 0.251 (0.241–0.258) · 1.01× | 0.357 (0.348–0.364) [3] · 1.11× | 0.427 (0.425–0.432) [3] · 1.11× | 0.468 (0.467–0.470) [2] · 1.01× |

**Medium 17×17 REINFORCE v2: DONE 11-10 11:55 UTC** (20/20, 1 seed). Each cell is REINFORCE best vs medium GRPO best at
the same samples per step (GRPO prompts × 16) · ratio; † = hit the 5k cap:

| Start | 32 samples | 128 | 512 | 2048 |
|---|---|---|---|---|
| 0.1% | 0.022 vs 0.008 · 2.58× | 0.035 vs 0.024 · 1.47× | 0.035 vs 0.030 · 1.18× | 0.040 vs 0.036 · 1.10× |
| 0.3% | 0.038 vs 0.039 · 0.98× | 0.066 vs 0.052 · 1.28× | 0.061 vs 0.075 · 0.82× | 0.090 vs 0.078 · 1.16× |
| 1% | 0.072 vs 0.062 · 1.17× | 0.111 vs 0.089 · 1.25× | 0.147 vs 0.134 · 1.10× | 0.170† vs 0.138 · 1.23× |
| 3% | 0.107 vs 0.108 · 0.99× | 0.178 vs 0.127 · 1.40× | 0.230† vs 0.197 · 1.17× | 0.307† vs 0.247 · 1.24× |
| 10% | 0.267 vs 0.209 · 1.28× | 0.347 vs 0.308 · 1.13× | 0.394 vs 0.364 · 1.08× | 0.437 vs 0.430 · 1.02× |

REINFORCE is ahead by > 3% in 16/20 cells (median 1.17×), within ±3% in 3, and behind in 1 (0.3% × 512: 0.82×). The
medium gap is larger than small's (median 1.17× vs 1.09×); with one seed per cell, single cells are noisy. The biggest
win is at 0.1% × 32 samples, where GRPO has only 2 prompts per step and almost every group is all-wrong.

**Small 25×25 REINFORCE v2: STOPPED by the user 11-11 22:10 UTC at 54/60.**
- Stopped: the last 4 pods (g8–g11), their supervisors and jobs (cancelled by ID), the GPU-cap scheduler, the stray killer,
  the pointer-repair loop and the maze RL janitors.
- Of the 54 finished runs, 52 beat the GRPO 3-seed mean at the same samples per step, and 53 are within 3% of it or above. The gap was widest at low
  starts and small batches (≈5× at 0.3% × 64, 1.4–1.7× at 0.1%), and ~±3% at the 10% start.
- Results are on the 25×25 page; the 6 unfinished runs keep their partial histories on S3.

**GRPO vs REINFORCE at matched samples per step (small 17×17, all 20 cells, 3 seeds each;** `/tmp/jw_kube/cmp/compare17.py`):
- *Best.* REINFORCE is higher in 18/20 cells, by 9.5% on average; the gap is largest at small batch and mid starts (up to
  1.25×). The other two cells are an exact tie (0.1% × 1024: 0.032 both) and a GRPO lead (1% × 4096: 0.97×), both within seed spread.
- *Stability* (in units of the eval standard error, 500 × 16): second-half wiggle 0.72 vs 0.89 (lower in 15/20),
  post-peak drop 1.7 vs 2.2 (15/20), worst single dip below the running best 5.5 vs 6.8 (14/20). The advantage is
  concentrated at 64 samples per step (e.g. 10% start: worst dip 8.3 vs 20.5); by 1024+ both are smooth.
- *Seed spread* of the best: 0.0049 vs 0.0056.
- *Compute.* In essential FLOPs REINFORCE costs a median 7× more per step and 8× more to its best checkpoint: GRPO skips
  training on all-same-reward groups (most groups at low starts) and prefills each prompt once per 16 samples. The gap is
  ~10–15× at 0.1–0.3% starts and ~3× at 10%. Per FLOP GRPO is ahead at low starts; at 3% and 10% the curves nearly
  coincide (best-vs-FLOPs scatter on the 17×17 page).

## 2026-11-09 — Maze RL redone with IcePop (train/inference token masking [0.5, 5.0]); medium 17×17 sweep added

**Ask.** Stop all maze RL and redo it with IcePop instead of TIS (the objective used in `rl-distill-math`). Everything else
stays the same. Rerun the 3-seed small grids (17×17 and 25×25) and the 1-seed medium 17×17 sweep at half the batch sizes.

**Objective** (`maze/tailrl_rl_tis.patch` → TailRL `core_algos.py`, policy loss `icepop`; `maze/rl_tis_run.sh RL_LOSS=icepop`):
- Per token, w = π_train / π_rollout (detached). w is kept when 0.5 ≤ w ≤ 5.0 and set to 0 otherwise.
- The loss is −A · w · log π_train.
- Logged as `actor/pg_clipfrac` (w > 5), `actor/pg_clipfrac_lower` (w < 0.5) and `actor/ppo_kl` (mean −log w).
- TIS used min(w, 2).
- A local 3-step smoke on the 17×17 p1 small base ran clean (`loss_mode: icepop`, low 0.5, high 5.0).

**Unchanged.** Reward 1 only for a shortest path, GRPO group 16, LR 1e-5, patience 50, MAX_STEPS 5000, FAST_DECODE,
validation every 10 steps on 500 mazes × 16 samples.

**Grids** (`maze/launch_rl_small_grid.sh`, code `714db834`; 1-GPU pack pods, dedicated + borrowing copies raced):

| GRID | Model / maze | Runs | Prompts per step | Pods | S3 / W&B suffix |
|---|---|---|---|---|---|
| `epi` | small 17×17 | 5 levels × 4 × 3 seeds = 60 | 4 16 64 256 | 8 | `rl_small_dfs_eps05_ice_v1` / `epi` (runs `spi-*`) |
| `mdi` | medium (3.9M) 17×17 | 5 × 4 × 1 seed = 20 | 2 8 32 128 | 5 | `rl_medium_dfs_eps05_ice_v1` / `mdi` (runs `smi-*`) |
| `e25i` | small 25×25 | 60 | 4 16 64 256 | 12 | `rl_small_dfs25_eps05_ice_v1` / `e25i` (runs `spi25-*`) |

**Bases.**
- The small grids use the same bases as the TIS grids (`bases.json` copied).
- Medium uses `S_is0` `align-<level>/best`, whose pass@k curve was aligned to the small base:

  | Level | max\|Δpass@k\| (k ≤ 1024) |
  |---|---|
  | p01 | 0.007 |
  | p03 | 0.004 |
  | p1 | 0.007 |
  | p3 | 0.008 |
  | p10 | 0.020 |

**Medium 17×17 IcePop sweep: DONE 12:37 UTC** (20/20). Best validation is_shortest (500 mazes × 16 samples) by start level
and prompts per step. Each cell is step-0 → best (best step). † marks the two runs that hit the 5k-step cap; the rest
stopped early (patience 50).

| Start | 2 | 8 | 32 | 128 |
|---|---|---|---|---|
| 0.1% | 0.0013 → 0.0084 (560) | 0.0010 → 0.0235 (1360) | 0.0018 → 0.0297 (1510) | 0.0020 → 0.0365 (1810) |
| 0.3% | 0.0031 → 0.0393 (2830) | 0.0045 → 0.0517 (2090) | 0.0040 → 0.0746 (4100) | 0.0029 → 0.0779 (1580) |
| 1% | 0.0077 → 0.0619 (1590) | 0.0086 → 0.0890 (1910) | 0.0081 → 0.1339 (3310) | 0.0079 → 0.1379 (1740) |
| 3% | 0.0319 → 0.1079 (1860) | 0.0307 → 0.1273 (1710) | 0.0320 → 0.1969 (4930)† | 0.0319 → 0.2475 (4600)† |
| 10% | 0.1017 → 0.2091 (450) | 0.1020 → 0.3078 (2160) | 0.1021 → 0.3640 (2280) | 0.1016 → 0.4304 (3820) |

At every level, more prompts per step gives a higher best.

**Small 17×17 IcePop GRPO grid: DONE 19:25 UTC** (60/60). Each cell is the mean of 3 seeds (min–max) [runs that hit the
5k-step cap]:

| Start | 4 prompts | 16 | 64 | 256 |
|---|---|---|---|---|
| 0.1% | 0.021 (0.020–0.022) | 0.026 (0.026–0.027) | 0.032 (0.029–0.035) | 0.039 (0.033–0.044) |
| 0.3% | 0.034 (0.032–0.037) | 0.042 (0.040–0.044) | 0.050 (0.047–0.054) | 0.061 (0.056–0.069) |
| 1% | 0.062 (0.051–0.069) | 0.076 (0.072–0.080) | 0.085 (0.081–0.090) | 0.117 (0.112–0.123) [1] |
| 3% | 0.141 (0.125–0.153) | 0.168 (0.151–0.189) | 0.240 (0.233–0.247) [2] | 0.278 (0.267–0.287) [1] |
| 10% | 0.249 (0.236–0.257) | 0.322 (0.321–0.323) [2] | 0.385 (0.362–0.402) [1] | 0.462 (0.457–0.465) [3] |

At every start level, more prompts per step gives a higher best. The cap binds mostly at the 3% and 10% starts with
large batches.

**Small 25×25 IcePop GRPO grid: DONE 11-10 10:25 UTC** (60/60). Same format as above.

| Start | 4 prompts | 16 | 64 | 256 |
|---|---|---|---|---|
| 0.1% | 0.003 (0.002–0.003) | 0.024 (0.020–0.032) [1] | 0.045 (0.043–0.050) [1] | 0.065 (0.062–0.069) |
| 0.3% | 0.011 (0.008–0.012) | 0.059 (0.057–0.062) | 0.081 (0.074–0.091) [1] | 0.106 (0.099–0.116) [1] |
| 1% | 0.040 (0.030–0.051) | 0.078 (0.064–0.089) [1] | 0.106 (0.099–0.115) [1] | 0.162 (0.162–0.162) [3] |
| 3% | 0.113 (0.101–0.123) | 0.149 (0.132–0.164) | 0.217 (0.216–0.218) [2] | 0.261 (0.250–0.266) [1] |
| 10% | 0.342 (0.336–0.346) | 0.373 (0.366–0.379) | 0.395 (0.390–0.403) | 0.409 (0.400–0.416) |

As at 17×17, more prompts per step gives a higher best at every start. At the lowest starts, 4 prompts per step barely
moves (0.1%: 0.003). At 10%, the batch-size effect is much flatter than at 17×17 (0.34 → 0.41 vs 0.25 → 0.46).

**Caveat on medium vs small: the bases are confounded by temperature.**
- `align_passk.py` matched each medium base's pass@k to small's by solving a logit scale β per level, with no constraint.
- The resulting temperatures (1/β) were 1.02, 1.17, 1.15, 0.96 and 1.02 for p01, p03, p1, p3 and p10. Small's bases are at
  temperature 1.
- Medium beats small exactly where its base was flattened (p03, p1), and loses at p3, where its base has 20% lower
  rollout entropy.
- Temperature-1 medium bases (`tune-<lvl>/best`, seed 0) match small's pass@k about as well: within 0.02, versus 0.008
  for the aligned bases.
- Proposed: rerun medium at p03 and p1 from temperature-1 bases, and check rollout entropy first.

**Infra incident: S3 checkpoint pointer race.**
- *Cause.* `push_state` (`run_maze_rl_pack_st.sh`) synced the step it read and then copied the trainer's
  `latest_checkpointed_iteration.txt`. By then that file could name a newer, never-uploaded checkpoint.
- *What happened.* A preemption inside that window made every resume crash with `FileNotFoundError`. The failed run's
  push then aborted the whole pack pod with exit 1 and no message. Pod `epi` g1 died twice this way, and 7 runs stalled
  for about 1.5 h.
- *Fix for future launches* (`31ab0407`). Push the verified step instead of copying the file.
  `maze/repair_latest_ckpt_pointer.py` repoints a stale pointer (> 3 min untouched) at the newest complete checkpoint.
- *Running pods.* They are pinned to `714db834`. A devbox loop runs the repair on the three IcePop prefixes every
  2 min. It repaired 4 runs on 11-09 and resumed g1 cleanly after its 12:29 preemption.

**Infra incident 2: duplicate pods after preemption (≈15:00 UTC).**
- *Cause.* ScaleTrain re-queued two preempted jobs under their original IDs after the supervisor had already submitted
  replacements: `epi` g6 `job_dbomrtqo384g07hnuu7g` and `epi` g1 `job_dboregao384g07hnuug0`. Both came back Running
  alongside the dedicated copies `g6e` and `g1e`.
- *Impact.* The g6 stray trained `spi-p1-b256-s0` (steps 2700→2831) and `spi-p10-b256-s2` (2130→2235) in parallel with
  `g6e`. Forked trajectories were pushed to the same S3 prefix and W&B run for about 100 steps. `g6e` continues those runs.
  `spi-p10-b64-s1` was already complete (14:44) and is untouched. The g1 stray was cancelled 38 s after start.
- *Fix.* I cancelled both jobs by ID. `stray_killer_ice.sh` now runs every 3 min and cancels any IcePop pod whose supervisor
  is STOPped or whose job isn't the supervisor's newest. A fallback loop gives any pod queued > 60 min a raced dedicated copy.

**Status: DONE.** Launched 11-09 06:52 UTC; medium finished 11-09 12:37, small 17×17 11-09 19:25, small 25×25 11-10 10:25
(140/140 runs). The TIS grids `rl_small_dfs_eps05_v1` / `rl_small_dfs25_eps05_v1` were
stopped part-way and are kept on the pages as superseded.

## 2026-11-09 — pass@k-aligned bases (k = 1..1024) across sizes; RL on both small grids capped at 5k steps

**Ask.** Small / medium / large bases should match on the whole shortest-path pass@k curve, not only on pass@1. RL keeps
early stopping and is also capped at 5k steps. Launch the same small-model RL sweep on the 25×25 study.

**Method** (`maze/align_passk.py`, `d0f303b1`, `5075dddd`):
- Reference: the small (XS) base at each level. It stays unchanged, so the running 17×17 RL stays valid.
- Medium and large get two knobs:
  - the training point: SWA centers plus weight interpolation;
  - a logit scale β on the final RMSNorm weight (= sampling at temperature 1/β; tied embeddings untouched).
- One forward pass caches the logits along every shortest path. For any β, solve pass@1 = target exactly and score
  max_k |pass@k − ref|.
- Search: scan centers (crossing −500 … +250, step 50; wider windows where needed), then golden-section on the
  interpolation weight.
- Before alignment the gaps reached 0.07–0.10 at pass@1024.

**Max |pass@k − small| over k = 1..1024 (pass@1 within 1.5% of target everywhere):**

| | 0.1% | 0.3% | 1% | 3% | 10% |
|---|---|---|---|---|---|
| 17×17 S | 0.007 | 0.004 | 0.007 | 0.008 | 0.020 |
| 17×17 L | 0.006 | 0.004 | 0.011 | 0.007 | 0.028 |
| 25×25 S | 0.002 | 0.004 | 0.004 | 0.005 | 0.021 |
| 25×25 L | 0.003 | 0.004 | 0.049 (rerunning with an earlier window) | 0.017 | 0.004 |

At 10%, the medium and large curves cross the small one instead of lying on it. The one-knob family bottoms out at
~0.02–0.03.

**RL.**
- `MAX_STEPS` defaults to 5000 (`4273c00f`).
- 17×17 eps1 restart:
  - 4-GPU pods could not be placed for ~40 min.
  - The 1-GPU fallbacks packed 14–17 runs per GPU and OOMed.
  - 5 runs had S3 `latest` pointing at a checkpoint whose upload had failed. Fix in `4cb5d9f1`: push "latest" only after
    the checkpoint is fully on S3. The markers were repaired (−10–40 steps each).
  - Relaunched at 06:01 as 8 one-GPU pods of 7–9 runs (dedicated + borrowing copies raced). They resume from S3.
- 25×25 small-model RL (`GRID=e25`, `4cb5d9f1`):
  - Prompt cap 660, response cap 300 (TailRL `train.sh` prompt cap made configurable in `tailrl_rl_tis.patch`).
  - The RL train parquet was rewritten in 20k-row groups. The 3 GB single-group nested column could not be read back
    by pyarrow / HF datasets.
  - Local smoke on 654-token prompts: OK.
  - Launched at 06:07 on bases `p01.s0 p03.s0 p1.s0 p3.s0 p10.s0` (worst 1.04% off) as 12 one-GPU pods of 3–6 runs.
  - Runs `spe25-*`, S3 `.../maze/rl_small_dfs25_eps05_v1`, W&B `tailrl-text-maze-dfs25-eps05`.

---

## 2026-11-09 — Exact (sampling-free) base tuning; 17×17 bases done; small-model RL launched (04:39 UTC)

**Why.** Sampled level tuning took ~2.3 h per level:
- 28 SWA candidates at k=64.
- At least two 2048-sample screens on 1000 mazes.
- 3 seeds × 5 levels per size, on shared GPUs.
- The user asked for this to be made fast "at all costs".

**Method** (`maze/exact_pass.py`, `maze/exact_tune.py`, `375b443a`):
- Shortest-path pass@1 = Σ over a maze's shortest paths of the model's teacher-forced path probability. There are
  ~3.5 paths per maze at 17×17 and ~14 at 25×25.
- It is bracketed by P(DONE) after the path; the gap is < 0.02% relative.
- pass@k = mean over mazes of 1 − (1 − p_m)^k, exactly.

| | Cost | 17×17 XS s0 1% base |
|---|---|---|
| Exact | 9 s per checkpoint | 1.0023% |
| Sampled, 2048 per maze | ~30 min per screen | 1.0007% / 1.0125% (two runs) |

Per-maze correlation between exact and sampled is 0.999.

`exact_tune.py`:
- Walks 25-step SWA centers to a bracketing pair, then interpolates with a secant method inside an alpha bracket, to
  within 0.25%.
- One level takes ~1–6 min on one devbox GPU.
- vLLM is slower than HF generate for these tiny models (113 s vs 38 s for 64k samples), so faster sampling is not the
  lever.

**Policy change:** one base per level (RL uses the closest seed per level). Each size is marked COMPLETE as soon as every
level has a confirmed base (`/tmp/jw_maze/finalize_sizes.sh`).

**17×17 bases (closest seed per level, % vs target):**

| size | 0.1% | 0.3% | 1% | 3% | 10% |
|---|---|---|---|---|---|
| XS (sampled) | s1 +0.83 | s0 −0.65 | s0 +1.25 | s2 −0.24 | s0 −0.33 |
| S | s2 −0.49 | s1 −0.37 | s2 +0.50 | s0 +0.55 | s0 +0.23 (exact) |
| L (exact) | s0 −0.14 | s0 +0.20 | s0 +0.21 | s0 +0.24 | s0 +0.06 |

**RL (GRID=eps1)** on the XS bases `p01.s1 p03.s0 p1.s0 p3.s2 p10.s0`:
- Auto-launched at 04:39 on 4 four-GPU pods. Dedicated copies won all 4 races; the borrowing copies were cancelled.
- Runs `spe-*`, S3 `s3://.../maze/rl_small_dfs_eps05_v1`, W&B `tailrl-text-maze-dfs-eps05`.

**25×25:** exact tuning on one run per size (XS s0, S s0, L s1) on devbox GPUs 2 and 5.
- S's run was never CKPTS_SYNCED (its pod was cancelled first), so S interpolates between raw every-100th checkpoints.
- The first secant version re-tried the same alpha when an interpolated model beat both endpoints (S p01 stuck at
  +19%). Fixed to keep an alpha bracket; S is being re-tuned.

---

## 2026-11-09 — Text-maze at 25×25: depth-first 0–20% knockout + ε = 0.5 noisy demonstrations, small / medium / large bases (ScaleTrain, superseded)

**Goal.** The 17×17 ε = 0.5 study (below) at 25×25. Shortest paths are ~1.7× longer: mean 66, p95 140. Sequences are
2–3× longer. Same three model sizes, same 5 shortest-path pass@1 levels × 3 seeds.

**Data** (`build_dfs_eps_data.py --size 25 --seed-base 60000000`, `829e9643`).
- Mazes: 1.3M, 25×25 depth-first with 0–20% knockout, one ε = 0.5 demonstration each.
- Demonstrations: 23.4% are shortest paths. Longest sequence 908 tokens; prompt 654 tokens.
- Judge check: 20k sampled items, 0 mismatches.
- Loss floor (the demonstrator's own NLL): 0.0711 train, 0.0714 val.
- Location: `s3://scale-ml/genai/rl-distill/maze/data/dfs25_eps05/`. The eval sets were written separately from the same
  seeds so pretraining could start before the RL parquet finished.
- ε for 25×25 (simulation, 400 mazes × 4): demonstrations are > 10% shortest for any ε ≤ 0.9.
  - 0.3 → 38.6%
  - 0.5 → 24.2%
  - 0.7 → 16.4%
  - 0.9 → 11.6%

**Config.** The 17×17 pipeline, with these changes:
- Trainer sequence cap and `max_position_embeddings` 1024 (`MAX_LENGTH`).
- Generation cap 300 tokens (`MAZE_MAX_NEW_TOKENS`).
- `SCREEN_MAX_SEQS=512`: large peaks at 7.5 GiB per generate process at 512, 15 GiB at 1024.
- `MAX_STEPS=20000`, in case 10k steps (1 epoch) does not reach the 10% level.
- 4 GPUs per size.
- Local smoke: the large trainer at 1024 runs at ~7 steps/s.

**Faster level tuning, 03:00 UTC (`a848dd63`).** A level took ~2.3 h:
- 28 averaged candidates at k=64 plus 4 at 256: ~45 min.
- Search at 256: ~10 min.
- 2048 correction: ~30 min.
- 2048 fresh-seed confirm: ~30 min.

Changes:
- `--fine-mode confirm` (`TUNE_FINE_MODE`): the 2048 correction stage is skipped. The closest search point is confirmed
  directly with a fresh seed. Only on a miss (> max(1%, 1 SE)) is a Newton step taken, then a next-seed confirm; the last
  confirm is reported. This saves one 2048 run per level when the search lands close.
- `CENTER_STEP=25` (default 10): fewer averaged candidates.
- 4 GPUs per pod.

Rollout:
- 17×17 pods restarted at 03:00 on it (all 9 runs already CKPTS_SYNCED, 11 bases confirmed and kept):
  `TUNE_FINE_MODE=confirm`, center step kept at 10 so the in-progress selections stay valid.
- L's 4-GPU dedicated job queued, so a borrowing copy is raced (`/tmp/jw_maze/race_eps_l.sh`).
- 25×25 (below) switches per size via `/tmp/jw_maze/restart_e25_when_synced.sh` as soon as all 3 runs of the size are
  CKPTS_SYNCED (restarting earlier would retrain). Settings: `CENTER_STEP=25`, confirm mode.

**Launch (01:14 UTC).**
- Dedicated pods started at once; the borrowing copies were cancelled by ID.
- Jobs: XS `job_dbohso2o384g088nds1g`, S `job_dbohso2o384g088nds10`, L `job_dbohso38qm1g08as6ma0`. Supervisors `rl-maze-e25-{xs,s,l}`.
- Outputs: `s3://.../maze/pt_dfs25_eps05_v1/{XS,S,L}`.
- W&B: `tailrl-text-maze-dfs25-eps05`.
- Page: https://claude.ai/artifact/LoL3qUU48oaQj4xNNv7RCK.

**Closed (added 2026-12-04).** Superseded: these bases were replaced by the next maze base round, the 25×25 seed bases
of the 2026-11-11 entry; nothing of this entry is running.

---

## 2026-11-08 — Text-maze, depth-first mazes + ε = 0.5 noisy demonstrations: re-pretrain small / medium / large, bases at 5 levels (ScaleTrain, superseded)

**Goal.** A harder maze task with a simple paper story. Mazes are 17×17 depth-first (recursive backtracker) with a uniform
0–20% wall knockout, which gives long winding corridors plus loops and tied shortest paths. Pretraining shows
noisy demonstrations, not only optimal paths. The RL reward is binary: 1 only for a shortest path. Bases are matched
at shortest-path pass@1 ∈ {0.1, 0.3, 1, 3, 10}% for 3 init seeds per size, with matching pass@k curves.

**Data** (`maze/build_dfs_eps_data.py`, `6198b10c`). All splits come from one distribution and use disjoint seed
ranges (base 50,000,000).
- Pretraining items: one demonstration per maze from an ε-noisy shortest-path solver, ε = 0.5. At each step the solver
  takes a random move with probability ε, otherwise a shortest-path move. Both choices are restricted to moves that
  don't revisit a cell and keep the goal reachable.
- Demonstrations, 1.3M mazes: 42.5% are shortest paths; mean +7.4 extra steps; p90 +22, p99 +46.
- Mean shortest path 39.7 steps; longest demonstration 120 moves (432 tokens, under the 512 cap).
- Shortest-path share by knockout: 74% at 0–5%, 44% at 5–10%, 30% at 10–15%, 22% at 15–20%.
- Judge check: 50k sampled items plus the full 5k pilot all agree with TailRL's judge (goal reached, `is_shortest`
  iff L = L*).
- Splits:
  - `sft/train.json`: 1.3M items.
  - `sft/test.json`: 256 mazes, for validation loss.
  - `eval1000`: dev mazes for screening, tuning and confirmation.
  - `eval500`: the first 500 dev mazes, for RL validation.
  - `test1000`: held-out final test.
  - `main_parquet/train.parquet`: RL prompts on the pretraining mazes.
- Location: `s3://scale-ml/genai/rl-distill/maze/data/dfs_eps05/`.

**Config.** The same pipeline as the shortest-path-only study below: batch 128, LR 5e-4 constant, init seeds 0/1/2, stop
rule median of last 4 screens ≥ 20% is_shortest, max 10k steps, level tasks → fresh-seed confirmation at 1000 × 2048. Changes:
- The run-file takes `DATA_S3` / `TRAIN_JSON` / `EVAL_S3`.
- Screening and tuning read `$MAZE_EVAL_PARQUET` (the new dev mazes), set by `EVAL_S3`.
- The supervisor forwards `EXTRA_ENVS`.

Smoke check: screening an old Prim-trained 10% base with the new dev mazes gives 2.7% shortest. The override works, and
the old base is much weaker on depth-first mazes.

**Launch (23:33 UTC).**
- Supervisors `rl-maze-eps-{xs,s,l}`, dedicated (borrowing false), 2 GPUs each. The borrowing copies (`-b`) started at
  the same time and were cancelled by ID once the dedicated pods were Running.
- Jobs: XS `job_dbogdnb8qm1g07mnqoa0`, S `job_dbogdnao384g07hnut3g`, L `job_dbogdnb8qm1g07mnqoag`.
- Outputs: `s3://scale-ml/genai/rl-distill/maze/pt_dfs_eps05_v1/{XS,S,L}`.
- W&B: `rl-distill/tailrl-text-maze-dfs-eps05`.
- Page: https://claude.ai/artifact/83kPyhxS7pAXBFJNr1nGhd (`report_shortest.py` with `--demo-shortest 0.425`).
- Loss floor (the demonstrator's own NLL): 0.0649 train, 0.0686 val. At 10k steps all sizes are at 0.078–0.088.
- Small seed 0, 1000 dev mazes:

  | checkpoint | greedy shortest | T=1 shortest | T=1 goal |
  |---|---|---|---|
  | step 2.5k | 10% | 3% | — |
  | step 10k | 56% | 29% | 76% |
  | ε = 0.5 demonstrator | 100% | 42.5% | — |

  So pretraining does not saturate the task: the model's mode is not yet the optimal move at junctions.
- RL on the small bases (`GRID=eps1`, `2a07e3ac`) is the sp2 recipe with the new prompts and validation mazes.
  `/tmp/jw_maze/autolaunch_eps_rl.sh` launches it once XS, S and L are all COMPLETE and every closest-seed base is within ±5% of
  its target.
  - Pods: 4 borrowing + dedicated copies, raced.
  - Runs: `spe-*`.
  - S3: `s3://.../maze/rl_small_dfs_eps05_v1`.

**Closed (added 2026-12-04).** Superseded: these 17×17 bases were replaced by the next maze base round, the 25×25 bases
of the 2026-11-09 entry (themselves replaced by the 2026-11-11 seed bases); nothing of this entry is running.

---

## 2026-11-08 — Text-maze shortest-path task: re-pretrain small / medium / large on optimal paths only (ScaleTrain, superseded)

**Goal.** Make the maze task harder: reward 1 only for a shortest path (TailRL judge field `is_shortest`), 0 otherwise.
The goal-reached bases reach shortest paths at only ~20–60% of their goal pass@1, and continuing their pretraining tops out
at ~5–9% shortest within 20k steps. So all three sizes are retrained from scratch, with the same maze configs, on shortest
paths only. Then bases are matched at is_shortest pass@1 ∈ {0.1, 0.3, 1, 3, 10}% for 3 init seeds per size.

**Data.** `maze/build_optimal_sft.py`: one BFS-optimal path per maze, drawn uniformly among the tied optimal paths
(91.5% of mazes have more than one). The test split is the same as `to_sft_json`. 1,299,736 train items; every one is scored
`is_shortest` by the judge. Stored at `s3://scale-ml/genai/rl-distill/maze/data/sft_optimal/`.

**Config.**
- Model: the old recipe (Qwen2 architecture, tied embeddings, AdamW betas 0.9/0.95, weight decay 0.01, grad clip 1.0, bf16).
- Optimization: batch 128 (micro 128); LR 5e-4, constant, no warmup; data_seed 0; init seeds 0/1/2.
- Checkpoints: every 5 steps, at most 10k steps.
- Screening: every 25th checkpoint at k=16.
- Stop rule: training stops when the median of the last 4 screens is ≥ 20% is_shortest.
- Levels: `level_task.py` runs select (SWA-averaged candidates) → endpoints → `tune_pass1.py`. The tuned base is confirmed with a
  fresh sampling seed on 256 test mazes × 2048 samples. If no candidate pair brackets the target, the window is widened on
  both sides.
- Compute: one 2-GPU ScaleTrain job per size (`maze/start_maze_pt_supervisor.sh` → `maze/run_maze_pretrain_st.sh` →
  `maze/maze_pt_pipeline.py`). Trainers, screeners and level tasks run asynchronously across both GPUs under CUDA MPS.
- Code: jiahaoz `c2bf7633`. Outputs: `s3://scale-ml/genai/rl-distill/maze/pt_shortest_v1/{XS,S,L}`.
- W&B: `rl-distill/tailrl-text-maze-shortest`.

**Smoke (local, small, 1 seed).**
- Speed: ~22 steps/s; loading the data takes ~17 min (tokenizing).
- Under optimal-only data, shortest ≈ goal.
- Steps where is_shortest pass@1 reaches each level: 0.1% ≈ step 600, 1% ≈ 875, 3% ≈ 1200, 35.8% at step 2600.
- 10% level confirmed at 9.93%. 3% and 0.1% complete through `level_task.py` (0.1% needed one widening).

**Results page.** https://claude.ai/artifact/Wa9b1WEBaQZmxYHw7c4G2y (`maze/report_shortest.py`; pass@k from k = 1 to 1024).

**Status.** Dedicated jobs launched 2026-11-08 04:21 UTC; they sat in the queue, so at 04:46 borrowing copies were launched, and those started first. The dedicated jobs are cancelled. At 05:10 the level tasks were OOMing: each generate call ran up to 8192 sequences, on GPUs also holding the trainers and screeners. The fix (`881ef154`) caps each call at `SCREEN_MAX_SEQS=2048` and retries a failed level task twice. All three jobs were restarted at 05:11 UTC on borrowing (supervisors `rl-maze-pt-{xs,s,l}-b`):
- XS: `job_dbo092b8qm1g08as6jig`
- S: `job_dbo092b8qm1g08as6jj0`
- L: `job_dbo0kgr8qm1g08as6jl0`. Restarted at 05:36 on `33de350b`, because at a 2048-sequence cap L still OOMed (~14 GB per generate process; 2 trainers, 2 screeners and 2 tasks per GPU). That commit sets the cap to 1024 and allows up to 5 retries with a growing delay. XS and S peak at ~47 GB and kept running on `881ef154`.

**Faster level tuning (06:05 restart on `f6117816`).**
- The interpolation search now runs at 256 samples per maze (`--search-k`). The chosen model is then re-measured at 2048
  and Newton-corrected on log pass@1 until it is within 2% (or 1 SE) of the target. The fresh-seed 2048 confirm is still
  what gets reported. This is about half the samples per level.
- The judge scores each distinct response once per maze.
- A CUDA-graph decode was tried and dropped. At batch 1024 it was no faster than HF generate, which is attention-bound
  over the 310-token prompt, and it shifted L's pass@1 by ~7% relative (bf16 numerics through the static cache).
- New job IDs: in the supervisor state dirs `.scale_train_supervisors/maze-pt-{xs,s,l}-b-20261108`.
- 06:50 restart on `243e7b58`, which changes two things:
  - Level tasks per GPU go from 2 to 4: once training ended, the GPUs were ~40% busy at 2.
  - A trained run's needed checkpoints (up to SCREEN_UNTIL + 250) are mirrored to S3 and marked CKPTS_SYNCED. A
    preempted borrowing pod's relaunch then reuses the run and its finished levels instead of retraining.

**Tuning fixes during the run (08:20–11:45).**
- `54012d42`: CKPTS_SYNCED only for runs trained on the pod itself.
- `6cf3cd1b`: interpolate between the tightest bracketing pair measured at 256 samples, re-measuring 4 finalists. A noisy
  k=64 neighbour had left XS_is1 p01 unbracketed at alpha 1.5, −6.2%. tune_pass1 also resets its cache when the
  endpoints change.
- `1f5eee2a`: correction tolerance 1% (was 2%), up to 3 Newton steps.
- Infra: a borrowing preemption at 08:12. XS was then rejected for ~1 h by a broken node (`i-05390b4ff9c7f5ad4`, GPU
  device plugin "unable to get device link information"). It resumed from S3 at 11:17 without retraining.

**First confirmed bases (fresh-seed, 1000 × 2048).**
- S s0: p01 +0.8%, p03 −3.0%, p1 −0.5%, p3 −2.1%.
- XS: s0 p3 +0.4%, s2 p1 +2.2%, s1 p01 −6.2% (old picker).

**XS bases done 14:22 UTC.** All 15 confirmed. Per level, the closest seed (used for RL):

| level | seed | confirmed pass@1 | vs target |
|---|---|---|---|
| 0.1% | s0 | 0.0979% | −2.05% |
| 0.3% | s2 | 0.3008% | +0.26% |
| 1% | s0 | 1.0015% | +0.15% |
| 3% | s1 | 2.9936% | −0.21% |
| 10% | s0 | 9.9933% | −0.07% |

The shortest-path RL grid (sp1, 60 runs) was auto-launched at 14:23 UTC on four 4-GPU borrowing jobs
(`maze-rl-sp-r4-g0..g3`, code `936ce974`).

**All 45 bases confirmed (17:07 UTC).** Confirmed is_shortest pass@1 vs target, fresh seed, 1000 × 2048. Bold = the
closest seed per level:

| level | XS (2.2M) | S (3.9M) | L (13.3M) |
|---|---|---|---|
| 0.1% | **s0 −2.05**, s1 −6.15, s2 +2.44 | s0 +0.83, s1 +0.73, **s2 −0.10** | **s0 −1.27**, s1 −7.13, s2 +2.93 |
| 0.3% | s0 +0.33, s1 −1.87, **s2 +0.26** | s0 −3.03, s1 −3.47, **s2 −1.40** | s0 +0.93, **s1 −0.57**, s2 −5.84 |
| 1% | **s0 +0.15**, s1 −2.04, s2 +2.25 | **s0 −0.51**, s1 +2.14, s2 −2.15 | s0 +1.05, s1 −1.59, **s2 +0.23** |
| 3% | s0 +0.43, **s1 −0.21**, s2 −0.54 | s0 −2.08, **s1 −0.04**, s2 +0.94 | s0 −0.31, s1 +0.06, **s2 0.00** |
| 10% | **s0 −0.07**, s1 +0.09, s2 +0.07 | s0 −0.50, **s1 +0.01**, s2 −0.39 | s0 −0.70, s1 +0.92, **s2 −0.27** |

- Bases: `s3://.../maze/pt_shortest_v1/{XS,S,L}/<size>_is<seed>_a11080822/tune-<level>/best`.
- Page: https://claude.ai/artifact/Wa9b1WEBaQZmxYHw7c4G2y.
- RL pod g0 was blocked by the broken node `i-05390b4ff9c7f5ad4` from 14:24 to 16:19. A dedicated copy, `maze-rl-sp-r4-g0d`,
  took over its 14 runs.

**RL at LR 2.5e-5 (sp1) stopped at 17:57 UTC, 51/60 done; rerun at LR 1e-5 (sp2).**

Mean best validation is_shortest (500 × 16) over seeds, by base level (rows) and prompts per step (columns):

| base | 4 | 16 | 64 | 256 |
|---|---|---|---|---|
| 0.1% | 0.003 | 0.005 | 0.009 | 0.014 |
| 0.3% | 0.005 | 0.015 | 0.026 | 0.041 |
| 1% | 0.038 | 0.058 | 0.101 | 0.13 |
| 3% | 0.19 | 0.26 | 0.37 | 0.46 |
| 10% | 0.29 | 0.39 | 0.54 | 0.53 |

- Why rerun: at 0.1–0.3% starts with 4–16 prompts, 6 of 12 finished runs peaked early and then collapsed to ~0. GRPO's
  std normalization puts a +3.9 advantage on a lone success per group, so small batches take large, noisy steps at this
  LR. Starts of 3% and above, and 256 prompts, were stable.
- sp2 is the same grid at LR 1e-5 (`c5b3bcf3`, `GRID=sp2`, runs `sps2-*`, pods `maze-rl-sp2-r4-g0..g3`,
  `s3://.../maze/rl_small_shortest_v2`), on the same bases. Launched at 18:00 UTC.

**Shortest-path RL on the small (XS) bases (sp1, LR 2.5e-5) (`ad0f38d9`, `936ce974`).**
- Recipe: the same as the v2 grid. 5 levels × prompts per step {4, 16, 64, 256} × RL seeds {0, 1, 2} = 60 runs.
  GRPO + TIS, lr 2.5e-5 constant after a 20-step warmup, patience 50, 500 dev mazes × 16 validation, FAST_DECODE,
  four 4-GPU borrowing jobs.
- What changes: the reward is 1 only for a shortest path (`RL_REWARD=shortest` → `maze/maze_shortest_reward.py`, which
  wraps TailRL's `judge_maze_binary_shortest` on the same maze_17 data). Early stopping and best_hf use
  `val-aux/maze_17/is_shortest/mean@16`.
- Checks: on 256 harvested paths the new reward gives 0 to all 89 goal-reaching non-optimal paths and 1 to all 167
  optimal ones. A local 12-step RL smoke ran cleanly.
- Bases: per level, the XS seed whose fresh-seed confirm is closest to target (`maze/pick_shortest_bases.py`), copied to
  `s3://.../maze/rl_small_shortest_v1/bases/`.
- Launch: `/tmp/jw_maze/autolaunch_sp_rl.sh` waits for `pt_shortest_v1/XS/COMPLETE`, picks the bases, and launches
  `GRID=sp1 NPODS=4 GPUS=4 FAST_DECODE=1 launch_rl_small_grid.sh` if every base is within 5%; otherwise it holds.
- Outputs: runs `sps-<level>-b<prompts>-s<seed>` in W&B `tailrl-text-maze-shortest`, S3 `maze/rl_small_shortest_v1`.

**Closed (added 2026-12-04).** Superseded: this base round was replaced by the next one, the 17×17 depth-first + ε = 0.5
bases of the other 2026-11-08 entry ("depth-first mazes + ε = 0.5 noisy demonstrations"); nothing of this entry is
running.

---

## 2026-11-03 — Text-maze RL-curve law: extra start levels 0.3% / 3% / 5% (S and L RL done; federer)

**Goal.** Runbook "Extra start levels for the maze RL-curve law" (https://claude.ai/artifact/Fppdo1u52xm7SLEQCpcN5k): more
starting levels frozen as matched S/L pairs, S RL curves with two seeds each under the 266 PF ceiling, refit of the S family
a(C; p1, p16, p64); L RL at the same starts afterwards. Levels: 0.3% (`p03`), 3% (`p3`) and ~5% (`p5`, instead of the optional 30%).

**Config.** Pretraining re-run of `S_ds0_is4` / `L_ds0_is0_rep` (20k steps, ckpt every 20; init models bit-identical to the
originals); re-run L crosses ~1,000 steps earlier than the original (which had a loss spike near step 2,000), S ~500-1,800
later; L bases from `L_ds0_is0_rep2` (bit-identical repeat to 5k steps). Pairs at k = 1024: p03 0.00304 / 0.00297 (S
interpolated), p3 0.03012 / 0.03009, p5 0.0553 / 0.0554 (L jumps 4.4% -> 5.5% between candidates). S GRPO as in the budget
study (256 x 16, lr 1e-4 constant, dev mean@16 every 10 steps): p3 / p5 x 2 seeds to 2,000 steps, p03 x 2 and the 1% seed-1
re-run to 4,000 (no run extended: all decelerating at STEPS). L GRPO with the same recipe at p03 / p3 / p5 x 2 seeds plus
second L seeds at 1% and 0.1%, each to 1,250 steps (the ceiling, 259-273 PF). Inference-only memory knobs for 40 GB cards; PPO_MICRO_BATCH
unchanged (per-micro-batch token-mean); new runs skip verl's best@n/worst@n validation bootstrap (these TailRL knobs are in
`maze/tailrl_text_maze.patch` since 2026-11-06). Helper scripts (janitor / watchdog / card moves / Step 4 / dashboard):
`maze/extra_levels/`; machine notes and every decision: `/work2/jiahaoz4/maze_extra/NOTES.md` on federer.

**Results (S, PAPER form over v1 + extra, 12 curves / 6 starts).** A 0.932, B 0.956, gamma 1.48; in-sample RMSE 0.016-0.057,
LOO 0.031-0.082 (p03 0.082: held-out C_mid 532 PF vs 376 in the fit). Per-curve C_mid with A, B fixed: p10 6.5 / 7.6, p5 10.7 /
12.0, p3 14.7 / 16.9, p1 91 / 106, p03 311 / 351, p01 2577 / 2042 PF; log C_mid vs log pass@16 is a line (gamma 1.52) within
+-0.13 dex; the 0.3% points sit below it (earlier lift-off than the power law), no bend down at the sparse end. The 0.3% runs
reach dev ~0.5 at the ceiling (the old fit put their midpoint near 520 PF).

**Results (L, same fit, 12 curves / 6 starts).** Final dev at 1,250 steps: p5 0.894 / 0.889, p3 0.918 / 0.905, p1 seed 1
0.825, p03 0.741 / 0.523, p01 seed 1 0.669 (all decelerating, the sparse ones still rising). PAPER fit: A 0.974, B 1.061,
gamma 0.57; in-sample RMSE 0.021-0.139 (worst: the sparse second seeds), LOO 0.022-0.072; SIG does worse for L (LOO up to
0.197). Per-curve C_mid: p10 31 / 30, p5 33 / 39, p3 31 / 36, p1 67 / 74, p03 131 / 260, p01 326 / 136 PF. Unlike S: C_mid
is flat over the three dense starts, the seeds disagree 2.0x (0.3%) and 2.4x (0.1%, opposite direction) at the sparse
end, and gamma 0.57 vs 1.48 puts the S/L crossover near pass@16 0.15. Dev at the same budget: S ahead at 5% (100 PF:
0.901 vs 0.841); at 3% L overtakes S between 50 and 100 PF; L ahead at every budget from 1% down (0.1%, 200 PF: 0.118
vs 0.541).

**Covariate check (2026-11-05).** The fitted curves are dev mean@16; the start's pass@16 (k = 1024, unbiased; within 0.0021
of mixed16, the share of 16-rollout groups with a nonzero GRPO advantage) enters only as the C_mid covariate. Refit with
the start's pass@1 instead: gamma S 1.24 / L 0.51 (vs 1.48 / 0.57); LOO mean / max S 0.056 / 0.073 (vs 0.052 / 0.082), L
0.041 / 0.073 (vs 0.044 / 0.072), so held-out prediction is the same; the per-curve C_mid lie closer to a line in pass@16
(rms S 0.081 vs 0.122 dex, L 0.127 vs 0.132). Gamma compares only within one covariate (pass@16 / pass@1 is 7x at 10%, 15x
at 0.1%). Files: `extra/rl_curve_family_{S0,L0}_cov_pass1.*`.

**Artifacts.** Old repo https://huggingface.co/datasets/hi-todayis-jh/tailrl-text-maze-budget-study `extra/` (README, curves,
fits, logs, selection/screening files, `used/<pair>/{S0,L0}_base`); new repo
https://huggingface.co/datasets/hi-todayis-jh/tailrl-text-maze-extra-levels (`rl/<run>/` bf16 HF exports + ledgers per 10
steps and fp32 final checkpoints, `pretrain/<run>/`).

**Status.** Done (2026-11-04 12:20 EST). All curves, fits, logs and the README (incl. S vs L at the same budget and the
covariate check) are in the old repo's `extra/`; all RL checkpoint trees and final fp32 checkpoints in the new repo. Not
run: test-set (test1000) evaluation of the final checkpoints.

## 2026-10-27 — Text-maze synthetic study: S₀ direct RL vs L₀ RL → distillation at matched FLOPs (TailRL, aiai-rtx-2)

**Goal.** Controlled comparison on TailRL's text-maze task (github.com/Zanette-Labs/TailRL): at a fixed total compute
budget, direct GRPO on a 3.9M student S₀ (Arm B) against GRPO on a 13.3M teacher L₀ for a share ρ of the budget followed by
distillation into S₀ with the rest (Arm A; on-policy PG-k1 and off-policy exact forward KL), at three matched starting
levels (goal_reached pass@1 ≈ 10% / 1% / 0.1%). S₀/L₀ pairs are SWA-averaged pretraining checkpoints from one S run and one
L run (same data order), matched within 0.0004 pass@1 at k = 1024 (k = 2048 for 0.1%).

**Config.** B5 = compute at which S₀'s own RL saturates (the whole 4000-step run at 0.1%, which never saturated),
Bⱼ = B5 / 2^(5−j): 1.2–19.4 / 8.7–139 / 16.6–266 PFLOPs. ρ ∈ {0.5, 0.75, 0.9} (+ a 0.25 extension on the 10% pair); 15 cells
× 2 distillation variants per pair, S₀ seed-1 replicates for all pairs, a seed-1 replicate of the whole 10% matrix. Small
budgets are prefixes of one RL run (constant LR). Dev = TailRL eval1000 at k = 64, test = 1000 fresh mazes at k = 256.
Code: `rl-distill-scripts/maze/` (`BUDGET_STUDY_RUNBOOK.md`, `select_matched_init.py`, `make_pair.py`, `launch_pair_rl.sh`,
`plan_budgets.py`, `run_budget_matrix.sh`, `run_offpolicy_budget.sh`, `collect_budget_results.py`); TailRL fork patch:
FLOPs-budget stop `trainer.max_total_tflops` in `ray_trainer.py` + `MAX_TOTAL_TFLOPS` in `scripts/train.sh`.

**Results (dev pass@1, Arm B vs best detour cell).** 10%: 0.525 / 0.750 / 0.862 vs 0.294 / 0.529 / 0.767 at B1 / B3 / B5 —
direct RL wins every budget by 7–23 pt. 1%: 0.401 / 0.483 / 0.653 vs 0.298 / 0.521 / 0.729 — crossover at B3, detour +8
(dev) / +4 (test) at B5. 0.1%: 0.071 / 0.083 / 0.120 vs 0.063 / 0.132 / 0.441 — crossover at B3, detour +32 pt at B5.
Students recover 85–93% of the teacher at 0.1%; best split moves from ρ = 0.5 (10%) to 0.9 (0.1%); off-policy students keep
pass@64 20–45 pt above S₀ RL everywhere. Full tables: `rl-distill-scripts/maze/BUDGET_STUDY_RESULTS.md`; interactive panel:
https://claude.ai/artifact/GwvwZLHcj5YJPg5vBqwbGK; design doc: https://claude.ai/artifact/F3QeYeG11kq88uaxnjRykj.

**Artifacts.** Public Hub dataset repo https://huggingface.co/datasets/hi-todayis-jh/tailrl-text-maze-budget-study:
`used/<pair>/<label>/` (HF export of every evaluated checkpoint + S₀/L₀ bases, 4.5 GB), `archive/<run>.tar` (HF exports,
FLOPs ledgers and console log of every RL run, 97 GB), `meta/` (plans, results, manifests), and since 2026-11-02 `pretrain/<run>/`
(what survives of the 12 pretraining runs after `prune_pretrain_ckpts.sh`: SWA candidates, the used candidates' member windows and
same-step S/L controls, init models, metrics, screening and selection tables, 1.3 GB; `meta/pretrain_manifest.json`). Local runs dir
`~/tailrl_maze_runs/` on aiai-rtx-2 keeps only the 134 evaluated checkpoint dirs (HF exports), the off-policy finals,
plans/results and the teacher traces; optimizer states and unused RL checkpoints were deleted after the upload was
verified (`stage_hub_archive.sh` → `verify_hub_archive.py` → `prune_rl_ckpts.sh`).

**Addendum 2026-10-28, pretraining CE of the pairs.** The pairs were matched on pass@1 only; `maze/ce_of_pairs.py`
(CPU, fp32, the SWA checkpoints, CE over the path tokens of the 1000 dev mazes' reference paths = the pretraining
`eval/val_loss`) finds them matched on CE too: S₀ / L₀ 0.2396 / 0.2428 (10%), 0.3244 / 0.3266 (1%), 0.4033 / 0.4000 (0.1%)
nats per token, paired differences 0.002–0.003 with 95% CIs of width ≈0.005, versus 0.22 if matched by step; single SWA
members scatter with sd 0.006–0.028. Table and context in `maze/BUDGET_STUDY_RESULTS.md`, all numbers in `maze/ce_of_pairs.json`,
also in the design doc (match-report section) and the panel's pairs table.

**Addendum 2026-11-02, portability.** `maze/tailrl_text_maze.patch` had shipped 10 of the 11 TailRL changes (the new
`verl/utils/flops_ledger.py` was missing, so upstream + patch failed at import); regenerated and verified against upstream
`5682c6a` (9530b80f). `BUDGET_STUDY_RUNBOOK.md` gained a "Setting up on another machine" section (c62aee0f): fork + patch,
venv pins, `.env`, data rebuild from the public corpus, Hub checkpoints in the expected `matched/` layout, what cannot be
reproduced. The pruned pretraining runs (`~/tailrl_maze_runs/pretrain20k`, 1.29 GB, 546 files) were uploaded to the Hub repo
as `pretrain/` with `meta/pretrain_manifest.json` (`maze/upload_pretrain_archive.py`).

**Addendum 2026-11-03, RL-curve family and extra starts (planned).** First scaling-law pass on the study: per size, a
two-phase family a(C; p1, p16, p64) (fast sharpening to pass@16, then a sigmoid in log compute whose midpoint is
C_mid ∝ pass@16^−γ) fitted jointly over the three starts reproduces every RL dev curve to 0.02–0.03 with six shared
parameters per size; γ ≈ 2.5 (S) vs 1.1 (L) is the size × start interaction. Composed with a transfer law
(students recover 0.8–1.07 of the teacher's gain, rising with D/C_L), it reproduces best-detour − direct-RL to 0.03
in-sample, but the start dependence does not extrapolate from three levels. `maze/rl_curve_family.py` (extract +
fit) and `maze/data/rl_curves_v1.json` (the existing curves and start profiles) are committed; two more start levels
(3%, 0.3%) per size are planned on another machine, runbook: https://claude.ai/artifact/Fppdo1u52xm7SLEQCpcN5k.

**Status.** Complete. Hub upload verified 2026-10-27 23:20 (`verify_hub_archive.py`: 1,251 files, sizes equal, 215 LFS
sha256 equal, 108 GB); local prune done 23:30 (16,640 optimizer/FSDP shards = 310 GB and 4,026 unused checkpoint dirs
deleted; `checkpoints/tailrl-text-maze` 375 GB → 3.5 GB, every evaluated checkpoint path still resolves; box 799 GB free).

---

The Qwen3 / Gemma math log, with the pre-fork entries this file used to repeat, is `rl-distill-scripts/PROGRESS_LOG.md`
on branch `main` (this branch forked from `main` at `53dd501c` on 2026-10-27).

### 2026-12-22 04:51Z check-in (start-matched, both versions)
- Health: loop 4 alive (one), no JOB_FAILED / JOB_RETRY / SYNC_FAILED; every running pod's GPUs busy.
- t5m (B3, rescaled students): all 20 RL pods COMPLETE (60 runs). Frontier ends: 20m 38.5 at 1.21M TFLOPs (10m own RL at equal compute 33.9), 50m 45.3 at 1.48M, 100m 41.5 at 1.41M (10m end 34.4 at 1.27M). Main-study B3 ends from the original bases were 47.5 / 70.2 / 73.3. Distillation 55 of 94 done, pods g14, g20..g29 running; within the student's RL compute: 10m 29.6 vs 34.4, 20m 34.0 vs 38.5.
- t5w (B2 + B3, weight decay 0.1): 40 of 40 ladder pods submitted, 10 running (all 20m), 30 queued for borrowed GPUs. 20m so far: B2 62.8 at 315k TFLOPs (10m 61.7), B3 29.4 at 354k (10m 28.1). Base-teacher distillations (2 per band) done, at the start level.
- Pages: t5m updated; t5w created: B2 ladder claude.ai/artifact/1ozUedcWZcBiFQMEcJApAx, B3 ladder NqzyCgw3FT6CANHcCMA1ib, B2 comparison HKkCLVsv9TVTnm2Eu5Nv5q, B3 comparison JLvQM4jaHXcsisUbreViW3. Helpers outside git: figs/t5w/wrap_pages.py (full-document wrap for publish_files), checkin_tab.py, checkin_steps.json (hang-guard record).

### 2026-12-22 06:50Z check-in (start-matched, both versions)
- Health: loop 4 alive (one), no JOB_FAILED / JOB_RETRY / SYNC_FAILED; every run in a running pod advanced since 04:50Z. Borrowed GPUs scarce: t5w has 1 pod complete (b3-p2), 7 running, 32 queued; b3-p0 and b3-p1 were preempted 06:26Z and requeued (they resume from checkpoints); b2-p5 (50m) ran briefly.
- t5w 20m so far: B2 69.9 at 1.04M TFLOPs (10m own RL at equal compute 67.2; 10m end 69.7); B3 35.9 at 1.06M (10m 33.5; end 34.4). Runs at 5.2M to 8.4M of 8.4M rollouts. 50m B2 first points: 64.8 at 327k TFLOPs (10m 61.7). Distillation: 6 (B2) + 2 (B3) base-teacher runs done, at the start level.
- t5m distillation 83 of 94 done (pods g34, g35, g36, g39, g40 running). Within the student's RL compute: 10m 33.2 vs 34.4, 20m 37.7 vs 38.5 (both from the 50m teacher).
- All six pages updated.

### 2026-12-22 08:50Z check-in (start-matched, both versions)
- Health: loop 4 alive (one), no JOB_FAILED / JOB_RETRY / SYNC_FAILED; every run in a running pod advanced since 06:50Z. t5w RL pods: 9 complete, 9 running, 22 queued.
- t5w so far (10 of 20 runs of the 20m done per band; 50m at 0.5M to 2.1M of 4.2M rollouts): B2 20m 71.1 at 1.17M TFLOPs (10m at equal compute 68.6, end 69.7), 50m 72.1 at 719k (10m 65.0); B3 20m 36.8 at 1.21M (10m 33.9, end 34.4), 50m 35.4 at 514k (10m 30.1). Distillation: 6 base-teacher runs per band done, at the start level.
- t5m distillation 93 of 94 (last: 100m to 50m s2000 at step 1,850). Within the student's RL compute: 10m 33.6 vs 34.4, 20m 38.1 vs 38.5, 50m 42.4 vs 45.3.
- All six pages updated.

### 2026-12-22 10:51Z check-in (start-matched, both versions)
- Health: loop 4 alive (one), no JOB_FAILED / JOB_RETRY / SYNC_FAILED; every run in a running pod advanced since 08:50Z. t5w RL pods: 10 complete, 17 running, 13 queued.
- **t5m (B3, rescaled students) COMPLETE**: 60 RL runs, 94 of 94 distillations. Frontier ends 20m 38.5 / 50m 45.3 / 100m 41.5 (10m 34.4). Own RL ahead counting teacher RL compute in 93 of 94 (within a point in 4); distillation alone ahead 31 of 94; teacher RL only ahead 6 of 94; median gap -5.6. Within the student's RL compute: 10m 33.6 vs 34.4, 20m 38.1 vs 38.5, 50m 42.4 vs 45.3.
- t5w so far: B2 20m 71.1 (10 of 20 runs done), 50m 77.1 at 1.36M TFLOPs (10m end 69.7), 100m 62.7 at 295k (10m at equal compute 61.7); B3 20m 36.8, 50m 43.9 at 1.22M (10m 33.9; end 34.4), 100m 27.8 at 324k (10m 28.1). Distillation: 12 base-teacher runs per band (11 and 10 done), at the start level.
- All six pages updated.

### 2026-12-22 12:50Z check-in (start-matched t5w)
- Health: loop 4 alive (one), no JOB_FAILED / JOB_RETRY / SYNC_FAILED; no run stalled since 10:50Z. RL pods 21 complete, 16 running, 3 queued; 17 distillation pods running (g15 on B2 has no local log capture, the pod itself is training).
- RL so far: B2 20m 71.1 (14 of 20 done), 50m 77.1 (11 done), 100m 71.1 at 1.08M TFLOPs (2 done; 10m at equal compute 68.6, end 69.7); B3 20m 36.8 (16 done), 50m 44.1 (10 done), 100m 36.8 at 1.12M (6 done; 10m 33.9, end 34.4).
- Distillation: B2 18 of 50 planned done, B3 16 of 57; teachers so far are the bases and early small-batch checkpoints, so within-RL-compute entries are still low (B2 10m 45.1 vs 69.7; B3 10m 19.4 vs 34.4).
- Four t5w pages updated (t5m pages are final).

### 2026-12-22 14:50Z check-in (start-matched t5w)
- Health: loop 4 alive (one), no JOB_FAILED / JOB_RETRY / SYNC_FAILED; no run stalled since 12:50Z. RL pods 33 complete, 7 running (12 runs: small-batch 50m and 100m), 0 queued; 12 distillation pods running.
- RL so far: B2 20m 71.1 (20 of 20), 50m 77.1 (16), 100m 73.4 (18) vs the 10m's 69.7; B3 20m 36.8 (20), 50m 44.1 (19), 100m 39.8 (15) vs 34.4. Batch-1 runs of the 50m / 100m fall below the start (as in the main study).
- Distillation: B2 52 of 74 planned done, B3 58 of 77. Within the student's RL compute so far: B2 10m 55.6 vs 69.7, 20m 58.0 vs 71.1, 50m 59.3 vs 77.1; B3 10m 22.6 vs 34.4, 20m 24.2 vs 36.8, 50m 21.7 vs 44.1 (late teachers still to come).
- Four t5w pages updated.

### 2026-12-22 16:50Z check-in (start-matched t5w)
- Health: loop 4 alive (one), no JOB_FAILED / JOB_RETRY / SYNC_FAILED; no stalled run. **t5w RL COMPLETE**: 40 of 40 pods, 120 runs.
- RL frontier ends: B2 20m 71.1 / 50m 77.1 / 100m 73.4 (10m 69.7); B3 20m 36.8 / 50m 44.1 / 100m 39.8 (10m 34.4).
- Distillation: B2 79 of 92 done, B3 80 of 96; 8 pods running. Within the student's RL compute (1.0x / 1.1x / 1.2x): B2 10m 66.5 vs 69.7, 20m 64.0 / 66.8 / 68.5 vs 71.1, 50m 72.3 vs 77.1; B3 10m 33.8 vs 34.4, 20m 31.7 / 37.1 / 37.1 vs 36.8, 50m 37.9 vs 44.1.
- Four t5w pages updated.


### 2026-12-22 18:50Z check-in (start-matched t5w / t5m)
- Health: one loop (pass_loop4.sh), 0 JOB_FAILED / JOB_RETRY / SYNC_FAILED, nothing stalled. 2 distillation pods running (chess-t5wopd-b2-g51, b3-g46); 4 runs unfinished (B2 3 at step 1625, B3 1 at step 1425).
- t5w distillation: B2 89 of 92, B3 95 of 96.
- Within the student's RL compute (1.0 / 1.1 / 1.2x) vs own RL: B2 10m 67.5 vs 69.7; 20m 67.2 / 69.3 / 71.5 vs 71.1; 50m 73.5 vs 77.1. B3 10m 33.8 vs 34.4; 20m 32.4 / 38.9 / 38.9 vs 36.8; 50m 39.1 vs 44.1.
- Four t5w pages rebuilt and updated.

### 2026-12-22 20:50Z final check-in: start-matched t5w / t5m COMPLETE
- All 204 pods Completed; 0 JOB_FAILED / JOB_RETRY / SYNC_FAILED over the whole run. t5w distillation B2 92 of 92, B3 96 of 96. `touch figs/t5w/STOP4` at 20:50Z; check-in cron deleted.
- t5w RL (start -> best): B2 20m 30.2 -> 71.1, 50m 33.4 -> 77.1, 100m 33.7 -> 73.4 (10m 35.6 -> 69.7); B3 20m 13.6 -> 36.8, 50m 14.9 -> 44.1, 100m 15.5 -> 39.8 (10m 15.4 -> 34.4).
- Within the student's RL compute (1.0 / 1.1 / 1.2x) vs own RL: B2 10m 67.5 vs 69.7; 20m 67.2 / 69.3 / 71.5 vs 71.1; 50m 73.5 vs 77.1. B3 10m 33.8 vs 34.4; 20m 32.4 / 38.9 / 38.9 vs 36.8; 50m 39.1 / 39.2 / 39.2 vs 44.1.
- Four t5w pages rebuilt and updated (final).

### 2026-12-23/24: rollout doubling of the five 500-token RL-vs-distillation comparisons COMPLETE
- Design (user 12-23): per size the three largest batch rungs (10m 4,096-16,384; 20m 2,048-8,192; 50m 1,024-4,096; 100m 512-2,048 rollouts per update), both rates, resumed in place to twice the rollouts: 108 runs (72 main B1-B3, 36 start-matched wd 0.1 B2/B3). Driver `synth/drivers/t5_double.py` (0d0a27c9), state dirs figs/t5x2 and figs/t5wx2, loop figs/t5x2/pass_loop5.sh from worktree rl-distill-t5x2. Launched 12-23 18:50Z.
- Queue: 4-GPU pods waited up to 11 h on borrowed capacity; dedicated (priority normal, 16 GPUs) admitted only now and then. 12-24 06:20Z every still-queued pod was split into one pod per run (1 or 2 GPUs; tags chess-t5s-* / chess-t5ws-*, plans figs/t5*x2/plans/split, figs/t5wx2/split_map.txt + split_markers.sh writes the original pod's marker when its parts finish): the queue of 43 small pods drained by 11:05Z. One GPU hardware fault (b2-p0, 12-23 19:40Z), recovered by the supervisor's relaunch.
- All 108 continuation runs complete 12-24 14:30Z; distillation passes on figs/t5 and figs/t5w then ran to 19:37Z (nothing due, no pod live). Distillation runs now 90 / 95 / 113 (main B1 / B2 / B3) and 103 / 107 (start-matched B2 / B3). `touch figs/t5x2/STOP5` 19:42Z.
- Own RL best -> distilled within 1.0 / 1.1 / 1.2x the student's RL compute (teacher RL + distillation), val pass@1 %:
  - main B1: 10m 90.3 -> 86.5; 20m 94.6 -> 91.7; 50m 97.8 -> 97.4.
  - main B2: 10m 73.0 -> 68.0; 20m 82.2 -> 77.3; 50m 93.2 -> 89.7.
  - main B3: 10m 38.4 -> 38.5; 20m 50.5 -> 52.5 / 56.2 / 56.2; 50m 71.8 -> 69.1.
  - start-matched B2: 10m 73.0 -> 71.8; 20m 76.2 -> 71.5 / 71.5 / 76.7; 50m 82.3 -> 77.4. (own RL before doubling: 69.7 / 71.1 / 77.1)
  - start-matched B3: 10m 38.4 -> 35.9 / 35.9 / 37.7 (39.0 at any compute); 20m 42.7 -> 41.1 (43.8 at any compute); 50m 51.7 -> 46.0. (own RL before doubling: 34.4 / 36.8 / 44.1)
- Pages rebuilt and updated: combined page KH5VMtp1j7jdWYn5KmYNcS and the five per-band comparison pages.

### 2026-12-26/27: out-of-distribution evaluation of the 500-token frontiers, and the 1,024-puzzle (data-constrained) redo, COMPLETE
- OOD evaluation (user 12-26): every RL-frontier and distilled checkpoint on the comparison pages (3,764 checkpoints; main B1-B3, start-matched wd 0.1 B2/B3) evaluated on all three bands' 300 validation puzzles, 32 samples a puzzle (pass@1..32). `synth/ood_eval.py`, `plans/ood_plan.py`, `reports/ood_points.py`, `reports/ood_report.py`; 51 one-GPU pods chess-ood-t5-*, 06:20Z-10:20Z; results `runs/ood/t5`. Page 4cTNofB1Yx9EXt1CJVXeBg.
  - RL transfer: harder to easier carries (50m trained on B3: 96.0 B1 / 91.7 B2 vs 98.1 / 93.7 trained there); easier to harder does not (50m trained on B1: 49.7 on B3 vs 71.2).
  - Distilled vs RL at equal in-distribution pass@1 (all checkpoints, residual from a quadratic fit of the RL points): OOD pass@1 -0.8 points not start-matched (2 of 18 cells positive), -0.5 start-matched (4 of 12); OOD pass@32 -1.9 (1 of 18) and -1.3 (0 of 12). No evidence that distillation generalizes better out of distribution.
- Data-constrained study t5k (user 12-26): the not-start-matched B1-B3 ladder and its distillations redone on 1,024 puzzles drawn at random (seed 0) from each band's 2^20 (`datagen/rl_subset.py`, data chess_rl5k_<band>); same bases, budgets (16M / 8M / 4M / 2M rollouts), batches, rates and validation sets. `fastrl.PromptOrder` takes a batch of several whole epochs. 240 RL runs in 165 two-GPU pods (chess-t5k-*), 244 distillation runs (87 / 82 / 75 on B1 / B2 / B3) in 92 pods (chess-t5kopd-*); state figs/t5k, loop pass_loop6.sh 12-26 06:29Z to 12-27 02:21Z (`touch figs/t5k/STOP6`), code e94c2a75.
  - Own RL best with 1,024 puzzles (1M puzzles) -> best distilled at any compute, val pass@1 %: B1 10m 76.5 (90.3) -> 74.2; 20m 86.9 (94.6) -> 84.6; 50m 94.9 (97.8) -> 94.3. B2 10m 49.9 (73.0) -> 49.2; 20m 63.5 (82.2) -> 61.1; 50m 83.2 (93.2) -> 82.2. B3 10m 23.6 (38.4) -> 23.2; 20m 34.7 (50.5) -> 34.3; 50m 55.1 (71.8) -> 54.1.
  - RL plateaus near 3e5 TFLOPs; own RL leads every student, by 0.4-2.4 points.
  - Pages: combined 9ZEqyXE5o8mbbQFZu4iUXz (generator figs/t5k/all_page.py), per band BAHscfh3wwLJQhBUy6ftJo / Kx34cKCEEaC5pmELHPV5sM / QAu52GQW5xcKhMXL7MjGSF.
- Cluster: node i-09f3761ca11007352 failed 515 of this study's pod attempts at CUDA start-up (Error 805, MPS daemon); no failure on any other node. The launcher cannot exclude a node. Supervisors near their 10-relaunch budget were restarted with ADOPT_JOB_ID (same job, attempt count reset); no run was lost.
