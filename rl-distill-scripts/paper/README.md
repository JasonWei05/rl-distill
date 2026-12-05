# Paper figures and tables

The scripts that draw the paper's figures and print the numbers of Table 1, with the data snapshots they read. The
paper itself is on Overleaf; the PDFs written here are copied into its `figures/` folder.

```
paper/
  scaling/   Section 4 (scaling direct RL) and its appendix:
             load.py -> fits.py, ds_fit.py -> table_fits.py -> plot_fits.py; plot_sec4.py
  results/   Section 5 (direct RL vs the detour): chess_detour.py, matched.py, math_detour.py
  data/      the JSON snapshots the scripts read (dated; see "Snapshots")
  extract_snapshots.py   cuts a snapshot out of a saved result page
```

Run with the main checkout's `.venv` (`.venv-gemma4` has no matplotlib); the paths below are relative to this folder.
Each figure script takes the output directory as its argument, creates it, and writes a PDF and a PNG per figure; use
a directory outside the repo. Without that argument, or when it starts with `-` (`--help`), a figure script prints its
docstring to stderr and exits with status 1. The scripts read `data/` relative to their own location and write nothing
else.

```bash
PY=<main checkout>/.venv/bin/python
$PY scaling/plot_sec4.py OUTDIR      # rl_grid, rl_frontier; prints the frontier's error power law
$PY scaling/table_fits.py            # prints Table 1 (add `best` for the single-best variant)
$PY scaling/plot_fits.py OUTDIR      # rl_laws (add `best` for rl_laws_best); prints the fit errors
$PY scaling/ds_fit.py                # prints the appendix's robustness exponents
$PY results/chess_detour.py OUTDIR   # chess_rl_vs_detour, chess_rl_vs_detour_50m; prints leads, crossovers, final gaps
$PY results/matched.py OUTDIR        # chess_matched_detour
$PY results/math_detour.py OUTDIR    # math_rl_vs_detour
```

Tests: `tests/special_standalone/test_rl_distill_paper_fits.py` (Table 1, its fit errors and the frontier law),
`test_rl_distill_paper_results.py` (the Section 5 scripts' printed numbers) and `test_rl_distill_paper_extract.py`
(the extractor); 16 tests, 34 s under `.venv` on CPU on 2026-12-05.

## Figure / table -> command -> snapshot

| Paper item | Command | Snapshot (`data/`) | Snapshot date (UTC) | Source page and builder | Status |
|---|---|---|---|---|---|
| `fig:rl-grid` (`rl_grid.pdf`), `fig:rl-frontier` (`rl_frontier.pdf`) | `scaling/plot_sec4.py OUTDIR` | `20m5b.json` | 2026-12-03 04:59 | Chess RL sweep page `chess_rls.html`, its `20M-5B` entry; `synth/reports/rls_report.py` on branch `jiahaoz` | Reproduces. Old 40-run grid (S1) |
| `tab:scaling-laws` (Table 1), typed by hand from the output | `scaling/table_fits.py`; the RMS errors in log10 from `scaling/plot_fits.py OUTDIR` | `20m5b.json` | same | same | Reproduces (below). Old grid (S1) |
| `fig:rl-laws` (`rl_laws.pdf`) | `scaling/plot_fits.py OUTDIR` | `20m5b.json` | same | same | Reproduces. Old grid (S1) |
| `fig:rl-laws-best` (`rl_laws_best.pdf`) | `scaling/plot_fits.py OUTDIR best` | `20m5b.json` | same | same | Reproduces. Old grid (S1) |
| Appendix text: the fits through every near-optimal setting | `scaling/ds_fit.py` | `20m5b.json` | same | same | Reproduces (below). Old grid (S1) |
| `fig:chess-results` (`chess_rl_vs_detour.pdf`), `fig:chess-results-50m` (`chess_rl_vs_detour_50m.pdf`) | `results/chess_detour.py OUTDIR` | `chess_opd_pages.json` | B1 2026-12-03 17:42, B2 2026-12-02 17:38, B3 2026-12-03 17:39 | The bands' RL vs distillation pages `chess_opd.html`, `chess_opd_b2.html`, `chess_opd_b3.html`; the synth report builders (branch `jiahaoz`; see "Snapshots") | Reproduces. B3 partial (S3); TIS runs, IcePop text (S4) |
| `fig:chess-matched` (`chess_matched_detour.pdf`) | `results/matched.py OUTDIR` | `chess_matched_b3.json` | 2026-12-03 17:52 | B3 start-matched page, artifact `WK1tNDQr6xQ4vs37RbkMpv` | Reproduces. Stale: 116 of 136 runs (S3); TIS runs (S4) |
| `fig:math-results` (`math_rl_vs_detour.pdf`) | `results/math_detour.py OUTDIR` | `math_rule_pareto.json`, `math_curvesf.json`, `math_curves_steps.json`, `math_top5.json` | 2026-12-03 18:51 | TIS rerun board, artifact `5mJzsXRcAjfgfcdZnV5KoM`; the run-board builders (see "Snapshots") | Reproduces. Stale: smallest rung missing (S2) |

"Reproduces": on 2026-12-04 every script here printed the same output, byte for byte, as its original in the main
checkout's untracked `plots/paper_scaling` and `plots/paper_results`, and wrote the same PDFs outside the PDF creation
date (PNGs identical). The cleanup review of the same day found the originals' PDFs equal to the files on Overleaf
(commit `f76d51f`) outside the creation date. The paper's source comments still name the originals:
`plots/paper_results/chess.py` is `results/chess_detour.py` here and `math.py` is `results/math_detour.py`. The figure
scripts got their usage check on 2026-12-05. They were run again that day and print the numbers quoted below; the
comparison with the originals and with Overleaf was not repeated.

Numbers the paper quotes from script output:

- Table 1, from `scaling/table_fits.py` (66 budgets, 24,576 to 2,097,152 rollouts; 90% bootstrap intervals):
  `B/lr^2 = 1.2e7 D^0.603 [0.495, 0.703] = 0.423 C^0.633 [0.522, 0.749]`; `lr = 1.1e-4 D^-0.013 = 1.69e-4 C^-0.015
  [-0.090, 0.116]`; `B = 0.146 D^0.577 = 1.21e-8 C^0.603 [0.415, 0.889]`; `U = 6.87 D^0.423 = 3.71e-5 C^0.447 [0.175,
  0.635]`. RMS fit errors in log10 (and percent) for `B/lr^2`, `lr`, `B`, `U`, from `plot_fits.py`: 0.045 (10.8),
  0.074 (18.6), 0.142 (38.8), 0.135 (36.4).
- The frontier law `100 - S = 5.99e4 C^-0.191` (RMS residual 0.70 points; 59 frontier points from 65,536 rollouts
  on): the JSON line `scaling/plot_sec4.py` prints.
- Appendix, fits through every near-optimal setting: `lr ~ C^-0.014`, `B ~ C^0.571` from 16,384 rollouts on and
  `C^0.891` from 131,072: `scaling/ds_fit.py`.
- Section 5 leads, crossovers and final gaps: the output of the three `results/` scripts. The lead margin is 1.5
  points for chess (`EPS` in `chess_detour.py`) and 2 points for math.

## Snapshots

Every snapshot is the data a result page embeds, saved with `json.dump`. `extract_snapshots.py` (its docstring lists
the page constant behind each file) takes the page's HTML file as its argument and fetches nothing.

| File | Bytes | Extraction | Page the snapshot was cut from | Page builder |
|---|---|---|---|---|
| `20m5b.json` | 118,478 | `extract_snapshots.py scaling chess_rls.html` | `chess_rls.html` in the scaling session's scratchpad (`/tmp`, rebuilt by a loop there; artifact `GThxRm9GDZXrJFHT53C6kC` per the paper session's notes) | `rl-distill-scripts/synth/reports/rls_report.py`, branch `jiahaoz` |
| `chess_opd_pages.json` | 329,722 | `extract_snapshots.py chess chess_opd.html chess_opd_b2.html chess_opd_b3.html` | the three files in the scaling session's scratchpad, `/tmp/claude-1305/<project>/05a40725-80d1-4256-88d2-18c773cc73cb/scratchpad/` | at the time `~/figs/opd/build_opd.py` (B1), `~/figs/opd_b2/build_opd_b2.py` (B2), `~/figs/bands/build_opd_band.py b3` (B3), outside git; the cleanup worktree of branch `jiahaoz` (branch `cleanup/jiahaoz`) holds them as `synth/reports/opd_report.py`, uncommitted on 2026-12-05 and not on branch `jiahaoz` (not verified to rebuild the same page) |
| `chess_matched_b3.json` | 102,851 | `extract_snapshots.py matched PAGE` | saved copy of artifact `WK1tNDQr6xQ4vs37RbkMpv`: `~/.claude/projects/<project>/a6c7255d-0d99-45db-834b-a27d48d39ce1/tool-results/artifact-ed5cf46c-1796320368-3914.html` | at the time `~/figs/fkl_b3/build_page.py`, outside git; in the same cleanup worktree `synth/reports/matched_report.py`, uncommitted on 2026-12-05 (not verified) |
| `math_rule_pareto.json`, `math_top5.json`, `math_curves_steps.json`, `math_curvesf.json` | 17,155; 259,587; 181,353; 163,235 | `extract_snapshots.py math PAGE` | saved copy of artifact `5mJzsXRcAjfgfcdZnV5KoM`: same folder, `artifact-26945f3e-1796323940-b8de.html` | `build_tis_r3.py` with `build.py`, `cmp_r3.py`, `top5_r3.py`, `pareto_r3.py` in the main checkout's `.scale_train_supervisors/run-board/` (gitignored) |

`<project>` is the Claude Code project folder named after the devbox home directory. Checked on 2026-12-04:

- The extractor run on the two saved artifact copies writes `chess_matched_b3.json` and the four math files byte for
  byte as they are here.
- `20m5b.json` is the paper session's 2,683,787-byte extract (sha256
  `be230a4fe415ece67613dfb4c6d7a617dee9c656140f5e35e5a988c1c28f3c9c`) passed through
  `slim_scaling`, which keeps the lr grid and each run's validations as `[rollouts, pass@1 %, trained TFLOPs]` and
  drops the per-step training curves. The kept fields are equal to the original's, and the Section 4 scripts print the
  same numbers and write the same PDFs from it. The page's `20M-5B` entry stamped 2026-12-04 23:13 UTC gives the same
  file apart from the stamp.
- The pages behind `chess_opd_pages.json` have been rebuilt since: B1 (2026-12-03 20:20 UTC) holds the same data, B2
  is unchanged, B3 (2026-12-03 18:43 UTC) differs in 2 runs (see S3).
- Copies of the scratchpad pages from the backup of 2026-12-04 22:30 UTC are in
  `~/rl-distill-backups/20261204/volatile/` (`scratchpad-05a40725-...tar.gz`: the three `chess_opd*.html`;
  `scratchpad-af3035b5-...tar.gz`: `chess_rls.html`).

To refresh a snapshot, save the newer page, run the extractor (it writes into `data/`, or `--out DIR`), rerun the
figure script, and update the dates and statuses in this file and the expected numbers in the tests. A newer page
changes the figure and the numbers the text quotes, so do it only as a deliberate paper update.

## Known to be stale (2026-12-04)

- **S1. Section 4 rests on the old grid.** `20m5b.json` is the 40-run grid (8 batch sizes x 5 learning rates) of the
  sweep page. Section 4's two figures, Table 1 and the two appendix figures will be refit from the even-validation
  sweep (20M and 50M, 5B tokens, B1; launched 2026-12-03, still running, expected to finish about 2026-12-06 per the
  scaling session). That sweep has its own page and builder; `scaling/load.py` reads the `rls_report.py` layout, so
  the refit needs a new extraction.
- **S2. Math.** The math snapshot is the board of 2026-12-03 18:51 UTC. Its 1.7B direct-RL points cover the batch
  sizes (`mb`) 128, 512 and 2048 only (the 4B teacher's: 64, 256, 1024), and `math_detour.py` draws the faint RL
  curves for exactly those three. The smallest rung (1.7B `mb` 32, 4B `mb` 16) finished and was evaluated by
  2026-12-04 10:10Z; that entry of `rl-distill-scripts/PROGRESS_LOG.md` says it raises the RL frontier sharply below
  about 1 EF. That changes the low-compute comparison the text quotes from this figure (detour ahead by 5.6 points
  at 4.1e17 FLOPs on easy and by 3.2 near 1e18 on medium). 15 more distillation runs, from the 4B `mb` 16 teachers,
  were launched 2026-12-04 19:20Z (same log) and were running then.
- **S3. Chess snapshots are partial.** `chess_matched_b3.json`: 116 of the 136 planned distillation runs were done
  (134 listed). The page builder's log reports 138 distillation runs with validations on 2026-12-04 (23:30 UTC
  build). `chess_opd_pages.json`, B3: 148 of 150 runs were done; the page built 2026-12-03 18:43 UTC has all 150.
  The B3 page's `planned` field says 138, so `chess_detour.py` prints "148/138 runs done".
- **S4. IcePop in the text, TIS in the runs (open decision).** The paper says chess distillation uses the IcePop
  form. Every chess distillation run behind `fig:chess-results`, `fig:chess-results-50m` and `fig:chess-matched` used
  the TIS form of `fastrl.py --teacher`; the IcePop form has not been run on a pod and is not on the chess trunk. The
  user has not yet decided between a footnote and a rerun.

## Hand-typed tables

No script here writes a table. `tab:scaling-laws` is typed from `scaling/table_fits.py` (above). The others, as
the paper session reported them on 2026-12-04; paths are on branch `jiahaoz` under `rl-distill-scripts/`:

| Table | Source | Confirmed |
|---|---|---|
| `tab:chess-lr`, `tab:chess-pretrain` | `synth/reports/chess_pretrain_report.py` with `synth/configs/chess_pretrain.yaml` | yes, from the paper's source comments |
| `tab:chess-sft` | the SFT evaluation through `synth/plans/sft_plan_cot410.py` and `synth/datagen/cot_gen.py`, config `synth/configs/chess_cot410_noinj.yaml`; a rebuild with the B4 / B5 puzzles moved into the SFT set is pending | yes, from the paper's source comments |
| `tab:rl-hparams` | chess: the defaults of `synth/fastrl.py` and `synth/plans/rl_scale_plan.py`; math: the `qwen3-v2-tis-*` run configs under the main checkout's `.scale_train_supervisors/` | unconfirmed (best guess) |
| `tab:opd-hparams` | as `tab:rl-hparams`, plus the `--teacher` path of `synth/fastrl.py` | unconfirmed (best guess) |

`tab:opd-hparams` lists the IcePop range for chess; see S4.
