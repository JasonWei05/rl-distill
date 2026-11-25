# synth: synthetic-task pipeline (data → SFT → base tuning → GRPO + TIS RL; chess: pretraining too)

One config file per environment (`configs/<name>.yaml`) drives every stage; the task (maze, sudoku or chess) is a
plug-in in `tasks.py`. Everything runs on one GPU per job, with many jobs packed per GPU on ScaleTrain pods.

| File | What |
|---|---|
| `tasks.py` | `Maze` (depth-first + wall knockout, ε-noisy shortest-path demonstrations, shortest-path reward), `Sudoku` (solver-trace demonstrations, solved-grid reward) and `Chess` (pre2post-chess, arXiv 2607.16097: Lichess puzzles with their search-trace CoT, tokenizer and benchmark; scripted multi-turn answers, their reward; `bos: true` starts the RL / evaluation prompts with `<bos>`, as the SFT rows and the pretraining games do): vocabulary, examples (CPU), `parse` + `judge` (GPU) |
| `chess_hf/` | their released tokenizer files (MIT), copied into exported chess models |
| `data.py` | config → `<split>.npy` uint8 token arrays (dev 1000 / test 1000 / val 256 / train) + `meta.json` |
| `model.py` | Qwen2 / Qwen3 run functionally on a weight dict; init, HF model directories (+ `synth.json`), the prefix-shared CUDA-graph sampler (response caches grow as the responses do; chess: the environment's replies fed after each call) |
| `supervised.py` | what `sft.py` and `pretrain.py` share: batches made in the background, AdamW and the warmup-cosine lr, the resumable run (checkpoints, state, records, logging, the step loop) |
| `sft.py` | SFT from scratch or from an HF model (`--init`; chess: their recipe), checkpoints and pass@1 screens on a schedule, the validation loss every `sft.val_every` steps |
| `corpus.py`, `pretrain.py` | a tokenized corpus of games (HF files of token ids) as uint8 parts + held-out validation games; pretraining from scratch on it (whole games packed into fixed rows, each row starting at a game's `<bos>`; next-token loss on every game token, one pass in a fixed order, warmup-cosine over the run's token budget, validation loss and checkpoints on a schedule) |
| `eval.py`, `eval_curve.py`, `export.py` | pass@k of a model or checkpoint on a split (per group: chess B1–B5); every checkpoint of a running SFT; a checkpoint as an HF model directory |
| `theirs.py` | their SFT trainer (pre2post-chess, unchanged) as a pack job, for parity |
| `tune.py` | an SFT run → one RL base per pass@1 level (checkpoint averaging + weight interpolation, sampled pass@1) |
| `fastrl.py` | GRPO with the math recipe's PPO clip x token TIS loss; `--minibatches k` updates per step on k mini-batches; `--gpus K`: data parallel, same update |
| `attn.py`, `ops.py` | Triton kernels: the sampler's cache read (`attn.read`: one pass per layer, every prompt and row to its own length; `Decoder(kernel=True)`), and the training forward's RMS norms, rotations and MLP gates with their backward passes, one pass each (`ops.py`; `Qwen2.fast`). See "RL speed" below |
| `plan.py`, `pack.py` | job plans (SFT+tune, RL grids, evals, split over pods) and the pod-side packer (GPU shares packed best-fit, multi-GPU jobs, S3 mirror from hard-link snapshots, resume) |
| `report.py`, `files.py` | maze / sudoku result tables from S3 (and the S3 helpers of the pages in `reports/`); atomic run-dir writes |
| `pretrain_eval.py`, `hf_upload.py` | a pretrained model on the benchmark's B1–B5 puzzles as games, without CoT; the chess pretraining suite's final models to the Hugging Face Hub (model cards, one collection) |
| `devloop.py` | a dev pod's task queue: benchmarks and tests of uncommitted code on a running ScaleTrain pod (tasks uploaded to S3) |
| `run_synth_st.sh`, `launch_synth_st.sh`, `launch_small_sft.sh` | ScaleTrain run-file and supervised launcher; a finished small pretraining run exported and its cot410 SFT + evaluation curve launched |
| `plans/` | the sweeps' plan builders (`pack.py` plans, written on the devbox): `chess_rl_plan.py` the chess RL grid (lr x model x batch, split over a borrowing-false and a borrowing-true pod), `rl_band_plan.py` the band RL lr sweep (per model and band, 4 lrs), `rl_scale_plan.py` the batch size x learning rate RL sweep, `sft_plan_cot410.py` SFT on the cot410 traces and its evaluation curve per pretrained model |
| `reports/` | the sweeps' results pages, each a script and its `.html` template (the grid comes from the sweep's plan builder): `chess_pretrain_report.py` the pretraining sweep (validation loss per learning rate and size, against their released checkpoints), `chess_report.py` the chess RL grid (bases, RL curves, the bigger-set SFT), `rlb_report.py` the band RL lr sweep, `rls_report.py` the batch size x learning rate sweep; `cot410_results.py` the cot410 SFT runs' B1–B5 results as a table |
| `bench/` | timing: `bench.py` an RL step per number of prompts, `bench_step.py` a fastrl step by part for one setting (sampling, update, validation; `--profile`: the update by operation), `bench_sampler.py` the sampler's time by part per decoder setting, `bench_decode.py` and `bench_refill.py` decoder A/Bs (cache growth; the chunked layout against continuous refill), `bench_attend.py` and `bench_ops.py` the two kernel modules against the operations they replace, `bench_pretrain.py` pretraining tokens/s per chunk and per number of runs sharing a GPU |
| `datagen/` | chess data builders: `cot_gen.py` search-trace CoT for SFT, sampled from one of our pretrained models; `rl_bands.py` band-balanced RL puzzles (B1–B4, train and validation); `rl_band_data.py` the RL data dir of one band |

The top level holds the modules other files import and the scripts plans name: `pack.py` runs a plan's commands
relative to this folder, and the plans on S3 name `fastrl.py`, `sft.py`, `eval.py`, ... there. The scripts in `bench/`,
`plans/`, `reports/` and `datagen/` are stand-alone: each puts this folder on its import path, so
`python reports/rls_report.py ...` runs from any directory, and a plan can name `bench/bench_step.py`.

## Configs

`configs/maze33.yaml` (ε 0.3), `maze49.yaml` (ε 0.2), `sudoku9.yaml` (40–75 clues), `sudoku9hard.yaml` (30–55),
`maze25.yaml` (reproduces the 25×25 study's data, seed base 60M), `chess.yaml` (their 85 SFT trace shards and recipe),
`chess_big.yaml` (all 180 shards, 2.3x the traces), `chess_pretrain.yaml` (their pretraining corpus and our pretraining
recipe: sections `corpus`, `pretrain`, `pack`). Sections: `task` (the task's constructor arguments), `max_response` (data / SFT
width), `data`, `sft`, `tune`, `decode` (sampling cap and KV budget for screens, tuning and RL), `rl`. A dataset's
`meta.json`, every model directory's `synth.json` and every SFT run's `run.json` carry the config; stages refuse inputs
built from a different one in a frozen section (`task`, `max_response`, `data`, `sft`): the `tune`, `decode` and `rl`
sections may change after the data is built (`data.py --config ... --out ... --refresh` updates `meta.json`; sync it to
S3 only while no pod uses the dataset).

## Run

```bash
cd rl-distill-scripts/synth; PY=/mnt/efs/jasonwei/rl-distill/.venv/bin/python
$PY data.py --config configs/sudoku9.yaml --out /tmp/synth/data/sudoku9 --workers 48       # ~30 s (maze49: ~25 min)
$PY sft.py --data /tmp/synth/data/sudoku9 --size 2XS --seed 0 --out /tmp/synth/runs/sudoku9/sft/2XS_s0 \
  --wandb-project synth-sudoku9-sft --wandb-id sudoku9-2XS-s0
$PY tune.py --run /tmp/synth/runs/sudoku9/sft/2XS_s0 --data /tmp/synth/data/sudoku9
$PY fastrl.py --base /tmp/synth/runs/sudoku9/sft/2XS_s0/tune/p3 --data /tmp/synth/data/sudoku9 \
  --out /tmp/synth/runs/sudoku9/rl/2XS_p3_s0_b64 --batch 64 --seed 0 --wandb-project synth-sudoku9-rl --wandb-id x
```

On ScaleTrain (data under `s3://scale-ml/genai/rl-distill/synth/data/<config>/`, runs under `.../synth/runs/`):

```bash
$PY plan.py sft --configs maze33 --sizes 2XS XS S --seeds 0 1 2 --out /tmp/synth/plans/sft-maze33.json
CODE_REF=<commit> TAG=synth-sft-maze33 GPUS=4 PLAN=/tmp/synth/plans/sft-maze33.json bash launch_synth_st.sh
```

## Speed (H100)

SFT, batch 128, ms per step alone: sudoku 7.6 (any size: launch-bound); maze33 2XS 20, S 34; maze49 2XS 50, S 83 (40k
steps: 5 min to 55 min; TailRL: ~80 for 2XS on 25×25). Maze SFT is compute-bound: two runs on one GPU take ~2.7x
longer each, so packing them buys little.

RL, s per step alone: sudoku 2XS 0.15 / 0.20 / 0.31 / 0.84 (16 / 64 / 256 / 1024 prompts); maze49 S (a 0% model)
0.79 at 16, 3.5 at 256, 9.4 at 1024 (decode 3.8 with a 16 GB KV budget, 7.5 with 4 GB; update 5.4, compute-bound,
most of it padding each micro-batch to its longest response). On a pod with ~4 sudoku runs per GPU each step takes
~1 s (packing ~10% better than running them one after another); the b1024 maze runs use data parallelism.

Pretraining (chess, rows of 1024 packed with whole games, bf16 compiled), game tokens per second for a run alone (rows
per forward, memory): 20m 1.84M (64, 8 GB), 50m 690K (64, 20 GB), 100m 394K (32, 16 GB), 200m 202K (32, 31 GB), 410m 113K
(16, 28 GB): 1B tokens in 9 min / 24 min / 42 min / 83 min / 2.5 h. Compiling the loss gives 1.57x; a larger chunk only a
few percent. Runs sharing a GPU lose throughput (2 x 50m: -11%, 4 x: -20%; devbox, no MPS), so each run gets a GPU. The
loader packs a step in ~10 ms on one thread.

## RL speed (chess, `fastrl.py --fast`)

`--fast` turns on four changes that leave the algorithm as it is: the sampler draws from the same distribution (other
random draws), the update is the same up to float rounding. Each also has its own flag, for comparisons.

| Flag | What it changes | Why it is faster |
|---|---|---|
| `--decode-rows` | the sampler keeps one cache per row and drops each finished row at the next compaction; a chunk takes as many prompts as fit through their whole decode (the slots per row the last chunk held, kept in the checkpoint) | the grouped layout read the caches of finished rows (about 1.4x the slots of the unfinished ones) and, from 4,096 rollouts per step on a 50m, moved caches to host memory and back (a third of the sampling time) |
| `--decode-kernel` | the caches are read by `attn.read`, one pass per layer over the prompts and one over the rows, each to its own length | no reads past a row's slot or of finished rows, no temporaries (3.0 TB/s of cache against 2.5 for the tensor operations, on an H100's 3.35), a third fewer kernels per step, and the step's graph is captured only when the layout changes |
| `--sort-rows` | the update's micro-batches are rows of like length (each row with its own prompt) | a micro-batch of whole prompts was padded to its longest response: about 1.5x the tokens and 2x the attention |
| `--fast-ops` | the update's RMS norms, rotations and MLP gates run as one-pass kernels with their own backward (`ops.py`) | the compiled `rms` / `rotate` are made for the decode step's small tensors and take several slow passes on a micro-batch (35-40% of the update) |

Sampling is bound by reading the KV cache (24.5 KB per token for the 50m and 100m, 49 KB for the 200m), not by compute, so
the 100m samples as fast as the 50m and the 200m at half the speed.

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

One H100, the first steps from the SFT base (most groups mixed: the update at its most expensive), 4 updates per step,
group size 16, means of steps 2-3 (`bench/bench_step.py`); "before" = the sweeps' settings (sampler budget 44 / 60 / 40 / 40 GB,
micro-batches 64 / 32 / 24 / 12 for the 20m / 50m / 100m / 200m), `--fast` with `--decode-mem-gb 60` and the same
micro-batches. More GPUs (`--gpus K`, the same update) and one validation:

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

Settings: the same for every model and batch size. No subset of the four parts was faster in any comparison (the
sampler's layouts from 32 to 16,384 rollouts per step on the 50m and 200m; the update with and without `--fast-ops` at
4,096 and 16,384 on every size: 1.6-2.0x on the update). The sampler's budget: 60 GB on a full GPU (68 is within 1-3% and
leaves 3 GB free; 40-44 costs 3-13% of the sampling from 4,096 rollouts per step). Micro-batches a third larger give
1-4% (the 200m: 16; twice 12 runs out of memory). The first step of a process compiles the kernels (20-40 s).
`bench/bench_sampler.py` gives the sampler's time by part.

## Tests

```bash
cd rl-distill-scripts/synth && CUDA_VISIBLE_DEVICES=0,1 AWS_PROFILE=ml-worker $PY -m pytest -q tests   # ~20 min
# on the shared devbox the 2-GPU tests hang in NCCL peer-to-peer: add NCCL_P2P_DISABLE=1
```

On a pod, `tests/run.py [pytest args]` runs them as a pack job. The chess tests need the devbox copies of their files
(skipped elsewhere).

Tasks (sudoku solver against sudoku-transfomer's traces, judge against a plain-Python reference, dataset files,
repeats), model (HF layout / logits / tokenizer, decoder log-probs with and without chunking), SFT (batches, loss against
HF, resume, stop rule), pretraining (corpus arrays, games packed into rows, the batch order, Qwen3 init and loss against
HF, chunk invariance, lr schedule, resume, export; on the devbox a released checkpoint on our validation games), tuning (the search on a run with a known pass@1 curve), fastrl (train / resume, mini-batches), pack (S3
integration), fastrl's loss against a plain-Python reference and its update's invariance to micro-batch size and GPU count.
