"""plans/pt_tpp_plan.py <out dir> [round]: pretraining at a fixed number of tokens per parameter (configs/chess_tpp100.yaml)
and the tuning of its peak lr.

Every size trains on TPP = 100 tokens of games per non-embedding parameter (its parameters without the 81-word
embedding; the budget to 4 significant figures), one pass: 5m 0.5117B (999 steps of 2^19 positions), 10m 1.151B, 20m
2.046B, 50m 4.72B, 100m 10.15B, 200m 20.29B, 410m 41.11B (80,292 steps).

Rounds (ROUNDS: per size and seed, the peak rates on the sqrt-2 ladder through 1e-3):
  0  5m, 10m, 20m, 50m and 100m at seven rates each (a factor of 8 end to end, around the rate the earlier tunings
     point to); the 5m, 10m and 20m, minutes a run, with seeds 0 and 1.
  1  the 5m again: two lower rates, and two more seeds at every rate.
  2  the 20m at two lower and two higher rates, and two more seeds at every rate of the 10m and the 20m.
  3  the 200m at three rates around the one the 20m, 50m and 100m predict.
  4  the 200m at one higher rate (its lowest loss was at the highest of round 3), and the 410m at one rate.
  5  the 5m, 10m and 20m again at a smaller step (SMALL: 64, 128 and 256 rows instead of 512, about 8,000 steps each
     instead of 999, 2,248 and 3,996), their rates tuned anew with seeds 0 to 3.
  6  the 5m and the 10m at two higher rates each (their best rate rose at the smaller step).
  7  is a smaller step better still? The 5m, 10m and 20m at half and a quarter of round 5's step, three rates each.
  8  and is 512 rows right for the 50m and the 100m? Both at half and a quarter of it, three rates each.
  9  the steps round 7 found better: the 10m and the 20m at 64 rows on the ladder with seeds 0 to 3, and the 20m at 34 rows.
  10 the 50m at 256 rows (round 8: better than 512, level with 128) at the two ladder neighbours of its best rate.
  11 the 10m at 64 rows at one higher rate (round 9's highest was within 0.0013 of its best).
  12 to 14: full sweeps for a law of the step and the rate in the model size (GRID: per size and step, steps a factor of
     2 apart, the rates on the ladder; only the runs rounds 0 to 11 lack). 12: the 5m, 10m, 20m and 50m; 13: the 100m at
     1024 and 256 rows; 14: the 100m at 128 and 64 rows.
  15 a second seed of the 50m at 64, 128 and 256 rows (on one seed its three steps are within 0.001 of each other).
  16 every size at the step and the rate of the law fitted to rounds 0 to 15 (LAW: step = 79.3k x (N / 20.46M)^0.73
     tokens, rate = 2.36e-3 x (N / 20.46M)^-0.20, N the non-embedding parameters), each in a config of its own step.
  17 off the law's line (OFF): the 5m, 10m and 20m at 200 and 500 tokens a parameter and the 20m and 50m at 20, each a
     sweep of four steps by four rates around the size's optimum at 100. Is the optimum the size's, the compute's or
     the tokens'?
  18 round 17's sweeps with the lowest loss, or a cell within 0.5% of it, on an edge of the sweep (EDGES): the step or
     the rate past that edge.
  19 the 20m at 20 again: round 18 moved its lowest loss to the new corner (8k tokens at 7.07e-4), so a step of 4k
     (configs/chess_tpp100_b4.yaml) and the rates below.
  20 the 10m at 500: with three of its four steps in, its lowest loss is at the largest step and the highest rate
     (EDGES3): a step of 512k, and the rates past the ends of its rows.
  21 the 20m at 500: its lowest loss is inside the sweep, but the cells at both ends of the diagonal are level with it
     and their rows still falling there (EDGES4): a step of 1,024k, and the steps and rates past both ends.
  22 the models at 500 tokens a parameter, at the standard step and rate (standard(): the law continued in the compute
     and rounded): the 50m and the 100m, in the Lichess 2022 corpus in its order of release (configs/chess_l22.yaml,
     chess_l22_b256.yaml). Stopped after 1.0B and 1.2B tokens: the user wants every model on one distribution.
  23 the six models at 500 tokens a parameter (BASES: 5m to 200m) at their standard steps and rates in the shuffled
     Lichess 2022 corpus (configs/chess_l22s*.yaml: one random order of all its games, a validation set held out of it).

A job is pretrain.py, then export.py of the last checkpoint (<run>/hf) and pretrain_eval.py on it (<run>/NOCOT.json, the
job's done marker: the B1-B5 puzzles without CoT). Runs under runs/<its config>/pretrain/ (chess_tpp100; from round 5
SMALL's for the 5m, 10m and 20m). A run of the 100m and up is
data parallel on GPUS[size] GPUs, in a pod of its own (<out dir>/pt-tpp-r<round>-<size>-lr<lr>.json); the one-GPU runs
of a round are spread over its one-GPU pods (<out dir>/pt-tpp-r<round>-<i>.json): the longest first, each to the pod
with the least time so far (TOKENS_PER_S: bench/bench_pretrain.py on an H100, plus VAL for the validations), a pod's
runs shortest first (pack.py runs a one-GPU pod's runs in order).
"""

import argparse
import functools
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
import plan  # noqa: E402
from model import hf_config  # noqa: E402
from pretrain import run_name  # noqa: E402

CONFIG, TPP = "chess_tpp100", 100
# from round SMALL_FROM the sizes with under 8,000 steps of chess_tpp100's 512 rows train at a smaller step, about 8,000
# steps each (configs/chess_tpp100_b<rows>.yaml: the same recipe and corpus order, <rows> rows of 1024 a step)
SMALL, SMALL_FROM = {"5m": "chess_tpp100_b64", "10m": "chess_tpp100_b128", "20m": "chess_tpp100_b256"}, 5
PUZZLES = "chess_nocot"  # data/chess_nocot/puzzles.json (pretrain_eval.py build)
RUNG = lambda k: float(f"{1e-3 * 2 ** (k / 2):.3g}")  # the sqrt-2 ladder through 1e-3: ..., 2e-3, 2.83e-3, 4e-3, 5.66e-3, ...
GPUS = {"5m": 1, "10m": 1, "20m": 1, "50m": 1, "100m": 2, "200m": 8, "410m": 8}
# round -> (one-GPU pods, {(size, seed): its rates})
ROUNDS = {0: (12, {**{(size, seed): [RUNG(k) for k in range(2, 9)] for size in ("5m", "10m", "20m") for seed in (0, 1)},  # 2e-3 ... 1.6e-2
                   ("50m", 0): [RUNG(k) for k in range(1, 8)],     # 1.41e-3 ... 1.13e-2
                   ("100m", 0): [RUNG(k) for k in range(0, 7)]}),  # 1e-3 ... 8e-3
          # 2026-12-12: the 5m's two seeds differ by up to 0.05 (999 steps: a run never leaves its early phase) and on
          # their mean 2e-3, the lowest rate, ties the best: 1e-3 and 1.41e-3, and seeds 2 and 3 at every rate
          1: (3, {**{("5m", seed): [RUNG(0), RUNG(1)] for seed in (0, 1)},
                  **{("5m", seed): [RUNG(k) for k in range(0, 9)] for seed in (2, 3)}}),
          # 2026-12-12: the 20m's seed mean is flat within its seed noise (0.007) from 2e-3 to 1.6e-2, and 1.6e-2, the
          # highest rate, is within 0.001 of the best: two rates lower and two higher (1e-3 ... 3.2e-2), and seeds 2 and
          # 3 at every rate of the 10m and the 20m
          2: (10, {**{("20m", seed): [RUNG(0), RUNG(1), RUNG(9), RUNG(10)] for seed in (0, 1)},
                   **{("20m", seed): [RUNG(k) for k in range(0, 11)] for seed in (2, 3)},
                   **{("10m", seed): [RUNG(k) for k in range(2, 9)] for seed in (2, 3)}}),
          # 2026-12-12: the fitted optima fall from the 20m up (20m 8.1e-3, 50m 4.9e-3, 100m 2.5e-3: about N^-0.74), which
          # puts the 200m near 1.5e-3: 1.41e-3 and one rate either side
          3: (0, {("200m", 0): [RUNG(0), RUNG(1), RUNG(2)]}),  # 1e-3, 1.41e-3, 2e-3
          # 2026-12-12: the 200m is flat within 0.0005 from 1e-3 to 2e-3 (0.4098, 0.4094, 0.4093) and lowest at 2e-3, the
          # highest rate (fitted optimum 1.9e-3): 2.83e-3 closes its bracket. The 410m at one rate: the fitted optima of the
          # 20m to the 200m fall as N^-0.67, which puts the 410m's at 1.1e-3 to 1.2e-3, and the 100m and 200m alone
          # (N^-0.4) at 1.45e-3; 1.41e-3 is the ladder rate nearest the middle of that range
          4: (0, {("200m", 0): [RUNG(3)], ("410m", 0): [RUNG(1)]}),  # 2.83e-3; 1.41e-3
          # 2026-12-13 (user): the 5m, 10m and 20m again at SMALL's steps, their rates tuned anew. A smaller batch usually
          # wants a lower rate (the 2^19 optima: 2.65e-3, 4.6e-3, 8.1e-3; the 20m at 2^18 and 1B still preferred 8e-3 to
          # 5.66e-3): nine or ten rates from a fifth of the 2^19 optimum to over twice it, seeds 0 to 3
          5: (12, {**{("5m", seed): [RUNG(k) for k in range(-2, 7)] for seed in range(4)},     # 5e-4 ... 8e-3
                   **{("10m", seed): [RUNG(k) for k in range(-1, 8)] for seed in range(4)},    # 7.07e-4 ... 1.13e-2
                   **{("20m", seed): [RUNG(k) for k in range(0, 10)] for seed in range(4)}}),  # 1e-3 ... 2.26e-2
          # 2026-12-13: at the smaller step the 5m and the 10m are both best at 4e-3 (four-seed means 0.6162 and 0.5508),
          # above their 2^19 optima, and rise only by 0.007 to the highest rate tried (8e-3, 1.13e-2): two rates higher each
          6: (4, {**{("5m", seed): [RUNG(7), RUNG(8)] for seed in range(4)},     # 1.13e-2, 1.6e-2
                  **{("10m", seed): [RUNG(8), RUNG(9)] for seed in range(4)}}),  # 1.6e-2, 2.26e-2
          # 2026-12-13 (user: test other steps, a half and a quarter, without many rates; near optimal for every size): a
          # key's third item is the config of its runs. Three rates a factor of 2 apart around the best one of the size's
          # step so far (their curves are flat over a factor of 2 to 4), seeds 0 and 1
          7: (4, {**{("5m", seed, c): [RUNG(1), RUNG(3), RUNG(5)] for seed in (0, 1) for c in ("chess_tpp100_b32", "chess_tpp100_b16")},
                  **{("10m", seed, c): [RUNG(1), RUNG(3), RUNG(5)] for seed in (0, 1) for c in ("chess_tpp100_b64", "chess_tpp100_b32")},
                  **{("20m", seed, c): [RUNG(2), RUNG(4), RUNG(6)] for seed in (0, 1) for c in ("chess_tpp100_b128", "chess_tpp100_b64")}}),
          # the 50m (best 4e-3 at 512 rows) and the 100m (2e-3) at 256 and 128 rows: around the 512-row best rate, and a
          # rung lower at 128 rows (a smaller batch usually wants a lower rate; the 5m and 10m did not)
          8: (6, {("50m", 0, "chess_tpp100_b256"): [RUNG(2), RUNG(4), RUNG(6)],     # 2e-3, 4e-3, 8e-3
                  ("50m", 0, "chess_tpp100_b128"): [RUNG(1), RUNG(3), RUNG(5)],     # 1.41e-3, 2.83e-3, 5.66e-3
                  ("100m", 0, "chess_tpp100_b256"): [RUNG(0), RUNG(2), RUNG(4)],    # 1e-3, 2e-3, 4e-3
                  ("100m", 0, "chess_tpp100_b128"): [RUNG(-1), RUNG(1), RUNG(3)]}),  # 7.07e-4, 1.41e-3, 2.83e-3
          # 2026-12-13: round 7's two-seed means. The 20m falls with its step, 0.5157 (256 rows, four seeds), 0.5094 (128),
          # 0.5057 (64), and at 64 rows is best at 2e-3, the lowest rate tried there (4e-3 0.5119): its rates on the
          # ladder from 1e-3 to 4e-3 at 64 rows with seeds 0 to 3, and 34 rows (63,937 steps; the rows hold every step)
          # at three rates. The 10m: 0.5508 (128 rows), 0.5477 (64, at 2.83e-3), 0.5505 (34), within its seed noise:
          # 64 rows on the ladder from 1.41e-3 to 5.66e-3 with seeds 0 to 3. (The 5m: 0.6162, 0.6156, 0.6201 at 64, 34
          # and 18 rows: 64 rows stay.) Only the runs round 7 lacks
          9: (6, {**{("10m", seed, "chess_tpp100_b64"): [RUNG(2), RUNG(4)] for seed in (0, 1)},                 # 2e-3, 4e-3
                  **{("10m", seed, "chess_tpp100_b64"): [RUNG(k) for k in range(1, 6)] for seed in (2, 3)},     # 1.41e-3 ... 5.66e-3
                  **{("20m", seed, "chess_tpp100_b64"): [RUNG(0), RUNG(1), RUNG(3)] for seed in (0, 1)},        # 1e-3, 1.41e-3, 2.83e-3
                  **{("20m", seed, "chess_tpp100_b64"): [RUNG(k) for k in range(0, 5)] for seed in (2, 3)},     # 1e-3 ... 4e-3
                  **{("20m", seed, "chess_tpp100_b32"): [RUNG(-1), RUNG(1), RUNG(3)] for seed in (0, 1)}}),     # 7.07e-4, 1.41e-3, 2.83e-3
          # 2026-12-13: round 8's 50m. 256 rows: 0.4521 (2e-3), 0.4497 (4e-3), 0.4545 (8e-3); 128 rows: 0.4512 (1.41e-3),
          # 0.4506 (2.83e-3), 0.4575 (5.66e-3); 512 rows: 0.4538 at 4e-3. Parabolas through each put both smaller steps
          # at 0.450 (256 rows at 3.6e-3, 128 rows at 2.1e-3): 256 rows it is, and its two ladder neighbours of 4e-3
          10: (2, {("50m", 0, "chess_tpp100_b256"): [RUNG(3), RUNG(5)]}),  # 2.83e-3, 5.66e-3
          # 2026-12-13: round 9's 10m at 64 rows (four-seed means): 0.5541 (1.41e-3), 0.5494, 0.5485 (2.83e-3), 0.5520,
          # 0.5498 (5.66e-3): the highest rate is within 0.0013 of the best, so one rate higher
          11: (2, {("10m", seed, "chess_tpp100_b64"): [RUNG(6)] for seed in range(4)})}  # 8e-3
TOKENS_PER_S = {"5m": 4.2e6, "10m": 2.6e6, "20m": 1.84e6, "50m": 0.69e6, "100m": 0.394e6, "200m": 0.202e6, "410m": 0.113e6}  # per H100
VAL = 1.15  # a run's time over its training steps' (a validation every 10 steps)


def parameters(size):
    """(all, without the embedding) parameters of ARCH[size] over the corpus's vocabulary (the head is the embedding)."""
    c = hf_config(size, plan.config(CONFIG)["corpus"]["vocab"], 1)
    H, d = c["hidden_size"], c["head_dim"]
    attn = (2 * c["num_attention_heads"] + 2 * c["num_key_value_heads"]) * d * H + 2 * d  # q, o, k, v; the q and k head norms
    body = c["num_hidden_layers"] * (attn + 3 * c["intermediate_size"] * H + 2 * H) + H   # + the MLP, two norms; the last norm
    return c["vocab_size"] * H + body, body


@functools.lru_cache(maxsize=None)
def tokens(size, tpp=TPP):
    """A size's token budget: TPP (round 17: tpp) x its non-embedding parameters, to 4 significant figures."""
    return float(f"{tpp * parameters(size)[1]:.4g}")


def config(size, rnd=0):
    """The config a size's runs of a round are in."""
    return SMALL[size] if rnd >= SMALL_FROM and size in SMALL else CONFIG


def steps(size, rnd=0):
    return int(tokens(size)) // step_tokens(config(size, rnd))


def runs(rnd=0):
    """(size, lr, seed, config) of every run of a round: a key of ROUNDS is (size, seed), its runs in the size's config of
    that round (config()), or (size, seed, config), or (size, seed, config, tokens a parameter): its runs are then
    (size, lr, seed, config, tokens a parameter)."""
    return [(k[0], lr, k[1], k[2] if len(k) > 2 else config(k[0], rnd), *k[3:]) for k, lrs in ROUNDS[rnd][1].items() for lr in lrs]


# 2026-12-13 (user: fit the law of the step and the rate with full sweeps, the steps a factor of 2 apart and the rates on
# the ladder; then every size at the law's optimum). GRID: per size and config the rungs (first, last) and the seeds of
# its sweep at that step; rounds GRID_FROM and up are the runs of it that rounds 0 to 11 lack. The steps reach two
# factors of 2 below and above the best step so far, or to where the loss is 0.5% over the size's best (the 5m: 8k to
# 512k tokens; 10m: 16k to 512k; 20m: 16k to 512k; 50m: 64k to 512k; 100m: 64k to 1024k). The sweeps of rounds 0 to 11
# that are whole already are not listed (5m 64 and 512 rows, 10m 64, 128 and 512, 20m 256 and 512, 50m 256 and 512,
# 100m 512). A step's rungs are around the rate the runs so far point to there (the best rate rises with the step,
# about step^0.7 at one size, and falls with the size at one step): seven rungs for the 5m, 10m and 20m, five or six
# for the 50m and 100m (hours a run). Seeds: four where a run takes minutes, two at 18 rows for the 10m and 20m (40 and
# 75 minutes a run), one for the 50m and 100m (their curves are smooth in the rate).
GRID = {"5m": {"chess_tpp100_b8": (-3, 3, 4), "chess_tpp100_b16": (-2, 4, 4), "chess_tpp100_b32": (0, 6, 4),
               "chess_tpp100_b128": (1, 7, 4), "chess_tpp100_b256": (1, 7, 4)},
        "10m": {"chess_tpp100_b16": (-2, 4, 2), "chess_tpp100_b32": (-1, 5, 4), "chess_tpp100_b256": (2, 8, 4)},
        "20m": {"chess_tpp100_b16": (-3, 1, 2), "chess_tpp100_b32": (-3, 3, 4), "chess_tpp100_b64": (-1, 5, 4),
                "chess_tpp100_b128": (0, 6, 4)},
        "50m": {"chess_tpp100_b64": (-1, 3, 1), "chess_tpp100_b128": (0, 5, 1)},
        "100m": {"chess_tpp100_b1024": (1, 5, 1), "chess_tpp100_b256": (0, 4, 1), "chess_tpp100_b128": (-2, 3, 1),
                 "chess_tpp100_b64": (-4, 0, 1)}}
GRID_FROM = 12


def lacking(cells):
    """{(size, seed, config): its rates} of GRID's sweeps `cells` ((size, config)) without the runs of rounds 0 to 11."""
    have = {r for rnd in range(GRID_FROM) for r in runs(rnd)}
    out = {}
    for size, cfg in cells:
        first, last, seeds = GRID[size][cfg]
        for seed in range(seeds):
            lrs = [RUNG(k) for k in range(first, last + 1) if (size, RUNG(k), seed, cfg) not in have]
            if lrs:
                out[(size, seed, cfg)] = lrs
    return out


ROUNDS[12] = (16, lacking([(size, cfg) for size in ("5m", "10m", "20m", "50m") for cfg in GRID[size]]))
ROUNDS[13] = (0, lacking([("100m", "chess_tpp100_b1024"), ("100m", "chess_tpp100_b256")]))
ROUNDS[14] = (0, lacking([("100m", "chess_tpp100_b128"), ("100m", "chess_tpp100_b64")]))
# 2026-12-13: round 12's 50m, on its one seed: 0.4505 (64 rows, at 1.41e-3), 0.4506 (128, 2.83e-3), 0.4497 (256, 4e-3),
# 0.4538 (512, 4e-3). Three steps within 0.0009, when a seed moves the 20m by 0.003: its best step is open by a factor of
# 4. A second seed at every rate of its 64, 128 and 256 rows, a pod a run (the GPUs round 12 freed, while round 14 runs)
ROUNDS[15] = (16, {("50m", 1, "chess_tpp100_b64"): [RUNG(k) for k in range(-1, 4)],    # 7.07e-4 ... 2.83e-3
                   ("50m", 1, "chess_tpp100_b128"): [RUNG(k) for k in range(0, 6)],    # 1e-3 ... 5.66e-3
                   ("50m", 1, "chess_tpp100_b256"): [RUNG(k) for k in range(2, 7)]})   # 2e-3 ... 8e-3
# 2026-12-14: the law. Rounds 12 to 15 are in (640 runs with rounds 0 to 11, none failed; the 50m's second seed is
# 0.0033 over its first at every cell, sd 0.0011, and leaves its steps in the same order: 0.4532, 0.4521, 0.4514 at 64,
# 128 and 256 rows; the 100m: 0.4283, 0.4259, 0.4263, 0.4263, 0.4291 at 64 to 1024 rows). Per size the cells within
# 0.5% of its best seed-mean loss and their geometric mean, a point a size (5m 32k tokens at 3.4e-3, 10m 53k at 2.6e-3,
# 20m 64k at 2.0e-3, 50m 149k at 2.2e-3, 100m 276k at 1.7e-3), and power laws through the five points:
#   step = 79.3k x (N / 20.46M)^0.73 tokens,  rate = 2.36e-3 x (N / 20.46M)^-0.20   (N: the non-embedding parameters)
# (the exponents +-0.06 and +-0.05; 0.63 to 0.78 and -0.13 to -0.26 over tolerances of 0.25% to 1%, the cells pooled or a
# point a size). LAW: per size the config at the law's step (to 1,000 tokens: configs/chess_tpp100_b<k tokens>.yaml)
# and the law's rate (to 3 figures). Round 16: every size there; seeds 0 to 3 for the 5m, 10m and 20m and 0 and 1 for
# the 50m (as many as the cell of its current model has), seed 0 for the 100m and up. The seed-0 run is the model.
LAW = {"5m": ("chess_tpp100_b29", 3.11e-3), "10m": ("chess_tpp100_b52", 2.65e-3), "20m": ("chess_tpp100_b79", 2.36e-3),
       "50m": ("chess_tpp100_b146", 2.00e-3), "100m": ("chess_tpp100_b255", 1.71e-3), "200m": ("chess_tpp100_b423", 1.49e-3),
       "410m": ("chess_tpp100_b709", 1.30e-3)}
LAW_SEEDS = {"5m": 4, "10m": 4, "20m": 4, "50m": 2}
ROUNDS[16] = (4, {(size, seed, cfg): [lr] for size, (cfg, lr) in LAW.items() for seed in range(LAW_SEEDS.get(size, 1))})
# 2026-12-18 (user: will the law hold at 500 tokens a parameter? "run those batch size and lr sweeps"). Every run so far
# has tokens = 100 x parameters, so the size, the tokens and the compute (their product) moved together, and the law
# fits as one in any of them: in the size as written, in the tokens with the same exponents, in the compute with half of
# them (step ~ C^0.365, rate ~ C^-0.10; DeepSeek LLM, arXiv 2401.02954: C^0.327 and C^-0.125). Off the line they part:
# at k x 100 tokens a parameter the best step is the size's own (the size alone), k^0.365 of it (the compute) or k^0.73
# of it (the tokens): 1, 1.8 or 3.2 times it at 500, and 1, 0.56 or 0.31 times it at 20; the rate moves by under a rung.
# OFF: (size, tokens a parameter) -> the rows of its four steps and the first of its four rungs: a 4 x 4 sweep from a
# step below the size's optimum at 100 (5m 32k tokens at 3.4e-3, 10m 53k at 2.6e-3, 20m 64k at 2.0e-3, 50m 149k at
# 2.2e-3) to one past where the tokens alone would put it, and the cell of the model at 100 among them. A size at 500
# has the compute of the next size at 100 (5m: the 10m's; 20m: the 50m's) and one at 20 that of the size before (50m:
# the 20m's), so the compute alone predicts measured optima. Seed 0. Round 17: 128 runs, about 100 GPU hours.
OFF = {("5m", 200): ((16, 32, 64, 128), 1), ("5m", 500): ((32, 64, 128, 256), 1),
       ("10m", 200): ((32, 64, 128, 256), 1), ("10m", 500): ((32, 64, 128, 256), 1),
       ("20m", 200): ((32, 64, 128, 256), 0), ("20m", 500): ((64, 128, 256, 512), 0),
       ("20m", 20): ((16, 32, 64, 128), 1), ("50m", 20): ((32, 64, 128, 256), 1)}
ROUNDS[17] = (24, {(size, 0, CONFIG if rows == 512 else f"{CONFIG}_b{rows}", tpp): [RUNG(k) for k in range(first, first + 4)]
                   for (size, tpp), (steps_, first) in OFF.items() for rows in steps_})
# 2026-12-18 (user: "yes add any necessary sweeps"): the five sweeps of round 17 that are in. Three have the lowest loss,
# or a cell within 0.5% of it, on an edge, so their optimum is not bracketed; EDGES: (size, tokens a parameter) -> rows
# -> the first and last rung of the runs past that edge.
#   20m at 20: lowest at its smallest step and lowest rate (16k tokens: 0.5722 at 1.41e-3, 0.5734, 0.5805, 0.5828; 32k:
#     0.5759 at 1.41e-3): 8 rows from 7.07e-4 to 2.83e-3, the two rates below at 16 rows and the one below at 32.
#   10m at 200: lowest at its highest rate (64k: 0.5313, 0.5317, 0.5308, 0.5272 at 4e-3; 128k: 0.5291 at 2.83e-3, 0.5308
#     at 4e-3): 5.66e-3 at 64 and 128 rows.
#   50m at 20: lowest at 64k and 2.83e-3 (0.4896), its smallest step within 0.5% of that (32k: 0.4914 at 1.41e-3, 0.4909
#     at 2e-3, 0.4938): 16 rows from 1e-3 to 2e-3.
#   5m at 500: lowest at 64k and 2.83e-3 (0.5606), 128k within 0.5% of that at its highest rate and still falling
#     (0.5702, 0.5648, 0.5644, 0.5619 at 4e-3): 5.66e-3 at 128 rows.
# (The 5m at 200 is bracketed: 32k at 2e-3 and 2.83e-3, 0.5848, with 16k and 64k 0.004 and more above.) Round 18: 14 runs.
EDGES = {("20m", 20): {8: (-1, 3), 16: (-1, 0), 32: (0, 0)}, ("10m", 200): {64: (5, 5), 128: (5, 5)},
         ("50m", 20): {16: (0, 2)}, ("5m", 500): {128: (5, 5)}}
ROUNDS[18] = (6, {(size, 0, f"{CONFIG}_b{rows}", tpp): [RUNG(k) for k in range(first, last + 1)]
                  for (size, tpp), rungs in EDGES.items() for rows, (first, last) in rungs.items()})
# 2026-12-19: round 18 is in. The 10m at 200 (64k: 0.5272 at 4e-3, 0.5291 at 5.66e-3), the 5m at 500 (128k: 0.5619 at
# 4e-3, 0.5631 at 5.66e-3) and the 50m at 20 (16k: 0.4923, 0.4934, 0.4962, over 0.5% above its 0.4896) are bracketed. The
# 20m at 20 is not: 8k tokens: 0.5679 at 7.07e-4, 0.5704, 0.5720, 0.5836, 0.5891; 16k: 0.5761, 0.5706 at 1e-3, 0.5722: the
# lowest loss is again at the smallest step and the lowest rate, and the best rate fell by a rung or more a halving
# (about 1.1e-3 at 16k, 7e-4 or less at 8k). Round 19: 4k tokens from 2.5e-4 to 7.07e-4, and 8k at 3.54e-4 and 5e-4.
EDGES2 = {("20m", 20): {4: (-4, -1), 8: (-3, -2)}}
ROUNDS[19] = (6, {(size, 0, f"{CONFIG}_b{rows}", tpp): [RUNG(k) for k in range(first, last + 1)]
                  for (size, tpp), rungs in EDGES2.items() for rows, (first, last) in rungs.items()})
# 2026-12-19: round 19 is in and brackets the 20m at 20 (4k tokens: 0.5837, 0.5792, 0.5760 at 5e-4, 0.5773; 8k: 0.5812,
# 0.5746, 0.5679 at 7.07e-4, 0.5704). The 10m at 500, three of its four steps in (the 32k runs are at 40%): 64k:
# 0.5026 at 1.41e-3, 0.5093, 0.5067, 0.5201; 128k: 0.5017 at 1.41e-3, 0.5037, 0.5064, 0.5093; 256k: 0.5135, 0.5101,
# 0.5109, 0.5015 at 4e-3. The lowest loss is at the largest step and the highest rate, the 256k row still falling there,
# and the 64k and 128k rows are lowest at their lowest rate: a valley along the diagonal that is open at both ends.
# Round 20: 512k tokens (chess_tpp100 itself) from 2.83e-3 to 8e-3, 256k at 5.66e-3 and 8e-3, 128k and 64k at 1e-3.
EDGES3 = {("10m", 500): {512: (3, 6), 256: (5, 6), 128: (0, 0), 64: (0, 0)}}
ROUNDS[20] = (8, {(size, 0, CONFIG if rows == 512 else f"{CONFIG}_b{rows}", tpp): [RUNG(k) for k in range(first, last + 1)]
                  for (size, tpp), rungs in EDGES3.items() for rows, (first, last) in rungs.items()})
# 2026-12-19: round 20 is in and brackets the 10m at 500 (512k: 0.5149, 0.5103, 0.5077 at 5.66e-3, 0.5106; 256k: 0.5015
# at 4e-3, 0.5019, 0.5083; 128k and 64k at 1e-3: 0.5092, 0.5104). The 20m at 500, 15 of its 16 runs in: 64k: 0.4711 at
# 1e-3, 0.4758, 0.4794; 128k: 0.4734, 0.4734, 0.4742, 0.4769; 256k: 0.4743, 0.4719, 0.4707 at 2e-3, 0.4713; 512k: 0.4797,
# 0.4746, 0.4726, 0.4709 at 2.83e-3. Its lowest loss is inside, but the cells of equal step / rate^2 (64k at 1e-3, 128k
# at 1.41e-3, 256k at 2e-3, 512k at 2.83e-3) are 0.4711, 0.4734, 0.4707, 0.4709: level to a seed's 0.003 from one corner
# to the other, the 512k row still falling at its highest rate and the 64k row at its lowest. Round 21: 1,024k tokens
# (chess_tpp100_b1024) from 2.83e-3 to 5.66e-3, 512k at 4e-3 and 5.66e-3, 64k at 7.07e-4, 32k at 7.07e-4 and 1e-3.
EDGES4 = {("20m", 500): {1024: (3, 5), 512: (4, 5), 64: (-1, -1), 32: (-1, 0)}}
ROUNDS[21] = (8, {(size, 0, CONFIG if rows == 512 else f"{CONFIG}_b{rows}", tpp): [RUNG(k) for k in range(first, last + 1)]
                  for (size, tpp), rungs in EDGES4.items() for rows, (first, last) in rungs.items()})
# 2026-12-19 (user: "I want to standardize on one way to calculate batch size and lr. since deepseek did compute, if using
# compute for us works well we should just follow that"; "and we should do the rounding"). Rounds 17 to 21 (164 runs off
# the law's line, 162 of them in): at one size the best step moves with the tokens about as k^0.76 (95%: 0.53 to 0.99),
# faster than the compute's k^0.365, but the loss is flat around it. The law continued in the compute, scored as one
# formula in every sweep, gives up 0.0031 at 200 and 500 tokens a parameter (0.0013 to 0.0049 a sweep), against 0.0025
# continued in the tokens, 0.0031 with the exponents fitted to these sweeps and 0.0075 unchanged; a seed moves a cell by
# 0.003 to 0.006. (The 20m at 500 is level, 0.4706 to 0.4709, from 64k tokens at 7.07e-4 to 512k at 2.83e-3.) So one
# formula for every run, the law's line in the compute C = parameters x tokens:
#   step = 79.3k x (C / C0)^0.365 tokens,  rate = 2.36e-3 x (C / C0)^-0.10   (C0: the 20m's at 100 tokens a parameter)
# rounded as the rounded law of 2026-12-14 was: the step to the nearest power of two, the rate to the nearest rung of the
# ladder, both in the logarithm. At 100 tokens a parameter it is that rounded law (5m 32k at 2.83e-3, 10m 64k at
# 2.83e-3, 20m 64k at 2e-3, 50m 128k at 2e-3, 100m 256k at 2e-3, 200m and 410m 512k at 1.41e-3).
STEP0, RATE0 = (79.3e3, 0.73), (2.36e-3, -0.20)  # the law: the 20m's step and rate at 100 tokens a parameter, the size's exponents


def standard(size, budget):
    """(rows, peak rate) of a run of `budget` tokens: the standard step (rows of 1024, 1,000 tokens of games each) and rate."""
    c = parameters(size)[1] * budget / (TPP * parameters("20m")[1] ** 2)  # its compute over the 20m's at 100 tokens a parameter
    return (2 ** round(math.log2(STEP0[0] / 1000 * c ** (STEP0[1] / 2))),
            RUNG(round(2 * math.log2(RATE0[0] / 1e-3 * c ** (RATE0[1] / 2)))))


# 2026-12-19 (user: "let's pretrain all of these models at 500 token per non embedding param"). Round 22: the 50m (256k at
# 2e-3, 23.6B tokens) and the 100m (512k at 1.41e-3, 50.74B) in the Lichess 2022 corpus as released (chess_tpp100's
# first 29.7B tokens, then the rest of the release; the 5m, 10m and 20m at 500 were runs of round 17 in its first 10.3B).
# Launched 05:07Z and stopped at 05:42Z, 1.0B and 1.2B tokens in (user: "ideally all data comes from the same
# distribution, meaning it should be shuffled and we also extract some smaller val dataset"): that corpus is in blocks
# of months and ratings, so a model's data depended on its budget.
ROUNDS[22] = (1, {("50m", 0, "chess_l22_b256", 500): [RUNG(2)], ("100m", 0, "chess_l22", 500): [RUNG(1)]})
# 2026-12-19 (user: "once we have all the data shuffle the data, rebuild to be pretraining corpus with train and val,
# train all models"; and, of a 410m on the 200m's tokens to sample the SFT traces, "let's not do the 400M anymore ...
# just focus on the up to 200M pretrains": the 200m will sample them). BASES: size -> its tokens a parameter. Their
# standard steps and rates: 5m 64k at 2.83e-3, 10m and 20m 128k at 2e-3, 50m 256k at 2e-3, 100m 512k at 1.41e-3, 200m
# 1,024k at 1.41e-3 (close calls of the rounding: the 50m's rate, 1.70e-3 against the rungs' boundary at 1.68e-3; the
# 200m's step, 762k against 724k; the 10m's, 93.8k against 90.5k). All six in the shuffled Lichess 2022 corpus
# (configs/chess_l22s.yaml, 512 rows a step, and chess_l22s_b<rows>.yaml; datagen/lichess_corpus.py shuffle), with
# chess_tpp100's recipe and a validation every 20.48M tokens. Round 23: the six runs, the 5m to the 50m a one-GPU pod
# each, the 100m on 2 GPUs, the 200m on 8. (The corpus: 105.82B training tokens, 466.4M games, in 361 parts; the rows
# of every step config hold every step of its runs.)
BASES = {"5m": 500, "10m": 500, "20m": 500, "50m": 500, "100m": 500, "200m": 500}
L22 = lambda rows: "chess_l22s" if rows == 512 else f"chess_l22s_b{rows}"  # the shuffled corpus's config of a step


def base(size):
    """A model of BASES as a key of ROUNDS and its rates: seed 0, at its standard step and rate, in the shuffled corpus."""
    rows, lr = standard(size, tokens(size, BASES[size]))
    return (size, 0, L22(rows), BASES[size]), [lr]


ROUNDS[23] = (4, dict(base(size) for size in BASES))
# a one-GPU job's minutes (training, export and puzzles; medians of rounds 0 to 11's pod logs) at 64 rows and up, and
# how much longer a smaller step takes (5m: 6.6 at 64 rows, 11.1 at 34, 8.3 at 18; 10m: 12.9, 22.9; 20m: 24.2, 39.9; the
# 18 rows of the 10m and 20m and the 5m's 10 rows are estimates; 4,000 tokens: twice the steps of 8,000, where the 20m
# at 20 tokens a parameter took 11.7 minutes)
MINUTES, SLOW = {"5m": 5, "10m": 11.5, "20m": 24.5, "50m": 145}, {32000: 1.8, 16000: 3.2, 8000: 3.5, 4000: 5.5}


@functools.lru_cache(maxsize=None)
def step_tokens(cfg):
    return plan.config(cfg)["pretrain"]["step_tokens"]


def hours(size, cfg=None, tpp=TPP):
    """A run's hours: from the benchmark's tokens per second, or (cfg given: rounds GRID_FROM and up, a one-GPU size) from
    the measured minutes of a job at the config's step (at TPP tokens a parameter: in proportion at another)."""
    if cfg is not None and size in MINUTES:
        return MINUTES[size] * SLOW.get(step_tokens(cfg), 1) / 60 * tpp / TPP
    return VAL * tokens(size, tpp) / TOKENS_PER_S[size] / GPUS[size] / 3600


def pods(rnd=0):
    """pod -> its runs: a pod per run on several GPUs; the one-GPU runs over the round's one-GPU pods, the longest first,
    each to the pod with the least time so far, a pod's runs shortest first."""
    out = {f"pt-tpp-r{rnd}-{r[0]}-lr{r[1]:g}" + (f"-s{r[2]}" if r[2] else "") + ("" if r[3] == config(r[0], rnd) else "-" + r[3].rsplit("_", 1)[1]):
           [r] for r in runs(rnd) if GPUS[r[0]] > 1}  # the whole run: its tokens a parameter too (round 22)
    cost = (lambda r: hours(r[0], r[3], *r[4:])) if rnd >= GRID_FROM else (lambda r: hours(r[0]))
    single = [[] for _ in range(ROUNDS[rnd][0])]
    for r in sorted((r for r in runs(rnd) if GPUS[r[0]] == 1), key=lambda r: -cost(r)):
        min(single, key=lambda p: sum(cost(q) for q in p)).append(r)
    return {**out, **{f"pt-tpp-r{rnd}-{i}": sorted(p, key=cost) for i, p in enumerate(single) if p}}


def job(size, lr, seed, cfg=CONFIG, tpp=TPP):
    """A run's job: the training, then its last checkpoint as an HF model dir and the puzzles without CoT on it."""
    j = plan.pretrain_jobs(argparse.Namespace(configs=[cfg], sizes=[size], tokens=[tokens(size, tpp)], lrs=[lr], seeds=[seed]))[0]
    run = j["run"]
    return {**j, "gpus": GPUS[size], "done": "NOCOT.json", "cmds": [
        *j["cmds"], ["export.py", "--run", run, "--step", str(int(tokens(size, tpp)) // step_tokens(cfg)), "--out", f"{run}/hf"],
        ["pretrain_eval.py", "eval", "--model", f"{run}/hf", "--puzzles", f"data/{PUZZLES}/puzzles.json", "--out", f"{run}/NOCOT.json"]]}


def plans(rnd=0):
    """pod -> its plan, for a round."""
    return {pod: {"data": [*sorted({r[3] for r in rs}), PUZZLES], "jobs": [job(*r) for r in rs]}
            for pod, rs in pods(rnd).items()}


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    rnd = int(sys.argv[2]) if len(sys.argv) == 3 else 0
    for (pod, p), rs in zip(plans(rnd).items(), pods(rnd).values()):
        with open(os.path.join(sys.argv[1], f"{pod}.json"), "w") as f:
            json.dump(p, f, indent=1)
        print(f"{pod}: {GPUS[rs[0][0]]} GPUs, {len(rs)} runs, ~{sum(hours(r[0], r[3] if rnd >= GRID_FROM else None, *r[4:]) for r in rs):.1f} h: "
              + " ".join(run_name(r[0], tokens(r[0], *r[4:]), r[1], r[2]) + ("" if r[3] == CONFIG else "@" + r[3].rsplit("_", 1)[1]) for r in rs))
