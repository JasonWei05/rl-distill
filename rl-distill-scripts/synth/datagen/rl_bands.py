"""Band-balanced chess RL puzzles: per band B1-B4, N_TRAIN train and N_VAL val puzzles.

Pool: the union of the released RL files (rl/rl_dataset.csv and rl/rl_dataset_easy_skewed.csv, by PuzzleId), banded by
their `_bin` (B1 [800,1200), B2 [1200,1600), B3 [1600,2000), B4 [2000,2400); B5 is not used). Dropped: any puzzle whose
PuzzleId, FEN or source game is in the SFT pool (sft/sft_dataset.csv, all 91,619, used or not) or the benchmark (B1-B5),
any puzzle with no `ctx` (game text) or one that doesn't end at the puzzle's FEN, and any puzzle whose prompt is over Chess.MAX_PROMPT tokens (the loader would drop it). Train and val are disjoint by
source game (a game's puzzles all go to one side). Both files keep the released schema with `_source` = existing_rl (what
Chess._records reads for the rl split), so either can be a config's `rl:` path; `split` and `_source_released` are added.
--n-train 0: every puzzle left after the val games as train (same val puzzles, and the same first puzzles of train).

  python datagen/rl_bands.py --out /tmp/jw_chess/rl_bands   # -> train.csv, val.csv, stats.json
  python datagen/rl_bands.py --n-train 0 --out /tmp/jw_chess/rl_bands_full   # the whole pool (B1: 24,8xx train)
"""
import argparse
import io
import json
import os
import sys

import chess
import chess.pgn
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from tasks import Chess

HF = "/tmp/jw_chess/hf"
BANDS = ("B1", "B2", "B3", "B4")  # the bands sampled (the benchmark exclusion covers B1-B5)


def game_id(url):
    return url.str.extract(r"lichess\.org/(\w{8})", expand=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/jw_chess/rl_bands")
    ap.add_argument("--n-train", type=int, default=3000, help="per band; 0: every puzzle outside the val games")
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = f"{HF}/chess_puzzle_training_datasets"
    pool = pd.concat([pd.read_csv(f"{d}/rl/rl_dataset_easy_skewed.csv"), pd.read_csv(f"{d}/rl/rl_dataset.csv")])
    pool = pool.drop_duplicates("PuzzleId").rename(columns={"_source": "_source_released"})
    sft = pd.read_csv(f"{d}/sft/sft_dataset.csv")
    bench = pd.concat([pd.DataFrame(list(pd.read_parquet(f"{HF}/chess_puzzle_benchmark/think/test_{b}.parquet").extra_info))
                       for b in ("B1", "B2", "B3", "B4", "B5")])
    stats = {"pool": len(pool)}
    for name, other in (("sft", sft), ("bench", bench)):
        bad = (pool.PuzzleId.isin(other.PuzzleId) | pool.FEN.isin(other.FEN)
               | game_id(pool.GameUrl).isin(set(game_id(other.GameUrl).dropna())))
        stats[f"dropped_{name}"] = int(bad.sum())
        pool = pool[~bad]
    stats["dropped_no_ctx"] = int(pool.ctx.isna().sum())
    pool = pool[pool.ctx.notna()]
    task = Chess(slot=832)
    ok, why = [], {"bad_ctx": 0, "long_prompt": 0}
    for r in pool.itertuples():
        board = chess.pgn.read_game(io.StringIO(r.ctx)).end().board()
        if board.fen().split()[:2] != r.FEN.split()[:2]:  # the game text must end at the puzzle's position
            ok.append(False)
            why["bad_ctx"] += 1
            continue
        ok.append(task._puzzle(b"", None, (r.ctx, r.Moves.split()[0]), r.Moves.split()[1:], None) is not None)
        why["long_prompt"] += not ok[-1]
    stats.update({f"dropped_{k}": v for k, v in why.items()})
    pool = pool[ok].assign(game=lambda x: game_id(x.GameUrl))
    rng = np.random.default_rng(a.seed)
    out = {"train": [], "val": []}
    for band in BANDS:
        p = pool[pool._bin == band]
        games = p.game.unique()
        rng.shuffle(games)
        order = p.set_index("game").loc[games].reset_index()  # puzzles grouped by game, games in random order
        val_games, n = set(), 0
        for g, k in order.groupby("game", sort=False).size().items():  # val: whole games until N_VAL puzzles
            if n >= a.n_val:
                break
            val_games.add(g)
            n += k
        val = order[order.game.isin(val_games)].head(a.n_val)
        train = order[~order.game.isin(val_games)].sample(frac=1, random_state=a.seed)
        train = train.head(a.n_train) if a.n_train else train
        assert len(val) == a.n_val and len(train) >= a.n_train, (band, len(p), len(val), len(train))
        out["val"].append(val)
        out["train"].append(train)
        stats[band] = {"available": len(p), "rating_train": [int(train.Rating.min()), int(train.Rating.median()),
                                                             int(train.Rating.max())]}
    os.makedirs(a.out, exist_ok=True)
    for split, parts in out.items():
        df = pd.concat(parts).drop(columns="game").assign(_source="existing_rl", split=split)
        df.to_csv(os.path.join(a.out, f"{split}.csv"), index=False)
        stats[split] = df._bin.value_counts().sort_index().to_dict()
    tr, va = out["train"], out["val"]
    assert not set(pd.concat(tr).PuzzleId) & set(pd.concat(va).PuzzleId)
    assert not set(pd.concat(tr).game) & set(pd.concat(va).game)
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
