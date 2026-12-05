"""Band-balanced chess RL puzzles: per band B1-B4, --n-train train and --n-val val puzzles.

Pool: the union of the released RL files (rl/rl_dataset.csv and rl/rl_dataset_easy_skewed.csv, by PuzzleId), banded by
their `_bin` (B1 [800,1200), B2 [1200,1600), B3 [1600,2000), B4 [2000,2400); B5 is not used). Dropped: any puzzle whose
PuzzleId, FEN or source game is in the SFT pool (sft/sft_dataset.csv, all 91,619, used or not) or the benchmark (B1-B5),
any puzzle with no `ctx` (game text) or one that doesn't end at the puzzle's FEN, and any puzzle whose prompt is over
Chess.MAX_PROMPT tokens (the loader would drop it). Train and val are disjoint by source game (a game's puzzles all go
to one side). Both files keep the released schema with `_source` = existing_rl (what Chess._records reads for the rl
split), so either can be a config's `rl:` path; `split` and `_source_released` are added.
--n-train 0: every puzzle left after the val games as train (same val puzzles, and the same first puzzles of train).
--hf holds the released chess_puzzle_training_datasets and chess_puzzle_benchmark. Needs python-chess (pip install
--target /tmp/jw_chess/pylib chess; PYTHONPATH=/tmp/jw_chess/pylib).

  python datagen/rl_bands.py --out /tmp/jw_chess/rl_bands   # -> train.csv, val.csv, stats.json
  python datagen/rl_bands.py --n-train 0 --out /tmp/jw_chess/rl_bands_full   # the whole pool (B1: 24,800 train)

An --out that holds train.csv is left as it is: the script exits.
"""
import argparse
import io
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from datagen.rl_bands_eq_cands import game_id
from files import write_json
from tasks import Chess

BANDS = ("B1", "B2", "B3", "B4")  # the bands sampled (the benchmark exclusion covers B1-B5)


def shared(pool, other):
    """Which puzzles of pool have their PuzzleId, FEN or source game in `other`."""
    return (pool.PuzzleId.isin(other.PuzzleId) | pool.FEN.isin(other.FEN)
            | game_id(pool.GameUrl).isin(set(game_id(other.GameUrl).dropna())))


def split(p, n_train, n_val, seed, rng):
    """A band's puzzles p (with their `game`) as (train, val), disjoint by game: val is the first n_val puzzles of whole
    games taken in rng's order until they hold n_val; train is the other games' puzzles, shuffled (the first n_train of
    them; 0: all)."""
    games = p.game.unique().tolist()
    rng.shuffle(games)
    order = p.set_index("game").loc[games].reset_index()  # puzzles grouped by game, games in random order
    val_games, n = set(), 0
    for g, k in order.groupby("game", sort=False).size().items():
        if n >= n_val:
            break
        val_games.add(g)
        n += k
    val = order[order.game.isin(val_games)].head(n_val)
    train = order[~order.game.isin(val_games)].sample(frac=1, random_state=seed)
    return (train.head(n_train) if n_train else train), val


def main():
    import chess.pgn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", default="/tmp/jw_chess/hf", help="dir of the released dataset and benchmark files")
    ap.add_argument("--out", default="/tmp/jw_chess/rl_bands")
    ap.add_argument("--n-train", type=int, default=3000, help="per band; 0: every puzzle outside the val games")
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "train.csv")):
        sys.exit(f"{a.out}/train.csv exists: band sets are not rebuilt in place, give another --out")
    d = f"{a.hf}/chess_puzzle_training_datasets"
    pool = pd.concat([pd.read_csv(f"{d}/rl/rl_dataset_easy_skewed.csv"), pd.read_csv(f"{d}/rl/rl_dataset.csv")])
    pool = pool.drop_duplicates("PuzzleId").rename(columns={"_source": "_source_released"})
    sft = pd.read_csv(f"{d}/sft/sft_dataset.csv")
    bench = pd.concat([pd.DataFrame(list(pd.read_parquet(f"{a.hf}/chess_puzzle_benchmark/think/test_{b}.parquet").extra_info))
                       for b in ("B1", "B2", "B3", "B4", "B5")])
    stats = {"pool": len(pool)}
    for name, other in (("sft", sft), ("bench", bench)):
        bad = shared(pool, other)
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
        train, val = split(p, a.n_train, a.n_val, a.seed, rng)
        assert len(val) == a.n_val and len(train) >= a.n_train, (band, len(p), len(val), len(train))
        out["val"].append(val)
        out["train"].append(train)
        stats[band] = {"available": len(p), "rating_train": [int(train.Rating.min()), int(train.Rating.median()),
                                                             int(train.Rating.max())]}
    os.makedirs(a.out, exist_ok=True)
    for name, parts in out.items():
        df = pd.concat(parts).drop(columns="game").assign(_source="existing_rl", split=name)
        df.to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
        stats[name] = df._bin.value_counts().sort_index().to_dict()
    tr, va = out["train"], out["val"]
    assert not set(pd.concat(tr).PuzzleId) & set(pd.concat(va).PuzzleId)
    assert not set(pd.concat(tr).game) & set(pd.concat(va).game)
    write_json(os.path.join(a.out, "stats.json"), stats)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
