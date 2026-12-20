"""SFT puzzles from the Lichess puzzle database that no RL set holds: per band B1-B3, N_TRAIN train and N_VAL val puzzles.

User 2026-12-20: "let's drammatically increase the number of traces to 320,000 total of unique prompts so we can do 5k
total steps on it. Let's source so there is no overlap with RL data but it's from the B1-B3 distributions."

Candidates: rl_bands_1m.candidates (the database's puzzles of B1 [800,1200), B2 [1200,1600), B3 [1600,2000) outside the
SFT pool and the benchmark, with its quality tiers: 0 RatingDeviation <= 90 and Popularity >= 80, 1 RatingDeviation <=
90, 2 the rest) without every puzzle that shares its PuzzleId, FEN, position (board and side to move) or source game
with an RL set: the 2^20-puzzle bands (rl_bands_1m.py, train and val), the band sets of rl_bands.py and rl_bands_eq.py
(--rl-sets: a directory of <set>/{train,val}.csv) and the released RL files. Left on 2026-12-20: B1 607,321, B2 387,139,
B3 169,495. The 2^20 bands took tiers 0 and 1 of the games not played in 2022 (B3: of any year), so what is left is
  B1, B2  the puzzles of 2022 games (tier 0: 160k and 182k; tier 1: 23k and 18k), tier 1's rest and tier 2 (409k, 140k)
  B3      2k of tier 0, 80k of tier 1, 90k of tier 2
A band takes its left puzzles in tier order, a tier in rl_bands_1m's seeded order, tier 2 by RatingDeviation (the most
settled ratings first).
build also leaves out a puzzle whose faced position (board and side to move after the trigger move: what the solver
plays from) is an RL puzzle's, a benchmark puzzle's or an earlier kept puzzle's. The checks above compare the position
before the trigger move, which misses two trigger moves that reach the same position (king and pawn endings mostly),
and the benchmark's FEN field is the faced position, which a comparison with the database's FEN never matches. The
pool of 2026-12-20 (S3 chess/cot320/in) was built before this check: 644 of its 320,900 puzzles (639 train, 5 val)
face a position an RL puzzle faces, 2 train puzzles one a benchmark puzzle faces (dVLTG, NWOKw), and 113 train
puzzles share theirs with another of the pool; their games, hence their prompts, differ.
--year2022 keep (default): whatever the game's year. B1 and B2 are then tier 0 puzzles of 2022 games: the quality of
the RL bands, but the pretraining corpus is Lichess 2022, so a puzzle's game may be in it (a prompt the SFT trains on,
not one a model is evaluated on; B3's RL band keeps such games too). --year2022 drop: B1 and B2 leave them out as their
RL bands do, and are then mostly tier 2 (B3 keeps them, as its RL band does).

ctx (the game's SAN movetext up to the puzzle's FEN): the earlier fetch's record where it kept one (--known, read only:
B3's; in B1 and B2 it dropped a 2022 game before reading its moves), else the Lichess bulk game export as
rl_bands_1m.py fetch (300 games a request, ~27 games/s).

    python datagen/sft_pool.py fetch --out /tmp/jw_chess_sft320   # resumable; games/<band>.jsonl, a line per candidate in take order
    python datagen/sft_pool.py build --out /tmp/jw_chess_sft320   # -> puzzles.json (cot_gen.py gen --puzzles), puzzles.parquet, stats.json
--train B1 B2 B3 (both steps; default N_TRAIN): another number of train puzzles a band. A larger pool continues an
earlier fetch: copy its games/ into the new --out (the take order is the same, so its records are the new pool's first
lines) and fetch settles only what is missing. Supply on 2026-12-20, by the share the first fetch kept: B1 about
599,000, B2 383,000, B3 165,500 (B3's rest is tier 2).
A puzzle of puzzles.json: index (its PuzzleId), split (train / val), band, rating, pgn (the game through the trigger
move, as tasks.Chess writes an RL prompt's game) and moves_list (the trigger move, then the solution line).
An --out that holds puzzles.json is left as it is: build exits.
"""
import argparse
import io
import json
import multiprocessing
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from datagen import rl_bands_1m as M
from datagen.rl_bands_eq_cands import game_id, position

BANDS = ("B1", "B2", "B3")
N_TRAIN, N_VAL = {"B1": 106667, "B2": 106667, "B3": 106666}, 300  # 320,000 train: 5,000 SFT steps of 64, one pass
SPARE = 1500  # extra kept puzzles a band reads, for the position dedup
KEEPS_2022 = ("B3",)  # with --year2022 drop: the bands that keep the puzzles of 2022 games (as their RL bands do)


def rl_puzzles(m1, sets, hf):
    """PuzzleId, FEN, Moves and GameUrl of every RL puzzle: the 2^20 bands under m1, the band sets under `sets`, the
    released files."""
    cols = ["PuzzleId", "FEN", "Moves", "GameUrl"]
    parts = [pd.read_parquet(f"{m1}/{b}/{s}.parquet", columns=cols) for b in BANDS for s in ("train", "val")]
    parts += [pd.read_csv(os.path.join(sets, d, f"{s}.csv"), usecols=cols) for d in sorted(os.listdir(sets)) for s in ("train", "val")]
    parts += [pd.read_csv(f"{hf}/chess_puzzle_training_datasets/rl/{f}", usecols=cols) for f in ("rl_dataset.csv", "rl_dataset_easy_skewed.csv")]
    return pd.concat(parts, ignore_index=True)


def _faced(rows):
    import chess
    out = []
    for fen, moves in rows:
        board = chess.Board(fen)
        board.push_uci(moves.split()[0])
        out.append(" ".join(board.fen().split()[:2]))
    return out


def faced(df, workers=1, chunk=20000):
    """The position the solver faces in every puzzle of df (FEN before the trigger move, Moves from the trigger move):
    board and side to move after the trigger move, as position() writes one."""
    rows = list(zip(df.FEN, df.Moves))
    if workers == 1 or len(rows) <= chunk:
        return pd.Series(_faced(rows), index=df.index, dtype=object)
    with multiprocessing.Pool(workers) as pool:
        parts = pool.map(_faced, [rows[i:i + chunk] for i in range(0, len(rows), chunk)])
    return pd.Series([k for part in parts for k in part], index=df.index, dtype=object)


def taken(rl, hf, workers=1):
    """The faced positions no SFT puzzle may share: every RL puzzle's (rl: rl_puzzles) and every benchmark puzzle's (the
    benchmark's FEN is the position after the trigger move, its original_FEN the one before)."""
    bench = pd.concat([pd.DataFrame(list(pd.read_parquet(f"{hf}/chess_puzzle_benchmark/think/test_{b}.parquet").extra_info))
                       for b in ("B1", "B2", "B3", "B4", "B5")])
    return set(faced(rl.dropna(subset=["FEN", "Moves"]), workers)) | set(position(bench.FEN))


def left(df, rl):
    """The rows of df that share no PuzzleId, FEN, position or source game with the RL puzzles."""
    shared = (df.PuzzleId.isin(rl.PuzzleId) | df.FEN.isin(rl.FEN) | position(df.FEN).isin(set(position(rl.FEN)))
              | game_id(df.GameUrl).isin(set(game_id(rl.GameUrl).dropna())))
    return df[~shared]


def take_order(df):
    """Candidates in the order a band takes them: by tier, a tier in its seeded order, tier 2 by RatingDeviation first."""
    return df.assign(_rd=np.where(df.tier == 2, df.RatingDeviation, 0)).sort_values(["band", "tier", "_rd", "order"]).drop(columns="_rd").reset_index(drop=True)


def known(path):
    """{game: its record} of an earlier fetch's games/<band>.jsonl ({} if there is none)."""
    return {r["game"]: r for r in map(json.loads, open(path))} if os.path.exists(path) else {}


def settle(row, old, keep2022):
    """What an earlier record says of a candidate: its record to reuse (a kept ctx, or a drop that stands), or None when
    its game must be fetched (no record, or a 2022 game the earlier fetch dropped unread that this pool keeps)."""
    if old is None:
        return None
    rec = {"PuzzleId": row.PuzzleId, **old}
    if old.get("drop") == "pretrain_year":
        return None if keep2022 else rec
    if "drop" not in old and str(old.get("date", "")).startswith(M.PRETRAIN_YEAR) and not keep2022:
        return {**{k: v for k, v in rec.items() if k != "ctx"}, "drop": "pretrain_year"}
    return rec


def verdict(task, row, game, keep2022):
    """The record of a candidate whose game was fetched (None: the export did not return it): its ctx, or why it is dropped."""
    rec = {"PuzzleId": row.PuzzleId, "game": row.game}
    if game is None:
        return {**rec, "drop": "missing"}
    rec.update(date=game.headers.get("UTCDate", ""), event=game.headers.get("Event", ""), time_control=game.headers.get("TimeControl", ""))
    if rec["date"].startswith(M.PRETRAIN_YEAR) and not keep2022:
        return {**rec, "drop": "pretrain_year"}
    ctx = M.ctx_of(game, row.FEN)
    if ctx is None:
        return {**rec, "drop": "bad_ctx"}
    moves = row.Moves.split()
    try:
        ok = task._puzzle(b"", None, (ctx, moves[0]), moves[1:], None) is not None
    except AssertionError:  # more solver moves than the task's call budget, or a script past its width
        ok = False
    return {**rec, "ctx": ctx, **({} if ok else {"drop": "long_prompt"})}


def sizes(a):
    """band -> its train puzzles: --train's three numbers, else N_TRAIN."""
    return dict(zip(BANDS, a.train)) if getattr(a, "train", None) else N_TRAIN


def candidates(a):
    df = M.candidates(a.db, a.seed)
    return take_order(left(df, rl_puzzles(a.m1, a.rl_sets, M.HF)))


def fetch(a, export=None, task=None, df=None):
    from tasks import Chess
    export, task = export or M.export, task or Chess(slot=832)
    df = candidates(a) if df is None else df
    os.makedirs(f"{a.out}/games", exist_ok=True)
    for band in a.bands:
        rows, keep = df[df.band == band], a.year2022 == "keep" or band in KEEPS_2022
        old = known(f"{a.known}/{band}.jsonl")
        path = f"{a.out}/games/{band}.jsonl"
        done = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
        kept, need = sum("drop" not in r for r in done), sizes(a)[band] + N_VAL + SPARE
        todo = rows.iloc[len(done):]  # the jsonl holds the band's candidates in take order
        print(f"{band}: {len(done)} settled, {kept} kept of {need}, {len(todo)} candidates left", flush=True)
        with open(path, "a") as f:
            for start in range(0, len(todo), M.BATCH):
                if kept >= need:
                    break
                chunk = todo.iloc[start:start + M.BATCH]
                recs = [settle(row, old.get(row.game), keep) for row in chunk.itertuples()]
                ids = [row.game for row, rec in zip(chunk.itertuples(), recs) if rec is None]
                games = export(ids) if ids else {}
                for row, rec in zip(chunk.itertuples(), recs):
                    rec = rec or verdict(task, row, games.get(row.game), keep)
                    kept += "drop" not in rec
                    f.write(json.dumps(rec) + "\n")
                f.flush()
                if start // M.BATCH % 50 == 0:
                    print(f"{time.strftime('%H:%M:%S')} {band}: {len(done) + start + len(chunk)} settled, {kept} kept, "
                          f"{len(ids)} of the last {len(chunk)} fetched, tier {chunk.tier.iloc[-1]}", flush=True)
        print(f"{band}: done, {kept} kept", flush=True)


def game_text(args):
    """The game through the trigger move, as tasks.Chess._puzzle writes the game of an RL prompt (ctx, trigger)."""
    import chess
    import chess.pgn
    ctx, trigger = args
    board = chess.pgn.read_game(io.StringIO(ctx)).end().board()
    board.push_uci(trigger)
    return re.sub(r"\s*(1-0|0-1|1/2-1/2|\*)\s*$", "", str(chess.pgn.Game.from_board(board).accept(
        chess.pgn.StringExporter(headers=False, variations=False, comments=False)))).strip()


def choose(df, recs, seed, n_train=N_TRAIN, n_val=N_VAL, taken=None):
    """The kept puzzles of every band (its first n_train + n_val in take order, one a position over all bands) with their
    split: n_val of a band drawn at random as val. recs: band -> its fetch records, in the band's take order. taken (a
    set of faced positions, taken()): a puzzle that faces one of them goes, and a faced position is kept once over all
    bands; None leaves the faced positions unchecked."""
    seen, out = set(), []
    for band in BANDS:
        if not n_train[band]:
            continue
        rows = df[df.band == band]
        got = rows.iloc[:len(recs[band])].reset_index(drop=True).join(pd.DataFrame(recs[band]).drop(columns=["PuzzleId", "game"]).add_prefix("_"))
        kept = got[got._drop.isna()] if "_drop" in got else got
        pos = position(kept.FEN)
        ok = ~pos.isin(seen) & ~pos.duplicated()
        if taken is not None:
            face = faced(kept)
            ok &= ~face.isin(taken) & ~face.duplicated()
        kept = kept[ok].head(n_train[band] + n_val)
        assert len(kept) == n_train[band] + n_val, (band, len(kept), "fetch more")
        seen |= set(position(kept.FEN))
        if taken is not None:
            taken = taken | set(face[kept.index])  # the later bands leave these out too
        val = kept.sample(n_val, random_state=seed).index
        out.append(kept.assign(split=np.where(kept.index.isin(val), "val", "train")))
    return pd.concat(out, ignore_index=True)


def build(a):
    if os.path.exists(f"{a.out}/puzzles.json"):
        sys.exit(f"{a.out}/puzzles.json exists: a built pool is not rebuilt in place")
    df = candidates(a)
    recs = {b: [json.loads(line) for line in open(f"{a.out}/games/{b}.jsonl")] for b in BANDS}
    kept = choose(df, recs, a.seed, n_train=sizes(a), taken=taken(rl_puzzles(a.m1, a.rl_sets, M.HF), M.HF, a.workers))
    with multiprocessing.Pool(a.workers) as pool:
        kept["pgn"] = pool.map(game_text, zip(kept._ctx, kept.Moves.str.split().str[0]), chunksize=512)
    kept = kept.sample(frac=1, random_state=a.seed).reset_index(drop=True)  # the bands mixed: gen's shards take every 16th
    rows = [{"index": r.PuzzleId, "split": r.split, "band": r.band, "rating": int(r.Rating), "pgn": r.pgn, "moves_list": r.Moves.split()}
            for r in kept.itertuples()]
    out = kept.rename(columns={"_ctx": "ctx", "_date": "Date", "_event": "Event", "_time_control": "TimeControl"})
    out[["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation", "Popularity", "NbPlays", "Themes", "GameUrl", "OpeningTags", "ctx", "pgn",
         "Date", "Event", "TimeControl", "tier", "band", "split"]].to_parquet(f"{a.out}/puzzles.parquet", index=False)
    year = out.Date.astype(str).str[:4]
    stats = {b: {"left": int((df.band == b).sum()), "settled": len(recs[b]),
                 "drops": pd.Series([r.get("drop") for r in recs[b]]).value_counts().to_dict(),
                 "train": int(((out.band == b) & (out.split == "train")).sum()), "val": int(((out.band == b) & (out.split == "val")).sum()),
                 "tiers": out[out.band == b].tier.value_counts().sort_index().to_dict(),
                 "games of 2022": int(((out.band == b) & (year == M.PRETRAIN_YEAR)).sum()),
                 "rating": [int(v) for v in np.percentile(out[out.band == b].Rating, [0, 50, 100])],
                 "rating deviation": [int(v) for v in np.percentile(out[out.band == b].RatingDeviation, [5, 50, 95])]} for b in BANDS}
    json.dump(stats, open(f"{a.out}/stats.json", "w"), indent=1)
    json.dump(rows, open(f"{a.out}/puzzles.json", "w"))
    print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("fetch", "build"))
    ap.add_argument("--out", default="/tmp/jw_chess_sft320")
    ap.add_argument("--db", default="/tmp/jw_chess_1m/lichess_db_puzzle.csv.zst")
    ap.add_argument("--m1", default="/tmp/jw_chess_1m", help="the 2^20 bands: <band>/{train,val}.parquet")
    ap.add_argument("--known", default="/tmp/jw_chess_1m/games", help="the earlier fetch's <band>.jsonl (read only)")
    ap.add_argument("--rl-sets", default="/tmp/jw_chess/rl_sets", help="a directory of <set>/{train,val}.csv: the other RL band sets")
    ap.add_argument("--year2022", choices=("keep", "drop"), default="keep")
    ap.add_argument("--bands", nargs="+", default=list(BANDS), help="fetch: the bands to settle")
    ap.add_argument("--train", type=int, nargs=3, metavar=("B1", "B2", "B3"), help="train puzzles a band (default: N_TRAIN, 320,000 in all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    {"fetch": fetch, "build": build}[a.step](a)


if __name__ == "__main__":
    main()
