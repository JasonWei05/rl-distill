"""Large band datasets from the full Lichess puzzle database: per band B1-B3, 2^20 train and 300 val puzzles.

Source: database.lichess.org's puzzle CSV (CC0), banded by Rating as rl_bands.py bands the released pool (B1 [800,1200),
B2 [1200,1600), B3 [1600,2000)). Dropped: any puzzle whose PuzzleId, FEN or source game is in the SFT pool (all 91,619) or
the benchmark (B1-B5); in B1 and B2 any whose source game was played in 2022 (the pretraining corpus is Lichess Blitz and
Rapid games of 2022, arXiv 2607.16097; B3 keeps them, user 2026-12-15: without them the band is about 50k short); any whose
game never reaches the puzzle's FEN or whose prompt the task would drop; and repeated
FENs (the first kept). Puzzles are taken in quality tiers, each in a seeded random order: tier 0 RatingDeviation <= 90 and
Popularity >= 80, tier 1 RatingDeviation <= 90, tier 2 the rest; a band takes the next tier only when the one before runs
out. Every puzzle has its own game in the database, so train and val (300 drawn at random from a band's puzzles) are
disjoint by game, and by FEN string after the dedup. They are not disjoint by position (board and side to move: FENs of
two games differ in their move counters): in the built sets one validation puzzle of B1 and one of B2 have train puzzles
on the same position (B3 none), and 5 validation puzzles share a position with another band's train set. A new build
should compare positions (rl_bands_eq_cands.position) in the exclusion and the dedup; B1-B3 are left as built.

ctx (the game's SAN movetext up to the puzzle's FEN) comes from the Lichess bulk game export, one request of 300 games at a
time as Lichess asks (~27 games/s); it matches the released pool's ctx exactly (checked on 300 released puzzles).

    python datagen/rl_bands_1m.py fetch --out /tmp/jw_chess_1m   # resumable; games/<band>.jsonl, a line per fetched game
    python datagen/rl_bands_1m.py build --out /tmp/jw_chess_1m   # -> <band>/{train,val}.parquet, stats.json
    python datagen/rl_bands_1m.py build --out DIR --bands B1 B2  # only these (DIR/games as fetch left it); a band's FEN
                                                                 # dedup needs every band before it, so name a prefix of B1 B2 B3
"""
import argparse
import io
import json
import os
import sys
import time

import chess
import chess.pgn
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from datagen.rl_bands_eq_cands import game_id
from tasks import Chess

HF = "/tmp/jw_chess/hf"
BANDS = {"B1": (800, 1200), "B2": (1200, 1600), "B3": (1600, 2000)}
N_TRAIN, N_VAL = 2 ** 20, 300
SPARE = 2000  # extra kept puzzles fetched per band, for the FEN dedup
PRETRAIN_YEAR = "2022"
KEEPS_PRETRAIN_YEAR = ("B3",)  # the bands whose puzzles from games of that year stay
EXPORT = "https://lichess.org/api/games/export/_ids"
BATCH = 300  # the export's maximum ids per request


def candidates(db, seed):
    """The database's puzzles in B1-B3 outside the SFT pool and the benchmark, with band, tier and game, in take order."""
    df = pd.read_csv(db)
    df["game"] = game_id(df.GameUrl)
    df["band"] = None
    for band, (lo, hi) in BANDS.items():
        df.loc[(df.Rating >= lo) & (df.Rating < hi), "band"] = band
    df = df[df.band.notna()]
    sft = pd.read_csv(f"{HF}/chess_puzzle_training_datasets/sft/sft_dataset.csv")
    bench = pd.concat([pd.DataFrame(list(pd.read_parquet(f"{HF}/chess_puzzle_benchmark/think/test_{b}.parquet").extra_info))
                       for b in ("B1", "B2", "B3", "B4", "B5")])
    for other in (sft, bench):
        df = df[~(df.PuzzleId.isin(other.PuzzleId) | df.FEN.isin(other.FEN) | df.game.isin(set(game_id(other.GameUrl).dropna())))]
    good = df.RatingDeviation <= 90
    df["tier"] = np.where(good & (df.Popularity >= 80), 0, np.where(good, 1, 2))
    df["order"] = np.random.default_rng(seed).permutation(len(df))
    return df.sort_values(["band", "tier", "order"]).reset_index(drop=True)


def ctx_of(game, fen):
    """The game's SAN movetext up to the position fen (board and side to move), or None if it never arises."""
    node, out, board = game, [], game.board()
    while board.fen().split()[:2] != fen.split()[:2]:
        if not node.variations:
            return None
        node = node.variations[0]
        if board.turn == chess.WHITE:
            out.append(f"{board.fullmove_number}.")
        out.append(board.san(node.move))
        board.push(node.move)
    return " ".join(out)


def export(ids):
    """{game id: chess.pgn.Game} from one bulk-export request, waiting out rate limits and transient errors."""
    for attempt in range(20):
        try:
            r = requests.post(EXPORT, data=",".join(ids), params={"moves": "true", "clocks": "false", "evals": "false"},
                              headers={"Accept": "application/x-chess-pgn", "User-Agent": "chess-puzzle-research"}, timeout=600)
        except requests.RequestException as e:
            print(f"request failed ({e}); retrying", flush=True)
            time.sleep(30 * (attempt + 1))
            continue
        if r.status_code == 429:  # Lichess: wait a full minute after a 429
            time.sleep(90)
            continue
        if r.status_code >= 500:
            time.sleep(30 * (attempt + 1))
            continue
        r.raise_for_status()
        games, text = {}, io.StringIO(r.text)
        while (g := chess.pgn.read_game(text)) is not None:
            if "lichess.org/" in g.headers["Site"]:  # a malformed record parses as a game with Site "?"
                games[g.headers["Site"].rsplit("/", 1)[1]] = g
        return games
    raise RuntimeError(f"export failed 20 times for {ids[0]}...")


def verdict(task, row, game):
    """(kept, record) for one puzzle and its game (None: the export did not return it)."""
    rec = {"game": row.game}
    if game is None:
        return False, {**rec, "drop": "missing"}
    rec.update(date=game.headers.get("UTCDate", ""), event=game.headers.get("Event", ""),
               time_control=game.headers.get("TimeControl", ""))
    if rec["date"].startswith(PRETRAIN_YEAR) and row.band not in KEEPS_PRETRAIN_YEAR:
        return False, {**rec, "drop": "pretrain_year"}
    ctx = ctx_of(game, row.FEN)
    if ctx is None:
        return False, {**rec, "drop": "bad_ctx"}
    moves = row.Moves.split()
    try:
        ok = task._puzzle(b"", None, (ctx, moves[0]), moves[1:], None) is not None
    except AssertionError:  # more solver moves than the task's call budget, or a script past its width
        ok = False
    return ok, {**rec, "ctx": ctx, **({} if ok else {"drop": "long_prompt"})}


def fetch(a):
    df = candidates(a.db, a.seed)
    os.makedirs(f"{a.out}/games", exist_ok=True)
    task = Chess(slot=832)
    for band in ("B3", "B2", "B1"):  # the scarcest band first, so a shortfall shows early
        rows = df[df.band == band]
        path = f"{a.out}/games/{band}.jsonl"
        done = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
        kept = sum("drop" not in r for r in done)
        todo = rows.iloc[len(done):]  # the jsonl holds the band's candidates in take order
        print(f"{band}: {len(done)} fetched, {kept} kept, {len(todo)} candidates left", flush=True)
        with open(path, "a") as f:
            for start in range(0, len(todo), BATCH):
                if kept >= N_TRAIN + N_VAL + SPARE:
                    break
                chunk = todo.iloc[start:start + BATCH]
                games = export(chunk.game.tolist())
                for row in chunk.itertuples():
                    ok, rec = verdict(task, row, games.get(row.game))
                    kept += ok
                    f.write(json.dumps(rec) + "\n")
                f.flush()
                if start // BATCH % 100 == 0:
                    print(f"{time.strftime('%H:%M:%S')} {band}: {len(done) + start + len(chunk)} fetched, {kept} kept, "
                          f"tier {chunk.tier.iloc[-1]}", flush=True)
        print(f"{band}: done, {kept} kept", flush=True)


def build(a):
    df = candidates(a.db, a.seed)
    stats, seen = {}, set()
    for band, rows in df[df.band.isin(a.bands)].groupby("band"):
        recs = pd.DataFrame([json.loads(line) for line in open(f"{a.out}/games/{band}.jsonl")])
        got = rows.iloc[:len(recs)].reset_index(drop=True).join(recs.drop(columns="game").add_prefix("_"))
        kept = got[got._drop.isna()]
        kept = kept[~kept.FEN.isin(seen)].drop_duplicates("FEN").head(N_TRAIN + N_VAL)
        assert len(kept) == N_TRAIN + N_VAL, (band, len(kept))
        seen |= set(kept.FEN)
        val = kept.sample(N_VAL, random_state=a.seed)
        out = kept.rename(columns={"_ctx": "ctx", "_date": "Date", "_event": "Event", "_time_control": "TimeControl"})
        out = out[["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation", "Popularity", "NbPlays", "Themes", "GameUrl",
                   "OpeningTags", "ctx", "Date", "Event", "TimeControl", "tier", "band"]]
        os.makedirs(f"{a.out}/{band}", exist_ok=True)
        out.drop(val.index).assign(split="train").to_parquet(f"{a.out}/{band}/train.parquet", index=False)
        out.loc[val.index].assign(split="val").to_parquet(f"{a.out}/{band}/val.parquet", index=False)
        stats[band] = {"candidates": len(rows), "fetched": len(recs), "drops": recs["drop"].value_counts().to_dict(),
                       "tiers": kept.tier.value_counts().sort_index().to_dict(),
                       "rating": [int(kept.Rating.min()), int(kept.Rating.median()), int(kept.Rating.max())]}
    json.dump(stats, open(f"{a.out}/stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("fetch", "build"))
    ap.add_argument("--out", default="/tmp/jw_chess_1m")
    ap.add_argument("--db", default="/tmp/jw_chess_1m/lichess_db_puzzle.csv.zst")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bands", nargs="+", default=list(BANDS), help="build: the bands to write, a prefix of B1 B2 B3")
    a = ap.parse_args()
    assert a.bands == list(BANDS)[:len(a.bands)], "--bands: a prefix of B1 B2 B3 (a band is deduplicated against those before it)"
    {"fetch": fetch, "build": build}[a.step](a)


if __name__ == "__main__":
    main()
