"""B2-B4 RL train sets the size of B1's (24,800), from the released pool plus Lichess puzzle-DB top-ups.

Kept: every puzzle in --bands/train.csv (rl_bands.py --n-train 0: the released RL pool after its decontamination; val.csv
unchanged, 300 per band). Top-up candidates (rl_bands_eq_cands.py): DB puzzles in the band's rating range [lo, hi),
NbPlays >= 50, Popularity >= 50, RatingDeviation <= 100, solution <= 12 moves, puzzle ply >= 20, sharing no PuzzleId /
position / source game with the released RL + SFT pools (all of them) or the benchmark. Sampled to the band's released
(rating 50-pt bin x solution length) distribution, oversampled; then each candidate's source game is fetched (Lichess
game export, one request at a time, cached in --cache) and kept only if it was not played in 2022 (the pretraining
corpus' year), its moves reach the puzzle FEN (ctx = the first ply-1 moves, as the released ctx) and the prompt fits
Chess.MAX_PROMPT. Exactly the needed number per stratum is then drawn (deficits filled from the other survivors).
Released B2-B4 puzzles whose position is in the SFT pool or the benchmark are dropped and replaced (rl_bands.py
compared whole FEN strings). Needs python-chess (pip install --target /tmp/jw_chess/pylib chess;
PYTHONPATH=/tmp/jw_chess/pylib).

    python datagen/rl_bands_eq_cands.py --hf ... --db ... --out /tmp/jw_chess/lichess/cands.parquet
    python datagen/rl_bands_eq.py   # -> /tmp/jw_chess/rl_bands_eq/{train.csv,val.csv,stats.json}
    python datagen/rl_band_data.py --base-data /tmp/synth/data/chess_cot410_noinj --bands /tmp/jw_chess/rl_bands_eq --band B2 \
        --out /tmp/synth/data/chess_rlb_b2full

An --out that holds train.csv is left as it is: the script exits (rl_band_data.py: one that holds meta.json).
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from datagen.rl_bands_eq_cands import position
from files import write_json
from tasks import Chess

N, OVER, SEED = 24800, 1.6, 0  # train puzzles per band; candidates fetched per top-up needed; the sampling seed
BANDS = {"B2": (1200, 1600), "B3": (1600, 2000), "B4": (2000, 2400)}
EXPORT = "https://lichess.org/api/games/export/_ids?moves=true&tags=true&clocks=false&evals=false&opening=false"


def stratum(df):
    """Each puzzle's rating 50-point bin and solution length, as <bin>_<moves>."""
    return (df.Rating // 50 * 50).astype(int).astype(str) + "_" + df.Moves.str.split().str.len().astype(str)


def sample_strata(df, counts):
    """Up to counts[s] puzzles of each stratum s of df (its column `s`)."""
    return pd.concat([df[df.s == s].sample(min(k, (df.s == s).sum()), random_state=SEED) for s, k in counts.items() if k > 0])


def choose(ok, p, need):
    """Exactly `need` of the puzzles ok, per stratum in the proportions p (rounding's remainder goes to p's first
    stratum); what a stratum lacks is drawn from the rest of ok. Returns them and the number drawn from the rest."""
    target = (p * need).round().astype(int)
    target.iloc[0] += need - target.sum()
    chosen = sample_strata(ok, target)
    short = need - len(chosen)
    if short > 0:
        rest = ok[~ok.PuzzleId.isin(chosen.PuzzleId)]
        chosen = pd.concat([chosen, rest.sample(short, random_state=SEED)])
    assert len(chosen) == need and chosen.PuzzleId.is_unique
    return chosen, max(short, 0)


def games_of(text):
    """{game id: PGN} of a Lichess export."""
    out = {}
    for pgn in re.split(r"\n\n(?=\[Event )", text):
        m = re.search(r'\[GameId "(\w+)"\]', pgn) or re.search(r'\[Site "https://lichess.org/(\w{8})', pgn)
        if m:
            out[m.group(1)] = pgn.strip() + "\n"
    return out


def load_cache(cache):
    """{game id: PGN} of every cached export file."""
    games = {}
    for name in sorted(os.listdir(cache)):
        with open(os.path.join(cache, name)) as f:
            games.update(games_of(f.read()))
    return games


def fetch(ids, games, cache):
    """Game PGNs for <= 300 ids: the cached ones (games), the rest exported from Lichess in one request and cached."""
    miss = [i for i in ids if i not in games]
    if miss:
        for attempt in range(8):
            try:
                req = urllib.request.Request(EXPORT, data=",".join(miss).encode(), headers={
                    "User-Agent": "chess-research-data-builder/1.0", "Accept": "application/x-chess-pgn", "Content-Type": "text/plain"})
                txt = urllib.request.urlopen(req, timeout=300).read().decode()
                break
            except urllib.error.HTTPError as e:
                time.sleep(65 if e.code == 429 else 10 * (attempt + 1))
            except Exception:
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError("fetch failed")
        with open(os.path.join(cache, hashlib.md5(",".join(sorted(miss)).encode()).hexdigest() + ".pgn"), "w") as f:
            f.write(txt)
        games.update(games_of(txt))
    return "\n".join(games[i] for i in ids if i in games)


def context(task, r, g):
    """(ctx, PGN headers) of puzzle r in its source game g: ctx is the game's first ply - 1 moves; None if they do not
    reach the puzzle's position or the prompt is over Chess.MAX_PROMPT."""
    n = int(r.GameUrl.rsplit("#", 1)[1])
    b, san = g.board(), []
    for i, mv in enumerate(g.mainline_moves()):
        if i >= n - 1:
            break
        san.append((f"{b.fullmove_number}. " if b.turn else "") + b.san(mv))
        b.push(mv)
    if b.fen().split()[:2] != r.FEN.split()[:2]:
        return None
    ctx = " ".join(san)
    if task._puzzle(b"", None, (ctx, r.Moves.split()[0]), r.Moves.split()[1:], None) is None:
        return None
    return ctx, "".join(f'[{k} "{v}"]\n' for k, v in g.headers.items()) + "\n"


def main():
    import chess.pgn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", default="/tmp/jw_chess/hf", help="dir of the released dataset and benchmark files")
    ap.add_argument("--bands", default="/tmp/jw_chess/rl_bands_full", help="rl_bands.py --n-train 0 output dir")
    ap.add_argument("--cands", default="/tmp/jw_chess/lichess/cands.parquet", help="rl_bands_eq_cands.py output")
    ap.add_argument("--cache", default="/tmp/jw_chess/lichess/games", help="dir of the fetched games")
    ap.add_argument("--out", default="/tmp/jw_chess/rl_bands_eq")
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "train.csv")):
        sys.exit(f"{a.out}/train.csv exists: band sets are not rebuilt in place, give another --out")
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    train, val = pd.read_csv(os.path.join(a.bands, "train.csv")), pd.read_csv(os.path.join(a.bands, "val.csv"))
    cands = pd.read_parquet(a.cands)
    sft = pd.read_csv(f"{a.hf}/chess_puzzle_training_datasets/sft/sft_dataset.csv")
    bench = pd.concat([pd.DataFrame(list(pd.read_parquet(f"{a.hf}/chess_puzzle_benchmark/think/test_{b}.parquet").extra_info))
                       for b in ("B1", "B2", "B3", "B4", "B5")])
    bad_positions = set(position(sft.FEN)) | set(position(bench.FEN))
    task = Chess(slot=832)
    cached = load_cache(a.cache)
    print(len(cached), "cached games", flush=True)
    stats, new, dropped = {}, [], []
    for band, (lo, hi) in BANDS.items():
        have_all = train[train._bin == band]
        bad = position(have_all.FEN).isin(bad_positions)
        have = have_all[~bad]
        dropped.append(have_all[bad].PuzzleId)
        need = N - len(have)
        p = stratum(have_all).value_counts(normalize=True)
        c = cands[(cands.Rating >= lo) & (cands.Rating < hi)].copy()
        c["s"] = stratum(c)
        # the candidates to fetch are counted from the band's released size, whatever was dropped from it
        picks = sample_strata(c, (p * (N - len(have_all)) * OVER).round().astype(int))
        print(band, "have", len(have), "need", need, "fetching", len(picks), flush=True)
        games, ids = {}, picks.game.unique().tolist()
        for i in range(0, len(ids), 300):
            f = io.StringIO(fetch(ids[i:i + 300], cached, a.cache))
            while (g := chess.pgn.read_game(f)) is not None:
                games[g.headers.get("GameId") or g.headers["Site"].rsplit("/", 1)[1]] = g
            if i // 300 % 20 == 0:
                print(f"  {band} fetched {min(i + 300, len(ids))}/{len(ids)} games", flush=True)
        ok, why = [], {"no_game": 0, "year_2022": 0, "bad_ctx_or_long": 0}
        for r in picks.itertuples():
            g = games.get(r.game)
            if g is None:
                why["no_game"] += 1
                continue
            if (g.headers.get("UTCDate") or g.headers.get("Date", "")).startswith("2022"):
                why["year_2022"] += 1
                continue
            x = context(task, r, g)
            if x is None:
                why["bad_ctx_or_long"] += 1
                continue
            ok.append({"PuzzleId": r.PuzzleId, "FEN": r.FEN, "Moves": r.Moves, "Rating": r.Rating, "RatingDeviation": r.RatingDeviation,
                       "NbPlays": r.NbPlays, "Popularity": r.Popularity, "Themes": r.Themes, "GameUrl": r.GameUrl,
                       "RatingBin": f"{lo}-{hi}", "ThemesList": r.Themes.split()[0], "PGN": x[1], "ctx": x[0],
                       "_source_released": "lichess_db", "_bin": band, "_source_original": "lichess_db_2026-12",
                       "_source": "existing_rl", "split": "train", "s": r.s})
        chosen, refilled = choose(pd.DataFrame(ok), p, need)
        stats[band] = {"kept_released": len(have), "dropped_released_sft_or_bench_position": int(bad.sum()), "added": need,
                       "fetched_candidates": len(picks), "dropped": why, "refilled_outside_stratum": refilled,
                       "added_rating_median": int(chosen.Rating.median()), "released_rating_median": int(have.Rating.median()),
                       "added_moves_median": float(chosen.Moves.str.split().str.len().median()),
                       "released_moves_median": float(have.Moves.str.split().str.len().median())}
        print(band, stats[band], flush=True)
        new.append(chosen.drop(columns="s"))
    full = pd.concat([train[~train.PuzzleId.isin(pd.concat(dropped))], *new], ignore_index=True)
    assert full.PuzzleId.is_unique and not set(full.PuzzleId) & set(val.PuzzleId)
    full.to_csv(os.path.join(a.out, "train.csv"), index=False)
    val.to_csv(os.path.join(a.out, "val.csv"), index=False)
    stats["train"], stats["val"] = full._bin.value_counts().sort_index().to_dict(), val._bin.value_counts().sort_index().to_dict()
    write_json(os.path.join(a.out, "stats.json"), stats)
    print(json.dumps({k: stats[k] for k in ("train", "val")}))


if __name__ == "__main__":
    main()
