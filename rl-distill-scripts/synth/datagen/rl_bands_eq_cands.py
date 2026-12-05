"""Top-up candidates for rl_bands_eq.py: Lichess puzzle-DB puzzles (database.lichess.org/lichess_db_puzzle.csv.zst, CC0,
decompressed: --db) outside the released RL + SFT pools and the benchmark (no shared PuzzleId, position = piece
placement + side to move, or source game), with the released pool's quality bounds (NbPlays >= 50, Popularity >= 50,
RatingDeviation <= 100, solution <= 12 moves) and the puzzle at ply >= 20 (an opening position could occur in the 2022
pretraining games), each with its band by rating (B1 [800,1200) ... B4 [2000,2400); others are dropped). The RL
validation puzzles come from the released RL pool, so no candidate shares an id, a position or a game with them.
--hf holds the released chess_puzzle_training_datasets and chess_puzzle_benchmark.

    python datagen/rl_bands_eq_cands.py --hf /tmp/jw_chess/hf --db /tmp/jw_chess/lichess/lichess_db_puzzle.csv \
        --out /tmp/jw_chess/lichess/cands.parquet
"""
import argparse

import pandas as pd


def game_id(url):
    """The source game's id of a puzzle's GameUrl (lichess.org/<id>... or lichess.org/game/<id>...)."""
    return url.str.extract(r"lichess\.org/(?:game/)?(\w{8})", expand=False)


def position(fen):
    """Piece placement and side to move: a FEN's first two fields."""
    return fen.str.split().str[:2].str.join(" ")


def band(rating):
    return pd.cut(rating, [800, 1200, 1600, 2000, 2400], right=False, labels=["B1", "B2", "B3", "B4"])


def candidates(db, used):
    """The puzzles of db in a band, within the quality bounds and at ply >= 20, that share no PuzzleId, position or
    source game with `used`; with their game, ply, nmoves (solution moves) and band."""
    db = db.assign(game=game_id(db.GameUrl), ply=db.GameUrl.str.extract(r"#(\d+)$", expand=False).astype(float),
                   nmoves=db.Moves.str.split().str.len())
    c = db[~db.PuzzleId.isin(set(used.PuzzleId)) & ~db.game.isin(set(game_id(used.GameUrl).dropna()))
           & ~position(db.FEN).isin(set(position(used.FEN)))]
    c = c[(c.NbPlays >= 50) & (c.Popularity >= 50) & (c.RatingDeviation <= 100) & (c.nmoves <= 12) & (c.ply >= 20)]
    c = c.assign(band=band(c.Rating))
    return c[c.band.notna()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", required=True, help="dir of the released dataset and benchmark files")
    ap.add_argument("--db", required=True, help="lichess_db_puzzle.csv")
    ap.add_argument("--out", required=True, help="the candidates (parquet)")
    a = ap.parse_args()
    d = f"{a.hf}/chess_puzzle_training_datasets"
    used = [pd.read_csv(f"{d}/{name}.csv") for name in ("rl/rl_dataset", "rl/rl_dataset_easy_skewed", "sft/sft_dataset")]
    used += [pd.DataFrame(list(pd.read_parquet(f"{a.hf}/chess_puzzle_benchmark/think/test_{b}.parquet").extra_info))
             for b in ("B1", "B2", "B3", "B4", "B5")]
    db = pd.read_csv(a.db, usecols=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation", "Popularity", "NbPlays", "Themes", "GameUrl"])
    c = candidates(db, pd.concat([x[["PuzzleId", "FEN", "GameUrl"]] for x in used]))
    print("candidates by band:", c.band.value_counts().sort_index().to_dict())
    c.to_parquet(a.out)


if __name__ == "__main__":
    main()
