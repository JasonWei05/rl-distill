"""The pure parts of the chess RL band builders (datagen/rl_bands.py, rl_bands_eq_cands.py, rl_bands_eq.py,
rl_band_data.py) on synthetic puzzle rows: bands by rating, what is dropped for sharing a puzzle, position or game
with the released pools (the validation puzzles are among them), the train / val split and the top-up sizes."""

import os
import sys
import urllib.request

import numpy as np
import pandas as pd
import pytest

from data import load_config, same_build
from datagen import rl_band_data, rl_bands, rl_bands_eq, rl_bands_eq_cands

HERE = os.path.dirname(os.path.abspath(__file__))
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"


def puzzles(*rows):
    """Puzzle rows from (PuzzleId, FEN, game id) triples; the other columns pass every quality bound."""
    return pd.DataFrame([{"PuzzleId": i, "FEN": fen, "GameUrl": f"https://lichess.org/{game}/black#40", "Moves": "e2e4 e7e5",
                          "Rating": 1500, "RatingDeviation": 80, "Popularity": 90, "NbPlays": 500, "Themes": "fork short"}
                         for i, fen, game in rows])


@pytest.mark.parametrize("module, marker, args", [
    (rl_bands, "train.csv", ["--hf", "none"]),
    (rl_bands_eq, "train.csv", ["--hf", "none", "--bands", "none", "--cands", "none.parquet", "--cache", "games"]),
    (rl_band_data, "meta.json", ["--base-data", "none", "--bands", "none", "--band", "B3"])])
def test_builders_leave_an_out_dir_that_is_built(module, marker, args, tmp_path, monkeypatch):
    """The band sets and data dirs on the devbox are the local copies of the published ones, and the docstrings' commands
    name them: a builder stops before it reads, fetches or writes anything when its --out holds the file it writes."""
    pytest.importorskip("chess")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / marker).write_text("kept")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [module.__name__, *args, "--out", str(tmp_path / "out")])
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("fetched a game"))
    with pytest.raises(SystemExit, match=f"out/{marker} exists: .* not rebuilt in place"):
        module.main()
    assert (tmp_path / "out" / marker).read_text() == "kept" and os.listdir(tmp_path) == ["out"] and os.listdir(tmp_path / "out") == [marker]


def test_band_by_rating():
    """B1 [800, 1200) ... B4 [2000, 2400), none outside; rl_bands_eq.py tops up B2-B4 from the same ranges."""
    ratings = pd.Series([799, 800, 1199, 1200, 1599, 1600, 1999, 2000, 2399, 2400])
    band = rl_bands_eq_cands.band(ratings)
    assert band.tolist()[1:-1] == ["B1", "B1", "B2", "B2", "B3", "B3", "B4", "B4"] and band.isna().tolist() == [True] + [False] * 8 + [True]
    for name, (lo, hi) in rl_bands_eq.BANDS.items():
        assert rl_bands_eq_cands.band(pd.Series([lo, hi - 1])).tolist() == [name, name]
        assert rl_bands_eq_cands.band(pd.Series([lo - 1, hi])).tolist().count(name) == 0


def test_candidates_share_nothing_with_the_released_puzzles():
    """A candidate is dropped for a released puzzle's id, its source game (any URL form) or its position (whatever the
    move counters); for missing a quality bound or the ply bound; and for a rating outside the bands."""
    used = puzzles(("val01", f"{START} 5 41", "valgame1"))
    used.loc[0, "GameUrl"] = "https://lichess.org/valgame1#77"
    db = puzzles(("new01", "8/8/8/8/8/8/8/K6k w - - 0 30", "newgame1"), ("val01", "8/8/8/8/8/8/8/K6k b - - 0 30", "newgame2"),
                 ("new03", "8/8/8/8/8/8/8/K5k1 w - - 0 30", "valgame1"), ("new04", f"{START} 0 1", "newgame4"),
                 *[(f"new{k:02d}", f"8/8/8/8/8/8/8/K4k2 w - - 0 {k}", f"newgame{k}") for k in range(5, 12)])
    db.loc[3, "GameUrl"] = "https://lichess.org/game/newgame4#40"
    for row, (column, value) in zip(range(4, 11), (("NbPlays", 49), ("Popularity", 49), ("RatingDeviation", 101),
                                                 ("Moves", " ".join(["e2e4"] * 13)), ("GameUrl", "https://lichess.org/newgame9#19"),
                                                 ("Rating", 2400), ("Rating", 799))):
        db.loc[row, column] = value
    c = rl_bands_eq_cands.candidates(db, used)
    assert c.PuzzleId.tolist() == ["new01"]
    assert (c.game.item(), c.ply.item(), c.nmoves.item(), c.band.item()) == ("newgame1", 40, 2, "B2")
    edge = puzzles(("edge1", "8/8/8/8/8/8/8/K3k3 w - - 0 30", "edgegame"))
    edge = edge.assign(NbPlays=50, Popularity=50, RatingDeviation=100, Moves=" ".join(["e2e4"] * 12), Rating=2399,
                       GameUrl="https://lichess.org/edgegame/black#20")
    assert rl_bands_eq_cands.candidates(edge, used).band.tolist() == ["B4"]
    assert rl_bands_eq_cands.position(pd.Series([f"{START} 5 41"])).item() == START.rsplit(" ", 2)[0]
    assert rl_bands_eq.position is rl_bands_eq_cands.position  # one definition of a position for both scripts


def test_shared_puzzle_fen_or_game():
    """rl_bands.py's drop: the same PuzzleId, the same FEN string or the same source game, by the game id the candidates
    script reads from a GameUrl (any URL form; a position reached with other move counters is not matched here;
    rl_bands_eq.py drops those)."""
    other = puzzles(("sft01", f"{START} 0 1", "sftgame1"), ("sft02", "8/8/8/8/8/8/8/K5k1 w - - 0 30", "sftgame2"))
    other.loc[1, "GameUrl"] = "https://lichess.org/game/sftgame2#33"
    pool = puzzles(("sft01", "8/8/8/8/8/8/8/K6k w - - 0 30", "game0001"), ("rl002", f"{START} 0 1", "game0002"),
                   ("rl003", "8/8/8/8/8/8/8/K6k w - - 0 31", "sftgame1"), ("rl004", f"{START} 3 9", "game0004"),
                   ("rl005", "8/8/8/8/8/8/8/K6k w - - 0 32", "game0005"), ("rl006", "8/8/8/8/8/8/8/K6k w - - 0 33", "sftgame2"))
    assert rl_bands.shared(pool, other).tolist() == [True, True, True, False, False, True]
    assert rl_bands.game_id is rl_bands_eq_cands.game_id
    urls = pd.Series(["https://lichess.org/abcd1234/black#40", "https://lichess.org/abcd1234#40", "https://lichess.org/game/abcd1234#40"])
    assert rl_bands.game_id(urls).tolist() == ["abcd1234"] * 3


def band_pool(games=60, seed=0):
    """A band's puzzles: 1-3 per game, in a shuffled order."""
    rng = np.random.default_rng(seed)
    rows = [(f"p{g:03d}{k}", f"game{g:04d}") for g in range(games) for k in range(rng.integers(1, 4))]
    return pd.DataFrame(rows, columns=["PuzzleId", "game"]).sample(frac=1, random_state=seed).reset_index(drop=True)


@pytest.mark.parametrize("n_train", [20, 0])
def test_split_sizes_and_games(n_train):
    """val has exactly n_val puzzles; train has n_train (0: every puzzle of the other games); no game is on both sides;
    the same seed gives the same split."""
    p = band_pool()
    train, val = rl_bands.split(p, n_train, 15, 0, np.random.default_rng(0))
    assert len(val) == 15 and len(train) == (n_train or (~p.game.isin(set(val.game))).sum())
    assert not set(train.game) & set(val.game) and not set(train.PuzzleId) & set(val.PuzzleId)
    assert set(train.PuzzleId) | set(val.PuzzleId) <= set(p.PuzzleId) and train.PuzzleId.is_unique and val.PuzzleId.is_unique
    again = rl_bands.split(p, n_train, 15, 0, np.random.default_rng(0))
    assert train.equals(again[0]) and val.equals(again[1])


def test_split_of_the_whole_pool_extends_the_capped_one():
    """--n-train 0 keeps the capped build's val puzzles and starts with its train puzzles."""
    p = band_pool()
    capped, val = rl_bands.split(p, 20, 15, 0, np.random.default_rng(0))
    whole, val_whole = rl_bands.split(p, 0, 15, 0, np.random.default_rng(0))
    assert val.equals(val_whole) and whole.head(20).equals(capped) and len(whole) > 20


def survivors(**per_stratum):
    return pd.DataFrame([{"PuzzleId": f"{s}{i}", "s": s} for s, n in per_stratum.items() for i in range(n)])


def test_stratum():
    df = pd.DataFrame({"Rating": [1234, 1250, 1999], "Moves": ["a b c d", "a b", "a b c d e f"]})
    assert rl_bands_eq.stratum(df).tolist() == ["1200_4", "1250_2", "1950_6"]


@pytest.mark.parametrize("have, p, need, counts, refilled", [
    ({"A": 10, "B": 4}, {"A": 0.75, "B": 0.25}, 8, {"A": 6, "B": 2}, 0),  # the strata's proportions
    ({"A": 10, "B": 2}, {"A": 0.5, "B": 0.5}, 8, {"A": 6, "B": 2}, 2),  # B has 2 of its 4: 2 more from the rest
    ({"A": 10, "B": 5, "C": 5}, {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}, 10, {"A": 4, "B": 3, "C": 3}, 0),  # the 10th: the first's
])
def test_choose_draws_exactly_what_is_needed(have, p, need, counts, refilled):
    ok = survivors(**have)
    chosen, short = rl_bands_eq.choose(ok, pd.Series(p), need)
    assert len(chosen) == need and chosen.PuzzleId.is_unique and short == refilled
    assert chosen.s.value_counts().to_dict() == counts
    assert rl_bands_eq.choose(ok, pd.Series(p), need)[0].equals(chosen)


def test_sample_strata_takes_what_a_stratum_has():
    picks = rl_bands_eq.sample_strata(survivors(A=10, B=2), pd.Series({"A": 3, "B": 5, "C": 4, "D": 0}))
    assert picks.s.value_counts().to_dict() == {"A": 3, "B": 2}


def test_games_of_an_export_and_cached_fetch():
    """Games are keyed by their GameId tag, else by their Site URL; cached games are returned without a request."""
    one = '[Event "Rated Blitz game"]\n[Site "https://lichess.org/abcd1234"]\n[GameId "abcd1234"]\n\n1. e4 e5 *'
    two = '[Event "Rated Rapid game"]\n[Site "https://lichess.org/wxyz5678"]\n\n1. d4 d5 *'
    games = rl_bands_eq.games_of(one + "\n\n" + two + "\n")
    assert games == {"abcd1234": one + "\n", "wxyz5678": two + "\n"}
    assert rl_bands_eq.fetch(["wxyz5678", "abcd1234"], games, "/nonexistent") == two + "\n\n" + one + "\n"


def test_band_config_keeps_the_base_build():
    """The band's config passes same_build against the base's (so its SFT bases load), with the rl section on the band's
    splits and the base's other rl settings."""
    cfg = load_config(os.path.join(os.path.dirname(HERE), "configs", "chess_cot410_noinj.yaml"))
    band = rl_band_data.band_config(cfg, "chess_rlb_b3full", 300)
    assert same_build(band, cfg) and band["name"] == "chess_rlb_b3full" and cfg["name"] == "chess_cot410_noinj"
    rl = band["rl"]
    assert (rl["split"], rl["val_split"], rl["val_stride"], rl["val_prompts"], rl["val_n"]) == ("rl", "rlval", 1, 300, 16)
    assert (rl["test_freq"], rl["patience"], rl["tie_resets_patience"], rl["restart_best_on_val_n_change"]) == (10, 15, True, True)
    assert all(rl[k] == v for k, v in cfg["rl"].items() if k not in ("split", "val_split", "val_stride", "val_prompts", "val_n",
                                                                     "test_freq", "patience"))
