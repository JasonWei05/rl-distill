"""datagen/sft_pool.py on synthetic puzzle rows: what is left outside the RL sets, the take order, what an earlier
fetch's record settles, a resumable fetch through a fake export, the split and the game text of a puzzle."""
import argparse
import io
import json

import pandas as pd
import pytest

pytest.importorskip("chess")
import chess  # noqa: E402
import chess.pgn  # noqa: E402

from datagen import sft_pool as S  # noqa: E402

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -"


def rows(*specs):
    """Candidate rows from (PuzzleId, FEN, game id, band, tier, RatingDeviation, order)."""
    return pd.DataFrame([{"PuzzleId": i, "FEN": fen, "GameUrl": f"https://lichess.org/{game}/black#40", "game": game, "Moves": "e7e5 g1f3",
                          "Rating": 1000, "RatingDeviation": rd, "Popularity": 90, "NbPlays": 500, "Themes": "fork", "OpeningTags": "",
                          "band": band, "tier": tier, "order": order} for i, fen, game, band, tier, rd, order in specs])


def test_left_shares_nothing_with_an_rl_puzzle():
    """A candidate goes for an RL puzzle's id, its FEN, its position (whatever the move counters) or its source game."""
    rl = pd.DataFrame([{"PuzzleId": "rl001", "FEN": f"{START} 0 1", "GameUrl": "https://lichess.org/rlgame01#7"}])
    df = rows(("rl001", "8/8/8/8/8/8/8/K6k w - - 0 30", "gameaaa1", "B1", 0, 80, 0), ("new01", f"{START} 0 1", "gameaaa2", "B1", 0, 80, 1),
              ("new02", f"{START} 5 41", "gameaaa3", "B1", 0, 80, 2), ("new03", "8/8/8/8/8/8/8/K6k b - - 0 30", "rlgame01", "B1", 0, 80, 3),
              ("new04", "8/8/8/8/8/8/8/K5k1 w - - 0 30", "gameaaa5", "B1", 0, 80, 4))
    assert S.left(df, rl).PuzzleId.tolist() == ["new04"]


def test_take_order():
    """By band and tier; tiers 0 and 1 in the seeded order, tier 2 by RatingDeviation (the seeded order breaks ties)."""
    df = rows(("a", "f1", "g1", "B1", 2, 120, 0), ("b", "f2", "g2", "B1", 2, 95, 5), ("c", "f3", "g3", "B1", 1, 89, 9), ("d", "f4", "g4", "B1", 0, 85, 7),
              ("e", "f5", "g5", "B1", 0, 70, 8), ("f", "f6", "g6", "B1", 2, 95, 1), ("g", "f7", "g7", "B2", 0, 80, 0))
    assert S.take_order(df).PuzzleId.tolist() == ["d", "e", "c", "f", "b", "a", "g"]


def test_settle():
    """An earlier record is reused when it kept a ctx or dropped the puzzle for good; a 2022 game it dropped unread is
    fetched when the pool keeps 2022 games and stays dropped when it does not; no record: fetched."""
    row = rows(("p1", "f1", "g1", "B1", 0, 80, 0)).iloc[0]
    assert S.settle(row, None, True) is None
    assert S.settle(row, {"game": "g1", "date": "2021.03.01", "ctx": "1. e4"}, False) == {"PuzzleId": "p1", "game": "g1", "date": "2021.03.01", "ctx": "1. e4"}
    assert S.settle(row, {"game": "g1", "date": "2020.01.01", "ctx": "1. e4", "drop": "long_prompt"}, True)["drop"] == "long_prompt"
    old = {"game": "g1", "date": "2022.05.05", "drop": "pretrain_year"}
    assert S.settle(row, old, True) is None and S.settle(row, old, False) == {"PuzzleId": "p1", **old}
    kept2022 = {"game": "g1", "date": "2022.05.05", "ctx": "1. e4"}  # B3's earlier fetch kept such a game
    assert S.settle(row, kept2022, True)["ctx"] == "1. e4" and S.settle(row, kept2022, False) == {"PuzzleId": "p1", "game": "g1", "date": "2022.05.05", "drop": "pretrain_year"}


class Task:
    """The prompt check of tasks.Chess._puzzle: here a game of over 3 moves is too long."""

    def _puzzle(self, key, _, game, line, group):
        return None if len(game[0].split()) > 3 else ("prompt",)


def game(date, moves="e4"):
    g = chess.pgn.read_game(io.StringIO(f'[Site "https://lichess.org/x"]\n[UTCDate "{date}"]\n[Event "rated blitz game"]\n[TimeControl "180+0"]\n\n1. {moves} *'))
    return g


def test_verdict():
    """A fetched game gives its ctx up to the puzzle's position; a 2022 game is dropped only when the pool drops them; a
    game that never reaches the position, a prompt the task refuses and a game the export did not return are dropped."""
    row = rows(("p1", f"{AFTER_E4} 0 1", "g1", "B1", 0, 80, 0)).iloc[0]
    assert S.verdict(Task(), row, game("2021.01.02"), False) == {"PuzzleId": "p1", "game": "g1", "date": "2021.01.02", "event": "rated blitz game",
                                                               "time_control": "180+0", "ctx": "1. e4"}
    assert S.verdict(Task(), row, game("2022.01.02"), False)["drop"] == "pretrain_year" and S.verdict(Task(), row, game("2022.01.02"), True)["ctx"] == "1. e4"
    assert S.verdict(Task(), row, game("2021.01.02", "d4"), True)["drop"] == "bad_ctx" and S.verdict(Task(), row, None, True) == {"PuzzleId": "p1", "game": "g1", "drop": "missing"}
    far = rows(("p2", "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2", "g2", "B1", 0, 80, 0)).iloc[0]
    assert S.verdict(Task(), far, game("2021.01.02", "e4 e5 2. Nf3"), True)["drop"] == "long_prompt"


def test_fetch_resumes_and_fetches_only_what_no_record_settles(tmp_path, monkeypatch):
    """A band's jsonl gets a line per candidate in take order until the band has what it needs; a known ctx is reused
    without a request, a 2022 game the earlier fetch dropped unread is fetched; a second call adds nothing, and a call
    after a cut continues where the file ends."""
    monkeypatch.setattr(S, "N_TRAIN", {"B1": 2, "B2": 0, "B3": 0})
    monkeypatch.setattr(S, "N_VAL", 1)
    monkeypatch.setattr(S, "SPARE", 0)
    monkeypatch.setattr(S.M, "BATCH", 2)
    df = S.take_order(rows(*[(f"p{k}", f"{AFTER_E4} 0 {k}", f"game{k:04d}", "B1", 0, 80, k) for k in range(6)]))
    (tmp_path / "known").mkdir()
    (tmp_path / "known" / "B1.jsonl").write_text(json.dumps({"game": "game0000", "date": "2022.02.02", "drop": "pretrain_year"}) + "\n"
                                                + json.dumps({"game": "game0001", "date": "2019.02.02", "ctx": "1. e4"}) + "\n"
                                                + json.dumps({"game": "game0002", "date": "2019.02.02", "ctx": "1. e4", "drop": "long_prompt"}) + "\n")
    asked = []

    def export(ids):
        asked.append(list(ids))
        return {i: game("2022.03.03" if i == "game0000" else "2021.03.03") for i in ids if i != "game0003"}

    a = argparse.Namespace(out=str(tmp_path / "out"), known=str(tmp_path / "known"), year2022="keep", bands=["B1"])
    S.fetch(a, export=export, task=Task(), df=df)
    recs = [json.loads(line) for line in open(tmp_path / "out" / "games" / "B1.jsonl")]
    assert [r["PuzzleId"] for r in recs] == ["p0", "p1", "p2", "p3", "p4", "p5"] and asked == [["game0000"], ["game0003"], ["game0004", "game0005"]]
    assert [r.get("drop") for r in recs] == [None, None, "long_prompt", "missing", None, None] and recs[0]["date"] == "2022.03.03"
    S.fetch(a, export=lambda ids: pytest.fail("fetched again"), task=Task(), df=df)
    assert len(open(tmp_path / "out" / "games" / "B1.jsonl").readlines()) == 6
    lines = open(tmp_path / "out" / "games" / "B1.jsonl").readlines()
    open(tmp_path / "out" / "games" / "B1.jsonl", "w").writelines(lines[:2])
    asked.clear()
    S.fetch(a, export=export, task=Task(), df=df)
    assert asked == [["game0003"], ["game0004", "game0005"]]  # a chunk of candidates at a time
    assert [json.loads(line)["PuzzleId"] for line in open(tmp_path / "out" / "games" / "B1.jsonl")] == ["p0", "p1", "p2", "p3", "p4", "p5"]
    b = argparse.Namespace(out=str(tmp_path / "drop"), known=str(tmp_path / "known"), year2022="drop", bands=["B1"])
    asked.clear()
    S.fetch(b, export=export, task=Task(), df=df)
    recs = [json.loads(line) for line in open(tmp_path / "drop" / "games" / "B1.jsonl")]
    assert recs[0]["drop"] == "pretrain_year" and "game0000" not in sum(asked, []) and sum("drop" not in r for r in recs) == 3
    c = argparse.Namespace(out=str(tmp_path / "small"), known=str(tmp_path / "known"), year2022="keep", bands=["B1"], train=[1, 0, 0])
    S.fetch(c, export=export, task=Task(), df=df)  # --train: the band needs 1 train + 1 val, which its first chunk gives
    assert len(open(tmp_path / "small" / "games" / "B1.jsonl").readlines()) == 2
    assert S.sizes(c) == {"B1": 1, "B2": 0, "B3": 0} and S.sizes(a) is S.N_TRAIN


def test_choose_splits_a_band_and_keeps_a_position_once():
    """A band's first n_train + n_val kept puzzles in take order, a position once over all bands (the earlier band has
    it); n_val of them are val; a band that is short stops the build."""
    fens = [f"8/8/8/8/8/8/{'P' * k}{8 - k if k < 8 else ''}/K6k w - -" for k in range(1, 8)]
    df = S.take_order(rows(*[(f"a{k}", f"{fens[k]} 0 {k}", f"ga{k}", "B1", 0, 80, k) for k in range(4)],
                           ("b0", f"{fens[0]} 9 9", "gb0", "B2", 0, 80, 0), *[(f"b{k}", f"{fens[k + 3]} 0 1", f"gb{k}", "B2", 0, 80, k) for k in range(1, 4)],
                           *[(f"c{k}", f"{fens[k + 3]} 3 3", f"gc{k}", "B3", 0, 80, k) for k in range(1, 4)]))
    rec = lambda i, g, **more: {"PuzzleId": i, "game": g, "date": "2021.01.01", "event": "e", "time_control": "t", "ctx": "1. e4", **more}
    recs = {"B1": [rec("a0", "ga0"), {"PuzzleId": "a1", "game": "ga1", "drop": "missing"}, rec("a2", "ga2"), rec("a3", "ga3")],
            "B2": [rec(f"b{k}", f"gb{k}") for k in range(4)], "B3": []}
    n = {"B1": 2, "B2": 2, "B3": 0}
    out = S.choose(df, recs, 0, n_train=n, n_val=1)
    assert sorted(out[out.band == "B1"].PuzzleId) == ["a0", "a2", "a3"] and sorted(out[out.band == "B2"].PuzzleId) == ["b1", "b2", "b3"]
    assert out.groupby("band").split.apply(lambda s: sorted(s)).to_dict() == {"B1": ["train", "train", "val"], "B2": ["train", "train", "val"]}
    assert out._ctx.tolist() == ["1. e4"] * 6
    with pytest.raises(AssertionError, match="fetch more"):
        S.choose(df, recs, 0, n_train={"B1": 3, "B2": 2, "B3": 0}, n_val=1)


def test_choose_leaves_out_a_faced_position_that_is_taken():
    """Two trigger moves can reach one position (here a king stepping to c6 from c7, b6 or d7): the puzzles differ in
    FEN, position and id, yet the solver plays from the same board. With `taken`, a puzzle facing an RL or benchmark
    puzzle's position goes, and a faced position is kept once over all bands."""
    pre = {"c7": "8/2k5/p6p/P6P/1K6/8/8/8 b - - 1 49", "b6": "8/8/pk5p/P6P/1K6/8/8/8 b - - 0 53", "d7": "8/3k4/p6p/P6P/1K6/8/8/8 b - - 0 51",
           "d3": "8/8/8/6p1/6P1/3K4/7k/8 w - - 0 63", "f3": "8/8/8/6p1/6P1/5K2/7k/8 w - - 2 61", "e3": "8/8/8/6p1/6P1/4K3/7k/8 w - - 0 60"}
    row = lambda i, fen, moves, band, order: {**rows((i, fen, f"g{i}", band, 0, 80, order)).iloc[0].to_dict(), "Moves": moves}
    df = S.take_order(pd.DataFrame([row("a0", pre["c7"], "c7c6 b4c4", "B1", 0), row("a1", pre["b6"], "b6c6 b4c4", "B1", 1),
                                    row("a2", pre["d3"], "d3e4 h2g3", "B1", 2), row("a3", pre["f3"], "f3e3 h2g3", "B1", 3),
                                    row("b0", pre["d7"], "d7c6 b4c4", "B2", 0), row("b1", pre["e3"], "e3d4 h2g3", "B2", 1)]))
    face = S.faced(df)
    assert face[df.PuzzleId.isin(["a0", "a1", "b0"])].nunique() == 1 and face.nunique() == 4 and S.position(df.FEN).nunique() == 6
    rec = lambda i: {"PuzzleId": i, "game": f"g{i}", "date": "2021.01.01", "event": "e", "time_control": "t", "ctx": "1. e4"}
    recs = {"B1": [rec(f"a{k}") for k in range(4)], "B2": [rec("b0"), rec("b1")], "B3": []}
    ids = lambda **kw: sorted(S.choose(df, recs, 0, n_val=0, **kw).PuzzleId)
    assert ids(n_train={"B1": 4, "B2": 1, "B3": 0}) == ["a0", "a1", "a2", "a3", "b0"]  # unchecked: three puzzles on one board
    with pytest.raises(AssertionError, match="fetch more"):
        ids(n_train={"B1": 4, "B2": 0, "B3": 0}, taken=set())  # a1 faces what a0 faces
    assert ids(n_train={"B1": 3, "B2": 1, "B3": 0}, taken=set()) == ["a0", "a2", "a3", "b1"]  # b0 faces it too, in a later band
    rl = pd.DataFrame([{"FEN": pre["d3"], "Moves": "d3e4 h2g3"}])  # an RL puzzle that faces what a2 faces
    assert ids(n_train={"B1": 2, "B2": 1, "B3": 0}, taken=set(S.faced(rl))) == ["a0", "a3", "b1"]


def test_taken_reads_the_benchmark_s_faced_positions(tmp_path):
    """The benchmark's FEN is the position after the trigger move: taken() holds it as it is, next to the RL puzzles'
    faced positions (a row without moves is skipped)."""
    d = tmp_path / "chess_puzzle_benchmark" / "think"
    d.mkdir(parents=True)
    for b in ("B1", "B2", "B3", "B4", "B5"):
        fen = AFTER_E4 + " 0 1" if b == "B1" else f"8/8/8/8/8/8/8/K6k w - - 0 {ord(b[1])}"
        pd.DataFrame({"extra_info": [{"FEN": fen, "original_FEN": START + " 0 1", "Moves": "e2e4 e7e5", "PuzzleId": b}]}).to_parquet(d / f"test_{b}.parquet")
    rl = pd.DataFrame([{"FEN": START + " 0 1", "Moves": "d2d4 d7d5"}, {"FEN": None, "Moves": None}])
    assert S.taken(rl, str(tmp_path)) == {" ".join(AFTER_E4.split()[:2]), "8/8/8/8/8/8/8/K6k w", "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b"}


def test_game_text_is_the_rl_prompt_s_game():
    """ctx and the trigger move as the task writes the game of an RL prompt: the movetext through the trigger move."""
    assert S.game_text(("1. e4 e5 2. Nf3", "b8c6")) == "1. e4 e5 2. Nf3 Nc6"
    assert S.game_text(("1. e4 e5", "g1f3")) == "1. e4 e5 2. Nf3"
    board = chess.pgn.read_game(io.StringIO(S.game_text(("1. e4 e5", "g1f3")))).end().board()
    assert board.is_legal(chess.Move.from_uci("b8c6"))
