"""datagen/lichess_corpus.py on hand-written games (no network): what the worker drops and keeps, the kept games' exact
tokens (the released tokenizer's), the released puzzles' positions, the cut of a stream into runs of whole games, one
month end to end from a local dump, and assemble on two tiny months. Needs python-chess (skipped without it)."""

import argparse
import collections
import io
import os
import random
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

chess = pytest.importorskip("chess")

from corpus import Corpus, build  # noqa: E402
from data import load_config  # noqa: E402
from datagen import lichess_corpus as lc  # noqa: E402
from files import read_json, write_json  # noqa: E402
from tasks import Chess  # noqa: E402

# Legal's mate: captures, a check and a mate
LEGAL = "e4 e5 Nf3 d6 Bc4 Bg4 Nc3 g6 Nxe5 Bxd1 Bxf7+ Ke7 Nd5#"
LEGAL_WORDS = ("<bos> P e2 e4 P e7 e5 N g1 f3 P d7 d6 B f1 c4 B c8 g4 N b1 c3 P g7 g6 N f3 x e5 B g4 x d1 B c4 x f7 + K e8 e7 "
               "N c3 d5 # <eos>")
EN_PASSANT = "e4 a6 e5 d5 exd6 cxd6 Nf3 Nc6 Bc4 Nf6 O-O e6 d4 Be7 Nc3 O-O"  # an en-passant capture, both sides castle short
PROMOTION = "e4 d5 exd5 c6 dxc6 Nf6 cxb7 Nbd7 bxa8=Q Qb6 Qxc8+ Qd8 Qxd8+ Kxd8"  # a capture that promotes
PROMOTION_WORDS = ("<bos> P e2 e4 P d7 d5 P e4 x d5 P c7 c6 P d5 x c6 N g8 f6 P c6 x b7 N b8 d7 P b7 x a8 = Q Q d8 b6 "
                   "Q a8 x c8 + Q b6 d8 Q c8 x d8 + K e8 x d8 <eos>")
LONG_CASTLES = "d4 d5 Nc3 Nc6 Bf4 Bf5 Qd2 Qd7 O-O-O O-O-O"
# the length bound, 49 characters of numbered movetext: 9 plies of 46 and of 49, 10 plies of 46, 11 plies of 50 (the least)
NINE, NINE_LONG = "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d4", "e4 e5 Bc4 Nf6 Nf3 Bc5 Nxe5 d6 Nxf7"
TEN, ELEVEN = "d4 e6 e3 d6 Bd3 c6 f4 f5 Nf3 d5", "e4 e5 d4 d5 c4 c5 a4 a5 h4 h5 g4"
QGD, QGD_OTHER_ORDER = "d4 d5 c4 e6 Nc3", "c4 e6 Nc3 d5 d4"  # one position by two move orders
IDS = {w: i for i, w in enumerate(Chess.WORDS)}


def pgn(moves, event="Rated Blitz game", white=1500, black=1500, date="2022.04.03", extra=""):
    """A game as a dump writes it: its headers, a blank line, the movetext (clocks, an annotated move, the result), a
    blank line."""
    text = " ".join(f"{i // 2 + 1}{'.' if i % 2 == 0 else '...'} {san}{'?!' if i == 3 else ''} {{ [%eval 0.3] [%clk 0:03:00] }}"
                    for i, san in enumerate(moves.split()))
    return (f'[Event "{event}"]\n[Site "https://lichess.org/abcdefgh"]\n[Date "{date}"]\n[Round "-"]\n[White "a"]\n[Black "b"]\n'
            f'[Result "1-0"]\n[UTCDate "{date}"]\n[UTCTime "00:00:09"]\n[WhiteElo "{white}"]\n[BlackElo "{black}"]\n{extra}'
            f'[Opening "King\'s Pawn"]\n[TimeControl "180+0"]\n[Termination "Normal"]\n\n{text} 1-0\n\n')


def run(text):
    """The worker on a dump's text, as month() feeds it: the kept games' token bytes, their columns, the counters that are
    not 0."""
    results = [lc.work(batch) for batch in lc.batches(io.BytesIO(text.encode()).read)]
    r = {k: np.concatenate([x[k] for x in results]) for k in ("tokens", "white", "black", "date", "hash")}
    n = sum((x["n"] for x in results), collections.Counter())
    return games_of(r["tokens"]), r, {k: v for k, v in n.items() if v}


def games_of(tokens):
    starts = np.flatnonzero(tokens == lc.BOS).tolist()
    return [tokens[i:j].tobytes() for i, j in zip(starts, starts[1:] + [len(tokens)])]


def after(moves):
    board = chess.Board()
    for san in moves.split():
        board.push_san(san)
    return board


def random_games(n, seed):
    """n different legal games of 11 to 40 plies, as SAN; they open 1. a3, so none reaches a position of the tests' puzzles."""
    rng, out = random.Random(seed), set()
    while len(out) < n:
        board, sans = after("a3"), ["a3"]
        for _ in range(rng.randrange(10, 40)):
            mv = rng.choice(list(board.legal_moves))
            sans.append(board.san(mv))
            board.push(mv)
            if board.is_game_over():
                break
        if len(sans) >= 11:
            out.add(" ".join(sans))
    return sorted(out)


def test_a_kept_game_has_the_released_tokens():
    """A game's tokens are the released tokenizer's on its movetext (its training games' layout, <bos> to <eos>): written
    out for one game, and for a castling on either side, an en-passant capture and a promotion."""
    words = lambda moves: " ".join(Chess.WORDS[i] for i in lc.encode(moves.split()))
    assert words(LEGAL) == LEGAL_WORDS and words(PROMOTION) == PROMOTION_WORDS
    assert words(EN_PASSANT).startswith("<bos> P e2 e4 P a7 a6 P e4 e5 P d7 d5 P e5 x d6 P c7 x d6")
    assert words(EN_PASSANT).count("O-O") == 2
    assert words(LONG_CASTLES).endswith("Q d1 d2 Q d8 d7 O-O-O O-O-O <eos>")
    lan = Chess(832).lan()
    for moves in (LEGAL, EN_PASSANT, PROMOTION, LONG_CASTLES, *random_games(20, 0)):
        assert lc.encode(moves.split()) == bytes(lan.encode(moves))


def test_worker_filters(monkeypatch):
    """The drops in their order: a Bullet or UltraBullet Event; a variant; a player under 800, at 3000 or unrated; a
    movetext under 49 characters (the released bound: a 9-ply game can pass it, a 10-ply one fail it); a puzzle position
    (by any move order); a game of the corpus. What is left is kept in the stream's order with its ratings, its day of
    2022 and its hash."""
    assert [lc.movetext_length(m.split()) for m in (NINE, NINE_LONG, TEN, ELEVEN, "")] == [46, 49, 46, 50, 0]
    assert lc.movetext_length(LEGAL.split()) == len("1. e4 e5 2. Nf3 d6 3. Bc4 Bg4 4. Nc3 g6 5. Nxe5 Bxd1 6. Bxf7+ Ke7 7. Nd5#")
    assert lc.movetext_length(["e4"] * 19) == 19 * 2 + 18 + 9 * 3 + 4
    monkeypatch.setattr(lc, "POSITIONS", frozenset({lc.position(after(QGD))}))
    monkeypatch.setattr(lc, "HASHES", np.sort(np.array([7, lc.game_hash(lc.encode(PROMOTION.split())), 2 ** 63], np.uint64)))
    text = "".join([
        pgn(LEGAL, event="Rated Bullet game"), pgn(LEGAL, event="Rated UltraBullet game"),
        pgn(LEGAL, event="Rated Bullet tournament https://lichess.org/tournament/abcd1234"),
        pgn(LEGAL, extra='[Variant "From Position"]\n[FEN "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]\n'),
        pgn(LEGAL, white=799), pgn(LEGAL, black=3000), pgn(LEGAL, white="?"),
        pgn(NINE), pgn("e4 e5"), pgn(""), pgn(TEN),
        pgn(QGD + " Nf6 Bg5 Be7 e3 O-O Nf3"), pgn(QGD_OTHER_ORDER + " Nf6 Bg5 Be7 e3 O-O Nf3"),
        pgn(PROMOTION),
        pgn(LEGAL, event="Rated Classical game", white=800, black=2999, date="2022.01.01"),
        pgn(LONG_CASTLES, event="Rated Blitz tournament https://lichess.org/tournament/abcd1234", white=2400, black=1234,
            date="2022.12.31"),
        pgn(EN_PASSANT, event="Rated Correspondence game", extra='[BlackTitle "BOT"]\n', date="2022.04.03"),
        pgn(NINE_LONG, white=1600), pgn(ELEVEN, white=1700)])
    games, r, n = run(text)
    assert n == {"read": 19, "bullet": 3, "not_standard": 1, "rating": 3, "short": 4, "position": 2, "in_corpus": 1, "kept": 5,
                 "tokens": sum(map(len, games))}
    assert games == [lc.encode(m.split()) for m in (LEGAL, LONG_CASTLES, EN_PASSANT, NINE_LONG, ELEVEN)]
    assert r["white"].tolist() == [800, 2400, 1500, 1600, 1700] and r["black"].tolist() == [2999, 1234, 1500, 1500, 1500]
    assert r["date"].tolist() == [0, 364, 92, 92, 92]
    assert r["hash"].tolist() == [lc.game_hash(g) for g in games] == lc.game_hashes(r["tokens"]).tolist()
    assert [r[k].dtype for k in ("tokens", "white", "black", "date", "hash")] == [np.uint8] + [np.uint16] * 3 + [np.uint64]
    monkeypatch.setattr(lc, "HASHES", np.zeros(0, np.uint64))  # no corpus: the promotion game stays
    assert run(text)[2]["kept"] == 6 and "in_corpus" not in run(text)[2]


@pytest.fixture
def puzzles(tmp_path):
    """Released puzzle files with one puzzle each: an SFT one after the QGD moves, an RL one, a benchmark one."""
    row = lambda moves, trigger: {"PuzzleId": "p", "FEN": after(moves).fen(), "Moves": f"{trigger} e2e4", "PGN": "x"}
    for name, r in (("sft/sft_dataset.csv", row(QGD, "g8f6")), ("rl/rl_dataset.csv", row("e4 c5", "g1f3")),
                    ("rl/rl_dataset_easy_skewed.csv", row("e4 c5", "g1f3"))):
        path = tmp_path / "hf" / "chess_puzzle_training_datasets" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([r]).to_csv(path, index=False)
    bench = tmp_path / "hf" / "chess_puzzle_benchmark" / "think"
    bench.mkdir(parents=True)
    for k in range(1, 6):
        info = {"PuzzleId": f"b{k}", "original_FEN": after("e4 e6").fen(), "FEN": after("e4 e6 d4").fen(), "Moves": "d2d4 d7d5"}
        pd.DataFrame({"extra_info": [info]}).to_parquet(bench / f"test_B{k}.parquet")
    return str(tmp_path / "hf")


def test_puzzle_positions(puzzles, monkeypatch):
    """Every released puzzle gives two positions, its FEN's and the one after its trigger move; a position is the piece
    placement and the side to move, whatever the castling rights, the en-passant square and the move counters."""
    positions = lc.puzzle_positions(puzzles)
    assert positions == {lc.position(after(m)) for m in (QGD, QGD + " Nf6", "e4 c5", "e4 c5 Nf3", "e4 e6", "e4 e6 d4")}
    fen = after(QGD).fen()
    assert lc.position(chess.Board(fen)) == lc.position(chess.Board(fen.split()[0] + " b - - 30 40"))
    assert lc.position(chess.Board(fen)) == lc.position(after(QGD_OTHER_ORDER))
    assert lc.position(chess.Board(fen.split()[0] + " w KQkq - 0 3")) not in positions  # the other side to move
    monkeypatch.setattr(lc, "POSITIONS", positions)
    assert lc.encode("d4 Nf6 c4 g6".split()) and lc.encode(LEGAL.split())
    for moves in ("e4 e6 d4 d5", "Nf3 c5 e4", "e4 c5 d4"):  # reached at the last move, by another order, and passed through
        assert lc.encode(moves.split()) is None


def test_batches_are_runs_of_whole_games():
    """A stream read a few hundred bytes at a time comes out as pieces that each begin at a game and hold whole games, all
    of them in order; a limit keeps the stream's first games, wherever it falls in a piece."""
    texts = [pgn(m, white=1000 + i) for i, m in enumerate(random_games(40, 1))]
    stream = "".join(texts).encode()
    for size in (300, 2000, 1 << 20):
        pieces = list(lc.batches(io.BytesIO(stream).read, size=size))
        assert all(p.startswith(b'[Event "') and not p.endswith(b"\n") for p in pieces)
        assert b"\n\n".join(pieces) + b"\n\n" == stream and (len(pieces) > 5 or size > 2000)
        for limit in (1, 7, 39, 40, 100):
            got = b"\n\n".join(lc.batches(io.BytesIO(stream).read, limit, size)) + b"\n\n"
            assert got == "".join(texts[:limit]).encode()
    assert list(lc.batches(io.BytesIO(b"").read)) == []


@pytest.mark.skipif(not (shutil.which("curl") and shutil.which("zstd")), reason="needs curl and zstd")
def test_month_from_a_local_dump(tmp_path, puzzles, capsys, monkeypatch):
    """One month end to end, the dump a local .pgn.zst read a few games at a time: shards of about --shard-games kept games
    in the dump's order and DONE with counters that add up; a month with DONE is left alone; one without it starts over;
    --limit-games reads the dump's first games only; a game of the corpus is dropped."""
    kept = random_games(34, 2)
    texts = [pgn(m, white=900 + i, black=2900 - i) for i, m in enumerate(kept)]
    texts[5:5] = [pgn(LEGAL, event="Rated Bullet game"), pgn(NINE), pgn(QGD + " Nf6 Bg5 Be7 e3 O-O Nf3")]
    subprocess.run(["zstd", "-q", "-o", str(tmp_path / "2022-04.pgn.zst")], input="".join(texts).encode(), check=True)
    np.save(tmp_path / "none.npy", np.zeros(0, np.uint64))
    np.save(tmp_path / "some.npy", np.sort(np.array([lc.game_hash(lc.encode(m.split())) for m in kept[10:]], np.uint64)))
    a = argparse.Namespace(month="2022-04", hashes=str(tmp_path / "none.npy"), puzzles=puzzles, out=str(tmp_path / "months"),
                           workers=2, limit_games=None, shard_games=10, url=f"file://{tmp_path}/{{month}}.pgn.zst")
    monkeypatch.setattr(lc, "BATCH", 3000)  # about three games a batch
    lc.month(a)
    out = os.path.join(a.out, "2022-04")
    done = read_json(os.path.join(out, "DONE"))
    assert (done["games_read"], done["kept_games"], done["limit_games"]) == (37, 34, None) and done["shards"] in (3, 4)
    assert done["dropped"] == {"bullet": 1, "not_standard": 0, "rating": 0, "short": 1, "position": 1, "in_corpus": 0}
    names = [f"shard-{k:04d}.npz" for k in range(done["shards"])]
    assert sorted(os.listdir(out)) == ["DONE", *names] and done["url"] == f"file://{tmp_path}/2022-04.pgn.zst"
    assert done["hashes"] == {"file": a.hashes, "entries": 0} and done["puzzle_positions"] == 6
    assert done["filters"] == lc.FILTERS
    shards = [dict(np.load(os.path.join(out, name))) for name in names]
    column = lambda k: np.concatenate([s[k] for s in shards])
    assert games_of(column("tokens")) == [lc.encode(m.split()) for m in kept] and len(column("tokens")) == done["kept_tokens"]
    assert all(s["tokens"][0] == lc.BOS and s["tokens"][-1] == lc.EOS for s in shards)
    assert all(10 <= len(s["hash"]) <= 13 for s in shards[:-1])
    assert column("white").tolist() == list(range(900, 934)) and column("black").tolist() == list(range(2900, 2866, -1))
    assert column("date").tolist() == [92] * 34
    assert column("hash").tolist() == [lc.game_hash(lc.encode(m.split())) for m in kept]
    stamp = os.stat(os.path.join(out, names[0])).st_mtime_ns
    lc.month(a)  # built: nothing is read or written
    assert "DONE exists" in capsys.readouterr().out and os.stat(os.path.join(out, names[0])).st_mtime_ns == stamp
    os.remove(os.path.join(out, "DONE"))  # a run that stopped: its shards go, the month is read again
    a.limit_games, a.hashes = 20, str(tmp_path / "some.npy")
    lc.month(a)
    done = read_json(os.path.join(out, "DONE"))
    assert (done["games_read"], done["kept_games"], done["dropped"]["in_corpus"], done["limit_games"]) == (20, 10, 7, 20)
    assert sorted(os.listdir(out)) == ["DONE", "shard-0000.npz"]
    assert games_of(np.load(os.path.join(out, "shard-0000.npz"))["tokens"]) == [lc.encode(m.split()) for m in kept[:10]]


def shard_dir(root, month, games, per_shard):
    """A month's directory as month() leaves it: games = (moves, white, black) triples."""
    os.makedirs(os.path.join(root, month))
    tokens = [lc.encode(m.split()) for m, _, _ in games]
    for k, i in enumerate(range(0, len(games), per_shard)):
        part = slice(i, i + per_shard)
        lc.save_shard(os.path.join(root, month, f"shard-{k:04d}.npz"), {
            "tokens": np.frombuffer(b"".join(tokens[part]), np.uint8),
            "white": np.array([w for _, w, _ in games[part]], np.uint16),
            "black": np.array([b for _, _, b in games[part]], np.uint16), "date": np.zeros(len(tokens[part]), np.uint16),
            "hash": np.array([lc.game_hash(t) for t in tokens[part]], np.uint64)})
    write_json(os.path.join(root, month, "DONE"), {
        "month": month, "url": f"https://x/{month}.pgn.zst", "games_read": 3 * len(games),
        "dropped": {"bullet": 2 * len(games)}, "kept_games": len(games), "kept_tokens": sum(map(len, tokens)), "shards": k + 1,
        "seconds": 1, "limit_games": None,
        "hashes": {"file": "hashes.npy", "entries": 5}, "puzzle_positions": 6})
    return tokens


def test_assemble(tmp_path):
    """Two months' shards become corpus.py's parts: every game once (one that repeats another month's, move for move, is
    dropped), whole, in an order the seed alone decides and that mixes the months; ratings-<k>.npy holds each game's two
    ratings; the meta's counts add up; with a val.npy and a config the directory is a corpus."""
    moves = random_games(30, 3)
    april = [(m, 1000 + i, 2000 + i) for i, m in enumerate(moves[:18])]
    may = [(m, 1100 + i, 2100 + i) for i, m in enumerate(moves[18:])] + [(moves[4], 1, 2)]  # its last game is one of April's
    months = str(tmp_path / "months")
    tokens = shard_dir(months, "2022-04", april, 7) + shard_dir(months, "2022-05", may, 100)[:-1]
    ratings = {t: (w, b) for t, (_, w, b) in zip(tokens, april + may)}
    total = sum(map(len, tokens))

    def assemble(out, seed=0, first=0, part_tokens=total // 3 + 1):
        lc.assemble(argparse.Namespace(inp=months, out=str(tmp_path / out), part_tokens=part_tokens, seed=seed,
                                       first_part=first, hashes=None))
        meta = read_json(tmp_path / out / "meta.json")
        parts = [np.load(tmp_path / out / f"train-{first + k:04d}.npy") for k in range(len(meta["parts"]))]
        rated = [np.load(tmp_path / out / f"ratings-{first + k:04d}.npy") for k in range(len(meta["parts"]))]
        names = [f"{n}-{first + k:04d}.npy" for n in ("train", "ratings") for k in range(len(parts))]
        assert sorted(os.listdir(tmp_path / out)) == sorted(["meta.json"] + names)
        return meta, parts, rated

    meta, parts, rated = assemble("a", first=141)
    games = [games_of(p) for p in parts]
    assert len(parts) == 3 and all(p.dtype == np.uint8 and p[0] == lc.BOS and p[-1] == lc.EOS for p in parts)
    assert sorted(g for part in games for g in part) == sorted(tokens)  # all 30 once, each whole
    assert all(r.dtype == np.uint16 and r.tolist() == [list(ratings[g]) for g in part] for r, part in zip(rated, games))
    assert meta["parts"] == [len(p) for p in parts] and meta["games"] == [len(g) for g in games] and meta["first_part"] == 141
    assert (meta["tokens"], meta["kept_games"], meta["repeats_dropped"], meta["seed"]) == (total, 30, 1, 0)
    assert all(abs(n - total / 3) < 200 for n in meta["parts"])
    assert {m: (d["kept_games"], d["games_read"]) for m, d in meta["months"].items()} == {"2022-04": (18, 54),
                                                                                         "2022-05": (13, 39)}
    assert meta["sources"] == ["https://x/2022-04.pgn.zst", "https://x/2022-05.pgn.zst"] and meta["hashes"]["entries"] == 5
    assert meta["filters"] == lc.FILTERS
    order = [g for part in games for g in part]
    assert order != tokens and {ratings[g][0] >= 1100 for g in games[0]} == {True, False}  # shuffled over both months
    again = [g for p in assemble("b", first=0)[1] for g in games_of(p)]
    other = [g for p in assemble("c", seed=1)[1] for g in games_of(p)]
    assert again == order and other != order and sorted(other) == sorted(order)
    assert len(assemble("d", part_tokens=10 ** 9)[1]) == 1
    with pytest.raises(SystemExit, match="meta.json exists"):
        assemble("b")
    np.save(tmp_path / "b" / "val.npy", parts[0])
    meta_b = read_json(tmp_path / "b" / "meta.json")
    write_json(str(tmp_path / "b" / "meta.json"), {**meta_b, "config": {"corpus": {"bos": lc.BOS}}, "val": len(parts[0])})
    corpus = Corpus(str(tmp_path / "b"))
    assert [p.tolist() for p in corpus.parts] == [p.tolist() for p in parts] and sum(corpus.meta["parts"]) == total


def test_assemble_extends_a_corpus(tmp_path):
    """An --out that corpus.py built gets the games as its next parts: numbered on from its last, their token counts
    added to its meta.json's parts and the step's record under "lichess"; the games of --hashes are left out. Corpus
    reads all the parts, a later corpus.build keeps them, and games are added once."""
    moves = random_games(12, 5)
    stream = lambda ms: np.frombuffer(b"".join(lc.encode(m.split()) for m in ms), np.uint8)
    source = [stream(moves[i:i + 2]) for i in (0, 2, 4)]  # a validation file and two training files
    cfg = load_config(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "chess_pretrain.yaml"))
    cfg["corpus"].update(val_files=1, files=2, part_files=1)
    out, months = str(tmp_path / "corpus"), str(tmp_path / "months")
    built = build(cfg, out, lambda i: source[i], workers=1)
    tokens = shard_dir(months, "2022-04", [(m, 1500, 1600) for m in moves[6:]], 4)
    np.save(tmp_path / "also.npy", np.sort(np.array([lc.game_hash(tokens[0])], np.uint64)))
    args = argparse.Namespace(inp=months, out=out, part_tokens=10 ** 9, seed=0, first_part=7, hashes=str(tmp_path / "also.npy"))
    lc.assemble(args)
    meta, corpus = read_json(os.path.join(out, "meta.json")), Corpus(out)
    assert meta["config"] == cfg and meta["val"] == built["val"] and meta["parts"][:2] == built["parts"] and len(corpus.parts) == 3
    assert sorted(games_of(corpus.parts[2])) == sorted(tokens[1:]) and meta["parts"][2] == sum(map(len, tokens[1:]))
    record = meta["lichess"]
    assert (record["first_part"], record["parts"], record["kept_games"], record["in_corpus_dropped"], record["repeats_dropped"]) == (
        2, meta["parts"][2:], 5, 1, 0) and record["assemble_hashes"]["entries"] == 1
    assert np.load(os.path.join(out, "ratings-0002.npy")).tolist() == [[1500, 1600]] * 5
    assert build(cfg, out, lambda i: source[i], workers=1) == meta  # the source's parts are there: nothing is read or lost
    with pytest.raises(SystemExit, match="games are added once"):
        lc.assemble(args)


def test_shuffle(tmp_path):
    """shuffle: one corpus from a built corpus's training parts and the months' shards. Every game once (a repeat of an
    earlier game and the games of the built corpus's validation set are left out), in an order the seed alone decides and
    that mixes the sources; its first --val-games are the validation set, apart from the training parts; the built
    corpus's validation set is kept beside it; the meta's counts add up; Corpus reads the result."""
    moves = random_games(40, 7)
    stream = lambda ms: np.frombuffer(b"".join(lc.encode(m.split()) for m in ms), np.uint8)
    # the built corpus: a validation file (games 0 and 1) and two training files (2 to 9; 10 to 15 and game 3 again)
    source = [stream(moves[0:2]), stream(moves[2:10]), stream(moves[10:16] + [moves[3]])]
    cfg = load_config(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "chess_pretrain.yaml"))
    cfg["corpus"].update(val_files=1, files=2, part_files=1)
    src, months = str(tmp_path / "corpus"), str(tmp_path / "months")
    build(cfg, src, lambda i: source[i], workers=1)
    april = [(m, 1000 + i, 2000 + i) for i, m in enumerate(moves[16:28])] + [(moves[5], 7, 8)]  # its last game is one of the corpus
    may = [(m, 1100 + i, 2100 + i) for i, m in enumerate(moves[28:40])] + [(moves[1], 9, 10)]   # its last: a held-out validation game
    shard_dir(months, "2022-04", april, 5)
    shard_dir(months, "2022-05", may, 100)
    enc = lambda m: lc.encode(m.split())
    pool = sorted(enc(m) for m in moves[2:])  # the 38 games of the new corpus
    rated = {**{enc(m): (0, 0, 0) for m in moves[2:16]}, **{enc(m): (1, w, b) for m, w, b in april[:-1]},
             **{enc(m): (2, w, b) for m, w, b in may[:-1]}}
    with open(tmp_path / "new.yaml", "w") as f:
        f.write("corpus: {vocab: 81, bos: 0, eos: 1}\n")
    total = sum(map(len, pool))

    def shuffle(out, seed=0, val_games=6, part_tokens=total // 4):
        lc.shuffle(argparse.Namespace(corpus=src, inp=months, out=str(tmp_path / out), config=str(tmp_path / "new.yaml"),
                                      val_games=val_games, part_tokens=part_tokens, seed=seed, workers=2, write_workers=2))
        meta = read_json(tmp_path / out / "meta.json")
        parts = [np.load(tmp_path / out / f"train-{k:04d}.npy") for k in range(len(meta["parts"]))]
        assert sorted(os.listdir(tmp_path / out)) == sorted(
            ["meta.json", "val.npy", "val_released.npy", "val_games.npz"] + [f"train-{k:04d}.npy" for k in range(len(parts))])
        return meta, parts, np.load(tmp_path / out / "val.npy")

    meta, parts, val = shuffle("a")
    train, held = [g for p in parts for g in games_of(p)], games_of(val)
    assert len(held) == 6 and len(train) == 32 and sorted(train + held) == pool  # each of the 38 once, whole
    assert all(p.dtype == np.uint8 and p[0] == lc.BOS and p[-1] == lc.EOS for p in [*parts, val])
    assert meta["config"] == {"name": "new", "corpus": {"vocab": 81, "bos": 0, "eos": 1}}
    assert meta["val"] == len(val) and meta["parts"] == [len(p) for p in parts] and len(parts) == 3
    record = meta["shuffled"]
    assert (record["kept_games"], record["repeats_dropped"], record["held_out_dropped"], record["tokens"]) == (38, 2, 1, total)
    assert record["games"] == [len(games_of(p)) for p in parts] and record["val_games"] == 6 and record["seed"] == 0
    assert record["corpus"] == {"config": "chess_pretrain", "parts": 2, "tokens": len(source[1]) + len(source[2]), "games": 15,
                                "val_released": len(source[0])}
    origin = lambda games: [sum(rated[g][0] == i for g in games) for i in range(3)]
    assert list(record["train_games"].values()) == origin(train) and list(record["val_games_by_source"].values()) == origin(held)
    assert list(record["train_games"]) == ["corpus", "2022-04", "2022-05"] and min(origin(train)) > 0
    assert [rated[g][0] for g in train] != sorted(rated[g][0] for g in train)  # the sources are mixed
    assert np.array_equal(np.load(tmp_path / "a" / "val_released.npy"), source[0])
    with np.load(tmp_path / "a" / "val_games.npz") as z:
        assert [(int(o), int(w), int(b)) for o, w, b in zip(z["origin"], z["white"], z["black"])] == [rated[g] for g in held]
    corpus = Corpus(str(tmp_path / "a"))
    assert len(corpus.parts) == 3 and np.array_equal(corpus.val, val) and corpus.cfg["name"] == "new"
    again, other = shuffle("b"), shuffle("c", seed=1)
    order = lambda r: [g for p in r[1] for g in games_of(p)]
    assert order(again) == train and games_of(again[2]) == held
    assert order(other) != train and sorted(order(other) + games_of(other[2])) == pool
    assert len(shuffle("d", part_tokens=10 ** 9)[1]) == 1 and len(games_of(shuffle("e", val_games=1)[2])) == 1
    with pytest.raises(SystemExit, match="meta.json exists"):
        shuffle("b")
    with pytest.raises(SystemExit, match="not a corpus as corpus.py built it"):
        lc.shuffle(argparse.Namespace(corpus=str(tmp_path / "a"), inp=months, out=str(tmp_path / "f"), config=str(tmp_path / "new.yaml"),
                                      val_games=1, part_tokens=10 ** 9, seed=0, workers=1, write_workers=1))

