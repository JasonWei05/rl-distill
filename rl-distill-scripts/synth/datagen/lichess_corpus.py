"""More games of the released chess pretraining corpus's kind: the Lichess 2022 months it lacks, filtered and tokenised as
its games are, without the games it already holds.

Source: database.lichess.org's monthly dumps of rated standard games (CC0), read as a stream: curl into zstd -dc, never
stored; a transfer that breaks is resumed at the byte it stopped at. The released corpus (HF
chess-pre-to-post/pretrain_v1_20b = pavelslab-nyu/pretrain_v1_54B, arXiv 2607.16097; corpus.py packs it) holds about a
third of 2022 (by samples: the first 10 to 14 days of Jan, Feb, Mar, Sep, Nov and Dec, most of June 1-24, Aug 7-18 and
Oct 9-31; nothing of Apr, May and Jul).

Filters: the released set's, read off the released corpus on 2026-12-18 by tokenising Lichess games and looking each up
in the 141 built parts (hashes). They were verified on June and August, the blocks of the corpus its position filter was
applied to (the blocks of the other months hold 91% of the released puzzles' source games). The check: 200,000 games
of June 1 (the dump's games from 1,150,000 on), built with no hashes: 121,446 kept, 99.975% of them in the corpus; of
the 109,580 corpus games of the stretch (those of 30 plies or more, which no other game repeats) 99.982% are kept.
  time control  every Event but Bullet and UltraBullet (no "bullet" in the Event header, as the released
                preprocess_human_games.py; Classical and Correspondence stay): of 67,952 Bullet games one is "in the
                corpus" (as another game's moves).
  ratings       both players rated 800 to 2999: none of 1,052 games with a player under 800 is in the corpus (443 of
                them with a mean rating of 800 or more, the released script's criterion), 242 of 243 with the lower
                rating in 800-819 are. The upper bound is the released script's 3000 (there on the mean): no game
                seen has a player that high.
  length        the movetext with its move numbers ("1. e4 e5 2. Nf3") has 49 characters or more. This is the released
                bound (the paper says 10 plies): it splits the 465 games of 9 and 10 plies of the stretch exactly (those
                of 34 characters of moves and spaces are in the corpus, 297; those of 33 are not), every game of 11
                plies has 50, and in 20.7M games of 16 June and August parts none has under 9 plies or under 49.
  standard      no Variant but Standard and no FEN header (the dump holds rated standard games only: none is dropped).
  positions     a game that reaches the position of a released puzzle (the benchmark B1-B5, the SFT pool, the RL pools:
                the puzzle's FEN, the position before its trigger move) or the position after the trigger move is
                dropped; a position is the piece placement and the side to move (the released decontaminate.py). The
                released filter is the FEN's alone: of 842 games that reach one 2 are in the corpus, of 17 that reach
                only a position after a trigger move all are. Those 17 (0.016% of games) are dropped here too: it is
                the position the puzzle is asked in.
  membership    a game whose tokens are those of a game of the built corpus is dropped (hashes: blake2b-64 of the token
                bytes), so a short game that repeats one of the corpus move for move goes as well: with the hashes the
                stretch keeps 30 games (0.025% of its kept games: in no released puzzle's way, yet not in the corpus).
Tokens: the released tokenizer's (chess_hf/tokenizer.py _pgn_to_tokens): <bos>, per move its piece, from-square, [x],
to-square, [= piece], [+ or #] (a castling: O-O or O-O-O, [+ or #]), <eos>.

    python datagen/lichess_corpus.py hashes --corpus <the study's S3 root, drivers/paths.py>/data/chess_tpp100 \
        --out /tmp/jw_chess_corpus2022/hashes_tpp100.npy
    python datagen/lichess_corpus.py month --month 2022-04 --hashes /tmp/jw_chess_corpus2022/hashes_tpp100.npy \
        --puzzles /tmp/jw_chess/hf --out /tmp/jw_chess_corpus2022/months   # -> months/2022-04/{shard-<k>.npz, DONE}
    python datagen/lichess_corpus.py hashes --corpus /tmp/jw_chess_corpus2022/chess_l22 \
        --out /tmp/jw_chess_corpus2022/hashes_l22.npy   # the corpus the games join, all of it (configs/chess_l22.yaml)
    python datagen/lichess_corpus.py assemble --in /tmp/jw_chess_corpus2022/months --out /tmp/jw_chess_corpus2022/chess_l22 \
        --hashes /tmp/jw_chess_corpus2022/hashes_l22.npy   # -> train-<k>.npy from its part 174 on, ratings-<k>.npy

hashes: the sorted unique hashes of every game of a built corpus (val.npy and the train-<k>.npy of a directory or an
S3 prefix, read into memory; chess_tpp100: 182,558,206 games, 168,471,834 hashes, 1.35 GB). month: one dump; a month
that has DONE is skipped, one without it starts over. A shard holds about --shard-games kept games in the dump's order:
tokens (the uint8 stream of whole games), white, black (ratings), date (days since 2022-01-01) and hash, one of each a
game; DONE holds the counters. A worker reads about 1,100 games a second (0.8 ms a game); Lichess sent 0.3 to 6 MB/s a
transfer on 2026-12-18 (3 MB/s is 9,000 games/s), so the stream sets the pace and the months are best run side by side.
assemble: every month's games but the repeats among them (by hash) and, with --hashes, the games of another hashes file
(the months were read against the hashes of the corpus as it was built then; the corpus they join may hold more),
shuffled over all months by --seed, as corpus.py's parts, the two ratings of every game beside them; it holds all tokens
in memory (about 1.2 bytes a token). An --out that is a corpus corpus.py built (its meta.json has the config) is
extended: the parts are numbered on from its last and its meta.json gets their token counts and, under "lichess", this
step's record (corpus.build keeps both). Any other --out gets the parts from --first-part on and a meta.json of its own.
shuffle: instead of assemble, one corpus of one distribution: the games of a built corpus (--corpus: its training parts)
and of the months, each once, in one random order; the first --val-games are its validation set, the rest its parts
(shuffle()). It holds all tokens in memory and writes as many.
Needs python-chess (PYTHONPATH=/tmp/jw_chess/pylib), curl
and zstd.
"""
import argparse
import collections
import datetime
import hashlib
import io
import multiprocessing
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np

try:
    import chess
except ImportError:  # hashes, assemble and shuffle need no python-chess (a ScaleTrain pod has none); month does
    chess = None

SYNTH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SYNTH)  # synth/: its modules, from any directory

from files import atomic, read_json, write_json
from tasks import Chess

URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
FILTERS = {"time control": "no 'bullet' in the Event header", "ratings": "both players 800 to 2999",
           "length": "the movetext with its move numbers ('1. e4 e5 2. Nf3') is at least 49 characters",
           "standard": "no Variant but Standard, no FEN header",
           "positions": "reaches no released puzzle's FEN (placement and side to move) and no position after its trigger move",
           "membership": "its token bytes are not those of a game of the built corpus (hashes)"}
DROPS = ("bullet", "not_standard", "rating", "short", "position", "in_corpus")  # a game's drops, in the order they are tried
MIN_MOVETEXT, MIN_RATING, MAX_RATING, DAY0 = 49, 800, 3000, datetime.date(2022, 1, 1)
EVENT = b'\n\n[Event "'  # where a game of a dump begins, after the first
BATCH = 4 << 20  # the bytes of PGN a worker gets at a time: about 1,800 games
NOT_STANDARD = re.compile(rb'\n\[FEN "|\n\[Variant "(?!Standard")')
WHITE, BLACK = re.compile(rb'\n\[WhiteElo "(\d+)"\]'), re.compile(rb'\n\[BlackElo "(\d+)"\]')
DATE = re.compile(rb'\n\[UTCDate "(\d{4})\.(\d\d)\.(\d\d)"\]')
STRIP = re.compile(r"\{[^}]*\}|\d+\.(?:\.\.)?|[?!]+|1-0|0-1|1/2-1/2|\*")  # what a movetext holds besides its SAN moves
IDS = {w: i for i, w in enumerate(Chess.WORDS)}
BOS, EOS = IDS["<bos>"], IDS["<eos>"]
PIECE = chess and [None] + [IDS[chess.piece_symbol(p).upper()] for p in chess.PIECE_TYPES]  # by python-chess piece type
SQUARE = chess and [IDS[chess.square_name(s)] for s in chess.SQUARES]
POSITIONS, HASHES = frozenset(), np.zeros(0, np.uint64)  # what work() drops against: month() sets them before the pool forks


def position(board):
    """A board's piece placement and side to move: the first two fields of its FEN, as a key."""
    return (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings, board.occupied_co[chess.WHITE],
            board.turn)


def puzzle_positions(hf):
    """The positions of the released puzzles (the HF datasets chess_puzzle_training_datasets and chess_puzzle_benchmark
    under hf): every puzzle's FEN, the position before its trigger move, and the position after that move."""
    import pandas as pd
    out = set()

    def add(fen, trigger):
        board = chess.Board(fen)
        out.add(position(board))
        board.push_uci(trigger)
        out.add(position(board))
        return board
    for name in ("sft/sft_dataset.csv", "rl/rl_dataset.csv", "rl/rl_dataset_easy_skewed.csv"):
        df = pd.read_csv(os.path.join(hf, "chess_puzzle_training_datasets", name), usecols=["FEN", "Moves"])
        for fen, moves in zip(df.FEN, df.Moves):
            add(fen, moves.split()[0])
    for k in range(1, 6):
        for x in pd.read_parquet(os.path.join(hf, "chess_puzzle_benchmark", "think", f"test_B{k}.parquet")).extra_info:
            assert position(add(x["original_FEN"], x["Moves"].split()[0])) == position(chess.Board(x["FEN"])), x["PuzzleId"]
    return frozenset(out)


def movetext_length(sans):
    """The length of a game's moves as PGN movetext, "1. e4 e5 2. Nf3": a space between two moves, and before each of
    White's its number, a dot and a space."""
    return len(" ".join(sans)) + sum(len(str(k)) + 2 for k in range(1, (len(sans) + 1) // 2 + 1))


def encode(sans):
    """A game's tokens, as the released tokenizer writes them, from its SAN moves; None if it reaches one of POSITIONS."""
    board, out = chess.Board(), bytearray([BOS])
    for san in sans:
        mv = board.parse_san(san)
        if board.is_castling(mv):
            out.append(IDS["O-O"] if chess.square_file(mv.to_square) == 6 else IDS["O-O-O"])
        else:
            out.extend((PIECE[board.piece_type_at(mv.from_square)], SQUARE[mv.from_square]))
            if board.is_capture(mv):
                out.append(IDS["x"])
            out.append(SQUARE[mv.to_square])
            if mv.promotion:
                out.extend((IDS["="], PIECE[mv.promotion]))
        board.push(mv)
        if board.is_check():
            out.append(IDS["#"] if board.is_checkmate() else IDS["+"])
        if position(board) in POSITIONS:
            return None
    out.append(EOS)
    return bytes(out)


def game_hash(tokens):
    """The 64-bit hash of a game: of the bytes of its tokens, <bos> to <eos>."""
    return int.from_bytes(hashlib.blake2b(tokens, digest_size=8).digest(), "little")


def game_hashes(tokens):
    """The hash of every game of a uint8 stream of whole games."""
    starts, b = np.flatnonzero(tokens == BOS).tolist(), tokens.tobytes()
    return np.fromiter((game_hash(b[i:j]) for i, j in zip(starts, starts[1:] + [len(b)])), np.uint64, len(starts))


def member(h, hashes):
    """Which of the hashes h are in the sorted array hashes."""
    i = np.searchsorted(hashes, h)
    return hashes[np.minimum(i, len(hashes) - 1)] == h if len(hashes) else np.zeros(len(h), bool)


def work(batch):
    """A run of whole games of a dump (PGN bytes) -> the games kept, in order (tokens: their uint8 stream; white, black,
    date, hash: one a game), and n: the games read, dropped by each of DROPS and kept, and the kept tokens."""
    n, games, days = collections.Counter(), [], {}
    for g in batch[len(EVENT) - 2:].split(EVENT):  # a game from the value of its Event header on
        n["read"] += 1
        head, _, moves = g.partition(b"\n\n")
        if b"bullet" in head[:head.index(b'"')].lower():
            n["bullet"] += 1
            continue
        w, b, d = WHITE.search(head), BLACK.search(head), DATE.search(head)
        if NOT_STANDARD.search(head) or not d:
            n["not_standard"] += 1
            continue
        if not (w and b and MIN_RATING <= int(w[1]) < MAX_RATING and MIN_RATING <= int(b[1]) < MAX_RATING):
            n["rating"] += 1
            continue
        sans = STRIP.sub(" ", moves.decode()).split()
        if len(sans) < 11 and movetext_length(sans) < MIN_MOVETEXT:  # 11 plies are 50 characters or more
            n["short"] += 1
            continue
        tokens = encode(sans)
        if tokens is None:
            n["position"] += 1
            continue
        if d[0] not in days:
            days[d[0]] = (datetime.date(int(d[1]), int(d[2]), int(d[3])) - DAY0).days
        games.append((tokens, int(w[1]), int(b[1]), days[d[0]], game_hash(tokens)))
    new = ~member(np.array([g[4] for g in games], np.uint64), HASHES)
    n["in_corpus"] = int((~new).sum())
    games = [g for g, keep in zip(games, new) if keep]
    tokens = np.frombuffer(b"".join(g[0] for g in games), np.uint8)
    n.update(kept=len(games), tokens=len(tokens))
    column = lambda i, dtype: np.array([g[i] for g in games], dtype)
    return {"n": n, "tokens": tokens, "white": column(1, np.uint16), "black": column(2, np.uint16),
            "date": column(3, np.uint16), "hash": column(4, np.uint64)}


def batches(read, limit=None, size=BATCH):
    """The PGN stream read(size) gives, in pieces of about `size` bytes cut where a game begins, so each is a run of whole
    games; with limit, the stream's first `limit` games only."""
    rest, left = b"", limit
    while left != 0:
        data = read(size)
        rest += data
        cut = rest.rfind(EVENT) if data else len(rest.rstrip())  # at the stream's end: its last games
        if cut > 0:
            batch, rest = rest[:cut], rest[cut + 2:]
            if left is not None:
                n = batch.count(EVENT) + 1
                if n > left:  # the first `left` of its games
                    cut = 0
                    for _ in range(left):
                        cut = batch.index(EVENT, cut + 1)
                    batch = batch[:cut]
                left -= min(n, left)
            yield batch
        if not data:
            return


class Dump:
    """A dump as a stream: read(n) is its decompressed bytes. curl feeds zstd -dc through this process, which counts the
    bytes, so that a transfer that breaks goes on from the byte it stopped at (an HTTP range); it gives up after ten
    failures in a row that brought nothing."""

    def __init__(self, url):
        self.url, self.got, self.curl, self.closed, self.failed = url, 0, None, False, False
        self.zstd = subprocess.Popen(["zstd", "-dc", "--long=31"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.read = self.zstd.stdout.read
        self.feeder = threading.Thread(target=self.feed, daemon=True)
        self.feeder.start()

    def feed(self):
        fails = 0
        while fails < 10:
            before = self.got
            self.curl = subprocess.Popen(["curl", "-sSfL", "-r", f"{self.got}-", self.url], stdout=subprocess.PIPE)
            while chunk := self.curl.stdout.read(1 << 20):
                try:
                    self.zstd.stdin.write(chunk)
                except BrokenPipeError:  # zstd ended: close() before the dump's end, or a stream zstd cannot read
                    return
                self.got += len(chunk)
            if self.closed:  # close() ended the transfer
                return
            if self.curl.wait() == 0:
                break
            fails = fails + 1 if self.got == before else 1
            print(f"{time.strftime('%H:%M:%S')} the transfer broke at byte {self.got:,} (curl exit {self.curl.returncode}); "
                  f"resuming in {30 * fails} s", flush=True)
            time.sleep(30 * fails)
        else:
            self.failed = True
        self.zstd.stdin.close()

    def close(self, whole):
        """End the stream; whole: it was read to its end, so the transfer and zstd must have ended well."""
        if whole:
            self.feeder.join()
            assert not self.failed and self.zstd.wait() == 0, f"{self.url}: the stream ended early ({self.got:,} bytes read)"
        else:
            self.closed = True
            self.zstd.kill()
            self.curl.kill()


class Parquet:
    """A month of Lichess's Hugging Face copy of the dumps (HF dataset Lichess/standard-chess-games: data/year=Y/month=M/
    train-<i>-of-<n>.parquet, the dump's games in its order, a row a game) as the stream a Dump gives: read(n) is PGN, each
    game its Event, WhiteElo, BlackElo and UTCDate headers (all work() reads) and its movetext. No transfer limit: the
    files are fetched --fetch at a time ahead of the reader into `cache` and deleted once read. from_date: the games
    from that day on only (the files before it are skipped by their last row's date, the rows before it dropped)."""

    def __init__(self, repo, month, cache, from_date=None, fetch=8):
        from concurrent.futures import ThreadPoolExecutor
        from huggingface_hub import HfApi
        year, mon = month.split("-")
        self.repo, self.cache, self.got = repo, cache, 0
        self.day = from_date and datetime.date.fromisoformat(from_date)
        tree = HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo=f"data/year={year}/month={mon}")
        self.files = sorted(f.path for f in tree if f.path.endswith(".parquet"))
        assert self.files, f"{repo}: no files of {month}"
        self.pool, self.fetch, self.next, self.flying, self.buf = ThreadPoolExecutor(fetch), fetch, self.first(), collections.deque(), b""
        self.rows = self.groups()

    def get(self, i):
        from huggingface_hub import hf_hub_download
        return hf_hub_download(self.repo, self.files[i], repo_type="dataset", local_dir=self.cache)

    def last_day(self, i):
        import pyarrow.parquet as pq
        path = self.get(i)
        f = pq.ParquetFile(path)
        day = f.read_row_group(f.metadata.num_row_groups - 1, columns=["UTCDate"])["UTCDate"][-1].as_py()
        os.remove(path)
        return day

    def first(self):
        """The first file with a game of from_date or later (the files are in the order of the dates)."""
        lo, hi = 0, len(self.files) - 1
        while self.day and lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (mid + 1, hi) if self.last_day(mid) < self.day else (lo, mid)
        return lo

    def groups(self):
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        text = lambda col: pc.fill_null(pc.cast(col, pa.string()), "?")
        while self.next < len(self.files) or self.flying:
            while self.next < len(self.files) and len(self.flying) < self.fetch:
                self.flying.append(self.pool.submit(self.get, self.next))
                self.next += 1
            path = self.flying.popleft().result()
            f = pq.ParquetFile(path)
            for k in range(f.metadata.num_row_groups):
                t = f.read_row_group(k, columns=["Event", "WhiteElo", "BlackElo", "UTCDate", "movetext"])
                if self.day:
                    t = t.filter(pc.greater_equal(t["UTCDate"], pa.scalar(self.day, pa.date32())))
                if not len(t):
                    continue
                pgn = pc.binary_join_element_wise(
                    '[Event "', text(t["Event"]), '"]\n[WhiteElo "', text(t["WhiteElo"]), '"]\n[BlackElo "', text(t["BlackElo"]),
                    '"]\n[UTCDate "', pc.strftime(t["UTCDate"], format="%Y.%m.%d"), '"]\n\n', text(t["movetext"]), "\n\n", "")
                yield "".join(pgn.to_pylist()).encode()
            self.got += os.path.getsize(path)
            os.remove(path)

    def read(self, n):
        while len(self.buf) < n:
            more = next(self.rows, None)
            if more is None:
                break
            self.buf += more
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def close(self, whole):
        self.pool.shutdown(wait=False, cancel_futures=True)


def save_shard(path, games):
    def write(tmp):
        with open(tmp, "wb") as f:
            np.savez(f, **games)
    atomic(path, write)


def month(a):
    out = os.path.join(a.out, a.month)
    if os.path.exists(os.path.join(out, "DONE")):
        print(f"{out}/DONE exists: the month is built")
        return
    os.makedirs(out, exist_ok=True)
    for name in os.listdir(out):  # a month without DONE starts over
        if os.path.isfile(os.path.join(out, name)):
            os.remove(os.path.join(out, name))
    global POSITIONS, HASHES
    parquet = getattr(a, "parquet", None)  # the HF copy instead of the dump
    POSITIONS, HASHES = puzzle_positions(a.puzzles), np.load(a.hashes)
    assert HASHES.dtype == np.uint64 and (HASHES[1:] > HASHES[:-1]).all(), f"{a.hashes}: not sorted unique hashes"
    print(f"{a.month}: {len(POSITIONS):,} puzzle positions, {len(HASHES):,} corpus hashes", flush=True)
    url, t0, said = a.url.format(month=a.month), time.time(), time.time()
    n, games, flying, shards = collections.Counter(), collections.defaultdict(list), collections.deque(), 0

    held = lambda: sum(map(len, games["hash"]))  # the kept games not yet in a shard

    def flush():
        nonlocal shards
        save_shard(os.path.join(out, f"shard-{shards:04d}.npz"), {k: np.concatenate(v) for k, v in games.items()})
        shards += 1
        games.clear()

    def land():  # the oldest batch in flight
        r = flying.popleft().get()
        n.update(r.pop("n"))
        for k, v in r.items():
            games[k].append(v)
        if held() >= a.shard_games:
            flush()

    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        # after the fork: a worker that held zstd's input open would keep the stream from ending
        dump = Parquet(parquet, a.month, os.path.join(out, "parquet"), a.from_date) if parquet else Dump(url)
        for batch in batches(dump.read, a.limit_games, BATCH):
            flying.append(pool.apply_async(work, (batch,)))
            if len(flying) == 2 * a.workers:  # the stream waits for the pool: at most this many batches in memory
                land()
            if time.time() - said > 60:
                said = time.time()
                print(f"{time.strftime('%H:%M:%S')} {a.month}: {n['read']:,} games read, {n['kept']:,} kept, "
                      f"{dump.got / 1e9:.2f} GB of the dump, {n['read'] / (said - t0):,.0f} games/s", flush=True)
        while flying:
            land()
    dump.close(whole=a.limit_games is None or n["read"] < a.limit_games)
    if held():
        flush()
    done = {"month": a.month, "url": url, **({"parquet": parquet, "from_date": a.from_date} if parquet else {}), "games_read": n["read"], "dropped": {k: n[k] for k in DROPS}, "kept_games": n["kept"],
            "kept_tokens": n["tokens"], "shards": shards, "seconds": round(time.time() - t0), "dump_bytes": dump.got,
            "limit_games": a.limit_games, "hashes": {"file": a.hashes, "entries": len(HASHES)},
            "puzzle_positions": len(POSITIONS), "filters": FILTERS}
    assert n["read"] == n["kept"] + sum(done["dropped"].values()), done
    write_json(os.path.join(out, "DONE"), done)
    print(done)


def gather(tokens, starts, lens):
    """The games at starts (lens tokens long) of the stream tokens, back to back in that order."""
    ends = np.cumsum(lens)
    return tokens[np.arange(ends[-1]) + np.repeat(starts - (ends - lens), lens)]


def assemble(a):
    path = os.path.join(a.out, "meta.json")
    corpus = read_json(path) if os.path.exists(path) else None  # the corpus.py build the parts are added to
    if corpus and ("config" not in corpus or "lichess" in corpus):
        sys.exit(f"{path} exists: games are added once, to a corpus corpus.py built; give another --out")
    first_part = len(corpus["parts"]) if corpus else a.first_part
    months = sorted(m for m in os.listdir(a.inp) if os.path.isdir(os.path.join(a.inp, m)))
    done = {m: read_json(os.path.join(a.inp, m, "DONE")) for m in months}  # every month there is built
    assert len({d["hashes"]["entries"] for d in done.values()}) == 1 and not any(d["limit_games"] for d in done.values()), done
    tokens, at = np.empty(sum(d["kept_tokens"] for d in done.values()), np.uint8), 0
    starts, columns = [], collections.defaultdict(list)
    for m in months:
        before, games = at, 0
        for k in range(done[m]["shards"]):
            with np.load(os.path.join(a.inp, m, f"shard-{k:04d}.npz")) as shard:
                t = shard["tokens"]
                tokens[at:at + len(t)] = t
                starts.append(at + np.flatnonzero(t == BOS))
                for name in ("white", "black", "hash"):
                    columns[name].append(shard[name])
                at, games = at + len(t), games + len(shard["hash"])
        assert (at - before, games) == (done[m]["kept_tokens"], done[m]["kept_games"]), (m, at - before, games)
    white, black, hashes = (np.concatenate(columns[name]) for name in ("white", "black", "hash"))
    starts = np.concatenate(starts)
    lens = np.diff(starts, append=at)
    assert len(starts) == len(hashes) and (tokens[starts + lens - 1] == EOS).all()
    first = np.sort(np.unique(hashes, return_index=True)[1])  # a game that repeats an earlier one, move for move, is dropped
    repeats, also = len(hashes) - len(first), np.load(a.hashes) if a.hashes else np.zeros(0, np.uint64)
    first = first[~member(hashes[first], also)]
    order = first[np.random.default_rng(a.seed).permutation(len(first))]
    ends = np.cumsum(lens[order])
    parts = max(1, round(ends[-1] / a.part_tokens))
    cuts = np.searchsorted(ends, ends[-1] * np.arange(parts + 1) / parts, side="right")  # part k: games cuts[k] to cuts[k + 1]
    cuts[-1] = len(order)
    os.makedirs(a.out, exist_ok=True)
    meta = {"parts": [], "games": [], "first_part": first_part, "tokens": int(ends[-1]), "kept_games": len(order),
            "repeats_dropped": repeats, "in_corpus_dropped": len(hashes) - repeats - len(order),
            "assemble_hashes": {"file": a.hashes, "entries": len(also)}, "seed": a.seed, "part_tokens": a.part_tokens,
            "months": {m: {k: d[k] for k in ("games_read", "dropped", "kept_games", "kept_tokens", "seconds")}
                       for m, d in done.items()},
            "sources": [d["url"] for d in done.values()], "filters": FILTERS, "hashes": done[months[0]]["hashes"],
            "puzzle_positions": done[months[0]]["puzzle_positions"]}
    for k in range(parts):
        games = order[cuts[k]:cuts[k + 1]]
        for name, array in (("train", gather(tokens, starts[games], lens[games])),
                            ("ratings", np.stack([white[games], black[games]], 1))):
            def write(tmp):
                with open(tmp, "wb") as f:
                    np.save(f, array)
            atomic(os.path.join(a.out, f"{name}-{first_part + k:04d}.npy"), write)
        meta["parts"].append(int(lens[games].sum()))
        meta["games"].append(len(games))
        print(f"train-{first_part + k:04d}: {meta['games'][-1]:,} games, {meta['parts'][-1]:,} tokens", flush=True)
    write_json(path, {**corpus, "parts": corpus["parts"] + meta["parts"], "lichess": meta} if corpus else meta)
    print(f"{parts} parts, {meta['kept_games']:,} games, {meta['tokens']:,} tokens; {repeats:,} games dropped as repeats, "
          f"{meta['in_corpus_dropped']:,} as games of {a.hashes}")


def write_part(k):
    """Part k of a shuffle: its games back to back, to train-<k>.npy; (its tokens, its games). The arrays are the parent's
    (SHUFFLE, set before the pool forks)."""
    tokens, starts, lens, train, cuts, out = SHUFFLE
    games = train[cuts[k]:cuts[k + 1]]
    array = gather(tokens, starts[games], lens[games])

    def write(tmp):
        with open(tmp, "wb") as f:
            np.save(f, array)
    atomic(os.path.join(out, f"train-{k:04d}.npy"), write)
    return len(array), len(games)


def shuffle(a):
    """One corpus, of one distribution, from a built corpus's training parts and the months' shards (user 2026-12-19: "all
    data comes from the same distribution, meaning it should be shuffled and we also extract some smaller val dataset"):
    every game once (a game that repeats an earlier one move for move is dropped, the built corpus's games first; so are
    the games of the built corpus's validation set, which stays held out as val_released.npy), in one random order by
    --seed. Its first --val-games are the validation set (val.npy; val_games.npz: each one's origin, 0 the built corpus
    and 1, 2, ... the months in order, and its two ratings, 0 where the corpus has none), the rest the training parts of
    about --part-tokens. meta.json: --config, the counts, and this step's record under "shuffled"."""
    path = os.path.join(a.out, "meta.json")
    if os.path.exists(path):
        sys.exit(f"{path} exists: give another --out")
    src = read_json(os.path.join(a.corpus, "meta.json"))
    if "lichess" in src or "shuffled" in src:
        sys.exit(f"{a.corpus} is not a corpus as corpus.py built it (it has added or shuffled parts)")
    from data import load_config
    names = [os.path.join(a.corpus, f"train-{k:04d}.npy") for k in range(len(src["parts"]))]
    months = sorted(m for m in os.listdir(a.inp) if os.path.isdir(os.path.join(a.inp, m)))
    done = {m: read_json(os.path.join(a.inp, m, "DONE")) for m in months}  # every month there is built
    assert len({d["hashes"]["entries"] for d in done.values()}) <= 1 and not any(d["limit_games"] for d in done.values()), done
    tokens, at = np.empty(sum(src["parts"]) + sum(d["kept_tokens"] for d in done.values()), np.uint8), 0
    starts, columns = [], collections.defaultdict(list)

    def add(t, h, white, black, origin):
        nonlocal at
        tokens[at:at + len(t)] = t
        starts.append(at + np.flatnonzero(t == BOS))
        assert len(starts[-1]) == len(h), (origin, len(starts[-1]), len(h))
        for name, v in (("hash", h), ("white", white), ("black", black), ("origin", np.full(len(h), origin, np.uint8))):
            columns[name].append(v)
        at += len(t)

    with multiprocessing.get_context("fork").Pool(a.workers) as pool:  # the built corpus's games: their hashes, a part a task
        for k, h in enumerate(pool.imap(array_hashes, names, chunksize=1)):
            t = np.load(names[k])
            assert len(t) == src["parts"][k], names[k]
            add(t, h, np.zeros(len(h), np.uint16), np.zeros(len(h), np.uint16), 0)
    n_src = sum(map(len, columns["hash"]))
    for i, m in enumerate(months):
        before, games = at, 0
        for k in range(done[m]["shards"]):
            with np.load(os.path.join(a.inp, m, f"shard-{k:04d}.npz")) as shard:
                add(shard["tokens"], shard["hash"], shard["white"], shard["black"], i + 1)
                games += len(shard["hash"])
        assert (at - before, games) == (done[m]["kept_tokens"], done[m]["kept_games"]), (m, at - before, games)
    assert at == len(tokens)
    white, black, origin, hashes = (np.concatenate(columns[name]) for name in ("white", "black", "origin", "hash"))
    starts = np.concatenate(starts)
    lens = np.diff(starts, append=at)
    assert (tokens[starts + lens - 1] == EOS).all()
    first = np.sort(np.unique(hashes, return_index=True)[1])  # a game that repeats an earlier one, move for move, is dropped
    released = np.load(os.path.join(a.corpus, "val.npy"))
    kept = first[~member(hashes[first], np.unique(game_hashes(released)))]  # the built corpus's validation games stay out
    order = kept[np.random.default_rng(a.seed).permutation(len(kept))]
    assert 0 < a.val_games < len(order), (a.val_games, len(order))
    val, train = order[:a.val_games], order[a.val_games:]
    ends = np.cumsum(lens[train])
    parts = max(1, round(ends[-1] / a.part_tokens))
    cuts = np.searchsorted(ends, ends[-1] * np.arange(parts + 1) / parts, side="right")  # part k: games cuts[k] to cuts[k + 1]
    cuts[-1] = len(train)
    os.makedirs(a.out, exist_ok=True)
    for name, array in (("val", gather(tokens, starts[val], lens[val])), ("val_released", released)):
        def write(tmp):
            with open(tmp, "wb") as f:
                np.save(f, array)
        atomic(os.path.join(a.out, f"{name}.npy"), write)
    save_shard(os.path.join(a.out, "val_games.npz"), {"origin": origin[val], "white": white[val], "black": black[val]})
    global SHUFFLE
    SHUFFLE = (tokens, starts, lens, train, cuts, a.out)
    with multiprocessing.get_context("fork").Pool(min(a.workers, a.write_workers)) as pool:
        sizes = pool.map(write_part, range(parts), chunksize=1)
    assert [n for n, _ in sizes] == [int(lens[train[cuts[k]:cuts[k + 1]]].sum()) for k in range(parts)]
    sources = ["corpus", *months]
    count = lambda games: {name: int(n) for name, n in zip(sources, np.bincount(origin[games], minlength=len(sources)))}
    record = {"corpus": {"config": src["config"]["name"], "parts": len(src["parts"]), "tokens": sum(src["parts"]), "games": n_src,
                         "val_released": len(released)},
              "months": {m: {k: d[k] for k in ("games_read", "dropped", "kept_games", "kept_tokens", "seconds", "partial") if k in d}
                         for m, d in done.items()},  # partial: a month whose build was stopped (its first shards)
              "sources": [d["url"] for d in done.values()], "filters": FILTERS,
              "hashes": done[months[0]]["hashes"] if months else None,
              "puzzle_positions": done[months[0]]["puzzle_positions"] if months else None,
              "seed": a.seed, "part_tokens": a.part_tokens, "val_games": a.val_games, "games": [g for _, g in sizes],
              "kept_games": len(order), "tokens": int(lens[order].sum()), "repeats_dropped": len(hashes) - len(first),
              "held_out_dropped": len(first) - len(kept), "train_games": count(train), "val_games_by_source": count(val)}
    cfg = load_config(a.config if os.path.exists(a.config) else os.path.join(SYNTH, "configs", f"{a.config}.yaml"))
    write_json(path, {"config": cfg, "val": int(lens[val].sum()), "parts": [n for n, _ in sizes], "shuffled": record})
    print(f"{parts} parts, {len(train):,} games, {int(ends[-1]):,} training tokens; validation: {len(val):,} games, "
          f"{int(lens[val].sum()):,} tokens; {record['repeats_dropped']:,} games dropped as repeats, "
          f"{record['held_out_dropped']:,} as games of the built corpus's validation set")


def arrays(corpus):
    """The token arrays of a built corpus (corpus.py: val.npy and the train-<k>.npy), as paths or S3 URIs."""
    corpus = corpus.rstrip("/")
    if corpus.startswith("s3://"):
        ls = subprocess.run(["aws", "s3", "ls", corpus + "/"], check=True, capture_output=True, text=True).stdout
        names = [line.split()[-1] for line in ls.splitlines()]
    else:
        names = os.listdir(corpus)
    return [f"{corpus}/{name}" for name in sorted(names) if re.fullmatch(r"val\.npy|train-\d{4}\.npy", name)]


def array_hashes(path):
    """The hashes of the games of one array of a corpus, read from disk or from S3 into memory."""
    if path.startswith("s3://"):
        path = io.BytesIO(subprocess.run(["aws", "s3", "cp", path, "-"], check=True, capture_output=True).stdout)
    return game_hashes(np.load(path))


def hashes(a):
    paths = arrays(a.corpus)
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        h = np.concatenate(pool.map(array_hashes, paths, chunksize=1))
    unique = np.unique(h)

    def write(tmp):
        with open(tmp, "wb") as f:
            np.save(f, unique)
    atomic(a.out, write)
    print(f"{a.corpus}: {len(paths)} arrays, {len(h):,} games, {len(unique):,} unique hashes -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("hashes", help="the hashes of a built corpus's games")
    p.add_argument("--corpus", required=True, help="a corpus.py output: a directory or an s3:// prefix")
    p.add_argument("--out", required=True, help="the .npy of sorted unique uint64 hashes")
    p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("month", help="the kept games of one monthly dump")
    p.add_argument("--month", required=True, help="as 2022-04")
    p.add_argument("--hashes", required=True, help="the file of `hashes`: games in it are dropped")
    p.add_argument("--puzzles", required=True,
                   help="the directory of the released chess_puzzle_training_datasets and chess_puzzle_benchmark")
    p.add_argument("--out", required=True, help="the months' directory: this month's shards and DONE go to <out>/<month>")
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--limit-games", type=int, help="stop after this many games read")
    p.add_argument("--shard-games", type=int, default=2_000_000, help="about this many kept games a shard")
    p.add_argument("--url", default=URL, help="the dump's URL, {month} in it (a file:// URL reads a local copy)")
    p.add_argument("--parquet", help="read the month from this HF dataset instead of the dump (Lichess/standard-chess-games: "
                   "the same games, no transfer limit)")
    p.add_argument("--from-date", help="with --parquet: only the games from this day on, as 2022-05-13")
    p = sub.add_parser("assemble", help="the months' games, shuffled, as corpus.py's parts")
    p.add_argument("--in", dest="inp", required=True, help="the months' directory")
    p.add_argument("--out", required=True)
    p.add_argument("--part-tokens", type=int, default=293_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--first-part", type=int, default=0, help="the number of the first part written (an --out of its own)")
    p.add_argument("--hashes", help="a file of `hashes`: games in it are dropped too")
    p = sub.add_parser("shuffle", help="a built corpus's games and the months', as one shuffled corpus with its validation set")
    p.add_argument("--corpus", required=True, help="a corpus.py output directory (its training parts, val.npy and meta.json)")
    p.add_argument("--in", dest="inp", required=True, help="the months' directory")
    p.add_argument("--out", required=True)
    p.add_argument("--config", required=True, help="the new corpus's config (a yaml path, or a name of configs/): stored in its meta.json")
    p.add_argument("--val-games", type=int, default=10_000, help="the games held out as the validation set")
    p.add_argument("--part-tokens", type=int, default=293_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=64, help="processes hashing the built corpus's parts")
    p.add_argument("--write-workers", type=int, default=8, help="processes writing the parts (each holds a part's index: ~7 GB)")
    a = ap.parse_args()
    {"hashes": hashes, "month": month, "assemble": assemble, "shuffle": shuffle}[a.step](a)


if __name__ == "__main__":
    main()
