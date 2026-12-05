"""datagen/cot_gen.py's trace builder around a stand-in for the model (uniform move scores, rollouts that end at once):
the two trace variants of a puzzle, and each shard's own random draws. Needs python-chess (skipped without it)."""

import argparse
import math
import os

import pytest

chess = pytest.importorskip("chess")

from datagen import cot_gen  # noqa: E402

# the position after 5... Nxd5 (white to move, 37 legal moves) and a 3-ply solution
PUZZLE = {"index": 7, "split": "train", "band": "B1", "rating": 1000, "pgn": "1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 4. Ng5 d5 5. exd5 Nxd5",
          "moves_list": ["f6d5", "g5f7", "e8f7", "d1f3"], "answer": " Ng5xf7 <call_env>"}
SOLUTION = "Ng5xf7 Ke8xf7 Qd1f3+"


def run(seed, shard):
    g = cot_gen.Gen(argparse.Namespace(seed=seed, shard=shard, pylib=os.path.dirname(os.path.dirname(chess.__file__))))
    score = lambda ctx, cands: [-math.log(len(cands))] * len(cands)
    sample = lambda reqs: [[[1]] * n for _, n, _ in reqs]  # <eos> at once: a line is its candidate move alone
    (r,) = g.run([PUZZLE], sample, score)
    return r, [g.depth() for _ in range(8)]


def lines(trace):
    body, answer = trace.split(" </T>")
    assert body.startswith("<T> ") and answer == PUZZLE["answer"]
    return [line.split() for line in body[4:].split(" <sep> ")]


def test_traces_of_a_puzzle():
    """noinj: the lines of the model's 8 candidates (here one line each: the rollouts all end at once and repeats are
    dropped), then the released answer. inj: the same with the solution's first move among the candidates (in a random
    one's place if the model did not draw it) and the full solution as one of its lines."""
    r, _ = run(0, 0)
    assert {k: r[k] for k in ("index", "split", "band", "rating", "pgn", "moves_list")} == {k: PUZZLE[k] for k in PUZZLE if k != "answer"}
    no, inj, st = lines(r["noinj"]), lines(r["inj"]), r["stats"]
    assert st["cands"] == 8 and st["lines_noinj"] == len(no) == 8 and all(len(line) == 1 for line in no)
    assert len({line[0] for line in no}) == 8 and st["rollouts"] == 80 + 10 * (not st["gt_found"]) and abs(st["cand_mass"] - 8 / 37) < 1e-9
    firsts = [line[0] for line in inj]
    assert SOLUTION.split() in inj and "Ng5xf7" in firsts and len(set(firsts)) == 8 and st["lines_inj"] == len(inj)
    if st["gt_found"]:
        assert set(firsts) == {line[0] for line in no}
    else:
        assert len(set(firsts) - {line[0] for line in no}) == 1 and ["Ng5xf7"] not in no


def test_each_shard_has_its_own_draws():
    """A shard's draws (candidates, rollout depths, orders) come from (--seed, --shard): the same pair repeats them,
    another shard or seed does not, and seed 1 of shard 0 is not seed 0 of shard 1."""
    a = run(0, 0)
    assert run(0, 0) == a
    others = [run(0, 1), run(1, 0), run(0, 2)]
    for i, b in enumerate(others):
        assert b[0]["noinj"] != a[0]["noinj"] and b[1] != a[1]
        assert all(b != c for c in others[i + 1:])
