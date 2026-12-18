"""datagen/cot_gen.py's trace builder around a stand-in for the model (uniform move scores, rollouts that end at once):
the two trace variants of a puzzle, each shard's own random draws, and the answers (the full solution line, or the
released trace's). Needs python-chess (skipped without it)."""

import argparse
import io
import json
import math
import os

import pytest

chess = pytest.importorskip("chess")

from datagen import cot_gen  # noqa: E402

# the position after 5... Nxd5 (white to move, 37 legal moves) and a 3-ply solution
PUZZLE = {"index": 7, "split": "train", "band": "B1", "rating": 1000, "pgn": "1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 4. Ng5 d5 5. exd5 Nxd5",
          "moves_list": ["f6d5", "g5f7", "e8f7", "d1f3"], "answer": " Ng5xf7 <call_env>"}
SOLUTION = "Ng5xf7 Ke8xf7 Qd1f3+"


PYLIB = os.path.dirname(os.path.dirname(chess.__file__))
LINE = " Ng5xf7 <call_env> Ke8xf7 Qd1f3+ <call_env>"  # the puzzle's full solution line as an answer


def run(seed, shard, answers="released"):
    g = cot_gen.Gen(argparse.Namespace(seed=seed, shard=shard, answers=answers, pylib=PYLIB))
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


def test_answers_are_the_full_solution_line():
    """--answers line (the default): the answer is every solver move of the solution with its <call_env> and the replies
    between them, whatever the released trace's answer was (it stops after the 4th reply); the thinking is the same
    samples as with --answers released."""
    line, released = run(0, 0, "line")[0], run(0, 0)[0]
    for v in ("inj", "noinj"):
        assert line[v].split(" </T>") == [released[v].split(" </T>")[0], LINE] and released[v].endswith(" </T>" + PUZZLE["answer"])
    six = "Kh4h5 Kd4c4 Kh5xh6 Kc4b3 Pg4g5 Kb3xa3 Pg5g6 Ka3b2 Pg6g7 Pa4a3 Pg7g8=Q".split()  # 6 solver moves, 5 replies
    answer = cot_gen.line_answer(six)
    assert answer == (" Kh4h5 <call_env> Kd4c4 Kh5xh6 <call_env> Kc4b3 Pg4g5 <call_env> Kb3xa3 Pg5g6 <call_env> Ka3b2 Pg6g7 "
                      "<call_env> Pa4a3 Pg7g8=Q <call_env>") and answer.count("<call_env>") == 6
    with pytest.raises(AssertionError):
        cot_gen.line_answer(six[:-1])  # a line ends on a solver move
    board = chess.pgn.read_game(io.StringIO(PUZZLE["pgn"])).end().board()
    from tasks import _lan_word
    assert cot_gen.line_answer(cot_gen.solution(chess, _lan_word, board, PUZZLE["moves_list"][1:])) == LINE


def test_assemble_rewrites_the_answers(tmp_path):
    """assemble --answers line gives the rows of a set generated with the released answers the full lines (the thinking
    untouched); --answers released leaves the rows as generated."""
    row = run(0, 0)[0]
    os.makedirs(tmp_path / "gen" / "shard-00")
    with open(tmp_path / "gen" / "shard-00" / "gen.jsonl", "w") as f:
        f.write(json.dumps(row) + "\n")
    for answers, want in (("line", LINE), ("released", PUZZLE["answer"])):
        out = str(tmp_path / answers / "set")
        os.makedirs(tmp_path / answers)
        cot_gen.assemble(argparse.Namespace(gen=str(tmp_path / "gen"), out=out, answers=answers, pylib=PYLIB))
        for v in ("inj", "noinj"):
            (got,) = json.load(open(f"{out}_{v}/train-000.json"))["results"]
            trace = got["cot_by_method"]["trajectory_sep"]["cot_format_no_labels"]
            assert trace == row[v].split(" </T>")[0] + " </T>" + want and got["moves_list"] == PUZZLE["moves_list"]
            assert json.load(open(f"{out}_{v}/val-000.json")) == {"results": []}
