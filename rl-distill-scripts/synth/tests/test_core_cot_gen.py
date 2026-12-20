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


def run(seed, shard, answers="released", **more):
    g = cot_gen.Gen(argparse.Namespace(seed=seed, shard=shard, answers=answers, pylib=PYLIB, **more))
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


def test_assemble_copies_cut_other_lines_in_a_new_order(tmp_path):
    """assemble --rollouts K --copies 2: a train puzzle gets a second trace, index <index>#1, of the lines its first
    left out (topped up from the candidate's others to K or to all it has), the candidates and their lines in an order
    of its own, the prompt and the answer the puzzle's; a val puzzle keeps one trace; the same seed gives the same."""
    a, b, c = (["Ng5xf7", "Ng5xf7 Ke8xf7", "Ng5xf7 Ke8xf7 Qd1f3+", "Ng5xf7 Ke8xf7 Bc4xd5+"], ["Bc4xd5", "Bc4xd5 Qd8xd5", "Bc4xd5 Qd8xg5"],
               ["Pd2d4"])
    trace = lambda groups: "<T> " + " <sep> ".join(line for g in groups for line in g) + " </T>" + PUZZLE["answer"]
    row = {**{k: PUZZLE[k] for k in ("index", "split", "band", "rating", "pgn", "moves_list")}, "noinj": trace([b, a, c]),
           "inj": trace([c, a, b]), "stats": {"lines_inj": 8, "lines_noinj": 8, "plies_noinj": [1, 2, 2, 1, 2, 3, 3, 1], "cands": 3}}
    os.makedirs(tmp_path / "gen" / "shard-00")
    with open(tmp_path / "gen" / "shard-00" / "gen.jsonl", "w") as f:
        f.write(json.dumps(row) + "\n" + json.dumps({**row, "index": "held", "split": "val"}) + "\n")
    body = lambda t: t.split(" </T>")[0][4:].split(" <sep> ")
    outs = []
    for name, seed in (("one", 0), ("again", 0), ("other", 1)):
        out = str(tmp_path / name / "set")
        os.makedirs(tmp_path / name)
        cot_gen.assemble(argparse.Namespace(gen=str(tmp_path / "gen"), out=out, answers="line", pylib=PYLIB, rollouts=2, copies=2, seed=seed))
        outs.append({v: json.load(open(f"{out}_{v}/train-000.json"))["results"] for v in ("inj", "noinj")})
        assert [r["index"] for r in json.load(open(f"{out}_noinj/val-000.json"))["results"]] == ["held"]
        stats = {r["index"]: r["stats"] for r in json.load(open(f"{out}_stats.json"))}
        assert set(stats) == {PUZZLE["index"], f"{PUZZLE['index']}#1", "held"}
        assert (stats[f"{PUZZLE['index']}#1"]["copy"], stats[f"{PUZZLE['index']}#1"]["lines_not_in_copy0"], stats[f"{PUZZLE['index']}#1"]["lines_noinj"]) == (1, 3, 5)
    first, second = outs[0]["noinj"]
    text = lambda r: r["cot_by_method"]["trajectory_sep"]["cot_format_no_labels"]
    assert (first["index"], second["index"]) == (PUZZLE["index"], f"{PUZZLE['index']}#1")
    assert (second["pgn"], second["moves_list"]) == (first["pgn"], first["moves_list"]) and text(second).endswith(" </T>" + LINE)
    assert body(text(first)) == b[:2] + a[:2] + c  # copy 0 is the --rollouts 2 trace as it was
    got = body(text(second))
    assert {a[2], a[3], b[2], c[0]} <= set(got) and len(got) == 5 == len(set(got)) and len(set(got) & set(b[:2])) == 1
    heads = [line.split()[0] for line in got]
    assert sorted(heads) == ["Bc4xd5"] * 2 + ["Ng5xf7"] * 2 + ["Pd2d4"] and len([h for h, n in zip(heads, heads[1:]) if h != n]) == 2  # grouped by candidate
    assert SOLUTION in body(text(outs[0]["inj"][1]))  # the injected solution line stays in every copy
    assert outs[0] == outs[1] and set(body(text(outs[2]["noinj"][1]))) >= {a[2], a[3], b[2], c[0]}  # the seed decides only picks and orders
    with pytest.raises(AssertionError, match="--rollouts"):
        cot_gen.assemble(argparse.Namespace(gen=str(tmp_path / "gen"), out=str(tmp_path / "bad"), answers="line", pylib=PYLIB, rollouts=0, copies=2, seed=0))


def test_a_search_over_fewer_first_moves():
    """--candidates 4: the model's first 4 draws of the 8 a default search of the same seed takes (the same Gumbel keys),
    10 rollouts each; the solution's first move still joins the injected trace."""
    r8, r4 = run(0, 0)[0], run(0, 0, candidates=4)[0]
    no8, no4, st = lines(r8["noinj"]), lines(r4["noinj"]), r4["stats"]
    assert st["cands"] == 4 and len({line[0] for line in no4}) == 4 and {line[0] for line in no4} < {line[0] for line in no8}
    assert st["rollouts"] == 40 + 10 * (not st["gt_found"]) and abs(st["cand_mass"] - 4 / 37) < 1e-9
    firsts = [line[0] for line in lines(r4["inj"])]
    assert "Ng5xf7" in firsts and len(set(firsts)) == 4 and SOLUTION.split() in lines(r4["inj"])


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



def test_assemble_keeps_fewer_lines_a_candidate(tmp_path):
    """assemble --rollouts K keeps at most K of each candidate's lines, in their order (so two K nest), with the answer
    and the candidates' order unchanged; the injected solution line stays; the stats count the kept lines."""
    a, b, c = (["Ng5xf7", "Ng5xf7 Ke8xf7", "Ng5xf7 Ke8xf7 Qd1f3+", "Ng5xf7 Ke8xf7 Bc4xd5+"], ["Bc4xd5", "Bc4xd5 Qd8xd5", "Bc4xd5 Qd8xg5"],
               ["Pd2d4"])
    trace = lambda groups: "<T> " + " <sep> ".join(line for g in groups for line in g) + " </T>" + PUZZLE["answer"]
    row = {**{k: PUZZLE[k] for k in ("index", "split", "band", "rating", "pgn", "moves_list")}, "noinj": trace([b, a, c]),
           "inj": trace([c, a, b]), "stats": {"lines_inj": 8, "lines_noinj": 8, "plies_noinj": [1, 2, 2, 1, 2, 3, 3, 1], "cands": 3}}
    os.makedirs(tmp_path / "gen" / "shard-00")
    with open(tmp_path / "gen" / "shard-00" / "gen.jsonl", "w") as f:
        f.write(json.dumps(row) + "\n")
    got = {}
    for k in (0, 2, 1):
        out = str(tmp_path / f"k{k}" / "set")
        os.makedirs(tmp_path / f"k{k}")
        cot_gen.assemble(argparse.Namespace(gen=str(tmp_path / "gen"), out=out, answers="line", pylib=PYLIB, rollouts=k))
        got[k] = {v: json.load(open(f"{out}_{v}/train-000.json"))["results"][0]["cot_by_method"]["trajectory_sep"]["cot_format_no_labels"]
                  for v in ("inj", "noinj")}
        (stats,) = json.load(open(f"{out}_stats.json"))
        if k:
            assert (stats["stats"]["lines_noinj"], stats["stats"]["rollouts_kept"], stats["stats"]["cands"]) == ([0, 3, 5][k], k, 3)
            assert stats["stats"]["plies_noinj"] == [[], [1, 1, 1], [1, 2, 1, 2, 1]][k]
    body = lambda t: t.split(" </T>")[0][4:].split(" <sep> ")
    assert all(t.endswith(" </T>" + LINE) for g in got.values() for t in g.values())
    assert body(got[0]["noinj"]) == b + a + c and body(got[2]["noinj"]) == b[:2] + a[:2] + c and body(got[1]["noinj"]) == [b[0], a[0], c[0]]
    # the full solution line (the third of its candidate's lines) stays in the injected variant, in the last kept place
    assert body(got[2]["inj"]) == c + [a[0], SOLUTION] + b[:2] and body(got[1]["inj"]) == c + [SOLUTION] + [b[0]]
    assert set(body(got[1]["noinj"])) < set(body(got[2]["noinj"])) < set(body(got[0]["noinj"]))
