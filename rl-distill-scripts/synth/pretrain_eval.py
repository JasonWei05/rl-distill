"""No-CoT puzzle evaluation of a pretrained model in its pretraining format: the benchmark's B1-B5 puzzles as games.

A puzzle is a game (<bos> and its moves, as the pretraining corpus writes them) and a solution line: solver move,
opponent reply, ..., solver move. At each solver turn the model sees the game so far and plays the next move directly
(no <T>, no trace); a turn is solved by the solution's move or by any mate. The opponent's reply is the solution's.

- greedy: the legal move whose tokens the model gives the highest log-probability, at every solver turn.
- pass@k: free sampling at temperature 1 (any token sequence; an illegal or wrong move fails): the chance q that the
  model plays a solving move at every turn is the product over turns of the probability of the solving moves' tokens,
  so pass@k = 1 - (1 - q)^k exactly (no samples drawn).

    python pretrain_eval.py build --config configs/chess_big_bos.yaml --out /tmp/synth/data/chess_nocot/puzzles.json
    python pretrain_eval.py eval --model <HF dir> --puzzles /tmp/synth/data/chess_nocot/puzzles.json --out EVAL.json
build needs python-chess and the benchmark files (the devbox); eval only torch.
"""

import argparse
import io
import json
import math
import os
from collections import defaultdict

import torch
import torch.nn.functional as F


def build(config, out):
    import chess
    import chess.pgn
    import yaml

    from tasks import _lan_word, make_task

    task = make_task(dict(yaml.safe_load(open(config))["task"]))
    lan = task.lan()
    tokens = lambda board, mv: [task.ids[w] for w in lan._lan_move_to_tokens(_lan_word(board, mv))]
    puzzles = []
    for key, game, line, group in task._records()["test"]:
        context = lan.encode(game)[:-1]  # <bos> and the game, no <eos>
        board = chess.pgn.read_game(io.StringIO(game)).end().board()
        turns = []
        for j, uci in enumerate(line):
            mv = chess.Move.from_uci(uci)
            if j % 2 == 0:
                cands, solves = [], []
                for m in board.legal_moves:
                    cands.append(tokens(board, m))
                    board.push(m)
                    solves.append(m == mv or board.is_checkmate())
                    board.pop()
                turns.append({"context": list(context), "cands": cands, "solves": solves})
            context += tokens(board, mv)
            board.push(mv)
        puzzles.append({"key": key, "group": group, "turns": turns})
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(puzzles, open(out, "w"))
    print(f"{len(puzzles)} puzzles, {sum(len(p['turns']) for p in puzzles)} solver turns -> {out}")


@torch.no_grad()
def move_logprobs(model, context, cands, batch=256, device="cuda"):
    """log p(candidate's tokens | context) for each candidate (rows of context + candidate, one forward each)."""
    out = []
    for i in range(0, len(cands), batch):
        part = cands[i:i + batch]
        width = len(context) + max(map(len, part))
        x = torch.zeros(len(part), width, dtype=torch.long)
        for r, c in enumerate(part):
            x[r, :len(context) + len(c)] = torch.tensor(context + c)
        x = x.to(device)
        logp = F.log_softmax(model(input_ids=x).logits.float(), -1)
        for r, c in enumerate(part):
            pos = torch.arange(len(context) - 1, len(context) - 1 + len(c), device=x.device)
            out.append(logp[r, pos, torch.tensor(c, device=x.device)].sum().item())
    return out


def evaluate(model_dir, puzzles, out, ks=(1, 16)):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    rows = defaultdict(list)
    for p in json.load(open(puzzles)):
        greedy, logq = True, 0.0
        for t in p["turns"]:
            lp = move_logprobs(model, t["context"], t["cands"])
            greedy &= t["solves"][max(range(len(lp)), key=lp.__getitem__)]
            logq += math.log(max(sum(math.exp(v) for v, s in zip(lp, t["solves"]) if s), 1e-300))
        q = math.exp(logq)
        r = {"greedy": float(greedy), **{f"pass@{k}": 1 - (1 - q) ** k for k in ks}}
        rows[p["group"]].append(r)
        rows["B1-B5"].append(r)
    res = {"model": model_dir, "puzzles": puzzles,
           **{g: {m: round(100 * sum(r[m] for r in v) / len(v), 2) for m in v[0]} | {"n": len(v)} for g, v in sorted(rows.items())}}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "eval"])
    ap.add_argument("--config", help="build: the chess config whose benchmark to use")
    ap.add_argument("--model", help="eval: HF model directory")
    ap.add_argument("--puzzles", help="eval: puzzles.json (build)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    build(a.config, a.out) if a.cmd == "build" else evaluate(a.model, a.puzzles, a.out)
