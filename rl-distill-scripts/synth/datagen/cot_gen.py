"""Search-trace CoT for chess SFT, sampled from one of our pretrained models (their sft/cot_generation model mode,
trajectory_sep format, without Stockfish: in the label-stripped format the SFT reads, Stockfish only set the hidden
labels and the rollout allocation).

Per puzzle (the game up to the solver's first move, and the solution line):
  candidates  8 distinct legal first moves sampled without replacement from the model's distribution over the legal
              moves (T 1; every legal move's tokens scored as pretrain_eval.py does, Gumbel top-8; fewer if fewer legal)
              (their sampler took the distinct moves among 16 samples and put a uniformly random legal move in place of
              every sample their parser could not read)
  rollouts    10 per candidate; each line's depth (plies, the candidate included) ~ Lognormal with mean 5, sigma 0.4,
              rounded, clipped to [1, 20]; the model continues after the candidate and the line ends at that depth, at
              the first token sequence that is not a legal move (any piece: their parser dropped every pawn move after
              the first, so their lines ended at the first pawn move), at game over or at <eos>; exact repeats dropped
  trace       <T> lines grouped by candidate (candidates and lines within one shuffled) joined by <sep> </T>, then the
              puzzle's answer: its solution line, every solver move with its <call_env> and the opponent's replies
              between them (--answers line, the default since 2026-12-18). That is the released trace's answer for a
              puzzle of up to 4 solver moves; the released answers of puzzles with 5 or 6 (751 of the 40k, 1 of the 937)
              stop after the 4th reply, so a model trained on them ends its response there and never solves one.
              --answers released: exactly as in the released trace of the same puzzle (the sets cot410 and cot410tpp).
              assemble --answers line also rewrites the answers of rows generated with the released ones (the samples,
              the thinking, are the same)
              assemble --rollouts K: the same traces with at most K of each candidate's lines (user 2026-12-19: does
              the thinking's length matter? 4 gives about half the full trace's thinking, 2 about a quarter; 65, 30
              and 15 lines a trace on the cot410tpp samples), the answer unchanged
              assemble --rollouts K --copies N: N traces a train puzzle from the one sample (user 2026-12-20: "double
              the amount of training at half size ... just reshuffle the cot traces ... simple data augmentation").
              Copy 0 is the --rollouts K trace; copy c takes each candidate's lines c*K ... (c+1)*K - 1, the ones the
              earlier copies left out, topped up to K (or to all the candidate has) with a random pick of its other
              lines, and draws a new order of the candidates and of each one's lines. Its index is <index>#<c>; the
              prompt and the answer are the puzzle's. On the cot320 samples at K 4 a candidate has 8.2 distinct
              lines, so 87% of copy 1's lines are not in copy 0. The val puzzles keep their one trace
              gen --candidates C: a search over C first moves instead of 8 (user 2026-12-20: "about a 1/8th where we
              only try 4 first moves and the quarter amount of lines for each move": --candidates 4, then assemble
              --rollouts 2). A stored trace does not say in which order its candidates were drawn, so the 4 a
              4-candidate search would have drawn cannot be cut from an 8-candidate sample: these are samples of their own
Two variants from the same samples:
  inj   (their --inject_answer) the solution's first move is always a candidate (it replaces a random one, with its own
        10 rollouts, when the model did not sample it) and the full solution line is one of its lines
  noinj the model's own candidates and rollouts only
Puzzles (select): 10k from each rating band B1 (<= 1200), B2 (<= 1600), B3 (<= 2000), B4 (> 2000; the pool ends at 2199)
of the SFT pool puzzles that have a released trace in the 178 training shards, plus the 937 held-out (val) puzzles.

    python datagen/cot_gen.py select --traces /tmp/jw_chess/traces/fixed_all --pool .../sft/sft_dataset.csv --out puzzles.json
    python datagen/cot_gen.py gen --puzzles puzzles.json --model <HF dir> --pylib <python-chess dir> --shard 0 --shards 16 --out DIR
    python datagen/cot_gen.py assemble --gen <dir of shard dirs> --out /tmp/jw_chess/traces/cot410   # -> cot410_{inj,noinj}
"""
# cot410 and cot410tpp were assembled with the released answers (before --answers): add --answers released to repeat them.

import argparse
import glob
import io
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter

SYNTH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANDS = ((1200, "B1"), (1600, "B2"), (2000, "B3"), (10 ** 9, "B4"))
N_CAND, N_ROLL, DEPTH_MEAN, DEPTH_SIGMA, DEPTH_MAX, MOVE_TOKENS = 8, 10, 5.0, 0.4, 20, 7
MOVE = re.compile(r"^([KQRBNP])([a-h][1-8])x?([a-h][1-8])(?:=([QRBN]))?[+#]?$")


def band(rating):
    return next(b for hi, b in BANDS if rating <= hi)


def solution(chess, lan_word, board, moves):
    """The LAN words of the solution line `moves` (UCI, the solver first) played from the board."""
    sol, b = [], board.copy()
    for u in moves:
        mv = chess.Move.from_uci(u)
        sol.append(lan_word(b, mv))
        b.push(mv)
    return sol


def line_answer(sol):
    """A trace's answer for a solution line (LAN words, the solver first): each solver move and its <call_env>, the
    opponent's replies between them, as the released traces write it (which stop after the 4th reply)."""
    assert len(sol) % 2 == 1, sol
    return " " + " ".join(w if j % 2 else w + " <call_env>" for j, w in enumerate(sol))


def select(a):
    import pandas as pd
    pool = pd.read_csv(a.pool)
    shards = sorted(n for n in os.listdir(a.traces) if n.endswith(".json"))
    assert len(shards) == 180, len(shards)
    held = set(shards[83:85])  # tasks.Chess: the last 2 of the first 85 in name order are the held-out (val) puzzles
    rows = {"train": [], "val": []}
    for n in shards:
        for x in json.load(open(os.path.join(a.traces, n)))["results"]:
            cot = x["cot_by_method"]["trajectory_sep"]["cot_format_no_labels"]
            r = pool.iloc[x["index"]]
            assert r.Moves.split() == x["moves_list"], x["index"]
            rows["val" if n in held else "train"].append({
                "index": x["index"], "pgn": x["pgn"], "moves_list": x["moves_list"], "answer": cot.split("</T>", 1)[1],
                "rating": int(r.Rating), "band": band(r.Rating)})
    rng = random.Random(a.seed)
    train = []
    for _, b in BANDS:
        rows_b = [r for r in rows["train"] if r["band"] == b]
        train += rng.sample(rows_b, a.per_band)
        print(b, len(rows_b), "->", a.per_band)
    out = [{**r, "split": "train"} for r in train] + [{**r, "split": "val"} for r in rows["val"]]
    rng.shuffle(out)  # shards (gen --shard k) get the same mix
    json.dump(out, open(a.out, "w"))
    print(len(out), "puzzles ->", a.out, Counter((r["split"], r["band"]) for r in out))


class Gen:
    def __init__(self, a):
        sys.path.insert(0, a.pylib)
        sys.path.insert(0, SYNTH)
        import chess
        import chess.pgn
        from tasks import Chess, _lan_word
        self.chess, self.lan_word = chess, _lan_word
        self.task = Chess(slot=832, bos=True)
        self.lan = self.task.lan()
        self.answers = a.answers
        self.cands = getattr(a, "candidates", None) or N_CAND
        self.rng = random.Random(f"{a.seed}-{a.shard}")  # a shard's own draws (candidates, depths, orders), as its sampler's

    def ids(self, word):
        return [self.task.ids[t] for t in self.lan._lan_move_to_tokens(word)]

    def parse(self, board, word):
        """The legal move a generated LAN word names (piece, squares, promotion; the check suffix is not checked)."""
        chess = self.chess
        w = word.rstrip("+#")
        if w in ("O-O", "O-O-O"):
            for mv in board.legal_moves:
                if board.is_castling(mv) and (mv.to_square % 8 == 6) == (w == "O-O"):
                    return mv
            return None
        m = MOVE.match(word)
        if not m:
            return None
        piece, frm, to, promo = m.groups()
        mv = chess.Move(chess.parse_square(frm), chess.parse_square(to),
                        chess.Piece.from_symbol(promo).piece_type if promo else None)
        p = board.piece_at(mv.from_square)
        if p is None or p.symbol().upper() != piece or not board.is_legal(mv):
            return None
        return mv

    def continuation(self, board, tokens, plies):
        """The LAN words of the first `plies` legal moves of generated tokens, and why the line ended."""
        words, b = [], board.copy()
        toks = tokens[:tokens.index(1)] if 1 in tokens else tokens  # <eos>
        for w in self.task.decode(toks).split():
            if len(words) == plies:
                return words, "depth"
            if b.is_game_over():
                return words, "game_over"
            mv = self.parse(b, w)
            if mv is None:
                return words, "illegal"
            words.append(self.lan_word(b, mv))
            b.push(mv)
        if len(words) == plies:
            return words, "depth"
        return words, "game_over" if b.is_game_over() else ("eos" if 1 in tokens else "truncated")

    def depth(self):
        mu = math.log(DEPTH_MEAN) - 0.5 * DEPTH_SIGMA ** 2
        return min(DEPTH_MAX, max(1, round(self.rng.lognormvariate(mu, DEPTH_SIGMA))))

    def run(self, puzzles, sample, score):
        """sample(list of (prompt ids, n, max_tokens)) -> per request, n token lists; score(context, candidate token
        lists) -> their log-probabilities."""
        chess = self.chess
        P = []
        for p in puzzles:
            board = self.chess.pgn.read_game(io.StringIO(p["pgn"])).end().board()
            ctx = self.lan.encode(p["pgn"].replace("\n", " ").strip())[:-1]  # <bos> and the game, no <eos>
            gt = chess.Move.from_uci(p["moves_list"][1])
            assert board.is_legal(gt), p["index"]
            P.append({"p": p, "board": board, "ctx": ctx, "gt": gt})
        # candidates: 8 (--candidates) legal moves without replacement from the model's distribution over the legal moves
        for q in P:
            legal = list(q["board"].legal_moves)
            lp = score(q["ctx"], [self.ids(self.lan_word(q["board"], mv)) for mv in legal])
            keys = [v - math.log(-math.log(self.rng.random() or 1e-300)) for v in lp]  # Gumbel top-k
            order = sorted(range(len(legal)), key=lambda i: -keys[i])[:self.cands]
            q["cands"] = [legal[i] for i in order]
            total = math.log(sum(math.exp(v) for v in lp))
            q["legal_mass"] = math.exp(total)
            q["cand_mass"] = sum(math.exp(lp[i] - total) for i in order)
        # rollouts: 10 per model candidate, and per solution first move if the model did not sample it
        reqs, slots = [], []
        for q in P:
            q["gt_found"] = q["gt"] in q["cands"]
            q["roll"] = {}
            for mv in q["cands"] + ([] if q["gt_found"] else [q["gt"]]):
                word = self.lan_word(q["board"], mv)
                after = q["board"].copy()
                after.push(mv)
                q["roll"][mv] = []
                for _ in range(N_ROLL):
                    d = self.depth()
                    if d == 1 or after.is_game_over():
                        q["roll"][mv].append(([word], "depth" if d == 1 else "game_over", d))
                        continue
                    prompt = q["ctx"] + self.ids(word)
                    reqs.append((prompt, 1, min(MOVE_TOKENS * (d - 1), 1024 - len(prompt))))
                    slots.append((q, mv, word, after, d))
        for (q, mv, word, after, d), out in zip(slots, sample(reqs)):
            words, why = self.continuation(after, out[0], d - 1)
            q["roll"][mv].append(([word] + words, why, d))
        return [self.finish(q) for q in P]

    def finish(self, q):
        p, board, gt = q["p"], q["board"], q["gt"]
        sol = solution(self.chess, self.lan_word, board, p["moves_list"][1:])
        answer = p["answer"] if self.answers == "released" else line_answer(sol)

        def trace(cands, extra):
            order = list(cands)
            self.rng.shuffle(order)
            lines = []
            for mv in order:
                own, seen = [], set()
                for words in [w for w, _, _ in q["roll"][mv]] + extra.get(mv, []):
                    if tuple(words) not in seen:
                        seen.add(tuple(words))
                        own.append(words)
                self.rng.shuffle(own)
                lines += own
            return "<T> " + " <sep> ".join(" ".join(w) for w in lines) + " </T>" + answer, lines

        noinj, l_no = trace(q["cands"], {})
        cands = list(q["cands"])  # never empty: the solution's first move is legal
        if not q["gt_found"]:
            cands[self.rng.randrange(len(cands))] = gt
        inj, l_in = trace(cands, {gt: [sol]})
        rolls = [r for v in q["roll"].values() for r in v]
        stats = {"cands": len(q["cands"]), "legal_mass": q["legal_mass"], "cand_mass": q["cand_mass"], "gt_found": q["gt_found"],
                 "lines_inj": len(l_in), "lines_noinj": len(l_no), "plies_noinj": [len(l) for l in l_no],
                 "stop": dict(Counter(why for _, why, _ in rolls)),
                 "short": sum(len(w) < d for w, _, d in rolls), "rollouts": len(rolls)}
        keep = ("index", "split", "band", "rating", "pgn", "moves_list")
        return {**{k: p[k] for k in keep}, "inj": inj, "noinj": noinj, "stats": stats}


def vllm_sampler(model, seed):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=model, dtype="bfloat16", skip_tokenizer_init=True, max_model_len=1024, seed=seed,
              gpu_memory_utilization=0.8, enable_prefix_caching=True,
              attention_config={"backend": "TRITON_ATTN"})  # the image's flash_attn.cute does not import (cutlass)

    def sample(reqs):
        prompts = [TokensPrompt(prompt_token_ids=list(r[0])) for r in reqs]
        params = [SamplingParams(n=n, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=m, detokenize=False,
                                 stop_token_ids=[1]) for _, n, m in reqs]
        outs = llm.generate(prompts, params, use_tqdm=False)
        return [[list(o.token_ids) for o in out.outputs] for out in outs]
    return sample


def hf_scorer(model, device):
    """pretrain_eval.move_logprobs on the model in bf16."""
    import torch
    from transformers import AutoModelForCausalLM
    from pretrain_eval import move_logprobs
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    return lambda ctx, cands: move_logprobs(m, ctx, cands, device=device)


def hf_sampler(model):
    """For a CPU smoke test: transformers sampling, one request at a time."""
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32).eval()

    def sample(reqs):
        res = []
        for ids, n, mx in reqs:
            x = torch.tensor([ids] * n)
            with torch.no_grad():
                y = m.generate(x, attention_mask=torch.ones_like(x), do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                               max_new_tokens=mx, eos_token_id=1, pad_token_id=1)
            res.append([r[len(ids):].tolist() for r in y])
        return res
    return sample


def gen(a):
    g = Gen(a)
    puzzles = json.load(open(a.puzzles))[a.shard::a.shards][:a.limit or None]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "gen.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["index"] for l in open(path)}
    puzzles = [p for p in puzzles if p["index"] not in done]
    sample = hf_sampler(a.model) if a.backend == "hf" else vllm_sampler(a.model, a.seed + a.shard)
    score = hf_scorer(a.model, "cpu" if a.backend == "hf" else "cuda")
    t0 = time.time()
    with open(path, "a") as f:
        for i in range(0, len(puzzles), a.chunk):
            for r in g.run(puzzles[i:i + a.chunk], sample, score):
                f.write(json.dumps(r) + "\n")
            f.flush()
            n = min(i + a.chunk, len(puzzles))
            print(f"GEN {n}/{len(puzzles)} puzzles, {time.time() - t0:.0f}s", flush=True)
    json.dump({"puzzles": len(done) + len(puzzles), "seconds": time.time() - t0}, open(os.path.join(a.out, "DONE"), "w"))


def shortened(trace, k, keep=None, copy=0, rng=None):
    """A trace with at most k of each candidate's lines. Its lines are grouped by candidate (their first move) and
    shuffled within one, so a candidate's first k are a uniform sample of its distinct lines, and the traces of two k
    are nested. `keep` (a line: the injected solution line) takes the place of its candidate's last kept line when it is
    not among them. copy c > 0 (another trace of the same sample): the candidate's lines c*k ... (c+1)*k - 1, topped up
    to k, or to all it has, with a pick by rng of its other lines; rng also draws the candidates' order and the order
    of each one's lines."""
    body, answer = trace.split(" </T>", 1)
    assert body.startswith("<T> ") and k >= 1 and (copy == 0 or rng is not None)
    groups = {}
    for line in body[4:].split(" <sep> "):
        groups.setdefault(line.split(" ", 1)[0], []).append(line)
    order = list(groups.values())
    if copy:
        rng.shuffle(order)
    out = []
    for own in order:
        head = own[copy * k:(copy + 1) * k]
        if copy:
            rest = [line for line in own if line not in head]
            head += rng.sample(rest, min(k - len(head), len(rest)))
            rng.shuffle(head)
        if keep in own and keep not in head:
            head[-1] = keep
        out += head
    return "<T> " + " <sep> ".join(out) + " </T>" + answer


def assemble(a):
    rows = [json.loads(l) for p in sorted(glob.glob(os.path.join(a.gen, "*", "gen.jsonl"))) for l in open(p)]
    assert len({r["index"] for r in rows}) == len(rows)
    rollouts, copies, more = getattr(a, "rollouts", 0), getattr(a, "copies", 1), []
    assert copies == 1 or rollouts, "--copies cuts each copy from a candidate's lines: give --rollouts"
    if a.answers == "line" or rollouts:
        sys.path.insert(0, a.pylib)
        sys.path.insert(0, SYNTH)
        import chess
        import chess.pgn
        from tasks import _lan_word
        changed = 0
        for r in rows:
            board = chess.pgn.read_game(io.StringIO(r["pgn"])).end().board()
            sol = solution(chess, _lan_word, board, r["moves_list"][1:])
            if a.answers == "line":  # the rows of a set generated with the released answers get the full lines' too
                answer = line_answer(sol)
                changed += r["noinj"].split("</T>", 1)[1] != answer
                for v in ("inj", "noinj"):
                    r[v] = r[v].split("</T>", 1)[0] + "</T>" + answer
            if rollouts:  # shorter thinking from the same samples: at most `rollouts` lines a candidate
                full, count = (r["inj"], r["noinj"]), lambda t: [len(line.split()) for line in t.split(" </T>", 1)[0][4:].split(" <sep> ")]
                stats = lambda inj, noinj: {**r["stats"], "lines_inj": len(count(inj)), "lines_noinj": len(count(noinj)),
                                            "plies_noinj": count(noinj), "rollouts_kept": rollouts}
                lines0 = set(shortened(full[1], rollouts).split(" </T>", 1)[0][4:].split(" <sep> "))
                for c in range(1, copies if r["split"] == "train" else 1):  # more traces of a train puzzle (--copies)
                    rng = random.Random(f"{a.seed}-{r['index']}-{c}")
                    inj, noinj = shortened(full[0], rollouts, " ".join(sol), c, rng), shortened(full[1], rollouts, None, c, rng)
                    new = sum(line not in lines0 for line in noinj.split(" </T>", 1)[0][4:].split(" <sep> "))
                    more.append({**r, "index": f"{r['index']}#{c}", "of": r["index"], "inj": inj, "noinj": noinj,
                                 "stats": {**stats(inj, noinj), "copy": c, "lines_not_in_copy0": new}})
                r["inj"], r["noinj"] = shortened(full[0], rollouts, " ".join(sol)), shortened(full[1], rollouts)
                r["stats"] = stats(r["inj"], r["noinj"])
        if a.answers == "line":
            print("answers: the full solution lines;", changed, "of", len(rows), "rows had another answer")
        if rollouts:
            print(f"thinking: at most {rollouts} lines a candidate; {sum(r['stats']['lines_noinj'] for r in rows) / len(rows):.1f} lines a trace (noinj)")
        if more:
            n = sum(r["stats"]["lines_noinj"] for r in more)
            print(f"copies: {len(more)} more traces of the train puzzles, {n / len(more):.1f} lines a trace, "
                  f"{100 * sum(r['stats']['lines_not_in_copy0'] for r in more) / n:.1f}% of their lines not in copy 0 (noinj)")
            rows += more
    for v in ("inj", "noinj"):
        d = f"{a.out}_{v}"
        os.makedirs(d, exist_ok=True)
        for split in ("train", "val"):
            part = sorted((r for r in rows if r["split"] == split), key=lambda r: (r.get("of", r["index"]), r["stats"].get("copy", 0)))  # a puzzle's copies follow it
            res = [{"index": r["index"], "pgn": r["pgn"], "moves_list": r["moves_list"],
                    "cot_by_method": {"trajectory_sep": {"cot_format_no_labels": r[v]}}} for r in part]
            json.dump({"results": res}, open(os.path.join(d, f"{split}-000.json"), "w"))
            print(d, split, len(res))
    json.dump([{k: r[k] for k in ("index", "split", "band", "rating", "stats")} for r in rows],
              open(f"{a.out}_stats.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "gen", "assemble"])
    ap.add_argument("--traces")
    ap.add_argument("--pool")
    ap.add_argument("--per-band", type=int, default=10000)
    ap.add_argument("--puzzles")
    ap.add_argument("--model")
    ap.add_argument("--pylib", default="/tmp/jw_chess/pylib")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=256, help="puzzles per sampling round")
    ap.add_argument("--gen")
    ap.add_argument("--answers", choices=["line", "released"], default="line",
                    help="gen, assemble: a trace's answer is the puzzle's full solution line (up to 6 solver moves), or "
                         "the released trace's (which stops after the 4th reply); assemble released: the rows' as generated")
    ap.add_argument("--rollouts", type=int, default=0,
                    help="assemble: keep at most this many lines of each candidate (default: all, up to 10): shorter "
                         "thinking from the same samples, nested for two values (shortened())")
    ap.add_argument("--copies", type=int, default=1,
                    help="assemble --rollouts K: this many traces a train puzzle, each cut from other lines of its "
                         "sample in a new order (default 1; index <index>#<c> from the second on)")
    ap.add_argument("--candidates", type=int, default=N_CAND,
                    help="gen: the first moves a search tries (default 8): that many sampled without replacement from the "
                         "model's distribution over the legal moves")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"select": select, "gen": gen, "assemble": assemble}[a.cmd](a)
