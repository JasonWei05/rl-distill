"""datagen/row_check.py --corpus <dir or s3:// prefix> --steps <step tokens>:<rows>:<tokens> ... [--workers 16]

Do the rows of a step hold its games? pretrain.Games gives a step the games that begin in its step_tokens of the corpus
order (a part's games in the permutation of the data seed) and packs them whole into `batch` rows of `context` tokens
(corpus.packed: first-fit decreasing); a step that does not fit ends the run there. For each --steps spec this counts,
over the run's first <tokens> // <step tokens> steps, the rows every step needs, and prints the most and how many steps
need more than <rows>. It reads the parts one by one (from S3: into memory, never to disk), a part's whole steps in a
worker, the steps that straddle two parts in this process.

    python datagen/row_check.py --corpus <the study's S3 root>/data/chess_l22s --steps 128000:128:28.77e9 256000:256:28.77e9
"""
import argparse
import collections
import io
import json
import multiprocessing
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from corpus import games  # noqa: E402


def rows_needed(lens, width):
    """The rows corpus.packed needs for sequences of these lengths: first-fit decreasing into rows of `width`."""
    lens = -np.sort(-np.asarray(lens))
    free = np.full(max(1, -(-int(lens.sum()) // width) * 2 + 2), width)  # first-fit decreasing takes under twice the fewest rows
    for n in lens:
        free[np.argmax(free >= n)] -= n
    return int((free < width).sum())


def read(corpus, name):
    path = f"{corpus.rstrip('/')}/{name}"
    if path.startswith("s3://"):
        return json.loads if name.endswith(".json") else np.load, io.BytesIO(subprocess.run(["aws", "s3", "cp", path, "-"], check=True, capture_output=True).stdout)
    return json.load if name.endswith(".json") else np.load, open(path, "rb")


def load(corpus, name):
    f, src = read(corpus, name)
    return f(src.read().decode()) if f is json.loads else f(src)


def part(args):
    """Part k: per spec, {rows needed: steps} of its whole steps and the game lengths of its first and last step."""
    corpus, k, base, cfg, specs = args
    starts, lens = games(load(corpus, f"train-{k:04d}.npy"), cfg["corpus"]["bos"])
    lens = lens[np.random.default_rng([cfg["pretrain"]["data_seed"], k]).permutation(len(starts))]
    at, context = base + np.cumsum(lens) - lens, cfg["pretrain"]["context"]
    lens, end, out = np.minimum(lens, context), base + lens.sum(), []
    for step_tokens, rows, tokens in specs:
        step = at // step_tokens
        keep = step < tokens // step_tokens  # the run's steps
        step, mine = step[keep], lens[keep]
        need, edge = collections.Counter(), {}
        if len(step):
            cuts = np.flatnonzero(np.diff(step)) + 1
            for s, ls in zip(step[np.r_[0, cuts]], np.split(mine, cuts)):
                if s * step_tokens >= base and (s + 1) * step_tokens <= end:  # the step's games are all of this part
                    need[rows_needed(ls, context)] += 1
                else:
                    edge[int(s)] = ls
        out.append((need, edge))
    return k, out


def check(corpus, specs, workers=16, parts=None):
    """Per spec (step tokens, rows, tokens): {rows needed: steps} over the run's steps."""
    meta = load(corpus, "meta.json")
    cfg, sizes = meta["config"], meta["parts"]
    for step_tokens, rows, tokens in specs:
        assert tokens // step_tokens * step_tokens <= sum(sizes), f"{tokens:g} tokens: the corpus holds {sum(sizes):,}"
    bases = np.r_[0, np.cumsum(sizes)]
    last = max(int(np.searchsorted(bases, tokens // step_tokens * step_tokens, side="left")) for step_tokens, rows, tokens in specs)
    jobs = [(corpus, k, int(bases[k]), cfg, specs) for k in (parts if parts is not None else range(min(last, len(sizes))))]
    need, edges = [collections.Counter() for _ in specs], [collections.defaultdict(list) for _ in specs]
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for k, out in sorted(pool.imap_unordered(part, jobs)):
            for i, (n, edge) in enumerate(out):
                need[i].update(n)
                for s, ls in edge.items():
                    edges[i][s].append(ls)
    for i, edge in enumerate(edges):
        for s, ls in edge.items():
            need[i][rows_needed(np.concatenate(ls), cfg["pretrain"]["context"])] += 1
    return need


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--steps", nargs="+", required=True, help="<step tokens>:<rows>:<tokens> of a run")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    specs = [(int(float(s)), int(r), int(float(t))) for s, r, t in (x.split(":") for x in a.steps)]
    for (step_tokens, rows, tokens), need in zip(specs, check(a.corpus, specs, a.workers)):
        over = sum(n for r, n in need.items() if r > rows)
        print(f"step {step_tokens:,} tokens, {rows} rows, {tokens:g} tokens: {sum(need.values()):,} steps, at most {max(need)} rows "
              f"({need[max(need)]:,} steps), {over:,} steps need more than {rows}: {'FAILS' if over else 'fits'}", flush=True)
