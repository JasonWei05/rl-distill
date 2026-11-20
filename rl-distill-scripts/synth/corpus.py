"""A pretraining corpus as uint8 token arrays, built from a released tokenized dataset (configs/<name>.yaml, section
corpus: an HF dataset repo of .npy files of token ids, each a stream of whole games: <bos>, the moves, <eos>).

  val.npy          source files [0, val_files): the validation games, never trained on
  train-<k>.npy    part k: the next part_files source files (`files` of them in all), in order
  meta.json        the config and the token count of every array built

A build keeps the arrays already there, so it can be resumed, and extended later with more parts (--parts: build only
the first that many); a run reads the parts in order (pretrain.py), so more parts never change what the first ones give.

    python corpus.py --config configs/chess_pretrain.yaml --out /tmp/synth/data/chess_pretrain --cache /tmp/synth/hf --parts 4
"""

import argparse
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from data import load_config
from files import atomic, read_json, write_json


def games(tokens, bos):
    """The start and length (from its <bos> through its <eos>) of every game of a token array."""
    starts = np.flatnonzero(tokens == bos)
    return starts, np.diff(starts, append=len(tokens))


def packed(seqs, width, rows, pad):
    """Token sequences (each at most `width` long) packed whole into (rows, width) uint8 rows: first-fit decreasing (the
    longest first, each into the first row with room); a row's sequences sit back to back in the order given, <pad>
    after the last."""
    lens = np.array([len(s) for s in seqs])
    free, row = np.full(rows, width), np.empty(len(seqs), np.int64)
    for i in np.argsort(-lens, kind="stable"):
        row[i] = np.argmax(free >= lens[i])
        assert free[row[i]] >= lens[i], f"{len(seqs)} sequences of {lens.sum()} tokens do not fit {rows} rows of {width}"
        free[row[i]] -= lens[i]
    x, used = np.full((rows, width), pad, np.uint8), np.zeros(rows, np.int64)
    for seq, r in zip(seqs, row):
        x[r, used[r]:used[r] + len(seq)] = seq
        used[r] += len(seq)
    return x


def hf_source(spec, cache):
    """(the number of files, load(i): file i's token ids) of the HF dataset repo spec["repo"] at spec["revision"]: its .npy
    files in the order of the number their names end in, downloaded to cache when first read."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError
    kw = {"repo_id": spec["repo"], "repo_type": "dataset", "revision": spec["revision"]}
    names = sorted((f for f in HfApi().list_repo_files(**kw) if f.endswith(".npy")), key=lambda f: int(re.findall(r"\d+", f)[-1]))

    def load(i):
        for wait in (0, 60, 120, 240, 480):  # the hub allows 2,500 requests per 5 minutes: wait out a 429
            time.sleep(wait)
            try:
                return np.load(hf_hub_download(filename=names[i], local_dir=cache, **kw))
            except HfHubHTTPError as e:
                if e.response.status_code != 429:
                    raise
        raise RuntimeError(f"{names[i]}: still rate-limited")
    return len(names), load


def build(cfg, out, load, parts=None, workers=16):
    """Write the corpus of config cfg to out (its validation array and first `parts` training parts; default: all), source
    file i read by load(i)."""
    c = cfg["corpus"]
    n_parts = -(-c["files"] // c["part_files"])
    parts = min(parts or n_parts, n_parts)
    first = lambda k: c["val_files"] + min(k * c["part_files"], c["files"])  # the first source file of part k
    spans = {"val": (0, c["val_files"]), **{f"train-{k:04d}": (first(k), first(k + 1)) for k in range(parts)}}
    os.makedirs(out, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        for name, (lo, hi) in spans.items():
            path = os.path.join(out, f"{name}.npy")
            if os.path.exists(path):
                continue
            tokens = np.concatenate(list(pool.map(load, range(lo, hi))))
            assert tokens.max() < c["vocab"], f"{name}: token {tokens.max()} is outside the {c['vocab']}-word vocabulary"
            assert tokens[0] == c["bos"] and tokens[-1] == c["eos"], f"{name}: not a stream of whole games"

            def write(tmp):
                with open(tmp, "wb") as f:
                    np.save(f, tokens.astype(np.uint8))
            atomic(path, write)
            print(f"{name}: source files [{lo}, {hi}), {len(tokens):,} tokens", flush=True)
    count = lambda name: len(np.load(os.path.join(out, f"{name}.npy"), mmap_mode="r"))
    meta = {"config": cfg, "val": count("val"), "parts": [count(f"train-{k:04d}") for k in range(parts)]}
    write_json(os.path.join(out, "meta.json"), meta)
    return meta


class Corpus:
    """A built corpus: its config, the validation games and the training parts (memory-mapped uint8 token arrays)."""

    def __init__(self, path):
        self.meta = read_json(os.path.join(path, "meta.json"))
        self.cfg = self.meta["config"]
        array = lambda name: np.load(os.path.join(path, f"{name}.npy"), mmap_mode="r")
        self.val, self.parts = array("val"), [array(f"train-{k:04d}") for k in range(len(self.meta["parts"]))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True, help="where the source files are downloaded (local disk)")
    ap.add_argument("--parts", type=int, help="build only the first this many training parts")
    ap.add_argument("--workers", type=int, default=16, help="parallel downloads")
    a = ap.parse_args()
    cfg = load_config(a.config)
    n, load = hf_source(cfg["corpus"], a.cache)
    assert cfg["corpus"]["val_files"] + cfg["corpus"]["files"] <= n, f"the source has {n} files"
    meta = build(cfg, a.out, load, a.parts, a.workers)
    print(f"val {meta['val']:,} tokens; {len(meta['parts'])} training parts, {sum(meta['parts']):,} tokens")
