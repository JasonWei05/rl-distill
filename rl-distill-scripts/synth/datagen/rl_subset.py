"""A data-constrained copy of an RL data dir (rl_band_data.py's): --n of its rl split's puzzles, drawn at random
without replacement (numpy default_rng(--seed)), kept in the split's order; rlval, test and the config (renamed to the
new dir's name) are the source's, so the validation puzzles and the builds the bases were made against are unchanged.
meta.json's rl split records its source dir, the draw's seed and the rows drawn.

    python datagen/rl_subset.py --data /tmp/synth/data/chess_rl5_b1 --n 1024 --seed 0 --out /tmp/synth/data/chess_rl5k_b1

An --out that holds meta.json is left as it is: the script exits.
"""
import argparse
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from files import read_json, write_json


def draw(total, n, seed):
    """The rows drawn: n of range(total) without replacement, ascending."""
    return np.sort(np.random.default_rng(seed).choice(total, n, replace=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(os.path.join(a.out, "meta.json")):
        sys.exit(f"{a.out}/meta.json exists: a data dir is not rebuilt in place, give another --out")
    meta = read_json(os.path.join(a.data, "meta.json"))
    rl = np.load(os.path.join(a.data, "rl.npy"), mmap_mode="r")
    rows = draw(len(rl), a.n, a.seed)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "rl.npy"), np.ascontiguousarray(rl[rows]))
    for f in ("rlval.npy", "test.npy"):
        shutil.copy(os.path.join(a.data, f), os.path.join(a.out, f))
    name = os.path.basename(a.out.rstrip("/"))
    split = {"n": a.n, "band": meta["splits"]["rl"]["band"], "source": meta["config"]["name"], "of": len(rl), "seed": a.seed,
             "rows": rows.tolist()}
    write_json(os.path.join(a.out, "meta.json"), {**meta, "config": {**meta["config"], "name": name},
                                                  "splits": {**meta["splits"], "rl": split}})
    print(a.out, a.n, "of", len(rl))


if __name__ == "__main__":
    main()
