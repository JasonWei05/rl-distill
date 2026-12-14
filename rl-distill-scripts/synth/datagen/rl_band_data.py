"""RL data dirs for one rating band of rl_bands.py's (or rl_bands_eq.py's) puzzles, usable with bases SFT'd on another
config.

The dir's meta.json carries the base data dir's config (so fastrl's same_build check passes: task / max_response / data /
sft unchanged) with its rl section pointed at the band (band_config): split rl = the band's train puzzles, val_split
rlval = its val puzzles. Rows are built with the base config's task exactly as data.py builds its rl split
(Chess._puzzle on (ctx, trigger move), the rest of the solution); test.npy (the benchmark) is copied from the base dir.

    python datagen/rl_band_data.py --base-data /tmp/synth/data/chess_cot410_noinj --bands /tmp/jw_chess/rl_bands --band B1 \
        --out /tmp/synth/data/chess_rlb_b1
    python datagen/rl_band_data.py --base-data /tmp/synth/data/chess_cot410tpp_noinj --bands /tmp/jw_chess_1m/B1 --band B1 \
        --out /tmp/synth/data/chess_rlm_b1   # rl_bands_1m.py's 2^20 train / 300 val puzzles of a band

An --out that holds meta.json is left as it is: the script exits.
"""
import argparse
import multiprocessing
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

from data import summary
from files import read_json, write_json
from tasks import make_task


def rows(task, df, split, R):
    out, infos = [], []
    for r in df.itertuples():
        key, prompt, response, info = task._puzzle(f"{split}:{r.PuzzleId}".encode(), r.PuzzleId,
                                                   (r.ctx, r.Moves.split()[0]), r.Moves.split()[1:], None)
        assert len(response) <= R
        out.append(np.frombuffer(bytes(prompt + response) + bytes(R - len(response)), dtype=np.uint8))
        infos.append({**info, "response_len": len(response)})
    return np.stack(out), infos


def rows_in_parallel(task, df, split, R, workers, chunk=2000):
    """rows() over `workers` processes, the rows in df's order (a 2^20-puzzle band takes hours in one process)."""
    parts = [(task, df.iloc[i:i + chunk], split, R) for i in range(0, len(df), chunk)]
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        done = pool.starmap(rows, parts)
    return np.concatenate([arr for arr, _ in done]), [info for _, infos in done for info in infos]


def band_config(cfg, name, n_val):
    """The base config cfg renamed, its rl section on the band's splits: validation on all n_val val puzzles (stride 1),
    16 samples each, every 10 steps; early stop after 15 validations in a row below the best, a tie resetting the count;
    a run resumed from a checkpoint validated with another val_n starts its best over."""
    return {**cfg, "name": name, "rl": {
        **cfg["rl"], "split": "rl", "val_split": "rlval", "val_stride": 1, "val_prompts": n_val, "val_n": 16,
        "test_freq": 10, "patience": 15, "tie_resets_patience": True, "restart_best_on_val_n_change": True}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-data", required=True)
    ap.add_argument("--bands", required=True, help="rl_bands.py's or rl_bands_eq.py's output dir (train.csv, val.csv), or a band's "
                    "dir of rl_bands_1m.py (train.parquet, val.parquet)")
    ap.add_argument("--band", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1, help="processes building the rows")
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "meta.json")):
        sys.exit(f"{a.out}/meta.json exists: a data dir is not rebuilt in place, give another --out")
    meta = read_json(os.path.join(a.base_data, "meta.json"))
    cfg = meta["config"]
    task, R = make_task(cfg["task"]), cfg["max_response"]
    os.makedirs(a.out, exist_ok=True)
    splits = {"test": meta["splits"]["test"]}
    shutil.copy(os.path.join(a.base_data, "test.npy"), os.path.join(a.out, "test.npy"))
    n = {}
    for split, name in (("rl", "train"), ("rlval", "val")):
        path = os.path.join(a.bands, name)
        path += ".parquet" if os.path.exists(path + ".parquet") else ".csv"  # rl_bands_1m.py's <band>/ dir: parquet, a band column
        df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
        df = df[(df._bin if "_bin" in df else df.band) == a.band]
        arr, infos = rows(task, df, split, R) if a.workers == 1 else rows_in_parallel(task, df, split, R, a.workers)
        assert arr.shape[1] == meta["width"], (arr.shape, meta["width"])
        np.save(os.path.join(a.out, f"{split}.npy"), arr)
        splits[split] = {"n": len(arr), "band": a.band, "source": path, "stats": summary(infos)}
        n[split] = len(arr)
    cfg = band_config(cfg, os.path.basename(a.out.rstrip("/")), n["rlval"])
    write_json(os.path.join(a.out, "meta.json"), {**meta, "config": cfg, "splits": splits, "base_data": a.base_data})
    print(a.out, n)


if __name__ == "__main__":
    main()
