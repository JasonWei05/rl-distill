"""RL data dirs for one rating band of rl_bands.py's puzzles, usable with bases SFT'd on another config.

The dir's meta.json carries the base data dir's config (so fastrl's same_build check passes: task / max_response / data /
sft unchanged) with its rl section pointed at the band: split rl = the band's train puzzles, val_split rlval = its val
puzzles (all of them, stride 1, 16 samples each, every 10 steps; early stop after 15 validations in a row below the best, a tie resetting
the count). Rows are built with the base config's task exactly as data.py builds its rl split (Chess._puzzle on (ctx,
trigger move), the rest of the solution); test.npy (the benchmark) is copied from the base dir.

    python datagen/rl_band_data.py --base-data /tmp/synth/data/chess_cot410_noinj --bands /tmp/jw_chess/rl_bands --band B1 \
        --out /tmp/synth/data/chess_rlb_b1
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-data", required=True)
    ap.add_argument("--bands", required=True, help="rl_bands.py's output dir (train.csv, val.csv)")
    ap.add_argument("--band", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = read_json(os.path.join(a.base_data, "meta.json"))
    cfg = meta["config"]
    task, R = make_task(cfg["task"]), cfg["max_response"]
    os.makedirs(a.out, exist_ok=True)
    splits = {"test": meta["splits"]["test"]}
    shutil.copy(os.path.join(a.base_data, "test.npy"), os.path.join(a.out, "test.npy"))
    n = {}
    for split, csv in (("rl", "train.csv"), ("rlval", "val.csv")):
        df = pd.read_csv(os.path.join(a.bands, csv))
        df = df[df._bin == a.band]
        arr, infos = rows(task, df, split, R)
        assert arr.shape[1] == meta["width"], (arr.shape, meta["width"])
        np.save(os.path.join(a.out, f"{split}.npy"), arr)
        splits[split] = {"n": len(arr), "band": a.band, "source": os.path.join(a.bands, csv), "stats": summary(infos)}
        n[split] = len(arr)
    cfg = {**cfg, "name": os.path.basename(a.out.rstrip("/")), "rl": {
        **cfg["rl"], "split": "rl", "val_split": "rlval", "val_stride": 1, "val_prompts": n["rlval"], "val_n": 16,
        "test_freq": 10, "patience": 15, "tie_resets_patience": True, "restart_best_on_val_n_change": True}}
    # stop after 15 validations below the best; val_n 16 since 11-23 (4 before: runs resumed then restart their best)
    write_json(os.path.join(a.out, "meta.json"), {**meta, "config": cfg, "splits": splits, "base_data": a.base_data})
    print(a.out, n)


if __name__ == "__main__":
    main()
