#!/usr/bin/env python3
"""Materialize pinned v2 prompts and the 300-question validation set repeated N times (default 16)."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import pandas as pd

from prepare_deepscaler_qwen3_30b_difficulty_rl_data import sha256_file, validate, with_instruction

REPO_ID = "JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2"
REVISION = "7ee29444b01c700dc6e846abc74fe1561b6b8dba"   # 5-band layout 2026-11-27: easy 4-8/8, medium 2-3/8, hard 1/8, extreme 0/8, veryhard 0/8 then >=1/16 (hardest 3,300)
MANIFEST_SHA256 = "97a3da888c78d632b01b4d802851522e41c833e07e7db25cd3e96fbf2325ac06"
BANDS = ("easy", "medium", "hard", "extreme", "veryhard")


def prepare_band(data_dir, band, validation_repeats=16):
    from huggingface_hub import hf_hub_download

    manifest_path = Path(hf_hub_download(REPO_ID, "manifest.json", repo_type="dataset", revision=REVISION))
    if sha256_file(manifest_path) != MANIFEST_SHA256:
        raise ValueError("Pinned v2 manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text())
    if manifest["repo_id"] != REPO_ID or manifest["dataset_version"] != "v2":
        raise ValueError("Unexpected dataset identity")
    frames = {}
    for split, count in (("train", 3000), ("validation", 300)):
        info = manifest["files"][band][split]
        source = Path(hf_hub_download(REPO_ID, info["path"], repo_type="dataset", revision=REVISION))
        if info["rows"] != count or sha256_file(source) != info["sha256"]:
            raise ValueError(f"Pinned v2 {band}/{split} hash or count mismatch")
        frames[split] = with_instruction(pd.read_parquet(source))
        validate(frames[split], band=band, split=split, rows=count, per_uid=1)
    if set(frames["train"].uid) & set(frames["validation"].uid):
        raise ValueError("Train/validation UID overlap")
    frames["validation"] = frames["validation"].loc[frames["validation"].index.repeat(validation_repeats)].reset_index(drop=True)
    validate(frames["validation"], band=band, split="validation", rows=300, per_uid=validation_repeats)
    paths = []
    for split, suffix in (("train", "train"), ("validation", f"val300_x{validation_repeats}")):
        path = data_dir / f"deepscaler_qwen3_30b_v2_{band}_{suffix}.parquet"
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        frames[split].to_parquet(temporary, index=False)
        temporary.replace(path)
        paths.append(str(path))
    print(f"DATASET_PROVENANCE version=v2 band={band} revision={REVISION} "
          f"manifest_sha256={MANIFEST_SHA256}", flush=True)
    print(f"DATASET_READY band={band} train={paths[0]} validation={paths[1]}", flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--band", action="append", choices=BANDS, dest="bands")
    parser.add_argument("--validation-repeats", type=int, default=16)
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    with (args.data_dir / ".qwen3-v2-data.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for band in args.bands or BANDS[:3]:
            prepare_band(args.data_dir, band, args.validation_repeats)


if __name__ == "__main__":
    main()
