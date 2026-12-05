#!/usr/bin/env python3
"""Materialize the pinned Gemma 4 26B-A4B 4-shot v2 bands (build_deepscaler_gemma4_26b_difficulty_v2.py) for RL: the Qwen
instruction appended to each problem (same as the Qwen v2 prep) and the 300-question validation set repeated N times (default 16)."""
import argparse
import fcntl
import json
import os
import subprocess
from pathlib import Path

import pandas as pd

from prepare_deepscaler_qwen3_30b_difficulty_rl_data import sha256_file, validate, with_instruction

S3_ROOT = "s3://scale-ml/genai/rl-distill/data/deepscaler_gemma4_26b_4shotq_bands_v2_20261205"
MANIFEST_SHA256 = "36ceac734813a0c0f8d69c6781a072767d95b4329427be590c4a215a82c7097c"
BANDS = ("easy", "medium", "hard", "extreme")


def fetch(key: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["aws", "s3", "cp", "--only-show-errors", f"{S3_ROOT}/{key}", str(dest)], check=True)
    return dest


def prepare_band(data_dir: Path, band: str, validation_repeats: int = 16):
    cache = data_dir / "gemma4_26b_bands_v2_src"
    manifest_path = fetch("manifest.json", cache / "manifest.json")
    if sha256_file(manifest_path) != MANIFEST_SHA256:
        raise ValueError("Pinned Gemma v2 manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text())
    frames = {}
    for split, count in (("train", 3000), ("validation", 300)):
        info = manifest["files"][band][split]
        source = fetch(info["path"], cache / info["path"])
        if info["rows"] != count or sha256_file(source) != info["sha256"]:
            raise ValueError(f"Pinned Gemma v2 {band}/{split} hash or count mismatch")
        frames[split] = with_instruction(pd.read_parquet(source))
        validate(frames[split], band=band, split=split, rows=count, per_uid=1)
    if set(frames["train"].uid) & set(frames["validation"].uid):
        raise ValueError("Train/validation UID overlap")
    frames["validation"] = frames["validation"].loc[frames["validation"].index.repeat(validation_repeats)].reset_index(drop=True)
    validate(frames["validation"], band=band, split="validation", rows=300, per_uid=validation_repeats)
    paths = []
    for split, suffix in (("train", "train"), ("validation", f"val300_x{validation_repeats}")):
        path = data_dir / f"deepscaler_gemma4_26b_v2_{band}_{suffix}.parquet"
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        frames[split].to_parquet(temporary, index=False)
        temporary.replace(path)
        paths.append(str(path))
    print(f"DATASET_PROVENANCE version=gemma4-26b-4shotq-v2 band={band} s3={S3_ROOT} manifest_sha256={MANIFEST_SHA256}", flush=True)
    print(f"DATASET_READY band={band} train={paths[0]} validation={paths[1]}", flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--band", action="append", choices=BANDS, dest="bands")
    parser.add_argument("--validation-repeats", type=int, default=16)
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    with (args.data_dir / ".gemma4-v2-data.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for band in args.bands or BANDS[:3]:
            prepare_band(args.data_dir, band, args.validation_repeats)


if __name__ == "__main__":
    main()
