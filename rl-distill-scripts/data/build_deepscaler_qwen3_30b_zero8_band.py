#!/usr/bin/env python3
"""Replace very_hard with a seeded sample of the entire original 0/8 pool.

No resample grade is read or used to select questions. Existing easy/medium/hard
files are copied byte-for-byte. Publishing is a separate, explicitly authorized
step after reviewing this local build.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from build_deepscaler_qwen3_30b_difficulty_dataset import (
    DEFAULT_QUESTIONS, DEFAULT_GRADES, QUESTIONS_SHA256, GRADES_SHA256,
    load_joined_source, to_verl_rows, sha256_file, uid_set_sha256, git_head,
)
from build_deepscaler_qwen3_30b_very_hard_band import select

DEFINITION = "0/8 in the original teacher run; entire zero-score pool, no resample filtering"
OLD_REVISION = "9bec69ca0c432e6286cafdf8b26b4c6aa737084e"


def build(args):
    assert sha256_file(args.questions) == QUESTIONS_SHA256
    assert sha256_file(args.grades) == GRADES_SHA256
    source = load_joined_source(args.questions, args.grades)
    zero = source.loc[source.current_rl_n_correct == 0].copy()
    assert len(zero) == 9182
    train, val = select(zero, 3300, 300, 42, 43)
    # Verify selection does not depend on source row ordering.
    train_again, val_again = select(zero.iloc[::-1], 3300, 300, 42, 43)
    assert train.uid.tolist() == train_again.uid.tolist()
    assert val.uid.tolist() == val_again.uid.tolist()
    frames = {split: to_verl_rows(frame, "very_hard", split, 42, 43,
              difficulty_definition=DEFINITION)
              for split, frame in (("train", train), ("validation", val))}
    assert len(train) == 3000 and len(val) == 300
    assert train.uid.is_unique and val.uid.is_unique
    assert not set(train.uid) & set(val.uid)
    all_existing = set()
    for band in ("easy", "medium", "hard"):
        for split in ("train", "validation"):
            old = pd.read_parquet(args.base_build_dir / band / f"{split}.parquet")
            all_existing.update(old.uid)
            assert list(old.columns) == list(frames[split].columns)
    assert not (set(train.uid) | set(val.uid)) & all_existing
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    for band in ("easy", "medium", "hard"):
        shutil.copytree(args.base_build_dir / band, out / band)
    (out / "very_hard").mkdir()
    manifest = json.loads(args.parent_manifest.read_text())
    files = {}
    for split, frame in frames.items():
        for row in frame.itertuples(index=False):
            info = row.extra_info
            assert info["teacher_n_correct"] == 0
            assert len(info["teacher_current_rl_accs"]) == 8
            assert not any(info["teacher_current_rl_accs"])
            assert info["difficulty_definition"] == DEFINITION
            assert not any(k.startswith("resample") for k in info)
        path = out / "very_hard" / f"{split}.parquet"
        frame.to_parquet(path, index=False)
        read = pd.read_parquet(path)
        assert read.uid.tolist() == frame.uid.tolist()
        assert all(a == b for a, b in zip(read.reward_model, frame.reward_model))
        files[split] = dict(path=f"very_hard/{split}.parquet", rows=len(frame),
                           sha256=sha256_file(path), uid_set_sha256=uid_set_sha256(frame.uid),
                           teacher_n_correct_counts={"0": len(frame)})
    for band in ("easy", "medium", "hard"):
        for split in ("train", "validation"):
            assert sha256_file(out / band / f"{split}.parquet") == manifest["files"][band][split]["sha256"]
    normalized = lambda s: re.sub(r"\s+", "", str(s)).lower()
    overlap = len(set(train.problem.map(normalized)) & set(val.problem.map(normalized)))
    manifest["files"]["very_hard"] = files
    manifest["sampling"]["bands"]["very_hard"] = dict(
        definition=DEFINITION, original_n_correct=0, available=9182,
        zero_of_8_questions=9182, resample_filter=False)
    manifest["very_hard"] = dict(
        updated_utc=datetime.now(timezone.utc).isoformat(), version="all-zero8-v2",
        definition=DEFINITION, supersedes_revision=OLD_REVISION,
        selection_seed=42, validation_seed=43, resample_used_for_selection=False,
        builder=dict(path="rl-distill-scripts/data/build_deepscaler_qwen3_30b_zero8_band.py",
                     sha256=sha256_file(Path(__file__)), rl_distill_git_head=git_head()),
        validation=dict(exact_split_counts=True, all_original_flags_false=True,
                        no_train_validation_uid_overlap=True, no_other_band_uid_overlap=True,
                        easy_medium_hard_byte_identical=True, input_order_independent=True,
                        whitespace_normalized_train_validation_problem_overlap=overlap))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    text = args.parent_readme.read_text()
    text = text.replace("This dataset contains 13,200 unique, deduplicated DeepScaleR math questions for",
                        "This dataset contains 13,200 DeepScaleR math question records with unique UIDs for")
    text = re.sub(r"\| `very_hard` \| 0/8, then .*?\n",
                  "| `very_hard` | 0/8, no resample filter | 9,182 | 3,000 | 300 | 3,300 |\n", text)
    start = text.index("The `easy`/`medium`/`hard` bands exclude")
    end = text.index("### Exact score composition", start)
    text = text[:start] + ("The `easy`/`medium`/`hard` bands exclude the 0/8 bucket; hard means exactly 1/8.\n"
        "As of 2026-11-04, `very_hard` samples the entire original 0/8 bucket, without\n"
        "conditioning on the subsequent resample. The three other configurations are unchanged.\n\n") + text[end:]
    text = re.sub(r"\| `very_hard` \| `train` \|.*", "| `very_hard` | `train` | 0/8: 3,000 |", text)
    text = re.sub(r"\| `very_hard` \| `validation` \|.*", "| `very_hard` | `validation` | 0/8: 300 |", text)
    text = text.replace("4. Form disjoint score bands: hard = 1/8, medium = 2–3/8, easy = 4–8/8.",
        "4. Form disjoint score bands: very_hard = 0/8, hard = 1/8, medium = 2–3/8, easy = 4–8/8.")
    start, end = text.index("## Very-hard configuration"), text.index("## Teacher generation protocol")
    section = """## Very-hard configuration (revised 2026-11-04)

The current `very_hard` pool is **all 9,182 questions scored 0/8** by the original
Qwen3-30B-A3B-Base teacher. No correctness result from the later 16-sample
resampling pass is used for eligibility, selection, or train/validation assignment.

1. Take the complete original 0/8 pool.
2. Draw 3,300 questions without replacement using stable SHA-256 ranks with
   selection seed 42 and band name `very_hard`.
3. Independently rank the selected UIDs with validation seed 43. Assign 300 to
   validation and the other 3,000 to training.

This is the same reproducible pseudorandom selection procedure used for the
other bands. Every row retains its original eight false correctness flags and
teacher/prompt/grader provenance. Resample metadata is omitted from these rows.
The split is disjoint by UID. Source deduplication is imperfect: near-duplicate
wordings can survive, so UID disjointness is not a claim of semantic disjointness.

The old definition, 0/8 followed by at least one success in 16 new samples,
remains reproducible at revision `9bec69ca0c432e6286cafdf8b26b4c6aa737084e`.
It selected from 3,634 recovered questions and excluded 5,548 still at 0/16.
That filter is removed in this revision. Historical very-hard training/evaluation
scores use the old split and must be labeled separately from new-split results.
Observing 0/8 does not establish an underlying solve probability of zero.

Builder: `rl-distill-scripts/data/build_deepscaler_qwen3_30b_zero8_band.py`.
Exact source hashes, output hashes, seeds and checks are in `manifest.json`.

"""
    text = text[:start] + section + text[end:]
    text = text.replace("6,440 (hard) and 3,634 (very_hard)", "6,440 (hard) and 9,182 (very_hard)")
    (out / "README.md").write_text(text)
    print(json.dumps(dict(output_dir=str(out), candidate_questions=9182, files=files,
                         normalized_problem_overlap=overlap), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--grades", type=Path, default=DEFAULT_GRADES)
    parser.add_argument("--base-build-dir", type=Path, required=True)
    parser.add_argument("--parent-readme", type=Path, required=True)
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    build(parser.parse_args())
