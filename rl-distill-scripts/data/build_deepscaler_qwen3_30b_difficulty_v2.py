#!/usr/bin/env python3
"""Build v2 difficulty bands from the original eight-response teacher grades."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

import pandas as pd

import build_deepscaler_qwen3_30b_difficulty_dataset as base

# User 2026-11-19/20: four bands easy 4-8/8, medium 2-3/8, hard 1/8, extreme 0/8 (whole 0/8 pool).
BANDS = {"easy": (4, 8), "medium": (2, 3), "hard": (1, 1), "extreme": (0, 0)}
EXPECTED_POOLS = {"easy": 13859, "medium": 9315, "hard": 6440, "extreme": 9176}   # extreme: 9,182 at 0/8 minus 6 with an empty gold answer
# Hash-rank key per band. medium / hard keep the exact questions of the first v2 release's `hard` (2-3/8) and `very_hard` (1/8)
# configurations (revision c958fae5), so results on those splits carry over; easy and extreme are keyed by their own names.
RANK_KEY = {"easy": "easy", "medium": "hard", "hard": "very_hard", "extreme": "extreme"}
REPO_ID = base.DEFAULT_REPO_ID + "-v2"
OUTPUT_DIR = Path(
    "/mnt/efs/jasonwei/verl/data/"
    "deepscaler_easy_medium_hard_qwen3_30b_a3b_base_10k_v2_4band_20261120"
)


def definition(band):
    low, high = BANDS[band]
    return f"{low}/8" if low == high else f"{low}/8-{high}/8"


def render_readme(manifest):
    configs = "\n".join(
        f"- config_name: {band}\n  data_files:\n"
        f"  - split: train\n    path: {band}/train.parquet\n"
        f"  - split: validation\n    path: {band}/validation.parquet"
        for band in BANDS
    )
    rows = "\n".join(
        f"| `{band}` | {definition(band)} | {EXPECTED_POOLS[band]:,} | 3,000 | 300 |"
        for band in BANDS
    )
    scores = "\n".join(
        f"| `{band}` | `{split}` | "
        + ", ".join(f"{k}/8: {v:,}" for k, v in meta["teacher_n_correct_counts"].items())
        + " |"
        for band, splits in manifest["files"].items() for split, meta in splits.items()
    )
    return f"""---
pretty_name: DeepScaleR Difficulty v2 — Qwen3-30B-A3B-Base
license: mit
language:
- en
task_categories:
- text-generation
tags:
- reinforcement-learning
- mathematics
- qwen3
- verl
size_categories:
- 10K<n<100K
configs:
{configs}
---

# DeepScaleR Difficulty v2 — Qwen3-30B-A3B-Base

**13,200 question records: 12,000 train and 1,200 validation**, across four
difficulty configurations. Each contains 3,000 training and 300 validation
questions with disjoint UIDs. The inherited `10k` repository name is approximate.

Difficulty uses the **original eight responses per question** from pretrained
`{base.TEACHER_MODEL}`, under the same RL grader and sampling protocol as v1.
This version changes the band boundaries while retaining the source data,
teacher scores, schema, split sizes and deterministic sampling procedure.
No additional responses, resample filters, or RL-trained teacher are used.

| Configuration | Teacher correct / 8 | Eligible pool | Train | Validation |
|---|---:|---:|---:|---:|
{rows}

**Band layout changed on 2026-11-20** (previous layout: revision `c958fae5`, easy 6–8/8, medium 4–5/8,
hard 2–3/8, very hard 1/8). The current `medium` and `hard` configurations contain exactly the same
questions as that revision's `hard` and `very_hard` (only the `difficulty_band` label differs), because
their hash ranks keep the old band strings (`hard`, `very_hard`). `easy` (4–8/8) is newly sampled.
`extreme` samples from the entire original 0/8 pool (9,182 questions, minus 6 with an empty gold answer
= 9,176), with no resample filter: it can include questions that are unsolvable or mislabeled under
this grader. Scores define eligibility;
sampling is uniform over question UIDs within a band, with no quota per score.

## Construction and reproducibility

1. Start from `{base.UPSTREAM_DATASET}` (40,315 original records, MIT license).
2. Use the existing dedup-v2 source of 38,796 UIDs, with normalized text/LaTeX
   deduplication and conflicting-answer filtering. Its SHA-256 is
   `{base.QUESTIONS_SHA256}`.
3. Join the original current-RL-grade artifact by UID. Its SHA-256 is
   `{base.GRADES_SHA256}`. Check all eight correctness flags, counts and rates.
4. Form the four disjoint score bands listed above.
5. Rank each eligible UID by `SHA256("selection\\0" + "42\\0<key>\\0<uid>")`, where `<key>` is
   `easy`, `hard`, `very_hard` and `extreme` for easy, medium, hard and extreme respectively,
   and select the lowest 3,300 ranks without replacement.
6. Independently rank the selected UIDs by
   `SHA256("validation\\0" + "43\\0<key>\\0<uid>")`. Assign the lowest 300 to
   validation and the remaining 3,000 to training. `\\0` denotes a NUL byte.

Selection seed is **42** and validation seed is **43**, as in v1. Configuration
names are `easy`, `medium`, `hard`, and `extreme`. Stable hash ranking makes selection
independent of input row order and random-number-generator library versions.
The builder verifies the same selection from reversed input order.

`manifest.json` records source and output hashes, UID-set hashes, exact score
counts, provenance, sampling settings and validation checks. Copies of the
builder and shared helper are included under `reproduction/`.

```python
from datasets import load_dataset
dataset = load_dataset("{manifest['repo_id']}", "hard")
train, validation = dataset["train"], dataset["validation"]
```

```bash
.venv/bin/python rl-distill-scripts/data/build_deepscaler_qwen3_30b_difficulty_v2.py
```

Provide `--questions`, `--grades`, and `--output-dir` for alternative local paths.
The input files must match the audited hashes above. `--upload` publishes the
built files to the separate v2 repository.

## Exact score composition

| Configuration | Split | Question counts by teacher score |
|---|---|---|
{scores}

## Teacher generation and grading

- Model: `{base.TEACHER_MODEL}`, revision `{base.TEACHER_REVISION}`.
- Eight responses per question; temperature 1, top-p 1, top-k -1.
- 8,192 maximum response tokens, 4,096 maximum prompt tokens, 12,288 context.
- Zero-shot native ChatML template `{base.PROMPT_TEMPLATE}`, SHA-256
  `{base.PROMPT_TEMPLATE_SHA256}`.
- The teacher sees the problem followed by
  `{base.PROMPT_INSTRUCTION}`, then an opened assistant turn.
- Stop token IDs: 151645, 151643, 151644; also plain-text turn starts
  `\\nHuman:` and `\\nuser\\n`.
- vLLM 0.15.1, tensor parallel 2 × data parallel 2.
- Source sampling run: `{base.TEACHER_RUN_S3}`.
- Grading extracts the last well-formed `\\boxed{{...}}` or `\\fbox{{...}}` answer.
  It accepts equivalence under math_verify OR the bounded Miles SymPy fallback,
  with timeouts of 30 seconds and 5 seconds respectively. Grader code hashes
  are recorded in the manifest.

This is the original **current RL grader** artifact; the earlier lenient and
exactly-one-box graders are not used. The full original pool has mean accuracy
33.9133% and pass@8 76.3326%.

## Schema and use in training

Each row has `uid`, `data_source` (`math`), a single user message in `prompt`,
`reward_model` (rule style and gold answer), and `extra_info`. Provenance includes
the v2 band definition, all eight original correctness flags, pass count/rate,
teacher and prompt details, grader, seeds, and selection/validation ranks.

Published prompts contain the **plain problem**. Append
`extra_info.teacher_prompt_instruction` once at tokenization time and apply the
native chat template to reproduce the teacher prompt. The Hub validation split
contains 300 unique question records; repeated evaluation samples are generated
by the evaluation pipeline, not duplicated in this dataset.

## Version changes and limitations

The original repository remains at
[{base.DEFAULT_REPO_ID}](https://huggingface.co/datasets/{base.DEFAULT_REPO_ID}).
Its current bands are easy 4–8/8, medium 2–3/8, hard 1/8, and very hard 0/8.
This v2 now uses easy 4–8/8, medium 2–3/8, hard 1/8, and extreme 0/8 (the v1 boundaries, with v2
sampling and the extreme band drawn from the whole 0/8 pool).
The earlier `all-zero8-v2` revision label in v1 referred only to removal of a
very-hard resample filter; it is different from this four-band v2 dataset.

Splits are sampled again using the same band-keyed hash method. Question UIDs
may overlap v1, including v1 training versus v2 validation. Existing v1 scores
therefore do not measure performance on these new validation splits; label
results with their dataset repository and revision.

UIDs are disjoint across all v2 splits and bands. Inherited source deduplication
is imperfect, so this does not guarantee semantic disjointness. The manifest
reports remaining whitespace-normalized problem overlap across train/validation;
no extra deduplication filter changes the requested sampling procedure.
Difficulty is empirical solvability under this particular teacher, prompt,
sampling limit and grader, not a universal measure of mathematical difficulty.
"""


def build(args):
    if base.sha256_file(args.questions) != base.QUESTIONS_SHA256:
        raise ValueError("Question source hash mismatch")
    if base.sha256_file(args.grades) != base.GRADES_SHA256:
        raise ValueError("Grade source hash mismatch")
    source = base.load_joined_source(args.questions, args.grades)
    frames = {}
    for band, bounds in BANDS.items():
        src = source[source.answer.astype(str).str.strip() != ''] if band == 'extreme' else source   # 6 ungradable 0/8 rows
        train, val, available = base.select_band(src, RANK_KEY[band], 3300, 300, 42, 43, score_bounds=bounds)
        if available != EXPECTED_POOLS[band]:
            raise ValueError(f"Unexpected candidate count for {band}: {available}")
        train2, val2, _ = base.select_band(src.iloc[::-1], RANK_KEY[band], 3300, 300, 42, 43, score_bounds=bounds)
        if train.uid.tolist() != train2.uid.tolist() or val.uid.tolist() != val2.uid.tolist():
            raise ValueError(f"Input ordering changed selection for {band}")
        frames[band] = {
            split: base.to_verl_rows(frame, band, split, 42, 43, difficulty_definition=definition(band))
            for split, frame in (("train", train), ("validation", val))
        }
    base.validate_materialized(frames, 3300, 300, bands=BANDS)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    problem_sets = {"train": set(), "validation": set()}
    for band, splits in frames.items():
        (out / band).mkdir()
        files[band] = {}
        for split, frame in splits.items():
            path = out / band / f"{split}.parquet"
            frame.to_parquet(path, index=False)
            restored = pd.read_parquet(path)
            # Compare every field after a Parquet round trip, including nested flags.
            if json.loads(frame.to_json(orient="records")) != json.loads(restored.to_json(orient="records")):
                raise ValueError(f"Parquet round trip mismatch: {path}")
            for messages in frame.prompt:
                problem_sets[split].add(re.sub(r"\s+", "", messages[0]["content"]).lower())
            files[band][split] = {
                "path": str(path.relative_to(out)), "rows": len(frame),
                "sha256": base.sha256_file(path), "uid_set_sha256": base.uid_set_sha256(frame.uid),
                "teacher_n_correct_counts": base.score_counts(frame),
            }
    (out / "reproduction").mkdir()
    builders = []
    for path in (Path(__file__).resolve(), Path(base.__file__).resolve()):
        destination = out / "reproduction" / path.name
        destination.write_bytes(path.read_bytes())
        builders.append({"path": str(destination.relative_to(out)), "sha256": base.sha256_file(path)})
    manifest = {
        "schema_version": 1, "dataset_version": "v2", "repo_id": args.repo_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "builder": {"path": "rl-distill-scripts/data/" + Path(__file__).name,
                    "rl_distill_git_head": base.git_head(), "files": builders},
        "sources": {
            "upstream_dataset": base.UPSTREAM_DATASET,
            "deduplicated_questions": {"rows": len(source), "sha256": base.QUESTIONS_SHA256},
            "current_rl_grades": {"rows": len(source), "sha256": base.GRADES_SHA256},
            "original_n_correct_distribution": {str(k): int(v) for k, v in
                                                 source.current_rl_n_correct.value_counts().sort_index().items()},
        },
        "teacher": {"model": base.TEACHER_MODEL, "revision": base.TEACHER_REVISION,
                    "samples_per_question": 8, "temperature": 1.0, "top_p": 1.0, "top_k": -1,
                    "max_response_tokens": 8192, "max_prompt_tokens": 4096, "max_context_tokens": 12288,
                    "prompt_template": base.PROMPT_TEMPLATE, "prompt_template_sha256": base.PROMPT_TEMPLATE_SHA256,
                    "prompt_instruction": base.PROMPT_INSTRUCTION, "prompt_shots": 0,
                    "stop_token_ids": [151645, 151643, 151644], "stop_strings": ["<|im_end|>", "\nHuman:", "\nuser\n"],
                    "sampling_run_s3": base.TEACHER_RUN_S3},
        "grader": {"name": base.GRADER_NAME, "contract": base.GRADER_CONTRACT,
                   "math_verify_timeout_seconds": 30.0, "miles_sympy_timeout_seconds": 5.0,
                   "math_verify_py_sha256": base.MATH_VERIFY_SHA256, "miles_sympy_py_sha256": base.MILES_SYMPY_SHA256},
        "sampling": {"algorithm": "ascending SHA-256 rank over purpose, seed, band, and uid",
                     "selection_seed": 42, "validation_seed": 43,
                     "selection_size_per_band": 3300, "train_size_per_band": 3000, "validation_size_per_band": 300,
                     "resample_used": False, "excluded_original_n_correct": [],
                     "rank_key": RANK_KEY, "previous_layout_revision": "c958fae5adcca989ce6e6eefbe033dc89b2ee12d",
                     "bands": {b: {"min_n_correct": lo, "max_n_correct": hi, "available": EXPECTED_POOLS[b], "rank_key": RANK_KEY[b]}
                               for b, (lo, hi) in BANDS.items()}},
        "files": files,
        "validation": {"source_hashes_match": True, "original_grade_vectors_valid": True,
                       "exact_split_counts": True, "unique_uids_within_splits": True,
                       "no_train_validation_uid_overlap": True, "no_cross_band_uid_overlap": True,
                       "all_rows_satisfy_band_definition": True, "input_order_independent": True,
                       "verl_schema_valid": True, "all_fields_parquet_round_trip_valid": True,
                       "whitespace_normalized_train_validation_problem_overlap":
                           len(problem_sets["train"] & problem_sets["validation"])},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (out / "README.md").write_text(render_readme(manifest))
    return manifest


def upload(args):
    from huggingface_hub import HfApi

    if not args.repo_id.endswith("-v2"):
        raise ValueError("Publishing requires a separate repository with the -v2 suffix")
    base.load_env_file()
    api = HfApi(token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY"))
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=False, exist_ok=True)
    commit = api.upload_folder(
        repo_id=args.repo_id, repo_type="dataset", folder_path=args.output_dir,
        allow_patterns=["README.md", "manifest.json", "reproduction/*.py"]
                       + [f"{band}/*.parquet" for band in BANDS],
        delete_patterns=["very_hard/*"],
        commit_message="Rename bands: easy 4-8/8, medium 2-3/8 (= old hard), hard 1/8 (= old very_hard), extreme 0/8",
    )
    return {"repo_id": args.repo_id, "revision": commit.oid, "url": str(commit.commit_url)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=base.DEFAULT_QUESTIONS)
    parser.add_argument("--grades", type=Path, default=base.DEFAULT_GRADES)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    manifest = build(args)
    print(json.dumps({"output_dir": str(args.output_dir), "files": manifest["files"],
                      "validation": manifest["validation"]}), flush=True)
    if args.upload:
        print(json.dumps(upload(args)), flush=True)


if __name__ == "__main__":
    main()
