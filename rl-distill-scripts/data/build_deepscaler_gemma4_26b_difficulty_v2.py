#!/usr/bin/env python3
"""Build Gemma 4 difficulty bands with the Qwen v2 layout, from the 26B-A4B PT re-filter (2026-12-05).

Same procedure as build_deepscaler_qwen3_30b_difficulty_v2.py (bands easy 4-8/8, medium 2-3/8, hard 1/8, extreme 0/8; stable
SHA-256 ranks, selection seed 42 -> 3,300 per band, validation seed 43 -> 300 val / 3,000 train; disjoint UIDs across splits and
bands), with only the teacher changed:

* teacher google/gemma-4-26B-A4B (PT) with the 4-shot E4B-IT prompt `gemma4_it_fewshot4_math.jinja` (Qwen instruction appended to
  every user turn), 8 samples, temp 1 / top-p 1, 8,192 response tokens, graded by the committed current-RL grader
  (math_verify.py sha 2b991c...); sampling run s3://scale-ml/genai/rl-distill/data/gemma4-26b-a4b-pt-ds-4shotq-n8-8k-8way-20261205;
* eligibility drops text-level duplicate problems (keeps the lowest UID per whitespace/case-normalized problem) and excludes
  the 4 few-shot example questions (by UID and by whitespace/case-normalized problem text) and the 3
  questions whose rendered 4-shot prompt exceeds the 4,096-token RL prompt limit.

Rows keep the plain problem; prepare_deepscaler_gemma4_26b_difficulty_v2_rl_data.py appends the instruction at prep time,
exactly as for the Qwen v2 bands.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import build_deepscaler_qwen3_30b_difficulty_dataset as base

BANDS = {"easy": (4, 8), "medium": (2, 3), "hard": (1, 1), "extreme": (0, 0)}
RANK_KEY = {"easy": "easy", "medium": "hard", "hard": "very_hard", "extreme": "extreme"}   # same hash keys as Qwen v2
DATA = Path("/mnt/efs/jasonwei/verl/data/deepscaler_gemma4_26b_a4b_pt8_4shotq_8k_20261205")
DEFAULT_GRADES = DATA / "questions_with_current_rl_grades.parquet"
GRADES_SHA256 = "0b4d3cc46feb9109b9709e2af313edaed238f359eeb9dfe8d2daa100710cad0b"
OVERLONG = DATA / "overlong_4shot_prompts.json"
OUTPUT_DIR = Path("/mnt/efs/jasonwei/verl/data/deepscaler_gemma4_26b_4shotq_bands_v2_20261205")
FEWSHOT_UIDS = ("deepscaler-1865", "deepscaler-38872", "deepscaler-2428", "deepscaler-34394")
TEMPLATE = Path(__file__).resolve().parent / "gemma4_it_fewshot4_math.jinja"
TEACHER = {
    "teacher_model": "google/gemma-4-26B-A4B",
    "teacher_revision": "24548b62aa021d562695c04aaf7758a1ea47990b",
    "teacher_max_response_tokens": 8192,
    "teacher_max_context_tokens": 14336,
    "prompt_template": TEMPLATE.name,
    "prompt_shots": 4,
}
SAMPLING_RUN_S3 = "s3://scale-ml/genai/rl-distill/data/gemma4-26b-a4b-pt-ds-4shotq-n8-8k-8way-20261205"


def norm(text: str) -> str:
    return re.sub(r"\s+", "", str(text)).lower()


def build(args) -> dict:
    if base.sha256_file(args.questions) != base.QUESTIONS_SHA256:
        raise ValueError("Question source hash mismatch")
    if base.sha256_file(args.grades) != GRADES_SHA256:
        raise ValueError("Grade source hash mismatch")
    source = base.load_joined_source(args.questions, args.grades)
    fewshot_text = {norm(p) for p in source[source.uid.isin(FEWSHOT_UIDS)].problem}
    if len(fewshot_text) != len(FEWSHOT_UIDS):
        raise ValueError("Few-shot UIDs missing from the source")
    overlong = sorted(json.loads(OVERLONG.read_text()))
    excluded = source.uid.isin(FEWSHOT_UIDS) | source.problem.map(norm).isin(fewshot_text) | source.uid.isin(overlong)
    # Text-level dedup (the source dedup is imperfect): keep the lowest UID per normalized problem so no problem text can land
    # in two splits or bands. Dropped duplicates are recorded with the other exclusions.
    keyed = source.assign(_norm=source.problem.map(norm)).sort_values("uid", kind="stable")
    duplicate = keyed._norm.duplicated(keep="first").reindex(source.index)
    excluded_uids = sorted(source.uid[excluded | duplicate])
    eligible = source[~(excluded | duplicate)]
    template_sha = base.sha256_file(TEMPLATE)
    frames, available = {}, {}
    for band, bounds in BANDS.items():
        src = eligible[eligible.answer.astype(str).str.strip() != ""] if band == "extreme" else eligible
        train, val, available[band] = base.select_band(src, RANK_KEY[band], 3300, 300, 42, 43, score_bounds=bounds)
        train2, val2, _ = base.select_band(src.iloc[::-1], RANK_KEY[band], 3300, 300, 42, 43, score_bounds=bounds)
        if train.uid.tolist() != train2.uid.tolist() or val.uid.tolist() != val2.uid.tolist():
            raise ValueError(f"Input ordering changed selection for {band}")
        definition = f"{bounds[0]}/8" if bounds[0] == bounds[1] else f"{bounds[0]}/8-{bounds[1]}/8"
        frames[band] = {}
        for split, frame in (("train", train), ("validation", val)):
            rows = base.to_verl_rows(frame, band, split, 42, 43, difficulty_definition=definition)
            rows["extra_info"] = [dict(e, **TEACHER, prompt_template_sha256=template_sha) for e in rows.extra_info]
            frames[band][split] = rows
    base.validate_materialized(frames, 3300, 300, bands=BANDS)
    for band, splits in frames.items():
        for frame in splits.values():
            if set(frame.uid) & set(excluded_uids) or {norm(m[0]["content"]) for m in frame.prompt} & fewshot_text:
                raise ValueError(f"Excluded question leaked into {band}")
    overlap = {b: {norm(m[0]["content"]) for m in s["train"].prompt} & {norm(m[0]["content"]) for m in s["validation"].prompt}
               for b, s in frames.items()}
    if any(overlap.values()):
        raise ValueError(f"Train/validation problem-text overlap: { {b: len(v) for b, v in overlap.items()} }")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    files, problem_sets = {}, {"train": set(), "validation": set()}
    for band, splits in frames.items():
        (out / band).mkdir()
        files[band] = {}
        for split, frame in splits.items():
            path = out / band / f"{split}.parquet"
            frame.to_parquet(path, index=False)
            if json.loads(frame.to_json(orient="records")) != json.loads(pd.read_parquet(path).to_json(orient="records")):
                raise ValueError(f"Parquet round trip mismatch: {path}")
            problem_sets[split] |= {norm(m[0]["content"]) for m in frame.prompt}
            files[band][split] = {"path": str(path.relative_to(out)), "rows": len(frame), "sha256": base.sha256_file(path),
                                  "uid_set_sha256": base.uid_set_sha256(frame.uid), "teacher_n_correct_counts": base.score_counts(frame)}
    manifest = {
        "schema_version": 1, "dataset_version": "gemma4-26b-4shotq-v2", "created_utc": datetime.now(timezone.utc).isoformat(),
        "builder": {"path": "rl-distill-scripts/data/" + Path(__file__).name, "rl_distill_git_head": base.git_head()},
        "sources": {"deduplicated_questions": {"rows": len(source), "sha256": base.QUESTIONS_SHA256},
                    "current_rl_grades": {"path": str(args.grades), "rows": len(source), "sha256": GRADES_SHA256},
                    "original_n_correct_distribution": {str(k): int(v) for k, v in
                                                        source.current_rl_n_correct.value_counts().sort_index().items()}},
        "teacher": dict(TEACHER, samples_per_question=8, temperature=1.0, top_p=1.0, top_k=-1, max_prompt_tokens=6144,
                        prompt_template_sha256=template_sha, prompt_instruction=base.PROMPT_INSTRUCTION,
                        stop_strings=["<end_of_turn>", "<start_of_turn>"], sampling_run_s3=SAMPLING_RUN_S3),
        "grader": {"name": base.GRADER_NAME, "math_verify_py_sha256": base.MATH_VERIFY_SHA256,
                   "miles_sympy_py_sha256": base.MILES_SYMPY_SHA256},
        "exclusions": {"fewshot_uids": list(FEWSHOT_UIDS), "overlong_4shot_prompt_uids": overlong,
                       "text_duplicate_uids": sorted(source.uid[duplicate & ~excluded]),
                       "all_excluded_uids": excluded_uids},
        "sampling": {"selection_seed": 42, "validation_seed": 43, "selection_size_per_band": 3300, "train_size_per_band": 3000,
                     "validation_size_per_band": 300, "rank_key": RANK_KEY,
                     "bands": {b: {"min_n_correct": lo, "max_n_correct": hi, "available": available[b]}
                               for b, (lo, hi) in BANDS.items()}},
        "files": files,
        "validation": {"no_train_validation_uid_overlap": True, "no_cross_band_uid_overlap": True,
                       "input_order_independent": True, "fewshot_and_overlong_excluded": True,
                       "whitespace_normalized_train_validation_problem_overlap":
                           len(problem_sets["train"] & problem_sets["validation"])},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=base.DEFAULT_QUESTIONS)
    parser.add_argument("--grades", type=Path, default=DEFAULT_GRADES)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    manifest = build(args)
    print(json.dumps({"output_dir": str(args.output_dir), "bands": manifest["sampling"]["bands"],
                      "excluded": len(manifest["exclusions"]["all_excluded_uids"]), "validation": manifest["validation"]}), flush=True)


if __name__ == "__main__":
    main()
