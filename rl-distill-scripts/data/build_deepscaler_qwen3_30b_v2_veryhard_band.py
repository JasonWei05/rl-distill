#!/usr/bin/env python3
"""Add a `veryhard` configuration to the v2 DeepScaleR difficulty dataset (user 2026-11-27).

veryhard = the original Qwen3-30B-A3B-Base 0/8 pool (non-empty gold answer) restricted to questions the teacher then solved at
least once in the 16-sample resample (seed 1042; 3,633 questions with a gold answer). The 3,300 HARDEST of those are kept: ascending resample
score, ties broken by the band-keyed selection hash (so all 1/16, 2/16 and 3/16 questions plus the lowest-hash 4/16 ones).
They are split 3,000 train / 300 validation with the usual validation hash (seed 43). Same verl schema as the other v2 bands;
extra_info also records the 16 resample flags. veryhard is a subset of the 0/8 pool, so it overlaps `extreme`; the overlap is
recorded in the manifest (train/validate within one band only).

    python build_deepscaler_qwen3_30b_v2_veryhard_band.py --resample-grades <grades_strict_n16_accs.parquet> [--upload]

Writes a copy of the 4-band build plus veryhard/{train,validation}.parquet and updated README.md / manifest.json to
--output-dir; --upload commits only the new files on top of PARENT_REVISION.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil

import pandas as pd

import build_deepscaler_qwen3_30b_difficulty_dataset as base

BAND = "veryhard"
SELECTION_SIZE, VALIDATION_SIZE, SELECTION_SEED, VALIDATION_SEED = 3300, 300, 42, 43
RESAMPLE_SAMPLES, RESAMPLE_SEED = 16, 1042
RESAMPLE_RUN_S3 = "s3://scale-ml/genai/rl-distill/qwen3-deepscaler-samples/qwen3-30b-a3b-base-0shot-qwenmath-zero8-n16-seed1042-8k/"
RESAMPLE_SHA256 = "4b47fcd729f5d49b6d1ba02f31528524cc207353281f99995b0f2ca8442d81a5"
EXPECTED_CANDIDATES = 3633   # 3,634 at >=1/16 minus 1 with an empty gold answer (dropped as for extreme)
DEFINITION = "0/8, then >=1/16 in a 16-sample resample (seed 1042); hardest 3,300 by resample score"
REPO_ID = base.DEFAULT_REPO_ID + "-v2"
PARENT_REVISION = "252cb24579c9c9b385a150e32b4b0ce5998531cb"   # 4-band layout (easy, medium, hard, extreme)
PARENT_MANIFEST_SHA256 = "1ff82ffef80faadc897c30e4d20107c46d909af0ceb5b40dcaed668531bd16c1"
PARENT_DIR = Path("/mnt/efs/jasonwei/verl/data/deepscaler_easy_medium_hard_qwen3_30b_a3b_base_10k_v2_4band_20261120")
OUTPUT_DIR = Path("/mnt/efs/jasonwei/verl/data/deepscaler_easy_medium_hard_qwen3_30b_a3b_base_10k_v2_5band_veryhard_20261127")


def select(source, resample):
    pool = source[(source.current_rl_n_correct == 0) & (source.answer.astype(str).str.strip() != "")]
    grades = resample.set_index("uid")
    if not set(pool.uid) <= set(grades.index):
        raise ValueError("Resample grades do not cover the 0/8 pool")
    pool = pool.assign(resample_n_correct=pool.uid.map(grades.resample_n_correct).astype(int),
                       resample_accs=pool.uid.map(grades.resample_accs))
    for uid, accs, n in pool[["uid", "resample_accs", "resample_n_correct"]].itertuples(index=False, name=None):
        flags = base.normalize_bool_list(accs)
        if len(flags) != RESAMPLE_SAMPLES or sum(flags) != n:
            raise ValueError(f"Invalid resample grade vector for uid={uid}")
    cand = pool[pool.resample_n_correct >= 1].copy()
    if len(cand) != EXPECTED_CANDIDATES:
        raise ValueError(f"Unexpected candidate count {len(cand)}")
    cand["selection_rank_sha256"] = [base.stable_rank("selection", SELECTION_SEED, BAND, u) for u in cand.uid]
    selected = cand.sort_values(["resample_n_correct", "selection_rank_sha256", "uid"], kind="stable").head(SELECTION_SIZE).copy()
    rest = cand[~cand.uid.isin(selected.uid)]
    if selected.resample_n_correct.max() > rest.resample_n_correct.min():
        raise ValueError("Selection is not the hardest subset")
    selected["validation_rank_sha256"] = [base.stable_rank("validation", VALIDATION_SEED, BAND, u) for u in selected.uid]
    val_uids = set(selected.sort_values(["validation_rank_sha256", "uid"], kind="stable").head(VALIDATION_SIZE).uid)
    val = selected[selected.uid.isin(val_uids)].sort_values(["validation_rank_sha256", "uid"], kind="stable")
    train = selected[~selected.uid.isin(val_uids)].sort_values(["selection_rank_sha256", "uid"], kind="stable")
    return train.reset_index(drop=True), val.reset_index(drop=True), cand


def to_rows(frame, split):
    rows = base.to_verl_rows(frame, BAND, split, SELECTION_SEED, VALIDATION_SEED, difficulty_definition=DEFINITION)
    rows["extra_info"] = [dict(info, resample_n_correct=int(n), resample_n_samples=RESAMPLE_SAMPLES,
                               resample_pass_rate=int(n) / RESAMPLE_SAMPLES, resample_accs=base.normalize_bool_list(a),
                               resample_seed=RESAMPLE_SEED)
                          for info, n, a in zip(rows.extra_info, frame.resample_n_correct, frame.resample_accs)]
    return rows


def resample_counts(frame):
    c = frame.extra_info.map(lambda e: int(e["resample_n_correct"])).value_counts().sort_index()
    return {str(k): int(v) for k, v in c.items()}


def readme(text, manifest):
    def rep(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError(f"README anchor not found exactly once: {old[:60]!r}")
        text = text.replace(old, new)
    f = manifest["files"][BAND]
    cand = manifest["sampling"]["bands"][BAND]["candidate_resample_counts"]
    ov = manifest["validation"]["cross_band_uid_overlap"][f"{BAND}/extreme"]
    rep("    path: extreme/validation.parquet\n---",
        "    path: extreme/validation.parquet\n- config_name: veryhard\n  data_files:\n  - split: train\n    path: veryhard/train.parquet\n"
        "  - split: validation\n    path: veryhard/validation.parquet\n---")
    rep("**13,200 question records: 12,000 train and 1,200 validation**, across four\ndifficulty configurations.",
        "**16,500 question records: 15,000 train and 1,500 validation**, across five\ndifficulty configurations.")
    rep("| `extreme` | 0/8 | 9,176 | 3,000 | 300 |",
        f"| `extreme` | 0/8 | 9,176 | 3,000 | 300 |\n| `veryhard` | 0/8, then >=1/16 on resample (hardest 3,300) | {EXPECTED_CANDIDATES:,} | 3,000 | 300 |")
    dist = lambda c: ", ".join(f"{k}/16: {v:,}" for k, v in c.items())
    text += f"""
## Veryhard configuration (added 2026-11-27)

`veryhard` starts from the original 0/8 pool (9,176 questions with a non-empty gold answer) and keeps the {EXPECTED_CANDIDATES:,}
the teacher solved at least once in a separate **16-sample resample** (same model, revision, prompt, template, grader and sampling
limits; seed {RESAMPLE_SEED}; `{RESAMPLE_RUN_S3}`, grade file SHA-256 `{RESAMPLE_SHA256}`). Of those it keeps the **3,300 hardest**:
ascending resample score, ties broken by `SHA256("selection\\042\\0veryhard\\0<uid>")`, i.e. every 1/16, 2/16 and 3/16 question
plus the lowest-hash 4/16 questions. The lowest 300 of those by `SHA256("validation\\043\\0veryhard\\0<uid>")` are validation.

Candidate resample scores: {dist(cand)}.
Selected train: {dist(f['train']['resample_n_correct_counts'])}. Validation: {dist(f['validation']['resample_n_correct_counts'])}.
`extra_info` additionally carries `resample_n_correct`, `resample_n_samples` (16), `resample_pass_rate`, `resample_accs` and
`resample_seed`.

Unlike the other bands, `veryhard` is **not disjoint from `extreme`** (both come from the 0/8 pool): {ov['union']:,} of its 3,300
UIDs are also in `extreme` (veryhard train ∩ extreme train {ov['train/train']:,}, veryhard validation ∩ extreme train
{ov['validation/train']:,}, veryhard train ∩ extreme validation {ov['train/validation']:,}, validation ∩ validation
{ov['validation/validation']:,}). Do not evaluate an `extreme`-trained model on `veryhard` validation (or the reverse) without
removing the overlap. It is disjoint from easy, medium and hard. Selection on a second teacher sample is a noisy filter.
"""
    return text


def build(args):
    if base.sha256_file(PARENT_DIR / "manifest.json") != PARENT_MANIFEST_SHA256:
        raise ValueError("Parent 4-band build does not match the pinned manifest")
    if base.sha256_file(args.resample_grades) != RESAMPLE_SHA256:
        raise ValueError("Resample grade file hash mismatch")
    for p, h in ((args.questions, base.QUESTIONS_SHA256), (args.grades, base.GRADES_SHA256)):
        if base.sha256_file(p) != h:
            raise ValueError(f"Source hash mismatch: {p}")
    source = base.load_joined_source(args.questions, args.grades)
    resample = pd.read_parquet(args.resample_grades, columns=["uid", "resample_accs", "resample_n_correct"])
    train, val, cand = select(source, resample)
    t2, v2, _ = select(source.iloc[::-1], resample.iloc[::-1])
    if train.uid.tolist() != t2.uid.tolist() or val.uid.tolist() != v2.uid.tolist():
        raise ValueError("Input ordering changed the selection")
    frames = {"train": to_rows(train, "train"), "validation": to_rows(val, "validation")}
    base.validate_materialized({BAND: frames}, SELECTION_SIZE, VALIDATION_SIZE, bands={BAND: (0, 0)})

    out = args.output_dir
    shutil.copytree(PARENT_DIR, out)
    (out / BAND).mkdir()
    manifest = json.loads((PARENT_DIR / "manifest.json").read_text())
    files = {}
    problems = {"train": set(), "validation": set()}
    for split, frame in frames.items():
        path = out / BAND / f"{split}.parquet"
        frame.to_parquet(path, index=False)
        if json.loads(frame.to_json(orient="records")) != json.loads(pd.read_parquet(path).to_json(orient="records")):
            raise ValueError(f"Parquet round trip mismatch: {path}")
        problems[split] = {re.sub(r"\s+", "", m[0]["content"]).lower() for m in frame.prompt}
        files[split] = {"path": f"{BAND}/{split}.parquet", "rows": len(frame), "sha256": base.sha256_file(path),
                        "uid_set_sha256": base.uid_set_sha256(frame.uid), "teacher_n_correct_counts": base.score_counts(frame),
                        "resample_n_correct_counts": resample_counts(frame)}
    other = {b: {s: set(pd.read_parquet(out / m["path"], columns=["uid"]).uid) for s, m in splits.items()}
             for b, splits in manifest["files"].items()}
    mine = {s: set(f.uid) for s, f in frames.items()}
    for b in ("easy", "medium", "hard"):
        if any(mine[s] & other[b][t] for s in mine for t in other[b]):
            raise ValueError(f"veryhard overlaps {b}")
    overlap = {f"{s}/{t}": len(mine[s] & other["extreme"][t]) for s in mine for t in other["extreme"]}
    overlap["union"] = len((mine["train"] | mine["validation"]) & (other["extreme"]["train"] | other["extreme"]["validation"]))
    builder = out / "reproduction" / Path(__file__).name
    builder.write_bytes(Path(__file__).read_bytes())

    manifest["files"][BAND] = files
    manifest["created_utc_veryhard"] = datetime.now(timezone.utc).isoformat()
    manifest["builder"]["veryhard"] = {"path": "rl-distill-scripts/data/" + Path(__file__).name, "rl_distill_git_head": base.git_head(),
                                       "file": {"path": str(builder.relative_to(out)), "sha256": base.sha256_file(builder)},
                                       "parent_revision": PARENT_REVISION, "parent_manifest_sha256": PARENT_MANIFEST_SHA256}
    manifest["sources"]["resample_grades"] = {"s3": RESAMPLE_RUN_S3 + "grades_strict_n16_accs.parquet", "sha256": RESAMPLE_SHA256,
                                              "rows": len(resample), "samples_per_question": RESAMPLE_SAMPLES, "seed": RESAMPLE_SEED}
    manifest["sampling"]["bands"][BAND] = {
        "definition": DEFINITION, "original_n_correct": 0, "min_resample_n_correct": 1, "available": EXPECTED_CANDIDATES,
        "order": "ascending resample_n_correct, then selection hash", "rank_key": BAND, "resample_used": True,
        "candidate_resample_counts": {str(k): int(v) for k, v in cand.resample_n_correct.value_counts().sort_index().items()}}
    manifest["sampling"]["rank_key"][BAND] = BAND
    v = manifest["validation"]
    v["no_cross_band_uid_overlap"] = False
    v["no_cross_band_uid_overlap_easy_medium_hard_extreme"] = True
    v["cross_band_uid_overlap"] = {f"{BAND}/extreme": overlap}
    v["veryhard_whitespace_normalized_train_validation_problem_overlap"] = len(problems["train"] & problems["validation"])
    v["veryhard_is_hardest_subset"] = True
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (out / "README.md").write_text(readme((PARENT_DIR / "README.md").read_text(), manifest))
    return manifest


def upload(args):
    from huggingface_hub import HfApi

    base.load_env_file()
    api = HfApi(token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY"))
    commit = api.upload_folder(
        repo_id=REPO_ID, repo_type="dataset", folder_path=args.output_dir, parent_commit=PARENT_REVISION,
        allow_patterns=["README.md", "manifest.json", f"reproduction/{Path(__file__).name}", f"{BAND}/*.parquet"],
        commit_message="Add veryhard: 0/8 then >=1/16 on the 16-sample resample, hardest 3,300 (3,000 train / 300 validation)")
    return {"repo_id": REPO_ID, "revision": commit.oid, "url": str(commit.commit_url)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", type=Path, default=base.DEFAULT_QUESTIONS)
    p.add_argument("--grades", type=Path, default=base.DEFAULT_GRADES)
    p.add_argument("--resample-grades", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--upload", action="store_true")
    args = p.parse_args()
    if args.upload and (args.output_dir / "manifest.json").exists():
        print(json.dumps(upload(args)), flush=True)   # publish an existing build
        return
    m = build(args)
    print(json.dumps({"output_dir": str(args.output_dir), "files": m["files"][BAND], "validation": m["validation"]}), flush=True)


if __name__ == "__main__":
    main()
