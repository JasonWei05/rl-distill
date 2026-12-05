#!/usr/bin/env python3
"""Validate immutable, explicit model tasks for the shared Qwen band evaluator."""

import argparse
import hashlib
import json
from pathlib import Path
import re


DATASET_REPO = "JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k"
ORIGINAL_REVISION = "be4dcd8b1fad7d5eb7bf721f0210baf78277aaa9"
ZERO8_REVISION = "5b9063e8f07fe022af825465038b9979ff8aebec"
V2_REPO = "JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2"
V2_REVISION = "c958fae5adcca989ce6e6eefbe033dc89b2ee12d"
V2_4BAND_REVISION = "252cb24579c9c9b385a150e32b4b0ce5998531cb"   # 2026-11-20: easy 4-8/8, medium 2-3/8, hard 1/8, extreme 0/8
V2_5BAND_REVISION = "7ee29444b01c700dc6e846abc74fe1561b6b8dba"   # 2026-11-27: + veryhard (0/8, then >=1/16 on a 30B 16-sample resample)


def load_manifest(path: Path, expected_sha256: str) -> dict:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("evaluation manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    if manifest.get("schema_version") != 1 or not manifest.get("tasks"):
        raise ValueError("expected schema_version=1 and nonempty tasks")
    protocol = manifest.get("protocol", {})
    revision = protocol.get("dataset_revision", ORIGINAL_REVISION)
    repo = protocol.get("dataset_repo", DATASET_REPO)
    if (repo, revision) not in ((DATASET_REPO, ORIGINAL_REVISION), (DATASET_REPO, ZERO8_REVISION), (V2_REPO, V2_REVISION), (V2_REPO, V2_4BAND_REVISION), (V2_REPO, V2_5BAND_REVISION)):
        raise ValueError("unapproved dataset or mutable dataset revision")
    if protocol.get("split", "<difficulty>/validation.parquet") != "<difficulty>/validation.parquet":
        raise ValueError("evaluation must use the validation split")
    for task in manifest["tasks"]:
        if repo == V2_REPO:  # v2 has all four bands; every validation file must be pinned by SHA-256
            if not re.fullmatch(r"[0-9a-f]{64}", protocol.get("validation_sha256", {}).get(task["band"], "")):
                raise ValueError("v2 evaluations require a validation file SHA-256 per difficulty")
            continue
        if task["band"] == "very_hard":
            if revision != ZERO8_REVISION:
                raise ValueError("very_hard requires the revised entire-zero8 dataset")
            digest = protocol.get("validation_sha256", {}).get("very_hard", "")
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("very_hard requires a validation file SHA-256")
    return manifest


def dataset_revision(path: Path, expected_sha256: str) -> str:
    return load_manifest(path, expected_sha256).get("protocol", {}).get("dataset_revision", ORIGINAL_REVISION)


def dataset_repo(path: Path, expected_sha256: str) -> str:
    return load_manifest(path, expected_sha256).get("protocol", {}).get("dataset_repo", DATASET_REPO)


def check_validation_file(path: Path, expected_sha256: str, band: str, validation_path: Path) -> None:
    manifest = load_manifest(path, expected_sha256)
    if band not in {row["band"] for row in manifest["tasks"]}:
        raise ValueError("validation difficulty is absent from manifest")
    digest = manifest.get("protocol", {}).get("validation_sha256", {}).get(band)
    if digest is not None and hashlib.sha256(validation_path.read_bytes()).hexdigest() != digest:
        raise ValueError("downloaded validation file SHA-256 mismatch")


def load_tasks(path: Path, expected_sha256: str) -> list[str]:
    manifest = load_manifest(path, expected_sha256)
    seen = set()
    tasks = []
    for row in manifest["tasks"]:
        name, band, source = row["name"], row["band"], row["source"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or band not in ("easy", "medium", "hard", "very_hard", "extreme", "veryhard"):
            raise ValueError("invalid task name or difficulty")
        if (name, band) in seen:
            raise ValueError(f"duplicate output task: {name}/{band}")
        seen.add((name, band))
        # No mutable Hub revisions or best_hf aliases: final comparisons name an exact step.
        s3 = re.fullmatch(r"s3:s3://[A-Za-z0-9._/-]+/global_step_[0-9]+/(?:actor/)?huggingface/?", source)
        hub = re.fullmatch(r"hf:[A-Za-z0-9._-]+/[A-Za-z0-9._-]+@[0-9a-f]{40}", source)
        if not (s3 or hub):
            raise ValueError(f"expected a fixed checkpoint or pinned Hub revision: {source}")
        tasks.append(f"{name} {band} {source}")
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--sha256", required=True)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--dataset-revision", action="store_true")
    output.add_argument("--dataset-repo", action="store_true")
    output.add_argument("--check-validation", nargs=2, metavar=("BAND", "PATH"))
    args = parser.parse_args()
    tasks = load_tasks(args.manifest, args.sha256)
    if args.dataset_revision:
        print(dataset_revision(args.manifest, args.sha256))
    elif args.dataset_repo:
        print(dataset_repo(args.manifest, args.sha256))
    elif args.check_validation:
        band, validation_path = args.check_validation
        check_validation_file(args.manifest, args.sha256, band, Path(validation_path))
    else:
        print("\n".join(tasks))


if __name__ == "__main__":
    main()
