#!/usr/bin/env python3
"""Validate immutable, explicit model tasks for the shared Qwen band evaluator."""

import argparse
import hashlib
import json
from pathlib import Path
import re


def load_tasks(path: Path, expected_sha256: str) -> list[str]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("evaluation manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    if manifest.get("schema_version") != 1 or not manifest.get("tasks"):
        raise ValueError("expected schema_version=1 and nonempty tasks")
    seen = set()
    tasks = []
    for row in manifest["tasks"]:
        name, band, source = row["name"], row["band"], row["source"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or band not in ("easy", "medium", "hard"):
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
    args = parser.parse_args()
    print("\n".join(load_tasks(args.manifest, args.sha256)))


if __name__ == "__main__":
    main()
