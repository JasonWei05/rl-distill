"""Build separate verified views of old E/M/H and new zero8 traces, then bind their union."""
import argparse
import json
import os
from pathlib import Path

from build_gemma4_distill_training_view import build_training_view
from gemma4_distill_trace_schema import hash_json
from preflight_distill_view_union import SCHEMA, check_components


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    entries = []
    for label, count, val_count, uri in (
        ("emh", 9000, 900, "s3://scale-ml/genai/rl-distill/qwen3-4b-base-traces-topk128-v1/q1p7b-base-all"),
        ("very_hard", 3000, 300, os.environ["NEW_TRACE_URI"]),
    ):
        source, view = work / "sources" / label, work / "views" / label
        if not (view / "COMPLETE.json").exists():
            build_training_view(source_root=source, output_root=view, source_s3_uri=uri,
                output_s3_uri=None, seed=42, train_questions=count,
                validation_questions=val_count, train_samples_per_question=8,
                validation_sample_index=0, expected_source_questions=count,
                expected_source_samples_per_question=8, rows_per_shard=64,
                row_group_rows=2, validation_source="validation")
        index = json.loads((view / "dataset_index.json").read_text())
        entries.append({"path": f"views/{label}/dataset_index.json", "sha256": index["dataset_index_sha256"]})
    union = {"schema_version": SCHEMA, "components": entries,
             "purpose": "1.7B base to fresh 4B base; E/M/H plus revised zero8 very-hard"}
    union["dataset_index_sha256"] = hash_json(union)
    _, counts = check_components(union, work)
    if counts != {"train": 12000, "validation": 1200}:
        raise ValueError(f"Unexpected union counts: {counts}")
    (work / "dataset_index.json").write_text(json.dumps(union, indent=2) + "\n")
    print("FOUR_BAND_UNION_READY", json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
