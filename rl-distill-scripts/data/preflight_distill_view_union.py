"""Validate each immutable training view before combining their file lists.

Different source rosters retain their original generation hashes. No trace is
relabeled to look as if it came from another collection.
"""
import dataclasses
import json
from pathlib import Path

import pyarrow.parquet as pq

from gemma4_distill_trace_schema import hash_json
import preflight_gemma4_distill_training_view as view_preflight

SCHEMA = "distill-training-view-union-v1"


def check_components(index, root):
    """Check content binding, compatible teachers and disjoint question rosters."""
    payload = dict(index)
    digest = payload.pop("dataset_index_sha256")
    if index.get("schema_version") != SCHEMA or hash_json(payload) != digest:
        raise ValueError("Invalid union schema/hash")
    components, uids, texts = [], {"train": set(), "validation": set()}, {"train": set(), "validation": set()}
    reference = None
    for entry in index["components"]:
        path = (root / entry["path"]).resolve(strict=True)
        child = json.loads(path.read_text())
        body = dict(child)
        actual = body.pop("dataset_index_sha256")
        if actual != entry["sha256"] or hash_json(body) != actual:
            raise ValueError("Union child index changed")
        contract = {k: child[k] for k in ("teacher", "tokenizer", "chat_template", "sampling", "direction", "topk_width")}
        if reference is not None and contract != reference:
            raise ValueError("Union components have different teacher/tokenizer/prompt/sampling contracts")
        reference = contract
        for split in uids:
            roster, questions = set(), set()
            for shard in child["splits"][split]["parquet_files"]:
                table = pq.read_table(path.parent / shard, columns=["source_uid", "question_sha256"])
                roster.update(table["source_uid"].to_pylist())
                questions.update(table["question_sha256"].to_pylist())
            if uids[split] & roster:
                raise ValueError("Duplicate questions across union components")
            uids[split].update(roster)
            texts[split].update(questions)
        components.append((path, child))
    if len(components) < 2 or uids["train"] & uids["validation"] or texts["train"] & texts["validation"]:
        raise ValueError("Empty union or train/validation leakage")
    return components, {split: len(roster) for split, roster in uids.items()}


def run_preflight(**kwargs):
    path = Path(kwargs["dataset_index"]).resolve(strict=True)
    index = json.loads(path.read_text())
    components, counts = check_components(index, path.parent)
    for split in counts:
        if counts[split] != kwargs[f"expected_{split}_questions"]:
            raise ValueError(f"Union {split} count does not match the requested run")
    results = []
    for child_path, child in components:
        options = dict(kwargs, dataset_index=child_path,
                       expected_train_questions=child["splits"]["train"]["question_count"],
                       expected_validation_questions=child["splits"]["validation"]["question_count"])
        results.append(view_preflight.run_preflight(**options))
    return dataclasses.replace(results[0],
        train_files=tuple(f for r in results for f in r.train_files),
        validation_files=tuple(f for r in results for f in r.validation_files),
        dataset_index_sha256=index["dataset_index_sha256"],
        experiment_sha256=hash_json([r.experiment_sha256 for r in results]))


if __name__ == "__main__":
    args = view_preflight.parse_args()
    result = run_preflight(**vars(args))
    print("\n".join(result.lines()))
