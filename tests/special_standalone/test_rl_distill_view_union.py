"""A combined corpus must preserve content identities and reject held-out leakage."""
import importlib.util
import json
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

DATA = Path(__file__).resolve().parents[2] / "rl-distill-scripts/data"
sys.path.insert(0, str(DATA))
from gemma4_distill_trace_schema import hash_json
from preflight_distill_view_union import SCHEMA, check_components


def make_union(root, overlap=False, mismatch=False):
    entries = []
    for i in range(2):
        directory = root / str(i)
        directory.mkdir()
        child = {"teacher": {"content_sha256": "teacher"}, "tokenizer": {"sha256": "tokenizer"},
                 "chat_template": {"sha256": "template"}, "sampling": {"temperature": 1},
                 "direction": "q1p7b_base_all_to_4b", "topk_width": 128, "splits": {}}
        if mismatch and i:
            child["teacher"]["content_sha256"] = "another-teacher"
        for split in ("train", "validation"):
            uid = f"{i}-{split}"
            question = "0-train" if overlap and i == 1 and split == "validation" else uid
            filename = f"{split}.parquet"
            pq.write_table(pa.table({"source_uid": [uid], "question_sha256": [question]}), directory/filename)
            child["splits"][split] = {"parquet_files": [filename]}
        child["dataset_index_sha256"] = hash_json(child)
        (directory / "dataset_index.json").write_text(json.dumps(child))
        entries.append({"path": f"{i}/dataset_index.json", "sha256": child["dataset_index_sha256"]})
    union = {"schema_version": SCHEMA, "components": entries}
    union["dataset_index_sha256"] = hash_json(union)
    return union


def test_disjoint_components_preserve_identities(tmp_path):
    union = make_union(tmp_path)
    parts, counts = check_components(union, tmp_path)
    assert len(parts) == 2 and counts == {"train": 2, "validation": 2}


def test_cross_component_question_leakage(tmp_path):
    with pytest.raises(ValueError, match="leakage"):
        check_components(make_union(tmp_path, overlap=True), tmp_path)


def test_changed_teacher(tmp_path):
    with pytest.raises(ValueError, match="different teacher"):
        check_components(make_union(tmp_path, mismatch=True), tmp_path)


def test_tampered_component(tmp_path):
    union = make_union(tmp_path)
    path = tmp_path / "1/dataset_index.json"
    child = json.loads(path.read_text()); child["sampling"]["temperature"] = 0
    path.write_text(json.dumps(child))
    with pytest.raises(ValueError, match="changed"):
        check_components(union, tmp_path)


def test_tampered_union(tmp_path):
    union = make_union(tmp_path)
    union["components"].reverse()
    with pytest.raises(ValueError, match="schema/hash"):
        check_components(union, tmp_path)
