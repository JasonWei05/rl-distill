# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

DATA_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DATA_DIR))

import build_gemma4_distill_training_view as builder  # noqa: E402
import gemma4_distill_trace_schema as schema  # noqa: E402
import generate_gemma4_distill_traces as generate  # noqa: E402
import preflight_gemma4_distill_training_view as preflight  # noqa: E402
import validate_gemma4_distill_traces as validate  # noqa: E402
from test_gemma4_distill_traces import FakeTokenizer, _record, _run_config  # noqa: E402


def _write_json(path: Path, value: dict) -> None:
    schema.atomic_write_json(path, value)


def _source_bundle(root: Path) -> tuple[Path, FakeTokenizer]:
    tokenizer = FakeTokenizer()
    tokenizer_sha256, vocab_size = schema.tokenizer_fingerprint(tokenizer)
    source_root = root / "source-bundle"
    source_dir = source_root / "source"
    train_dir = source_root / "train"
    source_dir.mkdir(parents=True)
    train_dir.mkdir()

    # The prepared roster is deliberately larger than the trace canary. This
    # is the production collector's MAX_QUESTIONS canary shape.
    roster_uids = [f"uid-{index}" for index in range(6)]
    pq.write_table(pa.table({"uid": roster_uids}), source_dir / "source.parquet")

    run_config = _run_config("train", unique_questions=4, samples_per_question=2)
    semantic = run_config["semantic_config"]
    semantic["direction"] = "e4b_easy_to_e2b"
    semantic["tokenizer"] = {
        "model": "synthetic-tokenizer",
        "revision": None,
        "sha256": tokenizer_sha256,
        "vocab_size": vocab_size,
    }
    semantic["teacher"]["model_identity_sha256"] = schema.hash_json(semantic["teacher"])
    run_config["generation_config_sha256"] = schema.hash_json(semantic)
    _write_json(train_dir / "run_config.json", run_config)

    records = []
    for question_index, uid in enumerate(roster_uids[:4]):
        for sample_index in range(2):
            records.append(
                _record(
                    run_config=run_config,
                    split="train",
                    question=f"question-{question_index}",
                    source_uid=uid,
                    sample_index=sample_index,
                    row_within_shard=len(records),
                )
            )
    trace_path = train_dir / "traces-train-000000.parquet"
    generate._write_validated_shard(
        records,
        parquet_path=trace_path,
        shard_id=0,
        prompt_start=0,
        prompt_end=4,
        run_config=run_config,
        tokenizer=tokenizer,
        row_group_rows=1,
    )
    index = validate.validate_dataset(
        {"train": train_dir},
        output_index=source_root / "dataset_index.json",
        decoder=lambda ids: tokenizer.decode(ids),
        expected_questions={"train": 4},
        expected_samples_per_question=2,
    )
    _write_json(
        source_root / "COMPLETE.json",
        {
            "schema_version": 1,
            "trace_spec": "synthetic-e4b-easy",
            "dataset_index_sha256": index["dataset_index_sha256"],
            "total_rows": index["total_rows"],
            "total_response_tokens": index["total_response_tokens"],
        },
    )
    return source_root, tokenizer


def _student_model(root: Path) -> Path:
    model = root / "student"
    model.mkdir()
    _write_json(model / "config.json", {"model_type": "gemma4", "hidden_size": 8})
    _write_json(model / "processor_config.json", {"processor_class": "Gemma4Processor"})
    (model / "model.safetensors").write_bytes(b"synthetic-student-weights")
    return model


def _build_view(tmp_path: Path) -> tuple[Path, Path, FakeTokenizer]:
    source_root, tokenizer = _source_bundle(tmp_path)
    output_root = tmp_path / "training-view"
    builder.build_training_view(
        source_root=source_root,
        output_root=output_root,
        source_s3_uri="s3://scale-ml/test/source",
        output_s3_uri=None,
        seed=42,
        train_questions=2,
        validation_questions=1,
        train_samples_per_question=2,
        validation_sample_index=0,
        expected_source_questions=4,
        expected_source_samples_per_question=2,
        rows_per_shard=2,
        row_group_rows=1,
    )
    return source_root, output_root, tokenizer


def _preflight(tmp_path: Path, output_root: Path, tokenizer: FakeTokenizer, monkeypatch):
    student = _student_model(tmp_path)
    index = json.loads((output_root / "dataset_index.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(
        preflight.source_preflight,
        "_default_tokenizer_loader",
        lambda *_args, **_kwargs: tokenizer,
    )
    return preflight.run_preflight(
        dataset_index=output_root / "dataset_index.json",
        student_model=str(student),
        expected_direction="e4b_easy_to_e2b",
        expected_teacher_identity_sha256=schema.hash_json(index["teacher"]),
        expected_student_identity_sha256=preflight.source_preflight._student_identity_sha256(str(student), None),
        local_files_only=True,
        expected_train_questions=2,
        expected_validation_questions=1,
        expected_train_samples_per_question=2,
        expected_validation_samples_per_question=1,
    )


def test_training_view_builds_disjoint_seeded_split_from_trace_subset(tmp_path, monkeypatch):
    source_root, output_root, tokenizer = _build_view(tmp_path)
    result = _preflight(tmp_path, output_root, tokenizer, monkeypatch)

    selection = json.loads((output_root / "selection.json").read_text(encoding="utf-8"))
    assert selection["source_question_count"] == 4
    assert set(selection["train_source_uids"]).isdisjoint(selection["validation_source_uids"])
    assert len(result.train_files) == 2
    assert len(result.validation_files) == 1

    source_rows = {}
    for path in (source_root / "train").glob("traces-*.parquet"):
        for row in pq.read_table(path).to_pylist():
            source_rows[row["trace_id"]] = row
    derived_rows = []
    for path in (*result.train_files, *result.validation_files):
        derived_rows.extend(pq.read_table(path).to_pylist())
    assert len(derived_rows) == 5
    assert all(row["split"] == "train" for row in derived_rows)
    assert all(source_rows[row["trace_id"]] == row for row in derived_rows)


def test_training_view_preflight_rejects_rewritten_source_split(tmp_path, monkeypatch):
    _, output_root, tokenizer = _build_view(tmp_path)
    index_path = output_root / "dataset_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    entry = index["splits"]["validation"]["shards"][0]
    shard_path = output_root / entry["path"]
    table = pq.read_table(shard_path)
    split_index = table.schema.get_field_index("split")
    table = table.set_column(
        split_index,
        "split",
        pa.array(["validation"] * table.num_rows, type=table.schema.field("split").type),
    )
    table = table.cast(schema.trace_arrow_schema())
    pq.write_table(table, shard_path, compression="zstd", row_group_size=1)
    entry["sha256"] = schema.sha256_file(shard_path)
    entry["size_bytes"] = shard_path.stat().st_size
    entry["row_groups"] = pq.ParquetFile(shard_path).metadata.num_row_groups
    index.pop("dataset_index_sha256")
    index["dataset_index_sha256"] = schema.hash_json(index)
    _write_json(index_path, index)
    completion = json.loads((output_root / "COMPLETE.json").read_text(encoding="utf-8"))
    completion["dataset_index_sha256"] = index["dataset_index_sha256"]
    _write_json(output_root / "COMPLETE.json", completion)

    with pytest.raises(preflight.TrainingViewPreflightError, match="rewrote immutable direction/split"):
        _preflight(tmp_path, output_root, tokenizer, monkeypatch)


def test_training_view_preflight_requires_completion_receipt_binding(tmp_path, monkeypatch):
    _, output_root, tokenizer = _build_view(tmp_path)
    completion = json.loads((output_root / "COMPLETE.json").read_text(encoding="utf-8"))
    completion["dataset_index_sha256"] = "f" * 64
    _write_json(output_root / "COMPLETE.json", completion)

    with pytest.raises(preflight.TrainingViewPreflightError, match="does not bind"):
        _preflight(tmp_path, output_root, tokenizer, monkeypatch)
