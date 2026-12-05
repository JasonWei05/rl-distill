"""Continuous scheduling, durable resume and deferred trace finalization on CPU."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "rl-distill-scripts" / "data"
sys.path.insert(0, str(DATA))
import generate_gemma4_distill_traces as gen
import gemma4_distill_trace_schema as schema
import stream_gemma4_distill_traces as stream

spec = importlib.util.spec_from_file_location("trace_fixtures", DATA / "tests" / "test_gemma4_distill_traces.py")
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)


def flat_output(prompt_ids):
    ids = [1002, 250]  # sampled token inside and outside the top 128
    tokens, probs, ranks = [], [], []
    for sampled in ids:
        top_probs = [float(np.float32(-6 - k / 1000)) for k in range(1, 129)]
        tokens.extend([sampled] + list(range(1001, 1129)))
        probs.extend([top_probs[1] if sampled == 1002 else float(np.float32(-9.25))] + top_probs)
        ranks.extend([2 if sampled == 1002 else 300] + list(range(1, 129)))
    flat = SimpleNamespace(start_indices=[0, 129], end_indices=[129, 258],
                           token_ids=tokens, logprobs=probs, ranks=ranks)
    return SimpleNamespace(prompt_token_ids=prompt_ids, outputs=[SimpleNamespace(
        token_ids=ids, logprobs=flat, finish_reason="stop", stop_reason="<end_of_turn>", text="vllm text")])


def setup_raw(tmp_path, samples=2):
    source_path = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "prompt": [{"role": "user", "content": "question"}],
        "reward_model": {"ground_truth": "7"},
    }]), source_path)
    source = gen.load_unique_source_prompts(source_path)[0][0]
    config = fixtures._run_config("train", unique_questions=1, samples_per_question=samples)
    config["generator_repository"] = {"commit": "test", "repository_dirty": False}
    config["input_parquet"] = str(source_path)
    config["semantic_config"]["source_dataset_sha256"] = schema.sha256_file(source_path)
    config["generation_config_sha256"] = schema.hash_json(config["semantic_config"])
    schema.atomic_write_json(tmp_path / "run_config.json", config)
    requests = [gen.PreparedRequest(source, i, schema.derive_sampling_seed(42, "train", source.source_uid, i),
                                    [1, 2, 3]) for i in range(samples)]
    return config, requests


def test_refill_crosses_shards_before_straggler_finishes():
    pending, events = {}, []

    def submit(item):
        events.append(("start", item))
        pending[str(item)] = 20 if item == 0 else 1
        return str(item)

    class Engine:
        def step(self):
            outputs = []
            for key in list(pending):
                pending[key] -= 1
                if pending[key] == 0:
                    del pending[key]
                    outputs.append(SimpleNamespace(finished=True, request_id=key))
            return outputs

    def persist(item, output):
        events.append(("finish", item))
        # New requests have already been submitted, before any disk work.
        if item == 1:
            assert ("start", 3) in events

    assert stream.continuously_refill(Engine(), range(12), submit, persist, 3, lambda *a: None) == 12
    assert events.index(("start", 11)) < events.index(("finish", 0))
    assert sorted(item for kind, item in events if kind == "finish") == list(range(12))


def test_unknown_or_duplicate_completion_is_rejected():
    engine = SimpleNamespace(step=lambda: [SimpleNamespace(finished=True, request_id="wrong")])
    with pytest.raises(RuntimeError, match="unexpected completed"):
        stream.continuously_refill(engine, [0], lambda _: "0", lambda *a: None, 1, lambda *a: None)


def test_raw_roundtrip_matches_legacy_rank_extraction(tmp_path):
    config, requests = setup_raw(tmp_path)
    output = flat_output(requests[0].prompt_token_ids)
    path = stream.raw_path(tmp_path, 0, 0)
    stream.write_raw(path, requests[0], output, 0, 0, config, "now", None, tmp_path)
    assert stream.read_raw_metadata(path, config, 0, 0)["request"]["sampling_seed"] == requests[0].sampling_seed
    with np.load(path, allow_pickle=False) as archive:
        actual = stream.unpack_topk(archive)
    flat = output.outputs[0].logprobs
    expected = []
    for i, sampled in enumerate(output.outputs[0].token_ids):
        entries = {flat.token_ids[j]: SimpleNamespace(logprob=flat.logprobs[j], rank=flat.ranks[j])
                   for j in range(flat.start_indices[i], flat.end_indices[i])}
        expected.append(gen.extract_ranked_topk(entries, sampled))
    assert actual == tuple([row[col] for row in expected] for col in range(3))
    assert not list(tmp_path.rglob("*.tmp"))
    with pytest.raises(schema.TraceValidationError, match="identity"):
        stream.read_raw_metadata(path, {"generation_config_sha256": "wrong"}, 0, 0)


@pytest.mark.parametrize("field", ["start", "token_ids", "ranks", "logprobs"])
def test_corrupt_raw_targets_fail_closed(tmp_path, field):
    config, requests = setup_raw(tmp_path)
    path = stream.raw_path(tmp_path, 0, 0)
    stream.write_raw(path, requests[0], flat_output([1, 2, 3]), 0, 0, config, "now", None, tmp_path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    arrays[field][0 if field != "ranks" else 1] = np.nan if field == "logprobs" else -1
    with pytest.raises(schema.TraceValidationError):
        stream.unpack_topk(arrays)


def test_grading_deferred_and_finalizer_preserves_contract_and_resume(tmp_path, monkeypatch):
    config, requests = setup_raw(tmp_path)
    graded = []
    monkeypatch.setattr(stream, "_FINAL_TOKENIZER", fixtures.FakeTokenizer())
    monkeypatch.setattr(stream, "_FINAL_GRADER", SimpleNamespace(
        compute_score=lambda text, gold: graded.append((text, gold)) or 1.0,
        extract_prediction=lambda text: "7"))
    for i, request in enumerate(requests):
        stream.write_raw(stream.raw_path(tmp_path, 0, i), request, flat_output([1, 2, 3]),
                         0, i, config, "now", None, tmp_path)
    assert graded == []
    stream.finalize_shard((str(tmp_path), 0, None))
    assert len(graded) == 2
    path = tmp_path / "traces-train-000000.parquet"
    assert stream.completed_shard(path, config, 0)
    manifest, validation = schema.validate_shard_bundle(path, decoder=lambda ids: "|".join(map(str, ids)),
                                                       run_config=config)
    assert manifest["row_count"] == 2
    records = pq.read_table(path).to_pylist()
    assert [r["sample_index"] for r in records] == [0, 1]
    assert [r["sampling_seed"] for r in records] == [r.sampling_seed for r in requests]
    before = path.read_bytes()
    stream.finalize_shard((str(tmp_path), 0, None))
    assert path.read_bytes() == before
    assert len(graded) == 2  # completed shards do not get graded again


def test_partial_raw_shard_cannot_be_finalized(tmp_path, monkeypatch):
    config, requests = setup_raw(tmp_path)
    monkeypatch.setattr(stream, "_FINAL_TOKENIZER", fixtures.FakeTokenizer())
    monkeypatch.setattr(stream, "_FINAL_GRADER", SimpleNamespace(compute_score=lambda *a: 0,
                                                                extract_prediction=lambda *a: ""))
    stream.write_raw(stream.raw_path(tmp_path, 0, 0), requests[0], flat_output([1, 2, 3]),
                     0, 0, config, "now", None, tmp_path)
    with pytest.raises(FileNotFoundError):
        stream.finalize_shard((str(tmp_path), 0, None))
    assert not (tmp_path / "traces-train-000000.manifest.json").exists()


def test_writer_failure_is_propagated(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("failed durable write")
    monkeypatch.setattr(stream, "write_raw", fail)
    writer = stream.RawWriter(1, 2)
    writer.submit(None)
    with pytest.raises(OSError, match="failed durable write"):
        writer.close()


def test_streaming_resume_only_submits_missing_rows_and_does_not_grade(tmp_path, monkeypatch):
    config, requests = setup_raw(tmp_path, samples=3)
    # Row 1 is already durable, but the logical shard is incomplete.
    stream.write_raw(stream.raw_path(tmp_path, 0, 1), requests[1], flat_output([1, 2, 3]),
                     0, 1, config, "now", None, tmp_path)
    submitted, params_seen = [], []
    class Engine:
        def __init__(self):
            self.pending = []
            self.output_processor = SimpleNamespace(request_states={})
        def add_request(self, request_id, prompt, params):
            submitted.append(request_id)
            params_seen.append(params)
            self.pending.append((request_id, prompt))
            self.output_processor.request_states[request_id] = SimpleNamespace(
                logprobs_processor=SimpleNamespace(tokenizer="alternatives"), detokenizer="keep")
            return request_id
        def step(self):
            request_id, prompt = self.pending.pop()
            output = flat_output(prompt["prompt_token_ids"])
            output.finished, output.request_id = True, request_id
            return [output]
    engine = Engine()
    llm = SimpleNamespace(llm_engine=engine, _preprocess_cmpl_one=lambda p: p)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(
        RequestOutputKind=SimpleNamespace(FINAL_ONLY="final")))
    monkeypatch.setattr(gen, "_load_grader", lambda: pytest.fail("grading in generation"))
    args = gen.parse_args(["--teacher-model", "teacher", "--input-parquet", "source", "--output-dir", str(tmp_path),
                           "--direction", "q0p6b_base_all_to_1p7b", "--split", "train",
                           "--samples-per-question", "3", "--prompts-per-shard", "1", "--max-num-seqs", "2", "--streaming"])
    stream.run_streaming_generation(args, llm, SimpleNamespace, fixtures.FakeTokenizer(),
                                    [requests[0].source], "template", config, None)
    assert sorted(submitted) == ["trace-train-0-0", "trace-train-0-2"]
    assert all(p.flat_logprobs and p.output_kind == "final" for p in params_seen)
    for state in engine.output_processor.request_states.values():
        assert state.logprobs_processor.tokenizer is None
        assert state.detokenizer == "keep"
    assert len(list(tmp_path.rglob("*.npz"))) == 3
    assert not list(tmp_path.glob("traces-*.parquet"))


def test_shell_defers_finalization_until_both_splits_finish():
    text = (ROOT / "rl-distill-scripts/scale_train/run_gemma4_bestckpt_trace_collection.sh").read_text()
    assert text.index("run_split validation ") < text.index("for split in train validation; do")
    assert "--streaming --raw-write-workers" in text


def test_nested_verifier_that_ignores_termination_cannot_hang_shutdown(tmp_path):
    script = tmp_path / "nested_pool.py"
    script.write_text('''
import os, signal, time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from types import SimpleNamespace
import stream_gemma4_distill_traces as stream

def abandoned_verifier():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(120)

def finalize_worker():
    pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    pool.submit(os.getpid).result(timeout=10)
    future = pool.submit(abandoned_verifier)
    try:
        future.result(timeout=0.5)
    except TimeoutError:
        pass
    processes = list(pool._processes.values())
    stream._FINAL_GRADER = SimpleNamespace(_pool=pool)
    stream.close_grader_pool()
    assert stream._FINAL_GRADER._pool is None
    assert all(not process.is_alive() for process in processes)
    return "clean"

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as outer:
        assert outer.submit(finalize_worker).result(timeout=20) == "clean"
    print("nested pool exited")
''')
    result = subprocess.run([sys.executable, str(script)], check=True, capture_output=True,
                            text=True, timeout=30,
                            env={"PATH": os.environ["PATH"], "PYTHONPATH": str(DATA),
                                 "PYTHONDONTWRITEBYTECODE": "1"})  # keep __pycache__ out of the source tree
    assert "nested pool exited" in result.stdout


@pytest.mark.parametrize("has_parquet", [False, True])
def test_restore_skips_raw_only_when_finalized_pair_exists(tmp_path, has_parquet):
    import gemma4_trace_s3 as mirror_module
    import hashlib
    prefix = "traces/train/"
    files = {
        prefix + "traces-train-000000.manifest.json": b"receipt",
        prefix + "raw/shard-000000/row-0000.npz": b"raw complete shard",
        prefix + "raw/shard-000001/row-0000.npz": b"raw incomplete shard",
    }
    if has_parquet:
        files[prefix + "traces-train-000000.parquet"] = b"finalized parquet"
    class Client:
        def get_paginator(self, name):
            # Deliberately put raw files and final manifests on different pages.
            return SimpleNamespace(paginate=lambda **kw: [
                {"Contents": [{"Key": key, "Size": len(value)}]}
                for key, value in sorted(files.items())])
        def download_file(self, bucket, key, destination, **kw):
            Path(destination).write_bytes(files[key])
        def head_object(self, **kw):
            return {"Metadata": {"sha256": hashlib.sha256(files[kw["Key"]]).hexdigest()}}
    mirror = object.__new__(mirror_module.TraceS3Mirror)
    mirror.client, mirror.transfer_config = Client(), None
    mirror.location = mirror_module.S3Location("bucket", prefix.rstrip("/"))
    mirror.restore_directory(tmp_path, skip_finalized_raw=True)
    assert (tmp_path / "raw/shard-000001/row-0000.npz").exists()
    assert (tmp_path / "raw/shard-000000/row-0000.npz").exists() == (not has_parquet)
