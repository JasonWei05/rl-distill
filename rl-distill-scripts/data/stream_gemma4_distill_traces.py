"""Continuous trace generation with durable, ungraded outputs and a CPU finalizer.

Raw responses are atomically saved and mirrored in background threads. No grading,
rank extraction, parquet conversion or trace validation runs in the GPU loop.
Final parquet shards keep the original identities, row order and sampling seeds.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gemma4_distill_trace_schema import (
    TOPK_WIDTH, TraceValidationError, derive_sampling_seed, normalized_decode,
    parquet_manifest_path, sha256_file,
)


def raw_path(root, shard, row):
    return Path(root) / "raw" / f"shard-{shard:06d}" / f"row-{row:04d}.npz"


def completed_shard(path, config, shard):
    """Verify an already validated receipt without repeating expensive row checks.

    The full dataset validator still runs after all generation/finalization.
    """
    manifest_path = parquet_manifest_path(path)
    if not path.exists() or not manifest_path.exists():
        return False
    manifest = json.loads(manifest_path.read_text())
    if manifest["generation_config_sha256"] != config["generation_config_sha256"]:
        raise TraceValidationError(f"completed shard belongs to another run: {path}")
    if manifest["shard_id"] != shard or manifest["parquet_sha256"] != sha256_file(path):
        raise TraceValidationError(f"completed shard checksum/identity mismatch: {path}")
    return True


def read_raw_metadata(path, config, shard, row):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
    if (metadata.get("generation_config_sha256") != config["generation_config_sha256"]
            or metadata.get("shard_id") != shard or metadata.get("row_within_shard") != row
            or metadata.get("raw_version") != 1):
        raise TraceValidationError(f"raw response identity mismatch: {path}")
    return metadata


def write_raw(path, request, output, shard, row, config, timestamp, mirror, root):
    """Store primitive arrays, without constructing per-token Logprob objects.

    float32 preserves vLLM's GPU logprobs; final parquet uses the existing float16
    top-k schema. Do not serialize decoded alternative tokens: they are unused.
    """
    if len(output.outputs) != 1 or list(output.prompt_token_ids) != request.prompt_token_ids:
        raise TraceValidationError("raw completion count/prompt mismatch")
    completion = output.outputs[0]
    flat = completion.logprobs
    if flat is None or not hasattr(flat, "start_indices"):
        raise TraceValidationError("streaming requires vLLM FlatLogprobs")
    metadata = {
        "raw_version": 1, "generation_config_sha256": config["generation_config_sha256"],
        "shard_id": shard, "row_within_shard": row, "request": asdict(request),
        "finish_reason": completion.finish_reason, "stop_reason": completion.stop_reason,
        "text": completion.text, "generation_timestamp": timestamp,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=".raw-", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez(handle, metadata=np.asarray(json.dumps(metadata)),
                     response_ids=np.asarray(completion.token_ids, dtype=np.int32),
                     start=np.asarray(flat.start_indices, dtype=np.int64),
                     end=np.asarray(flat.end_indices, dtype=np.int64),
                     token_ids=np.asarray(flat.token_ids, dtype=np.int32),
                     logprobs=np.asarray(flat.logprobs, dtype=np.float32),
                     ranks=np.asarray(flat.ranks, dtype=np.int32))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        if mirror is not None:
            mirror.upload_file(path, root=root)
    finally:
        temporary.unlink(missing_ok=True)
    return len(completion.token_ids)


class RawWriter:
    """Bound retained completion memory and propagate every persistence failure."""

    def __init__(self, workers, backlog):
        if workers < 1 or backlog < 1:
            raise ValueError("raw writer workers/backlog must be positive")
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.pending = deque()
        self.backlog = backlog
        self.saved = 0
        self.tokens = 0
        self.backpressure_s = 0.0

    def reap(self, *, wait=False):
        while self.pending and (wait or self.pending[0].done()):
            self.tokens += self.pending.popleft().result()
            self.saved += 1

    def submit(self, *args):
        self.reap()
        if len(self.pending) >= self.backlog:
            start = time.monotonic()
            self.tokens += self.pending.popleft().result()
            self.saved += 1
            self.backpressure_s += time.monotonic() - start
        self.pending.append(self.pool.submit(write_raw, *args))

    def close(self):
        try:
            self.reap(wait=True)
        finally:
            self.pool.shutdown(wait=True)


def continuously_refill(engine, requests, submit, persist, limit, report):
    """Refill before persistence; a long request never gates the next shard."""
    if limit < 1:
        raise ValueError("inflight limit must be positive")
    requests = iter(requests)
    active = {}
    exhausted = False
    finished = 0

    def refill():
        nonlocal exhausted
        while len(active) < limit and not exhausted:
            try:
                item = next(requests)
            except StopIteration:
                exhausted = True
                break
            request_id = submit(item)
            if request_id in active:
                raise RuntimeError(f"duplicate submitted request ID: {request_id}")
            active[request_id] = item

    refill()
    while active:
        done = []
        for output in engine.step():
            if output.finished:
                if output.request_id not in active:
                    raise RuntimeError(f"unexpected completed request ID: {output.request_id}")
                done.append((active.pop(output.request_id), output))
        refill()
        for item, output in done:
            persist(item, output)
            finished += 1
        report(finished, len(active), exhausted)
    return finished


def run_streaming_generation(args, llm, SamplingParams, tokenizer, prompts, template, config, mirror):
    from vllm.sampling_params import RequestOutputKind
    import generate_gemma4_distill_traces as gen

    root = Path(args.output_dir)
    semantic = config["semantic_config"]
    todo = []
    reused_shards = reused_raw = 0
    for shard in range(semantic["total_shards"]):
        if shard % args.num_workers != args.worker_id:
            continue
        if completed_shard(root / gen._shard_filename(args.split, shard), config, shard):
            reused_shards += 1
            continue
        if args.max_shards > 0 and len(todo) >= args.max_shards:
            break
        todo.append(shard)

    # Prepare only cheap prompt/seed metadata before starting the GPU loop.
    # Validate raw provenance here, so restoration never stalls active decoding.
    requests = []
    for shard in todo:
        start = shard * args.prompts_per_shard
        for local_prompt, source in enumerate(prompts[start:start + args.prompts_per_shard]):
            prompt_ids = gen._render_prompt(tokenizer, source.messages, template)
            if len(prompt_ids) > args.max_prompt_tokens:
                raise TraceValidationError("prompt exceeds the unchanged token contract")
            for sample in range(args.samples_per_question):
                row = local_prompt * args.samples_per_question + sample
                seed = derive_sampling_seed(args.global_seed, args.split, source.source_uid, sample)
                request = gen.PreparedRequest(source, sample, seed, prompt_ids)
                path = raw_path(root, shard, row)
                if path.exists():
                    metadata = read_raw_metadata(path, config, shard, row)
                    if metadata["request"] != asdict(request):
                        raise TraceValidationError(f"raw response source/seed mismatch: {path}")
                    # Retry interrupted uploads before skipping a locally persisted response.
                    if mirror is not None:
                        mirror.upload_file(path, root=root)
                    reused_raw += 1
                    continue
                requests.append((shard, row, request))

    writer = RawWriter(args.raw_write_workers, args.raw_write_backlog)
    start_time = last_report = time.monotonic()
    print(f"TRACE_STREAM_START split={args.split} worker={args.worker_id} pending={len(requests)} "
          f"reused_shards={reused_shards} reused_raw={reused_raw} inflight={args.max_num_seqs} "
          "grading=deferred flat_logprobs=true alternative_token_decoding=false", flush=True)

    def submit(item):
        shard, row, request = item
        params = gen._sampling_params(SamplingParams, semantic["sampling"], request.sampling_seed)
        params.output_kind = RequestOutputKind.FINAL_ONLY
        params.flat_logprobs = True
        request_id = f"trace-{args.split}-{shard}-{row}"
        prompt = llm._preprocess_cmpl_one({"prompt_token_ids": request.prompt_token_ids})
        internal_id = llm.llm_engine.add_request(request_id, prompt, params)
        # Alternative-token strings are not part of our trace schema. Preserve
        # the separate response detokenizer, including all original string stops.
        state = llm.llm_engine.output_processor.request_states[internal_id]
        state.logprobs_processor.tokenizer = None
        return request_id

    def persist(item, output):
        shard, row, request = item
        writer.submit(raw_path(root, shard, row), request, output, shard, row,
                      config, gen.utc_now(), mirror, root)

    def report(finished, active, exhausted):
        nonlocal last_report
        writer.reap()
        now = time.monotonic()
        if now - last_report >= 60:
            print(f"TRACE_STREAM_PROGRESS split={args.split} worker={args.worker_id} "
                  f"finished={finished}/{len(requests)} saved={writer.saved} active={active} "
                  f"draining={exhausted} saved_tokens={writer.tokens} "
                  f"saved_tok_s={writer.tokens / max(now-start_time, 1):.0f} "
                  f"write_backpressure_s={writer.backpressure_s:.2f}", flush=True)
            last_report = now

    try:
        finished = continuously_refill(llm.llm_engine, requests, submit, persist,
                                      args.max_num_seqs, report)
    finally:
        writer.close()
    print(f"TRACE_STREAM_DONE split={args.split} worker={args.worker_id} generated={finished} "
          f"saved={writer.saved} tokens={writer.tokens} elapsed_s={time.monotonic()-start_time:.1f} "
          f"write_backpressure_s={writer.backpressure_s:.2f}", flush=True)


def unpack_topk(archive):
    """Validate vLLM's sampled-first + ranks 1..128 flat format, then slice it."""
    response = archive["response_ids"]
    n = len(response)
    width = TOPK_WIDTH + 1
    if n == 0:
        raise TraceValidationError("empty raw response")
    starts, ends = archive["start"], archive["end"]
    if not (np.array_equal(starts, np.arange(n) * width)
            and np.array_equal(ends, (np.arange(n) + 1) * width)):
        raise TraceValidationError("unexpected flat logprob position boundaries")
    ids = archive["token_ids"].reshape(n, width)
    probs = archive["logprobs"].reshape(n, width)
    ranks = archive["ranks"].reshape(n, width)
    if (not np.array_equal(ids[:, 0], response)
            or not np.all(ranks[:, 1:] == np.arange(1, width))
            or not np.isfinite(probs).all()):
        raise TraceValidationError("raw sampled token, ranks or logprobs are invalid")
    if np.any(np.diff(probs[:, 1:], axis=1) > 1e-6):
        raise TraceValidationError("raw top-k probabilities are not rank ordered")
    matched = ids[:, 1:] == response[:, None]
    if np.any(matched & (np.abs(probs[:, 1:] - probs[:, :1]) > 1e-6)):
        raise TraceValidationError("raw sampled and ranked logprobs disagree")
    return ids[:, 1:].tolist(), probs[:, 1:].tolist(), probs[:, 0].tolist()


_FINAL_TOKENIZER = _FINAL_GRADER = None
_FINAL_PROMPTS = {}


def init_finalizer(model):
    global _FINAL_TOKENIZER, _FINAL_GRADER
    from transformers import AutoTokenizer
    import generate_gemma4_distill_traces as gen
    _FINAL_TOKENIZER = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    _FINAL_GRADER = gen._load_grader()


def close_grader_pool():
    """Stop this worker's nested verifier pool after its shard is durable.

    math_verify's future timeout does not cancel the running verifier. Leaving
    that pool alive can hang the outer finalizer pool at interpreter shutdown.
    All requested scores have returned before this cleanup; only abandoned
    verifier work and idle processes remain.
    """
    pool = getattr(_FINAL_GRADER, "_pool", None)
    if pool is None:
        return
    _FINAL_GRADER._pool = None
    processes = list((pool._processes or {}).values())
    manager = pool._executor_manager_thread
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join(timeout=2)
    pool.shutdown(wait=False, cancel_futures=True)
    if manager is not None:
        manager.join(timeout=10)
        if manager.is_alive():
            # Do not leave this finalizer process hanging at interpreter exit.
            # Its already-published shard will be reused on the supervisor retry.
            print("ERROR: verifier manager did not stop after terminating its workers", flush=True)
            os._exit(2)


def finalize_shard(task):
    try:
        return _finalize_shard(task)
    finally:
        close_grader_pool()


def _finalize_shard(task):
    import generate_gemma4_distill_traces as gen
    root_string, shard, mirror_uri = task
    root = Path(root_string)
    config = json.loads((root / "run_config.json").read_text())
    semantic = config["semantic_config"]
    path = root / gen._shard_filename(semantic["split"], shard)
    from gemma4_trace_s3 import TraceS3Mirror
    mirror = TraceS3Mirror(mirror_uri) if mirror_uri else None
    with gen.file_lock(root / f".{path.name}.lock"):
        if completed_shard(path, config, shard):
            # A previous finalizer could have died after publishing locally.
            if mirror is not None:
                mirror.upload_shard(path, root=root)
            return shard
        source_path = config["input_parquet"]
        if source_path not in _FINAL_PROMPTS:
            if sha256_file(source_path) != semantic["source_dataset_sha256"]:
                raise TraceValidationError("finalizer source dataset checksum mismatch")
            _FINAL_PROMPTS[source_path] = gen.load_unique_source_prompts(source_path)[0]
        prompts = _FINAL_PROMPTS[source_path]
        start = shard * semantic["prompts_per_shard"]
        end = min(start + semantic["prompts_per_shard"], semantic["unique_question_count"])
        expected_rows = (end - start) * semantic["samples_per_question"]
        records = []
        for row in range(expected_rows):
            raw = raw_path(root, shard, row)
            metadata = read_raw_metadata(raw, config, shard, row)
            with np.load(raw, allow_pickle=False) as archive:
                topk = unpack_topk(archive)
                ids = archive["response_ids"].tolist()
            request_dict = metadata["request"]
            request = gen.PreparedRequest(gen.SourcePrompt(**request_dict["source"]),
                                          request_dict["sample_index"], request_dict["sampling_seed"],
                                          request_dict["prompt_token_ids"])
            if (request.source != prompts[start + row // semantic["samples_per_question"]]
                    or request.sample_index != row % semantic["samples_per_question"]
                    or request.sampling_seed != derive_sampling_seed(semantic["global_seed"], semantic["split"],
                                                                      request.source.source_uid, request.sample_index)):
                raise TraceValidationError("raw source row or sampling seed mismatch")
            text = normalized_decode(_FINAL_TOKENIZER, ids)
            output = SimpleNamespace(prompt_token_ids=request.prompt_token_ids, outputs=[SimpleNamespace(
                token_ids=ids, logprobs=None, text=metadata["text"], finish_reason=metadata["finish_reason"],
                stop_reason=metadata["stop_reason"])])
            records.append(gen.build_trace_record(
                request=request, output=output, shard_id=shard, row_within_shard=row,
                run_config=config, tokenizer=_FINAL_TOKENIZER,
                strict_grade=float(_FINAL_GRADER.compute_score(text, request.source.gold_answer)),
                strict_prediction=str(_FINAL_GRADER.extract_prediction(text)),
                generation_timestamp=metadata["generation_timestamp"], precomputed_topk=topk))
        gen._write_validated_shard(records, parquet_path=path, shard_id=shard,
                                  prompt_start=start, prompt_end=end, run_config=config,
                                  tokenizer=_FINAL_TOKENIZER, row_group_rows=semantic["row_group_rows"])
        if mirror is not None:
            mirror.upload_shard(path, root=root)
    print(f"TRACE_FINALIZED split={semantic['split']} shard={shard} rows={expected_rows}", flush=True)
    return shard


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tokenizer-model", required=True)
    parser.add_argument("--s3-mirror-uri")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    config = json.loads((args.root / "run_config.json").read_text())
    tasks = [(str(args.root), shard, args.s3_mirror_uri)
             for shard in range(config["semantic_config"]["total_shards"])]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_finalizer, initargs=(args.tokenizer_model,)) as pool:
        for _ in pool.map(finalize_shard, tasks, chunksize=1):
            pass
    print(f"TRACE_FINALIZATION_DONE root={args.root} shards={len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
