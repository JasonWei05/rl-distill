#!/usr/bin/env python3
"""Reconstruct shared 0.6B->1.7B initialization FLOPs from the recorded batches.

Read only prompt_length/response_length columns from S3 parquet files. Replay
the seeded sampler and require exact agreement with every logged token count
before publishing the initial-distillation cost. Never load model weights.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np

from qwen3_d06_flops import GRID, load_model_config, model_constants
from qwen3_distilled_1p7b_report import ROOT, now, write_json

TRACE_PREFIX = "genai/rl-distill/qwen3-0p6b-base-traces-topk128-v1/q0p6b-base-all/"
VIEW_PREFIX = "genai/rl-distill/gemma4-distill-views-v2/q0p6b-base-all/"
WANDB_PATH = "rl-distill/qwen3-0p6b-base-distill-v1/l707orhp"
TEACHER_CONFIG = "https://huggingface.co/Qwen/Qwen3-0.6B-Base/resolve/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/config.json"


def read_metadata(refresh=False):
    import boto3
    import wandb
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    s3 = boto3.Session(profile_name="ml-worker").client("s3")
    for prefix, filename, local in [
        (TRACE_PREFIX, "dataset_index.json", "common_dataset_index.json"),
        (TRACE_PREFIX, "COMPLETE.json", "common_COMPLETE.json"),
        (VIEW_PREFIX, "dataset_index.json", "common_view_dataset_index.json"),
        (VIEW_PREFIX, "COMPLETE.json", "common_view_COMPLETE.json"),
    ]:
        path = GRID / local
        if refresh or not path.exists():
            raw = s3.get_object(Bucket="scale-ml", Key=prefix+filename)["Body"].read()
            write_json(path, json.loads(raw))
    path = GRID / "common_training_history.json"
    if refresh or not path.exists():
        remote = wandb.Api(timeout=60).run(WANDB_PATH)
        keys = ["train_files", "max_length", "train_batch_size", "shuffle", "seed", "max_train_samples",
                "validated_dataset_index_sha256", "validated_file_list_sha256"]
        config = {k: remote.config.get("data", {}).get(k) for k in keys}
        rows = {}
        for key in ["train/global_tokens", "full_vocab_kl/active_tokens"]:
            for row in remote.history(keys=[key], samples=100000, pandas=False):
                rows.setdefault(int(row["_step"]), {"_step": int(row["_step"])})[key] = row[key]
        write_json(path, {"wandb_path": WANDB_PATH, "config": config, "trainer_seed": remote.config["trainer"]["seed"],
                          "history": [rows[s] for s in sorted(rows)]})
    training = json.loads(path.read_text())
    view = json.loads((GRID / "common_view_dataset_index.json").read_text())
    complete = json.loads((GRID / "common_view_COMPLETE.json").read_text())
    source = json.loads((GRID / "common_dataset_index.json").read_text())
    source_complete = json.loads((GRID / "common_COMPLETE.json").read_text())
    if (view["dataset_index_sha256"] != complete["dataset_index_sha256"]
            or view["dataset_index_sha256"] != training["config"]["validated_dataset_index_sha256"]
            or source["dataset_index_sha256"] != complete["source_dataset_index_sha256"]
            or source["dataset_index_sha256"] != source_complete["dataset_index_sha256"]):
        raise ValueError("dataset/receipt/training identity mismatch")
    files = view["splits"]["train"]["parquet_files"]
    if [p.split("/train/")[-1] for p in training["config"]["train_files"]] != [p.removeprefix("train/") for p in files]:
        raise ValueError("dataset file order differs from the recorded training order")
    if (training["config"]["max_length"] != 12288 or training["config"]["train_batch_size"] != 128
            or training["trainer_seed"] != 42 or not training["config"]["shuffle"]):
        raise ValueError("unexpected initial-distillation recipe")
    if view["samples_per_question"]["train"] != 8 or view["splits"]["train"]["question_count"] != 9000:
        raise ValueError("unexpected trace multiplicity for prompt-prefill sharing")
    return training, view


def read_lengths(view, refresh=False):
    cache = GRID / "common_lengths.npz"
    if cache.exists() and not refresh:
        with np.load(cache, allow_pickle=False) as saved:
            if str(saved["dataset_sha256"]) != view["dataset_index_sha256"]:
                raise ValueError("length-cache dataset identity mismatch")
            return saved["prompt"], saved["response"]
    import boto3
    import pyarrow.fs as fs
    import pyarrow.parquet as pq

    credentials = boto3.Session(profile_name="ml-worker").get_credentials().get_frozen_credentials()
    remote = fs.S3FileSystem(access_key=credentials.access_key, secret_key=credentials.secret_key,
                             session_token=credentials.token, region="us-west-2", connect_timeout=10, request_timeout=30)
    shards = view["splits"]["train"]["shards"]

    def read(shard):
        path = "scale-ml/" + VIEW_PREFIX + shard["path"]
        if remote.get_file_info(path).size != shard["size_bytes"]:
            raise ValueError("parquet size differs from the completed view manifest")
        parquet = pq.ParquetFile(path, filesystem=remote)
        # Column projection avoids downloading teacher top-128 logits or text.
        table = parquet.read(columns=["prompt_length", "response_length"], use_threads=False)
        if len(table) != shard["rows"]:
            raise ValueError("parquet row count differs from manifest")
        return np.array(table["prompt_length"], dtype=np.int64), np.array(table["response_length"], dtype=np.int64)

    parts = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, pair in enumerate(pool.map(read, shards), 1):
            parts.append(pair)
            if i % 200 == 0 or i == len(shards):
                print(f"Read length columns: {i}/{len(shards)} shards", flush=True)
    p, r = (np.concatenate([part[i] for part in parts]) for i in (0, 1))
    stats = view["splits"]["train"]["stats"]
    if len(p) != 72000 or p.sum() != stats["prompt_token_count"] or r.sum() != stats["response_token_count"]:
        raise ValueError("length totals disagree with the completed dataset")
    if np.any(p <= 0) or np.any(r <= 0) or np.any(p+r > 12288):
        raise ValueError("invalid/truncated lengths require a different reconstruction")
    temp = cache.with_suffix(".tmp.npz")
    np.savez_compressed(temp, prompt=p, response=r, dataset_sha256=view["dataset_index_sha256"])
    temp.replace(cache)
    return p, r


def reconstruct(p, r, training, student, teacher):
    import torch

    history = {row["_step"]: row for row in training["history"]}
    if not set(range(1, 1001)) <= history.keys():
        raise ValueError("initial training history is incomplete")
    per_epoch = len(p) // 128
    ledger, permutation = [], None
    training_flops = 0.0
    for step in range(1, 1001):
        epoch, index = divmod(step-1, per_epoch)
        if index == 0:
            generator = torch.Generator().manual_seed(42+epoch)
            permutation = torch.randperm(len(p), generator=generator).numpy()
        batch = permutation[index*128:(index+1)*128]
        bp, br = p[batch], r[batch]
        total_tokens, response_tokens = int((bp+br).sum()), int(br.sum())
        row = history[step]
        if total_tokens != row["train/global_tokens"] or response_tokens != row["full_vocab_kl/active_tokens"]:
            raise ValueError(f"sampler replay disagrees with logged tokens at step {step}: predicted={total_tokens}/{response_tokens}, logged={row['train/global_tokens']}/{row['full_vocab_kl/active_tokens']}")
        linear = 6 * (student["block_matmul_parameters"] * int(bp.sum()) + student["response_matmul_parameters"] * response_tokens)
        attention = 6 * student["attention_width"] * int(((bp+br)**2).sum())
        training_flops += linear + attention
        ledger.append({"step": step, "prompt_tokens": int(bp.sum()), "response_tokens": response_tokens,
                       "linear_flops": linear, "attention_flops": attention, "cumulative_flops": training_flops})
    # All 9,000 source questions have eight samples and identical prompt lengths.
    generation_linear = 2 * (teacher["block_matmul_parameters"] * int(p.sum())/8
                             + teacher["response_matmul_parameters"] * int(r.sum()))
    generation_attention = 2 * teacher["attention_width"] * (int((p**2).sum())/8 + int(((p+r)**2-p**2).sum()))
    generation = generation_linear + generation_attention
    return {"steps": ledger, "trace_generation_flops": generation, "student_training_flops": training_flops,
            "total_flops": generation+training_flops, "verified_training_steps": 1000,
            "trace_responses": len(p), "trace_response_tokens": int(r.sum()),
            "trace_prompt_tokens_before_sharing": int(p.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    training, view = read_metadata(args.refresh)
    p, r = read_lengths(view, args.refresh)
    student = load_model_config()
    teacher_path = GRID / "flops_0p6b_config.json"
    if not teacher_path.exists():
        with urllib.request.urlopen(TEACHER_CONFIG, timeout=30) as response:
            raw = response.read()
        write_json(teacher_path, {"source": TEACHER_CONFIG, "sha256": hashlib.sha256(raw).hexdigest(), "config": json.loads(raw)})
    teacher = json.loads(teacher_path.read_text())
    result = reconstruct(p, r, training, model_constants(student["config"]), model_constants(teacher["config"]))
    result.update(generated_at=now(), method="d06_initial_distillation_v1", wandb_path=WANDB_PATH,
                  dataset_sha256=view["dataset_index_sha256"], student_config_sha256=student["sha256"],
                  teacher_config_sha256=teacher["sha256"],
                  notes=["Same essential-FLOP convention as RL/OPD phases; exact replayed batch lengths.",
                         "One prompt prefill per source question; 72,000 training responses counted.",
                         "Validation traces/evaluations, retries, padding, checkpoint recompute, I/O and pretraining are excluded.",
                         "This is a shared initialization cost; report separately to avoid double counting across the six experiments."])
    write_json(GRID / "initial_flops.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ["steps", "notes"]}), flush=True)


if __name__ == "__main__":
    main()
