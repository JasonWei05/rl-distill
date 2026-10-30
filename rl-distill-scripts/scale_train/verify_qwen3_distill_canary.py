"""Verify a one-step off-policy distillation before starting the production fit."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


def training_metrics(log: str) -> dict[str, float]:
    lines = [line for line in log.splitlines() if re.search(r"\bstep:1\b", line)]
    train_lines = [line for line in lines if "train/loss:" in line]
    if not train_lines:
        raise ValueError("canary has no completed step-1 training metrics")
    metrics = {}
    for key in (
        "train/loss",
        "train/grad_norm",
        "train/lr",
        "full_vocab_kl/mean",
        "full_vocab_kl/active_tokens",
        "full_vocab_kl/top_k",
    ):
        match = re.search(re.escape(key) + r":(?:np\.float\d+\()?([^\s)]+)", train_lines[-1])
        if match is None:
            raise ValueError(f"canary is missing {key}")
        value = float(match[1])
        if not math.isfinite(value):
            raise ValueError(f"canary has nonfinite {key}")
        metrics[key] = value
    for key in ("train/grad_norm", "train/lr", "full_vocab_kl/active_tokens"):
        if metrics[key] <= 0:
            raise ValueError(f"canary requires positive {key}")
    if metrics["full_vocab_kl/top_k"] != 128:
        raise ValueError("canary did not use top-128 distillation")
    validation = [line for line in lines if "val/loss:" in line]
    if not validation:
        raise ValueError("canary has no step-1 validation")
    match = re.search(r"val/loss:(?:np\.float\d+\()?([^\s)]+)", validation[-1])
    metrics["val/loss"] = float(match[1])
    if not math.isfinite(metrics["val/loss"]):
        raise ValueError("canary has nonfinite validation loss")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--s3-uri", required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = training_metrics(args.log.read_text())

    import boto3

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from full_checkpoint_s3 import _manifest_file_sizes, _split_s3_uri, _verify_remote_checkpoint_step

    client = boto3.client("s3")
    bucket, prefix = _split_s3_uri(args.s3_uri)
    manifest = _verify_remote_checkpoint_step(client, bucket, prefix, 1, expected_world_size=args.world_size)
    if manifest["layout"] != "sft_spmd":
        raise ValueError("canary must have a complete SFT checkpoint")
    files = _manifest_file_sizes(manifest)
    if not any(name.startswith("huggingface/") and name.endswith(".safetensors") for name in files):
        raise ValueError("canary checkpoint has no HF model weights")
    receipt = json.loads(client.get_object(Bucket=bucket, Key=f"{prefix}/run_complete.json")["Body"].read())
    if receipt.get("checkpoint_step") != 1 or receipt.get("remote_checkpoint_s3_uri") != args.s3_uri:
        raise ValueError("canary run receipt does not match its checkpoint")
    result = {
        "status": "passed",
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "s3_uri": args.s3_uri,
        "world_size": args.world_size,
        "verified_checkpoint_files": manifest["file_count"],
        "metrics": metrics,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("DISTILL_CANARY_VERIFIED " + json.dumps(result))


if __name__ == "__main__":
    main()
