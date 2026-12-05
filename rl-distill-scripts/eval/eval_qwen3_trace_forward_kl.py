"""Teacher top-128 + tail forward KL on every held-out teacher response.

Reports token-weighted and question-weighted means, separately for each band.
This is the same coarsened-vocabulary objective as training, in nats/token;
it is not an exact full-vocabulary KL or an on-student-trajectory reverse KL.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full_vocab_kl_loss import FullVocabKLLoss


def load_student(model_path, device="cuda"):
    # The distillation environment provides PyTorch SDPA, without requiring the
    # separate flash-attn package. Keep the same causal attention semantics.
    return AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval().requires_grad_(False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=128)
    args = p.parse_args()
    roster = {}
    files = []
    source_indexes = {}
    for component in ("emh", "very_hard"):
        root = args.work / "sources" / component
        index = json.loads((root / "dataset_index.json").read_text())
        source_indexes[component] = index["dataset_index_sha256"]
        for source in (root / "source").glob("*val*.parquet"):
            for row in pq.read_table(source, columns=["uid", "extra_info"]).to_pylist():
                uid, band = row["uid"], row["extra_info"]["difficulty_band"]
                if uid in roster:
                    raise ValueError("Repeated validation UID")
                roster[uid] = band
        files.extend(root / name for name in index["splits"]["validation"]["parquet_files"])
    assert len(roster) == 1200
    progress = args.output.with_suffix(".rows.jsonl")
    metadata = {"model": args.model, "source_indexes": source_indexes, "metric": "forward_kl_top128_tail_nats_per_token"}
    meta_path = args.output.with_suffix(".meta.json")
    if meta_path.exists():
        assert json.loads(meta_path.read_text()) == metadata, "KL resume identity mismatch"
    else:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(metadata))
    records = [json.loads(line) for line in progress.read_text().splitlines()] if progress.exists() else []
    seen = {r["uid"] for r in records}
    assert len(seen) == len(records) and seen <= roster.keys()
    model = load_student(args.model)
    with progress.open("a") as out, torch.inference_mode():
        for file in files:
            parquet = pq.ParquetFile(file)
            for batch in parquet.iter_batches(batch_size=1, columns=["source_uid", "input_ids", "response_mask",
                    "teacher_topk_token_ids", "teacher_topk_logprobs"]):
                row = batch.to_pylist()[0]
                uid = row["source_uid"]
                if uid in seen:
                    continue
                assert uid in roster
                ids = torch.tensor([row["input_ids"]], dtype=torch.long, device="cuda")
                mask = torch.tensor(row["response_mask"], dtype=torch.bool, device="cuda")
                positions = mask.nonzero().flatten() - 1
                assert positions.numel() and int(positions.min()) >= 0
                hidden = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state[0]
                hidden = hidden[positions]
                top_ids = torch.tensor(np.asarray(row["teacher_topk_token_ids"]), dtype=torch.long, device="cuda")
                top_lp = torch.tensor(np.asarray(row["teacher_topk_logprobs"]), dtype=torch.float32, device="cuda")
                assert top_ids.shape == top_lp.shape == (len(positions), 128)
                total, mass = 0.0, 0.0
                for start in range(0, len(positions), args.chunk):
                    logits = model.lm_head(hidden[start:start+args.chunk]).float()
                    tk, lp = top_ids[start:start+args.chunk], top_lp[start:start+args.chunk]
                    denominator = torch.logsumexp(logits, -1, keepdim=True)
                    student_lp = logits.gather(-1, tk) - denominator
                    kl = (lp.exp() * (lp - student_lp)).sum(-1)
                    kl += FullVocabKLLoss._tail_bucket_kl(lp, logits, tk, denominator)
                    if not torch.isfinite(kl).all():
                        raise ValueError(f"Nonfinite KL for {uid}")
                    total += kl.double().sum().item()
                    mass += lp.exp().sum(-1).double().sum().item()
                record = {"uid": uid, "band": roster[uid], "tokens": len(positions),
                          "kl_sum": total, "kl_mean": total / len(positions), "teacher_head_mass_sum": mass}
                out.write(json.dumps(record) + "\n"); out.flush()
                records.append(record); seen.add(uid)
                if len(records) % 25 == 0:
                    print(f"KL_PROGRESS {len(records)}/1200", flush=True)
    assert seen == roster.keys()
    results = {}
    for band in ("easy", "medium", "hard", "very_hard"):
        selected = [r for r in records if r["band"] == band]
        assert len(selected) == 300
        tokens = sum(r["tokens"] for r in selected)
        means = np.array([r["kl_mean"] for r in selected])
        results[band] = {"questions": 300, "samples_per_question": 1, "tokens": tokens,
            "token_mean": sum(r["kl_sum"] for r in selected) / tokens,
            "question_mean": float(means.mean()), "question_standard_error": float(means.std(ddof=1)/np.sqrt(300)),
            "teacher_top128_mass": sum(r["teacher_head_mass_sum"] for r in selected) / tokens}
    args.output.write_text(json.dumps(dict(metadata, results=results), indent=2) + "\n")
    print("KL_COMPLETE", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
