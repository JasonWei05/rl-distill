#!/usr/bin/env python3
"""Build EvoLM's SFT set in LLaMA-Factory alpaca format (the repo's scripts/make_dataset/make_sft_dataset.py is not published).

`sampled500k_first100k_qwen7b` = ZhentingNLP/mathaug-disjoint split sampled_500k_balanced_first_100k, instruction = problem,
output = qwen_7B_solution (Qwen2.5-Math-7B-Instruct, paper App. B.2.3). Rows keep the split's order; the HF Trainer sampler
(seed 42) shuffles. Writes <out-dir>/<name>.json and <out-dir>/dataset_info.json, so LLaMA-Factory runs with dataset_dir=<out-dir>.

    python make_sft_dataset.py --out-dir /tmp/evolm_sft_data
"""
import argparse
import json
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--split", default="sampled_500k_balanced_first_100k")
    ap.add_argument("--name", default="sampled500k_first100k_qwen7b")
    ap.add_argument("--response-column", default="qwen_7B_solution")
    args = ap.parse_args()
    ds = load_dataset("ZhentingNLP/mathaug-disjoint", split=args.split)
    rows = [{"instruction": r["problem"], "input": "", "output": r[args.response_column]} for r in ds]
    assert all(r["instruction"] and r["output"] for r in rows), "empty problem or response"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.name}.json").write_text(json.dumps(rows, ensure_ascii=False))
    (args.out_dir / "dataset_info.json").write_text(json.dumps({args.name: {"file_name": f"{args.name}.json"}}, indent=2))
    print(f"SFT_DATA {args.name}: {len(rows)} rows from {args.split}:{args.response_column} -> {args.out_dir}")


if __name__ == "__main__":
    main()
