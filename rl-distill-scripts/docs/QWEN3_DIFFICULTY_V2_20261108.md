# DeepScaleR difficulty v2

> **Status:** describes dataset revision `c958fae5` (easy 6-8, medium 4-5, hard 2-3, very hard 1 of 8). The paper uses the layout of revision `252cb245` (Easy 4-8, Medium 2-3, Hard 1, Extreme 0 of 8); see "Dataset pins and band names" in [../README.md](../README.md).

Published dataset: [JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2](https://huggingface.co/datasets/JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2).
Revision: `c958fae5adcca989ce6e6eefbe033dc89b2ee12d`.

The v2 dataset uses the original Qwen3-30B-A3B-Base eight-response scores with
the requested new boundaries. It contains 13,200 question records: 12,000 train
and 1,200 validation. No new teacher sampling or resample filtering is used.

| Band | Original teacher correct / 8 | Eligible pool | Train | Validation |
|---|---:|---:|---:|---:|
| Easy | 6–8 | 6,294 | 3,000 | 300 |
| Medium | 4–5 | 7,565 | 3,000 | 300 |
| Hard | 2–3 | 9,315 | 3,000 | 300 |
| Very hard | 1 | 6,440 | 3,000 | 300 |

Methodology matches the existing dataset: hash-rank all eligible UIDs with
selection seed 42 and take 3,300, then independently hash-rank the selected set
with validation seed 43 to choose 300 validation UIDs. Band names are part of
both hashes. The original 0/8 pool is excluded. The original dataset and
existing training inputs retain their existing definitions and paths.

Source artifacts and teacher/grader provenance are pinned by SHA-256 in the
published manifest. Every output retains the original problem, answer, eight
correctness flags, pass count/rate, teacher revision, prompt information,
sampling settings, band definition, split, seeds and ranks. The published
README documents the construction and exact per-score composition. Builder
and shared helper source are included under `reproduction/` on the Hub.

Local raw dataset:
`/mnt/efs/jasonwei/verl/data/deepscaler_easy_medium_hard_qwen3_30b_a3b_base_10k_v2_20261108`.
The eight Parquets use `<band>/{train,validation}.parquet`.

Internal training inputs are in that directory's `materialized/` subdirectory:
`deepscaler_qwen3_30b_v2_<band>_train.parquet` and
`deepscaler_qwen3_30b_v2_<band>_val300_x16.parquet`.
These append the original teacher instruction exactly once; validation has
300 UIDs × 16 rows, matching the existing RL validation convention. The Hub
validation split contains only the 300 unique question records.

Validation evidence is in `.scale_train_supervisors/dataset-v2-20261108/`:

- `local-verified.json`: independent reimplementation of the deterministic
  selection; checks every row against the original question and grade artifacts.
- `published.json`: Hub publication and pinned revision.
- `hub-verified.json`: downloaded hashes, four loadable configurations, all
  eight splits, complete record/provenance checks and UID disjointness.
- `materialized.json`: internal file hashes, counts and validation multiplicity.

All 13,200 UIDs are unique and disjoint across v2 bands and splits. One inherited
whitespace-normalized text duplicate spans easy train (`deepscaler-1522`) and
easy validation (`deepscaler-2819`). It is recorded in the manifest and audit;
no additional filter alters the requested sampling method. Source deduplication
does not guarantee semantic disjointness. V2 can also overlap v1 training data,
so old-model scores on v2 are not automatically held-out evaluations.

Reproduce from the existing uv-managed environment:

```bash
.venv/bin/python rl-distill-scripts/data/build_deepscaler_qwen3_30b_difficulty_v2.py --output-dir /path/to/new/output
.venv/bin/python .scale_train_supervisors/dataset-v2-20261108/verify_dataset.py --revision c958fae5adcca989ce6e6eefbe033dc89b2ee12d
```

No training jobs were launched for this dataset request.
