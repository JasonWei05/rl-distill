#!/usr/bin/env python3
"""Tokenize parquet text into litdata token chunks exactly as EvoLM's litgpt/scripts/prepare_{finemath,fineweb}.py do (same recipe
class: Llama-2 tokenizer, bos=False, eos=True per document, chunk_size 2049 * 8192), with two fixes to their DataProcessor call:

* every worker's _create_cache rmtree()s the SHARED chunk cache at startup, so a worker that starts late deletes the chunks of
  one that is already writing (deterministic with fewer files than CPUs: their scripts use os.cpu_count() workers). The
  processor's own _cleanup_cache already clears it once before the workers spawn, so the per-worker wipe is dropped;
* num_workers = min(CPUs, files): one parquet file is one work item. CPUs is the container's CFS quota, not os.cpu_count() (a
  1-GPU ScaleTrain pod sees the node's 192 CPUs but is limited to 18: 192 workers ran 18x slower and hung at 57/192 files once
  workers died in its 192 GiB memory limit). The soft open-file limit is raised to the hard one (the parent holds several pipes
  per worker: 192 workers hit "Too many open files" at the pods' default soft limit) and bounds the workers.
* fast_dev_run=False: litdata defaults it to True (DATA_OPTIMIZER_FAST_DEV_RUN=1) and, as isinstance(True, int), keeps w[:True] =
  ONE item per worker, silently dropping every file beyond the first per worker whenever workers < files.

    python prepare_cpt_data.py --input-dir /tmp/evolm_raw/finemath --output-dir /tmp/evolm_data/continued_pretrain/finemath/train \
        --tokenizer-dir /tmp/evolm_tokenizer
"""
import argparse
import os
import resource
import time
from pathlib import Path

from litgpt.litdata.processing import data_processor as dp
from litgpt.scripts.prepare_finemath import FinemathDataRecipe
from litgpt.tokenizer import Tokenizer


_create_cache = dp.BaseWorker._create_cache


def _create_cache_without_wipe(self) -> None:
    """BaseWorker._create_cache minus its shutil.rmtree of the shared chunk dir (workers are forked: the patch is inherited)."""
    rmtree = dp.shutil.rmtree
    dp.shutil.rmtree = lambda *args, **kwargs: None
    try:
        _create_cache(self)
    finally:
        dp.shutil.rmtree = rmtree


def container_cpus() -> int:
    """CPUs this container may use: the cgroup v2 / v1 CFS quota when set, else os.cpu_count()."""
    v2, v1 = Path("/sys/fs/cgroup/cpu.max"), Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    if v2.exists():
        quota, period = v2.read_text().split()
        if quota != "max":
            return max(1, int(quota) // int(period))
    elif v1.exists() and int(v1.read_text()) > 0:
        return max(1, int(v1.read_text()) // int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text()))
    return os.cpu_count()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--chunk-size", type=int, default=2049 * 8192)
    ap.add_argument("--num-workers", type=int, default=0, help="default min(container CPUs, #parquet files)")
    args = ap.parse_args()
    n_files = len(list(args.input_dir.rglob("*.parquet")))
    assert n_files, f"no parquet files under {args.input_dir}"
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    workers = args.num_workers or min(container_cpus(), n_files, max(1, (hard - 256) // 16))
    dp.BaseWorker._create_cache = _create_cache_without_wipe
    # FinemathDataRecipe == FinewebDataRecipe (their two scripts differ only in the class name and worker count)
    recipe = FinemathDataRecipe(tokenizer=Tokenizer(args.tokenizer_dir), chunk_size=args.chunk_size)
    start = time.time()
    dp.DataProcessor(input_dir=str(args.input_dir), output_dir=str(args.output_dir), num_workers=workers, num_downloaders=1,
                     fast_dev_run=False).run(recipe)
    print(f"PREPARE_DONE {args.input_dir} -> {args.output_dir}: {n_files} files, {workers} workers, {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
