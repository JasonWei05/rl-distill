"""Check full initial-pipeline accounting and refusal of mismatched batch logs."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

ANALYSIS = Path(__file__).resolve().parents[2] / "rl-distill-scripts/analysis"
sys.path.insert(0, str(ANALYSIS))
spec = importlib.util.spec_from_file_location("d06_initial", ANALYSIS / "qwen3_d06_initial_flops.py")
initial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(initial)


def fixture():
    p, r = np.full(72000, 2, dtype=np.int64), np.full(72000, 3, dtype=np.int64)
    history = [{"_step": s, "train/global_tokens": 640, "full_vocab_kl/active_tokens": 384} for s in range(1, 1001)]
    model = {"block_matmul_parameters": 30, "response_matmul_parameters": 40, "attention_width": 2}
    return p, r, {"history": history}, model


def test_initial_cost_counts_trace_generation_once_and_all_1000_training_batches():
    p, r, training, model = fixture()
    result = initial.reconstruct(p, r, training, model, model)
    # 9,000 shared prefills *136 +72,000 decodes *324.
    assert result["trace_generation_flops"] == 24552000
    # 1,000 steps *128 sequences *3 forward equivalents *460 FLOPs.
    assert result["student_training_flops"] == 176640000
    assert result["total_flops"] == 201192000
    assert result["verified_training_steps"] == 1000


def test_one_mismatched_logged_batch_rejects_the_entire_reconstruction():
    p, r, training, model = fixture()
    training["history"][7]["full_vocab_kl/active_tokens"] = 385
    with pytest.raises(ValueError, match="step 8"):
        initial.reconstruct(p, r, training, model, model)


def test_incomplete_initial_history_cannot_be_reported_as_full_cost():
    p, r, training, model = fixture()
    training["history"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        initial.reconstruct(p, r, training, model, model)
