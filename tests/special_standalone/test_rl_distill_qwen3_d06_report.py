"""Scientific-report boundaries: checkpoint selection and validation vs pass@k."""
import importlib.util
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "rl-distill-scripts/analysis/qwen3_distilled_1p7b_report.py"
spec = importlib.util.spec_from_file_location("d06_report", SOURCE)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def test_raw_peak_includes_initialization_and_does_not_apply_early_stop_threshold():
    history = [{"_step": 0, report.VAL: 0.34}, {"_step": 10, report.VAL: 0.342},
               {"_step": 20, report.VAL: 0.342}, {"_step": 30, report.VAL: 0.33}]
    result = report.validation_summary(history)
    assert result["best_step"] == 10  # A 0.2-point gain, below the ES 0.5-point threshold.
    assert result["best_accuracy_pct"] == pytest.approx(34.2)
    assert result["latest_step"] == 30
    history[0][report.VAL] = 0.35
    assert report.validation_summary(history)["best_step"] == 0


@pytest.mark.parametrize("history", [
    [{"_step": 0, report.VAL: float("nan")}],
    [{"_step": 10, report.VAL: 0.2}, {"_step": 10, report.VAL: 0.3}],
])
def test_invalid_or_conflicting_validation_is_rejected(history):
    with pytest.raises(ValueError):
        report.validation_summary(history)


def valid_eval():
    return {"band": "easy", "questions": 300, "n": 32, "source": "exact-step-170",
            "pass_at_k": {str(k): v for k, v in zip((1, 2, 4, 8, 16, 32), (10, 18, 30, 45, 60, 75))},
            "own_nll": {"tokens": 100000, "sequences": 2400, "nll_per_token": 2.3},
            "mean_response_len": 1000, "trunc_frac": 0.02}


def test_passk_units_remain_percent_and_checkpoint_identity_is_required():
    kwargs = dict(band="easy", label="best", source_uri="s3://summary", expected_source="exact-step-170")
    row = report.evaluation_row(valid_eval(), **kwargs)
    assert row["pass_at_k_pct"]["1"] == 10
    assert row["pass_at_k_pct"]["32"] == 75
    bad = valid_eval()
    bad["source"] = "different-checkpoint"
    with pytest.raises(ValueError, match="checkpoint"):
        report.evaluation_row(bad, **kwargs)


def test_validation_cannot_fill_missing_offline_evaluations():
    plan = {"runs": [{"id": "rl-easy", "arm": "rl", "difficulty": "easy"}]}
    cache = {"runs": {"rl-easy": {"state": "finished", "history": [{"_step": 10, report.VAL: 0.7}]}}}
    status = {"observed_at": "now", "runs": [{"id": "rl-easy", "status": "IN_PROGRESS", "job_id": "live-job"}]}
    ledger = report.build_ledger(plan, cache, status, {"runs": []})
    assert ledger["runs"][0]["validation"]["best_accuracy_pct"] == 70
    assert ledger["runs"][0]["job_status"] == "IN_PROGRESS"
    assert ledger["evaluations"] == []
    assert ledger["runs"][0]["last_logged_training_step"] is None


def test_missing_or_nonmonotone_passk_is_not_reported():
    kwargs = dict(band="easy", label="best", source_uri="s3://summary")
    summary = valid_eval()
    summary["pass_at_k"]["32"] = 5
    with pytest.raises(ValueError, match="pass@k"):
        report.evaluation_row(summary, **kwargs)
    with pytest.raises(ValueError):
        report.evaluation_row({"band": "easy", report.VAL: 0.7}, **kwargs)
