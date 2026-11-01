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


def compute_fixture():
    def phase(arm, n, limit=None):
        return {"arm": arm, "band": "easy", "observed_at": "now", "limit": limit,
                "counted_through_step": n,
                "steps": [{"step": s, "cumulative_essential": s * 10.0,
                           "cumulative_all_samples": s * 20.0} for s in range(1, n + 1)]}

    return {
        "runs": [{"id": "rl-easy", "arm": "rl", "band": "easy", "validation": {
            "curve": [{"step": s, "accuracy_pct": 10 + s} for s in (0, 10, 20)]}},
                 {"id": "opd-easy", "arm": "opd", "band": "easy", "validation": {
            "curve": [{"step": s, "accuracy_pct": 10 + s} for s in (0, 10, 20)]}}],
        "references": [{"arm": "original_base_rl", "band": "easy", "validation": {
            "curve": [{"step": s, "accuracy_pct": 30 + s} for s in (0, 10, 20, 30)]}}],
        "compute": {"shared_initial_distillation": {"verified_training_steps": 1000, "total_flops": 1000},
                    "runs": {"rl-easy": phase("rl", 10), "opd-easy": phase("opd", 19),
                             "teacher-easy": phase("rl", 20, limit=20)}},
    }


def test_compute_pairs_exact_steps_and_charges_teacher_only_to_opd():
    curves = {r["id"]: r for r in report.compute_comparison(compute_fixture())}
    rl, opd, teacher = (curves[k] for k in ("rl-easy", "opd-easy", "teacher-easy"))
    assert [p["step"] for p in opd["points"]] == [0, 10]  # No interpolation to step 20.
    assert opd["omitted_validation_steps"] == [20]
    assert rl["points"][-1]["pipeline_essential_flops"] == 1100  # Initialization + RL.
    assert opd["points"][-1]["pipeline_essential_flops"] == 1300  # + full frozen teacher.
    assert opd["points"][-1]["pipeline_all_samples_flops"] == 1600
    assert teacher["points"][-1]["step"] == 20  # Frozen teacher, not later historical validation.
    assert teacher["points"][-1]["pipeline_essential_flops"] == 200  # No extra initialization.
    assert teacher["omitted_validation_steps"] == [30]


def test_incomplete_teacher_or_initial_cost_cannot_supply_pipeline_total():
    ledger = compute_fixture()
    teacher = ledger["compute"]["runs"]["teacher-easy"]
    teacher["steps"].pop()
    teacher["counted_through_step"] = 19
    curves = {r["id"]: r for r in report.compute_comparison(ledger)}
    assert curves["opd-easy"]["points"][-1]["phase_essential_flops"] == 100
    assert curves["opd-easy"]["points"][-1]["pipeline_essential_flops"] is None
    assert curves["rl-easy"]["points"][-1]["pipeline_essential_flops"] == 1100
    ledger["compute"]["shared_initial_distillation"] = None
    assert all(p["pipeline_essential_flops"] is None for r in report.compute_comparison(ledger)
               if r["arm"] in ("rl", "opd") for p in r["points"])


def test_compute_identity_and_contiguous_coverage_are_required():
    ledger = compute_fixture()
    ledger["compute"]["runs"]["opd-easy"]["band"] = "medium"
    with pytest.raises(ValueError, match="identity"):
        report.compute_comparison(ledger)
    ledger = compute_fixture()
    ledger["compute"]["runs"]["rl-easy"]["steps"].pop(3)
    with pytest.raises(ValueError, match="contiguous"):
        report.compute_comparison(ledger)


def test_original_base_opd_charges_teacher_without_extra_initial_distillation():
    ledger = compute_fixture()
    ledger["references"].append({"arm": "original_base_opd_v1", "band": "easy", "validation": {
        "curve": [{"step": 0, "accuracy_pct": 30}, {"step": 10, "accuracy_pct": 50}]}})
    ledger["compute"]["runs"]["original-opd-easy"] = ledger["compute"]["runs"]["opd-easy"]
    ledger["compute"]["shared_initial_distillation"] = None
    result = next(r for r in report.compute_comparison(ledger) if r["id"] == "original-opd-easy")
    assert result["points"][0]["pipeline_essential_flops"] == 200
    assert result["points"][-1]["phase_essential_flops"] == 100
    assert result["points"][-1]["pipeline_essential_flops"] == 300
    assert result["points"][-1]["pipeline_all_samples_flops"] == 600
