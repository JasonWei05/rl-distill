import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "rl-distill-scripts/scale_train"
for name in ("qwen3_eval_manifest", "watch_qwen3_distilled_1p7b_evals"):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
MODULE = module
RUN = json.loads((ROOT / "rl-distill-scripts/docs/QWEN3_DISTILLED_1P7B_RL_VS_OPD.plan.json").read_text())["runs"][3]


def history(scores):
    return [{"_step": i * 10, MODULE.VAL: v} for i, v in enumerate(scores)]


def receipts():
    return ({"protocol": "gemma4_rl_run_complete_v1", "status": "complete", "checkpoint_s3_uri": RUN["checkpoint_s3_uri"],
             "checkpoint_world_size": 2, "wandb_run_id": RUN["wandb_run_id"], "difficulty": "easy", "seed": 42,
             "checkpoint_step": 30},
            {"protocol": "gemma4_rl_best_hf_v1", "status": "complete", "checkpoint_s3_uri": RUN["artifact_s3_uri"], "final_step": 30})


def test_raw_maximum_and_teacher_sources():
    result = MODULE.select_tasks(RUN, 30, history([0.1, 0.61, 0.612, 0.605]))
    assert result["best_step"] == 20  # smaller than the 0.005 ES threshold, but still the raw maximum
    assert result["tasks"][0]["source"] == "s3:" + RUN["checkpoint_s3_uri"] + "/global_step_20/actor/huggingface"
    assert result["tasks"][1]["source"].endswith("global_step_30/actor/huggingface")
    assert result["tasks"][2]["source"] == "s3:" + RUN["teacher_s3_uri"]


def test_best_equals_final_is_evaluated_once_and_step_zero_uses_distilled_init():
    result = MODULE.select_tasks(RUN, 30, history([0.1, 0.2, 0.3, 0.4]))
    assert len(result["tasks"]) == 2
    assert result["tasks"][0]["roles"] == ["best", "final"]
    initial = MODULE.select_tasks(RUN, 30, history([0.4, 0.3, 0.2, 0.1]))
    assert initial["tasks"][0]["source"] == "s3:" + RUN["student_init_s3_uri"]


def test_missing_validation_and_nonfinite_scores_block_selection():
    with pytest.raises(ValueError, match="incomplete"):
        MODULE.select_tasks(RUN, 30, history([0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="invalid"):
        MODULE.select_tasks(RUN, 30, history([0.1, 0.2, float("nan"), 0.4]))


@pytest.mark.parametrize("field,value", [("checkpoint_world_size", 4), ("wandb_run_id", "unrelated"),
                                       ("seed", 43), ("checkpoint_step", 999)])
def test_wrong_training_receipt_is_rejected(field, value):
    receipt, best = receipts()
    receipt[field] = value
    with pytest.raises(ValueError):
        MODULE.completed_step(RUN, receipt, best)


def test_no_handoff_before_complete_receipts(monkeypatch, tmp_path):
    monkeypatch.setattr(MODULE, "ROOT", tmp_path)  # process_run reads ROOT/.scale_train_supervisors/<eval>/tasks.json
    monkeypatch.setattr(MODULE, "read_json", lambda *a: None)
    def forbidden(*a, **kw):
        raise AssertionError("must not query W&B, tmux or submit before training completion")
    monkeypatch.setattr(MODULE.subprocess, "run", forbidden)
    assert MODULE.process_run(RUN, None, forbidden, launch=True) == "WAITING_TRAINING"


def test_dry_run_cannot_upload_or_submit_and_existing_intent_blocks_duplicate(monkeypatch, tmp_path):
    monkeypatch.setattr(MODULE, "ROOT", tmp_path)
    receipt, best = receipts()
    monkeypatch.setattr(MODULE, "read_json", lambda s3, uri: receipt if uri.endswith("run_complete.json") else best)
    monkeypatch.setattr(MODULE, "verify_export", lambda *a: None)
    monkeypatch.setattr(MODULE, "summaries_complete", lambda *a: False)
    calls = []
    def tmux(command, **kwargs):
        calls.append(command)
        assert command[:2] == ["tmux", "has-session"]
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(MODULE.subprocess, "run", tmux)
    assert MODULE.process_run(RUN, None, lambda _: history([0.1, 0.2, 0.3, 0.4]), False) == "EVAL_READY_NOT_LAUNCHED"
    directory = tmp_path / ".scale_train_supervisors/q3-d06-eval-opd-easy-v1"
    command = json.loads((directory / "supervisor_command.json").read_text())
    assert "GPUS=2" in command and "ALLOW_BORROWING=false" in command and "EVAL_N=32" in command
    assert any("EVAL_OWN_NLL=true" in x for x in command)
    (directory / "launch_intent.json").write_text("{}")
    assert MODULE.process_run(RUN, None, lambda _: [], True) == "NEEDS_REVIEW_EXISTING_EVAL"
    assert len(calls) == 2
