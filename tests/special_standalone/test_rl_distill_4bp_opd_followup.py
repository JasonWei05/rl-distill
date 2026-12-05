"""Check teacher selection and duplicate protection without submitting GPU jobs."""

import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "rl-distill-scripts/scale_train"
spec = importlib.util.spec_from_file_location("followup", SCRIPTS / "run_qwen3_4bp_opd_followup.py")
followup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(followup)


@pytest.mark.parametrize("band,tag", [("easy", "q4bpe"), ("medium", "q4bpm"), ("hard", "q4bph")])
@pytest.mark.parametrize("step", ["", "-s830"])
def test_launcher_selects_prime_teacher_and_fresh_student(tmp_path, band, tag, step):
    shutil.copy(SCRIPTS / "launch_qwen3_onpolicy_distill.sh", tmp_path)
    (tmp_path / "launch_st_with_code.sh").write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\n")
    env = followup.launch_environment(band, "12345678")
    env["SPEC"] = f"{tag}{step}-to-q1p7b-base"
    result = subprocess.run(
        ["bash", str(tmp_path / "launch_qwen3_onpolicy_distill.sh")],
        env={**os.environ, **env}, capture_output=True, text=True, check=True,
    )
    lines = result.stdout.splitlines()
    config = dict(x.split("=", 1) for x in lines[lines.index("--env-vars") + 1].split(","))
    expected = (
        f"qwen3-4b-base-rl-full-checkpoints/qwen30b-{band}-p4b1000-es10/global_step_830/actor/huggingface"
        if step else f"qwen3-4b-base-rl/qwen3-4b-{band}-p4b1000-es10/best_hf"
    )
    assert config["ONPOLICY_DISTILL_TEACHER_S3_URI"] == f"{followup.BASE}/{expected}"
    assert config["GEMMA4_MODEL"] == "Qwen/Qwen3-1.7B-Base"
    assert "GEMMA4_INIT_MODEL_S3_URI" not in config
    assert config["DIFFICULTY_DATASET"] == band
    assert config["ACTOR_LR"] == "2e-6"
    assert config["ACTOR_LR_WARMUP_STEPS"] == "20"
    assert config["TOTAL_TRAINING_STEPS"] == "500"
    assert config["EARLY_STOPPING_PATIENCE"] == "10"
    assert config["EARLY_STOPPING_MIN_DELTA"] == "0.005"
    assert config["ONPOLICY_DISTILL_USE_POLICY_GRADIENT"] == "True"
    assert config["ONPOLICY_DISTILL_USE_TASK_REWARDS"] == "False"
    assert lines[lines.index("--gpus-per-instance") + 1] == "2"
    assert "--allow-borrowing" not in lines


@pytest.mark.parametrize("band,tag", [("easy", "q14be"), ("medium", "q14bm"), ("hard", "q14bh")])
@pytest.mark.parametrize("student,model,gpus", [("q1p7b", "Qwen/Qwen3-1.7B-Base", "2"), ("q4b", "Qwen/Qwen3-4B-Base", "4")])
def test_14b_teacher_supports_both_base_students(tmp_path, band, tag, student, model, gpus):
    shutil.copy(SCRIPTS / "launch_qwen3_onpolicy_distill.sh", tmp_path)
    (tmp_path / "launch_st_with_code.sh").write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\n")
    env = followup.launch_environment(band, "12345678")
    env["SPEC"] = f"{tag}-s300-to-{student}-base"
    result = subprocess.run(
        ["bash", str(tmp_path / "launch_qwen3_onpolicy_distill.sh")],
        env={**os.environ, **env}, capture_output=True, text=True, check=True,
    )
    lines = result.stdout.splitlines()
    config = dict(x.split("=", 1) for x in lines[lines.index("--env-vars") + 1].split(","))
    assert config["ONPOLICY_DISTILL_TEACHER_S3_URI"] == (
        f"{followup.BASE}/qwen3-14b-base-rl-full-checkpoints/qwen30b-{band}-es10/global_step_300/actor/huggingface"
    )
    assert config["GEMMA4_MODEL"] == model
    assert "GEMMA4_INIT_MODEL_S3_URI" not in config
    assert config["DIFFICULTY_DATASET"] == band
    assert config["ONPOLICY_DISTILL_TEACHER_TP"] == "2"
    assert config["ONPOLICY_DISTILL_TEACHER_GPU_MEM_UTIL"] == "0.32"
    assert config["OFFLOAD"] == "True"
    assert config["ACTOR_LR"] == "2e-6"
    assert config["ACTOR_LR_WARMUP_STEPS"] == "20"
    assert lines[lines.index("--gpus-per-instance") + 1] == gpus
    assert "--allow-borrowing" not in lines


@pytest.mark.parametrize("stop_reason,final_step", [("early_stopping", 930), ("max_steps", 1000)])
def test_ready_requires_matching_verified_receipts(monkeypatch, stop_reason, final_step):
    receipt = {"checkpoint_step": final_step, "hf_repo": "example"}
    monkeypatch.setattr(followup.checkpoints, "read_run_completion_receipt", lambda _: receipt)
    verified = []
    monkeypatch.setattr(followup.checkpoints, "check_run_completion_at_most", lambda **kw: verified.append(kw))
    outcome = {"best_step": 830, "final_step": final_step, "stop_reason": stop_reason}
    export = {"best_step": 830, "run_outcome": outcome}
    monkeypatch.setattr(followup.checkpoints, "check_best_hf_export", lambda _: export)
    assert followup.teacher_ready("easy")["best_step"] == 830
    assert verified[0]["difficulty"] == "easy"
    assert verified[0]["expected_world_size"] == 4
    outcome["final_step"] -= 10
    assert followup.teacher_ready("easy") is None


def test_missing_or_corrupt_export_cannot_launch(monkeypatch):
    monkeypatch.setattr(followup.checkpoints, "read_run_completion_receipt", lambda _: None)
    assert followup.teacher_ready("hard") is None
    monkeypatch.setattr(followup.checkpoints, "read_run_completion_receipt", lambda _: {"hf_repo": "example"})
    monkeypatch.setattr(followup.checkpoints, "check_run_completion_at_most", lambda **_: None)
    monkeypatch.setattr(followup.checkpoints, "check_best_hf_export", lambda _: None)
    assert followup.teacher_ready("hard") is None
    def corrupt(_):
        raise ValueError("object size mismatch")
    monkeypatch.setattr(followup.checkpoints, "check_best_hf_export", corrupt)
    with pytest.raises(ValueError, match="size mismatch"):
        followup.teacher_ready("hard")


def test_launch_once_and_record_intent_before_submitting(tmp_path, monkeypatch):
    monkeypatch.setattr(followup, "ROOT", tmp_path)
    monkeypatch.setattr(followup, "teacher_ready", lambda _: {"best_step": 830, "final_step": 1000})
    path = tmp_path / "state.json"
    state = {"code_ref": "12345678", "bands": {}}
    launches = []
    def run(command, **kwargs):
        if command[0] == "tmux":
            return SimpleNamespace(returncode=1)
        assert json.loads(path.read_text())["bands"]["easy"]["status"] == "launching"
        launches.append(kwargs["env"])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(followup.subprocess, "run", run)
    followup.process_band("easy", state, path)
    followup.process_band("easy", json.loads(path.read_text()), path)
    assert len(launches) == 1
    assert launches[0]["SPEC"] == "q4bpe-to-q1p7b-base"


def test_uncertain_submission_and_stop_are_not_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(followup, "ROOT", tmp_path)
    monkeypatch.setattr(followup.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    state = {"code_ref": "12345678", "bands": {"easy": {"status": "launching"}}}
    with pytest.raises(RuntimeError, match="outcome uncertain"):
        followup.process_band("easy", state, tmp_path / "state.json")
    stop = tmp_path / ".scale_train_supervisors/q3-opd-q4bpe-to-q1p7b-base-pgk1-base-v1/STOP"
    stop.parent.mkdir(parents=True)
    stop.touch()
    followup.process_band("easy", state, tmp_path / "state.json")
    assert state["bands"]["easy"]["status"] == "launching"


@pytest.mark.parametrize("cancel_ok", [False, True])
def test_borrowing_fallback_requires_verified_cancellation(tmp_path, cancel_ok):
    scripts = tmp_path / "rl-distill-scripts/scale_train"
    scripts.mkdir(parents=True)
    watcher = shutil.copy(SCRIPTS / "borrowing_fallback_watcher.sh", scripts)
    # Any registered job will do: the first row of the watcher's JOBS table (name|state dir|restart command).
    row = next(line for line in Path(watcher).read_text().splitlines() if line.startswith('  "'))
    _, state_dir, command = row.strip().strip('"').split("|")
    (scripts / command.rsplit("/", 1)[1]).write_text("#!/bin/bash\ntouch restarted\n")
    sup = tmp_path / state_dir.replace("${SUP_ROOT}", ".scale_train_supervisors")
    sup.mkdir(parents=True)
    (sup / "supervisor.out").write_text(
        "2026-01-01T00:00:00+00:00 job_id=job_test123 submitted\n"
        "2026-01-01T00:00:01+00:00 job_id=job_test123 status=QUEUED\n"
    )
    bins = tmp_path / "bin"
    bins.mkdir()
    for name, body in {
        "tmux": "exit 0",
        "scale-train": f"echo 'Result: {cancel_ok}'",
    }.items():
        p = bins / name
        p.write_text(f"#!/bin/bash\n{body}\n")
        p.chmod(0o755)
    subprocess.run(
        ["bash", str(scripts / "borrowing_fallback_watcher.sh")], check=True, capture_output=True,
        env={**os.environ, "PATH": f"{bins}:{os.environ['PATH']}", "ONCE": "1"},
    )
    assert (tmp_path / "restarted").exists() == cancel_ok
    assert (sup / "BORROW_SWITCHED").exists() == cancel_ok
    assert (sup / "STOP").exists()


@pytest.fixture
def promotion(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module_spec = importlib.util.spec_from_file_location("promotion", SCRIPTS / "run_qwen3_14b_easy_opd_after_canary.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("loss,grad,length", [("nan", "1.0", "100"), ("inf", "1.0", "100"), ("0.2", "0.0", "100"), ("0.2", "1.0", "0")])
def test_canary_rejects_invalid_training_metrics(promotion, loss, grad, length):
    line = f"step:1 - actor/distillation/loss:np.float64({loss}) - actor/grad_norm:np.float64({grad}) - response_length/mean:{length}"
    with pytest.raises(ValueError):
        promotion.check_training_metrics([line])


@pytest.mark.parametrize("phase", ["Running", "Succeeded"])
def test_canary_requires_successful_worker_exit(promotion, monkeypatch, tmp_path, phase):
    monkeypatch.setattr(promotion, "ROOT", tmp_path)
    monkeypatch.setattr(promotion.checkpoints, "read_run_completion_receipt", lambda _: {"hf_repo": "example"})
    monkeypatch.setattr(promotion.checkpoints, "check_run_completion_at_most", lambda **_: {})
    monkeypatch.setattr(promotion.checkpoints, "check_best_hf_export", lambda _: {})
    monkeypatch.setattr(promotion.subprocess, "check_output", lambda *a, **k: json.dumps({"items": [{"status": {"phase": phase}}]}))
    sup = tmp_path / ".scale_train_supervisors/q3-opd-q14be-s300-to-q1p7b-base-pgk1-base-v1-canary"
    (sup / "pod-logs").mkdir(parents=True)
    (sup / "state.json").write_text(json.dumps({"job_id": "job_canary"}))
    (sup / "pod-logs/job_canary.log").write_text(
        "step:1 - actor/distillation/loss:np.float64(0.2) - actor/grad_norm:np.float64(1.0) - response_length/mean:100\n"
    )
    result = promotion.canary_ready("q1p7b")
    assert (result is not None) == (phase == "Succeeded")
