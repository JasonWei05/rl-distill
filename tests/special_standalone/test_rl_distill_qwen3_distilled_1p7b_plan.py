"""Exercise the supervisor -> launcher boundary without tmux, S3, or ScaleTrain."""

import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "rl-distill-scripts/scale_train"
SPEC = importlib.util.spec_from_file_location("distilled_1p7b_plan", SCRIPTS / "plan_qwen3_distilled_1p7b_rl_vs_opd.py")
PLAN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PLAN)


@pytest.fixture
def sandbox(tmp_path):
    scripts = tmp_path / "rl-distill-scripts/scale_train"
    scripts.mkdir(parents=True)
    for name in (
        "launch_qwen3_30b_a3b_medium_rl.sh", "launch_qwen3_onpolicy_distill.sh",
        "start_qwen3_30b_a3b_medium_rl_supervisor.sh", "start_qwen3_onpolicy_distill_supervisor.sh",
    ):
        shutil.copyfile(SCRIPTS / name, scripts / name)
    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    tmux = mock_bin / "tmux"
    tmux.write_text(
        f"#!{sys.executable}\nimport json,os,sys\n"
        "with open(os.environ['TMUX_CAPTURE'], 'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
    )
    tmux.chmod(0o755)
    git = mock_bin / "git"
    git.write_text(f"#!/bin/bash\nprintf '%s\\n' {PLAN.CODE_REF[:8]}\n")
    git.chmod(0o755)
    capture = scripts / "capture.py"
    capture.write_text(
        "import json,os,sys\n"
        "with open(os.environ['LAUNCH_CAPTURE'], 'w') as f: json.dump(sys.argv[1:], f)\n"
    )
    (scripts / "launch_st_with_code.sh").write_text(
        f'#!/bin/bash\nexec {shlex.quote(sys.executable)} {shlex.quote(str(capture))} "$@"\n'
    )
    env = {
        "PATH": f"{mock_bin}:/usr/bin:/bin", "HOME": str(tmp_path),
        "TMUX_CAPTURE": str(tmp_path / "tmux.jsonl"), "LAUNCH_CAPTURE": str(tmp_path / "launch.json"),
    }
    return tmp_path, scripts, env


def test_plan_is_offline_and_has_six_independent_runs(tmp_path):
    # No PATH: even accidental calls to shell, tmux, AWS or git cannot succeed.
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "plan_qwen3_distilled_1p7b_rl_vs_opd.py")],
        cwd=tmp_path, env={"PATH": "", "ALLOW_BORROWING": "true", "TOTAL_TRAINING_STEPS": "1"},
        capture_output=True, text=True, check=True,
    )
    plan = json.loads(result.stdout)
    assert plan["status"] == "PREPARED_NOT_LAUNCHED"
    runs = plan["runs"]
    assert {r["id"] for r in runs} == {f"{arm}-{band}" for arm in ("rl", "opd") for band in ("easy", "medium", "hard")}
    for field in ("supervisor_session", "janitor_session", "checkpoint_s3_uri", "artifact_s3_uri", "wandb_run_id"):
        assert len({r[field] for r in runs}) == 6
    assert {r["student_init_s3_uri"] for r in runs} == {PLAN.STUDENT_INIT}
    assert {r["env"]["ALLOW_BORROWING"] for r in runs} == {"false"}
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("run", PLAN.build_plan()["runs"], ids=lambda run: run["id"])
def test_all_six_resolve_through_supervisor_to_expected_job(sandbox, run):
    root, scripts, env = sandbox
    subprocess.run(["bash", str(root / run["supervisor_script"])], env=env | run["env"], check=True, capture_output=True)
    calls = [json.loads(line) for line in Path(env["TMUX_CAPTURE"]).read_text().splitlines()]
    starts = [call for call in calls if call[0] == "new-session"]
    assert {call[call.index("-s") + 1] for call in starts} == {run["supervisor_session"], run["janitor_session"]}
    assert {call[-1] for call in calls if call[0] == "kill-session"} == {
        "=" + run["supervisor_session"], "=" + run["janitor_session"],
    }
    command = shlex.split(next(call[-1] for call in starts if call[call.index("-s") + 1] == run["supervisor_session"]))
    assert command[command.index("--completion-s3-uri") + 1] == run["checkpoint_s3_uri"]
    assert command[command.index("--completion-best-hf-s3-uri") + 1] == run["artifact_s3_uri"]
    assert command[command.index("--expected-completion-world-size") + 1] == "2"
    relaunch = command[command.index("--") + 1:command.index("2>&1")]
    assert relaunch[0] == "env"
    bash = relaunch.index("bash")
    forwarded = dict(value.split("=", 1) for value in relaunch[1:bash])
    subprocess.run(
        ["bash", str(root / relaunch[bash + 1]), *relaunch[bash + 2:]],
        env=env | forwarded, check=True, capture_output=True,
    )
    args = json.loads(Path(env["LAUNCH_CAPTURE"]).read_text())
    assert "--allow-borrowing" not in args
    for flag, expected in (("--gpus-per-instance", "2"), ("--priority", "high"), ("--cluster", "eks"),
                           ("--job-name", run["env"]["JOB_NAME"])):
        assert args[args.index(flag) + 1] == expected
    config = dict(pair.split("=", 1) for pair in args[args.index("--env-vars") + 1].split(","))
    for key, expected in {
        "GEMMA4_INIT_MODEL_S3_URI": PLAN.STUDENT_INIT,
        "FULL_CHECKPOINT_S3_URI": run["checkpoint_s3_uri"], "RUN_ARTIFACT_S3_URI": run["artifact_s3_uri"],
        "WANDB_RUN_ID": run["wandb_run_id"], "DIFFICULTY_DATASET": run["difficulty"],
        "DIFFICULTY_DATASET_SOURCE": "qwen3_30b_bands", "DATA_SEED": "42",
        "TEST_FREQ": "10", "SAVE_FREQ": "10", "ROLLING_CHECKPOINT_FREQ": "5",
        "VAL_BEFORE_TRAIN": "True", "MAX_RESPONSE_LENGTH": "8192",
    }.items():
        assert config[key] == expected
    if run["arm"] == "opd":
        for key, expected in {
            "ONPOLICY_DISTILL_TEACHER_S3_URI": run["teacher_s3_uri"],
            "ONPOLICY_DISTILL_LOSS_MODE": "k1", "ONPOLICY_DISTILL_USE_POLICY_GRADIENT": "True",
            "ONPOLICY_DISTILL_USE_TASK_REWARDS": "False", "ONPOLICY_DISTILL_LOSS_MAX_CLAMP": "5.0",
            "ROLLOUT_IS_THRESHOLD": "0.5_2.0", "N_RESP_PER_PROMPT": "1", "TRAIN_PROMPT_BSZ": "128",
            "TRAIN_PROMPT_MINI_BSZ": "128", "ACTOR_LR": "2e-6", "ACTOR_LR_WARMUP_STEPS": "20",
            "TOTAL_TRAINING_STEPS": "500", "EARLY_STOPPING_PATIENCE": "10", "EARLY_STOPPING_MIN_DELTA": "0.005",
        }.items():
            assert config[key] == expected
    else:
        assert "ONPOLICY_DISTILL_ENABLE" not in config
        assert config["N_RESP_PER_PROMPT"] == "16"
        assert config["ACTOR_LR"] == "1e-6"
        assert config["TOTAL_TRAINING_STEPS"] == "1000"
        assert config["EARLY_STOPPING_PATIENCE"] == "5"
        assert config["EARLY_STOPPING_MISS_TOLERANCE"] == "0.01"


@pytest.mark.parametrize("spec,init", [
    ("q1p7be-s470-to-q1p7b-init", ""),
    ("q1p7be-s470-to-q1p7b-base", PLAN.STUDENT_INIT),
    ("q1p7be-s470-to-q1p7b-init", "s3://bucket/path,ACTOR_LR=1"),
])
def test_invalid_initialization_fails_before_submission(sandbox, spec, init):
    _, scripts, env = sandbox
    result = subprocess.run(["bash", str(scripts / "launch_qwen3_onpolicy_distill.sh")],
                            env=env | {"SPEC": spec, "INIT_MODEL_S3_URI": init}, capture_output=True)
    assert result.returncode == 2
    assert not Path(env["LAUNCH_CAPTURE"]).exists()


@pytest.mark.parametrize("spec,has_init", [("q1p7be-s470-to-q1p7b-base", False), ("q4bm-to-q1p7b", True)])
def test_legacy_student_modes_still_resolve(sandbox, spec, has_init):
    _, scripts, env = sandbox
    subprocess.run(["bash", str(scripts / "launch_qwen3_onpolicy_distill.sh")],
                   env=env | {"SPEC": spec}, capture_output=True, check=True)
    args = json.loads(Path(env["LAUNCH_CAPTURE"]).read_text())
    config = dict(pair.split("=", 1) for pair in args[args.index("--env-vars") + 1].split(","))
    assert ("GEMMA4_INIT_MODEL_S3_URI" in config) == has_init
    if has_init:
        assert "/qwen3-4b-rl-distill-ckpts-v1/" in config["GEMMA4_INIT_MODEL_S3_URI"]
