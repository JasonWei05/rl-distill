"""W&B entity default of launch_st_job.py, checked through --dry-run with subprocess stubbed (nothing is submitted)."""

import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "rl-distill-scripts/scale_train/launch_st_job.py"
SPEC = importlib.util.spec_from_file_location("launch_st_job", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture
def dry_run(tmp_path, monkeypatch, capsys):
    """Run main() as if the script lived in a checkout at tmp_path; return what it printed."""
    scripts = tmp_path / "rl-distill-scripts/scale_train"
    scripts.mkdir(parents=True)
    # main() derives the project root (.env, .scale_train_supervisors/wandb_defaults.json) from __file__.
    monkeypatch.setattr(MODULE, "__file__", str(scripts / "launch_st_job.py"))
    monkeypatch.setenv("HOME", str(tmp_path))  # the job config is written under ~/tmp_st_job_configs_rl_distill
    for name in ("AWS_DEFAULT_REGION", "AWS_REGION"):  # main() sets these with os.environ.setdefault
        monkeypatch.setenv(name, "us-west-2")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="", returncode=0)

    monkeypatch.setattr(MODULE.subprocess, "run", fake_run)

    def run(env_vars):
        monkeypatch.setattr("sys.argv", ["launch_st_job.py", "--dry-run", "--env-vars", env_vars])
        MODULE.main()
        assert calls == [["aws", "configure", "list-profiles"]]  # a dry run starts nothing else
        assert not list((tmp_path / "tmp_st_job_configs_rl_distill").iterdir())  # job config removed
        return capsys.readouterr().out

    return run


def job_env(printed):
    command = next(line for line in printed.splitlines() if line.startswith("command: "))
    return dict(item.split("=", 1) for item in ast.literal_eval(command.removeprefix("command: ")) if "=" in item)


@pytest.mark.parametrize("env_vars,entity", [
    ("WANDB_RUN_ID=new-run", "new-team"),                        # new run: the workspace default
    ("SEED=42", "new-team"),                                     # no run id: the workspace default
    ("WANDB_RUN_ID=old-run", "old-team"),                        # retry of a recorded run keeps its entity
    ("WANDB_RUN_ID=old-run,WANDB_ENTITY=explicit", "explicit"),  # an explicit entity always wins
])
def test_wandb_entity_default_comes_from_wandb_defaults_json(tmp_path, dry_run, env_vars, entity):
    defaults = tmp_path / ".scale_train_supervisors/wandb_defaults.json"
    defaults.parent.mkdir()
    defaults.write_text(json.dumps({"entity": "new-team", "existing_run_entities": {"old-run": "old-team"}}))
    assert job_env(dry_run(env_vars))["WANDB_ENTITY"] == entity


def test_no_wandb_entity_without_defaults_file(dry_run):
    env = job_env(dry_run("WANDB_RUN_ID=new-run"))
    assert "WANDB_ENTITY" not in env
    assert env["WANDB_RUN_ID"] == "new-run"


def test_dotenv_secret_is_forwarded_and_redacted_in_the_printed_command(tmp_path, dry_run):
    (tmp_path / ".env").write_text("HF_TOKEN=fake-token\nUNLISTED=x\n")
    printed = dry_run("SEED=42")
    env = job_env(printed)
    assert env["HF_TOKEN"] == "<redacted>" and "fake-token" not in printed
    assert "UNLISTED" not in env  # only --dotenv-keys are read from .env
