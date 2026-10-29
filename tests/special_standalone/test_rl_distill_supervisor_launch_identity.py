"""Prevent successful but unrecognized submissions from duplicating GPU jobs."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[2] / "rl-distill-scripts/scale_train/supervise_borrowing_job.py"
SPEC = importlib.util.spec_from_file_location("supervisor_launch_identity", PATH)
supervisor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(supervisor)


@pytest.mark.parametrize("output", [
    "Created job: job_test123\n",
    "╭── Created job: … ──╮\n│    id: job_test123    │\n",
    "\x1b[36mCreated job: job_test123\x1b[0m\r\n│ id: job_test123 │\n",
])
def test_launch_accepts_title_or_id_field_without_persisting_secrets(tmp_path, monkeypatch, output):
    monkeypatch.setattr(supervisor.subprocess, "run", lambda command, **kwargs:
                        subprocess.CompletedProcess(command, 0, output + "HF_TOKEN=private-value\n", ""))
    path = tmp_path / "launch.log"
    assert supervisor._launch(["fake-launch"], path) == ("job_test123", None)
    assert "private-value" not in path.read_text()


@pytest.mark.parametrize("output", [
    "submission accepted; no identity printed\n",
    "Created job: job_one\n│ id: job_two │\n",
])
def test_missing_or_conflicting_identity_is_uncertain(tmp_path, monkeypatch, output):
    monkeypatch.setattr(supervisor.subprocess, "run", lambda command, **kwargs:
                        subprocess.CompletedProcess(command, 0, output, ""))
    with pytest.raises(supervisor.UncertainLaunchError):
        supervisor._launch(["fake-launch"], tmp_path / "launch.log")


def test_success_without_identity_stops_after_one_submission(tmp_path, monkeypatch):
    calls = []

    def submit_once(command, launch_log):
        calls.append(command)
        raise supervisor.UncertainLaunchError("submission identity missing")

    monkeypatch.setattr(supervisor, "_launch", submit_once)
    monkeypatch.setattr(supervisor.time, "sleep", lambda _: pytest.fail("must not retry submission"))
    argv = ["supervisor", "--name", "test-run"]
    for flag, filename in [("--launch-log", "launch.log"), ("--monitor-log", "monitor.log"),
                           ("--state-file", "state.json"), ("--stop-file", "STOP")]:
        argv += [flag, str(tmp_path / filename)]
    monkeypatch.setattr(sys, "argv", argv + ["--", "fake-launch"])
    supervisor.main()
    assert len(calls) == 1
    assert (tmp_path / "STOP").exists()
    assert json.loads((tmp_path / "state.json").read_text())["status"] == "LAUNCH_UNCERTAIN"
