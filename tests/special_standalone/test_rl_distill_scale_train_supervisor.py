from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPOSITORY_ROOT / "rl-distill-scripts/scale_train/supervise_borrowing_job.py"
SPEC = importlib.util.spec_from_file_location("scale_train_job_supervisor", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
supervisor = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = supervisor
SPEC.loader.exec_module(supervisor)


def test_scale_train_status_parses_redacted_rich_output(monkeypatch: pytest.MonkeyPatch):
    def fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            args=["scale-train", "get", "job", "job_test"],
            returncode=0,
            stdout="\x1b[36m│ status: FAILED │\x1b[0m\ncommand: <credential-bearing>",
            stderr="",
        )

    monkeypatch.setattr(supervisor.subprocess, "run", fake_run)

    assert supervisor._scale_train_status("job_test") == "FAILED"


def test_scale_train_commands_use_pseudo_tty_when_available(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(supervisor.shutil, "which", lambda name: "/usr/bin/script" if name == "script" else None)

    wrapped = supervisor._pseudo_tty_command(["scale-train", "get", "job", "job_test"])

    assert wrapped == [
        "/usr/bin/script",
        "--quiet",
        "--return",
        "--command",
        "scale-train get job job_test",
        "/dev/null",
    ]


def test_resolved_image_prefers_exact_command_over_truncated_launcher_output():
    full_image = "registry.example/training/tmp:full-tag"
    command = ["python", "launch.py", "--image", full_image]

    assert supervisor._resolved_image_uri(command, "registry.example/training/tm") == full_image


def test_resolved_image_uses_launcher_output_when_command_builds_image():
    built_image = "registry.example/training/tmp:built-tag"

    assert supervisor._resolved_image_uri(["python", "launch.py"], built_image) == built_image


def test_scale_train_status_normalizes_control_plane_aliases(monkeypatch: pytest.MonkeyPatch):
    def fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            args=["scale-train", "get", "job", "job_test"],
            returncode=0,
            stdout="status: CANCELLED\n",
            stderr="",
        )

    monkeypatch.setattr(supervisor.subprocess, "run", fake_run)

    assert supervisor._scale_train_status("job_test") == "CANCELED"


def test_scale_train_status_timeout_is_unavailable(monkeypatch: pytest.MonkeyPatch):
    def fake_run(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd=["scale-train", "get"], timeout=30)

    monkeypatch.setattr(supervisor.subprocess, "run", fake_run)

    assert supervisor._scale_train_status("job_test") is None


def test_job_status_checks_control_plane_when_no_pod_exists(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(supervisor, "_pod_status", lambda _job_id: "QUEUED")
    monkeypatch.setattr(supervisor, "_scale_train_status", lambda _job_id: "FAILED")

    assert supervisor._job_status("job_test") == "FAILED"


def test_job_status_uses_active_pod_without_control_plane_query(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(supervisor, "_pod_status", lambda _job_id: "IN_PROGRESS")

    def unexpected_query(_job_id: str):
        raise AssertionError("control-plane query should not run for an active pod")

    monkeypatch.setattr(supervisor, "_scale_train_status", unexpected_query)

    assert supervisor._job_status("job_test") == "IN_PROGRESS"


def test_pod_name_queries_labeled_pods_as_json(monkeypatch: pytest.MonkeyPatch):
    observed: dict[str, object] = {}

    def fake_run(command, **kwargs):
        observed["command"] = command
        observed["kwargs"] = kwargs
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout='{"items":[{"metadata":{"name":"pod-b"}},{"metadata":{"name":"pod-a"}}]}',
            stderr="",
        )

    monkeypatch.setattr(supervisor.subprocess, "run", fake_run)

    assert supervisor._pod_name("job_test") == "pod-a"
    assert observed["command"] == [
        "kubectl",
        "get",
        "pods",
        "-n",
        "train",
        "-l",
        "scaletrain/job_id=job_test",
        "-o",
        "json",
    ]
    assert observed["kwargs"] == {
        "text": True,
        "capture_output": True,
        "check": False,
        "timeout": 30,
    }


def test_completion_receipts_accept_early_stopping_step_below_safety_limit(
    monkeypatch: pytest.MonkeyPatch,
):
    uri = "s3://bucket/checkpoints/12b-easy"
    monkeypatch.setattr(
        supervisor,
        "_read_completion_receipt",
        lambda _uri: {
            "protocol": "gemma4_rl_run_complete_v1",
            "status": "complete",
            "checkpoint_s3_uri": uri,
            "checkpoint_step": 70,
            "checkpoint_world_size": 8,
        },
    )

    complete, detail = supervisor._completion_receipts_status(
        [uri],
        expected_step=None,
        max_step=400,
        expected_world_size=8,
    )

    assert complete
    assert detail == "verified 1 durable run completion receipts"


def test_completion_receipts_reject_step_beyond_safety_limit(monkeypatch: pytest.MonkeyPatch):
    uri = "s3://bucket/checkpoints/26b-a4b-hard"
    monkeypatch.setattr(
        supervisor,
        "_read_completion_receipt",
        lambda _uri: {
            "protocol": "gemma4_rl_run_complete_v1",
            "status": "complete",
            "checkpoint_s3_uri": uri,
            "checkpoint_step": 410,
            "checkpoint_world_size": 8,
        },
    )

    complete, detail = supervisor._completion_receipts_status(
        [uri],
        expected_step=None,
        max_step=400,
        expected_world_size=8,
    )

    assert not complete
    assert detail == f"{uri}:mismatch(checkpoint_step)"


def test_best_hf_completions_require_every_durable_marker(monkeypatch: pytest.MonkeyPatch):
    uris = ["s3://bucket/artifacts/e2b-easy", "s3://bucket/artifacts/e4b-hard"]
    manifests = {
        uri: {
            "protocol": "gemma4_rl_best_hf_v1",
            "status": "complete",
            "checkpoint_s3_uri": uri,
        }
        for uri in uris
    }
    monkeypatch.setattr(supervisor, "_read_best_hf_completion", manifests.get)

    assert supervisor._best_hf_completions_status(uris) == (
        True,
        "verified 2 durable best-HF completion markers",
    )
    del manifests[uris[-1]]
    complete, detail = supervisor._best_hf_completions_status(uris)
    assert not complete
    assert f"{uris[-1]}:missing" in detail


def test_stop_pod_log_capture_closes_finished_stream_without_terminating():
    process = Mock()
    process.poll.return_value = 0
    stream = Mock()

    supervisor._stop_pod_log_capture((process, stream, "pod-test"))

    process.terminate.assert_not_called()
    stream.close.assert_called_once_with()


def test_retire_job_before_relaunch_retries_a_completed_to_queued_race(
    monkeypatch: pytest.MonkeyPatch,
):
    cancel_results = iter([(False, "first miss"), (True, "second hit")])
    monkeypatch.setattr(supervisor, "_cancel_job", lambda _job_id: next(cancel_results))
    monkeypatch.setattr(supervisor, "_job_status", lambda _job_id: "QUEUED")
    sleep = Mock()
    monkeypatch.setattr(supervisor.time, "sleep", sleep)

    retired, detail = supervisor._retire_job_before_relaunch(
        "job_test", retry_seconds=5, max_attempts=3
    )

    assert retired
    assert "cancellation verified" in detail
    sleep.assert_called_once_with(5)


def test_retire_job_before_relaunch_accepts_observed_canceled_status(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(supervisor, "_cancel_job", lambda _job_id: (False, "already terminal"))
    monkeypatch.setattr(supervisor, "_job_status", lambda _job_id: "CANCELED")

    retired, detail = supervisor._retire_job_before_relaunch(
        "job_test", retry_seconds=5, max_attempts=3
    )

    assert retired
    assert "cancellation observed" in detail


def test_retire_job_before_relaunch_refuses_an_unretired_job(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(supervisor, "_cancel_job", lambda _job_id: (False, "not canceled"))
    monkeypatch.setattr(supervisor, "_job_status", lambda _job_id: "COMPLETED")
    sleep = Mock()
    monkeypatch.setattr(supervisor.time, "sleep", sleep)

    retired, detail = supervisor._retire_job_before_relaunch(
        "job_test", retry_seconds=5, max_attempts=3
    )

    assert not retired
    assert detail.count("status=COMPLETED") == 3
    assert sleep.call_count == 2
