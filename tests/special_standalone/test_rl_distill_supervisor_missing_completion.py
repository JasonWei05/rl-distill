from __future__ import annotations

import importlib.util
import json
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



def test_supervisor_stops_after_repeated_quick_completions_without_marker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    launches: list[str] = []
    statuses: dict[str, list[str]] = {}

    def launch(command, launch_log):
        job_id = f"job_{len(launches)}"
        launches.append(job_id)
        statuses[job_id] = ["IN_PROGRESS", "COMPLETED"]
        return job_id, None

    def job_status(job_id):
        queue = statuses[job_id]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    monkeypatch.setattr(supervisor, "_launch", launch)
    monkeypatch.setattr(supervisor, "_job_status", job_status)
    monkeypatch.setattr(supervisor, "_durable_completion_status", lambda **kwargs: (False, "best_hf marker missing"))
    monkeypatch.setattr(supervisor, "_retire_job_before_relaunch", lambda job_id, retry_seconds: (True, "retired"))
    monkeypatch.setattr(supervisor.time, "sleep", lambda seconds: None)
    monitor_log = tmp_path / "monitor.log"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "supervise_borrowing_job.py",
            "--name", "demo",
            "--launch-log", str(tmp_path / "launch.log"),
            "--monitor-log", str(monitor_log),
            "--state-file", str(tmp_path / "state.json"),
            "--stop-file", str(tmp_path / "STOP"),
            "--completion-best-hf-s3-uri", "s3://bucket/run",
            "--max-relaunches", "200",
            "--",
            "echo", "launch",
        ],
    )

    supervisor.main()

    assert launches == ["job_0", "job_1", "job_2"]
    assert "3 consecutive quick missing completions" in monitor_log.read_text()
    assert '"STOPPED_MISSING_COMPLETION"' in (tmp_path / "state.json").read_text()


def _completion_argv(tmp_path: Path) -> list[str]:
    return [
        "supervisor", "--name", "demo",
        "--launch-log", str(tmp_path / "launch.log"),
        "--monitor-log", str(tmp_path / "monitor.log"),
        "--state-file", str(tmp_path / "state.json"),
        "--stop-file", str(tmp_path / "STOP"),
        "--completion-best-hf-s3-uri", "s3://bucket/run",
        "--initial-job-id", "job_existing",
        "--", "fake-launch",
    ]


@pytest.mark.parametrize("terminal_status", ["COMPLETED", None])
def test_completion_published_during_status_read_does_not_retire_or_relaunch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, terminal_status: str | None
):
    published = False

    def job_status(job_id):
        nonlocal published
        assert job_id == "job_existing"
        # The worker publishes its receipts while the control-plane call is in flight.
        published = True
        return terminal_status

    monkeypatch.setattr(supervisor, "_job_status", job_status)
    monkeypatch.setattr(supervisor, "_durable_completion_status",
                        lambda **_: (published, "present" if published else "missing"))
    launch = Mock(side_effect=AssertionError("must not submit another job"))
    retire = Mock(side_effect=AssertionError("must not retire a completed job"))
    monkeypatch.setattr(supervisor, "_launch", launch)
    monkeypatch.setattr(supervisor, "_retire_job_before_relaunch", retire)
    monkeypatch.setattr(supervisor.time, "sleep", lambda _: pytest.fail("completion must be observed now"))
    monkeypatch.setattr(sys, "argv", _completion_argv(tmp_path))

    supervisor.main()

    state = json.loads((tmp_path / "state.json").read_text())
    assert state["job_id"] == "job_existing"
    assert state["status"] == "COMPLETED_RECEIPTS"
    launch.assert_not_called()
    retire.assert_not_called()


@pytest.mark.parametrize("existing_state", [None, {
    "name": "demo", "job_id": "job_existing", "attempt": 3,
    "image": "registry.example/exact-image", "status": "RELAUNCHING_MISSING_COMPLETION",
}])
def test_prelaunch_completion_persists_finished_state_without_losing_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, existing_state: dict | None
):
    state_path = tmp_path / "state.json"
    if existing_state is not None:
        state_path.write_text(json.dumps(existing_state))
    monkeypatch.setattr(supervisor, "_durable_completion_status", lambda **_: (True, "present"))
    launch = Mock(side_effect=AssertionError("already complete"))
    job_status = Mock(side_effect=AssertionError("receipts already prove completion"))
    monkeypatch.setattr(supervisor, "_launch", launch)
    monkeypatch.setattr(supervisor, "_job_status", job_status)
    monkeypatch.setattr(sys, "argv", _completion_argv(tmp_path))

    supervisor.main()

    state = json.loads(state_path.read_text())
    assert state["name"] == "demo"
    assert state["status"] == "COMPLETED_RECEIPTS"
    assert state["updated_at"]
    if existing_state:
        for key in ("job_id", "attempt", "image"):
            assert state[key] == existing_state[key]
    launch.assert_not_called()
    job_status.assert_not_called()


@pytest.mark.parametrize('responses', [
    [subprocess.TimeoutExpired('aws', 15)],
    [subprocess.CompletedProcess([], 255, '', 'AccessDenied')],
    [subprocess.CompletedProcess([], 1, '', 'connection failed')],
    [subprocess.CompletedProcess([], 0, 'marker exists', ''), subprocess.TimeoutExpired('aws', 45)],
    [subprocess.CompletedProcess([], 0, 'marker exists', ''), subprocess.CompletedProcess([], 1, '', 'service unavailable')],
    [subprocess.CompletedProcess([], 0, 'marker exists', ''), subprocess.CompletedProcess([], 0, '{broken', '')],
    [subprocess.CompletedProcess([], 0, 'marker exists', ''), subprocess.CompletedProcess([], 0, '[]', '')],
])
def test_receipt_read_failure_is_unknown_not_absent(monkeypatch, responses):
    monkeypatch.setattr(supervisor.subprocess, 'run', Mock(side_effect=responses))
    complete, detail = supervisor._durable_completion_status(
        receipt_uris=[], best_hf_uris=[], expected_step=None, max_step=None,
        expected_world_size=None, marker_uris=['s3://bucket/summary.json'])
    assert complete is None
    assert 's3://bucket/summary.json' in detail


def test_empty_listing_is_definite_absence(monkeypatch):
    reader = Mock(return_value=subprocess.CompletedProcess([], 1, '', ''))
    monkeypatch.setattr(supervisor.subprocess, 'run', reader)
    assert supervisor._read_s3_json_object('s3://bucket/marker') is None
    assert reader.call_count == 1


@pytest.mark.parametrize('terminal_status', ['COMPLETED', 'CANCELED', 'FAILED', None])
def test_transient_completion_read_failure_preserves_existing_job(monkeypatch, tmp_path, terminal_status):
    # Pre-adoption missing, then an unavailable read at terminal observation,
    # then a verified receipt. No cancellation/relaunch may happen in between.
    readings = iter([(False, 'not yet written'), (None, 'timeout'), (True, 'present')])
    monkeypatch.setattr(supervisor, '_durable_completion_status', lambda **_: next(readings))
    monkeypatch.setattr(supervisor, '_job_status', lambda _: terminal_status)
    launch, retire = Mock(), Mock()
    monkeypatch.setattr(supervisor, '_launch', launch)
    monkeypatch.setattr(supervisor, '_retire_job_before_relaunch', retire)
    observations = []
    monkeypatch.setattr(supervisor.time, 'sleep', lambda _: observations.append(
        json.loads((tmp_path / 'state.json').read_text())))
    monkeypatch.setattr(sys, 'argv', _completion_argv(tmp_path))
    supervisor.main()
    launch.assert_not_called()
    retire.assert_not_called()
    assert len(observations) == 1
    assert observations[0]['status'] == 'WAITING_FOR_COMPLETION_OBSERVATION'
    state = json.loads((tmp_path / 'state.json').read_text())
    assert state['status'] == 'COMPLETED_RECEIPTS'
    assert state['job_id'] == 'job_existing'


def test_unavailable_prelaunch_receipt_defers_submission(monkeypatch, tmp_path):
    readings = iter([(None, 'timeout'), (True, 'present')])
    monkeypatch.setattr(supervisor, '_durable_completion_status', lambda **_: next(readings))
    launch = Mock()
    monkeypatch.setattr(supervisor, '_launch', launch)
    sleep = Mock()
    monkeypatch.setattr(supervisor.time, 'sleep', sleep)
    monkeypatch.setattr(sys, 'argv', _completion_argv(tmp_path))
    supervisor.main()
    launch.assert_not_called()
    sleep.assert_called_once()
    assert json.loads((tmp_path / 'state.json').read_text())['status'] == 'COMPLETED_RECEIPTS'


@pytest.mark.parametrize('code,missing', [('NoSuchKey',True),('404',True),('AccessDenied',False),('SlowDown',False)])
def test_sdk_completion_reads_distinguish_missing_from_unavailable(code, missing):
    class ServiceError(Exception):
        response = {'Error': {'Code': code}}
    client = Mock()
    client.get_object.side_effect = ServiceError()
    if missing:
        assert supervisor._read_s3_json_object_sdk(client, 's3://bucket/key') is None
    else:
        with pytest.raises(supervisor.CompletionObservationError):
            supervisor._read_s3_json_object_sdk(client, 's3://bucket/key')


def test_sdk_completion_read_parses_and_closes_body():
    import io
    body = io.BytesIO(b'{"status":"complete"}')
    client = Mock()
    client.get_object.return_value = {'Body': body}
    assert supervisor._read_s3_json_object_sdk(client, 's3://bucket/run/marker') == {'status': 'complete'}
    client.get_object.assert_called_once_with(Bucket='bucket', Key='run/marker')
    assert body.closed


def test_sdk_malformed_json_does_not_prove_missing():
    import io
    client = Mock()
    client.get_object.return_value = {'Body': io.BytesIO(b'{broken')}
    with pytest.raises(supervisor.CompletionObservationError):
        supervisor._read_s3_json_object_sdk(client, 's3://bucket/marker')
