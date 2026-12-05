import importlib.util
import io
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_full_checkpoint_manifest_requires_and_covers_resume_state(tmp_path):
    module = _load_module("full_checkpoint_s3", "rl-distill-scripts/full_checkpoint_s3.py")
    step_dir = tmp_path / "global_step_20"
    (step_dir / "actor").mkdir(parents=True)
    (step_dir / "actor" / "model_world_size_1_rank_0.pt").write_bytes(b"model")
    (step_dir / "actor" / "optim_world_size_1_rank_0.pt").write_bytes(b"adam")
    (step_dir / "actor" / "extra_state_world_size_1_rank_0.pt").write_bytes(b"rng")
    (step_dir / "data.pt").write_bytes(b"cursor")
    (step_dir / "validation_early_stopping.json").write_text('{"best_score": 0.5}\n')

    manifest = module.build_size_manifest(step_dir, 20)
    assert manifest["global_step"] == 20
    assert {item["path"] for item in manifest["files"]} == {
        "actor/extra_state_world_size_1_rank_0.pt",
        "actor/model_world_size_1_rank_0.pt",
        "actor/optim_world_size_1_rank_0.pt",
        "data.pt",
        "validation_early_stopping.json",
    }
    module.validate_size_manifest(step_dir, manifest)

    (step_dir / "data.pt").write_bytes(b"wrong-size")
    with pytest.raises(ValueError, match="wrong_size"):
        module.validate_size_manifest(step_dir, manifest)


def test_full_checkpoint_manifest_rejects_weight_only_export(tmp_path):
    module = _load_module("full_checkpoint_s3_missing", "rl-distill-scripts/full_checkpoint_s3.py")
    step_dir = tmp_path / "global_step_200"
    (step_dir / "actor" / "huggingface").mkdir(parents=True)
    (step_dir / "actor" / "huggingface" / "model.safetensors").write_bytes(b"weights")

    with pytest.raises(FileNotFoundError, match="dataloader state"):
        module.build_size_manifest(step_dir, 200)


def test_full_checkpoint_manifest_rejects_incomplete_adam_shards(tmp_path):
    module = _load_module("full_checkpoint_s3_adam", "rl-distill-scripts/full_checkpoint_s3.py")
    step_dir = tmp_path / "global_step_20"
    (step_dir / "actor").mkdir(parents=True)
    for rank in range(2):
        (step_dir / "actor" / f"model_world_size_2_rank_{rank}.pt").write_bytes(b"model")
        (step_dir / "actor" / f"extra_state_world_size_2_rank_{rank}.pt").write_bytes(b"rng")
    (step_dir / "actor" / "optim_world_size_2_rank_0.pt").write_bytes(b"adam")
    (step_dir / "data.pt").write_bytes(b"cursor")

    with pytest.raises(ValueError, match="incomplete optim shards"):
        module.build_size_manifest(step_dir, 20)


def test_full_checkpoint_manifest_supports_sft_spmd_layout(tmp_path):
    module = _load_module("full_checkpoint_s3_sft", "rl-distill-scripts/full_checkpoint_s3.py")
    step_dir = tmp_path / "global_step_250"
    step_dir.mkdir(parents=True)
    for rank in range(2):
        (step_dir / f"model_world_size_2_rank_{rank}.pt").write_bytes(b"model")
        (step_dir / f"optim_world_size_2_rank_{rank}.pt").write_bytes(b"adam")
        (step_dir / f"extra_state_world_size_2_rank_{rank}.pt").write_bytes(b"rng")
        (step_dir / f"data_{rank}.pt").write_bytes(b"cursor")
    (step_dir / "huggingface").mkdir()
    (step_dir / "huggingface" / "model.safetensors").write_bytes(b"weights")

    manifest = module.build_size_manifest(step_dir, 250)
    assert manifest["layout"] == "sft_spmd"
    assert manifest["world_size"] == 2
    module.validate_size_manifest(step_dir, manifest)


def test_full_checkpoint_manifest_rejects_incomplete_sft_dataloader_shards(tmp_path):
    module = _load_module("full_checkpoint_s3_sft_data", "rl-distill-scripts/full_checkpoint_s3.py")
    step_dir = tmp_path / "global_step_250"
    step_dir.mkdir(parents=True)
    for rank in range(2):
        (step_dir / f"model_world_size_2_rank_{rank}.pt").write_bytes(b"model")
        (step_dir / f"optim_world_size_2_rank_{rank}.pt").write_bytes(b"adam")
        (step_dir / f"extra_state_world_size_2_rank_{rank}.pt").write_bytes(b"rng")
    (step_dir / "data_0.pt").write_bytes(b"cursor")

    with pytest.raises(ValueError, match="incomplete SFT dataloader shards"):
        module.build_size_manifest(step_dir, 250)


def test_full_checkpoint_manifest_rejects_unsafe_remote_path(tmp_path):
    module = _load_module("full_checkpoint_s3_unsafe", "rl-distill-scripts/full_checkpoint_s3.py")
    with pytest.raises(ValueError, match="unsafe path"):
        module.validate_size_manifest(
            tmp_path,
            {"files": [{"path": "../escape.pt", "size": 1}]},
        )


def test_borrowing_supervisor_parses_created_job():
    module = _load_module("supervise_borrowing_job", "rl-distill-scripts/scale_train/supervise_borrowing_job.py")
    assert module.JOB_ID_RE.findall("Created job: job_d9test123") == ["job_d9test123"]
    assert module.IMAGE_RE.findall("image: registry.example/test:image-1\n") == ["registry.example/test:image-1"]
    assert module._with_image(["python", "launch.py", "--launch"], "registry/image:tag") == [
        "python",
        "launch.py",
        "--launch",
        "--image",
        "registry/image:tag",
    ]
    assert module._command_image(["python", "launch.py", "--image", "registry/image:tag"]) == ("registry/image:tag")


def test_borrowing_supervisor_launch_log_does_not_persist_secrets(tmp_path, monkeypatch):
    module = _load_module("supervise_borrowing_job_launch", "rl-distill-scripts/scale_train/supervise_borrowing_job.py")
    output = """\
HF_TOKEN=hf_do_not_persist
WANDB_API_KEY=wandb_do_not_persist
image: registry.example/test:image-1
Created job: job_d9safe123
"""

    def fake_run(command, **kwargs):
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    launch_log = tmp_path / "launch.log"
    assert module._launch(["python", "launch.py"], launch_log) == (
        "job_d9safe123",
        "registry.example/test:image-1",
    )
    persisted = launch_log.read_text()
    assert "job_d9safe123" in persisted
    assert "hf_do_not_persist" not in persisted
    assert "wandb_do_not_persist" not in persisted


def test_borrowing_supervisor_strips_ansi_from_captured_image(tmp_path, monkeypatch):
    module = _load_module("supervise_borrowing_job_ansi", "rl-distill-scripts/scale_train/supervise_borrowing_job.py")
    output = "image: \x1b[1mregistry.example\x1b[0m/test:\x1b[1mtag\x1b[0m\r\nCreated job: job_d9ansi123\r\n"

    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout=output, stderr=""),
    )

    assert module._launch(["python", "launch.py"], tmp_path / "launch.log") == (
        "job_d9ansi123",
        "registry.example/test:tag",
    )


def test_borrowing_supervisor_verifies_exact_job_cancellation(monkeypatch):
    module = _load_module("supervise_borrowing_job_cancel", "rl-distill-scripts/scale_train/supervise_borrowing_job.py")
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout="Result: True\n", stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    assert module._cancel_job("job_d9exact") == (
        True,
        "returncode=0 result_verified=True",
    )
    assert calls[0][0] == ["scale-train", "cancel", "job", "job_d9exact"]
    assert calls[0][1]["capture_output"] is True


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (
            {"phase": "Failed", "containerStatuses": [{"state": {"terminated": {"exitCode": 1}}}]},
            "FAILED",
        ),
        (
            {
                "phase": "Failed",
                "containerStatuses": [{"state": {"terminated": {"exitCode": 137, "reason": "Error"}}}],
            },
            "PREEMPTED",
        ),
        (
            {
                "phase": "Failed",
                "containerStatuses": [{"state": {"terminated": {"exitCode": 137, "reason": "OOMKilled"}}}],
            },
            "FAILED",
        ),
        (
            {"phase": "Failed", "conditions": [{"type": "DisruptionTarget", "status": "True"}]},
            "PREEMPTED",
        ),
    ],
)
def test_borrowing_supervisor_only_retries_preemption(status, expected):
    module = _load_module("supervise_borrowing_job_status", "rl-distill-scripts/scale_train/supervise_borrowing_job.py")
    assert module._classify_pod_payload({"items": [{"status": status}]}) == expected


class _Body:
    def __init__(self, payload: bytes):
        self._stream = io.BytesIO(payload)

    def read(self):
        return self._stream.read()


class _FakeS3:
    def __init__(self, objects: dict[str, bytes]):
        self.objects = dict(objects)
        self.operations = []

    def get_object(self, *, Bucket, Key):
        del Bucket
        if Key not in self.objects:
            from botocore.exceptions import ClientError

            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": _Body(self.objects[Key])}

    def head_object(self, *, Bucket, Key):
        del Bucket
        return {"ContentLength": len(self.objects[Key])}

    def put_object(self, *, Bucket, Key, Body, ContentType):
        del Bucket, ContentType
        self.operations.append(("put", Key))
        self.objects[Key] = bytes(Body)

    def upload_file(self, Filename, Bucket, Key, Config=None):
        del Bucket
        self.operations.append(("upload", Key))
        self.objects[Key] = Path(Filename).read_bytes()

    def download_file(self, Bucket, Key, Filename, Config=None):
        del Bucket
        destination = Path(Filename)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.objects[Key])

    def list_objects_v2(self, *, Bucket, Prefix, ContinuationToken=None):
        del Bucket, ContinuationToken
        return {
            "IsTruncated": False,
            "Contents": [{"Key": key} for key in sorted(self.objects) if key.startswith(Prefix)],
        }

    def delete_objects(self, *, Bucket, Delete):
        del Bucket
        keys = [item["Key"] for item in Delete["Objects"]]
        self.operations.append(("delete_many", tuple(keys)))
        for key in keys:
            self.objects.pop(key, None)
        return {"Deleted": [{"Key": key} for key in keys]}

    def delete_object(self, *, Bucket, Key):
        del Bucket
        self.operations.append(("delete", Key))
        self.objects.pop(Key, None)
        return {}


class _DeleteDeniedS3(_FakeS3):
    def delete_objects(self, *, Bucket, Delete):
        del Bucket, Delete
        from botocore.exceptions import ClientError

        raise ClientError({"Error": {"Code": "AccessDenied"}}, "DeleteObjects")

    def delete_object(self, *, Bucket, Key):
        del Bucket, Key
        from botocore.exceptions import ClientError

        raise ClientError({"Error": {"Code": "AccessDenied"}}, "DeleteObject")


def _remote_checkpoint_objects(prefix: str, *, step: int = 400, world_size: int = 2):
    files = {"data.pt": b"cursor"}
    for kind in ("model", "optim", "extra_state"):
        for rank in range(world_size):
            files[f"actor/{kind}_world_size_{world_size}_rank_{rank}.pt"] = f"{kind}-{rank}".encode()
    manifest = {
        "schema_version": 1,
        "global_step": step,
        "layout": "ppo_actor",
        "world_size": world_size,
        "file_count": len(files),
        "total_bytes": sum(len(value) for value in files.values()),
        "files": [{"path": path, "size": len(value)} for path, value in sorted(files.items())],
    }
    objects = {
        f"{prefix}/latest_checkpointed_iteration.txt": f"{step}\n".encode(),
        f"{prefix}/global_step_{step}/_REMOTE_COMPLETE.json": json.dumps(manifest).encode(),
    }
    objects.update({f"{prefix}/global_step_{step}/{path}": value for path, value in files.items()})
    return objects


def _write_local_checkpoint(root: Path, *, step: int, world_size: int = 1) -> Path:
    step_dir = root / f"global_step_{step}"
    (step_dir / "actor").mkdir(parents=True)
    for rank in range(world_size):
        (step_dir / "actor" / f"model_world_size_{world_size}_rank_{rank}.pt").write_bytes(b"model")
        (step_dir / "actor" / f"optim_world_size_{world_size}_rank_{rank}.pt").write_bytes(b"adam")
        (step_dir / "actor" / f"extra_state_world_size_{world_size}_rank_{rank}.pt").write_bytes(b"rng")
    (step_dir / "data.pt").write_bytes(b"cursor")
    (step_dir / "validation_early_stopping.json").write_text("{}\n")
    return step_dir


def test_rolling_checkpoint_advances_pointer_before_pruning_previous_step(tmp_path, monkeypatch):
    module = _load_module("full_checkpoint_s3_rolling", "rl-distill-scripts/full_checkpoint_s3.py")
    prefix = "checkpoints/run/rolling"
    client = _FakeS3(_remote_checkpoint_objects(prefix, step=5, world_size=1))
    monkeypatch.setattr(module, "_s3_client", lambda: client)
    _write_local_checkpoint(tmp_path, step=6)

    module.upload_rolling_checkpoint(tmp_path, 6, "s3://bucket/checkpoints/run")

    assert client.objects[f"{prefix}/latest_checkpointed_iteration.txt"] == b"6\n"
    assert f"{prefix}/global_step_6/_REMOTE_COMPLETE.json" in client.objects
    assert not any(key.startswith(f"{prefix}/global_step_5/") for key in client.objects)
    pointer_write = client.operations.index(("put", f"{prefix}/latest_checkpointed_iteration.txt"))
    old_deletion = next(
        index
        for index, operation in enumerate(client.operations)
        if operation[0] == "delete_many" and any("global_step_5/" in key for key in operation[1])
    )
    assert pointer_write < old_deletion


def test_rolling_checkpoint_commit_survives_delete_access_denied(tmp_path, monkeypatch, capsys):
    module = _load_module("full_checkpoint_s3_rolling_denied", "rl-distill-scripts/full_checkpoint_s3.py")
    prefix = "checkpoints/run/rolling"
    client = _DeleteDeniedS3(_remote_checkpoint_objects(prefix, step=5, world_size=1))
    monkeypatch.setattr(module, "_s3_client", lambda: client)
    _write_local_checkpoint(tmp_path, step=6)

    module.upload_rolling_checkpoint(tmp_path, 6, "s3://bucket/checkpoints/run")

    assert client.objects[f"{prefix}/latest_checkpointed_iteration.txt"] == b"6\n"
    assert f"{prefix}/global_step_6/_REMOTE_COMPLETE.json" in client.objects
    assert f"{prefix}/global_step_5/_REMOTE_COMPLETE.json" in client.objects
    output = capsys.readouterr().out
    assert "cleanup_deferred action=prune-before-step-6" in output
    assert "committed step=6" in output


def test_interrupted_rolling_upload_keeps_previous_pointer_and_checkpoint(tmp_path, monkeypatch):
    module = _load_module("full_checkpoint_s3_rolling_interrupt", "rl-distill-scripts/full_checkpoint_s3.py")
    prefix = "checkpoints/run/rolling"

    class _FailingS3(_FakeS3):
        def upload_file(self, Filename, Bucket, Key, Config=None):
            if "global_step_6/actor/optim_" in Key:
                raise RuntimeError("simulated upload interruption")
            super().upload_file(Filename, Bucket, Key)

    client = _FailingS3(_remote_checkpoint_objects(prefix, step=5, world_size=1))
    monkeypatch.setattr(module, "_s3_client", lambda: client)
    _write_local_checkpoint(tmp_path, step=6)

    with pytest.raises(RuntimeError, match="simulated upload interruption"):
        module.upload_rolling_checkpoint(tmp_path, 6, "s3://bucket/checkpoints/run")

    assert client.objects[f"{prefix}/latest_checkpointed_iteration.txt"] == b"5\n"
    assert f"{prefix}/global_step_5/_REMOTE_COMPLETE.json" in client.objects
    assert f"{prefix}/global_step_6/_REMOTE_COMPLETE.json" not in client.objects


def test_restore_prefers_newer_valid_rolling_checkpoint(tmp_path, monkeypatch):
    module = _load_module("full_checkpoint_s3_restore_rolling", "rl-distill-scripts/full_checkpoint_s3.py")
    permanent_prefix = "checkpoints/run"
    rolling_prefix = f"{permanent_prefix}/rolling"
    objects = _remote_checkpoint_objects(permanent_prefix, step=10, world_size=1)
    objects.update(_remote_checkpoint_objects(rolling_prefix, step=11, world_size=1))
    client = _FakeS3(objects)
    monkeypatch.setattr(module, "_s3_client", lambda: client)

    assert module.restore_latest_checkpoint(tmp_path, "s3://bucket/checkpoints/run") == 11
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "11\n"
    assert (tmp_path / "global_step_11" / "data.pt").is_file()


def test_restore_falls_back_to_permanent_when_rolling_pointer_is_incomplete(tmp_path, monkeypatch):
    module = _load_module("full_checkpoint_s3_restore_fallback", "rl-distill-scripts/full_checkpoint_s3.py")
    permanent_prefix = "checkpoints/run"
    rolling_prefix = f"{permanent_prefix}/rolling"
    objects = _remote_checkpoint_objects(permanent_prefix, step=10, world_size=1)
    objects[f"{rolling_prefix}/latest_checkpointed_iteration.txt"] = b"11\n"
    client = _FakeS3(objects)
    monkeypatch.setattr(module, "_s3_client", lambda: client)

    assert module.restore_latest_checkpoint(tmp_path, "s3://bucket/checkpoints/run") == 10
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "10\n"


def test_permanent_checkpoint_retires_older_rolling_state(tmp_path, monkeypatch):
    module = _load_module("full_checkpoint_s3_retire_rolling", "rl-distill-scripts/full_checkpoint_s3.py")
    permanent_prefix = "checkpoints/run"
    rolling_prefix = f"{permanent_prefix}/rolling"
    objects = _remote_checkpoint_objects(permanent_prefix, step=10, world_size=1)
    objects.update(_remote_checkpoint_objects(rolling_prefix, step=9, world_size=1))
    client = _FakeS3(objects)
    monkeypatch.setattr(module, "_s3_client", lambda: client)

    module.retire_rolling_checkpoint("s3://bucket/checkpoints/run", 10)

    assert f"{permanent_prefix}/global_step_10/_REMOTE_COMPLETE.json" in client.objects
    assert not any(key.startswith(f"{rolling_prefix}/") for key in client.objects)


def test_permanent_checkpoint_survives_retirement_access_denied(monkeypatch, capsys):
    module = _load_module("full_checkpoint_s3_retire_denied", "rl-distill-scripts/full_checkpoint_s3.py")
    permanent_prefix = "checkpoints/run"
    rolling_prefix = f"{permanent_prefix}/rolling"
    objects = _remote_checkpoint_objects(permanent_prefix, step=10, world_size=1)
    objects.update(_remote_checkpoint_objects(rolling_prefix, step=9, world_size=1))
    client = _DeleteDeniedS3(objects)
    monkeypatch.setattr(module, "_s3_client", lambda: client)

    assert module.retire_rolling_checkpoint("s3://bucket/checkpoints/run", 10) is False

    assert f"{permanent_prefix}/global_step_10/_REMOTE_COMPLETE.json" in client.objects
    assert f"{rolling_prefix}/global_step_9/_REMOTE_COMPLETE.json" in client.objects
    output = capsys.readouterr().out
    assert "cleanup_deferred action=retire-pointer-after-permanent-10" in output
    assert "retirement_deferred rolling_step=9 after permanent_step=10" in output


def test_external_janitor_prunes_only_committed_stale_steps(monkeypatch):
    module = _load_module("full_checkpoint_s3_janitor_active", "rl-distill-scripts/full_checkpoint_s3.py")
    permanent_prefix = "checkpoints/run"
    rolling_prefix = f"{permanent_prefix}/rolling"
    objects = _remote_checkpoint_objects(permanent_prefix, step=10, world_size=1)
    objects.update(_remote_checkpoint_objects(rolling_prefix, step=11, world_size=1))
    step_nine = _remote_checkpoint_objects(rolling_prefix, step=9, world_size=1)
    objects.update(
        {
            key: value
            for key, value in step_nine.items()
            if not key.endswith("latest_checkpointed_iteration.txt")
        }
    )
    objects[f"{rolling_prefix}/global_step_12/actor/model.partial"] = b"upload-in-progress"
    client = _FakeS3(objects)
    monkeypatch.setattr(module, "_s3_client", lambda: client)

    result = module.cleanup_rolling_checkpoint("s3://bucket/checkpoints/run")

    assert result["rolling_step"] == 11
    assert not any(key.startswith(f"{rolling_prefix}/global_step_9/") for key in client.objects)
    assert f"{rolling_prefix}/global_step_11/_REMOTE_COMPLETE.json" in client.objects
    assert f"{rolling_prefix}/global_step_12/actor/model.partial" in client.objects
    assert client.objects[f"{rolling_prefix}/latest_checkpointed_iteration.txt"] == b"11\n"


def test_external_janitor_finalizes_after_verified_permanent_checkpoint(monkeypatch):
    module = _load_module("full_checkpoint_s3_janitor_finalize", "rl-distill-scripts/full_checkpoint_s3.py")
    permanent_prefix = "checkpoints/run"
    rolling_prefix = f"{permanent_prefix}/rolling"
    objects = _remote_checkpoint_objects(permanent_prefix, step=10, world_size=1)
    objects.update(_remote_checkpoint_objects(rolling_prefix, step=9, world_size=1))
    client = _FakeS3(objects)
    monkeypatch.setattr(module, "_s3_client", lambda: client)

    result = module.cleanup_rolling_checkpoint("s3://bucket/checkpoints/run", finalize=True)

    assert result["mode"] == "finalize"
    assert f"{permanent_prefix}/global_step_10/_REMOTE_COMPLETE.json" in client.objects
    assert not any(key.startswith(f"{rolling_prefix}/") for key in client.objects)


def test_finalize_run_certifies_full_remote_checkpoint_and_publishes_receipt(tmp_path, monkeypatch):
    module = _load_module("full_checkpoint_s3_finalize", "rl-distill-scripts/full_checkpoint_s3.py")
    prefix = "checkpoints/e2b-easy-seed43"
    client = _FakeS3(_remote_checkpoint_objects(prefix))
    monkeypatch.setattr(module, "_s3_client", lambda: client)
    monkeypatch.setattr(module, "read_run_completion_receipt", lambda _uri: None)
    receipt_path = tmp_path / "run_complete.json"

    assert module.finalize_run_if_complete(
        s3_uri=f"s3://bucket/{prefix}",
        expected_step=400,
        expected_world_size=2,
        model="google/gemma-4-E2B",
        difficulty="easy",
        seed=43,
        wandb_run_id="stable-run-id",
        hf_repo="test/repo",
        receipt_path=receipt_path,
    )
    receipt = json.loads(receipt_path.read_text())
    assert receipt["checkpoint_step"] == 400
    assert receipt["checkpoint_world_size"] == 2
    assert receipt["seed"] == 43
    assert f"{prefix}/run_complete.json" in client.objects


def test_finalize_run_does_not_publish_before_expected_step(monkeypatch):
    module = _load_module("full_checkpoint_s3_incomplete", "rl-distill-scripts/full_checkpoint_s3.py")
    prefix = "checkpoints/e2b-easy-seed43"
    client = _FakeS3({f"{prefix}/latest_checkpointed_iteration.txt": b"380\n"})
    monkeypatch.setattr(module, "_s3_client", lambda: client)
    monkeypatch.setattr(module, "read_run_completion_receipt", lambda _uri: None)

    assert not module.finalize_run_if_complete(
        s3_uri=f"s3://bucket/{prefix}",
        expected_step=400,
        expected_world_size=2,
        model="google/gemma-4-E2B",
        difficulty="easy",
        seed=43,
        wandb_run_id="stable-run-id",
        hf_repo="test/repo",
    )
    assert f"{prefix}/run_complete.json" not in client.objects


def test_check_run_completion_at_most_accepts_early_stop_and_verifies_checkpoint(monkeypatch):
    module = _load_module("full_checkpoint_s3_early_stop", "rl-distill-scripts/full_checkpoint_s3.py")
    prefix = "checkpoints/12b-medium"
    step = 70
    objects = _remote_checkpoint_objects(prefix, step=step, world_size=2)
    receipt = {
        "protocol": "gemma4_rl_run_complete_v1",
        "status": "complete",
        "checkpoint_s3_uri": f"s3://bucket/{prefix}",
        "checkpoint_step": step,
        "checkpoint_world_size": 2,
        "model": "google/gemma-4-12B",
        "difficulty": "medium",
        "seed": 42,
        "wandb_run_id": "stable-run-id",
        "hf_repo": "test/repo",
    }
    objects[f"{prefix}/run_complete.json"] = json.dumps(receipt).encode()
    client = _FakeS3(objects)
    monkeypatch.setattr(module, "_s3_client", lambda: client)

    assert (
        module.check_run_completion_at_most(
            s3_uri=f"s3://bucket/{prefix}",
            max_step=400,
            expected_world_size=2,
            model="google/gemma-4-12B",
            difficulty="medium",
            seed=42,
            wandb_run_id="stable-run-id",
            hf_repo="test/repo",
        )
        == receipt
    )
    with pytest.raises(ValueError, match="invalid terminal step"):
        module.check_run_completion_at_most(
            s3_uri=f"s3://bucket/{prefix}",
            max_step=60,
            expected_world_size=2,
            model="google/gemma-4-12B",
            difficulty="medium",
            seed=42,
            wandb_run_id="stable-run-id",
            hf_repo="test/repo",
        )


def test_publish_best_hf_export_uploads_marker_last_and_verifies(tmp_path, monkeypatch):
    module = _load_module("full_checkpoint_s3_best_hf", "rl-distill-scripts/full_checkpoint_s3.py")
    checkpoint_root = tmp_path / "checkpoints"
    hf_dir = checkpoint_root / "global_step_20" / "actor" / "huggingface"
    hf_dir.mkdir(parents=True)
    (hf_dir / "config.json").write_text("{}\n")
    (hf_dir / "model.safetensors").write_bytes(b"weights")
    outcome = {
        "protocol": "gemma4_rl_run_outcome_v1",
        "status": "complete",
        "stop_reason": "early_stopping",
        "final_step": 70,
        "best_step": 20,
        "best_score": 0.5,
    }
    (checkpoint_root / "run_outcome.json").write_text(json.dumps(outcome))
    prefix = "difficulty/e2b-easy"
    client = _FakeS3({})
    monkeypatch.setattr(module, "_s3_client", lambda: client)

    manifest = module.publish_best_hf_export(checkpoint_root, f"s3://bucket/{prefix}")

    assert manifest["best_step"] == 20
    assert manifest["file_count"] == 2
    assert f"{prefix}/best_hf/model.safetensors" in client.objects
    assert f"{prefix}/best_hf/_REMOTE_COMPLETE.json" in client.objects
    assert f"{prefix}/run_outcome.json" in client.objects


def test_restore_hf_export_recovers_best_step_without_full_optimizer_download(tmp_path, monkeypatch):
    module = _load_module("full_checkpoint_s3_restore_hf", "rl-distill-scripts/full_checkpoint_s3.py")
    prefix = "checkpoints/e4b-easy"
    step = 20
    files = {
        "actor/model_world_size_1_rank_0.pt": b"model",
        "actor/optim_world_size_1_rank_0.pt": b"adam",
        "actor/extra_state_world_size_1_rank_0.pt": b"rng",
        "actor/huggingface/config.json": b"{}\n",
        "actor/huggingface/model.safetensors": b"weights",
        "data.pt": b"cursor",
        "validation_early_stopping.json": b"{}\n",
    }
    manifest = {
        "schema_version": 1,
        "global_step": step,
        "layout": "ppo_actor",
        "world_size": 1,
        "file_count": len(files),
        "total_bytes": sum(len(value) for value in files.values()),
        "files": [{"path": path, "size": len(value)} for path, value in sorted(files.items())],
    }
    objects = {
        f"{prefix}/global_step_{step}/_REMOTE_COMPLETE.json": json.dumps(manifest).encode(),
        **{f"{prefix}/global_step_{step}/{path}": value for path, value in files.items()},
    }
    client = _FakeS3(objects)
    monkeypatch.setattr(module, "_s3_client", lambda: client)

    hf_dir = module.restore_hf_export(tmp_path, f"s3://bucket/{prefix}", step)

    assert (hf_dir / "config.json").read_bytes() == b"{}\n"
    assert (hf_dir / "model.safetensors").read_bytes() == b"weights"
    assert not (tmp_path / f"global_step_{step}" / "actor" / "optim_world_size_1_rank_0.pt").exists()


def test_borrowing_supervisor_requires_every_durable_completion_receipt(monkeypatch):
    module = _load_module(
        "supervise_borrowing_job_receipts",
        "rl-distill-scripts/scale_train/supervise_borrowing_job.py",
    )
    uris = ["s3://bucket/run-a", "s3://bucket/run-b"]
    receipts = {
        uri: {
            "protocol": "gemma4_rl_run_complete_v1",
            "status": "complete",
            "checkpoint_s3_uri": uri,
            "checkpoint_step": 400,
            "checkpoint_world_size": 4,
        }
        for uri in uris
    }
    monkeypatch.setattr(module, "_read_completion_receipt", receipts.get)

    assert module._completion_receipts_status(uris, expected_step=400, max_step=None, expected_world_size=4) == (
        True,
        "verified 2 durable run completion receipts",
    )
    del receipts[uris[-1]]
    complete, detail = module._completion_receipts_status(uris, expected_step=400, max_step=None, expected_world_size=4)
    assert not complete
    assert f"{uris[-1]}:missing" in detail
