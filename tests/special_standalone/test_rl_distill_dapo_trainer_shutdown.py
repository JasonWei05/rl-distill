# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dapo import dapo_ray_trainer
from dapo.validation_early_stopping import EARLY_STOPPING_STATE_FILENAME, ValidationEarlyStopping


def _legacy_history_payload(*, checkpoint_step: int, best_score: float, patience: int = 2) -> str:
    payload = {
        "protocol": "legacy_early_stopping_migration_v1",
        "checkpoint_step": checkpoint_step,
        "model": "google/gemma-4-26B-A4B",
        "difficulty": "hard",
        "early_stopping_state": {
            "protocol": "validation_early_stopping_v1",
            "config": {
                "metric": "val/score",
                "patience": patience,
                "mode": "max",
                "min_delta": 0.0,
                "include_initial_validation": True,
            },
            "state": {
                "best_score": best_score,
                "best_step": checkpoint_step,
                "non_improving_rounds": 0,
                "last_observed_step": checkpoint_step,
                "last_observed_score": best_score,
                "last_observed_improved": True,
                "last_observed_triggered": False,
            },
        },
    }
    return base64.b64encode(json.dumps(payload).encode()).decode()


def test_binary_reward_group_metrics_counts_groups_before_filtering():
    counts = dapo_ray_trainer.count_binary_reward_groups(
        uids=["mixed", "mixed", "mixed", "zero", "zero", "one", "one"],
        accuracies=[0, 1, 0, False, 0.0, True, 1.0],
    )

    assert counts == {"total": 3, "mixed": 1, "all_zero": 1, "all_one": 1}
    assert dapo_ray_trainer.binary_reward_group_metrics(counts) == {
        "train/reward_group/total/count": 3,
        "train/reward_group/mixed/count": 1,
        "train/reward_group/mixed/percent": pytest.approx(100 / 3),
        "train/reward_group/all_zero/count": 1,
        "train/reward_group/all_zero/percent": pytest.approx(100 / 3),
        "train/reward_group/all_one/count": 1,
        "train/reward_group/all_one/percent": pytest.approx(100 / 3),
    }


def test_binary_reward_group_metrics_rejects_nonbinary_accuracy():
    with pytest.raises(ValueError, match="Expected binary accuracy"):
        dapo_ray_trainer.count_binary_reward_groups(["prompt"], [0.5])


def test_dapo_fit_drains_pending_uploads_after_success(monkeypatch):
    trainer = Mock()
    trainer._fit_impl.return_value = "done"
    trainer._hf_pusher = Mock()
    wait = Mock()
    monkeypatch.setattr(dapo_ray_trainer, "wait_for_hf_pusher", wait)

    assert dapo_ray_trainer.RayDAPOTrainer.fit(trainer) == "done"

    wait.assert_called_once_with(trainer._hf_pusher, timeout=1800)


def test_dapo_fit_drains_pending_uploads_after_training_failure(monkeypatch):
    trainer = Mock()
    trainer._fit_impl.side_effect = ValueError("training failed")
    trainer._hf_pusher = Mock()
    wait = Mock()
    monkeypatch.setattr(dapo_ray_trainer, "wait_for_hf_pusher", wait)

    with pytest.raises(ValueError, match="training failed"):
        dapo_ray_trainer.RayDAPOTrainer.fit(trainer)

    wait.assert_called_once_with(trainer._hf_pusher, timeout=1800)


def test_dapo_fit_allows_optional_hf_publication_failure(monkeypatch):
    trainer = Mock()
    trainer._fit_impl.return_value = "done"
    trainer._hf_pusher = Mock()
    trainer.config = SimpleNamespace(trainer={"hf_push": {"required": False}})
    wait = Mock(side_effect=RuntimeError("public storage quota exceeded"))
    monkeypatch.setattr(dapo_ray_trainer, "wait_for_hf_pusher", wait)

    assert dapo_ray_trainer.RayDAPOTrainer.fit(trainer) == "done"
    wait.assert_called_once_with(trainer._hf_pusher, timeout=1800)


def test_dapo_resume_restores_early_stopping_history(tmp_path):
    checkpoint_dir = tmp_path / "global_step_20"
    original = ValidationEarlyStopping(metric="val/score", patience=5)
    original.observe({"val/score": 0.5}, step=0)
    original.observe({"val/score": 0.4}, step=10)
    original.observe({"val/score": 0.45}, step=20)
    original.save(checkpoint_dir)

    trainer = object.__new__(dapo_ray_trainer.RayDAPOTrainer)
    trainer.global_steps = 20
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(resume_mode="auto", default_local_dir=str(tmp_path)))
    restored = ValidationEarlyStopping(metric="val/score", patience=5)

    trainer._restore_early_stopping_state(restored)

    assert restored.best_score == 0.5
    assert restored.best_step == 0
    assert restored.non_improving_rounds == 2
    assert restored.last_observed_step == 20


def test_dapo_resume_migrates_patience_and_persists_terminal_state(tmp_path, monkeypatch):
    checkpoint_dir = tmp_path / "global_step_10"
    original = ValidationEarlyStopping(metric="val/score", patience=2)
    original.observe({"val/score": 0.5}, step=0)
    original.observe({"val/score": 0.4}, step=10)
    original.save(checkpoint_dir)

    trainer = object.__new__(dapo_ray_trainer.RayDAPOTrainer)
    trainer.global_steps = 10
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(resume_mode="auto", default_local_dir=str(tmp_path)))
    restored = ValidationEarlyStopping(metric="val/score", patience=1)
    monkeypatch.setenv("EARLY_STOPPING_MIGRATE_PATIENCE_FROM", "2")

    assert trainer._restore_early_stopping_state(restored)
    assert restored.last_observed_triggered
    persisted = ValidationEarlyStopping(metric="val/score", patience=1)
    persisted.load(checkpoint_dir)
    assert persisted.last_observed_triggered


def test_dapo_finalizes_restored_terminal_early_stop_without_training():
    trainer = object.__new__(dapo_ray_trainer.RayDAPOTrainer)
    trainer.global_steps = 10
    trainer._save_checkpoint = Mock()
    trainer._write_run_outcome = Mock()
    stopper = ValidationEarlyStopping(metric="val/score", patience=1)
    stopper.observe({"val/score": 0.5}, step=0)
    stopper.observe({"val/score": 0.4}, step=10)

    assert trainer._finalize_restored_early_stop(stopper)
    trainer._save_checkpoint.assert_called_once_with(permanent=True, replicas_asleep=True)
    trainer._write_run_outcome.assert_called_once_with(
        early_stopping=stopper,
        stop_reason="early_stopping",
    )


def test_dapo_resume_refuses_to_reset_missing_early_stopping_history(tmp_path):
    trainer = object.__new__(dapo_ray_trainer.RayDAPOTrainer)
    trainer.global_steps = 20
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(resume_mode="auto", default_local_dir=str(tmp_path)))
    stopper = ValidationEarlyStopping(metric="val/score", patience=5)

    with pytest.raises(FileNotFoundError, match="refusing to reset"):
        trainer._restore_early_stopping_state(stopper)


def test_dapo_seeds_precheckpoint_early_stopping_history_at_step_zero(tmp_path, monkeypatch):
    trainer = object.__new__(dapo_ray_trainer.RayDAPOTrainer)
    trainer.global_steps = 0
    stopper = ValidationEarlyStopping(metric="val/score", patience=2)
    monkeypatch.setenv("GEMMA4_MODEL", "google/gemma-4-26B-A4B")
    monkeypatch.setenv("DIFFICULTY_DATASET", "hard")
    monkeypatch.setenv(
        "EARLY_STOPPING_LEGACY_STATE_B64",
        _legacy_history_payload(checkpoint_step=0, best_score=0.10625),
    )

    assert trainer._restore_early_stopping_state(stopper)
    assert stopper.best_score == 0.10625
    assert stopper.best_step == 0
    assert stopper.last_observed_step == 0
    assert not (tmp_path / "global_step_0").exists()


def test_dapo_merges_better_precheckpoint_history_into_first_checkpoint(tmp_path, monkeypatch):
    checkpoint_dir = tmp_path / "global_step_1"
    incomplete = ValidationEarlyStopping(metric="val/score", patience=2)
    incomplete.observe({"val/score": 0.09375}, step=0)
    incomplete.save(checkpoint_dir)

    trainer = object.__new__(dapo_ray_trainer.RayDAPOTrainer)
    trainer.global_steps = 1
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(resume_mode="auto", default_local_dir=str(tmp_path)))
    restored = ValidationEarlyStopping(metric="val/score", patience=2)
    monkeypatch.setenv("GEMMA4_MODEL", "google/gemma-4-26B-A4B")
    monkeypatch.setenv("DIFFICULTY_DATASET", "hard")
    monkeypatch.setenv(
        "EARLY_STOPPING_LEGACY_STATE_B64",
        _legacy_history_payload(checkpoint_step=0, best_score=0.10625),
    )

    assert trainer._restore_early_stopping_state(restored)
    assert restored.best_score == 0.10625
    assert restored.best_step == 0
    persisted = ValidationEarlyStopping(metric="val/score", patience=2)
    persisted.load(checkpoint_dir)
    assert persisted.best_score == 0.10625


def test_dapo_skips_startup_validation_on_resume_but_not_fresh_or_val_only():
    trainer = object.__new__(dapo_ray_trainer.RayDAPOTrainer)
    trainer.config = SimpleNamespace(trainer={"val_before_train": True, "val_only": False})

    trainer.global_steps = 0
    assert trainer._should_run_initial_validation(restored_early_stopping_history=False)
    assert not trainer._should_run_initial_validation(restored_early_stopping_history=True)

    trainer.global_steps = 1
    assert not trainer._should_run_initial_validation(restored_early_stopping_history=False)

    trainer.config = SimpleNamespace(trainer={"val_before_train": True, "val_only": True})
    assert trainer._should_run_initial_validation(restored_early_stopping_history=True)


def _checkpoint_config(tmp_path, *, free_cache_engine=False):
    # _save_checkpoint parks the vLLM replicas first when rollout.free_cache_engine is set.
    return SimpleNamespace(
        trainer=SimpleNamespace(default_local_dir=str(tmp_path)),
        actor_rollout_ref=SimpleNamespace(rollout={"free_cache_engine": free_cache_engine}),
    )


@pytest.mark.parametrize("replicas_asleep", [False, True])
def test_dapo_checkpoint_parks_awake_replicas_before_saving(tmp_path, monkeypatch, replicas_asleep):
    trainer = object.__new__(dapo_ray_trainer.RayDAPOTrainer)
    trainer.global_steps = 10
    trainer.config = _checkpoint_config(tmp_path, free_cache_engine=True)
    trainer._validation_early_stopping = None
    events = []
    trainer.checkpoint_manager = SimpleNamespace(sleep_replicas=lambda: events.append("sleep"))
    monkeypatch.setattr(
        dapo_ray_trainer.RayPPOTrainer, "_save_checkpoint", lambda self, *, save_hf_model=None: events.append("save")
    )
    monkeypatch.delenv("FULL_CHECKPOINT_S3_URI", raising=False)

    trainer._save_checkpoint(replicas_asleep=replicas_asleep)

    assert events == (["save"] if replicas_asleep else ["sleep", "save"])


def test_dapo_checkpoint_persists_early_stopping_before_remote_upload(tmp_path, monkeypatch):
    trainer = object.__new__(dapo_ray_trainer.RayDAPOTrainer)
    trainer.global_steps = 20
    trainer.config = _checkpoint_config(tmp_path)
    trainer._validation_early_stopping = ValidationEarlyStopping(metric="val/score", patience=5)
    trainer._validation_early_stopping.observe({"val/score": 0.5}, step=20)
    state_path = tmp_path / "global_step_20" / EARLY_STOPPING_STATE_FILENAME

    def fake_base_save(self, *, save_hf_model=None):
        assert self is trainer
        assert save_hf_model is True
        assert state_path.is_file()

    upload = Mock(side_effect=lambda *_args: state_path.is_file() or pytest.fail("missing state"))
    helper = SimpleNamespace(upload_checkpoint=upload)
    monkeypatch.setattr(dapo_ray_trainer.RayPPOTrainer, "_save_checkpoint", fake_base_save)
    monkeypatch.setattr(
        dapo_ray_trainer.RayDAPOTrainer,
        "_full_checkpoint_helper",
        staticmethod(lambda: helper),
    )
    monkeypatch.setenv("FULL_CHECKPOINT_S3_URI", "s3://bucket/run")

    trainer._save_checkpoint()

    upload.assert_called_once_with(tmp_path, 20, "s3://bucket/run")


def test_dapo_rolling_checkpoint_omits_hf_export_and_uses_rolling_upload(tmp_path, monkeypatch):
    trainer = object.__new__(dapo_ray_trainer.RayDAPOTrainer)
    trainer.global_steps = 21
    trainer.config = _checkpoint_config(tmp_path)
    trainer._validation_early_stopping = None
    base_saves = []

    def fake_base_save(self, *, save_hf_model=None):
        assert self is trainer
        base_saves.append(save_hf_model)

    rolling_upload = Mock()
    permanent_upload = Mock()
    retire = Mock()
    helper = SimpleNamespace(
        upload_checkpoint=permanent_upload,
        upload_rolling_checkpoint=rolling_upload,
        retire_rolling_checkpoint=retire,
    )
    monkeypatch.setattr(dapo_ray_trainer.RayPPOTrainer, "_save_checkpoint", fake_base_save)
    monkeypatch.setattr(
        dapo_ray_trainer.RayDAPOTrainer,
        "_full_checkpoint_helper",
        staticmethod(lambda: helper),
    )
    monkeypatch.setenv("FULL_CHECKPOINT_S3_URI", "s3://bucket/run")
    monkeypatch.setenv("ROLLING_CHECKPOINT_ENABLED", "True")
    monkeypatch.setenv("ROLLING_CHECKPOINT_FREQ", "1")

    trainer._save_checkpoint(permanent=False)

    assert base_saves == [False]
    rolling_upload.assert_called_once_with(tmp_path, 21, "s3://bucket/run")
    permanent_upload.assert_not_called()
    retire.assert_not_called()


def test_dapo_permanent_checkpoint_retires_rolling_state(tmp_path, monkeypatch):
    trainer = object.__new__(dapo_ray_trainer.RayDAPOTrainer)
    trainer.global_steps = 30
    trainer.config = _checkpoint_config(tmp_path)
    trainer._validation_early_stopping = None
    base_saves = []

    monkeypatch.setattr(
        dapo_ray_trainer.RayPPOTrainer,
        "_save_checkpoint",
        lambda self, *, save_hf_model=None: base_saves.append(save_hf_model),
    )
    helper = SimpleNamespace(
        upload_checkpoint=Mock(),
        upload_rolling_checkpoint=Mock(),
        retire_rolling_checkpoint=Mock(),
    )
    monkeypatch.setattr(
        dapo_ray_trainer.RayDAPOTrainer,
        "_full_checkpoint_helper",
        staticmethod(lambda: helper),
    )
    monkeypatch.setenv("FULL_CHECKPOINT_S3_URI", "s3://bucket/run")
    monkeypatch.setenv("ROLLING_CHECKPOINT_ENABLED", "True")

    trainer._save_checkpoint(permanent=True)

    assert base_saves == [True]
    helper.upload_checkpoint.assert_called_once_with(tmp_path, 30, "s3://bucket/run")
    helper.retire_rolling_checkpoint.assert_called_once_with("s3://bucket/run", 30)
    helper.upload_rolling_checkpoint.assert_not_called()
