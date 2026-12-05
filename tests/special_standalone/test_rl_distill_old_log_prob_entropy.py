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

from types import SimpleNamespace

import pytest
import torch

from verl.trainer.ppo import ray_trainer


class _FakeBatch:
    def __init__(self, tensordict):
        self.tensordict = tensordict

    def to_tensordict(self):
        return self.tensordict


@pytest.mark.parametrize(
    ("calculate_entropy", "entropy_coeff", "expected"),
    [(False, 0.0, False), (True, 0.0, True), (False, 0.01, True)],
)
def test_should_calculate_old_log_prob_entropy(calculate_entropy, entropy_coeff, expected):
    actor_config = {"calculate_entropy": calculate_entropy, "entropy_coeff": entropy_coeff}

    assert ray_trainer.should_calculate_old_log_prob_entropy(actor_config) is expected


@pytest.mark.parametrize("calculate_entropy", [False, True])
def test_compute_old_log_prob_only_materializes_requested_entropy(monkeypatch, calculate_entropy):
    batch_tensordict = object()
    assigned_metadata = {}
    log_probs = torch.tensor([0.25])
    entropy = torch.tensor([0.75])
    worker_output = {
        "log_probs": log_probs,
        "routed_experts": None,
        "metrics": {"mfu": 0.5},
    }
    if calculate_entropy:
        worker_output["entropy"] = entropy

    actor_rollout_wg = SimpleNamespace(compute_log_prob=lambda data: worker_output)
    trainer = object.__new__(ray_trainer.RayPPOTrainer)
    trainer.use_legacy_worker_impl = "disable"
    trainer.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            actor={"calculate_entropy": calculate_entropy, "entropy_coeff": 0.0}
        )
    )
    trainer.actor_rollout_wg = actor_rollout_wg

    monkeypatch.setattr(ray_trainer, "left_right_2_no_padding", lambda data: data)
    monkeypatch.setattr(ray_trainer, "no_padding_2_padding", lambda tensor, data: tensor)
    monkeypatch.setattr(
        ray_trainer.tu,
        "assign_non_tensor",
        lambda data, **kwargs: assigned_metadata.update(kwargs),
    )
    monkeypatch.setattr(ray_trainer.tu, "get", lambda data, key: data.get(key))
    monkeypatch.setattr(ray_trainer.tu, "get_tensordict", lambda data: data)
    monkeypatch.setattr(
        ray_trainer.DataProto,
        "from_tensordict",
        staticmethod(lambda data: SimpleNamespace(batch=data)),
    )

    old_log_prob, mfu = ray_trainer.RayPPOTrainer._compute_old_log_prob(
        trainer, _FakeBatch(batch_tensordict)
    )

    assert assigned_metadata == {"calculate_entropy": calculate_entropy, "compute_loss": False}
    assert old_log_prob.batch["old_log_probs"] is log_probs
    assert ("entropys" in old_log_prob.batch) is calculate_entropy
    if calculate_entropy:
        assert old_log_prob.batch["entropys"] is entropy
    assert mfu == 0.5
