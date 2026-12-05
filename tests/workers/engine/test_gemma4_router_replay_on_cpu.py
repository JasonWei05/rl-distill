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

from __future__ import annotations

import functools
import importlib.util
from types import SimpleNamespace

import pytest
import torch
import transformers
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from verl.models.transformers.gemma4_router_replay import (
    patch_gemma4_router_replay,
    replay_router_weights,
    routed_experts_to_model_input,
    validate_routed_experts,
)

needs_gemma4 = pytest.mark.skipif(
    importlib.util.find_spec("transformers.models.gemma4") is None,
    reason=f"transformers {transformers.__version__} has no Gemma 4 model; run under .venv-gemma4 (transformers 5)",
)


def _config(*, layers=2, experts=4, top_k=2):
    return SimpleNamespace(
        model_type="gemma4_text",
        num_hidden_layers=layers,
        num_experts=experts,
        top_k_experts=top_k,
    )


def test_replay_router_weights_matches_prime_rl_semantics_and_backpropagates():
    logits = torch.tensor(
        [[1.5, -0.5, 0.1, 0.8], [-0.2, 1.1, 0.4, -0.7]],
        requires_grad=True,
    )
    probabilities = logits.softmax(dim=-1)
    per_expert_scale = torch.nn.Parameter(torch.tensor([0.5, 1.0, 1.5, 2.0]))
    rollout_routes = torch.tensor([[[3, 1], [0, 2]]], dtype=torch.uint8)

    weights, indices = replay_router_weights(
        probabilities,
        rollout_routes,
        per_expert_scale,
        top_k=2,
    )

    expected_indices = rollout_routes.reshape(2, 2).long()
    expected = probabilities.gather(-1, expected_indices)
    expected = expected / (expected.sum(-1, keepdim=True) + 1e-20)
    expected = expected * per_expert_scale[expected_indices]
    torch.testing.assert_close(indices, expected_indices)
    torch.testing.assert_close(weights, expected)

    weights.square().sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert per_expert_scale.grad is not None
    assert torch.isfinite(per_expert_scale.grad).all() and per_expert_scale.grad.abs().sum() > 0


@pytest.mark.parametrize(
    ("routes", "message"),
    [
        (torch.zeros(1, 3, 2), "shape"),
        (torch.zeros(1, 3, 2, 2, dtype=torch.float32), "integer dtype"),
        (torch.zeros(1, 3, 1, 2, dtype=torch.int64), "expected 2"),
        (torch.zeros(1, 3, 2, 1, dtype=torch.int64), "top_k"),
        (torch.zeros(1, 3, 2, 2, dtype=torch.int64), "entirely zero"),
        (torch.full((1, 3, 2, 2), 4, dtype=torch.int64), "IDs must be"),
    ],
)
def test_validate_routed_experts_fails_closed(routes, message):
    with pytest.raises((TypeError, ValueError), match=message):
        validate_routed_experts(routes, _config(), expected_batch_size=1, expected_sequence_length=3)


def test_nested_routes_convert_to_packed_and_padded_model_inputs():
    values = torch.arange(16, dtype=torch.uint8).reshape(4, 2, 2) % 4
    offsets = torch.tensor([0, 3, 4], dtype=torch.int64)
    routes = torch.nested.nested_tensor_from_jagged(values, offsets)

    packed = routed_experts_to_model_input(routes, use_remove_padding=True)
    torch.testing.assert_close(packed, values.unsqueeze(0))

    padded = routed_experts_to_model_input(
        routes,
        use_remove_padding=False,
        batch_size=2,
        max_sequence_length=3,
    )
    assert padded.shape == (2, 3, 2, 2)
    torch.testing.assert_close(padded[0], values[:3])
    torch.testing.assert_close(padded[1, 0], values[3])
    torch.testing.assert_close(padded[1, 1:], torch.zeros_like(padded[1, 1:]))


class _ZeroAttention(torch.nn.Module):
    def forward(self, hidden_states, **kwargs):
        assert "routed_experts" not in kwargs
        return torch.zeros_like(hidden_states), None


class _ZeroMLP(torch.nn.Module):
    def forward(self, hidden_states):
        return torch.zeros_like(hidden_states)


class _WeightedExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.indices_seen = []

    def forward(self, hidden_states, top_k_index, top_k_weights):
        self.indices_seen.append(top_k_index.detach().clone())
        expert_values = top_k_index.to(top_k_weights.dtype) + 1
        gain = (top_k_weights * expert_values).sum(dim=-1, keepdim=True).to(hidden_states.dtype)
        return hidden_states * gain


def _tiny_gemma4_config():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    return Gemma4TextConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        head_dim=4,
        global_head_dim=4,
        hidden_size_per_layer_input=0,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=8,
    )


def _tiny_gemma4_decoder_layer():
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer

    patch_gemma4_router_replay()
    config = _tiny_gemma4_config()
    layer = Gemma4TextDecoderLayer(config, layer_idx=1)
    layer.self_attn = _ZeroAttention()
    layer.mlp = _ZeroMLP()
    layer.input_layernorm = torch.nn.Identity()
    layer.post_attention_layernorm = torch.nn.Identity()
    layer.pre_feedforward_layernorm = torch.nn.Identity()
    layer.post_feedforward_layernorm = torch.nn.Identity()
    layer.post_feedforward_layernorm_1 = torch.nn.Identity()
    layer.post_feedforward_layernorm_2 = torch.nn.Identity()
    layer.pre_feedforward_layernorm_2 = torch.nn.Identity()
    layer.experts = _WeightedExperts()
    return layer


@needs_gemma4
@pytest.mark.parametrize("checkpoint", [False, True])
def test_gemma4_decoder_replays_layer_routes_and_backpropagates(checkpoint):
    layer = _tiny_gemma4_decoder_layer()
    if checkpoint:
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = functools.partial(activation_checkpoint, use_reentrant=False)

    hidden_states = torch.randn(2, 3, 8, requires_grad=True)
    routes = torch.zeros(2, 3, 2, 2, dtype=torch.uint8)
    routes[:, :, 0, :] = torch.tensor([0, 1], dtype=torch.uint8)
    routes[:, :, 1, :] = torch.tensor([3, 1], dtype=torch.uint8)

    output = layer(hidden_states, routed_experts=routes)
    output.square().mean().backward()

    expected = routes[:, :, 1, :].reshape(-1, 2).long()
    assert layer.experts.indices_seen
    assert len(layer.experts.indices_seen) == (2 if checkpoint else 1)
    for indices in layer.experts.indices_seen:
        torch.testing.assert_close(indices, expected)
    assert layer.router.proj.weight.grad is not None
    assert torch.isfinite(layer.router.proj.weight.grad).all()
    assert layer.router.proj.weight.grad.abs().sum() > 0
    assert hidden_states.grad is not None and torch.isfinite(hidden_states.grad).all()
    assert not hasattr(layer.router, "_verl_routed_experts")


@needs_gemma4
def test_gemma4_text_model_forwards_each_layers_rollout_routes():
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

    patch_gemma4_router_replay()
    model = Gemma4TextModel(_tiny_gemma4_config())
    for layer in model.layers:
        layer.experts = _WeightedExperts()

    routes = torch.zeros(2, 3, 2, 2, dtype=torch.uint8)
    routes[:, :, 0, :] = torch.tensor([0, 1], dtype=torch.uint8)
    routes[:, :, 1, :] = torch.tensor([3, 2], dtype=torch.uint8)
    output = model(
        input_ids=torch.tensor([[1, 2, 3], [4, 5, 6]]),
        routed_experts=routes,
        use_cache=False,
    ).last_hidden_state
    output.square().mean().backward()

    for layer_idx, layer in enumerate(model.layers):
        expected = routes[:, :, layer_idx, :].reshape(-1, 2).long()
        assert len(layer.experts.indices_seen) == 1
        torch.testing.assert_close(layer.experts.indices_seen[0], expected)
        assert layer.router.proj.weight.grad is not None
        assert torch.isfinite(layer.router.proj.weight.grad).all()
        assert layer.router.proj.weight.grad.abs().sum() > 0


def test_fsdp_actor_config_propagates_r3_to_engine_and_rejects_r2():
    from verl.workers.config.actor import FSDPActorConfig, RouterReplayConfig

    config = FSDPActorConfig(
        strategy="fsdp2",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        router_replay=RouterReplayConfig(mode="R3"),
    )
    assert config.fsdp_config.router_replay.mode == "R3"

    with pytest.raises(ValueError, match="R3 only"):
        FSDPActorConfig(
            strategy="fsdp2",
            rollout_n=1,
            ppo_micro_batch_size_per_gpu=1,
            router_replay=RouterReplayConfig(mode="R2"),
        )


def _fsdp_engine_input_fixture(*, include_routes=True, enable_replay=True):
    from verl.utils import tensordict_utils as tu
    from verl.utils.dataset.dataset_utils import DatasetPadMode
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    offsets = torch.tensor([0, 3, 4], dtype=torch.int64)
    input_ids = torch.nested.nested_tensor_from_jagged(torch.tensor([1, 2, 3, 4]), offsets)
    position_ids = torch.nested.nested_tensor_from_jagged(torch.tensor([0, 1, 2, 0]), offsets)
    tensor_dict = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "temperature": torch.ones(2),
    }
    if include_routes:
        route_values = torch.arange(16, dtype=torch.uint8).reshape(4, 2, 2) % 4
        tensor_dict["routed_experts"] = torch.nested.nested_tensor_from_jagged(route_values, offsets)

    micro_batch = tu.get_tensordict(
        tensor_dict,
        non_tensor_dict={
            "use_remove_padding": False,
            "use_fused_kernels": False,
            "pad_mode": DatasetPadMode.NO_PADDING,
            "pad_token_id": 0,
            "enable_routing_replay": enable_replay,
        },
    )

    engine = object.__new__(FSDPEngineWithLMHead)
    text_config = _config()
    engine.module = SimpleNamespace(config=SimpleNamespace(model_type="gemma4", text_config=text_config))
    engine.engine_config = SimpleNamespace(router_replay=SimpleNamespace(mode="R3"))
    engine.use_ulysses_sp = False
    return engine, micro_batch


def test_fsdp_engine_pads_and_forwards_routes_only_for_r3():
    engine, micro_batch = _fsdp_engine_input_fixture()
    model_inputs, _ = engine.prepare_model_inputs(micro_batch)

    assert model_inputs["routed_experts"].shape == (2, 3, 2, 2)
    torch.testing.assert_close(
        model_inputs["routed_experts"][1, 1:],
        torch.zeros_like(model_inputs["routed_experts"][1, 1:]),
    )

    disabled_engine, disabled_batch = _fsdp_engine_input_fixture(enable_replay=False)
    disabled_inputs, _ = disabled_engine.prepare_model_inputs(disabled_batch)
    assert "routed_experts" not in disabled_inputs


def test_fsdp_engine_r3_fails_when_rollout_routes_are_missing():
    engine, micro_batch = _fsdp_engine_input_fixture(include_routes=False)
    with pytest.raises(ValueError, match="requires routed_experts from rollout"):
        engine.prepare_model_inputs(micro_batch)


def test_fsdp_engine_r3_rejects_ulysses_sequence_parallelism():
    engine, micro_batch = _fsdp_engine_input_fixture()
    engine.use_ulysses_sp = True
    with pytest.raises(NotImplementedError, match="use actor DP only"):
        engine.prepare_model_inputs(micro_batch)
