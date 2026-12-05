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

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import transformers
from omegaconf import OmegaConf

from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import SFTTensorCollator

needs_gemma4 = pytest.mark.skipif(
    importlib.util.find_spec("transformers.models.gemma4") is None,
    reason=f"transformers {transformers.__version__} has no Gemma 4 model; run under .venv-gemma4 (transformers 5)",
)


class _Tokenizer:
    """FullVocabDistillDataset reads len() (vocabulary including added special tokens) and pad_token_id."""

    pad_token_id = 0

    def __init__(self, size: int):
        self.size = size

    def __len__(self) -> int:
        return self.size


@needs_gemma4
def test_gemma4_parameter_cast_preserves_fp32_rotary_buffers():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

    from verl.workers.engine.fsdp.transformer_impl import _cast_module_parameters_preserving_buffers

    config = Gemma4TextConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
    )
    module = torch.nn.Module()
    module.rotary = Gemma4TextRotaryEmbedding(config)
    module.projection = torch.nn.Linear(16, 16, bias=False)
    expected_buffers = {name: buffer.clone() for name, buffer in module.named_buffers()}

    _cast_module_parameters_preserving_buffers(module, torch.bfloat16)

    assert {parameter.dtype for parameter in module.parameters()} == {torch.bfloat16}
    assert expected_buffers
    for name, buffer in module.named_buffers():
        assert buffer.dtype == torch.float32
        torch.testing.assert_close(buffer, expected_buffers[name], rtol=0, atol=0)


@needs_gemma4
def test_gemma4_skip_lm_head_returns_only_selected_hidden_states():
    # Importing the FSDP implementation installs the guarded Gemma 4 patch.
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

    import verl.workers.engine.fsdp.transformer_impl  # noqa: F401

    class DummyBackbone(torch.nn.Module):
        def __init__(self, hidden_states):
            super().__init__()
            self.hidden_states = hidden_states

        def forward(self, *args, **kwargs):
            del args, kwargs
            return SimpleNamespace(
                last_hidden_state=self.hidden_states,
                past_key_values="cache",
                hidden_states=(self.hidden_states,),
                attentions=None,
                image_hidden_states=None,
                audio_hidden_states=None,
                shared_kv_states={3: "shared"},
            )

    model = object.__new__(Gemma4ForConditionalGeneration)
    torch.nn.Module.__init__(model)
    hidden_states = torch.arange(120, dtype=torch.float32).reshape(4, 5, 6)
    model.model = DummyBackbone(hidden_states)

    selected = torch.tensor([0, 3, 1, 4, 2], dtype=torch.long)
    selected_batches = torch.tensor([0, 0, 1, 2, 3], dtype=torch.long)
    output = model(
        input_ids=torch.ones((4, 5), dtype=torch.long),
        logits_to_keep=selected,
        logits_to_keep_batch_indices=selected_batches,
        skip_lm_head=True,
        return_dict=True,
    )

    torch.testing.assert_close(output.logits, hidden_states[selected_batches, selected, :].unsqueeze(0))
    assert output.loss is None
    assert output.past_key_values == "cache"
    assert output.shared_kv_states == {3: "shared"}


def test_distill_lm_head_uses_explicit_gemma4_softcap():
    scripts_dir = Path(__file__).parents[3] / "rl-distill-scripts"
    sys.path.insert(0, str(scripts_dir))
    from full_vocab_kl_loss import FullVocabKLLoss

    loss = FullVocabKLLoss(teacher_model_path="unused")
    lm_head = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        lm_head.weight.copy_(torch.eye(2))

    hidden = torch.tensor([[100.0, -100.0]])
    config_with_removed_softcap = SimpleNamespace(final_logit_softcapping=None)
    logits = loss._apply_lm_head(
        lm_head,
        hidden,
        config_with_removed_softcap,
        logit_softcap_override=30.0,
    )
    expected = torch.tanh(hidden / 30.0) * 30.0
    torch.testing.assert_close(logits, expected)


def test_precomputed_topk_partial_kl_matches_reference_and_backpropagates():
    scripts_dir = Path(__file__).parents[3] / "rl-distill-scripts"
    sys.path.insert(0, str(scripts_dir))
    from full_vocab_kl_loss import FullVocabKLLoss

    top_k = 2
    vocab_size = 7
    teacher_full_logits = torch.tensor(
        [
            [0.1, 1.2, -0.3, 0.0, 0.5, -0.7, 0.2],
            [0.7, -0.1, 0.3, 1.5, -0.5, 0.2, 0.0],
            [1.0, 0.2, -0.4, 0.6, 0.1, -0.2, 0.4],
            [-0.3, 0.8, 1.1, 0.2, -0.6, 0.4, 0.0],
        ]
    )
    teacher_full_logprobs = teacher_full_logits.log_softmax(dim=-1)
    teacher_topk_logprobs, teacher_topk_ids = teacher_full_logprobs.topk(top_k, dim=-1)

    samples = [
        {
            "input_ids": torch.tensor([1, 2, 3, 4]),
            "position_ids": torch.arange(4),
            "loss_mask": torch.tensor([0, 0, 1, 1]),
            "teacher_topk_token_ids": teacher_topk_ids[:2].to(torch.int32).flatten(),
            "teacher_topk_logprobs": teacher_topk_logprobs[:2].to(torch.float16).flatten(),
        },
        {
            "input_ids": torch.tensor([1, 5, 6]),
            "position_ids": torch.arange(3),
            "loss_mask": torch.tensor([0, 1, 1]),
            "teacher_topk_token_ids": teacher_topk_ids[2:].to(torch.int32).flatten(),
            "teacher_topk_logprobs": teacher_topk_logprobs[2:].to(torch.float16).flatten(),
        },
    ]
    collated = SFTTensorCollator("no_padding")(samples)
    data = tu.get_tensordict(
        collated,
        non_tensor_dict={"sp_size": 1, "pad_token_id": 0, "pad_mode": "no_padding"},
    )

    student_logits = torch.randn(1, 7, vocab_size, requires_grad=True)
    loss_impl = FullVocabKLLoss(
        precomputed_topk=True,
        top_k=top_k,
        chunk_size=1,
    )
    output = loss_impl(student_logits=student_logits, data=data)

    active_indices = torch.tensor([1, 2, 4, 5])
    active_student_logprobs = student_logits[0, active_indices].log_softmax(dim=-1)
    stored_teacher_logprobs = teacher_topk_logprobs.to(torch.float16).float()
    expected_student_topk_logprobs = active_student_logprobs.gather(1, teacher_topk_ids)
    expected_kl = (stored_teacher_logprobs.exp() * (stored_teacher_logprobs - expected_student_topk_logprobs)).sum(
        dim=-1
    )
    expected_teacher_mass = stored_teacher_logprobs.exp().sum(dim=-1)
    expected_student_mass = expected_student_topk_logprobs.exp().sum(dim=-1)

    torch.testing.assert_close(output["full_vocab_kl"][0, active_indices], expected_kl)
    torch.testing.assert_close(output["teacher_topk_mass"][0, active_indices], expected_teacher_mass)
    torch.testing.assert_close(output["student_topk_mass"][0, active_indices], expected_student_mass)
    output["full_vocab_kl"].sum().backward()
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()
    assert student_logits.grad.abs().sum() > 0


def test_precomputed_topk_hidden_projection_checkpoints_full_vocab_activations():
    scripts_dir = Path(__file__).parents[3] / "rl-distill-scripts"
    sys.path.insert(0, str(scripts_dir))
    from full_vocab_kl_loss import FullVocabKLLoss

    top_k = 2
    vocab_size = 257
    samples = [
        {
            "input_ids": torch.tensor([1, 2, 3, 4]),
            "position_ids": torch.arange(4),
            "loss_mask": torch.tensor([0, 0, 1, 1]),
            "teacher_topk_token_ids": torch.tensor([[1, 2], [3, 4]], dtype=torch.int32).flatten(),
            "teacher_topk_logprobs": torch.tensor([[-0.1, -1.0], [-0.2, -1.2]], dtype=torch.float16).flatten(),
        },
        {
            "input_ids": torch.tensor([1, 5, 6]),
            "position_ids": torch.arange(3),
            "loss_mask": torch.tensor([0, 1, 1]),
            "teacher_topk_token_ids": torch.tensor([[5, 6], [7, 8]], dtype=torch.int32).flatten(),
            "teacher_topk_logprobs": torch.tensor([[-0.3, -1.3], [-0.4, -1.4]], dtype=torch.float16).flatten(),
        },
    ]
    collated = SFTTensorCollator("no_padding")(samples)
    data = tu.get_tensordict(
        collated,
        non_tensor_dict={"sp_size": 1, "pad_token_id": 0, "pad_mode": "no_padding"},
    )
    active_indices = torch.tensor([1, 2, 4, 5])
    hidden = torch.randn(1, 4, 8, requires_grad=True)
    lm_head = torch.nn.Linear(8, vocab_size, bias=False)
    loss_impl = FullVocabKLLoss(
        precomputed_topk=True,
        top_k=top_k,
        chunk_size=1,
        checkpoint_student_chunks=True,
    )

    saved_shapes = []

    def pack(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        output = loss_impl(
            student_hidden=hidden,
            student_active_flat_idx=active_indices,
            student_lm_head=lm_head,
            student_config=SimpleNamespace(final_logit_softcapping=None),
            data=data,
        )

    assert not any(shape and shape[-1] == vocab_size for shape in saved_shapes)
    output["full_vocab_kl"].sum().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    assert lm_head.weight.grad is not None and torch.isfinite(lm_head.weight.grad).all()


def test_precomputed_topk_microbatch_two_matches_two_accumulated_microbatches():
    scripts_dir = Path(__file__).parents[3] / "rl-distill-scripts"
    sys.path.insert(0, str(scripts_dir))
    from full_vocab_kl_loss import FullVocabKLLoss

    torch.manual_seed(7)
    top_k = 2
    vocab_size = 11
    hidden_size = 5
    samples = [
        {
            "input_ids": torch.tensor([1, 2, 3, 4]),
            "position_ids": torch.arange(4),
            "loss_mask": torch.tensor([0, 0, 1, 1]),
            "teacher_topk_token_ids": torch.tensor([[1, 2], [3, 4]], dtype=torch.int32).flatten(),
            "teacher_topk_logprobs": torch.tensor([[-0.3, -1.1], [-0.4, -1.2]], dtype=torch.float16).flatten(),
        },
        {
            "input_ids": torch.tensor([1, 5, 6]),
            "position_ids": torch.arange(3),
            "loss_mask": torch.tensor([0, 1, 1]),
            "teacher_topk_token_ids": torch.tensor([[5, 6], [7, 8]], dtype=torch.int32).flatten(),
            "teacher_topk_logprobs": torch.tensor([[-0.5, -1.3], [-0.6, -1.4]], dtype=torch.float16).flatten(),
        },
    ]
    hidden_values = torch.randn(1, 4, hidden_size)
    head_weight = torch.randn(vocab_size, hidden_size)

    def make_data(selected_samples):
        collated = SFTTensorCollator("no_padding")(selected_samples)
        data = tu.get_tensordict(
            collated,
            non_tensor_dict={
                "sp_size": 1,
                "pad_token_id": 0,
                "pad_mode": "no_padding",
                "dp_size": 1,
                "batch_num_tokens": 4,
            },
        )
        return data

    def reduce_output(loss_impl, output, data):
        offsets = data["input_ids"].offsets()
        model_output = {
            key: torch.nested.nested_tensor_from_jagged(value.squeeze(0), offsets) for key, value in output.items()
        }
        return loss_impl(model_output=model_output, data=data)[0]

    combined_data = make_data(samples)
    combined_hidden = hidden_values.clone().requires_grad_(True)
    combined_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
    combined_head.weight.data.copy_(head_weight)
    combined_loss_impl = FullVocabKLLoss(
        precomputed_topk=True,
        top_k=top_k,
        chunk_size=3,
        checkpoint_student_chunks=True,
    )
    combined_output = combined_loss_impl(
        student_hidden=combined_hidden,
        student_active_flat_idx=torch.tensor([1, 2, 4, 5]),
        student_lm_head=combined_head,
        student_config=SimpleNamespace(final_logit_softcapping=None),
        data=combined_data,
    )
    combined_loss = reduce_output(combined_loss_impl, combined_output, combined_data)
    combined_loss.backward()

    split_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
    split_head.weight.data.copy_(head_weight)
    split_hidden = [
        hidden_values[:, :2].clone().requires_grad_(True),
        hidden_values[:, 2:].clone().requires_grad_(True),
    ]
    split_loss_impl = FullVocabKLLoss(
        precomputed_topk=True,
        top_k=top_k,
        chunk_size=3,
        checkpoint_student_chunks=True,
    )
    split_loss = torch.zeros(())
    for sample, hidden in zip(samples, split_hidden, strict=True):
        data = make_data([sample])
        output = split_loss_impl(
            student_hidden=hidden,
            student_active_flat_idx=torch.tensor([1, 2] if len(sample["input_ids"]) == 4 else [0, 1]),
            student_lm_head=split_head,
            student_config=SimpleNamespace(final_logit_softcapping=None),
            data=data,
        )
        split_loss = split_loss + reduce_output(split_loss_impl, output, data)
    split_loss.backward()

    torch.testing.assert_close(combined_loss, split_loss)
    torch.testing.assert_close(combined_hidden.grad, torch.cat([hidden.grad for hidden in split_hidden], dim=1))
    torch.testing.assert_close(combined_head.weight.grad, split_head.weight.grad)


def test_precomputed_topk_dataset_flattens_response_targets_for_no_padding(tmp_path):
    scripts_dir = Path(__file__).parents[3] / "rl-distill-scripts"
    sys.path.insert(0, str(scripts_dir))
    from full_vocab_distill_dataset import FullVocabDistillDataset

    parquet = tmp_path / "traces.parquet"
    frame = pd.DataFrame(
        {
            "input_ids": [[1, 2, 3, 4], [1, 5, 6]],
            "response_mask": [[0, 0, 1, 1], [0, 1, 1]],
            "teacher_topk_token_ids": [
                [[1, 2], [3, 4]],
                [[2, 3], [4, 5]],
            ],
            "teacher_topk_logprobs": [
                [[-0.5, -1.5], [-0.6, -1.6]],
                [[-0.7, -1.7], [-0.8, -1.8]],
            ],
        }
    )
    frame.to_parquet(parquet, index=False)
    config = OmegaConf.create(
        {
            "pad_mode": "no_padding",
            "max_length": 16,
            "truncation": "error",
            "shuffle": False,
            "use_precomputed_topk": True,
            "teacher_topk_width": 2,
        }
    )
    tokenizer = _Tokenizer(7)
    dataset = FullVocabDistillDataset(str(parquet), tokenizer, config)

    first = dataset[0]
    assert first["teacher_topk_token_ids"].shape == (4,)
    assert first["teacher_topk_token_ids"].dtype == torch.int32
    assert first["teacher_topk_logprobs"].shape == (4,)
    assert first["teacher_topk_logprobs"].dtype == torch.float16

    collated = SFTTensorCollator("no_padding")([dataset[0], dataset[1]])
    data = tu.get_tensordict(collated)
    chunks = tu.chunk_tensordict(data, chunks=2)
    assert [chunk["teacher_topk_token_ids"].values().numel() for chunk in chunks] == [4, 4]


def test_precomputed_topk_left_truncation_rejects_trace_without_retained_prompt(tmp_path):
    scripts_dir = Path(__file__).parents[3] / "rl-distill-scripts"
    sys.path.insert(0, str(scripts_dir))
    from full_vocab_distill_dataset import FullVocabDistillDataset

    parquet = tmp_path / "traces.parquet"
    pd.DataFrame(
        {
            "input_ids": [[10, 11, 12, 13, 14]],
            "response_mask": [[0, 1, 1, 1, 1]],
            "teacher_topk_token_ids": [[[1, 2], [3, 4], [5, 6], [1, 3]]],
            "teacher_topk_logprobs": [[[-0.5, -1.5], [-0.6, -1.6], [-0.7, -1.7], [-0.8, -1.8]]],
        }
    ).to_parquet(parquet, index=False)
    config = OmegaConf.create(
        {
            "pad_mode": "no_padding",
            "max_length": 3,
            "truncation": "left",
            "shuffle": False,
            "use_precomputed_topk": True,
            "teacher_topk_width": 2,
        }
    )
    dataset = FullVocabDistillDataset(
        str(parquet),
        _Tokenizer(16),
        config,
    )

    with pytest.raises(ValueError, match="retain both prompt and response"):
        dataset[0]


def _tail_bucket_case(tail_bucket, head_logit=3.0):
    scripts_dir = Path(__file__).parents[3] / "rl-distill-scripts"
    sys.path.insert(0, str(scripts_dir))
    from full_vocab_kl_loss import FullVocabKLLoss

    top_k, vocab_size = 2, 7
    teacher_full_logprobs = torch.tensor(
        [[0.1, 1.2, -0.3, 0.0, 0.5, -0.7, 0.2], [0.7, -0.1, 0.3, 1.5, -0.5, 0.2, 0.0]]
    ).log_softmax(dim=-1)
    teacher_topk_logprobs, teacher_topk_ids = teacher_full_logprobs.topk(top_k, dim=-1)
    samples = [
        {
            "input_ids": torch.tensor([1, 2, 3]),
            "position_ids": torch.arange(3),
            "loss_mask": torch.tensor([0, 1, 1]),
            "teacher_topk_token_ids": teacher_topk_ids.to(torch.int32).flatten(),
            "teacher_topk_logprobs": teacher_topk_logprobs.to(torch.float16).flatten(),
        }
    ]
    collated = SFTTensorCollator("no_padding")(samples)
    data = tu.get_tensordict(collated, non_tensor_dict={"sp_size": 1, "pad_token_id": 0, "pad_mode": "no_padding"})
    # a student whose mass is concentrated on the teacher's top-k: far less tail mass than the teacher
    student_logits = torch.full((1, 3, vocab_size), -4.0)
    for pos, ids in zip((0, 1), teacher_topk_ids):
        student_logits[0, pos, ids] = head_logit
    student_logits.requires_grad_(True)
    loss_impl = FullVocabKLLoss(precomputed_topk=True, top_k=top_k, chunk_size=1, tail_bucket=tail_bucket)
    output = loss_impl(student_logits=student_logits, data=data)
    return output, student_logits, teacher_topk_logprobs.to(torch.float16).float(), teacher_topk_ids


def test_precomputed_topk_tail_bucket_is_coarse_grained_forward_kl():
    output, student_logits, stored, ids = _tail_bucket_case(tail_bucket=True)
    student_logprobs = student_logits[0, :2].detach().log_softmax(dim=-1)
    q_head = student_logprobs.gather(1, ids).exp()
    p_head = stored.exp()
    p_tail, q_tail = 1 - p_head.sum(-1), 1 - q_head.sum(-1)
    expected = (p_head * (p_head.log() - q_head.log())).sum(-1) + p_tail * (p_tail.log() - q_tail.log())
    torch.testing.assert_close(output["full_vocab_kl"][0, :2], expected, rtol=1e-4, atol=1e-5)


def test_precomputed_topk_tail_bucket_grows_a_too_small_student_tail():
    def tail_mass_after_step(tail_bucket):
        output, student_logits, _, ids = _tail_bucket_case(tail_bucket)
        output["full_vocab_kl"].sum().backward()
        stepped = (student_logits - 1.0 * student_logits.grad)[0, :2].detach().softmax(-1)
        before = student_logits[0, :2].detach().softmax(-1)
        tail = lambda probs: 1 - probs.gather(1, ids).sum(-1)
        return tail(before), tail(stepped)

    before, after = tail_mass_after_step(tail_bucket=True)
    assert (after > before).all()          # bucket term pulls the student's tail mass up toward the teacher's
    before, after = tail_mass_after_step(tail_bucket=False)
    assert (after < before).all()          # plain top-k sum pushes it further toward zero


def test_precomputed_topk_tail_bucket_keeps_its_gradient_when_the_student_tail_is_tiny():
    # head logit 12 vs tail -4: student tail mass ~3e-7, below the 1e-6 where 1 - sum(q_head) cancels to a clamped constant
    output, student_logits, _, ids = _tail_bucket_case(tail_bucket=True, head_logit=12.0)
    output["full_vocab_kl"].sum().backward()
    grad = student_logits.grad[0, :2]
    tail_grad = grad.scatter(1, ids, 0.0)
    assert torch.isfinite(grad).all()
    assert (tail_grad.sum(-1) < -1e-3).all()   # descent still raises the tail logits toward the teacher's tail mass
