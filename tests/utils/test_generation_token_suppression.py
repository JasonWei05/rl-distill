from types import SimpleNamespace

import pytest
import torch

from verl.utils.torch_functional import (
    FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE,
    entropy_from_logits,
    entropy_from_logits_with_chunking,
    logprobs_from_logits,
)
from verl.workers.engine.fsdp.transformer_impl import _extract_generation_suppress_token_ids


def _masked_logits(logits: torch.Tensor, suppress_token_ids: tuple[int, ...]) -> torch.Tensor:
    masked = logits.clone()
    masked[..., list(suppress_token_ids)] = -float("inf")
    return masked


@pytest.mark.parametrize("softcap", [None, 3.0])
def test_suppressed_logprobs_match_masked_reference_forward_and_backward(softcap):
    torch.manual_seed(7)
    suppress_token_ids = (2, 7)
    labels = torch.tensor([0, 4, 9, 1])
    grad_output = torch.tensor([0.5, -1.25, 0.75, 2.0])

    actual_logits = torch.randn(4, 11, dtype=torch.float32, requires_grad=True)
    original_logits = actual_logits.detach().clone()
    reference_logits = actual_logits.detach().clone().requires_grad_()

    actual = logprobs_from_logits(
        actual_logits,
        labels,
        inplace_backward=False,
        softcap=softcap,
        suppress_token_ids=suppress_token_ids,
    )
    if softcap is not None:
        reference_logits_for_normalization = torch.tanh(reference_logits / softcap) * softcap
    else:
        reference_logits_for_normalization = reference_logits
    reference = (
        torch.log_softmax(_masked_logits(reference_logits_for_normalization, suppress_token_ids), dim=-1)
        .gather(-1, labels.unsqueeze(-1))
        .squeeze(-1)
    )

    torch.testing.assert_close(actual, reference)
    actual.backward(grad_output)
    reference.backward(grad_output)
    torch.testing.assert_close(actual_logits.grad, reference_logits.grad, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual_logits, original_logits)
    torch.testing.assert_close(
        actual_logits.grad[:, list(suppress_token_ids)],
        torch.zeros_like(actual_logits.grad[:, list(suppress_token_ids)]),
        rtol=0,
        atol=2e-8,
    )


def test_suppressed_target_label_fails_closed():
    logits = torch.randn(2, 8)
    labels = torch.tensor([1, 6])

    with pytest.raises(ValueError, match="generation-suppressed token ID"):
        logprobs_from_logits(logits, labels, suppress_token_ids=(6,))


@pytest.mark.parametrize("chunked", [False, True])
def test_suppressed_entropy_matches_explicit_mask_forward_and_backward(chunked):
    torch.manual_seed(11)
    suppress_token_ids = (1, 5)
    actual_logits = torch.randn(6, 13, dtype=torch.float32, requires_grad=True)
    reference_logits = actual_logits.detach().clone().requires_grad_()

    if chunked:
        actual = entropy_from_logits_with_chunking(actual_logits, chunk_size=2, suppress_token_ids=suppress_token_ids)
    else:
        actual = entropy_from_logits(actual_logits, suppress_token_ids=suppress_token_ids)

    allowed_token_ids = [i for i in range(reference_logits.shape[-1]) if i not in suppress_token_ids]
    allowed_reference_logits = reference_logits[:, allowed_token_ids]
    reference_probs = torch.softmax(allowed_reference_logits, dim=-1)
    reference = torch.logsumexp(allowed_reference_logits, dim=-1) - torch.sum(
        reference_probs * allowed_reference_logits, dim=-1
    )

    torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-6)
    grad_output = torch.linspace(-0.5, 0.75, steps=actual.numel())
    actual.backward(grad_output)
    reference.backward(grad_output)
    torch.testing.assert_close(actual_logits.grad, reference_logits.grad, rtol=4e-5, atol=3e-6)
    torch.testing.assert_close(
        actual_logits.grad[:, list(suppress_token_ids)],
        torch.zeros_like(actual_logits.grad[:, list(suppress_token_ids)]),
        rtol=0,
        atol=2e-8,
    )


@pytest.mark.skipif(
    FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE,
    reason="with flash-attn installed, unsuppressed logprobs_from_logits runs flash-attn's Triton (GPU) "
    "cross-entropy; this CPU test needs a venv without flash-attn (.venv-gemma4)",
)
def test_empty_suppression_preserves_existing_results():
    torch.manual_seed(13)
    logits = torch.randn(5, 9)
    labels = torch.tensor([0, 3, 2, 8, 4])

    torch.testing.assert_close(
        logprobs_from_logits(logits, labels, inplace_backward=False, suppress_token_ids=()),
        logprobs_from_logits(logits, labels, inplace_backward=False),
    )
    torch.testing.assert_close(
        entropy_from_logits(logits, suppress_token_ids=[]),
        entropy_from_logits(logits),
    )


def test_extract_generation_suppress_token_ids_from_text_config():
    module = SimpleNamespace(
        generation_config=SimpleNamespace(suppress_tokens=[7, 2, 7]),
        config=SimpleNamespace(text_config=SimpleNamespace(vocab_size=10)),
    )

    assert _extract_generation_suppress_token_ids(module) == (7, 2)


def test_extract_generation_suppress_token_ids_validates_vocabulary():
    module = SimpleNamespace(
        generation_config=SimpleNamespace(suppress_tokens=[10]),
        config=SimpleNamespace(vocab_size=10),
    )

    with pytest.raises(ValueError, match="outside vocabulary size 10"):
        _extract_generation_suppress_token_ids(module)
