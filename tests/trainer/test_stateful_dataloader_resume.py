"""Resumed sampling must match uninterrupted epochs, including the last batch."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import RandomSampler

# Exercise the real helper without importing the unrelated Ray/model runtime.
_path = Path(__file__).resolve().parents[2] / "verl/utils/dataset/stateful_resume.py"
_spec = importlib.util.spec_from_file_location("stateful_resume", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
restore_dataloader_state = _module.restore_dataloader_state


def make_loader(workers, persistent, *, size=37, batch_size=8):
    data = list(range(size))
    sampler = RandomSampler(data, generator=torch.Generator().manual_seed(42))
    return StatefulDataLoader(
        data, batch_size=batch_size, sampler=sampler, drop_last=True,
        num_workers=workers, persistent_workers=persistent,
    )


@pytest.mark.parametrize("workers,persistent", [(0, False), (2, False), (2, True), (8, False)])
@pytest.mark.parametrize("completed_epoch", [0, 2])
def test_boundary_resume_preserves_following_epochs(workers, persistent, completed_epoch):
    original = make_loader(workers, persistent)
    for _ in range(completed_epoch):
        list(original)
    iterator = iter(original)
    current = [next(iterator).tolist() for _ in range(len(original))]
    state = deepcopy(original.state_dict())  # Before final StopIteration, as in training.
    with pytest.raises(StopIteration):
        next(iterator)
    expected = [[batch.tolist() for batch in original] for _ in range(2)]

    resumed = make_loader(workers, persistent)
    assert restore_dataloader_state(resumed, state, at_epoch_boundary=True) == "epoch_boundary"
    actual = [[batch.tolist() for batch in resumed] for _ in range(2)]
    assert actual == expected
    assert actual[0] != current


@pytest.mark.parametrize("workers,persistent", [(0, False), (2, False), (2, True)])
@pytest.mark.parametrize("boundary_hint", [False, True])
def test_mid_epoch_resume_never_discards_a_batch(workers, persistent, boundary_hint):
    original = make_loader(workers, persistent)
    iterator = iter(original)
    next(iterator)
    state = deepcopy(original.state_dict())
    expected = [batch.tolist() for batch in iterator]
    next_epoch = [batch.tolist() for batch in original]

    resumed = make_loader(workers, persistent)
    assert restore_dataloader_state(resumed, state, at_epoch_boundary=boundary_hint) == "within_epoch"
    assert [batch.tolist() for batch in resumed] == expected
    assert [batch.tolist() for batch in resumed] == next_epoch
