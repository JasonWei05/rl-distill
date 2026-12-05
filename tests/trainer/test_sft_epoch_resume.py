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

import copy
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from verl.trainer import sft_trainer


class _IndexDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 96

    def __getitem__(self, index):
        return {"input_ids": torch.tensor([index]), "attention_mask": torch.ones(1)}


class _CheckpointSaved(Exception):
    pass


def _trainer(*, workers, rank, checkpoint_path, pause_at=None, resume=False):
    trainer = object.__new__(sft_trainer.SFTTrainer)
    trainer.config = OmegaConf.create(
        {
            "model": {"use_remove_padding": False},
            "data": {
                "use_dynamic_bsz": False,
                "max_token_len_per_gpu": 8,
                "micro_batch_size_per_gpu": 8,
                "pad_mode": "right",
            },
            "trainer": {"total_epochs": 3},
        }
    )
    trainer.model_config = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
    trainer.rank = rank
    trainer.device_name = "cpu"
    trainer.engine = SimpleNamespace(
        is_mp_src_rank_with_outputs=lambda: False,
        get_data_parallel_size=lambda: 1,
        get_data_parallel_group=lambda: None,
    )
    trainer.train_sampler = DistributedSampler(_IndexDataset(), num_replicas=4, rank=rank, seed=42)
    trainer.train_dataloader = StatefulDataLoader(
        _IndexDataset(), batch_size=8, sampler=trainer.train_sampler, num_workers=workers,
        generator=torch.Generator().manual_seed(123),
    )
    trainer.val_dataloader = None
    trainer.steps_per_epoch = len(trainer.train_dataloader)
    trainer.global_batch_size = 32
    trainer.total_training_steps = 9
    trainer.start_profile_step = trainer.end_profile_step = -1
    trainer.test_freq = -1
    trainer.save_freq = 1
    trainer.resume_global_step = 0
    trainer.seen_batches = []
    trainer.saved_steps = []
    trainer.parameter = torch.nn.Parameter(torch.tensor(0.25, dtype=torch.float64))
    trainer.optimizer = torch.optim.Adam([trainer.parameter], lr=0.01)
    trainer.scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, step_size=2, gamma=0.9)

    def train_batch(data):
        ids = data["input_ids"].flatten().tolist()
        trainer.seen_batches.append(ids)
        target = torch.tensor(ids, dtype=torch.float64).mean() / 96
        trainer.optimizer.zero_grad()
        (trainer.parameter - target).square().backward()
        trainer.optimizer.step()
        trainer.scheduler.step()

    def save_checkpoint(step):
        trainer.saved_steps.append(step)
        if step == pause_at:
            torch.save(
                {
                    "step": step,
                    "data": trainer.train_dataloader.state_dict(),
                    "parameter": trainer.parameter.detach(),
                    "optimizer": trainer.optimizer.state_dict(),
                    "scheduler": trainer.scheduler.state_dict(),
                },
                checkpoint_path,
            )
            raise _CheckpointSaved

    trainer.training_client = SimpleNamespace(train_batch=train_batch)
    trainer.ckpt_handler = SimpleNamespace(save_checkpoint=save_checkpoint)
    if resume:
        state = torch.load(checkpoint_path, weights_only=False)
        trainer.resume_global_step = state["step"]
        trainer.train_dataloader.load_state_dict(state["data"])
        trainer.parameter.data.copy_(state["parameter"])
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.scheduler.load_state_dict(state["scheduler"])
    return trainer


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("pause_at", [2, 3, 4, 6])
def test_fit_resume_preserves_batches_and_adam_at_epoch_boundary(monkeypatch, tmp_path, request, workers, rank, pause_at):
    """Use real fit/save timing: the last batch is saved before StopIteration."""
    for name in ("aggressive_empty_cache", "log_gpu_memory_usage", "_synchronize_accelerator", "log_with_rank"):
        monkeypatch.setattr(sft_trainer, name, lambda *args, **kwargs: None)
    checkpoint_path = tmp_path / "checkpoint.pt"
    kwargs = dict(workers=workers, rank=rank, checkpoint_path=checkpoint_path)

    def make_trainer(**overrides):
        trainer = _trainer(**kwargs, **overrides)

        def close_loader():
            iterator = trainer.train_dataloader._iterator
            if iterator is not None and hasattr(iterator, "_shutdown_workers"):
                iterator._shutdown_workers()

        request.addfinalizer(close_loader)
        return trainer

    reference = make_trainer()
    reference.fit()
    expected_batches = copy.deepcopy(reference.seen_batches)
    interrupted = make_trainer(pause_at=pause_at)
    with pytest.raises(_CheckpointSaved):
        interrupted.fit()
    state = torch.load(checkpoint_path, weights_only=False)
    assert state["data"]["_iterator_finished"] is False
    resumed = make_trainer(resume=True)
    resumed.fit()

    assert interrupted.seen_batches + resumed.seen_batches == expected_batches
    assert resumed.saved_steps == list(range(pause_at + 1, 10))
    torch.testing.assert_close(resumed.parameter, reference.parameter, rtol=0, atol=0)
    expected_adam = reference.optimizer.state[reference.parameter]
    for key in ("step", "exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(resumed.optimizer.state[resumed.parameter][key], expected_adam[key], rtol=0, atol=0)
    assert resumed.scheduler.state_dict() == reference.scheduler.state_dict()
