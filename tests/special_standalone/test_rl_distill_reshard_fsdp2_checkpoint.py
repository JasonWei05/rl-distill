"""Regression coverage for loading converted FSDP2 shards on distinct ranks."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

pytestmark = pytest.mark.skipif(
    not hasattr(DeviceMesh, "_compute_coordinate_on_dim"),
    reason="reshard_fsdp2_checkpoint.py calls DeviceMesh._compute_coordinate_on_dim, which torch "
    f"{torch.__version__} lacks; run under .venv-gemma4 (torch 2.11, the pod environment)",
)


@pytest.mark.parametrize("destination_world_size", [2, 4])
def test_reshard_preserves_rank_identity_and_optimizer(tmp_path, destination_world_size):
    if dist.is_initialized():
        pytest.skip("This standalone test needs its own process group")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    try:
        source = tmp_path / "source" / "global_step_3"
        actor = source / "actor"
        actor.mkdir(parents=True)
        mesh = DeviceMesh("cpu", [0])
        weight = torch.arange(21, dtype=torch.float32).reshape(7, 3)
        moment = weight / 10
        variance = weight.square() / 100

        def sharded(value):
            return DTensor.from_local(value.clone(), mesh, [torch.distributed.tensor.Shard(0)])

        torch.save({"weight": sharded(weight), "buffer": torch.ones(3)}, actor / "model_world_size_1_rank_0.pt")
        optimizer = {
            "state": {0: {"step": torch.tensor(6.0), "exp_avg": sharded(moment), "exp_avg_sq": sharded(variance)}},
            "param_groups": [{"params": [0], "lr": 1e-6, "betas": (0.9, 0.999)}],
        }
        torch.save(optimizer, actor / "optim_world_size_1_rank_0.pt")
        torch.save(
            {"lr_scheduler": {"last_epoch": 3}, "rng": {"cpu": torch.get_rng_state()}},
            actor / "extra_state_world_size_1_rank_0.pt",
        )
        (actor / "fsdp_config.json").write_text(json.dumps({"FSDP_version": 2, "world_size": 1}))
        torch.save({"epoch": 2, "position": 19}, source / "data.pt")
        (source / "validation_early_stopping.json").write_text('{"best_step": 3, "best_score": 0.5}')

        utility = Path(__file__).resolve().parents[2] / "rl-distill-scripts/utils/reshard_fsdp2_checkpoint.py"

        def convert(src, dst, world):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = str(sock.getsockname()[1])
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": port}
            done = subprocess.run(
                [
                    sys.executable,
                    str(utility),
                    "--src-step-dir",
                    str(src),
                    "--dst-step-dir",
                    str(dst),
                    "--dst-world-size",
                    str(world),
                    "--device-type",
                    "cpu",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert done.returncode == 0, done.stderr[-4000:]

        destination = tmp_path / "converted" / "global_step_3"
        convert(source, destination, destination_world_size)
        weights, moments, variances = [], [], []
        for rank in range(destination_world_size):
            model = torch.load(
                destination / "actor" / f"model_world_size_{destination_world_size}_rank_{rank}.pt", weights_only=False
            )
            optim = torch.load(
                destination / "actor" / f"optim_world_size_{destination_world_size}_rank_{rank}.pt", weights_only=False
            )
            state = optim["state"][0]
            for tensor in [model["weight"], state["exp_avg"], state["exp_avg_sq"]]:
                # get_rank() reports this reader process's rank. The serialized
                # coordinate must instead identify the shard's destination.
                assert tuple(tensor.device_mesh.get_coordinate()) == (rank,)
                assert tensor.device_mesh.size() == destination_world_size
                assert tensor.shape == weight.shape
            weights.append(model["weight"].to_local())
            moments.append(state["exp_avg"].to_local())
            variances.append(state["exp_avg_sq"].to_local())
            assert torch.equal(model["buffer"], torch.ones(3))
            assert state["step"].item() == 6
            assert optim["param_groups"] == optimizer["param_groups"]
            assert (
                destination / "actor" / f"extra_state_world_size_{destination_world_size}_rank_{rank}.pt"
            ).read_bytes() == (actor / "extra_state_world_size_1_rank_0.pt").read_bytes()
        assert torch.equal(torch.cat(weights), weight)
        assert torch.equal(torch.cat(moments), moment)
        assert torch.equal(torch.cat(variances), variance)
        for filename in ["data.pt", "validation_early_stopping.json"]:
            assert (destination / filename).read_bytes() == (source / filename).read_bytes()

        roundtrip = tmp_path / "roundtrip" / "global_step_3"
        convert(destination, roundtrip, 1)
        model = torch.load(roundtrip / "actor/model_world_size_1_rank_0.pt", weights_only=False)
        optim = torch.load(roundtrip / "actor/optim_world_size_1_rank_0.pt", weights_only=False)
        assert torch.equal(model["weight"].to_local(), weight)
        assert torch.equal(optim["state"][0]["exp_avg"].to_local(), moment)
        assert torch.equal(optim["state"][0]["exp_avg_sq"].to_local(), variance)
    finally:
        dist.destroy_process_group()
