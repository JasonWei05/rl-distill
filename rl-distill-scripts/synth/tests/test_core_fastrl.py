"""fastrl's bookkeeping that needs no GPU: the validation record (best, patience, collapse), the best-restart, the resume
guard, the flags the plans pass, and the validation prompts a dataset's rl section names."""

import argparse
import copy
import json
import os
import types

import numpy as np
import pytest
import torch

import fastrl
import files
from data import Dataset

# every fastrl flag a plan emits (plans on S3 name them): the parser must keep taking them
PLAN_FLAGS = ["--base", "b", "--data", "d", "--out", "o", "--batch", "64", "--minibatches", "4", "--n", "16", "--micro", "32",
              "--lr", "8e-5", "--seed", "0", "--steps", "100", "--val-rollouts", "4096", "--val-at", "1024", "2048",
              "--val-n", "32", "--save-val-ckpts", "--warmup-updates", "10", "--patience", "1000000", "--collapse", "0.5",
              "--fast", "--decode-mem-gb", "60", "--wandb-project", "p", "--wandb-id", "i", "--teacher", "t",
              "--distill-loss", "rkl", "--off-policy-steps", "5", "--lr-decay", "0.1"]
# ckpt.pt's keys beside the tensors and the record, as each commit that has runs on S3 wrote them
CKPT_KEYS = {"7b7e8dac": ("minibatches", "lr", "n"), "b2897e13": ("minibatches", "lr", "n", "teacher"),
             "625bbc50": ("minibatches", "lr", "n", "teacher", "distill_loss"),
             "5252d9b3": ("minibatches", "lr", "n", "teacher", "distill_loss", "off_policy_steps"),
             "86e2d561": ("minibatches", "lr", "n", "teacher", "distill_loss", "off_policy_steps", "lr_decay")}
SAVED = (*CKPT_KEYS["86e2d561"], "batch", "seed", "warmup_updates", "steps")  # this code's
RL = {"lr": 5e-5, "n": 16}


def new_best(val_n=4):
    return {"metric": "val/score", "best_value": None, "best_step": None, "since_best": 0, "history": [], "val_n": val_n}


def test_parser_takes_the_plans_flags():
    a = fastrl.parser().parse_args(PLAN_FLAGS)
    assert (a.batch, a.minibatches, a.n, a.micro, a.lr, a.val_at, a.val_n, a.warmup_updates, a.collapse, a.fast) == (
        64, 4, 16, 32, 8e-5, [1024, 2048], 32, 10, 0.5, True)
    assert (a.teacher, a.distill_loss, a.off_policy_steps, a.lr_decay, a.save_val_ckpts) == ("t", "rkl", 5, 0.1, True)


def test_all_sum_on_one_rank():
    """A sum across the ranks (the mini-batches' token counts, the step's TFLOPs) is the tensor itself on one rank, the
    tests' process group."""
    x = torch.tensor([1.5, -2.0, 0.25])
    assert fastrl.all_sum(x) is x and x.tolist() == [1.5, -2.0, 0.25]


def test_track_best_and_patience():
    """A strictly greater score is a new best; anything else counts against the patience; the record keeps every
    validation's step, score and TFLOPs."""
    b = new_best()
    got = [fastrl.track(b, step, value, 10.0 * step) for step, value in ((0, 0.5), (2, 0.5), (4, 0.6), (6, 0.4), (8, 0.6))]
    assert got == [True, False, True, False, False]
    assert (b["best_value"], b["best_step"], b["since_best"]) == (0.6, 4, 2)
    assert b["history"] == [[0, 0.5], [2, 0.5], [4, 0.6], [6, 0.4], [8, 0.6]]
    assert b["tflops"] == [[0, 0.0], [2, 20.0], [4, 40.0], [6, 60.0], [8, 80.0]] and b["low"] == 0


def test_tie_resets_patience():
    """rl.tie_resets_patience: a validation that ties the best starts the patience count again and is not a new best (the
    best step stays the first to reach the score); without it a tie counts against the patience."""
    scores = ((0, 0.5), (2, 0.4), (4, 0.5), (6, 0.4))
    plain, ties = new_best(), new_best()
    assert [fastrl.track(plain, s, v, 0.0) for s, v in scores] == [fastrl.track(ties, s, v, 0.0, tie_resets=True) for s, v in scores]
    assert (plain["since_best"], plain["best_step"]) == (3, 0) and (ties["since_best"], ties["best_step"]) == (1, 0)


def test_collapse_counts_validations_below_the_first():
    """--collapse 0.5: "low" counts the validations in a row below half the first one's score; one at or above it starts
    the count again."""
    b = new_best()
    lows = []
    for step, value in enumerate((0.4, 0.1, 0.2, 0.19, 0.1, 0.0)):
        fastrl.track(b, step, value, 0.0, collapse=0.5)
        lows.append(b["low"])
    assert lows == [0, 1, 0, 1, 2, 3]
    c = new_best()
    fastrl.track(c, 0, 0.4, 0.0)
    fastrl.track(c, 1, 0.0, 0.0)
    assert c["low"] == 0  # without --collapse nothing counts


def test_collapse_threshold_restarts_with_the_record():
    """After a best-restart the record's history starts at the resumed step, and the collapse rule with it: the threshold
    is F x the validation at the restart, not F x the run's step-0 score (in the record's "previous"), and the count of
    low validations starts at 0."""
    first = {**new_best(4), "best_value": 0.6, "best_step": 0, "history": [[0, 0.6], [10, 0.2], [20, 0.2]], "low": 2}
    b = {**new_best(32), "previous": copy.deepcopy(first)}
    lows = []
    for step, value in ((20, 0.2), (30, 0.11), (40, 0.09), (50, 0.1)):  # 0.11: below 0.5 x 0.6, not below 0.5 x 0.2
        fastrl.track(b, step, value, 0.0, collapse=0.5)
        lows.append(b["low"])
    assert lows == [0, 0, 1, 0] and b["history"][0] == [20, 0.2] and b["previous"] == first


def trainer(out, best, val_n, rank=0):
    """A Trainer with only what restart_best reads."""
    tr = object.__new__(fastrl.Trainer)
    tr.a, tr.rank, tr.r, tr.best = argparse.Namespace(out=str(out)), rank, {"val_n": val_n}, best
    return tr


def test_restart_best_keeps_the_record_and_its_weights(tmp_path):
    """rl.restart_best_on_val_n_change: the new record starts empty with the old one, unchanged, as its "previous"
    (rls_report.py stitches the curves from it), and the old best's weights move to best_hf_val<old n> before the first
    validation of the new record writes best_hf. A restart repeated after a kill (the checkpoint still holds the old
    record, best_hf already the new record's) leaves the kept weights alone; only rank 0 moves files."""
    old = {**new_best(4), "best_value": 0.5, "best_step": 12, "since_best": 3, "history": [[0, 0.4], [12, 0.5]],
           "tflops": [[0, 0.0], [12, 3.5]], "low": 0, "skip_from_step": 0}
    os.makedirs(tmp_path / "best_hf")
    (tmp_path / "best_hf" / "model.safetensors").write_text("step 12")
    tr = trainer(tmp_path, copy.deepcopy(old), 32, rank=1)
    tr.restart_best()
    assert sorted(os.listdir(tmp_path)) == ["best_hf"]
    tr = trainer(tmp_path, copy.deepcopy(old), 32)
    tr.restart_best()
    assert tr.best == {**new_best(32), "previous": old} and json.loads(json.dumps(tr.best))["previous"] == old
    assert sorted(os.listdir(tmp_path)) == ["best_hf_val4"]
    assert (tmp_path / "best_hf_val4" / "model.safetensors").read_text() == "step 12"
    os.makedirs(tmp_path / "best_hf")  # the new record's first validation, then a kill before the checkpoint
    (tmp_path / "best_hf" / "model.safetensors").write_text("step 20")
    tr = trainer(tmp_path, copy.deepcopy(old), 32)
    tr.restart_best()
    assert (tmp_path / "best_hf_val4" / "model.safetensors").read_text() == "step 12"
    assert (tmp_path / "best_hf" / "model.safetensors").read_text() == "step 20"


def flags(**over):
    a = fastrl.parser().parse_args(["--base", "b", "--data", "d", "--out", "o", "--batch", "64", "--seed", "0", "--steps", "100",
                                    "--wandb-project", "p", "--wandb-id", "i"])
    return argparse.Namespace(**{**vars(a), "pad": "drop", **over})  # --pad as the Trainer sets it for a task without a script


def saved(a, lr, n, keys):
    """A checkpoint's flag keys as a run with the flags a wrote them."""
    every = {"minibatches": a.minibatches, "lr": lr, "n": n, "teacher": a.teacher, "distill_loss": a.distill_loss,
             "off_policy_steps": a.off_policy_steps, "lr_decay": a.lr_decay, "batch": a.batch, "seed": a.seed,
             "warmup_updates": a.warmup_updates, "steps": a.steps}
    return {"params": {}, "step": 7, **{k: every[k] for k in keys}}


@pytest.mark.parametrize("commit", CKPT_KEYS)
def test_checkpoints_of_earlier_commits_resume(commit):
    """A checkpoint written by a commit that has runs on S3 resumes under the flags of its run (the flags the commit did
    not have at their defaults), also to more steps; the flags it did not save are not checked; a flag it saved is."""
    keys = CKPT_KEYS[commit]
    over = {"minibatches": 4, "lr": 8e-5, "n": 8, "warmup_updates": 10}
    over.update({"teacher": "t"} if "teacher" in keys else {})
    over.update({"distill_loss": "rkl"} if "distill_loss" in keys else {})
    over.update({"off_policy_steps": 5} if "off_policy_steps" in keys else {})
    over.update({"lr_decay": 0.1} if "lr_decay" in keys else {})
    a = flags(**over)
    s = saved(a, 8e-5, 8, keys)
    assert fastrl.resume_mismatch(s, a, 8e-5, 8, RL) == []
    later = argparse.Namespace(**{**vars(a), "steps": 400, "batch": 128, "seed": 3, "warmup_updates": 20})
    assert fastrl.resume_mismatch(s, later, 8e-5, 8, RL) == []
    assert fastrl.resume_mismatch(s, flags(**{**over, "minibatches": 2}), 8e-5, 8, RL) == ["minibatches"]
    assert fastrl.resume_mismatch(s, a, 4e-5, 16, RL) == ["lr", "n"]


def test_flags_from_before_they_were_saved_are_their_defaults():
    """A checkpoint with none of the flag keys ran one mini-batch at rl.lr with rl.n samples, no teacher, no decay."""
    s = {"params": {}, "step": 7}
    assert fastrl.resume_mismatch(s, flags(), RL["lr"], RL["n"], RL) == []
    a = flags(minibatches=2, teacher="t", distill_loss="fkl", off_policy_steps=3, warmup_updates=5, lr_decay=0.5)
    assert fastrl.resume_mismatch(s, a, 1e-4, 4, RL) == ["minibatches", "lr", "n", "teacher", "distill_loss", "off_policy_steps",
                                                          "lr_decay"]


def test_resume_guard_of_a_new_checkpoint():
    """A checkpoint of this code also holds --batch, --seed, --warmup-updates and --steps: a resume must repeat the first
    three (they set the prompts of a step and the lr of an update); --steps may grow (a continued run) unless --lr-decay
    ends its schedule there."""
    a = flags(warmup_updates=10)
    s = saved(a, RL["lr"], RL["n"], SAVED)
    assert fastrl.resume_mismatch(s, a, RL["lr"], RL["n"], RL) == []
    for key, value in (("batch", 128), ("seed", 1), ("warmup_updates", None), ("warmup_updates", 0)):
        assert fastrl.resume_mismatch(s, argparse.Namespace(**{**vars(a), key: value}), RL["lr"], RL["n"], RL) == [key]
    more = argparse.Namespace(**{**vars(a), "steps": 400, "val_rollouts": 2048, "val_at": [1024], "micro": 8, "fast": True,
                                 "decode_mem_gb": 30.0, "patience": 5, "collapse": 0.5, "val_n": 32, "save_val_ckpts": True})
    assert fastrl.resume_mismatch(s, more, RL["lr"], RL["n"], RL) == []
    d = flags(warmup_updates=10, lr_decay=0.1)
    s = saved(d, RL["lr"], RL["n"], SAVED)
    assert fastrl.resume_mismatch(s, d, RL["lr"], RL["n"], RL) == []
    assert fastrl.resume_mismatch(s, argparse.Namespace(**{**vars(d), "steps": 400}), RL["lr"], RL["n"], RL) == ["steps"]


@pytest.mark.parametrize("rl,rows", [({"val_prompts": 4}, [0, 1, 2, 3]),  # the defaults: dev, every prompt
                                     ({"val_prompts": 3, "val_split": "test", "val_stride": 3}, [100, 103, 106]),
                                     ({"val_prompts": 5, "val_split": "rlval", "val_stride": 1}, [200, 201, 202, 203, 204]),
                                     ({"val_prompts": 9, "val_split": "test", "val_stride": 3}, [100, 103, 106, 109])])
def test_val_prompts_follow_the_rl_section(tmp_path, rl, rows):
    """Dataset.val_prompts (fastrl's and rescore.py's validation set): the first rl.val_prompts prompts of rl.val_split
    (dev), every rl.val_stride-th (1); a split too short gives what it has (fastrl then refuses the run)."""
    d = object.__new__(Dataset)
    d.path, d.cfg, d.prompt_len = str(tmp_path), {"rl": rl}, 3
    for i, split in enumerate(("dev", "test", "rlval")):  # a row's first token is 100 x split + row
        x = np.zeros((10, 6), dtype=np.uint8)
        x[:, 0] = 100 * i + np.arange(10)
        x[:, 3:] = 9  # past the prompt
        np.save(tmp_path / f"{split}.npy", x)
    val = d.val_prompts()
    assert val.shape == (len(rows), 3) and val[:, 0].tolist() == rows and not val[:, 1:].any()


def test_metrics_stay_in_the_run_dir(tmp_path, monkeypatch):
    """Trainer.log writes each step's metrics to W&B and as a row of metrics.jsonl (rank 0 only); a resumed run drops the
    rows after its checkpoint's step, which it logs again, and a last line cut short by the pod's end."""
    sent = []
    monkeypatch.setattr(fastrl.wandb, "log", lambda metrics, step: sent.append((step, metrics)))
    run = lambda rank, step: types.SimpleNamespace(rank=rank, step=step, a=argparse.Namespace(out=str(tmp_path)))
    for step in range(4):
        fastrl.Trainer.log(run(0, step), {"actor/pg_loss": 0.5 * step, "val/score": torch.tensor(0.25)})
        fastrl.Trainer.log(run(1, step), {"actor/pg_loss": -1.0})  # another rank: W&B is disabled there, no row
    path = tmp_path / fastrl.METRICS
    rows = [json.loads(line) for line in open(path)]
    assert rows == [{"step": k, "actor/pg_loss": 0.5 * k, "val/score": 0.25} for k in range(4)] and len(sent) == 8
    with open(path, "a") as f:
        f.write('{"step": 4, "actor/pg_')  # the pod ended inside a write
    files.trim_jsonl(str(path), lambda row: row["step"] <= 2)  # as a run resuming from its step-2 checkpoint
    fastrl.Trainer.log(run(0, 3), {"actor/pg_loss": 9.0})
    assert [json.loads(line) for line in open(path)] == rows[:3] + [{"step": 3, "actor/pg_loss": 9.0}]
    files.trim_jsonl(str(tmp_path / "none.jsonl"), lambda row: True)  # no file: nothing to do
    assert not (tmp_path / "none.jsonl").exists()
