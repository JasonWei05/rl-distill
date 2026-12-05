"""The evaluation scripts around a stand-in for the model and the sampler (no GPU): eval.py's result file, rescore.py's
per-checkpoint files and resume, pretrain_eval.py's move log-probs and its greedy / pass@k scores."""

import json
import math
import os
import sys
import types

import pytest
import torch
import transformers

import eval as ev
import pretrain_eval
import rescore
from data import Dataset


@pytest.fixture()
def no_gpu(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)


def by_puzzle(prompts, n):
    """Scores of n samples per prompt: prompt g has min(g, n) correct ones."""
    g = torch.arange(len(prompts)).repeat_interleave(n)
    return (torch.arange(len(prompts) * n) % n < g).float()


class FakeData:
    """A 3-prompt test split in two groups (B1: prompts 0-1, B2: prompt 2), and a dev split without groups."""

    def __init__(self, path):
        self.cfg = {"decode": {"max_new": 8, "mem_gb": 1.0}}
        self.meta = {"splits": {"test": {"groups": {"B1": [0, 2], "B2": [2, 1]}}, "dev": {}}}
        self.task = types.SimpleNamespace(parse=lambda prompts: {"prompts": len(prompts)})

    def prompts(self, split):
        return torch.arange(3)[:, None]


@pytest.fixture()
def fake_eval(no_gpu, monkeypatch):
    """eval.py with a 3-prompt dataset and a judge that gives prompt g g correct samples; the sampler's arguments."""
    seen = {}
    monkeypatch.setattr(ev, "Dataset", FakeData)
    monkeypatch.setattr(ev, "load_model", lambda path: ({"hf": path}, {}, {"w": torch.ones(1)}))
    monkeypatch.setattr(ev, "load_file", lambda path, device: seen.update(ckpt=path) or {"w": torch.ones(1)})
    monkeypatch.setattr(ev, "Qwen2", lambda hf: seen.update(hf=hf) or "model")
    monkeypatch.setattr(ev, "Decoder", lambda model, **kw: seen.update(decode=kw) or "decoder")

    def judged(task, decoder, w, prompts, parsed, n):
        seen.update(draw=torch.rand(1).item(), half=w["w"].dtype, parsed=parsed)
        return {"score": by_puzzle(prompts, n), "closed_think": torch.ones(len(prompts) * n)}
    monkeypatch.setattr(ev, "judged", judged)
    return seen


def run_eval(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["eval.py", *argv])
    ev.main()


def test_eval_writes_all_groups_and_counts(fake_eval, tmp_path, monkeypatch):
    """--model: pass@k over the split and over each of meta.json's groups (first row, rows), every prompt's number of
    correct samples, the judge's other outcomes as means; fp16 weights, the dataset's decode settings, the seed set
    before sampling."""
    out = str(tmp_path / "EVAL.json")
    run_eval(monkeypatch, "--model", "m", "--data", "d", "--n", "4", "--k", "1", "4", "--seed", "5", "--out", out)
    res, draw = json.load(open(out)), fake_eval["draw"]
    assert (res["model"], res["split"], res["n"], res["seed"], res["correct"]) == ("m", "test", 4, 5, [0, 1, 2])
    assert res["all"] == {"prompts": 3, "pass@1": 0.25, "pass@4": 2 / 3, "closed_think": 1.0}
    assert res["groups"] == {"B1": {"prompts": 2, "pass@1": 0.125, "pass@4": 0.5, "closed_think": 1.0},
                             "B2": {"prompts": 1, "pass@1": 0.5, "pass@4": 1.0, "closed_think": 1.0}}
    assert fake_eval["hf"] == {"hf": "m"} and fake_eval["decode"] == {"max_new": 8, "mem_gb": 1.0}
    assert fake_eval["half"] == torch.float16 and fake_eval["parsed"] == {"prompts": 3}
    run_eval(monkeypatch, "--model", "m", "--data", "d", "--n", "4", "--k", "1", "--seed", "5", "--out", out)
    assert fake_eval["draw"] == draw
    run_eval(monkeypatch, "--model", "m", "--data", "d", "--n", "4", "--k", "1", "--seed", "6", "--split", "dev", "--out", out)
    assert fake_eval["draw"] != draw and json.load(open(out))["groups"] == {}  # a split without groups


def test_eval_of_a_run_checkpoint(fake_eval, tmp_path, monkeypatch):
    """--run and --step: the model is the run's run.json config with ckpt/<step>.safetensors, named <run>@<step>."""
    run = tmp_path / "run"
    os.makedirs(run)
    json.dump({"hf": {"hidden_size": 8}}, open(run / "run.json", "w"))
    run_eval(monkeypatch, "--run", str(run), "--step", "384", "--data", "d", "--n", "2", "--k", "1", "2", "--out", str(tmp_path / "e.json"))
    res = json.load(open(tmp_path / "e.json"))
    assert res["model"] == f"{run}@384" and res["correct"] == [0, 1, 2] and res["all"]["pass@2"] == 2 / 3
    assert fake_eval["hf"] == {"hidden_size": 8} and fake_eval["ckpt"] == str(run / "ckpt" / "384.safetensors")


@pytest.mark.parametrize("argv", [("--model", "m", "--run", "r", "--step", "1"), ("--run", "r"), ("--model", "m", "--step", "1"), (),
                                  ("--model", "m", "--n", "4", "--k", "8")])
def test_eval_refuses_ambiguous_arguments(fake_eval, tmp_path, monkeypatch, argv):
    """One of --model, or --run with --step; no k above the samples per prompt."""
    with pytest.raises(AssertionError):
        run_eval(monkeypatch, *argv, "--data", "d", "--out", str(tmp_path / "e.json"))
    assert not (tmp_path / "e.json").exists()


@pytest.fixture()
def fake_rescore(no_gpu, sudoku_data, monkeypatch):
    """rescore.py with a judge that gives validation puzzle g g correct samples; its calls (the decoder, a random draw)."""
    d, calls = Dataset(sudoku_data), []
    monkeypatch.setattr(rescore, "load_model", lambda ck: ({"hf": ck}, {"config": d.cfg}, {"w": torch.ones(2)}))
    monkeypatch.setattr(rescore, "Qwen2", lambda hf: types.SimpleNamespace(hf=hf))
    monkeypatch.setattr(rescore, "Decoder", lambda model, **kw: types.SimpleNamespace(model=model, kw=kw))

    def judged(task, decoder, w, prompts, parsed, n):
        assert torch.equal(prompts, d.val_prompts()) and w["w"].dtype == torch.float16 and not torch.is_grad_enabled()
        calls.append((decoder, torch.rand(1).item()))
        return {"score": by_puzzle(prompts, n), "closed": torch.ones(len(prompts) * n, dtype=torch.bool)}
    monkeypatch.setattr(rescore, "judged", judged)
    return d, calls


def run_rescore(monkeypatch, data, out, ckpts, *argv):
    monkeypatch.setattr(sys, "argv", ["rescore.py", "--data", data, "--out", str(out), "--ckpts", *ckpts, *argv])
    rescore.main()


def test_rescore_writes_a_file_per_checkpoint_and_resumes(fake_rescore, sudoku_data, tmp_path, monkeypatch):
    """Each checkpoint <run>/ckpts/r<rollouts> -> <run>__r<rollouts>.json: every outcome's mean and per-puzzle rates
    over the run's validation prompts, in order; one fast sampler for the job and the same seed for every checkpoint;
    a relaunched job scores only the checkpoints without a result; DONE.json counts them all."""
    d, calls = fake_rescore
    ckpts = [f"runs/x/rls/runA/ckpts/r{r:08d}" for r in (128, 256, 4096)]
    run_rescore(monkeypatch, sudoku_data, tmp_path, ckpts[:2], "--n", "4", "--mem-gb", "30", "--seed", "7")
    assert sorted(os.listdir(tmp_path)) == ["DONE.json", "runA__r00000128.json", "runA__r00000256.json"]
    assert json.load(open(tmp_path / "DONE.json")) == {"ckpts": 2}
    res = json.load(open(tmp_path / "runA__r00000256.json"))
    assert {k: res[k] for k in ("ckpt", "run", "rollouts", "n", "puzzles", "seed")} == {
        "ckpt": ckpts[1], "run": "runA", "rollouts": 256, "n": 4, "puzzles": 8, "seed": 7}
    assert res["per_puzzle"] == {"score": [0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0], "closed": [1.0] * 8}
    assert res["mean"] == {"score": 0.6875, "closed": 1.0} and sorted(res) == sorted(
        ["ckpt", "run", "rollouts", "n", "puzzles", "seed", "seconds", "mean", "per_puzzle"])
    (dec, draw), (dec2, draw2) = calls
    assert dec is dec2 and draw == draw2 and dec.model.fast and dec.model.hf == {"hf": ckpts[0]}
    assert dec.kw == {**d.cfg["decode"], "mem_gb": 30.0, "rows": True, "kernel": True}
    run_rescore(monkeypatch, sudoku_data, tmp_path, ckpts, "--n", "4", "--seed", "7")
    assert len(calls) == 3 and calls[2][0].model.hf == {"hf": ckpts[2]} and calls[2][0].kw["mem_gb"] == d.cfg["decode"]["mem_gb"]
    assert json.load(open(tmp_path / "DONE.json")) == {"ckpts": 3} and (tmp_path / "runA__r00004096.json").exists()


def test_rescore_refuses_a_checkpoint_of_another_dataset(fake_rescore, sudoku_data, tmp_path, monkeypatch):
    d, calls = fake_rescore
    other = {**d.cfg, "max_response": d.cfg["max_response"] + 1}
    monkeypatch.setattr(rescore, "load_model", lambda ck: ({}, {"config": other}, {}))
    with pytest.raises(AssertionError, match="another dataset config"):
        run_rescore(monkeypatch, sudoku_data, tmp_path, ["runs/x/rls/runA/ckpts/r00000128"])
    assert not calls and not (tmp_path / "DONE.json").exists()


class Bigram:
    """A model whose next-token logits depend on the last token only (a fixed table)."""

    def __init__(self, vocab):
        self.table = torch.randn(vocab, vocab, generator=torch.Generator().manual_seed(0))

    def __call__(self, input_ids):
        return types.SimpleNamespace(logits=self.table[input_ids])


def test_move_logprobs_sum_the_candidates_tokens():
    """log p(candidate | context) = the sum over the candidate's tokens of the log-prob of each after the one before it
    (the first after the context's last), whatever the batch and the other candidates' lengths (the padding)."""
    m = Bigram(12)
    context, cands = [0, 4, 9, 3], [[5], [6, 7], [8, 2, 11], [5, 5], [10]]
    logp = m.table.log_softmax(-1)
    want = [sum(logp[a, b].item() for a, b in zip([context[-1], *c[:-1]], c)) for c in cands]
    got = pretrain_eval.move_logprobs(m, context, cands, device="cpu")
    assert got == pytest.approx(want, abs=1e-5)
    assert pretrain_eval.move_logprobs(m, context, cands, batch=2, device="cpu") == pytest.approx(want, abs=1e-5)
    assert pretrain_eval.move_logprobs(m, context, [], device="cpu") == []


def test_pretrain_eval_greedy_and_pass_at_k(tmp_path, monkeypatch):
    """Per group and over all puzzles, in percent: greedy = the most likely legal move solves at every solver turn;
    pass@k = 1 - (1 - q)^k with q the product over turns of the solving moves' probability; n puzzles."""
    turn = lambda ctx, probs, solves: ({"context": [ctx], "cands": [[i] for i in range(len(probs))], "solves": solves}, probs)
    turns = [turn(1, [0.5, 0.3, 0.2], [True, False, False]), turn(2, [0.2, 0.6, 0.1], [True, False, True]),  # q = 0.5 x 0.3
             turn(3, [0.9, 0.05], [True, False]),  # q = 0.9
             turn(4, [0.25, 0.25], [False, False])]  # no solving move: q = 0
    probs = {t["context"][0]: p for t, p in turns}
    puzzles = [{"key": "a", "group": "B1", "turns": [turns[0][0], turns[1][0]]}, {"key": "b", "group": "B1", "turns": [turns[2][0]]},
               {"key": "c", "group": "B2", "turns": [turns[3][0]]}]
    json.dump(puzzles, open(tmp_path / "puzzles.json", "w"))
    fake = types.SimpleNamespace()
    fake.cuda = fake.eval = lambda: fake
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", classmethod(lambda cls, path, **kw: fake))
    monkeypatch.setattr(pretrain_eval, "move_logprobs", lambda model, context, cands: [math.log(p) for p in probs[context[0]]])
    out = tmp_path / "res" / "EVAL.json"
    pretrain_eval.evaluate("model_dir", str(tmp_path / "puzzles.json"), str(out), ks=(1, 16))
    res = json.load(open(out))
    p16 = lambda q: 1 - (1 - q) ** 16
    assert res["model"] == "model_dir" and res["puzzles"] == str(tmp_path / "puzzles.json")
    assert res["B1"] == {"greedy": 50.0, "pass@1": 52.5, "pass@16": round(50 * (p16(0.15) + p16(0.9)), 2), "n": 2}
    assert res["B2"] == {"greedy": 0.0, "pass@1": 0.0, "pass@16": 0.0, "n": 1}
    assert res["B1-B5"] == {"greedy": 33.33, "pass@1": 35.0, "pass@16": round(100 * (p16(0.15) + p16(0.9)) / 3, 2), "n": 3}
