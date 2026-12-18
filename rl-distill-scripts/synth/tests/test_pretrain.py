"""corpus.py and pretrain.py: the corpus arrays, games packed into rows, the batch order, the Qwen3 init and loss
against HF, the update's invariance to the chunk, the lr schedules, training with a resume, the chess_iso recipe (a
budget in positions, a warmup in steps, the peak lr until a linear fall), and the export. A last test
(devbox only) scores a released pre2post-chess checkpoint on the real corpus's validation games."""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

import pretrain
import sft
from conftest import gpus
from corpus import Corpus, build, games, packed, train_files
from data import load_config
from model import Qwen2, hf_config, init_weights, load_model
from supervised import cosine_lr, wsd_lr
from tasks import Chess

SYNTH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL = os.environ.get("CHESS_PRETRAIN_DATA", "/tmp/synth/data/chess_pretrain")
RELEASED = os.environ.get("CHESS_PRETRAIN_MODEL", "/tmp/jw_chess/ckpt/logged/C6p5e18_100m_alpha0.100")


def stream(seed, n):
    """At least n token ids of whole toy games: <bos>, a walk up a 12-word cycle from a random word, <eos>."""
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        out += [0, *(3 + (rng.integers(12) + np.arange(rng.integers(8, 24))) % 12), 1]
    return np.array(out, dtype=np.uint32)


@pytest.fixture(scope="module")
def source():
    """12 source files of slightly different lengths."""
    return [stream(i, 20_000 + 100 * i) for i in range(12)]


@pytest.fixture(scope="module")
def toy(source, tmp_path_factory):
    """A corpus of the 12 files: 2 for validation, training parts of 4, 4 and 2; a step's games hold 1,900 tokens, in 32
    rows of 64."""
    cfg = load_config(os.path.join(SYNTH, "configs", "chess_pretrain.yaml"))
    cfg["corpus"].update(files=10, part_files=4)
    cfg["pretrain"].update(context=64, batch=32, step_tokens=1900, saves=2, log_every=5)
    out = str(tmp_path_factory.mktemp("corpus"))
    build(cfg, out, lambda i: source[i], workers=2)
    return out


@pytest.fixture(scope="module")
def toy_iso(source, tmp_path_factory):
    """The toy corpus under the chess_iso recipe: a step's games hold 1,900 tokens, in 32 rows of 64 = 2,048 positions,
    which a budget counts; 5 warmup steps, the last 10% of the steps fall to 10% of the peak lr."""
    cfg = load_config(os.path.join(SYNTH, "configs", "chess_iso.yaml"))
    cfg["corpus"].update(files=10, part_files=4)
    cfg["pretrain"].update(context=64, batch=32, step_tokens=1900, warmup_steps=5, saves=2, log_every=5)
    out = str(tmp_path_factory.mktemp("corpus_iso"))
    build(cfg, out, lambda i: source[i], workers=2)
    return out


def trainer(data, out, steps=40, size="3XS", chunk=None, lr=3e-3, state_minutes=None, step_tokens=1900):
    return pretrain.Pretrain(argparse.Namespace(data=data, size=size, tokens=steps * step_tokens, lr=lr, seed=0, chunk=chunk,
                                                state_minutes=state_minutes, out=str(out), wandb_project="x", wandb_id="x"))


def test_corpus_arrays(source, toy):
    """val.npy is the first 2 source files, part k the next 4 (the last: what is left), as uint8; meta.json counts them."""
    c = Corpus(toy)
    spans = [(0, 2), (2, 6), (6, 10), (10, 12)]
    for array, (lo, hi) in zip([c.val, *c.parts], spans):
        assert array.dtype == np.uint8 and np.array_equal(array, np.concatenate(source[lo:hi]))
    assert c.meta["val"] == len(c.val) and c.meta["parts"] == [len(p) for p in c.parts] and len(c.parts) == 3


def test_build_resumes_and_extends(source, tmp_path):
    """--parts builds a prefix; a later build keeps the arrays already there (their files are not read again) and adds
    the rest, giving the same corpus as one build."""
    cfg = load_config(os.path.join(SYNTH, "configs", "chess_pretrain.yaml"))
    cfg["corpus"].update(files=10, part_files=4)
    read = []
    load = lambda i: read.append(i) or source[i]
    assert build(cfg, str(tmp_path), load, parts=1, workers=1)["parts"] == [sum(map(len, source[2:6]))]
    assert sorted(read) == list(range(6))
    meta = build(cfg, str(tmp_path), load, workers=1)
    assert sorted(read) == list(range(12)) and len(meta["parts"]) == 3
    assert np.array_equal(Corpus(str(tmp_path)).parts[2], np.concatenate(source[10:12]))


def test_build_skips_source_files(source, tmp_path):
    """corpus.skip leaves source files out and the later files move up: the parts before the first skipped file are the
    same arrays as without it, `files` counts the files kept."""
    cfg = load_config(os.path.join(SYNTH, "configs", "chess_pretrain.yaml"))
    cfg["corpus"].update(files=10, part_files=4)
    plain = build(cfg, str(tmp_path / "plain"), lambda i: source[i], workers=1)
    cfg["corpus"].update(files=7, skip=[[6, 7], [10, 10]])
    read = []
    meta = build(cfg, str(tmp_path / "skip"), lambda i: read.append(i) or source[i], workers=1)
    kept = [2, 3, 4, 5, 8, 9, 11]
    assert train_files(cfg["corpus"]) == kept and sorted(read) == [0, 1] + kept
    c = Corpus(str(tmp_path / "skip"))
    assert np.array_equal(c.parts[0], Corpus(str(tmp_path / "plain")).parts[0]) and meta["parts"][0] == plain["parts"][0]
    assert np.array_equal(c.parts[1], np.concatenate([source[i] for i in (8, 9, 11)])) and len(c.parts) == 2


def split(x):
    """The games of rows x (N, T), as tuples of tokens: each row is games back to back, then <pad> (0, the <bos> id)."""
    out = []
    for row in x.tolist():
        end = max((i for i, t in enumerate(row) if t), default=-1) + 1  # past the last game
        assert not any(row[end:]) and (end == 0 or (row[0] == 0 and row[end - 1] == 1))
        starts = [i for i in range(end) if row[i] == 0]
        out += [tuple(row[i:j]) for i, j in zip(starts, starts[1:] + [end])]
    return out


def test_games_packed_into_rows():
    """games() finds every game of a stream; packed() puts each whole into the first row with room, the longest first,
    a row's games in the order given and <pad> after; it refuses games that do not fit."""
    tokens = stream(0, 2000).astype(np.uint8)
    starts, lens = games(tokens, 0)
    seqs = [tokens[i:i + n] for i, n in zip(starts, lens)]
    assert starts[0] == 0 and lens.sum() == len(tokens) and all(s[0] == 0 and s[-1] == 1 and 1 not in s[:-1] for s in seqs)
    x = packed(seqs, 64, len(seqs), 0)
    rows = (x != 0).any(1).sum()
    assert sorted(split(x)) == sorted(tuple(s.tolist()) for s in seqs) and not x[rows:].any() and rows * 64 < 1.1 * len(tokens)
    a, b, c = (np.array([0, *[5] * n, 1]) for n in (6, 2, 3))
    assert packed([b, a, c], 8, 3, 0).tolist() == [[0, 5, 5, 5, 5, 5, 5, 1], [0, 5, 5, 5, 1, 0, 0, 0], [0, 5, 5, 1, 0, 0, 0, 0]]
    assert split(packed([b, np.array([0, 5, 1]), a], 8, 2, 0)[1:]) == [(0, 5, 5, 1), (0, 5, 1)]  # in the order given
    with pytest.raises(AssertionError, match="do not fit"):
        packed(seqs, 64, 4, 0)


@gpus(1)
def test_batches_walk_the_games_once_in_a_fixed_order(toy):
    """The batches walk the parts in order, each part's games once in a permutation that depends only on the data seed
    and the part; a step takes the games beginning in its 1,900 tokens of that order, packed whole into its 32 rows of
    64. The same from any first step (a resume), and a prefix of the same sequence for any run length."""
    c = Corpus(toy)
    b = pretrain.Games(c, 1)
    steps = sum(c.meta["parts"]) // 1900
    index = {step: b.index(step) for step in range(1, steps + 1)}
    for k, part in enumerate(c.parts[:2]):
        seen = sorted((start, n) for step in index.values() for p, start, n in step if p == k)
        assert seen == sorted(zip(*games(part, 0)))
    assert all(abs(sum(n for _, _, n in step) - 1900) <= 25 for step in index.values())  # up to one game
    straddle = c.meta["parts"][0] // 1900 + 1  # the step that finishes part 0 and starts part 1
    assert sorted({k for k, _, _ in index[straddle]}) == [0, 1]
    for step in (1, straddle):
        x = pretrain.Games(c, step).next().cpu().numpy()
        want = [tuple(c.parts[k][start:start + n].tolist()) for k, start, n in index[step]]
        assert x.shape == (32, 64) and sorted(split(x)) == sorted(want)
    assert np.array_equal(pretrain.Games(c, 2).next().cpu().numpy(), [b.next() for _ in range(2)][1].cpu().numpy())
    other = dict(c.cfg["pretrain"], data_seed=1)
    c.cfg["pretrain"] = other
    assert pretrain.Games(c, 1).index(1) != index[1]  # another data seed


@gpus(1)
def test_qwen3_init_and_loss_match_hf():
    """A pre2post-chess size from scratch: the init loads into HF Qwen3ForCausalLM as it is (their parameter count), and
    the compiled bf16 loss is HF's fp32 cross entropy of every token after its game's <bos> (none on the padding)."""
    hf = hf_config("20m", 81, 128, bos=0, eos=1, pad=None)
    init = init_weights(hf, 0)
    assert sum(v.numel() for v in init.values()) == 20_496_896
    ref = Qwen3ForCausalLM(Qwen3Config(**hf)).cuda()
    ref.load_state_dict({**init, "lm_head.weight": init["model.embed_tokens.weight"]})
    params = {k: v.cuda() for k, v in init.items()}
    tokens = stream(0, 900).astype(np.uint8)
    x = packed([tokens[i:i + n] for i, n in zip(*games(tokens, 0))], 128, 8, 0)
    assert (x[:, -1] == 0).any()  # some padding
    x = torch.from_numpy(x).cuda().long()
    with torch.no_grad():
        target = torch.cat([x[:, 1:], torch.zeros_like(x[:, :1])], 1)
        want = F.cross_entropy(ref(x).logits.flatten(0, 1), target.flatten(), ignore_index=0, reduction="sum")
        got = torch.compile(pretrain.nll)(Qwen2(hf), params, x, 0)
    assert (target != 0).sum() == len(tokens) - len(games(tokens, 0)[0]) and abs(got.item() - want.item()) < 2e-3 * want.item()


@gpus(1)
def test_update_does_not_depend_on_the_chunk(toy, tmp_path):
    """One step's loss and gradient with the batch in one forward or in chunks of 8 rows (up to bf16 rounding)."""
    grads = []
    for chunk in (None, 8):
        t = trainer(toy, tmp_path / str(chunk), chunk=chunk)
        loss, tokens = t.backward(t.batches(1).next())
        grads.append((loss.item(), torch.cat([p.grad.flatten() for p in t.params.values()])))
        assert tokens == 1900
    (la, ga), (lb, gb) = grads
    rel = ((ga - gb).norm() / ga.norm()).item()
    print(f"chunk 8 vs the whole batch: loss {abs(la - lb) / la:.1e}, gradient {rel:.1e}")
    assert abs(la - lb) < 1e-3 * la and rel < 5e-3


def test_schedule():
    """Linear warmup to the peak over `warmup` steps, then a cosine reaching min_lr at decay_steps."""
    lr = lambda step: cosine_lr(step, 1e-3, 5, 100, 1e-4)
    assert [lr(k) for k in range(5)] == [1e-3 * (k + 1) / 5 for k in range(5)] and lr(5) == 1e-3
    assert abs(lr(52) - (1e-4 + 9e-4 * 0.5 * (1 + np.cos(np.pi * 47 / 95)))) < 1e-12
    assert all(lr(k) > lr(k + 1) for k in range(5, 100)) and lr(100) == lr(300) == 1e-4


def test_wsd_schedule():
    """Linear warmup to the peak over `warmup` steps, the peak through step decay_from, then a linear fall that reaches
    min_lr at decay_steps."""
    lr = lambda step: wsd_lr(step, 1e-3, 5, 90, 100, 1e-4)
    assert [lr(k) for k in range(5)] == [1e-3 * (k + 1) / 5 for k in range(5)]
    assert all(lr(k) == 1e-3 for k in range(5, 90))  # updates 6 ... 90 at the peak
    assert all(abs(lr(89 + j) - 1e-3 * (1 - 0.9 * j / 10)) < 1e-15 for j in range(1, 11))  # update 90 + j of the 10 that fall
    assert abs(lr(99) - 1e-4) < 1e-15 and abs(lr(300) - 1e-4) < 1e-15
    assert wsd_lr(7, 1e-3, 5, 100, 100, 1e-4) == 1e-3  # no step falls


@gpus(1)
def test_iso_recipe(toy, toy_iso, tmp_path):
    """The chess_iso recipe on the toy corpus: a budget of 40 x 2,048 positions is 40 steps (43 if it counted the 1,900
    tokens of a step's games), a step's games being those of the other recipe's step; the records count the positions;
    5 warmup steps, the peak through step 36, min_lr at the last. A budget whose warmup would run into the fall is
    refused."""
    t = trainer(toy_iso, tmp_path / "a", step_tokens=2048)
    assert t.s["max_steps"] == 40 and (t.s["warmup"], t.s["decay_from"], t.s["decay_steps"]) == (5, 36, 40)
    assert pretrain.Games(Corpus(toy_iso), 1).index(7) == pretrain.Games(Corpus(toy), 1).index(7)
    lrs = []
    step = t.train_step
    t.train_step = lambda batch: lrs.append(t.lr()) or step(batch)
    t.run()
    want = [3e-3 * k / 5 for k in range(1, 6)] + [3e-3] * 31 + [3e-3 * (1 - 0.9 * j / 4) for j in range(1, 5)]
    assert len(lrs) == 40 and max(abs(a - b) for a, b in zip(lrs, want)) < 1e-15 and abs(lrs[-1] - 3e-4) < 1e-15
    vals = [json.loads(line) for line in open(tmp_path / "a" / "val.jsonl")]
    assert [(v["step"], v["tokens"]) for v in vals] == [(k, k * 2048) for k in (0, 10, 20, 30, 40)]
    assert vals[-1]["val_loss"] < 0.8 * vals[0]["val_loss"]
    assert json.load(open(tmp_path / "a" / "DONE")) == {"step": 40, "reason": "max_steps"}
    with pytest.raises(AssertionError, match="warmup runs into"):
        trainer(toy_iso, tmp_path / "b", steps=4, step_tokens=2048)


@gpus(1)
def test_train_and_resume(toy, tmp_path):
    """40 steps in one go, and as 20 + a resumed 20: the validation loss at step 0 and every 10 steps; checkpoints at
    half and the last; the resume restores the weights, optimizer and records, and both runs end
    equal up to run-to-run noise (the bf16 backward is not deterministic); the loss falls, and the last step's lr is the
    cosine's."""
    trainer(toy, tmp_path / "a").run()
    b = trainer(toy, tmp_path / "b")
    b.s = {**b.s, "max_steps": 20}  # a run cut off at its step-20 save
    b.run()
    os.remove(tmp_path / "b" / "DONE")
    b = trainer(toy, tmp_path / "b")
    saved = load_file(tmp_path / "b" / "ckpt" / "20.safetensors")
    assert b.step == 20 and [r["step"] for r in b.records["val"]] == [0, 10, 20]
    assert all(torch.equal(b.params[k].detach().cpu(), saved[k]) for k in saved)
    assert b.opt.state_dict()["state"][0]["step"] == 20
    b.run()
    va, vb = ([json.loads(line) for line in open(tmp_path / r / "val.jsonl")] for r in "ab")
    for r, vals in (("a", va), ("b", vb)):
        assert [(v["step"], v["tokens"]) for v in vals] == [(k, k * 1900) for k in (0, 10, 20, 30, 40)]
        assert sorted(os.listdir(tmp_path / r / "ckpt")) == ["0.safetensors", "20.safetensors", "40.safetensors"]
        assert json.load(open(tmp_path / r / "DONE")) == {"step": 40, "reason": "max_steps"}
        assert abs(vals[0]["val_loss"] - np.log(81)) < 0.05 and vals[-1]["val_loss"] < 0.8 * vals[0]["val_loss"]
    assert abs(va[0]["val_loss"] / vb[0]["val_loss"] - 1) < 2e-3 and abs(va[-1]["val_loss"] / vb[-1]["val_loss"] - 1) < 0.03
    assert b.s["warmup"] == 2 and abs(b.opt.param_groups[0]["lr"] - cosine_lr(39, 3e-3, 2, 40, 3e-4)) < 1e-12
    assert json.load(open(tmp_path / "a" / "run.json"))["tokens"] == 40 * 1900


def pretrain_args(data, out):
    """pretrain.py's arguments for the run of trainer(data, out)."""
    return ["--data", data, "--size", "3XS", "--tokens", str(40 * 1900), "--lr", "3e-3", "--seed", "0", "--out", str(out),
            "--wandb-project", "x", "--wandb-id", "x"]


def run_pretrain(data, out, env):
    """pretrain.py as a process."""
    return subprocess.run([sys.executable, os.path.join(SYNTH, "pretrain.py"), *pretrain_args(data, out)], env=env,
                          capture_output=True, text=True)


def test_needs_its_gpus_named(tmp_path, monkeypatch):
    """pretrain.py starts a process on every visible GPU: with CUDA_VISIBLE_DEVICES empty or unset (pack.py sets a job's)
    it refuses to start, before it reads anything. Neither call could start a run if the refusal were gone: the process
    gets the empty value, with which it sees no GPU, and the unset case is main() called here, where it counts no GPU
    and its trainer is replaced."""
    data, out = str(tmp_path / "no_corpus"), tmp_path / "run"
    r = run_pretrain(data, out, {**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode != 0 and "set CUDA_VISIBLE_DEVICES" in r.stderr
    started = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(pretrain, "Pretrain", started.append)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(AssertionError, match="set CUDA_VISIBLE_DEVICES"):
        pretrain.main(pretrain_args(data, out))
    assert not started and not out.exists()


@gpus(2)
def test_two_gpus_finish_a_one_gpu_run(toy, tmp_path):
    """Data parallel: a run cut off at step 20 on one GPU and finished by pretrain.py on two (a process each, half of
    every batch's rows; both load the state the one-GPU run saved) has the records and checkpoints of the run that was
    never interrupted and ends equal up to run-to-run noise."""
    trainer(toy, tmp_path / "a").run()
    b = trainer(toy, tmp_path / "b")
    b.s = {**b.s, "max_steps": 20}
    b.run()
    os.remove(tmp_path / "b" / "DONE")
    two = ",".join((os.environ.get("CUDA_VISIBLE_DEVICES") or "0,1").split(",")[:2])
    done = run_pretrain(toy, tmp_path / "b", {**os.environ, "CUDA_VISIBLE_DEVICES": two, "NCCL_P2P_DISABLE": "1"})
    assert done.returncode == 0, done.stdout + done.stderr
    va, vb = ([json.loads(line) for line in open(tmp_path / name / "val.jsonl")] for name in "ab")
    assert [(v["step"], v["tokens"]) for v in vb] == [(k, k * 1900) for k in (0, 10, 20, 30, 40)]
    assert sorted(os.listdir(tmp_path / "b" / "ckpt")) == ["0.safetensors", "20.safetensors", "40.safetensors"]
    assert json.load(open(tmp_path / "b" / "DONE")) == {"step": 40, "reason": "max_steps"}
    assert vb[-1]["val_loss"] < 0.8 * vb[0]["val_loss"] and abs(va[-1]["val_loss"] / vb[-1]["val_loss"] - 1) < 0.03


@gpus(1)
def test_a_killed_run_resumes_from_its_last_state(toy, tmp_path):
    """--state-minutes: the resumable state is also saved between checkpoints (here after every step), without a
    checkpoint file; a run killed in step 15 resumes from step 14 and ends with the records and checkpoints of a run
    that was never interrupted."""
    t = trainer(toy, tmp_path, state_minutes=1e-9)
    evaluate = t.evaluate

    def killed():
        if t.step == 15:
            raise KeyboardInterrupt
        evaluate()
    t.evaluate = killed
    with pytest.raises(KeyboardInterrupt):
        t.run()
    assert sorted(os.listdir(tmp_path / "ckpt")) == ["0.safetensors"] and not (tmp_path / "DONE").exists()
    t = trainer(toy, tmp_path, state_minutes=1e-9)
    assert t.step == 14 and [r["step"] for r in t.records["val"]] == [0, 10]
    t.run()
    vals = [json.loads(line) for line in open(tmp_path / "val.jsonl")]
    assert [v["step"] for v in vals] == [0, 10, 20, 30, 40] and vals[-1]["val_loss"] < 0.8 * vals[0]["val_loss"]
    assert sorted(os.listdir(tmp_path / "ckpt")) == ["0.safetensors", "20.safetensors", "40.safetensors"]


@gpus(1)
def test_a_diverged_run_stops(toy, tmp_path):
    """A run whose loss stops being finite (here: an absurd lr) ends at the next logged step, marked diverged."""
    trainer(toy, tmp_path, lr=1e6).run()
    done = json.load(open(tmp_path / "DONE"))
    assert done["reason"] == "diverged" and done["step"] < 40 and done["step"] % 5 == 0


@gpus(1)
def test_another_run_is_not_resumed(toy, tmp_path):
    """A run dir holding another run's state (here: another lr) is refused."""
    t = trainer(toy, tmp_path)
    t.save()
    with pytest.raises(AssertionError, match="another run"):
        trainer(toy, tmp_path, lr=1e-3)


@gpus(1)
def test_export_is_an_hf_model(toy, tmp_path):
    """export.py on a run's checkpoint: an HF model directory that transformers loads, with the checkpoint's weights
    and the logits of our forward; and that the chess SFT starts from (sft.py --init: the 4 trace words added, YaRN to
    the SFT context)."""
    t = trainer(toy, tmp_path / "run", steps=4, size="20m")
    t.run()
    out = str(tmp_path / "model")
    subprocess.run([sys.executable, os.path.join(SYNTH, "export.py"), "--run", str(tmp_path / "run"), "--step", "4", "--out", out],
                   check=True)
    hf, synth, weights = load_model(out)
    assert synth["pretrain"] == {"run": str(tmp_path / "run"), "step": 4, "tokens": 4 * 1900, "lr": 3e-3, "seed": 0}
    assert all(torch.equal(weights[k], t.params[k].detach()) for k in t.params)
    ref = AutoModelForCausalLM.from_pretrained(out, torch_dtype=torch.float32).cuda()
    x = t.val[:4].long()
    with torch.no_grad():
        mine = t.model.logits(weights, t.model.forward(weights, x, torch.arange(64, device="cuda"), t.model.causal()))
        assert (ref(x).logits - mine).abs().max() < 1e-3
    c, w = sft.from_hf(out, Chess(slot=832), 3072)
    emb = w["model.embed_tokens.weight"]
    assert emb.shape[0] == c["vocab_size"] == 85 and torch.equal(emb[:81], weights["model.embed_tokens.weight"].cpu())
    assert torch.allclose(emb[81:], emb[:81].mean(0).expand(4, -1)) and c["rope_scaling"]["factor"] == 3072 / 64
    Qwen2(c)


@gpus(1)
@pytest.mark.skipif(not all(map(os.path.exists, (REAL, RELEASED))), reason="needs the devbox corpus and a released checkpoint")
def test_released_checkpoint_on_our_validation_games():
    """Their 100M model pretrained on 1.07B tokens (HF chess-pre-to-post/C6p5e18_100m_alpha0.100) on our validation
    games: the corpus, the tokens and the loss are theirs. Its logged held-out loss is 0.551, over blocks cut from the
    stream of games (0.545 on ours cut so): the games cut at a block's start, 13% of the tokens, score 0.78. Over whole
    games packed into rows it scores 0.51."""
    c = Corpus(REAL)
    hf, _, weights = load_model(os.path.join(RELEASED, "final"))
    weights.pop("lm_head.weight")  # tied
    model = Qwen2({**hf, "rope_theta": hf["rope_parameters"]["rope_theta"]})  # the config of a newer transformers
    seqs = [c.val[i:i + n] for i, n in zip(*games(c.val, 0))]
    x = packed(seqs, 1024, len(seqs), 0)
    x = torch.from_numpy(x[(x != 0).any(1)]).cuda()
    with torch.no_grad():
        total = sum(pretrain.nll(model, weights, x[i:i + 64].long(), 0).item() for i in range(0, len(x), 64))
    loss = total / (x[:, 1:] != 0).sum().item()
    print(f"released 100M / 1.07B: {loss:.4f} over {len(seqs)} validation games in {len(x)} rows")
    assert abs(loss - 0.51) < 0.01
