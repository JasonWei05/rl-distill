"""The forward-KL scripts. Anywhere: fkl.py's trained-token mask, fkl_traces.py's draws and output layout, fkl_eval.py's
band result, and the commands of drivers/fkl_local.py. With a GPU, the devbox's 20m / 50m chess bases and a small
fkl_traces.py output (FKL_BASES, FKL_TRACES): the loss against HF in fp32, and a short run."""

import itertools
import json
import os
import shlex
import subprocess
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import fkl
import fkl_eval
import fkl_traces
from conftest import gpus
from data import Dataset, load_config
from drivers import fkl_local
from files import read_json, write_json
from tasks import ENV, PAD

HERE = os.path.dirname(os.path.abspath(__file__))
BASES = os.environ.get("FKL_BASES", "/tmp/jw_fkl/bases")
TRACES = os.environ.get("FKL_TRACES", "/tmp/jw_fkl/traces_smoke")
devbox = pytest.mark.skipif(not (os.path.isdir(BASES) and os.path.isdir(TRACES)), reason="needs the devbox's chess bases and traces")


def test_trained_mask():
    """Only sampled response tokens: not the prompt, not the environment's (>= ENV), not the pad after the response."""
    ids = torch.tensor([[5, 6, 7, 8, ENV + 9, 10, PAD, PAD]])
    mask = fkl.trained(ids, torch.tensor([3]))  # targets are ids[:, 1:]: 6 7 8 E 10 pad pad
    assert mask.tolist() == [[False, False, True, False, True, False, False]]


# ---- fkl_traces.py

def test_shares_and_draw():
    """The bands' shares of the two published trace sets, and a draw's rows: without replacement up to the split's size,
    past it every row equally often and the rest without replacement."""
    assert fkl_traces.shares(64000, 3) == [21334, 21333, 21333]
    assert fkl_traces.shares(320000, 3) == [106667, 106667, 106666]
    rng = np.random.default_rng(0)
    idx = fkl_traces.draw(rng, 24800, 21334)
    assert len(idx) == 21334 == len(set(idx)) and (np.diff(idx) > 0).all() and 0 <= idx[0] and idx[-1] < 24800
    counts = np.bincount(fkl_traces.draw(rng, 24800, 106667), minlength=24800)
    assert (counts == 4).sum() == 24800 - 7467 and (counts == 5).sum() == 7467
    assert len(fkl_traces.draw(rng, 10, 0)) == 0


P, W, R = 6, 10, 4  # the fake datasets' prompt length and width, and the fake responses' length


def band_dirs(tmp_path, n_rl=6, n_val=2):
    """A teacher dir and three band dataset dirs (rl and rlval splits of random rows) of one config."""
    cfg = load_config(os.path.join(os.path.dirname(HERE), "configs", "sudoku9.yaml"))
    os.makedirs(tmp_path / "teacher")
    write_json(str(tmp_path / "teacher" / "synth.json"), {"config": cfg})
    rng, dirs = np.random.default_rng(1), []
    for band in ("B1", "B2", "B3"):
        d = tmp_path / band
        os.makedirs(d)
        np.save(d / "rl.npy", rng.integers(1, 100, (n_rl, W), dtype=np.uint8))
        np.save(d / "rlval.npy", rng.integers(1, 100, (n_val, W), dtype=np.uint8))
        write_json(str(d / "meta.json"), {"config": cfg, "prompt_len": P, "width": W,
                                          "splits": {"rl": {"band": band}, "rlval": {"band": band}}})
        dirs.append(str(d))
    return str(tmp_path / "teacher"), dirs


def fake_sample(prompts, a):
    """A response and a score that depend on the row's prompt alone."""
    return (prompts[:, :R] + 100).astype(np.uint8), (prompts[:, 0] / 100).astype(np.float32)


def traces(tmp_path, monkeypatch, n_train):
    teacher, dirs = band_dirs(tmp_path)
    monkeypatch.setattr(fkl_traces, "sample", fake_sample)
    out = str(tmp_path / "out")
    fkl_traces.main(["--teacher", teacher, "--data", *dirs, "--n-train", str(n_train), "--seed", "3", "--out", out])
    return dirs, Dataset(out)


@pytest.mark.parametrize("n_train, counts", [(3, [1, 1, 1]), (10, [4, 3, 3]), (20, [7, 7, 6])])
def test_traces_layout(tmp_path, monkeypatch, n_train, counts):
    """Rows are a source prompt and its response; the bands follow one another, their rows and source rows in meta.json;
    val holds every rlval row; data.Dataset reads the output as fkl.py does."""
    dirs, out = traces(tmp_path, monkeypatch, n_train)
    assert (out.prompt_len, out.width) == (P, P + R)
    train, val, splits = out.split("train"), out.split("val"), out.meta["splits"]
    assert train.shape == (n_train, P + R) and val.shape == (6, P + R) and train.dtype == np.uint8
    firsts = np.cumsum([0] + counts[:-1]).tolist()
    assert splits["train"]["groups"] == {b: [i, n] for b, i, n in zip(("B1", "B2", "B3"), firsts, counts)}
    assert splits["val"]["groups"] == {"B1": [0, 2], "B2": [2, 2], "B3": [4, 2]}
    for split, source, rows in (("train", "rl", train), ("val", "rlval", val)):
        assert splits[split]["n"] == len(rows)
        for d, (band, info) in zip(dirs, splits[split]["bands"].items()):
            i, n = info["rows"]
            full = np.load(os.path.join(d, f"{source}.npy"))
            src = full[info["indices"]]
            assert (info["source"], info["split"]) == (d, source) and len(src) == n
            assert (rows[i:i + n, :P] == src[:, :P]).all() and (rows[i:i + n, P:] == src[:, :R] + 100).all()
            assert info["teacher_score"] == pytest.approx((src[:, 0] / 100).mean())
            times = np.bincount(info["indices"], minlength=len(full))  # each row equally often, then the rest once
            assert times.min() == n // len(full) and times.max() <= n // len(full) + 1
    assert [b["indices"] for b in splits["val"]["bands"].values()] == [[0, 1]] * 3


def test_traces_of_fewer_prompts_than_bands(tmp_path, monkeypatch):
    """--n-train below the number of bands would leave a band without a train prompt (and without a teacher score): it is
    refused before anything is sampled or written."""
    with pytest.raises(AssertionError, match="--n-train below the number of bands"):
        traces(tmp_path, monkeypatch, 2)
    assert not (tmp_path / "out").exists()


# ---- fkl_eval.py

def test_band_result():
    """pass@k is the share of the k-subsets of a prompt's n samples that hold a correct one, averaged over the prompts;
    outcomes are sample means, entropy and NLL token means, tokens a mean per sample."""
    n, correct = 6, [0, 1, 3, 6]
    res = fkl_eval.band_result(correct, {"first_move": 9.0}, [12.0, 30.0, 60.0], n)

    def brute(c, k):
        subsets = list(itertools.combinations([True] * c + [False] * (n - c), k))
        return sum(any(s) for s in subsets) / len(subsets)

    assert res["pass@k"] == pytest.approx([sum(brute(c, k) for c in correct) / 4 for k in range(1, n + 1)])
    assert res["pass@k"][0] == pytest.approx(sum(correct) / (n * 4)) and res["pass@k"][-1] == 0.75
    assert (res["prompts"], res["correct"]) == (4, correct)
    assert (res["first_move"], res["entropy"], res["nll"], res["tokens"]) == (9 / 24, 0.2, 0.5, 2.5)


# ---- drivers/fkl_local.py

def driver(tmp_path, stage, *more):
    return fkl_local.parser().parse_args([stage, "--work", str(tmp_path / "work"), "--data", str(tmp_path / "data"), *more])


def parsed(job, script, parser):
    """A job's command line parsed by its script's parser."""
    words = shlex.split(job.cmd)
    return parser.parse_args(words[words.index(script) + 1:])


SWEEP = {"50m": ("5e-4", "1e-3", "2e-3", "4e-3"), "100m": ("5e-4", "1e-3", "2e-3", "4e-3"), "200m": ("2.5e-4", "5e-4", "1e-3", "2e-3")}
ROUND1 = ["fkl_20m_to_50m_b64_s1000_lr4e-3", "fkl_20m_to_100m_b64_s1000_lr4e-3", "fkl_20m_to_200m_b64_s1000_lr2e-3"]


def test_driver_train_commands(tmp_path):
    """The 3 round-1 and 12 round-2 runs by name, and each fkl.py command's settings (those of the runs' run.json)."""
    work, data = str(tmp_path / "work"), str(tmp_path / "data")
    jobs = fkl_local.train(driver(tmp_path, "train", "--round", "1"))
    assert [j.name for j in jobs] == ROUND1
    for job, chunk in zip(jobs, (16, 8, 8)):
        a = parsed(job, "fkl.py", fkl.parser())
        assert (a.steps, a.warmup, a.batch, a.min_lr_frac, a.val_every, a.val_at, a.save_every) == (1000, 100, 64, 0.1, 25, [], 50)
        assert a.weight_decay == 0.01  # the runs before the option: its default, so their run.json settings still match
        assert (a.traces, a.teacher, a.chunk) == (f"{work}/traces_20m", f"{work}/bases/20m", chunk)
        heavier = fkl.parser().parse_args(shlex.split(job.cmd)[shlex.split(job.cmd).index("fkl.py") + 1:] + ["--weight-decay", "0.1"])
        assert heavier.weight_decay == 0.1 and {k: v for k, v in vars(heavier).items() if k != "weight_decay"} == {k: v for k, v in vars(a).items() if k != "weight_decay"}
        assert (a.out, a.wandb_project, a.wandb_id) == (f"{work}/runs/{job.name}", "synth-chess-fkl", job.name)
        assert job.done == f"{a.out}/DONE"
    jobs = fkl_local.train(driver(tmp_path, "train"))
    assert [j.name for j in jobs] == [f"fkl2_20m_to_{s}_b64_s5000_lr{lr}" for s, lrs in SWEEP.items() for lr in lrs]
    for job in jobs:
        a = parsed(job, "fkl.py", fkl.parser())
        size = job.name.split("_")[3]
        assert (a.steps, a.warmup, a.batch, a.min_lr_frac, a.val_every, a.val_at, a.save_every) == (5000, 100, 64, 0.01, 100, [25, 50], 500)
        assert (a.traces, a.student, a.chunk) == (f"{work}/traces_20m_320k", f"{work}/bases/{size}", {"50m": 16}.get(size, 8))
        assert a.out == f"{work}/runs2/{job.name}" and a.lr == float(job.name.split("_lr")[1])
    assert data not in " ".join(j.cmd for j in jobs)  # the traces hold the prompts


def test_driver_traces_commands(tmp_path):
    """Round 1: 64,000 traces with the defaults (seed 0, one GPU, 60 GB); round 2: 320,000, seed 1, three GPUs, 48 GB.
    Nothing is uploaded unless --s3 names a root."""
    bands = [str(tmp_path / "data" / f"chess_rlb_b{k}full") for k in (1, 2, 3)]
    for rnd, name, want in ((1, "traces_20m", (64000, 0, 1, 60.0)), (2, "traces_20m_320k", (320000, 1, 3, 48.0))):
        jobs = fkl_local.traces(driver(tmp_path, "traces", "--round", str(rnd)))
        assert len(jobs) == 1 and jobs[0].done == str(tmp_path / "work" / name / "meta.json")
        a = parsed(jobs[0], "fkl_traces.py", fkl_traces.parser())
        assert (a.n_train, a.seed, a.gpus, a.mem_gb) == want and a.data == bands
        assert (a.teacher, a.out) == (str(tmp_path / "work" / "bases" / "20m"), str(tmp_path / "work" / name))
    jobs = fkl_local.traces(driver(tmp_path, "traces", "--s3", "s3://bucket/root"))
    assert shlex.split(jobs[1].cmd)[-2:] == [str(tmp_path / "work" / "traces_20m_320k"), "s3://bucket/root/fkl/traces_20m_b1b2b3_320k/"]


def sweep_runs(tmp_path, final):
    """Round-2 run dirs with a final validation row each; a run is finished unless its KL is negative."""
    a = driver(tmp_path, "eval")
    for size, lrs in SWEEP.items():
        for lr, kl in zip(lrs, final[size]):
            run = fkl_local.run_dir(a, 2, size, lr)
            os.makedirs(run)
            with open(os.path.join(run, "val.jsonl"), "w") as f:
                f.write(json.dumps({"step": 0, "fkl": 0.2}) + "\n" + json.dumps({"step": 5000, "fkl": abs(kl)}) + "\n")
            if kl > 0:
                write_json(os.path.join(run, "DONE"), {"step": 5000, "reason": "max_steps"})
    return a


def test_driver_eval_commands(tmp_path):
    """Round 1: the four bases at n = 128, each run's every 100th checkpoint at n = 32 and its last at n = 128. Round 2:
    per student the picked run's last checkpoint at n = 128 and, of its finished run with the lowest final validation
    KL, the last at n = 128 and every 500th at n = 32, with a 48 GB cache."""
    work, bands = str(tmp_path / "work"), [str(tmp_path / "data" / f"chess_rlb_b{k}full") for k in (1, 2, 3)]
    jobs = fkl_local.evals(driver(tmp_path, "eval", "--round", "1"))
    tags = [f"base_{s}" for s in ("20m", "50m", "100m", "200m")] + \
        [f"{run}@{step}_n{n}" for run in ROUND1 for step, n in [(1000, 128)] + [(s, 32) for s in range(100, 1000, 100)]]
    assert [j.done for j in jobs] == [f"{work}/evals/{t}.json" for t in tags] and len(jobs) == 34
    for job, tag in zip(jobs, tags):
        e = parsed(job, "fkl_eval.py", fkl_eval.parser())
        assert (e.data, e.mem_gb, e.out, job.name) == (bands, 60.0, job.done, f"eval_{tag}")
        if tag.startswith("base_"):
            assert (e.model, e.run, e.n) == (f"{work}/bases/{tag[5:]}", None, 128)
        else:
            assert (e.run, f"{os.path.basename(e.run)}@{e.step}_n{e.n}") == (f"{work}/runs/{tag.split('@')[0]}", tag)

    # the final validation KLs of the 2026-12-02 sweep; the 200m lr 5e-4 run was stopped at step 2,500
    a = sweep_runs(tmp_path, {"50m": (0.0247, 0.0219, 0.0200, 0.0195), "100m": (0.0241, 0.0210, 0.0190, 0.0184),
                              "200m": (0.0246, -0.0001, 0.0187, 0.0177)})
    assert [fkl_local.lowest_kl(a, s) for s in SWEEP] == ["4e-3", "4e-3", "2e-3"]
    with pytest.raises(SystemExit, match=f"no finished round-2 run of the 50m under {tmp_path}/elsewhere: its evaluations follow the train stage"):
        fkl_local.evals(fkl_local.parser().parse_args(["eval", "--work", str(tmp_path / "elsewhere"), "--data", str(tmp_path / "data")]))
    jobs = fkl_local.evals(a)
    assert len(jobs) == 33
    for size, pick, best, mine in zip(SWEEP, ("2e-3", "2e-3", "1e-3"), ("4e-3", "4e-3", "2e-3"), (jobs[:11], jobs[11:22], jobs[22:])):
        runs = [f"fkl2_20m_to_{size}_b64_s5000_lr{lr}" for lr in (pick, best)]
        assert [j.name for j in mine] == [f"eval_{runs[0]}@5000_n128", f"eval_{runs[1]}@5000_n128"] + \
            [f"eval_{runs[1]}@{step}_n32" for step in range(500, 5000, 500)]
        for job in mine:
            e = parsed(job, "fkl_eval.py", fkl_eval.parser())
            assert job.cmd.startswith("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ") and (e.mem_gb, e.data) == (48.0, bands)
            assert (e.run, e.out) == (f"{work}/runs2/{job.name[5:].split('@')[0]}", f"{work}/evals2/{job.name[5:]}.json")
            assert job.done == e.out and f"@{e.step}_n{e.n}" in job.name


def test_driver_export(tmp_path, monkeypatch, capsys):
    """Each picked run's step 5000 as a model dir: the base's files, the checkpoint as model.safetensors, and fkl.json
    as published in chess/bases/fkl20m_<size>_5B."""
    a = driver(tmp_path, "export")
    for size, lr in (("50m", "2e-3"), ("100m", "2e-3"), ("200m", "1e-3")):
        ckpt = os.path.join(fkl_local.run_dir(a, 2, size, lr), "ckpt")
        os.makedirs(ckpt)
        os.makedirs(fkl_local.base(a, size))
        for path, text in ((os.path.join(ckpt, "5000.safetensors"), f"student {size}"),
                           (os.path.join(fkl_local.base(a, size), "model.safetensors"), "base"),
                           (os.path.join(fkl_local.base(a, size), "synth.json"), "{}")):
            with open(path, "w") as f:
                f.write(text)
    jobs = fkl_local.export(a)
    assert [j.name for j in jobs] == [f"export_fkl20m_{s}_5B" for s in ("50m", "100m", "200m")]
    assert [j.done for j in jobs] == [str(tmp_path / "work" / "export" / f"fkl20m_{s}_5B" / "fkl.json") for s in ("50m", "100m", "200m")]
    for job in jobs:
        subprocess.run(job.cmd, shell=True, check=True)
    monkeypatch.setattr(fkl_local.subprocess, "run", lambda *a, **k: pytest.fail("an export that is there is written again"))
    fkl_local.run(jobs, [""], str(tmp_path / "logs"))  # --run on a work dir that holds the exports leaves them
    assert capsys.readouterr().out.splitlines() == [f"export_fkl20m_{s}_5B: done already" for s in ("50m", "100m", "200m")]
    monkeypatch.undo()
    out = tmp_path / "work" / "export" / "fkl20m_50m_5B"
    assert sorted(os.listdir(out)) == ["fkl.json", "model.safetensors", "synth.json"]
    assert (out / "model.safetensors").read_text() == "student 50m"
    assert (out / "fkl.json").read_text() == (
        '{"source_base": "chess/bases/cot410noinj_50m_5B@1875", "distilled_from": "chess/bases/cot410noinj_20m_5B@1875", '
        '"run": "fkl2_20m_to_50m_b64_s5000_lr2e-3", "step": 5000, '
        '"traces": "s3://scale-ml/genai/rl-distill/synth/fkl/traces_20m_b1b2b3_320k"}\n')
    assert read_json(str(tmp_path / "work" / "export" / "fkl20m_200m_5B" / "fkl.json"))["run"] == "fkl2_20m_to_200m_b64_s5000_lr1e-3"
    jobs = fkl_local.export(driver(tmp_path, "export", "--s3", "s3://bucket/root"))
    assert shlex.split(jobs[1].cmd)[-2:] == [str(out), "s3://bucket/root/chess/bases/fkl20m_50m_5B/"]
    assert json.loads(shlex.split(jobs[0].cmd)[-3])["traces"] == "s3://bucket/root/fkl/traces_20m_b1b2b3_320k"


def test_driver_fetch_commands(tmp_path):
    jobs = fkl_local.fetch(driver(tmp_path, "fetch"))
    root = "s3://scale-ml/genai/rl-distill/synth"
    assert [shlex.split(j.cmd)[-2:] for j in jobs] == \
        [[f"{root}/chess/bases/cot410noinj_{s}_5B@1875/", f"{tmp_path}/work/bases/{s}/"] for s in ("20m", "50m", "100m", "200m")] + \
        [[f"{root}/data/chess_rlb_b{k}full/", f"{tmp_path}/data/chess_rlb_b{k}full/"] for k in (1, 2, 3)]


def test_driver_runs_unfinished_jobs_on_its_workers(tmp_path, monkeypatch):
    """Every unfinished job runs once, from the synth folder, on one of the workers' GPUs, its output in logs/."""
    ran = []

    def fake_run(cmd, shell, cwd, env, stdout, stderr):
        ran.append((cmd, cwd, env["CUDA_VISIBLE_DEVICES"], stdout.name))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(fkl_local.subprocess, "run", fake_run)
    done = tmp_path / "DONE"
    done.write_text("")
    jobs = [fkl_local.Job(f"job{i}", str(done) if i == 1 else str(tmp_path / f"missing{i}"), f"cmd {i}") for i in range(5)]
    fkl_local.run(jobs, ["1", "3"], str(tmp_path / "logs"))
    assert sorted(r[0] for r in ran) == ["cmd 0", "cmd 2", "cmd 3", "cmd 4"]
    assert all(cwd == fkl_local.SYNTH and gpu in ("1", "3") for _, cwd, gpu, _ in ran)
    assert sorted(os.path.basename(r[3]) for r in ran) == ["job0.log", "job2.log", "job3.log", "job4.log"]


def test_driver_slots(tmp_path):
    """Sampling takes the round's number of distinct GPUs as one job; training and evaluation a worker per GPU listed."""
    assert fkl_local.slots(driver(tmp_path, "traces", "--gpus", "1", "1", "4", "6")) == ["1,4,6"]
    assert fkl_local.slots(driver(tmp_path, "traces", "--round", "1", "--gpus", "5", "6")) == ["5"]
    assert fkl_local.slots(driver(tmp_path, "train", "--gpus", "1", "1", "3")) == ["1", "1", "3"]
    assert fkl_local.slots(driver(tmp_path, "export")) == [""]
    with pytest.raises(AssertionError):
        fkl_local.slots(driver(tmp_path, "traces", "--gpus", "1", "1"))


# ---- fkl.py on the chess bases (GPU)

def trainer(tmp_path, student="50m", steps=20, **kw):
    args = fkl.parser().parse_args([
        "--traces", TRACES, "--teacher", f"{BASES}/20m", "--student", f"{BASES}/{student}", "--lr", "4e-3", "--steps", str(steps),
        "--warmup", "5", "--batch", "16", "--val-every", "10", "--save-every", "10", "--out", str(tmp_path),
        "--wandb-project", "x", "--wandb-id", "x", *[x for k, v in kw.items() for x in (f"--{k.replace('_', '-')}", str(v))]])
    return fkl.FKL(args)


def hf_logprobs(path, tokens):
    """log p (fp32) of the token after each position, from HF Qwen3 on the model dir's weights."""
    from safetensors.torch import load_file
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = read_json(os.path.join(path, "config.json"))
    model = Qwen3ForCausalLM(Qwen3Config(**cfg)).cuda().float()
    w = load_file(os.path.join(path, "model.safetensors"))
    model.load_state_dict({**w, "lm_head.weight": w["model.embed_tokens.weight"]})
    with torch.no_grad():
        return model(tokens[:, :-1]).logits.float().log_softmax(-1)


@gpus(1)
@devbox
def test_loss_matches_hf(tmp_path):
    """The compiled bf16 loss of a batch against HF in fp32 (KL(teacher || student) summed over trained tokens); bf16
    rounding alone (under 1e-3 nats per token) when the student is the teacher."""
    t = trainer(tmp_path)
    ids, plen = t.batches(1).next()
    ids, plen = ids[:4], plen[:4]
    tokens, mask = ids % ENV, fkl.trained(ids, plen)
    log_t, log_s = hf_logprobs(f"{BASES}/20m", tokens), hf_logprobs(f"{BASES}/50m", tokens)
    ref = (F.kl_div(log_s, log_t, log_target=True, reduction="none").sum(-1) * mask).sum()
    with torch.no_grad():
        mine = t.loss(t.params, ids, plen)
    assert abs(mine.item() - ref.item()) < 0.02 * ref.item(), (mine.item(), ref.item())
    same = trainer(tmp_path / "self", student="20m")
    with torch.no_grad():
        assert same.loss(same.params, ids, plen).item() < 1e-3 * mask.sum().item()


@gpus(1)
@devbox
def test_short_run(tmp_path):
    """20 steps: the validation KL falls, every band is recorded, checkpoints land at 0, 10 and 20."""
    t = trainer(tmp_path)
    t.run()
    val = t.records["val"]
    assert [r["step"] for r in val] == [0, 10, 20]
    assert val[-1]["fkl"] < val[0]["fkl"]
    assert {"fkl_B1", "fkl_B2", "fkl_B3"} <= set(val[0])
    assert sorted(os.listdir(tmp_path / "ckpt")) == ["0.safetensors", "10.safetensors", "20.safetensors"]
    assert t.s["weight_decay"] == 0.01 and t.opt.param_groups[0]["weight_decay"] == 0.01 and t.opt.param_groups[1]["weight_decay"] == 0.0  # not on the norms


def test_second_epoch_reshuffles_all_rows():
    """fkl.py --epochs 2: steps past one pass take the next epoch's own permutation of every row (sft.Batches)."""
    from sft import Batches
    b = Batches.__new__(Batches)
    b.rows, b.batch, b.seed, b.per_epoch, b.perm = np.zeros((40, 1)), 8, 0, 5, (None, None)
    first, second = ([b.indices(s, sort=False) for s in range(e * 5 + 1, e * 5 + 6)] for e in (0, 1))
    assert sorted(np.concatenate(first)) == sorted(np.concatenate(second)) == list(range(40))
    assert not np.array_equal(np.concatenate(first), np.concatenate(second))
    assert fkl.parser().parse_args(["--traces", "t", "--teacher", "a", "--student", "b", "--lr", "1", "--out", "o", "--wandb-project",
                                    "x", "--wandb-id", "x"]).epochs == 1
