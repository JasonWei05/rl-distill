"""Each chess page builder end to end on a tiny hand-made mirror of S3 runs/ (--no-sync: no aws; kubectl and W&B are
fakes): the page is written, the data embedded in it parses and says what the run dirs say."""

import json
import math
import os
import re
import subprocess
import types

import pandas as pd
import pytest
import wandb

from drivers.ev_sweep import info, schedule
from plans import opd_plan, rl_band_plan
from plans import rl_scale_plan as P
from reports import (ablation_report, chess_pretrain_report, curves, ev_sweep_report, fkl_report, ladder_report, matched_report, opd_report,
                     rlb_report, rls_report)
from test_reports_curves import NoWandb, fake_run
from drivers import pick_teachers as T  # noqa: E402
from test_reports_fits import grid


@pytest.fixture(autouse=True)
def no_processes(monkeypatch):
    """A --no-sync build starts no process."""
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail(f"a --no-sync build ran {a[0]}"))


def rl_run(root, name, prompts, score, budget, complete="max_steps"):
    """An RL run dir validated before RL and at every doubling of rollouts from 4,096 to budget: pass@1 % score(rollouts),
    3 TFLOPs per rollout."""
    per_step = P.MINIBATCHES * prompts * P.N
    at = [0] + [2 ** e for e in range(12, 25) if 2 ** e % per_step == 0 and 2 ** e <= budget]
    fake_run(root, name, [[n // per_step, score(n) / 100] for n in at], [[n // per_step, 3.0 * n] for n in at], complete)


def loglin(B):
    """pass@1 % of a ladder run with B rollouts per update: 30 before RL, then 20 + 10 log10 rollouts less the squared
    doublings of B from 64. Smoothed over three validations a doubling apart it is the same line, but for the first
    validation after step 0 and the last (the mean of the last two: 5 log10 2 = 1.505 lower)."""
    return lambda n: 30.0 if n == 0 else 20 + 10 * math.log10(n) - math.log2(B / 64) ** 2


def line(n):
    return 20 + 10 * math.log10(n)


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)
    return str(path)


def rls_page(tmp_path, monkeypatch):
    """The page rls_report writes when the 100m grid's runs hold test_reports_fits.grid's planted law; the aws commands
    it ran."""
    cache, out, synced = tmp_path / "rls_cache", str(tmp_path / "rls.html"), []
    for b in grid(0.5, 0.0, slope=8.0):
        per_step = P.MINIBATCHES * b["rollouts"]
        for r in b["runs"]:
            at = [v for v in r["val"] if v[0] % per_step == 0]
            fake_run(cache / "rls", P.big_name(b["rollouts"] // P.N, float(r["lr"])), [[v[0] // per_step, v[1] / 100] for v in at],
                     [[v[0] // per_step, v[2]] for v in at], "max_steps")
    monkeypatch.setattr(rls_report, "aws", synced.append)
    monkeypatch.setattr(wandb, "Api", NoWandb)
    rls_report.main(["--cache", str(cache), "--html", out, "--note", "see </b>"])
    return out, synced


def test_rls_page(tmp_path, monkeypatch):
    out, synced = rls_page(tmp_path, monkeypatch)
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', open(out).read(), re.S).group(1))
    assert [s["model"] for s in data["sizes"]] == ["20M", "50M", "20M-5B", "100M", "200M"] and data["note"] == "see </b>"
    assert len(synced) == 6 and all(c[:3] == ["aws", "s3", "sync"] for c in synced)  # the re-scored checkpoints, then each size's runs
    big, want = data["sizes"][3], rls_report.laws(grid(0.5, 0.0, slope=8.0))
    runs = [r for b in big["batches"] for r in b["runs"]]
    assert len(runs) == 40 and all(r["status"] == "done" and r["val"][0][:2] == [0, pytest.approx(30.0)] for r in runs)
    assert runs[0]["val"][-1][0] == 2 ** 21 and runs[0]["val"][-1][2:] == [3.0 * 2 ** 21] * 2  # no W&B: every counted TFLOP trained
    assert [p["rollouts"] for p in big["laws"]["points"]] == [2 ** e for e in range(14, 22)]
    for law in ("ridge", "batch", "lr", "loglin"):  # the run dirs give the fits of the grid they were written from
        assert big["laws"]["rollouts"][law]["slope"] == pytest.approx(want["rollouts"][law]["slope"], abs=1e-6)
    assert big["laws"]["rollouts"]["batch"]["slope"] == pytest.approx(0.5, abs=0.05)
    others = [s for s in data["sizes"] if s["model"] != "100M"]
    assert all(s["laws"] is None for s in others) and {r["status"] for s in others for b in s["batches"] for r in b["runs"] if r} == {"queued"}


@pytest.mark.parametrize("report", [rls_report, rlb_report, chess_pretrain_report])
def test_pages_need_a_cache(report, tmp_path, monkeypatch, capsys):
    """These builders sync their cache (two of them with --delete) and one keeps files in it: no default dir, which a
    loop building the same page could be using."""
    monkeypatch.setattr(report, "aws", lambda cmd: pytest.fail(f"synced: {cmd}"))
    monkeypatch.setattr(wandb, "Api", lambda: pytest.fail("asked W&B"))
    with pytest.raises(SystemExit) as e:
        report.main(["--html", str(tmp_path / "page.html")])
    assert e.value.code == 2 and "--cache" in capsys.readouterr().err and os.listdir(tmp_path) == []


def test_flops_cache_is_not_written_when_wandb_fails(tmp_path):
    """A finished run's W&B rows are kept in its mirror dir (whole, never half a file) only when W&B answered: an empty
    list kept there would count every TFLOP of the run as trained in every later build."""
    best = {"history": [[0, 0.3], [2, 0.4]], "tflops": [[0, 0.0], [2, 8.0]]}
    rows = [{"_step": 2, "tflops/gen": 1.0, "tflops/update_actor": 3.0, "groups/mixed": 0.25},
            {"_step": 1, "tflops/gen": 1.0, "tflops/update_actor": 3.0, "groups/mixed": 0.5}]
    up = types.SimpleNamespace(run=lambda path: types.SimpleNamespace(history=lambda keys, samples, pandas: rows))

    def down(path):
        raise wandb.errors.CommError("no answer")
    os.makedirs(tmp_path / "run")
    for api in (NoWandb(), types.SimpleNamespace(run=down)):
        assert rls_report.untrained_share(api, str(tmp_path), "run", best, True) == {0: 0.0, 2: 0.0} and os.listdir(tmp_path / "run") == []
    want = {0: 0.0, 2: (0.5 * 3 + 0.75 * 3) / 8}
    assert rls_report.untrained_share(up, str(tmp_path), "run", best, None) == want and os.listdir(tmp_path / "run") == []  # still running
    assert rls_report.untrained_share(up, str(tmp_path), "run", best, True) == want and os.listdir(tmp_path / "run") == ["flops.json"]
    assert json.load(open(tmp_path / "run" / "flops.json")) == [[1, 1.0, 3.0, 0.5], [2, 1.0, 3.0, 0.25]]
    assert rls_report.untrained_share(NoWandb(), str(tmp_path), "run", best, True) == want  # from the file


class BandWandb:
    """W&B holding one run of the band lr sweep: the training curves at steps 1 and 2, the group fractions at step 2 only."""

    def run(self, path):
        if not path.endswith("-b1-" + rl_band_plan.run_name("50m", 2e-6)):
            raise ValueError(path)
        rows = [{"_step": 1, "train/score": 0.5, "response_length/mean": 20.0, "actor/entropy": 1.5, "timing_s/step": 2.0},
                {"_step": 2, "train/score": 0.6, "response_length/mean": 21.0, "actor/entropy": 1.4, "timing_s/step": 4.0,
                 "groups/mixed": 0.4, "groups/all_zero": 0.35, "groups/all_one": 0.25}]
        return types.SimpleNamespace(history=lambda keys, samples, pandas: [r for r in rows if all(k in r for k in keys)])


def test_band_lr_sweep_page(tmp_path, monkeypatch):
    """rlb_report: a panel per band and size with its four rates; a run's state and validations from its run dir, its
    training curves from W&B."""
    cache, out, synced = tmp_path / "rlb_cache", str(tmp_path / "rlb.html"), []
    root, name = cache / "chess_rlb_b1" / "rl2", rl_band_plan.run_name
    fake_run(root, name("50m", 2e-6), [[0, 0.3], [10, 0.4]], complete="early_stop", best_step=10, best_value=0.4,
             previous={"history": [[0, 0.25]], "best_step": 0, "best_value": 0.25})  # restarted with another --val-n
    fake_run(root, name("50m", 5e-6), [[0, 0.3]], best_step=0, best_value=0.3)
    os.makedirs(root / name("50m", 1e-5))
    (root / name("50m", 1e-5) / "job.log").write_text("started\n")
    (tmp_path / "findings.txt").write_text("first\n\nsecond </p>\n")
    monkeypatch.setattr(rlb_report, "aws", synced.append)
    monkeypatch.setattr(wandb, "Api", BandWandb)
    rlb_report.main(["--cache", str(cache), "--html", out, "--note", "a note", "--findings", str(tmp_path / "findings.txt")])
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', open(out).read(), re.S).group(1))
    assert [c[5] for c in synced] == [f"{rlb_report.S3}/runs/chess_rlb_{b}/rl2" for b in rl_band_plan.BANDS] and all(c[:4] == ["aws", "s3", "sync", "--delete"] for c in synced)
    assert [(p["band"], p["size"], p["rollouts"]) for p in data["panels"]] == [(b.upper(), s.upper(), 4 * n) for b in rl_band_plan.BANDS for s, n in rl_band_plan.PROMPTS.items()]
    assert (data["note"], data["findings"], data["steps"], data["lrs"]) == ("a note", ["first", "second </p>"], 2000, ["2e-06", "5e-06", "1e-05", "2e-05"])
    done, running, starting, queued = data["panels"][0]["runs"]
    assert [r["status"] for r in data["panels"][0]["runs"]] == ["early stop", "running", "starting", "queued"]
    assert (done["val"], done["val4"], done["best"], done["best4"]) == ([[0, 30.0], [10, 40.0]], [[0, 25.0]], [10, 40.0], [0, 25.0])
    assert done["train"] == {"score": [[1, 50.0], [2, 60.0]], "length": [[1, 20.0], [2, 21.0]], "entropy": [[1, 1.5], [2, 1.4]],
                             "mixed": [[2, 40.0]], "all_zero": [[2, 35.0]], "all_one": [[2, 25.0]]}
    assert (done["step"], done["step_s"]) == (2, 3.0) and (running["step"], running["train"], running["best4"]) == (0, {}, None)
    assert queued == {"lr": "2e-05", "status": "queued", "val": [], "val4": [], "best4": None, "best": None, "step": 0, "step_s": None, "train": {}}
    assert {r["status"] for p in data["panels"][1:] for r in p["runs"]} == {"queued"}
    # one history call per group of keys: asked for all of them at once (the sweep page's runs log them all), W&B gives
    # only the rows that have every key
    path = "rl-distill/synth-chess-rlb2/rlb2-b1-" + name("50m", 2e-6)
    assert rls_report.wandb_curves(BandWandb(), path) == {k: [[2, v]] for k, v in (("score", 0.6), ("mixed", 0.4), ("all_zero", 0.35), ("all_one", 0.25),
                                                                                   ("length", 21.0), ("entropy", 1.4), ("step_s", 4.0))}
    assert rls_report.wandb_curves(BandWandb(), path + "x") == {} and not os.path.exists(out + ".tmp")


def test_forward_kl_page(tmp_path, capsys):
    """fkl_report: every run's validation records and evaluations, the bases' evaluations and the traces' rows."""
    runs, evals, bases, traces = (tmp_path / x for x in ("runs2", "evals2", "evals", "traces"))
    picked, stopped = "fkl2_20m_to_50m_b64_s5000_lr2e-3", "fkl_20m_to_100m_b64_s1000_lr4e-3"
    for d in (runs / picked, runs / stopped, evals, bases, traces):
        os.makedirs(d)
    (runs / picked / "val.jsonl").write_text('{"step": 25, "kl": 0.5}\n{"step": 50, "kl": 0.4}\n')
    (runs / picked / "DONE").touch()
    (runs / stopped / "val.jsonl").write_text("")
    (runs / stopped / "STOPPED").touch()
    band = {"pass@k": [0.123456789, 0.5], "closed_think": 1.0, "first_move": 0.9, "all_calls": 0.8, "entropy": 0.123456789, "nll": 0.3, "tokens": 40.0}
    row = {"B1": {"pass": [0.12346, 0.5], "closed_think": 1.0, "first_move": 0.9, "all_calls": 0.8, "entropy": 0.12346, "nll": 0.3, "tokens": 40.0}}
    for f in (evals / f"{picked}@5000_n128.json", evals / f"{picked}@5000_n32.json", evals / f"{picked}@500_n32.json", bases / "base_20m.json"):
        write_json(f, {"bands": {"B1": band}})
    write_json(traces / "meta.json", {"splits": {"train": {"bands": {"B1": {"rows": [0, 21334], "teacher_score": 0.612345}}}}})
    out = str(tmp_path / "fkl.html")
    fkl_report.main(["--runs", str(runs), "--evals", str(evals), "--bases", str(bases), "--traces", str(traces), "--out", out])
    data = curves.page_data(out)
    assert data["bases"] == {"20m": row} and data["traces"] == {"train": {"B1": {"rows": 21334, "teacher_score": 0.6123}}}
    assert data["runs"] == [
        {"name": picked, "size": "50m", "lr": 0.002, "lr_label": "2e-3", "steps": 5000, "batch": 64, "done": True, "stopped": False,
         "val": [{"step": 25, "kl": 0.5}, {"step": 50, "kl": 0.4}], "evals": {"128": {"5000": row}, "32": {"500": row, "5000": row}}},
        {"name": stopped, "size": "100m", "lr": 0.004, "lr_label": "4e-3", "steps": 1000, "batch": 64, "done": False, "stopped": True,
         "val": [], "evals": {}}]
    assert list(data["runs"][0]["evals"]["32"]) == ["500", "5000"]  # by step
    assert capsys.readouterr().out.strip() == f"{out}: 1 bases, 2 runs, 3 evals"


def ladder_ledger(path, rows):
    """A launch ledger: rows of (pod tag, run, size, prompts per update, borrowed)."""
    return write_json(path, {"launched": "2026-01-02 03:04 UTC", "code": "abc1234", "runs": [
        {"tag": t, "run": r, "size": s, "B": 16 * p, "lr": 8e-5, "budget": 2 ** 21, "borrow": b} for t, r, s, p, b in rows]})


def b1_page(tmp_path, compare=None):
    """ladder_report's b1 page of: the 50m at 32, 64 and 256 rollouts per update (complete, to 2M) and at 128 (at 262k, no
    pod), a 100m run not started; the 20m-5B grid's 32, 64 and 128 at 8e-5 and 64 at 1.13e-4 and at 4e-5."""
    root = tmp_path / "cache" / "chess_rlb_b1full" / "rls"
    run = lambda size, p, lr="8e-05", end="lv": f"{size}_5B_noinj_b{p}x4_n16_lr{lr}_{end}"
    for p in (2, 4, 16):
        rl_run(root, run("50m", p), p, loglin(16 * p), 2 ** 21)
    rl_run(root, run("50m", 8), 8, loglin(128), 2 ** 18, complete=None)
    for p, lr in ((2, "8e-05"), (4, "8e-05"), (8, "8e-05"), (4, "0.000113"), (4, "4e-05")):
        rl_run(root, run("20m", p, lr, "wu10"), p, loglin(16 * p), 2 ** 21)
    ledger = ladder_ledger(tmp_path / "runs.json", [(f"chess-5b-50m-b{p}", run("50m", p), "50m", p, False) for p in (2, 4, 8, 16)]
                           + [("chess-5b-100m-b4", run("100m", 4), "100m", 4, True)])
    out = str(tmp_path / "b1.html")
    ladder_report.main(["b1", "--runs", ledger, "--cache", str(tmp_path / "cache"), "--html", out, "--no-sync",
                        *(["--compare", compare] if compare else [])])
    return out


def test_b1_ladder_page(tmp_path, monkeypatch, capsys):
    out = b1_page(tmp_path, compare=rls_page(tmp_path, monkeypatch)[0])
    data = curves.page_data(out)
    assert "<title>Chess RL 5B ladder</title>" in open(out).read() and "band" not in data
    assert (data["launched"], data["code"]) == ("2026-01-02 03:04 UTC", "abc1234")
    assert [r["state"] for r in data["runs"]] == ["done", "done", "queued", "done", "queued"]
    assert all((r["sup"], r["job"], r["attempts"], r["pod"], r["problems"]) == ("none", None, 0, "-", []) for r in data["runs"])
    c = data["runs"][1]["curve"]  # 64 rollouts per update: [rollouts, pass@1 %, smoothed]
    assert c[0][:2] == [0, 30.0] and c[3] == [2 ** 14, round(line(2 ** 14), 2), pytest.approx(line(2 ** 14), abs=0.01)]
    assert c[-1] == [2 ** 21, round(line(2 ** 21), 2), pytest.approx(line(2 ** 21) - 5 * math.log10(2), abs=0.01)]
    assert data["runs"][4]["curve"] == [] and len(data["runs"][2]["curve"]) == 8  # before RL, then 4k ... 262k
    # the 20m: the 20m-5B grid's runs at the ladder's two rates
    assert [(r["B"], r["lr"]) for r in data["ref"]] == [(32, 8e-05), (64, 0.000113), (64, 8e-05), (128, 8e-05)]
    assert [p[0] for p in data["sizes"]["20m"]["frontier"]] == [2 ** k for k in range(12, 22)]
    fifty = data["sizes"]["50m"]  # 3+ runs at every doubling; the best is always the 64
    assert fifty["s0"] == 30.0 and [p[0] for p in fifty["frontier"]] == [2 ** k for k in range(12, 22)]
    assert fifty["frontier"][1:-1] == [[2 ** k, pytest.approx(line(2 ** k), abs=0.011), 64, 8e-05] for k in range(13, 21)]
    assert [2 ** 16, 64, 64.0, True] in fifty["best_batch"]["8e-05"] and list(fifty["best_batch"]) == ["8e-05"]
    assert {k.split(":")[0] for k in fifty["fits"]} == {"0", "1", "2"}  # 8 budgets from 16k: at most 2 doublings held out
    held = fifty["fits"]["1:loglin"]  # fitted to 16k ... 1M, where the frontier is the line; 2M is the last validation
    assert held["params"] == pytest.approx([20, 10], rel=0.01) and held["err_last"] == pytest.approx(5 * math.log10(2), abs=0.02)
    assert data["sizes"]["100m"] == {"frontier": [], "best_batch": {}, "s0": None, "fits": {}}
    # the 1B ladder's frontiers, from rls_report's page: only its 100m grid has laws
    assert [p[0] for p in data["old"].pop("100m")] == [2 ** e for e in range(14, 22)] and data["old"] == {"20m": None, "50m": None, "200m": None}
    said = capsys.readouterr().out.splitlines()
    assert said[0].endswith("UTC: done=3 queued=2") and said[1:] == ["  queued: chess-5b-50m-b8(D) chess-5b-100m-b4(B)"]


def test_band_ladder_page_with_supervisors(tmp_path, monkeypatch, capsys):
    """A band page with --supervisors: each run's state from its COMPLETE.json, its supervisor dir and its pod's phase."""
    b1 = b1_page(tmp_path)
    root, sup = tmp_path / "cache" / "chess_rlb_b3full" / "rls", tmp_path / "supervisors"
    run = lambda size, p: f"{size}_5B_B3_b{p}x4_n16_lr8e-05_lv"
    for p in (2, 4, 8):
        rl_run(root, run("20m", p), p, loglin(16 * p), 2 ** 21)
    rl_run(root, run("50m", 2), 2, loglin(32), 2 ** 16, complete=None)
    ledger = ladder_ledger(tmp_path / "runs_b3.json", [
        *[("chess-b3-p0", run("20m", p), "20m", p, False) for p in (2, 4, 8)],  # one packed pod, its runs complete
        ("chess-b3-p1", run("50m", 2), "50m", 2, False), ("chess-b3-p1", run("50m", 4), "50m", 4, False),
        ("chess-b3-p2", run("50m", 8), "50m", 8, True), ("chess-b3-p3", run("100m", 2), "100m", 2, True),
        ("chess-b3-p10", run("100m", 4), "100m", 4, True), ("chess-b3-p11", run("200m", 2), "200m", 2, True)])

    def launched(name, out="", log="", stop=False):
        (sup / name / "pod-logs").mkdir(parents=True)
        (sup / name / "supervisor.out").write_text(out)
        (sup / name / "pod-logs" / "pod.log").write_text(log)
        if stop:
            (sup / name / "STOP").touch()

    launched("chess-b3-p1-20261201", "t submitted job_id=job_old1\nt status=FAILED\n")  # the tag's earlier launch
    launched("chess-b3-p1-20261202", "t submitted job_id=job_abc1\nt status=RUNNING\n")
    launched("chess-b3-p2-20261202", "t submitted job_id=job_abc2\nt status=RUNNING\n", stop=True)
    launched("chess-b3-p3-20261202", "t submitted job_id=job_abc3\nt status=FAILED\nt submitted job_id=job_abc4\nt status=PENDING\n",
             "warn(UserWarning: Traceback of the warning)\nTraceback (most recent call last):\nRuntimeError: CUDA out of memory. Tried\nok\n")
    launched("chess-b3-p10-20261202")  # nothing submitted yet
    launched("chess-b3-p11-2026-notes", "t submitted job_id=job_none\nt status=RUNNING\n")  # not a launch's dir: <tag>-<8 digits>

    def kubectl(cmd, capture_output, text, env):
        assert cmd == ["kubectl", "get", "pods", "-n", "train", "--no-headers"] and "AWS_PROFILE" not in env
        return types.SimpleNamespace(stdout="chess-b3-p1-user-aaaaa 1/1 Running 0 3h\nchess-b3-p3-user-bbbbb 0/1 Pending 0 1h\n"
                                            "chess-b3-p10-user-ccccc 1/1 Running 0 2h\nchess-b3-p2x-user-ddddd 1/1 Running 0 2h\n")

    monkeypatch.setenv("AWS_PROFILE", "ml-worker")
    monkeypatch.setattr(subprocess, "run", kubectl)
    out = str(tmp_path / "b3.html")
    capsys.readouterr()
    ladder_report.main(["b3", "--runs", ledger, "--cache", str(tmp_path / "cache"), "--html", out, "--compare", b1,
                        "--supervisors", str(sup), "--no-sync"])
    data, html = curves.page_data(out), open(out).read()
    assert "<title>Chess RL B3 ladder</title>" in html and "chess_rlb_b3full" in html and data["band"] == "B3" and data["ref"] == []
    got = [(r["tag"].rsplit("-", 1)[1], r["state"], r["sup"], r["job"], r["attempts"], r["pod"]) for r in data["runs"]]
    assert got == [("p0", "done", "none", None, 0, "-")] * 3 + [
        ("p1", "training", "RUNNING", "job_abc1", 1, "Running"), ("p1", "starting", "RUNNING", "job_abc1", 1, "Running"),
        ("p2", "stopped", "RUNNING", "job_abc2", 1, "-"),  # chess-b3-p2x-... is another tag's pod
        ("p3", "problem", "PENDING", "job_abc4", 2, "Pending"), ("p10", "starting", "SUBMITTING", None, 0, "Running"),
        ("p11", "queued", "none", None, 0, "-")]
    assert data["runs"][6]["problems"] == ["Traceback (most recent call last):", "RuntimeError: CUDA out of memory. Tried"]
    twenty = data["sizes"]["20m"]
    assert twenty["fits"]["1:loglin"]["params"] == pytest.approx([20, 10], rel=0.01)
    assert twenty["frontier"][4] == [2 ** 16, pytest.approx(line(2 ** 16), abs=0.011), 64, 8e-05]
    assert data["sizes"]["50m"]["frontier"] == [] and data["sizes"]["50m"]["s0"] == 30.0  # one run with validations: no frontier yet
    # the same sizes' B1 frontiers, from the b1 page
    assert data["old"] == {s: [p[:2] for p in v["frontier"]] for s, v in curves.page_data(b1)["sizes"].items()} and data["old"]["50m"]
    said = capsys.readouterr().out.splitlines()
    assert said[0].endswith("UTC: done=3 problem=1 queued=1 starting=2 stopped=1 training=1")
    assert said[1:] == ["  chess-b3-p2 state=stopped sup=RUNNING attempts=1 pod=- job=job_abc2 | ",
                        "  chess-b3-p3 state=problem sup=PENDING attempts=2 pod=Pending job=job_abc4 | "
                        "Traceback (most recent call last): || RuntimeError: CUDA out of memory. Tried",
                        "  queued: chess-b3-p11(B)"]


def test_rounded_law_ladder_page(tmp_path):
    """ladder_report --rnd: a band's runs of drivers/rnd_ladder.py's ledger from runs/chess_rlm_<band>/rls, the page's rnd
    text and no B1 comparison; a pod not launched yet is queued."""
    root = tmp_path / "cache" / "chess_rlm_b2" / "rls"
    for p in (2, 4, 8):
        rl_run(root, P.rnd_name("20m", "b2", p, 8e-5), p, loglin(16 * p), 2 ** 21)
    row = lambda size, p: {"run": P.rnd_name(size, "b2", p, 8e-5), "size": size, "B": 16 * p, "lr": 8e-5, "budget": 2 ** 21, "share": 0.5}
    ledger = write_json(tmp_path / "rnd_ladder.json", {"code": "0123abcd", "bands": ["b1", "b2"], "pods": [
        {"tag": "chess-rnd-b1-p0", "band": "b1", "gpus": 4, "rows": [row("20m", 2)], "launched": "2026-12-14 06:32 UTC"},
        {"tag": "chess-rnd-b2-p0", "band": "b2", "gpus": 4, "rows": [row("20m", p) for p in (2, 4, 8)], "launched": "2026-12-14 06:33 UTC"},
        {"tag": "chess-rnd-b2-p1", "band": "b2", "gpus": 4, "rows": [row("50m", 2)], "launched": None}]})
    out = str(tmp_path / "rnd_b2.html")
    ladder_report.main(["b2", "--rnd", "--runs", ledger, "--cache", str(tmp_path / "cache"), "--html", out, "--no-sync"])
    data, html = curves.page_data(out), open(out).read()
    assert "<title>Rounded-law RL B2</title>" in html and "chess_rlm_b2" in html and "%% " not in html and "__BAND" not in html
    assert "strict format reward" in html and "pretrained on 5B" not in html and "24,800" not in html
    assert (data["band"], data["old"], data["ref"], data["launched"], data["code"]) == ("B2", {}, [], "2026-12-14 06:33Z", "0123abcd")
    assert [(r["tag"], r["size"], r["B"], r["state"], r["borrow"]) for r in data["runs"]] == [
        ("chess-rnd-b2-p0", "20m", 32, "done", True), ("chess-rnd-b2-p0", "20m", 64, "done", True), ("chess-rnd-b2-p0", "20m", 128, "done", True),
        ("chess-rnd-b2-p1", "50m", 32, "queued", True)]
    assert data["sizes"]["20m"]["frontier"][4] == [2 ** 16, pytest.approx(line(2 ** 16), abs=0.011), 64, 8e-05]
    assert ladder_report.rnd_ledger(json.load(open(ledger)), "b1")["launched"] == "2026-12-14 06:32Z"


def test_500_token_ladder_page(tmp_path):
    """ladder_report --t5: a band's runs of drivers/t5_ladder.py's ledger from runs/chess_rl5_<band>/rls: the 10m to the
    100m, the batch sizes up to 16,384 rollouts per update, the page's own text; a pod not launched yet is queued; the
    rounded-law page is not touched by the variant."""
    root = tmp_path / "cache" / "chess_rl5_b3" / "rls"
    for b in (32, 64, 128):
        rl_run(root, P.t5_name("10m", "b3", b, 8e-5), b // 16, loglin(b), 2 ** 21)
    row = lambda size, b: {"run": P.t5_name(size, "b3", b, 8e-5), "size": size, "B": b, "lr": 8e-5, "budget": 2 ** 21, "share": 1.0}
    ledger = write_json(tmp_path / "t5_ladder.json", {"code": "0123abcd", "bands": ["b1", "b3"], "pods": [
        {"tag": "chess-t5-b1-p0", "band": "b1", "gpus": 4, "rows": [row("10m", 32)], "launched": "2026-12-21 02:20 UTC"},
        {"tag": "chess-t5-b3-p0", "band": "b3", "gpus": 4, "rows": [row("10m", b) for b in (32, 64, 128)], "launched": "2026-12-21 02:28 UTC"},
        {"tag": "chess-t5-b3-p1", "band": "b3", "gpus": 4, "rows": [row("100m", 4), row("20m", 8192)], "launched": None}]})
    out = str(tmp_path / "t5_b3.html")
    ladder_report.main(["b3", "--t5", "--runs", ledger, "--cache", str(tmp_path / "cache"), "--html", out, "--no-sync"])
    data, html = curves.page_data(out), open(out).read()
    assert "<title>500-token RL B3</title>" in html and "chess_rl5_b3" in html and "%% " not in html and "__" not in html.split("const D = ")[0]
    assert "cot320k4x2_&lt;size&gt;@10000" in html and "cot410tpp" not in html and "chess_rlm" not in html and '{k:"200m"' not in html
    assert '{k:"10m",n:"10M",c:"--z10"}' in html and "8192,16384];" in html and "ten batch sizes each, to 16.8M" in html and "repeat(13," in html
    assert (data["band"], data["old"], data["launched"], data["code"]) == ("B3", {}, "2026-12-21 02:28Z", "0123abcd") and list(data["sizes"]) == ["10m", "20m", "50m", "100m"]
    assert [(r["tag"], r["size"], r["B"], r["state"]) for r in data["runs"]] == [
        ("chess-t5-b3-p0", "10m", 32, "done"), ("chess-t5-b3-p0", "10m", 64, "done"), ("chess-t5-b3-p0", "10m", 128, "done"),
        ("chess-t5-b3-p1", "100m", 4, "queued"), ("chess-t5-b3-p1", "20m", 8192, "queued")]
    assert data["sizes"]["10m"]["frontier"][4] == [2 ** 16, pytest.approx(line(2 ** 16), abs=0.011), 64, 8e-05] and data["sizes"]["100m"]["frontier"] == []


def test_500_token_start_matched_ladder_page(tmp_path):
    """ladder_report --t5 --matched: the 10m's runs of the band's 500-token ledger with the start-matched ledger's 20m,
    50m and 100m runs (<size>_t5m_<BAND>_...), the same sizes' own-base frontiers dashed (old), the start-matched
    wording; the 500-token page is as it was."""
    root = tmp_path / "cache" / "chess_rl5_b3" / "rls"
    m = lambda size, b: P.t5_name(size, "b3", b, 8e-5).replace("_t5_", "_t5m_")
    for b in (32, 64):
        rl_run(root, P.t5_name("10m", "b3", b, 8e-5), b // 16, loglin(b), 2 ** 21)
    for b in (32, 64, 128):  # a frontier point takes three runs
        rl_run(root, P.t5_name("20m", "b3", b, 8e-5), b // 16, loglin(b), 2 ** 21)  # the 20m from its own base: the dashed line
        rl_run(root, m("20m", b), b // 16, lambda n, b=b: loglin(b)(n) - 10, 2 ** 21)  # and from its start-matched base
    row = lambda name, size, b: {"run": name, "size": size, "B": b, "lr": 8e-5, "budget": 2 ** 21, "share": 1.0}
    own = write_json(tmp_path / "t5_ladder.json", {"code": "0123abcd", "bands": ["b3"], "pods": [
        {"tag": "chess-t5-b3-p0", "band": "b3", "gpus": 4, "launched": "2026-12-21 02:28 UTC",
         "rows": [row(P.t5_name("10m", "b3", b, 8e-5), "10m", b) for b in (32, 64)] + [row(P.t5_name("20m", "b3", b, 8e-5), "20m", b) for b in (32, 64, 128)]}]})
    matched = write_json(tmp_path / "t5m_ladder.json", {"code": "89abcdef", "bands": ["b3"], "matched": True, "pods": [
        {"tag": "chess-t5m-b3-p0", "band": "b3", "gpus": 4, "rows": [row(m("20m", b), "20m", b) for b in (32, 64, 128)], "launched": "2026-12-21 21:03 UTC"},
        {"tag": "chess-t5m-b3-p1", "band": "b3", "gpus": 4, "rows": [row(m("100m", 4), "100m", 4)], "launched": None}]})
    out = str(tmp_path / "t5m_b3.html")
    ladder_report.main(["b3", "--t5", "--runs", own, "--matched", matched, "--cache", str(tmp_path / "cache"), "--html", out, "--no-sync"])
    data, html = curves.page_data(out), open(out).read()
    assert "<title>500-token start-matched RL B3</title>" in html and "· start-matched 500-token models</h1>" in html and "__" not in html.split("const D = ")[0]
    assert "<b>Start-matched.</b> The 20M, 50M and 100M here start from students of the 10M" in html and "fklt5_10m_&lt;size&gt;" in html
    assert "Dashed: the same size from its own fine-tuned base (the 500-token ladder on this dataset)." in html and "started at the 10M's level" in html
    assert [(r["tag"], r["size"], r["B"], r["state"]) for r in data["runs"]] == [
        ("chess-t5-b3-p0", "10m", 32, "done"), ("chess-t5-b3-p0", "10m", 64, "done"), ("chess-t5m-b3-p0", "20m", 32, "done"),
        ("chess-t5m-b3-p0", "20m", 64, "done"), ("chess-t5m-b3-p0", "20m", 128, "done"), ("chess-t5m-b3-p1", "100m", 4, "queued")]
    assert all("_t5m_" in r["run"] for r in data["runs"] if r["size"] != "10m") and all("_t5_" in r["run"] for r in data["runs"] if r["size"] == "10m")
    assert (data["launched"], data["code"]) == ("2026-12-21 21:03Z", "89abcdef") and list(data["old"]) == ["20m"]  # the 20m's own-base frontier; not the 10m's
    mine, old = data["sizes"]["20m"]["frontier"], data["old"]["20m"]
    assert mine and [p[0] for p in mine] == [p[0] for p in old] and all(o[1] == pytest.approx(q[1] + 10, abs=0.02) for q, o in zip(mine, old))
    assert data["sizes"]["10m"]["frontier"] == [] and data["sizes"]["10m"]["s0"] == 30.0  # two runs: no frontier point yet
    plain = str(tmp_path / "t5_b3.html")
    ladder_report.main(["b3", "--t5", "--runs", own, "--cache", str(tmp_path / "cache"), "--html", plain, "--no-sync"])
    page = open(plain).read()
    assert "<title>500-token RL B3</title>" in page and "Start-matched" not in page and "__" not in page.split("const D = ")[0] and curves.page_data(plain)["old"] == {}


def test_a_fit_that_fails_is_recorded_and_the_page_built(tmp_path, monkeypatch):
    """A form whose start lies outside its bounds (the free sigmoid's floor on a frontier under 1%), or that does not
    converge, is recorded as not ok; the other forms are fitted and the page is written."""
    root, run = tmp_path / "cache" / "chess_rlb_b2full" / "rls", "20m_5B_B2_b{}x4_n16_lr8e-05_lv".format
    for p in (2, 4, 8):
        rl_run(root, run(p), p, lambda n: 0.2 if n == 0 else 0.3 + 0.05 * math.log2(n / 4096) - 0.01 * math.log2(p / 4) ** 2, 2 ** 21)
    ledger = ladder_ledger(tmp_path / "runs_b2.json", [(f"chess-b2-20m-b{p}", run(p), "20m", p, False) for p in (2, 4, 8)])
    fit = ladder_report.curve_fit

    def no_convergence(f, lx, ys, p0, **kw):  # the unbounded log-linear form runs out of evaluations
        if len(p0) == 2 and kw["bounds"][0][0] == -float("inf") and f(1.0, 2.0, 3.0) == 5.0:
            raise RuntimeError("Optimal parameters not found: Number of calls to function has reached maxfev = 100000.")
        return fit(f, lx, ys, p0=p0, **kw)

    monkeypatch.setattr(ladder_report, "curve_fit", no_convergence)
    out = str(tmp_path / "b2.html")
    ladder_report.main(["b2", "--runs", ledger, "--cache", str(tmp_path / "cache"), "--html", out, "--no-sync"])
    twenty = curves.page_data(out)["sizes"]["20m"]
    assert max(p[1] for p in twenty["frontier"]) < 1 and twenty["s0"] == pytest.approx(0.2)
    fits = twenty["fits"]
    assert fits["0:sig_free"] == {"cut": 2 ** 21, "ok": False, "error": "ValueError"} and fits["0:loglin"] == {"cut": 2 ** 21, "ok": False, "error": "RuntimeError"}
    assert all(fits[f"0:{form}"]["ok"] for form in ("pow", "pow_floor", "sig_s0", "logit")) and len(fits) == 18


DISTILLED = [[0, 0.5], [125, 0.6], [250, 0.7]]  # a distillation run's validations; fake_run counts 10 TFLOPs per step
SMOOTHED = {"curve": [[0, 0.0, 55.0], [125, 1250.0, 60.0], [250, 2500.0, 65.0]], "done": True, "s250": 65.0}


def test_b1_distillation_page(tmp_path):
    cache = tmp_path / "cache"
    rls, opd = cache / "chess_rlb_b1full" / "rls", cache / "chess_rlb_b1full" / "opd"
    rl_run(rls, "50m_5B_noinj_b4x4_n16_lr8e-05_lv", 4, loglin(64), 2 ** 16)
    rl_run(rls, "50m_5B_noinj_b256x4_n16_lr8e-05_lv", 256, lambda n: 95.0, 2 ** 15)  # steps 1 and 2: under 16 updates
    rl_run(rls, "20m_5B_noinj_b4x4_n16_lr8e-05_wu10", 4, loglin(64), 2 ** 16)
    rl_run(rls, "20m_5B_noinj_b4x4_n16_lr4e-05_wu10", 4, lambda n: 99.0, 2 ** 16)  # the grid's other rates do not count
    rl_run(rls, "100m_5B_noinj_b2x4_n16_lr8e-05_lv", 2, loglin(32), 2 ** 14)
    run, rollouts, tflops, score = opd_plan.TEACHERS["50m"][0]
    assert ("50m", run, rollouts) in opd_plan.EXT and (rollouts, "b4x4") == (12288, run.split("_")[3])
    ext = opd_plan.opd_name("50m", run, rollouts, "20m", 128)
    names = {"ext": ext, "continued": ext.replace("_mb128", "_mb32"), "base": "opd_50m5B_base_to_20m5B_mb32",
             "big": "opd_200m5B_b8x4_lr5.66e-05_r00065536_to_100m5B_mb128", "unlisted": "opd_100m5B_b2x4_lr8e-05_r00008192_to_50m5B_mb32"}
    for n in names.values():
        fake_run(opd, n, DISTILLED, complete="max_steps")
    fake_run(opd, "opd_b2_50m5B_base_to_20m5B_mb32", DISTILLED)  # a band's name
    os.makedirs(opd / "opd_50m5B_base_to_20m5B_mb128")  # not validated yet
    out = str(tmp_path / "opd.html")
    opd_report.main(["b1", "--teachers", write_json(tmp_path / "teachers_200m.json", [["200m_5B_noinj_b8x4_n16_lr5.66e-05_lv", 65536, 1234.5, 88.8]]),
                     "--continued", write_json(tmp_path / "c500.json", {"continue": [names["continued"]], "fresh": []}),
                     "--cache", str(cache), "--html", out, "--no-sync"])
    data = curves.page_data(out)
    assert "<title>Chess RL vs distillation</title>" in open(out).read()
    runs = {r["name"]: r for r in data["runs"]}
    assert set(runs) == set(names.values())
    assert runs[ext] == {"name": ext, "teacher": "50m", "student": "20m", "mb": 128, "lr": opd_plan.OPD_LR["20m"], "tB": 64, "tlr": 8e-05,
                         "tr": rollouts, "ttf": tflops, "tscore": score, **SMOOTHED, "target": opd_plan.EXT_STEPS}
    assert runs[names["continued"]]["target"] == 500 and runs[names["base"]]["target"] == 250
    base = runs[names["base"]]  # the 50m base as teacher: opd_plan's BASE row
    assert (base["tB"], base["tlr"], base["tr"], base["ttf"], base["tscore"]) == (0, 0, 0, *opd_plan.EARLY_TEACHERS["50m"][0][2:])
    big = runs[names["big"]]  # a 200m teacher: --teachers
    assert (big["teacher"], big["student"], big["lr"], big["tB"], big["tlr"], big["tr"], big["ttf"], big["tscore"]) == (
        "200m", "100m", opd_plan.OPD_LR["100m"], 128, 5.66e-05, 65536, 1234.5, 88.8)
    # a checkpoint the tables do not list: its TFLOPs and smoothed score from the RL run (step 8192 / 128)
    assert (runs[names["unlisted"]]["ttf"], runs[names["unlisted"]]["tscore"]) == (3.0 * 8192, round(line(8192) - 1, 1))
    assert data["planned"] == sum(len(opd_plan.TEACHERS[t] + opd_plan.EARLY_TEACHERS[t]) * n * 2 for t, n in (("50m", 1), ("100m", 2))) + 1 * 3 * 2
    rl = data["rl"]
    assert {(p[2], p[3]) for p in rl["20m"]} == {(64, 8e-05)} and {(p[2], p[3]) for p in rl["50m"]} == {(64, 8e-05)}
    assert rl["50m"][0] == [3.0 * 4096, pytest.approx((30 + line(4096) + line(8192)) / 3, abs=0.01), 64, 8e-05]
    assert rl["50m_from"] == 3.0 * 2 ** 14 and (rl["200m"], rl["200m_grid"], rl["200m_from"]) == ([], [], 0)


def test_band_distillation_page(tmp_path):
    cache, teacher = tmp_path / "cache", "50m_5B_B3_b4x4_n16_lr8e-05_lv"
    rls, opd = cache / "chess_rlb_b3full" / "rls", cache / "chess_rlb_b3full" / "opd"
    rl_run(rls, teacher, 4, loglin(64), 2 ** 16)
    picked, later, base = [f"opd_b3_50m5B_b4x4_lr8e-05_r{r:08d}_to_20m5B_mb32" for r in (16384, 32768)] + ["opd_b3_50m5B_base_to_20m5B_mb128"]
    fake_run(opd, picked, DISTILLED, complete="max_steps")
    fake_run(opd, later, DISTILLED[:2])
    fake_run(opd, base, DISTILLED[:1])
    fake_run(opd, "opd_50m5B_base_to_20m5B_mb32", DISTILLED)  # B1's name
    out = str(tmp_path / "opd_b3.html")
    picks = {"50m": [["BASE", 0, 0.0, 61.5, True], [teacher, 16384, 777.0, 70.5, False]]}
    opd_report.main(["b3", "--teachers", write_json(tmp_path / "teachers.json", picks), "--cache", str(cache), "--html", out, "--no-sync"])
    data, html = curves.page_data(out), open(out).read()
    assert "<title>Chess RL vs distillation B3</title>" in html and "rating 1600–2000; chess_rlb_b3full" in html
    assert [r["name"] for r in data["runs"]] == [picked, later, base] and data["planned"] == 2 * 1 * 2
    first, second, third = data["runs"]
    assert first == {"name": picked, "teacher": "50m", "student": "20m", "mb": 32, "lr": opd_plan.OPD_LR["20m"], "tB": 64, "tlr": 8e-05,
                     "tr": 16384, "ttf": 777.0, "tscore": 70.5, **SMOOTHED, "target": 500}
    # a checkpoint the picker's table no longer lists: read from the RL run (step 32768 / 256)
    assert (second["ttf"], second["tscore"], second["done"], second["s250"]) == (3.0 * 32768, round(line(32768), 1), False, None)
    assert (third["tr"], third["ttf"], third["tscore"], third["curve"]) == (0, 0.0, 61.5, [[0, 0.0, 50.0]])
    assert [p[0] for p in data["rl"]["50m"]] == [3.0 * 2 ** e for e in range(12, 17)] and data["rl"]["20m"] == []


def test_rounded_law_distillation_page(tmp_path):
    """opd_report --rnd: the teachers picked from the ladder's ledger and records, a pair shown by its latest stage, the
    rnd page's text and its batch sizes (128 prompts a step, and the cheap teachers' smaller batch as a run of its own)."""
    cache = tmp_path / "cache"
    rls, opd = cache / "chess_rlm_b1" / "rls", cache / "chess_rlm_b1" / "opd"
    rows = []
    for size in ("20m", "50m"):
        name = P.rnd_name(size, "b1", 4, 8e-5)
        rl_run(rls, name, 4, loglin(64), 2 ** 16)
        rows.append({"run": name, "size": size, "B": 64, "lr": 8e-5, "budget": 2 ** 16, "share": 0.5})
    ledger = write_json(tmp_path / "rnd_ladder.json", {"code": "0123abcd", "bands": ["b1"], "pods": [
        {"tag": "chess-rnd-b1-p0", "band": "b1", "gpus": 4, "rows": rows, "launched": "2026-12-14 06:32 UTC"}]})
    base, ckpt = "opd_rndb1_50m_base_to_20m_rkl4x", "opd_rndb1_50m_b4x4_lr8e-05_r00008192_to_20m_rkl4x"
    fake_run(opd, f"{base}_s500", [[0, 0.3], [250, 0.4], [500, 0.5]], complete="max_steps")
    fake_run(opd, f"{base}_s1000", [[0, 0.3], [250, 0.4], [500, 0.5], [750, 0.55]])  # the continuation, still running
    fake_run(opd, f"{ckpt}_s500", [[0, 0.3], [250, 0.45]])
    small = "opd_rndb1_50m_base_to_20m_rkl2x_mb32_s500"
    fake_run(opd, small, [[0, 0.3], [250, 0.35]])  # the base teacher at 32 prompts a step: its own run, at half the rate
    fake_run(opd, f"{base}_mb8_s500", [[0, 0.3], [250, 0.2]])  # the first run at 8 prompts, at the 4x rate: not shown
    fake_run(opd, "opd_rndb1_50m_base_to_20m_rkl0.25x_mb8_s500", [[0, 0.3], [250, 0.32]])  # nor the one at 0.25x: the 20m is at 32 now
    fake_run(opd, "opd_b3_50m5B_base_to_20m5B_mb32", [[0, 0.3]])  # another experiment's run in the same dir: not this page's
    out = str(tmp_path / "rnd_opd_b1.html")
    opd_report.main(["b1", "--rnd", "--ladder", ledger, "--cache", str(cache), "--html", out, "--no-sync"])
    data, html = curves.page_data(out), open(out).read()
    assert "<title>Rounded-law RL vs distillation B1</title>" in html and "chess_rlm_b1" in html and "%% " not in html and "__BAND" not in html
    assert "reverse KL" in html and "PG-k1" not in html and '$("mbSeg").hidden = MBS.length < 2' in html and "mb 32 + 128" not in html
    runs = {r["name"]: r for r in data["runs"]}
    assert set(runs) == {f"{base}_s1000", f"{ckpt}_s500", small}
    assert (runs[small]["mb"], runs[small]["target"], runs[small]["lr"]) == (32, 500, 2 * opd_plan.OPD_LR["20m"])
    one = runs[f"{base}_s1000"]
    assert (one["teacher"], one["student"], one["mb"], one["lr"], one["target"], one["done"], one["tr"], one["ttf"]) == (
        "50m", "20m", 128, 4 * opd_plan.OPD_LR["20m"], 1000, False, 0, 0.0) and one["curve"][-1][0] == 750
    two = runs[f"{ckpt}_s500"]  # the teacher's point: the pick at 8,192 rollouts of the 50m's run
    assert (two["tB"], two["tlr"], two["tr"], two["ttf"]) == (64, 8e-05, 8192, 3.0 * 8192)
    table = T.picks([rows[1]["run"]], rls, P.RND_FIRST["50m"], P.RND_LOW)
    # planned: a run per final pick and batch (the base at 128 and 32; this run's checkpoints, at 64 rollouts an update, at 128)
    assert data["planned"] == sum(p[-1] for p in table) + 1 and data["rl"]["20m"] and data["rl"]["100m"] == []


def test_500_token_distillation_page(tmp_path):
    """opd_report --t5: the 500-token ladder's comparison from runs/chess_rl5_<band>: the 10m to the 100m, the 20m
    teaching the 10m (at the 20m's distillation rate), the pairs opd_t5<band>_..., a pair shown by its latest stage, the
    smaller batch from the base and from the 20m's two smallest RL batches, the page's own text."""
    cache = tmp_path / "cache"
    rls, opd = cache / "chess_rl5_b2" / "rls", cache / "chess_rl5_b2" / "opd"
    rows = []
    for size, b in (("10m", 64), ("20m", 32)):
        name = P.t5_name(size, "b2", b, 8e-5)
        rl_run(rls, name, b // 16, loglin(64), 2 ** 16)
        rows.append({"run": name, "size": size, "B": b, "lr": 8e-5, "budget": 2 ** 16, "share": 1.0})
    ledger = write_json(tmp_path / "t5_ladder.json", {"code": "0123abcd", "bands": ["b2"], "pods": [
        {"tag": "chess-t5-b2-p0", "band": "b2", "gpus": 4, "rows": rows, "launched": "2026-12-21 02:20 UTC"}]})
    base, ckpt = "opd_t5b2_20m_base_to_10m_rkl4x", "opd_t5b2_20m_b2x4_lr8e-05_r00008192_to_10m_rkl4x"
    fake_run(opd, f"{base}_s500", [[0, 0.3], [250, 0.4], [500, 0.5]], complete="max_steps")
    fake_run(opd, f"{base}_s1000", [[0, 0.3], [250, 0.4], [500, 0.5], [750, 0.55]])  # the continuation, still running
    fake_run(opd, f"{ckpt}_s500", [[0, 0.3], [250, 0.45]])
    small = "opd_t5b2_20m_base_to_10m_rkl2x_mb32_s500"
    fake_run(opd, small, [[0, 0.3], [250, 0.35]])  # the base teacher at 32 prompts a step: its own run, at half the rate
    fake_run(opd, "opd_rndb2_50m_base_to_20m_rkl4x_s500", [[0, 0.3]])  # another ladder's run in the same dir: not this page's
    out = str(tmp_path / "t5_opd_b2.html")
    opd_report.main(["b2", "--t5", "--ladder", ledger, "--cache", str(cache), "--html", out, "--no-sync"])
    data, html = curves.page_data(out), open(out).read()
    assert "<title>500-token RL vs distillation B2</title>" in html and "chess_rl5_b2" in html and "%% " not in html and "__" not in html.split("const D = ")[0]
    assert "· 500-token models</h1>" in html and "chess_rlm" not in html and "ounded-law" not in html and "200M" not in html and "as the 5B page" not in html
    assert '{k:"10m",n:"10M",c:"--z10"}' in html and '{t:"20m",s:"10m",n:"20M → 10M",dash:"o"}' in html and 'STUDENT_SIZES = ["10m", "20m", "50m"]' in html
    assert "reverse KL" in html and "(16 or 32)" in html and "best of 20 settings" in html and '$("mbSeg").hidden = MBS.length < 2' in html
    runs = {r["name"]: r for r in data["runs"]}
    assert set(runs) == {f"{base}_s1000", f"{ckpt}_s500", small}
    assert (runs[small]["mb"], runs[small]["target"], runs[small]["lr"]) == (32, 500, 2 * opd_plan.OPD_LR["20m"])
    one = runs[f"{base}_s1000"]  # the 10m at the 20m's rate
    assert (one["teacher"], one["student"], one["mb"], one["lr"], one["target"], one["done"], one["tr"], one["ttf"]) == (
        "20m", "10m", 128, 4 * opd_plan.OPD_LR["20m"], 1000, False, 0, 0.0) and one["curve"][-1][0] == 750
    two = runs[f"{ckpt}_s500"]  # the teacher's point: the pick at 8,192 rollouts (its first checkpoint) of the 20m's run
    assert (two["tB"], two["tlr"], two["tr"], two["ttf"]) == (32, 8e-05, 8192, 3.0 * 8192)
    table = T.picks([rows[1]["run"]], rls, P.T5_FIRST["20m"], P.RND_LOW)
    # planned: two runs (128 and 32 prompts) per final pick: the base, and this run's checkpoints (32 rollouts an update)
    assert data["planned"] == 2 * sum(p[-1] for p in table) > 2
    assert [k for k in data["rl"] if "_" not in k] == ["10m", "20m", "50m", "100m"] and data["rl"]["10m"] and data["rl"]["20m"] and data["rl"]["100m"] == []
    # inside the student's own RL compute: each ladder run spent 3 TFLOPs a rollout to 2^16; the 10m's best distilled
    # validation is the continuation's last (smoothed over its last two), from a teacher before RL: the distillation's
    # compute alone (fake_run: 10 TFLOPs a step)
    assert data["margins"] == [1.0, 1.1, 1.2] and list(data["within"]) == ["10m", "20m", "50m"]
    assert data["within"]["10m"] == {"cap": 3.0 * 2 ** 16, "rl": data["rl"]["10m"][-1][1], "best": [[m, 7500.0, 52.5, f"{base}_s1000", 750] for m in (1.0, 1.1, 1.2)]}
    assert data["within"]["20m"]["cap"] == 3.0 * 2 ** 16 and data["within"]["50m"] == {"cap": 0.0, "rl": None, "best": [None, None, None]}
    assert 'id="wTbl"' in html and "withinTable();" in html
    # the point at zero compute: each size's score before RL (rl_run: 30 at step 0), None for a size without runs; the
    # page's third accounting, the teacher's RL alone, draws it behind an axis break
    assert (data["rl"]["10m_base"], data["rl"]["20m_base"], data["rl"]["50m_base"], data["rl"]["100m_base"]) == (30.0, 30.0, None, None)
    assert '["teacher", "Teacher RL FLOPs only (distillation free)"]' in html and 'st.acc === "teacher"' in html and "ownAtTeacher(r)" in html


def test_500_token_start_matched_distillation_page(tmp_path):
    """opd_report --t5 --matched: the start-matched 500-token comparison: the ledger is t5_ladder.py --matched's, the
    teachers its 20m, 50m and 100m runs and start-matched bases, the pairs opd_t5m<band>_...; the 10m, a student only,
    is its 500-token ladder (frontier, score before RL and the most its RL spent are read from its runs in the mirror)."""
    cache = tmp_path / "cache"
    rls, opd = cache / "chess_rl5_b3" / "rls", cache / "chess_rl5_b3" / "opd"
    twenty = P.t5_name("20m", "b3", 32, 8e-5).replace("_t5_", "_t5m_")
    rl_run(rls, P.t5_name("10m", "b3", 64, 8e-5), 4, loglin(64), 2 ** 17)  # the 10m's 500-token run: no ledger row here
    rl_run(rls, twenty, 2, loglin(64), 2 ** 16)
    rl_run(rls, P.t5_name("20m", "b3", 32, 8e-5), 2, lambda n: 99.0, 2 ** 16)  # the 20m from its own base: not this page's
    ledger = write_json(tmp_path / "t5m_ladder.json", {"code": "89abcdef", "bands": ["b3"], "matched": True, "pods": [
        {"tag": "chess-t5m-b3-p0", "band": "b3", "gpus": 4, "launched": "2026-12-21 21:03 UTC",
         "rows": [{"run": twenty, "size": "20m", "B": 32, "lr": 8e-5, "budget": 2 ** 16, "share": 1.0}]}]})
    base, ckpt = "opd_t5mb3_20m_base_to_10m_rkl4x_s500", "opd_t5mb3_20m_b2x4_lr8e-05_r00008192_to_10m_rkl4x_s500"
    fake_run(opd, base, [[0, 0.3], [250, 0.4], [500, 0.5]], complete="max_steps")
    fake_run(opd, ckpt, [[0, 0.3], [250, 0.45]])
    fake_run(opd, "opd_t5b3_20m_base_to_10m_rkl4x_s500", [[0, 0.3], [250, 0.9]])  # the 500-token comparison's run: not this page's
    out = str(tmp_path / "t5m_opd_b3.html")
    opd_report.main(["b3", "--t5", "--matched", "--ladder", ledger, "--cache", str(cache), "--html", out, "--no-sync"])
    data, html = curves.page_data(out), open(out).read()
    assert "<title>500-token start-matched RL vs distillation B3</title>" in html and "· start-matched 500-token models</h1>" in html
    assert "%% " not in html and "__" not in html.split("const D = ")[0] and "<b>Start-matched:</b> the 20M, 50M and 100M start RL from students of the 10M" in html
    assert "students start from the same start-matched bases (the 10M from its fine-tuned base)" in html
    runs = {r["name"]: r for r in data["runs"]}
    assert set(runs) == {base, ckpt} and (runs[ckpt]["tB"], runs[ckpt]["tr"], runs[ckpt]["ttf"]) == (32, 8192, 3.0 * 8192) and runs[base]["ttf"] == 0.0
    rl = data["rl"]
    assert rl["10m"][-1][0] == 3.0 * 2 ** 17 and rl["20m"][-1][0] == 3.0 * 2 ** 16 and max(p[1] for p in rl["20m"]) < 90  # the 20m: its start-matched run's
    assert (rl["10m_base"], rl["20m_base"], rl["50m_base"]) == (30.0, 30.0, None)
    assert data["within"]["10m"]["cap"] == 3.0 * 2 ** 17 and data["within"]["10m"]["best"][0][3] == base and data["within"]["20m"]["cap"] == 3.0 * 2 ** 16
    plain = str(tmp_path / "t5_opd_b3.html")  # the same mirror through the 500-token page: its own pairs and frontiers
    own = write_json(tmp_path / "t5_ladder.json", {"code": "0123abcd", "bands": ["b3"], "pods": [
        {"tag": "chess-t5-b3-p0", "band": "b3", "gpus": 4, "launched": "2026-12-21 02:28 UTC",
         "rows": [{"run": P.t5_name("20m", "b3", 32, 8e-5), "size": "20m", "B": 32, "lr": 8e-5, "budget": 2 ** 16, "share": 1.0}]}]})
    opd_report.main(["b3", "--t5", "--ladder", own, "--cache", str(cache), "--html", plain, "--no-sync"])
    page = curves.page_data(plain)
    assert [r["name"] for r in page["runs"]] == ["opd_t5b3_20m_base_to_10m_rkl4x_s500"] and max(p[1] for p in page["rl"]["20m"]) > 90
    assert "Start-matched" not in open(plain).read() and "students start from their own fine-tuned bases" in open(plain).read()


def test_distillation_within_the_rl_compute():
    """opd_report.within: per student the best distilled validation whose total (the teacher's RL TFLOPs + the
    distillation's so far) is at most each margin of the most its RL runs spent: a run counts up to where it is still
    inside, step 0 (before any distillation) never, of equal scores the cheapest; None when nothing is inside."""
    runs = [{"name": "a", "student": "10m", "ttf": 0.0, "curve": [[0, 0.0, 99.0], [250, 50.0, 40.0], [500, 100.0, 50.0]]},
            {"name": "b", "student": "10m", "ttf": 900.0, "curve": [[0, 0.0, 30.0], [250, 50.0, 50.0], [500, 150.0, 60.0], [750, 250.0, 70.0], [1000, 350.0, 80.0]]},
            {"name": "c", "student": "20m", "ttf": 5000.0, "curve": [[250, 10.0, 80.0]]}]
    rl = {"10m": [[10.0, 20.0, 64, 8e-5], [900.0, 55.0, 64, 8e-5]], "20m": [[5.0, 70.0, 32, 8e-5]], "50m": []}
    w = opd_report.within({"10m": 1000.0, "20m": 1000.0, "50m": 0.0}, rl, runs, ["10m", "20m", "50m"])
    assert w["10m"] == {"cap": 1000.0, "rl": 55.0, "best": [[1.0, 100.0, 50.0, "a", 500], [1.1, 1050.0, 60.0, "b", 500], [1.2, 1150.0, 70.0, "b", 750]]}
    assert w["20m"] == {"cap": 1000.0, "rl": 70.0, "best": [None, None, None]} and w["50m"] == {"cap": 0.0, "rl": None, "best": [None, None, None]}


def test_rounded_law_distillation_page_with_reruns(tmp_path):
    """opd_report --rnd --rerun: each rerun in its first run's place. The RL frontier and the teachers are the ladder's
    with reruns; a redo's pair (the reruns' word in its name) has its cell's run now as its teacher, the rerun or a first
    run; an earlier pair from a first run that was run again is left out, the other earlier pairs stay. Without --rerun
    the page is the first runs' and the redo's pairs are not on it."""
    cache = tmp_path / "cache"
    rls, opd = cache / "chess_rlm_b2" / "rls", cache / "chess_rlm_b2" / "opd"
    name = lambda size, p, kind="rnd": P.rnd_name(size, "b2", p, 8e-5).replace("_rnd_", f"_{kind}_")
    row = lambda run, size, p, **kw: {"run": run, "size": size, "B": 16 * p, "lr": 8e-5, "budget": 2 ** 16, "share": 0.5, **kw}
    for size, p in (("20m", 4), ("50m", 4), ("50m", 8)):
        rl_run(rls, name(size, p), p, loglin(16 * p), 2 ** 16)
    up = lambda n: loglin(64)(n) + (5 if n else 0)  # the rerun of the 50m at 64 rollouts an update: 5 points above its first run
    rl_run(rls, name("50m", 4, "rndkp"), 4, up, 2 ** 16)
    ledger = write_json(tmp_path / "rnd_ladder.json", {"code": "0123abcd", "bands": ["b2"], "pods": [
        {"tag": "chess-rnd-b2-p0", "band": "b2", "gpus": 4, "launched": "2026-12-14 06:32 UTC",
         "rows": [row(name("20m", 4), "20m", 4), row(name("50m", 4), "50m", 4), row(name("50m", 8), "50m", 8)]}]})
    kp = write_json(tmp_path / "kp.json", {"code": "4fec05cd", "bands": ["b2"], "solo": True, "rerun": [name("50m", 4)], "tag": "chess-rndkp", "pods": [
        {"tag": "chess-rndkp-b2-p0", "band": "b2", "gpus": 2, "launched": "2026-12-16 18:18 UTC", "rows": [row(name("50m", 4, "rndkp"), "50m", 4, of=name("50m", 4))]}]})
    base, old4, old8 = "opd_rndb2_50m_base_to_20m_rkl4x_s500", "opd_rndb2_50m_b4x4_lr8e-05_r00008192_to_20m_rkl4x_s500", "opd_rndb2_50m_b8x4_lr8e-05_r00016384_to_20m_rkl4x_s500"
    new4, new8 = "opd_rndkpb2_50m_b4x4_lr8e-05_r00008192_to_20m_rkl4x_s500", "opd_rndkpb2_50m_b8x4_lr8e-05_r00032768_to_20m_rkl4x_s500"
    for run in (base, old4, old8, new4, new8):
        fake_run(opd, run, [[0, 0.3], [250, 0.4], [500, 0.5]], complete="max_steps")
    out, plain = str(tmp_path / "with.html"), str(tmp_path / "plain.html")
    opd_report.main(["b2", "--rnd", "--ladder", ledger, "--rerun", kp, "--cache", str(cache), "--html", out, "--no-sync"])
    opd_report.main(["b2", "--rnd", "--ladder", ledger, "--cache", str(cache), "--html", plain, "--no-sync"])
    data, html, first, first_html = curves.page_data(out), open(out).read(), curves.page_data(plain), open(plain).read()
    runs = {r["name"]: r for r in data["runs"]}
    assert set(runs) == {base, old8, new4, new8} and {r["name"] for r in first["runs"]} == {base, old4, old8}
    assert [runs[n]["again"] for n in (base, old8, new4, new8)] == [False, False, True, True] and all("again" not in r for r in first["runs"]) and all("cell" not in r for r in first["runs"] + data["runs"])
    sm = lambda score, r: round((score(r // 2) + score(r) + score(2 * r)) / 3, 1)  # smoothed over three validations a doubling apart
    assert (runs[new4]["tB"], runs[new4]["tr"], runs[new4]["ttf"], runs[new4]["tscore"]) == (64, 8192, 3.0 * 8192, sm(up, 8192))  # the rerun's checkpoint
    assert (runs[new8]["tB"], runs[new8]["tr"], runs[new8]["ttf"], runs[new8]["tscore"]) == (128, 32768, 3.0 * 32768, sm(loglin(128), 32768))  # a first run's
    assert (runs[old8]["ttf"], runs[old8]["tscore"]) == (3.0 * 16384, sm(loglin(128), 16384))
    old = {r["name"]: r for r in first["runs"]}[old4]
    assert (old["ttf"], old["tscore"]) == (3.0 * 8192, sm(loglin(64), 8192))  # on the first runs' page: the first run's point
    assert data["rl"]["50m"][-1][1] == pytest.approx(first["rl"]["50m"][-1][1] + 5, abs=0.02) and data["rl"]["20m"] == first["rl"]["20m"]
    assert "<b>Reruns.</b>" in html and "Reruns" not in first_html and all("__" not in h.split("<script>")[0] for h in (html, first_html))
    assert data["planned"] > 0 and first["planned"] > 0


def test_rounded_law_pages_with_reruns(tmp_path, monkeypatch):
    """ladder_report --rnd --rerun: a rerun (a row with "of" in the ledgers of drivers/rnd_ladder.py --rerun) takes its first
    run's place: one run per cell, the frontier from the rerun's curve, the run marked on the page and its name synced; a
    rerun whose first run the ledger does not have is left out; without --rerun the page is the first runs'. With
    --matched the reruns of both ladders take their places (the own-base frontier is the rerun's too)."""
    cache = tmp_path / "cache"
    rls = cache / "chess_rlm_b3" / "rls"
    name = lambda size, p, kind="rnd": P.rnd_name(size, "b3", p, 8e-5).replace("_rnd_", f"_{kind}_")
    row = lambda run, size, p, **kw: {"run": run, "size": size, "B": 16 * p, "lr": 8e-5, "budget": 2 ** 16, "share": 1.0, **kw}
    own_rows, fkl_rows = [], []
    for p in (2, 4, 8):
        for size in ("20m", "50m"):
            rl_run(rls, name(size, p), p, loglin(16 * p), 2 ** 16)
            own_rows.append(row(name(size, p), size, p))
        rl_run(rls, name("50m", p, "rndfkl"), p, loglin(16 * p), 2 ** 16)
        fkl_rows.append(row(name("50m", p, "rndfkl"), "50m", p))
    up = lambda n: loglin(64)(n) + (5 if n else 0)  # the reruns: 5 points above their first runs after step 0
    rl_run(rls, name("50m", 4, "rndkp"), 4, up, 2 ** 16)
    rl_run(rls, name("50m", 4, "rndfklkp"), 4, up, 2 ** 15, complete=None)  # still training
    own = write_json(tmp_path / "own.json", {"code": "0123abcd", "bands": ["b3"], "solo": True, "pods": [
        {"tag": "chess-rnd-b3-p0", "band": "b3", "gpus": 4, "rows": own_rows, "launched": "2026-12-15 07:15 UTC"}]})
    matched = write_json(tmp_path / "matched.json", {"code": "0123abcd", "bands": ["b3"], "solo": True, "matched": True, "pods": [
        {"tag": "chess-rndfkl-b3-p0", "band": "b3", "gpus": 4, "rows": fkl_rows, "launched": "2026-12-15 20:00 UTC"}]})
    kp = write_json(tmp_path / "kp.json", {"code": "4fec05cd", "bands": ["b3"], "solo": True, "rerun": [name("50m", 4)], "tag": "chess-rndkp", "pods": [
        {"tag": "chess-rndkp-b3-p0", "band": "b3", "gpus": 2, "launched": "2026-12-16 18:18 UTC", "rows": [
            row(name("50m", 4, "rndkp"), "50m", 4, of=name("50m", 4)), row(name("100m", 4, "rndkp"), "100m", 4, of=name("100m", 4))]}]})
    fklkp = write_json(tmp_path / "fklkp.json", {"code": "4fec05cd", "bands": ["b3"], "solo": True, "matched": True, "tag": "chess-rndfklkp", "pods": [
        {"tag": "chess-rndfklkp-b3-p0", "band": "b3", "gpus": 2, "launched": "2026-12-16 18:18 UTC",
         "rows": [row(name("50m", 4, "rndfklkp"), "50m", 4, of=name("50m", 4, "rndfkl"))]}]})
    led = ladder_report.with_reruns(json.load(open(own)), [json.load(open(kp)), json.load(open(fklkp))])
    assert [(pod["tag"], [r["run"] for r in pod["rows"]]) for pod in led["pods"]] == [
        ("chess-rnd-b3-p0", [r["run"] for r in own_rows if r["run"] != name("50m", 4)]), ("chess-rndkp-b3-p0", [name("50m", 4, "rndkp")])]
    synced = []
    monkeypatch.setattr(curves.subprocess, "run", lambda cmd, **kw: synced.append(cmd) or types.SimpleNamespace(returncode=0))
    out = str(tmp_path / "rnd_b3.html")
    ladder_report.main(["b3", "--rnd", "--runs", own, "--rerun", kp, fklkp, "--cache", str(cache), "--html", out])
    assert [c for c in synced[0] if c.endswith("/best.json")] == ["*_rnd_B3_*/best.json", "*_rndkp_B3_*/best.json"]
    data, html = curves.page_data(out), open(out).read()
    runs = {(r["size"], r["B"]): r for r in data["runs"]}
    assert len(runs) == len(data["runs"]) == 6 and "__" not in html.split("<script>")[0]
    assert (runs["50m", 64]["run"], runs["50m", 64]["of"], runs["50m", 64]["tag"], runs["50m", 64]["state"]) == (
        name("50m", 4, "rndkp"), name("50m", 4), "chess-rndkp-b3-p0", "done")
    assert all("of" not in r for k, r in runs.items() if k != ("50m", 64)) and data["launched"] == "2026-12-15 07:15Z"
    assert "<b>Reruns.</b>" in html and "R: a rerun with the sampler fix (see Setup).</p>" in html
    front = lambda d, size: {p[0]: p[1:] for p in d["sizes"][size]["frontier"]}
    assert front(data, "50m")[2 ** 15] == [pytest.approx(line(2 ** 15) + 5, abs=0.011), 64, 8e-05]
    assert front(data, "20m")[2 ** 15] == [pytest.approx(line(2 ** 15), abs=0.011), 64, 8e-05]
    # without --rerun: the first runs, the page's words and the synced names as before
    plain = str(tmp_path / "plain.html")
    ladder_report.main(["b3", "--rnd", "--runs", own, "--cache", str(cache), "--html", plain])
    data, html = curves.page_data(plain), open(plain).read()
    assert [c for c in synced[1] if c.endswith("/best.json")] == ["*_rnd_B3_*/best.json"]
    assert all("of" not in r for r in data["runs"]) and "Reruns" not in html and "R: a rerun" not in html and "__" not in html.split("<script>")[0]
    assert front(data, "50m")[2 ** 15] == [pytest.approx(line(2 ** 15), abs=0.011), 64, 8e-05]
    # --matched: the start-matched rerun in its first run's place (still training), the own-base frontier the own-base rerun's
    both = str(tmp_path / "rndfkl_b3.html")
    ladder_report.main(["b3", "--rnd", "--runs", own, "--matched", matched, "--rerun", kp, fklkp, "--cache", str(cache), "--html", both])
    assert [c for c in synced[2] if c.endswith("/best.json")] == [f"*_{w}_B3_*/best.json" for w in ("rndfkl", "rndfklkp", "rnd", "rndkp")]
    data, html = curves.page_data(both), open(both).read()
    runs = {(r["size"], r["B"]): r for r in data["runs"]}
    assert len(runs) == len(data["runs"]) == 6 and (runs["50m", 64]["run"], runs["50m", 64]["of"], runs["50m", 64]["state"]) == (
        name("50m", 4, "rndfklkp"), name("50m", 4, "rndfkl"), "queued")
    assert runs["50m", 64]["curve"][-1][0] == 2 ** 15 and "<b>Reruns.</b>" in html and "<title>Start-matched RL B3</title>" in html
    assert dict(map(tuple, data["old"]["50m"]))[2 ** 15] == pytest.approx(line(2 ** 15) + 5, abs=0.011)


def test_rounded_law_start_matched_pages(tmp_path):
    """ladder_report --rnd --matched and opd_report --rnd --matched: the 20m's rounded-law runs with the bigger sizes'
    start-matched ones (<size>_rndfkl_<BAND>_...), each size's own-base frontier dashed; the distillations opd_rndfkl<band>_..."""
    cache = tmp_path / "cache"
    rls, opd = cache / "chess_rlm_b3" / "rls", cache / "chess_rlm_b3" / "opd"
    fkl = lambda size, p: P.rnd_name(size, "b3", p, 8e-5).replace("_rnd_", "_rndfkl_")
    row = lambda name, size, p: {"run": name, "size": size, "B": 16 * p, "lr": 8e-5, "budget": 2 ** 16, "share": 1.0}
    own_rows, fkl_rows = [], []
    for p in (2, 4, 8):
        for size in ("20m", "50m"):
            rl_run(rls, P.rnd_name(size, "b3", p, 8e-5), p, loglin(16 * p), 2 ** 16)
            own_rows.append(row(P.rnd_name(size, "b3", p, 8e-5), size, p))
        rl_run(rls, fkl("50m", p), p, loglin(16 * p), 2 ** 16)
        fkl_rows.append(row(fkl("50m", p), "50m", p))
    own = write_json(tmp_path / "own.json", {"code": "0123abcd", "bands": ["b3"], "solo": True, "pods": [
        {"tag": "chess-rnd-b3-p0", "band": "b3", "gpus": 4, "rows": own_rows, "launched": "2026-12-15 07:15 UTC"}]})
    ledger = write_json(tmp_path / "matched.json", {"code": "0123abcd", "bands": ["b3"], "solo": True, "matched": True, "pods": [
        {"tag": "chess-rndfkl-b3-p0", "band": "b3", "gpus": 4, "rows": fkl_rows, "launched": "2026-12-15 20:00 UTC"},
        {"tag": "chess-rndfkl-b3-p1", "band": "b3", "gpus": 4, "rows": [row(fkl("100m", 2), "100m", 2)], "launched": None}]})
    out = str(tmp_path / "rndfkl_b3.html")
    ladder_report.main(["b3", "--rnd", "--runs", own, "--matched", ledger, "--cache", str(cache), "--html", out, "--no-sync"])
    data, html = curves.page_data(out), open(out).read()
    assert "<title>Start-matched RL B3</title>" in html and "start-matched rounded-law models</h1>" in html and "__" not in html.split("<script>")[0]
    assert "Show own bases" in html and "fklrnd20m_&lt;size&gt;" in html and "Dashed: the same size from its own fine-tuned base" in html
    assert [(r["tag"], r["size"], r["run"].split("_")[1], r["state"]) for r in data["runs"]] == [
        *[("chess-rnd-b3-p0", "20m", "rnd", "done")] * 3, *[("chess-rndfkl-b3-p0", "50m", "rndfkl", "done")] * 3, ("chess-rndfkl-b3-p1", "100m", "rndfkl", "queued")]
    assert data["launched"] == "2026-12-15 20:00Z" and data["sizes"]["50m"]["frontier"] and data["sizes"]["20m"]["frontier"]
    assert set(data["old"]) == {"50m"} and data["old"]["50m"] == [p[:2] for p in data["sizes"]["50m"]["frontier"]]  # the same fake curves
    # the rounded-law page of the same band is not changed by the new names
    plain = str(tmp_path / "rnd_b3.html")
    ladder_report.main(["b3", "--rnd", "--runs", own, "--cache", str(cache), "--html", plain, "--no-sync"])
    html = open(plain).read()
    assert "<title>Rounded-law RL B3</title>" in html and "· rounded-law models</h1>" in html and '`<button class="tog" id="oldTog" hidden>Show B1</button>` +' in html
    assert "Start-matched" not in html and "Dashed:" not in html and "__" not in html.split("<script>")[0] and curves.page_data(plain)["old"] == {}
    # the distillations: the 50m's start-matched base and one of its checkpoints into the 20m
    base, ckpt = "opd_rndfklb3_50m_base_to_20m_rkl4x", "opd_rndfklb3_50m_b4x4_lr8e-05_r00008192_to_20m_rkl4x"
    fake_run(opd, f"{base}_s500", [[0, 0.3], [250, 0.4], [500, 0.5]], complete="max_steps")
    fake_run(opd, f"{ckpt}_s500", [[0, 0.3], [250, 0.45]])
    fake_run(opd, "opd_rndb3_50m_base_to_20m_rkl4x_s500", [[0, 0.3], [250, 0.4]])  # the rounded-law comparison's run: not this page's
    out = str(tmp_path / "rndfkl_opd_b3.html")
    opd_report.main(["b3", "--rnd", "--matched", "--ladder", ledger, "--cache", str(cache), "--html", out, "--no-sync"])
    data, html = curves.page_data(out), open(out).read()
    assert "<title>Start-matched RL vs distillation B3</title>" in html and "start-matched rounded-law models</h1>" in html
    assert "students start from the same start-matched bases" in html and "<b>Start-matched:</b>" in html and "__" not in html.split("<script>")[0]
    assert {r["name"] for r in data["runs"]} == {f"{base}_s500", f"{ckpt}_s500"} and data["rl"]["20m"] and data["rl"]["50m"] and data["rl"]["100m"] == []
    two = {r["name"]: r for r in data["runs"]}[f"{ckpt}_s500"]
    assert (two["teacher"], two["student"], two["tB"], two["tr"], two["ttf"]) == ("50m", "20m", 64, 8192, 3.0 * 8192)


def test_start_matched_page(tmp_path):
    cache = tmp_path / "cache"
    rls, opd = cache / "chess_rlb_b3full" / "rls", cache / "chess_rlb_b3full" / "opd"
    student, original = "50m_fkl_B3_b{}x4_n16_lr8e-05_lv".format, "50m_5B_B3_b32x4_n16_lr5.66e-05_lv"
    rl_run(rls, student(4), 4, loglin(64), 2 ** 16)
    rl_run(rls, student(8), 8, loglin(128), 2 ** 14, complete=None)
    rl_run(rls, "20m_5B_B3_b4x4_n16_lr8e-05_lv", 4, loglin(64), 2 ** 16)
    rl_run(rls, original, 32, loglin(512), 2 ** 16)
    pair = "opd_b3fkl_50m5B_b32x4_lr5.66e-05_r00655360_to_50mfkl_mb128"  # the original 50m's checkpoint into the 50m student
    dirs = ["opd_b3fkl_50mfkl_b4x4_lr8e-05_r00016384_to_20m5B_mb128", "opd_b3fkl_50mfkl_base_to_20m5B_mb32", pair, pair + "_rkl",
            pair + "_s2000", pair + "_rkl_cos", pair + "_off200"]  # the last two are on the ablation page only
    for d in dirs + ["opd_b3fkl_50mfkl_base_to_20mx_mb32"]:  # the last: not a wave's name (its student is no model), left out
        fake_run(opd, d, DISTILLED, complete="max_steps")
    out = str(tmp_path / "matched.html")
    matched_report.main([
        "--runs", write_json(tmp_path / "runs.json", {"runs": [{"size": "50m", "run": student(p)} for p in (4, 8, 16)]
                                                      + [{"size": "100m", "run": "100m_fkl_B3_b4x4_n16_lr8e-05_lv"}]}),
        "--teachers", write_json(tmp_path / "teachers.json", {"50m": [["BASE", 0, 0.0, 40.0, True], [student(4), 16384, 300.0, 55.0, True]]}),
        "--same-teachers", write_json(tmp_path / "same.json", {"50m": [["BASE", 0, 0.0, 62.0, True], [original, 655360, 9000.0, 75.0, False]],
                                                               "200m": [["BASE", 0, 0.0, 80.0, True]]}),
        "--cache", str(cache), "--html", out, "--no-sync"])
    data = curves.page_data(out)
    assert "<title>Chess B3 start-matched RL vs distillation</title>" in open(out).read()
    assert [r["name"] for r in data["runs"]] == dirs[:2] and [r["name"] for r in data["same"]] == [pair]
    assert [(r["name"], r["variant"], r["target"]) for r in data["abl"]] == [(pair + "_rkl", "rkl", 500), (pair + "_s2000", "s2000", 2000)]
    assert data["runs"][0] == {"name": dirs[0], "teacher": "50m", "orig": False, "variant": None, "student": "20m", "mb": 128,
                               "lr": opd_plan.OPD_LR["20m"], "tB": 64, "tlr": 8e-05, "tr": 16384, "ttf": 300.0, "tscore": 55.0,
                               **SMOOTHED, "target": 500}
    assert (data["runs"][1]["tr"], data["runs"][1]["ttf"], data["runs"][1]["tscore"]) == (0, 0.0, 40.0)  # the student before RL
    same = data["same"][0]
    assert (same["orig"], same["student"], same["lr"], same["tB"], same["tlr"], same["ttf"], same["tscore"]) == (
        True, "50m", opd_plan.OPD_LR["50m"], 512, 5.66e-05, 9000.0, 75.0)
    assert data["ladder"] == {"50m": [1, 2, 3], "100m": [0, 0, 1]}  # complete, validated, launched
    assert (data["planned"], data["samePlanned"]) == (2 * 1 * 2, 2 * 2)  # the 200m is not a same-size control
    rl, orig = data["rl"], data["orig"]
    assert set(rl) == {s + k for s in curves.SIZES for k in ("", "_grid", "_from", "_base")}
    assert set(orig) == {s + k for s in curves.SIZES[1:] for k in ("_grid", "_from")}
    assert {p[2] for p in rl["50m"]} <= {64, 128} and rl["50m"][-1][:2] == [3.0 * 2 ** 16, pytest.approx(line(2 ** 16) - 5 * math.log10(2), abs=0.01)]
    assert rl["20m"][-1] == rl["50m"][-1] and rl["20m_from"] == 3.0 * 2 ** 14 and rl["100m"] == []  # the 20m: its own 5B ladder
    assert orig["50m_grid"] and orig["50m_from"] == 3.0 * 2 ** 14 and (orig["100m_grid"], orig["100m_from"]) == ([], 0)


class FakeWandb:
    """W&B holding the runs `logged`: {run name: {key: [(step, value)]}}."""
    logged = {}

    def run(self, path):
        project, name = path.rsplit("/", 1)
        assert project == ablation_report.WANDB
        if name not in self.logged:
            raise wandb.errors.CommError("no such run")
        return types.SimpleNamespace(history=lambda keys, samples: pd.DataFrame(self.logged[name].get(keys[0], []), columns=["_step", keys[0]]))


def test_ablation_page(tmp_path, monkeypatch, capsys):
    opd = tmp_path / "cache" / "chess_rlb_b3full" / "opd"
    base = ablation_report.pair_name("50m", "BASE", 0)
    assert base == "opd_b3fkl_50m5B_base_to_50mfkl_mb128"
    assert ablation_report.pair_name("100m", *ablation_report.PAIRS["100m"][2]) == "opd_b3fkl_100m5B_b16x4_lr5.66e-05_r02097152_to_100mfkl_mb128"
    fake_run(opd, base, DISTILLED, complete="max_steps")
    fake_run(opd, base + "_rkl", DISTILLED[:2])
    monkeypatch.setattr(FakeWandb, "logged", {
        base: {"distill/k1": [(s, s / 100) for s in range(1, 21)]},
        base + "_off200": {"distill/fkl": [(s, 2.0) for s in range(1, 11)], "distill/rkl": [(s, 1.0) for s in range(11, 16)]},
        base + "_rkl": {}})  # started, nothing logged yet
    monkeypatch.setattr(wandb, "Api", FakeWandb)
    picks = {s: [[run, r, 0.0, 60.0 + i, True] for i, (run, r) in enumerate(ts)] for s, ts in ablation_report.PAIRS.items()}
    out = str(tmp_path / "ablation.html")
    ablation_report.main(["--same-teachers", write_json(tmp_path / "same.json", picks), "--cache", str(tmp_path / "cache"), "--html", out,
                          "--no-sync"])
    data = curves.page_data(out)
    assert "<title>Same-size distillation ablation</title>" in open(out).read() and data["block"] == 10
    assert [(p["size"], p["tr"], p["teacher"]) for p in data["pairs"]] == [
        (s, r, 60.0 + i) for s, ts in ablation_report.PAIRS.items() for i, (_, r) in enumerate(ts)]
    runs = data["pairs"][0]["runs"]
    assert list(runs) == ["orig", "s2000", "rkl", "off200", "off500", "rkl_cos", "rkl_lr2x", "rkl_lr4x", "rkl_lr8x", "rkl_lr15x"]  # the driver's variants
    assert ablation_report.VARIANTS == {"": ["distill/k1"], "s2000": ["distill/k1"], "rkl": ["distill/rkl"], "off200": ["distill/fkl", "distill/rkl"],
                                        "off500": ["distill/fkl", "distill/rkl"], **{v: ["distill/rkl"] for v in list(runs)[5:]}}
    recipes = re.search(r"^const V = (.*?\]\]);$", open(out).read(), re.M | re.S).group(1)  # the template draws every variant
    assert sorted(re.findall(r'\["(\w+)", "', recipes)) == sorted(runs)
    assert runs["orig"] == {"kl": [[10, 0.055], [20, 0.155]], "pass": [[0, 55.0], [125, 60.0], [250, 65.0]], "done": True}  # KL: means of 10 steps
    assert runs["rkl"] == {"kl": [], "pass": [[0, 55.0], [125, 55.0]], "done": False}
    assert runs["off200"] == {"kl": [[10, 2.0], [20, 1.0]], "pass": [], "done": False}  # forward KL, then reverse KL
    assert runs["s2000"] == {"kl": [], "pass": [], "done": False} == data["pairs"][5]["runs"]["orig"]
    assert capsys.readouterr().out.strip().endswith("UTC: 2 runs with KL")


def test_ev_sweep_page(tmp_path, capsys):
    """The 20m's 54 cells complete with a planted law (best batch 64 (t / 16384)^0.5 at 8e-5); three 50m cells started."""
    root = tmp_path / "cache" / P.DATA / "rls"

    def score(B, lr, n):
        return 40.0 if n == 0 else 40 + 8 * math.log10(n / 1024) - math.log2(B / (64 * (n / 2 ** 14) ** 0.5)) ** 2 - (2 * math.log2(lr / 8e-5)) ** 2

    def ev_run(size, p, lr, seed=0, upto=2 ** 21, complete="max_steps"):
        at = [0] + [v for v in schedule(P.ev_job(size, p, lr, 0)) if v <= upto]
        fake_run(root, P.ev_name(size, p, lr, seed), [[v // (64 * p), score(16 * p, lr, v) / 100] for v in at],
                 [[v // (64 * p), 3.0 * v] for v in at], complete)

    for p in P.EV_PROMPTS:
        for lr in P.EV_LRS["20m"]:
            ev_run("20m", p, lr)
    ev_run("20m", 4, 8e-05, seed=1, upto=131072)
    ev_run("50m", 4, 8e-05, upto=65536, complete=None)
    ev_run("50m", 8, 8e-05, upto=8192, complete="collapse")
    name = P.ev_name
    state = {"pods": {"chess-swp0": {"state": "running", "borrow": False, "runs": [name("50m", 4, 8e-05, 0), name("50m", 16, 8e-05, 0)]},
                      "chess-swp1": {"state": "queued", "borrow": True, "runs": [name("50m", 32, 8e-05, 0)]},
                      "chess-swp2": {"state": "done", "borrow": False, "runs": [name("20m", 4, 8e-05, 0)]}},
             "flagged": {name("20m", 4, 8e-05, 0): 65536, name("20m", 8, 8e-05, 0): 131072},
             "seed1": {name("20m", 4, 8e-05, 1): 131072, name("20m", 8, 8e-05, 1): 262144}}
    out = str(tmp_path / "sweep.html")
    ev_sweep_report.main(["--state", write_json(tmp_path / "driver_state.json", state), "--cache", str(tmp_path / "cache"), "--html", out,
                          "--no-sync"])
    data = curves.page_data(out)
    assert data["at"] == list(P.EV_AT) and (data["near"], data["cover"], data["fit_min"]) == (1.5, 0.0, 16384)
    assert data["seed1"] == {"flagged": 2, "planned": 2, "complete": 1}
    assert data["pods"] == [{"tag": "chess-swp0", "state": "running", "pool": "dedicated", "runs": 2},
                            {"tag": "chess-swp1", "state": "queued", "pool": "borrowed", "runs": 1}]

    twenty = data["sizes"]["20m"]
    cells = {(c["p"], c["lr"]): c for c in twenty["cells"]}
    assert len(cells) == 54 and {c["state"] for c in cells.values()} == {"done"} and twenty["base"] == 40.0
    assert cells[4, 8e-05]["h"][-1] == [2 ** 21, round(score(64, 8e-05, 2 ** 21), 2), 3.0 * 2 ** 21] and cells[4, 8e-05]["budget"] == 2 ** 21
    assert cells[4, 8e-05]["h1"][-1][0] == 131072 and cells[4, 8e-05]["s1"] == 131072  # its seed-1 run
    assert (cells[8, 8e-05]["h1"], cells[8, 8e-05]["s1"], cells[16, 8e-05]["s1"]) == ([], 262144, 0)
    rows = {r["t"]: r for r in twenty["rows"]}
    assert list(rows) == list(P.EV_AT) and all(r["final"] for r in rows.values())
    # the cells whose schedule has the budget: 4,096 is under one step at 2,048 and 4,096 rollouts per update; batch 16 ends at 262k
    assert (rows[4096]["cov"], rows[16384]["cov"], rows[2 ** 21]["cov"]) == ([42, 42], [54, 54], [48, 48])
    assert rows[16384]["best"] == [64, 8e-05, round(score(64, 8e-05, 16384), 2)] and [64, 8e-05] in rows[16384]["near"]
    assert (rows[16384]["B1"], rows[16384]["lr1"], rows[16384]["r1"], rows[16384]["tf"]) == (64, 8e-05, round(64 / 8e-05 ** 2), 3.0 * 16384)
    fits = twenty["fits"]
    assert len(fits) == 14 and all(f["n"] == sum(t >= 16384 for t in P.EV_AT) and f["prov"] is False for f in fits.values())
    for x in ("t", "tf"):  # TFLOPs are 3 per rollout: the same exponents
        assert fits[f"B@{x}"]["b"] == pytest.approx(0.5, abs=0.05) and fits[f"B1@{x}"]["b"] == pytest.approx(0.5, abs=0.05)
        assert fits[f"U@{x}"]["b"] == pytest.approx(0.5, abs=0.05) and fits[f"r@{x}"]["b"] == pytest.approx(0.5, abs=0.05)
        assert fits[f"lr@{x}"]["b"] == pytest.approx(0, abs=0.02) and fits[f"lr1@{x}"]["b"] == 0
    assert fits["B@t"]["a"] + 0.5 * math.log10(16384) == pytest.approx(math.log10(64), abs=0.05)  # 64 rollouts per update at 16k

    fifty = data["sizes"]["50m"]
    cells = {(c["p"], c["lr"]): c for c in fifty["cells"]}
    assert [(cells[p, 8e-05]["state"], cells[p, 8e-05]["pod"]) for p in (4, 8, 16, 32, 64)] == [
        ("running", "chess-swp0"), ("collapsed", ""), ("queued", "chess-swp0"), ("queued", "chess-swp1"), ("queued", "")]
    rows = {r["t"]: r for r in fifty["rows"]}
    # 4,096: both report; 16,384: one reports, the collapsed one ended before; 131,072: past the running one's last validation
    assert rows[4096]["cov"] == [2, 42] and rows[4096]["final"] is False and rows[4096]["best"][:2] == [64, 8e-05]
    assert rows[16384]["cov"] == [2, 54] and rows[16384]["near"] == [[64, 8e-05]] and rows[131072] == {"t": 131072, "cov": [1, 54]}
    assert len(fifty["fits"]) == 14 and set(fifty["fits"].values()) == {None}  # no budget is final

    hours = lambda size, p, lr: (lambda job: info(job)["h"] * job["share"])(P.ev_job(size, p, lr, 0))  # GPU-hours of a run
    planned = sum(hours(size, p, lr) for size in P.EV_LRS for p in P.EV_PROMPTS for lr in P.EV_LRS[size])
    spent = sum(hours("20m", p, lr) for p in P.EV_PROMPTS for lr in P.EV_LRS["20m"]) + hours("50m", 4, 8e-05) / 32 + hours("50m", 8, 8e-05) / 256
    assert data["progress"] == round(100 * spent / planned, 1)
    assert capsys.readouterr().out.strip().endswith(f"UTC: {data['progress']}% of seed-0 GPU-hours, 54/108 done")


def test_500_token_three_seed_distillation_page(tmp_path):
    """opd_report --t5 --seeds 0 1 2: the RL frontier is the seed mean's (a cell at the larger rate has one seed and is
    left out), the teachers are the middle seeds' checkpoints, and only their distillations are shown, each at its
    cell's mean score."""
    from drivers import rnd_opd as RO
    cache = tmp_path / "cache"
    rls, opd = cache / "chess_rl5_b3" / "rls", cache / "chess_rl5_b3" / "opd"
    run, fast = P.t5_name("20m", "b3", 32, 8e-5), P.t5_name("20m", "b3", 32, 1.13e-4)
    s1, s2 = curves.seeded(run, 1), curves.seeded(run, 2)
    rl_run(rls, run, 2, loglin(64), 2 ** 16)
    rl_run(rls, s1, 2, lambda n: loglin(64)(n) + 6, 2 ** 16)
    rl_run(rls, s2, 2, lambda n: loglin(64)(n) + 3, 2 ** 16)
    rl_run(rls, fast, 2, lambda n: 99.0, 2 ** 16)  # the larger rate: seed 0 only
    rows = [{"run": r, "size": "20m", "B": 32, "lr": lr, "budget": 2 ** 16, "share": 1.0} for r, lr in ((run, 8e-5), (fast, 1.13e-4))]
    ledger = write_json(tmp_path / "t5_ladder.json", {"code": "89abcdef", "bands": ["b3"], "pods": [
        {"tag": "chess-t5-b3-p0", "band": "b3", "gpus": 4, "launched": "2026-12-21 02:20 UTC", "rows": rows}]})
    table = T.picks([run], rls, P.T5_FIRST["20m"], P.RND_LOW, (0, 1, 2))
    assert {p[0] for p in table} == {"BASE", s2} and len(table) > 2  # seed 2 is the middle one at every step
    mid, old = (f"{RO.pair('b3', '20m', r, 16384, '10m', kind='t5')}_s500" for r in (s2, run))
    assert "_b2x4_lr8e-05s2_r00016384_" in mid and "_b2x4_lr8e-05_r00016384_" in old
    fake_run(opd, mid, [[0, 0.3], [250, 0.45]])
    fake_run(opd, old, [[0, 0.3], [250, 0.9]])  # from seed 0's checkpoint: no pick of the means
    fake_run(opd, "opd_t5b3_20m_base_to_10m_rkl4x_s500", [[0, 0.3], [250, 0.4]])
    out = str(tmp_path / "t5_opd_b3.html")
    opd_report.main(["b3", "--t5", "--seeds", "0", "1", "2", "--ladder", ledger, "--cache", str(cache), "--html", out, "--no-sync"])
    data, html = curves.page_data(out), open(out).read()
    assert "<b>Seeds:</b> every RL run at its size's smaller rate was run at 3 seeds" in html
    assert {r["name"] for r in data["runs"]} == {mid, "opd_t5b3_20m_base_to_10m_rkl4x_s500"}
    pick = next(p for p in table if p[1] == 16384)
    assert [(r["tr"], r["ttf"], r["tscore"]) for r in data["runs"] if r["name"] == mid] == [(16384, pick[2], pick[3])]
    assert max(v for _, v, *_ in data["rl"]["20m"]) < 90 and data["rl"]["20m"] == curves.frontier(rls, "20m_t5_B3", from_step=4, seeds=(0, 1, 2))[0]
    opd_report.main(["b3", "--t5", "--ladder", ledger, "--cache", str(cache), "--html", out, "--no-sync"])  # without --seeds: as before
    assert {r["name"] for r in curves.page_data(out)["runs"]} == {old, mid, "opd_t5b3_20m_base_to_10m_rkl4x_s500"}  # a seed's pair shows at its own run's score
    # --all-seeds: the pick's point is the mean over the teacher's seeds' finished pairs (seed 1's is still running)
    fake_run(opd, old, [[0, 0.3], [250, 0.9]], complete="steps")
    fake_run(opd, f"{RO.pair('b3', '20m', s1, 16384, '10m', kind='t5')}_s500", [[0, 0.3]])
    opd_report.main(["b3", "--t5", "--seeds", "0", "1", "2", "--all-seeds", "--ladder", ledger, "--cache", str(cache), "--html", out, "--no-sync"])
    data, html = curves.page_data(out), open(out).read()
    assert "a distillation point is the mean over those 3 students" in html
    assert {r["name"] for r in data["runs"]} == {mid, "opd_t5b3_20m_base_to_10m_rkl4x_s500"}
    both = next(r for r in data["runs"] if r["name"] == mid)
    assert both["curve"] == [[0, 0.0, 48.75], [250, 2500.0, 48.75]] and both["seeds"] == 2 and both["done"] is False and both["s250"] == 48.75
    assert (both["tr"], both["ttf"], both["tscore"]) == (16384, pick[2], pick[3])
    assert next(r for r in data["runs"] if "base" in r["name"])["seeds"] == 1


def test_a2_report_rows(tmp_path, capsys):
    """a2_report: a picked budget's RL arm against the detour: the mean over the teacher seeds' finished students, its
    best validation whose total compute is within C; a run with an unfinished seed does not count and the row is not final."""
    from drivers import a2_ladder as A2L, a2_opd as A2O
    from reports import a2_report
    cache = tmp_path / "cache"
    opd = cache / "chess_rl5_b1" / "opd"
    run = A2L.name("20m", 2, False, "b1", 1024)
    entry = {"C": 20000.0, "rl": [51.0, 1024], "runs": [{"run": run, "rollouts": 65536, "ttf": 13107.2, "tscore": 43.0, "mb": 128, "steps": 500},
                                                       {"run": "BASE", "rollouts": 0, "ttf": 0.0, "tscore": None, "mb": 128, "steps": 1000}]}
    ledger = write_json(tmp_path / "a2_opd.json", {"picks": {A2O.key(2, "b1", "", "20m", "10m", 64): entry}})
    hist = lambda up: [[0, .30], [250, .50 + up], [500, .60 + up]]
    tf = [[0, 0.0], [250, 5000.0], [500, 10000.0]]
    names = [f"{A2O.pair(2, '', 'b1', '20m', curves.seeded(run, s), 65536, '10m', 128)}_s500" for s in (0, 1, 2)]
    for s, name in enumerate(names[:2]):
        fake_run(opd, name, hist(s / 100), tf, "max_steps")
    fake_run(opd, names[2], hist(.02)[:2], tf[:2])  # seed 2's student is still running
    fake_run(opd, "opd_a2l2b1_20m_base_to_10m_rkl4x_s1000", [[0, .30], [500, .40], [1000, .45]], [[0, 0.0], [500, 10000.0], [1000, 20000.0]], "max_steps")
    args = ["--opd-ledger", ledger, "--cache", str(cache), "--levels", "2", "--bands", "b1", "--no-sync", "--json", str(tmp_path / "t.json")]
    a2_report.main(args)
    (row,) = json.load(open(tmp_path / "t.json"))
    assert (row["rl"], row["C"], row["final"]) == (51.0, 20000.0, False) and row["detour"]["run"] == "BASE" and row["detour"]["score"] == 45.0
    assert "[runs pending]" in capsys.readouterr().out
    fake_run(opd, names[2], hist(.02), tf, "max_steps")
    a2_report.main(args)
    (row,) = json.load(open(tmp_path / "t.json"))
    # 13,107.2 + 5,000 is within C at step 250 (mean 51.0); step 500 (61.0) costs 23,107.2: over
    assert row["final"] is True and row["detour"] == {"score": 51.0, "total": 18107.2, "run": run, "rollouts": 65536, "mb": 128, "step": 250, "tscore": 43.0}


def test_seed_average_counts_a_seed_that_went_to_a_later_stage():
    """A teacher seed whose pair was continued past the middle seed's steps (the earlier one-seed study's pair) is in
    the mean, by its validations up to the middle seed's steps."""
    run = lambda name, target, curve: {"name": name, "target": target, "done": True, "curve": curve}
    latest = {"opd_x_50m_b32x4_lr8e-05s1_r00001024_to_10m_rkl4x": run("mid", 500, [[0, 0.0, 10.0], [500, 5.0, 40.0]]),
              "opd_x_50m_b32x4_lr8e-05_r00001024_to_10m_rkl4x": run("s0", 1000, [[0, 0.0, 20.0], [500, 7.0, 50.0], [1000, 14.0, 70.0]]),
              "opd_x_50m_b32x4_lr8e-05s2_r00001024_to_10m_rkl4x": run("s2", 500, [[0, 0.0, 30.0], [500, 6.0, 60.0]])}
    out = opd_report.seed_averaged(latest, lambda r: r["name"] == "mid")
    assert list(out) == ["opd_x_50m_b32x4_lr8e-05s1_r00001024_to_10m_rkl4x"]
    assert out[list(out)[0]]["seeds"] == 3 and out[list(out)[0]]["curve"] == [[0, 0.0, 20.0], [500, 6.0, 50.0]]
