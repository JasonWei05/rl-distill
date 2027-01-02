"""The distillation launch drivers (drivers/: pick_teachers, opd_waves, racer on a wave's pairs) and the launch ledgers
(ledgers/) against fakes. subprocess is stubbed for every test (test_drivers_rl.py's World), so no launcher, aws,
kubectl, tmux or scale-train command leaves it; state, supervisor and mirror dirs are tmp dirs. No GPU: pytest
--noconftest tests/test_drivers_opd.py runs it on a machine without one."""

import ast
import glob
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tokenize

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SYNTH = os.path.dirname(HERE)
sys.path.insert(0, SYNTH)

from drivers import opd_waves as W, paths, pick_teachers as T, racer as R, rnd_opd as RO  # noqa: E402
from plans import opd_plan, rl_scale_plan as RSP  # noqa: E402
from test_drivers_rl import CODE, d, world  # noqa: E402, F401  (the fixtures: every test here runs in the fake World)
from test_reports_curves import fake_run  # noqa: E402

LEDGERS = os.path.join(SYNTH, "ledgers")
OPD = "runs/chess_rlb_b3full/opd"
# A B3 ladder's 50m runs with 4, 128, 64 and 8 prompts per update (a step is 256, 8,192, 4,096 and 512 rollouts) and
# their validations as (step, pass@1, RL TFLOPs).
A, B, C, D = (f"50m_5B_B3_b{p}x4_n16_lr8e-05_lv" for p in (4, 128, 64, 8))
A_PTS = [(0, .40, 0), (16, .50, 3000.0), (32, .60, 6000.0), (64, .58, 12000.0), (128, .70, 24000.0)]
B_PTS = [(0, .41, 0), (1, .52, 9000.0), (2, .80, 18000.0)]
C_PTS = [(0, .42, 0), (1, .55, 4000.0), (2, .50, 8000.0), (4, .66, 16000.0)]
BASE, FIRST = ("BASE", 0, 0.0, 41.0, True), (C, 4096, 4000.0, 55.0, True)


def rl(root, name, points, complete=False):
    """An RL run's records in a mirror: best.json of its validations so far, COMPLETE.json."""
    shutil.rmtree(f"{root}/{name}", ignore_errors=True)
    os.makedirs(f"{root}/{name}")
    with open(f"{root}/{name}/best.json", "w") as f:
        json.dump({"history": [[s, v] for s, v, _ in points], "tflops": [[s, t] for s, _, t in points if s]}, f)
    if complete:
        open(f"{root}/{name}/COMPLETE.json", "w").close()


@pytest.fixture()
def ladder(tmp_path):
    """A B3 ladder while it trains: its launch ledger and the mirror of its records, A and C validating, B still queued,
    the 100m's run without a validation. Returns (the ledger's path, the mirror's --cache, the dir of the run dirs)."""
    runs, cache = str(tmp_path / "runs_b3.json"), str(tmp_path / "cache")
    with open(runs, "w") as f:
        json.dump({"band": "B3", "runs": [{"run": r, "size": r.split("_")[0]} for r in (A, B, C, A.replace("50m", "100m"), A.replace("50m", "20m"))]}, f)
    root = f"{cache}/chess_rlb_b3full/rls"
    rl(root, A, A_PTS)
    rl(root, C, C_PTS)
    return runs, cache, root


def read(*path):
    with open(os.path.join(*path)) as f:
        return json.load(f)


def files(top):
    """Every file under `top`: its content and modification time."""
    return {os.path.join(p, f): (open(os.path.join(p, f), "rb").read(), os.stat(os.path.join(p, f)).st_mtime_ns)
            for p, _, fs in os.walk(top) for f in fs}


def arg(job, flag):
    c = job["cmds"][0]
    return c[c.index(flag) + 1]


# ---- pick_teachers ----

def test_a_queued_run_holds_every_bin_open(tmp_path):
    """The base and the first checkpoint are final early; a bin of RL TFLOPs only once every planned run is past it."""
    root = str(tmp_path)
    assert T.picks([A, B, C], root) == []  # no validation yet
    rl(root, A, A_PTS)
    rl(root, C, C_PTS)
    open_bins = [(C, 8192, 8000.0, 57.0, False), (A, 16384, 12000.0, 62.7, False)]  # the bins ending at 1e4 and 2e4 TFLOPs
    assert T.picks([A, B, C], root) == [BASE, FIRST] + open_bins  # B is queued: no record
    # counting only the runs with a record, the first bin was called final (the teachers of 2026-12-02 that were beaten later)
    assert T.picks([A, C], root) == [BASE, FIRST, (C, 8192, 8000.0, 57.0, True), open_bins[1]]
    rl(root, B, B_PTS)  # B starts, beats C in the first bin and is past its end
    assert T.picks([A, B, C], root) == [BASE, FIRST, (B, 8192, 9000.0, 57.7, True), open_bins[1]]
    rl(root, B, B_PTS, complete=True)  # a complete run's last validation counts; C (at 16,000 TFLOPs) is not past 2e4
    assert T.picks([A, B, C], root)[3:] == [(B, 16384, 18000.0, 66.0, False)]
    rl(root, C, C_PTS, complete=True)
    assert T.picks([A, B, C], root)[3:] == [(B, 16384, 18000.0, 66.0, True)]
    rl(root, A, A_PTS, complete=True)
    assert T.picks([A, B, C], root) == [BASE, FIRST, (B, 8192, 9000.0, 57.7, True), (B, 16384, 18000.0, 66.0, True), (A, 32768, 24000.0, 64.0, True)]


def test_the_first_checkpoint_waits_for_the_runs_that_save_it(tmp_path):
    """4,096 rollouts: final once every run of at most 64 prompts has validated at 8,192 or is complete."""
    root = str(tmp_path)
    rl(root, A, A_PTS)
    rl(root, C, C_PTS[:2])  # C's validation at 4,096 is its last so far: not counted yet, and it may beat A's
    assert T.picks([A, B, C], root)[1] == (A, 4096, 3000.0, 50.0, False)
    rl(root, C, C_PTS[:3])
    assert T.picks([A, B, C], root)[1] == FIRST  # B (128 prompts: a step is 8,192 rollouts) has no such checkpoint
    assert T.picks([A, B, C, D], root)[1] == FIRST[:4] + (False,)  # D (8 prompts) is queued
    rl(root, C, C_PTS[:2], complete=True)  # a run that ended at 4,096
    assert T.picks([A, B, C], root)[1] == FIRST


def test_pick_teachers_writes_final_picks_only(ladder, tmp_path, world, capsys):
    """The script: one size's picks as plans/opd_plan.py's node2_plan reads them, once all are final."""
    runs, _, root = ladder
    out = str(tmp_path / "teachers_50m.json")
    T.main(["50m", "--runs", runs, "--rls", root])
    assert capsys.readouterr().out.splitlines() == [
        "  50m FINAL BASE                         r0                 0 TF  41.0", f"  50m FINAL {C[-28:]} r4096           4000 TF  55.0",
        f"  50m open  {C[-28:]} r8192           8000 TF  57.0", f"  50m open  {A[-28:]} r16384         12000 TF  62.7"]
    with pytest.raises(SystemExit, match="the 50m's picks are not final"):
        T.main(["50m", "--runs", runs, "--rls", root, "--out", out])
    for name, pts in ((A, A_PTS), (B, B_PTS), (C, C_PTS)):
        rl(root, name, pts, complete=True)
    T.main(["50m", "--runs", runs, "--rls", root, "--out", out])
    assert read(out) == [["BASE", 0, 0.0, 41.0], [C, 4096, 4000.0, 55.0], [B, 8192, 9000.0, 57.7], [B, 16384, 18000.0, 66.0], [A, 32768, 24000.0, 64.0]]
    assert world.calls == []
    plan, _ = opd_plan.node2_plan(os.path.join(LEDGERS, "opd", "teachers_200m.json"))  # the list node 2 was built from
    assert len(read(LEDGERS, "opd", "teachers_200m.json")) == 11 and len(plan["jobs"]) == 66


# ---- opd_waves: jobs, selection, packing ----

def test_job_is_the_b1_recipe_on_the_bands_data():
    j = W.job("b3", "100m5B", "100m_5B_B3_b8x4_n16_lr5.66e-05_lv", 327680, "50m5B", 128)
    name = "opd_b3_100m5B_b8x4_lr5.66e-05_r00327680_to_50m5B_mb128"
    teacher = "runs/chess_rlb_b3full/rls/100m_5B_B3_b8x4_n16_lr5.66e-05_lv/ckpts/r00327680"
    assert {k: v for k, v in j.items() if k != "cmds"} == {"run": f"{OPD}/{name}", "done": "COMPLETE.json", "share": 1.0, "gpus": 1,
                                                          "inputs": ["chess/bases/cot410noinj_50m_5B@1875", teacher]}
    b1 = opd_plan.opd_job("100m", "100m_5B_noinj_b8x4_n16_lr5.66e-05_lv", 327680, "50m", 128, gate=False, kv=opd_plan.KV_GB, micro=opd_plan.NODE_MICRO["50m"])
    c, c1 = j["cmds"][0], b1["cmds"][0]
    assert len(j["cmds"]) == 1 and len(c) == len(c1) and {c[i - 1] for i, (x, y) in enumerate(zip(c, c1)) if x != y} == {"--teacher", "--data", "--out", "--steps", "--wandb-id"}
    assert [arg(j, f) for f in ("--teacher", "--data", "--out", "--steps", "--wandb-id", "--lr", "--val-rollouts")] == [
        teacher, "data/chess_rlb_b3full", f"{OPD}/{name}", "500", name, "0.000113", "3200"]
    f = W.job("b3fkl", "200mfkl", "BASE", 0, "100mfkl", 32)  # the forward-KL students: the teacher's start, into a student
    assert f["run"] == f"{OPD}/opd_b3fkl_200mfkl_base_to_100mfkl_mb32" and f["inputs"] == ["chess/bases/fkl20m_100m_5B", "chess/bases/fkl20m_200m_5B"]
    assert [arg(f, x) for x in ("--base", "--teacher", "--lr", "--micro")] == f["inputs"] + ["0.000113", "8"]
    assert W.job("b4", "50m5B", "BASE", 0, "20m5B", 32)["run"] == "runs/chess_rlb_b4full/opd/opd_b4_50m5B_base_to_20m5B_mb32"


def test_variant():
    o = W.job("b3same", "50m5B", "BASE", 0, "50mfkl", 128)
    v = W.variant(o, "rkl_lr4x", {"--distill-loss": "rkl", "--lr": 4})
    name = "opd_b3fkl_50m5B_base_to_50mfkl_mb128_rkl_lr4x"
    assert v["run"] == f"{OPD}/{name}" == arg(v, "--out") and arg(v, "--wandb-id") == name
    assert arg(v, "--lr") == "0.000452" and v["cmds"][0][-2:] == ["--distill-loss", "rkl"]  # 4x the run's rate; a new flag is added
    assert arg(o, "--lr") == "0.000113" and "--distill-loss" not in o["cmds"][0]  # the original job is not changed
    assert {k: x for k, x in v.items() if k not in ("run", "cmds")} == {k: x for k, x in o.items() if k not in ("run", "cmds")}
    assert arg(W.variant(o, "s2000", {"--steps": "2000"}), "--steps") == "2000"
    fastrl = open(os.path.join(SYNTH, "fastrl.py")).read()  # this checkout's trainer knows every flag of the ablations
    assert all(f'"{flag}"' in fastrl for variants in W.ABLATIONS.values() for _, flags in variants for flag in flags)


ABLATED = {size: [(run, r, True) for run, r in ts] for size, ts in W.ABLATED.items()}
# kind: (the picks the runs were launched from, the ledger, runs, sha256[:12] of their jobs as sorted JSON: the jobs of the
# plan files launched as chess-opd-<kind>w*, compared with the figs plan files when this file was written)
RAN = {"b2": ("opd_b2/teachers.json", "opd_b2/launched.json", 138, "1158b1158001"),
       "b3": ("opd_b3/teachers.json", "opd_b3/launched.json", 138, "eec6b00eaab3"),
       "b3fkl": ("fkl_b3/teachers.json", "fkl_b3/launched.json", 138, "60024fad454c"),
       "b3same": ("opd_b3/teachers.json", "fkl_b3/launched_same.json", 48, "5cfd2a7aa965"),
       "b3long": (None, "fkl_b3/launched_ablation.json", 6, "e29f1c56dcff"), "b3rkl": (None, "fkl_b3/launched_ablation.json", 6, "0b45bb741a72"),
       "b3hyb": (None, "fkl_b3/launched_ablation.json", 12, "405f0f5b57ab"), "b3cos": (None, "fkl_b3/launched_ablation.json", 6, "0bb75fda040b"),
       "b3lr": (None, "fkl_b3/launched_ablation.json", 24, "f7c3d39bbea9")}


def table(kind):
    return read(LEDGERS, RAN[kind][0]) if RAN[kind][0] else ABLATED


@pytest.mark.parametrize("kind", sorted(RAN))
def test_new_runs_are_the_runs_launched(kind):
    """From the picks and an empty ledger: the jobs that were launched. From the ledger: nothing; without two of its runs:
    those two."""
    _, ledger, n, digest = RAN[kind]
    launched, jobs = read(LEDGERS, ledger)["runs"], W.new_runs(kind, table(kind), [])
    names = [j["run"] for j in jobs]
    assert len(set(names)) == len(jobs) == n and set(names) <= set(launched)
    assert hashlib.sha256(json.dumps(sorted(jobs, key=lambda j: j["run"]), sort_keys=True).encode()).hexdigest()[:12] == digest
    assert W.new_runs(kind, table(kind), launched) == []
    assert [j["run"] for j in W.new_runs(kind, table(kind), [r for r in launched if r not in (names[1], names[-1])])] == [names[1], names[-1]]
    if kind in W.ABLATIONS:
        waves = [w for w in read(LEDGERS, ledger)["waves"] if w["prefix"].startswith(f"chess-opd-{kind}w") and "cancelled" not in w]
        assert sum(w["runs"] for w in waves) == n and len(W.groups(jobs, W.KINDS[kind].per)) == sum(w["pods"] for w in waves)  # two runs per GPU


def test_ledger_runs_that_are_not_new_runs():
    """B3's distillations of teachers that were beaten later, and the ablations' cancelled wave, are in the ledgers only."""
    b3 = {j["run"] for j in W.new_runs("b3", table("b3"), [])}
    assert len(set(read(LEDGERS, "opd_b3/launched.json")["runs"]) - b3) == 12
    abl = read(LEDGERS, "fkl_b3/launched_ablation.json")
    today = {j["run"] for kind in W.ABLATIONS for j in W.new_runs(kind, ABLATED, [])}
    cancelled = [w for w in abl["waves"] if "cancelled" in w]
    assert len(today) == 54 and today <= set(abl["runs"]) and [(w["prefix"], w["runs"]) for w in cancelled] == [("chess-opd-b3hybw2-", 24)]
    assert len(set(abl["runs"]) - today) == 24 and all(re.search(r"_(fkl|rkl)_off\d+$", r) for r in set(abl["runs"]) - today)


def test_only_final_teachers_are_distilled():
    picks = {"50m": [BASE, FIRST, (C, 8192, 8000.0, 57.0, False), (A, 16384, 12000.0, 62.7, False)], "100m": [], "200m": []}
    assert [j["run"] for j in W.new_runs("b3", picks, [])] == [f"{OPD}/opd_b3_50m5B_{cell}_to_20m5B_mb{mb}" for cell in ("base", "b64x4_lr8e-05_r00004096") for mb in (32, 128)]
    assert [j["run"] for j in W.new_runs("b3same", picks, [])] == [f"{OPD}/opd_b3fkl_50m5B_{cell}_to_50mfkl_mb{mb}" for cell in ("base", "b64x4_lr8e-05_r00004096") for mb in (32, 128)]
    assert W.new_runs("b3", {t: [p[:4] + (False,) for p in ps] for t, ps in picks.items()}, []) == []
    full = table("b3fkl")
    held = {**full, "200m": [p[:4] + [i != 5] for i, p in enumerate(full["200m"])]}  # one of the 200m's picks still open
    gone = {j["run"] for j in W.new_runs("b3fkl", full, [])} - {j["run"] for j in W.new_runs("b3fkl", held, [])}
    cell = "{}_lr{}_r{:08d}".format(*re.search(r"_(b\d+x4)_n16_lr([0-9.e-]+)_lv$", full["200m"][5][0]).groups(), full["200m"][5][1])
    assert gone == {f"{OPD}/opd_b3fkl_200mfkl_{cell}_to_{s}_mb{mb}" for s in ("20m5B", "50mfkl", "100mfkl") for mb in (32, 128)}


def test_groups():
    """Runs with a 200m teacher three per GPU, the others five; one 100m student per GPU at most; each GPU shared evenly."""
    jobs = W.new_runs("b3fkl", table("b3fkl"), [])
    G = W.groups(jobs, 5)
    sizes = lambda j: re.search(r"opd_b3fkl_(\d+m)fkl_.*_to_(\d+m)", j["run"]).groups()
    assert sorted(j["run"] for g in G for j in g) == sorted(j["run"] for j in jobs) and len(G) == 22 + 15  # 66 runs by threes, 72 by fives
    for g in G:
        heavy = {sizes(j)[0] == "200m" for j in g}
        assert len(heavy) == 1 and len(g) <= (3 if heavy == {True} else 5) and sum(sizes(j)[1] == "100m" for j in g) <= 1
        assert all(j["share"] == 1 / len(g) for j in g)
    same = W.groups(W.new_runs("b3same", table("b3same"), []), 5)  # 24 of its 48 runs have a 100m student: 24 one-GPU pods
    assert len(same) == 24 == read(LEDGERS, "fkl_b3/launched_same.json")["waves"][0]["pods"] and {len(g) for g in same} == {2}
    assert W.groups([], 5) == []


# ---- opd_waves: the script ----

def wave_args(d, ladder, *more, kind="b3"):
    return [kind, "--state-dir", d, "--code-ref", CODE, "--runs", ladder[0], "--cache", ladder[1], *more]


def test_a_dry_run_touches_nothing(d, ladder, tmp_path, world, capsys):
    with open(f"{d}/launched.json", "w") as f:
        json.dump({"runs": [f"{OPD}/opd_b3_50m5B_base_to_20m5B_mb32"], "waves": [{"wave": 0}]}, f)
    before = files(tmp_path)
    W.main(wave_args(d, ladder))
    assert capsys.readouterr().out.splitlines() == [
        "  50m FINAL BASE                         r0                 0 TF  41.0", f"  50m FINAL {C[-28:]} r4096           4000 TF  55.0",
        f"  50m open  {C[-28:]} r8192           8000 TF  57.0", f"  50m open  {A[-28:]} r16384         12000 TF  62.7", "new runs: 3 in 1 one-GPU groups"]
    assert world.calls == [] and world.spawned == [] and files(tmp_path) == before and os.listdir(d) == ["launched.json"]
    W.main(wave_args(d, ladder, "--sync"))  # refreshes the mirror from S3, and nothing else
    assert world.synced == [(f"{paths.S3}/runs/chess_rlb_b3full/rls", ladder[2], ["--exclude", "*", "--include", "*_5B_B3_*/best.json", "--include", "*_5B_B3_*/COMPLETE.json"], None)]
    assert len(world.calls) == 1 and files(tmp_path) == before
    os.remove(f"{d}/launched.json")
    W.main(wave_args(d, ladder, "--init"))  # what a new ledger's first wave would be
    assert capsys.readouterr().out.splitlines()[-1] == "new runs: 4 in 1 one-GPU groups" and os.listdir(d) == [] and len(world.calls) == 1


def test_a_missing_ledger_is_not_an_empty_one(d, ladder, world):
    """Without its ledger a kind would launch every run again: it refuses, with and without --launch."""
    for more in ([], ["--launch"]):
        with pytest.raises(SystemExit, match="no .*/launched.json: without the ledger every run would be launched again"):
            W.main(wave_args(d, ladder, *more))
    with pytest.raises(SystemExit, match="no .*/launched_same.json"):  # another kind's ledger does not count
        open(f"{d}/launched.json", "w").close()
        W.main(wave_args(d, ladder, "--launch", kind="b3same"))
    with pytest.raises(SystemExit, match="no .*/launched_ablation.json"):
        W.main(["b3lr", "--state-dir", d, "--code-ref", CODE, "--launch"])
    assert world.calls == [] and world.spawned == [] and os.listdir(d) == ["launched.json"]
    with pytest.raises(SystemExit, match="launched.json exists: --init would start it over"):
        W.main(wave_args(d, ladder, "--init", "--launch"))
    assert world.calls == [] and os.path.getsize(f"{d}/launched.json") == 0


def test_launch_waves(d, ladder, world, capsys):
    W.main(wave_args(d, ladder, "--init", "--launch"))
    prefix, plan = "chess-opd-b3w0-", f"{d}/plans/chess-opd-b3w0-p0.json"
    runs = [f"{OPD}/opd_b3_50m5B_{cell}_to_20m5B_mb{mb}" for cell in ("base", "b64x4_lr8e-05_r00004096") for mb in (32, 128)]
    assert sorted(os.listdir(d)) == ["launched.json", "plans", "race_chess-opd-b3w0.out", "teachers.json"] and os.listdir(f"{d}/plans") == [os.path.basename(plan)]
    assert read(plan)["data"] == ["chess_rlb_b3full"] and [(j["run"], j["share"]) for j in read(plan)["jobs"]] == [(runs[i], 0.25) for i in (1, 3, 0, 2)]
    assert world.launched == [{"CODE_REF": CODE, "TAG": f"{prefix}{side}0", "GPUS": "1", "PLAN": plan, "ALLOW_BORROWING": borrow, "DEADLINE_HOURS": None}
                              for side, borrow in (("g", "true"), ("d", "false"))]
    assert world.spawned == [["setsid", "nohup", sys.executable, os.path.join(SYNTH, "drivers", "racer.py"), "--state-dir", d, "--prefix", prefix, "--pairs", "1", "--launch"]]
    led = read(d, "launched.json")
    assert led == {"runs": runs, "waves": [{"wave": 0, "prefix": prefix, "pods": 1, "runs": 4, "code": CODE, "time": led["waves"][0]["time"]}]}
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\dZ", led["waves"][0]["time"])
    picks = [list(BASE), list(FIRST), [C, 8192, 8000.0, 57.0, False], [A, 16384, 12000.0, 62.7, False]]
    assert read(d, "teachers.json") == {"50m": picks, "100m": [], "200m": []}
    assert len(world.synced) == 1 and world.calls[0][:3] == ["aws", "s3", "sync"]  # the mirror is refreshed before the picks
    out = capsys.readouterr().out.splitlines()
    assert out[4:] == ["new runs: 4 in 1 one-GPU groups", f"  started supervisor rl-{prefix}g0 (state {world.sup}/{prefix}g0-20261204, code {CODE})"[:92],
                       f"  started supervisor rl-{prefix}d0 (state {world.sup}/{prefix}d0-20261204, code {CODE})"[:92], "wave 0: 4 runs in 1 one-GPU pods"]

    before = files(d)
    W.main(wave_args(d, ladder, "--launch"))  # nothing became final: no wave
    assert capsys.readouterr().out.splitlines()[-1] == "new runs: 0 in 0 one-GPU groups" and len(world.launched) == 2 and len(world.spawned) == 1
    assert {f: x[0] for f, x in files(d).items()} == {f: x[0] for f, x in before.items()}

    rl(ladder[2], B, B_PTS)  # the queued run starts and passes the first bin: its teacher goes out, in a wave of its own
    W.main(wave_args(d, ladder, "--launch"))
    new = [f"{OPD}/opd_b3_50m5B_b128x4_lr8e-05_r00008192_to_20m5B_mb{mb}" for mb in (32, 128)]
    led = read(d, "launched.json")
    assert led["runs"] == runs + new and [(w["wave"], w["prefix"], w["pods"], w["runs"]) for w in led["waves"]] == [(0, prefix, 1, 4), (1, "chess-opd-b3w1-", 1, 2)]
    assert [j["run"] for j in read(d, "plans", "chess-opd-b3w1-p0.json")["jobs"]] == new[::-1] and read(d, "teachers.json")["50m"][2] == [B, 8192, 9000.0, 57.7, True]
    assert [x["TAG"] for x in world.launched[2:]] == ["chess-opd-b3w1-g0", "chess-opd-b3w1-d0"] and world.spawned[1][-4:] == ["chess-opd-b3w1-", "--pairs", "1", "--launch"]

    W.main(wave_args(d, ladder, "--init", "--launch", kind="b3same"))  # the same ladder's teachers into the same-size students
    assert read(d, "launched_same.json")["waves"][0]["prefix"] == "chess-opd-b3samew0-" and read(d, "teachers_same.json") == {"50m": read(d, "teachers.json")["50m"], "100m": []}
    assert read(d, "launched_same.json")["runs"][:2] == [f"{OPD}/opd_b3fkl_50m5B_base_to_50mfkl_mb{mb}" for mb in (32, 128)] and read(d, "launched.json") == led


def test_an_interrupted_wave_is_not_launched_again(d, ladder, world):
    """Plans of a wave the ledger does not record: its pods may be running, and the launcher would replace their supervisors."""
    W.main(wave_args(d, ladder, "--init", "--launch"))
    with open(f"{d}/launched.json", "w") as f:  # as if the first call had died before recording the wave
        json.dump({"runs": [], "waves": []}, f)
    with pytest.raises(SystemExit, match="chess-opd-b3w0-p0.json exists and .*launched.json has no wave 0: its launch was interrupted"):
        W.main(wave_args(d, ladder, "--launch"))
    assert len(world.launched) == 2 and len(world.spawned) == 1 and read(d, "launched.json") == {"runs": [], "waves": []}


def test_the_ladder_must_be_the_kinds(d, ladder, world, capsys):
    with pytest.raises(SystemExit, match=r"runs_b3.json is not the ledger of the <size>_fkl_B3_\* ladder"):  # the forward-KL students' ladder is another
        W.main(wave_args(d, ladder, "--init", "--launch", kind="b3fkl"))
    with pytest.raises(SystemExit, match=r"is not the ledger of the <size>_5B_B2_\* ladder"):
        W.main(wave_args(d, ladder, "--init", "--launch", kind="b2"))
    for args in (["b3", "--state-dir", d, "--code-ref", CODE, "--init"], [*wave_args(d, ladder)[:-2], "--init"],  # no mirror by default
                 wave_args(d + "/none", ladder), ["b3", "--state-dir", d, "--runs", ladder[0]], ["b5", *wave_args(d, ladder)[1:]]):
        with pytest.raises(SystemExit):
            W.main(args)
    assert capsys.readouterr().err.count("b3 needs --runs and --cache") == 2 and world.calls == [] and os.listdir(d) == []


def test_the_ledger_must_be_the_kinds(d, ladder, world):
    """b2, b3, b4 and b3fkl all call their ledger launched.json: in another kind's state dir every run would be new."""
    for other in ("opd_b2", "fkl_b3", "opd_b4"):
        shutil.copy(os.path.join(LEDGERS, other, "launched.json"), f"{d}/launched.json")
        before = files(d)
        for more in ([], ["--launch"]):
            with pytest.raises(SystemExit, match=r"launched.json is another kind's ledger: its runs are not all opd_b3_\* of chess_rlb_b3full"):
                W.main(wave_args(d, ladder, *more))
        assert world.calls == [] and files(d) == before
    shutil.copy(os.path.join(LEDGERS, "opd_b3", "launched.json"), f"{d}/launched.json")  # its own
    W.main(wave_args(d, ladder))
    shutil.copy(os.path.join(LEDGERS, "fkl_b3", "launched_same.json"), f"{d}/launched_ablation.json")  # the ablations vary these runs
    W.main(["b3lr", "--state-dir", d, "--code-ref", CODE])
    assert world.calls == []


def test_ablation_waves(d, world, capsys):
    """The ablations share a ledger and take no ladder; the long variant first copies the runs it continues on S3."""
    W.main(["b3long", "--state-dir", d, "--code-ref", CODE, "--init", "--launch"])
    runs = [j["run"] for j in W.new_runs("b3long", ABLATED, [])]
    copies = [(f"{paths.S3}/{r[:-len('_s2000')]}", f"{paths.S3}/{r}", ["--exclude", "COMPLETE.json", "--exclude", "wandb/*", "--exclude", "job.log", "--exclude", "ckpts/*"], "ml-worker") for r in runs]
    assert world.synced == copies and len(runs) == 6 and all(c[:3] == ["aws", "s3", "sync"] for c in world.calls[:6])  # before any pod
    assert [x["TAG"] for x in world.launched] == [f"chess-opd-b3longw0-{side}{k}" for k in range(3) for side in "gd"]
    plans = [read(d, "plans", f"chess-opd-b3longw0-p{k}.json")["jobs"] for k in range(3)]  # two per GPU, one 100m student each
    assert all([j["share"] for j in g] == [0.5, 0.5] and ["_to_100mfkl_" in j["run"] for j in g] == [True, False] for g in plans)
    assert all(arg(j, "--steps") == "2000" for g in plans for j in g)
    W.main(["b3lr", "--state-dir", d, "--code-ref", "89abcdef", "--launch"])  # the next wave of the same ledger
    led = read(d, "launched_ablation.json")
    assert [(w["wave"], w["prefix"], w["pods"], w["runs"], w["code"]) for w in led["waves"]] == [(0, "chess-opd-b3longw0-", 3, 6, CODE), (1, "chess-opd-b3lrw1-", 12, 24, "89abcdef")]
    assert led["runs"] == runs + [j["run"] for j in W.new_runs("b3lr", ABLATED, [])] and len(world.synced) == 6 and world.launched[-1]["CODE_REF"] == "89abcdef"
    assert sorted(os.listdir(d)) == ["launched_ablation.json", "plans", "race_chess-opd-b3longw0.out", "race_chess-opd-b3lrw1.out"]
    jobs = [j for k in range(12) for j in read(d, "plans", f"chess-opd-b3lrw1-p{k}.json")["jobs"]]
    assert sorted({(arg(j, "--lr"), arg(j, "--distill-loss")) for j in jobs}) == [("0.000226", "rkl"), ("0.000452", "rkl"), ("0.000904", "rkl"), ("0.001695", "rkl")]

    shutil.copy(os.path.join(LEDGERS, "fkl_b3", "launched_ablation.json"), f"{d}/launched_ablation.json")  # what ran: nothing is new
    capsys.readouterr()
    for kind in W.ABLATIONS:
        W.main([kind, "--state-dir", d, "--code-ref", CODE, "--launch"])
    assert capsys.readouterr().out == "new runs: 0 in 0 one-GPU groups\n" * 5 and len(world.launched) == 30


def test_a_wave_records_only_the_groups_the_launcher_accepted(d, world, capsys):
    """A refused tag is named and the call fails. A group with one copy submitted is launched; a group with none is not
    recorded, so its runs are new for the next wave."""
    world.fail |= {"chess-opd-b3rklw0-g0", "chess-opd-b3rklw0-g1", "chess-opd-b3rklw0-d1"}
    with pytest.raises(SystemExit, match="^wave 0: not submitted: chess-opd-b3rklw0-g0 chess-opd-b3rklw0-g1 chess-opd-b3rklw0-d1$"):
        W.main(["b3rkl", "--state-dir", d, "--code-ref", CODE, "--init", "--launch"])
    plans = [read(d, "plans", f"chess-opd-b3rklw0-p{k}.json")["jobs"] for k in range(3)]
    led = read(d, "launched_ablation.json")
    assert sorted(led["runs"]) == sorted(j["run"] for k in (0, 2) for j in plans[k]) and len(world.launched) == 6
    assert [(w["prefix"], w["pods"], w["runs"]) for w in led["waves"]] == [("chess-opd-b3rklw0-", 2, 4)]
    assert world.spawned[0][-5:] == ["--prefix", "chess-opd-b3rklw0-", "--pairs", "3", "--launch"]  # the watcher leaves pair 1 out
    assert capsys.readouterr().out.splitlines()[-1] == "wave 0: 4 runs in 2 one-GPU pods"
    world.fail = {f"chess-opd-b3rklw1-{side}0" for side in "gd"}  # the next wave is group 1's runs; nothing of it is submitted
    with pytest.raises(SystemExit, match="^wave 1: no pod was submitted \\(chess-opd-b3rklw1-g0 chess-opd-b3rklw1-d0\\)$"):
        W.main(["b3rkl", "--state-dir", d, "--code-ref", CODE, "--launch"])
    assert read(d, "launched_ablation.json") == led and len(world.spawned) == 1 and not os.path.exists(f"{d}/plans/chess-opd-b3rklw1-p0.json")
    world.fail = set()
    W.main(["b3rkl", "--state-dir", d, "--code-ref", CODE, "--launch"])  # the same wave again
    led = read(d, "launched_ablation.json")
    assert sorted(led["runs"]) == sorted(j["run"] for g in plans for j in g) and [w["runs"] for w in led["waves"]] == [4, 2]
    assert [j["run"] for j in read(d, "plans", "chess-opd-b3rklw1-p0.json")["jobs"]] == [j["run"] for j in plans[1]]


def test_a_ledger_behind_does_not_replace_live_supervisors(d, world):
    """The ablation ledger as it stood two waves back, in a state dir without their plans: the next wave's tags are those
    of wave 6, three of whose supervisors are up and one of whose pairs was cancelled (STOP in its state dir, no session).
    The launcher would kill the sessions and submit second jobs, and clear the STOP file: the call names the tags and
    stops before it writes a plan or runs the launcher. The same for a new ledger: the long variant does not copy the
    finished runs over the run dirs of the wave that continued them."""
    led = read(LEDGERS, "fkl_b3", "launched_ablation.json")
    late = [r for r in led["runs"] if r.endswith(("_rkl_lr8x", "_rkl_lr15x"))]
    with open(f"{d}/launched_ablation.json", "w") as f:
        json.dump({"runs": [r for r in led["runs"] if r not in late], "waves": led["waves"][:6]}, f)
    live = [f"chess-opd-b3lrw6-d{k}" for k in range(3)]
    world.sessions |= {f"rl-{t}" for t in live}
    for t in live + ["chess-opd-b3lrw6-g3", "chess-opd-b3longw0-d1"]:
        (world.sup / f"{t}-20261204").mkdir()
    (world.sup / "chess-opd-b3lrw6-g3-20261204" / "STOP").touch()
    before = files(d)
    with pytest.raises(SystemExit, match=f"^wave 6: {' '.join(live)} chess-opd-b3lrw6-g3 were launched before .*launched_ablation.json is behind its pods$"):
        W.main(["b3lr", "--state-dir", d, "--code-ref", CODE, "--launch"])
    assert len(late) == 12 and world.launched == [] and files(d) == before
    assert world.sessions >= {f"rl-{t}" for t in live} and os.path.exists(world.sup / "chess-opd-b3lrw6-g3-20261204" / "STOP")
    os.remove(f"{d}/launched_ablation.json")
    with pytest.raises(SystemExit, match="^wave 0: chess-opd-b3longw0-d1 were launched before"):
        W.main(["b3long", "--state-dir", d, "--code-ref", CODE, "--init", "--launch"])
    assert world.synced == [] and world.launched == [] and world.spawned == [] and not os.path.exists(f"{d}/plans")


# ---- the race of a wave's pairs ----

def test_the_race_of_a_waves_pairs(d, world, monkeypatch):
    """racer.py as a wave starts it: of each pair the copy that starts second is cancelled; a copy still being submitted
    (no job id) is waited for."""
    W.main(["b3rkl", "--state-dir", d, "--code-ref", CODE, "--init", "--launch"])
    g, dd = ([f"chess-opd-b3rklw0-{side}{k}" for k in range(3)] for side in "gd")
    assert R.decide(g[0], dd[0], (None, None, None, "/sup"), (None, None, None, "/sup"), set()) is None  # neither has started
    world.started(dd[0], "2026-12-04T21:00:00.000001")  # pair 0: both started, the dedicated copy first
    world.started(g[0], "2026-12-04T21:00:09.000001")
    world.up.add(g[1])  # pair 1: the borrowing copy's pod runs
    os.remove(world.sup / f"{g[2]}-20261204" / "launch.log")  # pair 2: the dedicated copy starts while the other is being submitted
    polls = []

    def sleep(seconds):
        polls.append(seconds)
        if len(polls) == 1:
            world.up.add(dd[2])
        elif len(polls) == 3:
            (world.sup / f"{g[2]}-20261204" / "launch.log").write_text("submitted job_id=job_late\n")

    monkeypatch.setattr(R.time, "sleep", sleep)
    R.main(world.spawned[0][4:])
    assert polls == [30] * 4 and world.cancelled == ["job_x1", "job_x4", "job_late"]
    assert sorted(t for t in g + dd if os.path.exists(world.sup / f"{t}-20261204" / "STOP")) == sorted([g[0], dd[1], g[2]])
    log = [x.split(" ", 1)[1] for x in open(f"{d}/race_chess-opd-b3rklw0.log").read().splitlines()]
    assert log == ["start, 3 pairs", f"cancel {g[0]} (job_x1): both started; keeping the earlier copy, {dd[0]} -> True",
                   f"cancel {dd[1]} (job_x4): {g[1]} started first -> True", f"cancel {g[2]} (job_late): {dd[2]} started first -> True", "all pairs decided"]


def newer_fstrings(src):
    """The lines of f-strings only Python 3.12 parses: the string's own quote, a backslash or a comment inside a field."""
    lines, quotes = [], []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.FSTRING_START:
            quote = tok.string.lstrip("rRfF")
            if any(q in quote for q in quotes):
                lines.append(tok.start[0])
            quotes.append(quote)
        elif tok.type == tokenize.FSTRING_END:
            quotes.pop()
        elif quotes and tok.type != tokenize.FSTRING_MIDDLE and (tok.type == tokenize.COMMENT or "\\" in tok.string or any(q in tok.string for q in quotes)):
            lines.append(tok.start[0])
    return lines


@pytest.mark.skipif(sys.version_info < (3, 12), reason="older interpreters refuse the newer syntax themselves")
@pytest.mark.parametrize("path", sorted(os.path.relpath(f, SYNTH) for f in glob.glob(os.path.join(SYNTH, "drivers", "*.py")) + glob.glob(os.path.join(SYNTH, "plans", "*.py")))
                         + ["files.py", "reports/curves.py"])
def test_the_drivers_run_on_python_3_10(path):
    """The devbox's python3 is 3.10: a watcher that needs 3.12 dies at once when started with it, and both copies of
    every pair run (a double quote inside a double-quoted f-string did that). Every driver, and what the drivers import."""
    assert newer_fstrings('LOG = f"race_{PREFIX.rstrip("-")}.log"\nOK = f"race_{PREFIX.rstrip(\'-\')}.log"\n') == [1]
    src = open(os.path.join(SYNTH, path)).read()
    ast.parse(src, feature_version=(3, 10))
    assert newer_fstrings(src) == []


def test_the_package_docstring_lists_every_driver():
    import drivers
    listed = re.findall(r"^  (\w+\.py) ", drivers.__doc__, re.M)
    assert sorted(listed) == sorted(set(os.listdir(os.path.join(SYNTH, "drivers"))) - {"__init__.py", "__pycache__"})
    launchers = [f for f in listed if '"--launch"' in open(os.path.join(SYNTH, "drivers", f)).read()]
    assert all(f[:-3] in re.search(r"^(.*) submit and cancel real jobs", drivers.__doc__, re.M).group(1) for f in launchers) and len(launchers) == 12


@pytest.mark.parametrize("mod", ["opd_waves", "pick_teachers"])
def test_import_does_nothing(mod, world, tmp_path, monkeypatch):
    """Importing a driver runs no command and writes nothing, the scripts only run under __main__, and none names a
    checkout: the synth dir is the file's own."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location(f"again_{mod}", os.path.join(SYNTH, "drivers", f"{mod}.py"))
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert world.calls == [] and world.spawned == [] and os.listdir(tmp_path) == ["supervisors"]
    src = open(os.path.join(SYNTH, "drivers", f"{mod}.py")).read()
    assert "/mnt/" not in src and "/home/" not in src and src.endswith('\n\nif __name__ == "__main__":\n    main()\n')


# ---- ledgers ----

def runs_in(path, x):
    """The runs a ledger file records, as its README row counts them."""
    if isinstance(x, list):  # one size's picks
        return len(x)
    if "continue" in x:  # the 500-step continuation: runs continued and runs started
        return len(x["continue"]) + len(x["fresh"])
    if "pods" in x:  # the sweep driver's state: the runs of its pods
        return len({r for pod in x["pods"].values() for r in pod["runs"]})
    return len(x["runs"]) if "runs" in x else sum(map(len, x.values()))  # a launch ledger; every size's picks


def test_ledgers_are_small_json_without_secrets_and_listed():
    """ledgers/README.md has one row per file, with the file's run count."""
    found = sorted(os.path.relpath(os.path.join(p, f), LEDGERS) for p, _, fs in os.walk(LEDGERS) for f in fs if f != "README.md")
    rows = dict(re.findall(r"^\| `([^`]+)` \|[^|]*\| ([\d,]+) ", open(os.path.join(LEDGERS, "README.md")).read(), re.M))
    assert sorted(rows) == found and len(found) == 18
    for f in found:
        raw = open(os.path.join(LEDGERS, f)).read()
        assert len(raw) < 2 ** 20 and not re.search(r"hf_[A-Za-z0-9]{20,}|wandb_v1_|AKIA|sk-[A-Za-z0-9]{16,}|ghp_|PRIVATE KEY", raw), f
        assert "/mnt/" not in raw and "/home/" not in raw, f  # no devbox path: they hold a login
        assert runs_in(f, json.loads(raw)) == int(rows[f].replace(",", "")), f


# ---- rnd_opd ----

def rnd_ladder(tmp_path, complete=("50m", "100m", "200m")):
    """A rounded-law ladder's ledger with one B1 run per size (32 rollouts per update), and the mirror of their records:
    validations before RL and at 4,096, 8,192 and 16,384 rollouts, the `complete` sizes finished."""
    name = lambda size: RSP.rnd_name(size, "b1", 2, 8e-5)
    rows = [{"run": name(size), "size": size, "B": 32, "lr": 8e-5, "budget": 2 ** 14, "share": 0.5} for size in RSP.BAND_LRS]
    ledger = tmp_path / "rnd_ladder.json"
    ledger.write_text(json.dumps({"code": CODE, "bands": ["b1"], "pods": [
        {"tag": "chess-rnd-b1-p0", "band": "b1", "gpus": 4, "rows": rows, "launched": "2026-12-14 06:32 UTC"}]}))
    for size in RSP.BAND_LRS:
        fake_run(tmp_path / "cache" / "chess_rlm_b1" / "rls", name(size), [[0, 0.3], [32, 0.4], [64, 0.5], [128, 0.6]],
                 [[0, 0.0], [32, 3000.0], [64, 6000.0], [128, 12000.0]], "max_steps" if size in complete else None)
    return str(ledger), name


def test_rnd_opd_job_is_the_rkl4x_recipe():
    j = RO.job("b2", "100m", RSP.rnd_name("100m", "b2", 32, 5.66e-5), 524288, "50m", 1000)
    run = "runs/chess_rlm_b2/opd/opd_rndb2_100m_b32x4_lr5.66e-05_r00524288_to_50m_rkl4x_s1000"
    ckpt = "runs/chess_rlm_b2/rls/100m_rnd_B2_b32x4_n16_lr5.66e-05_lv/ckpts/r00524288"
    assert j == {"run": run, "done": "COMPLETE.json", "inputs": ["chess/bases/cot410tpp_rnd_50m@1875", ckpt], "share": 1.0, "gpus": 1, "cmds": [[
        "fastrl.py", "--base", "chess/bases/cot410tpp_rnd_50m@1875", "--teacher", ckpt, "--data", "data/chess_rlm_b2", "--out", run,
        "--batch", "128", "--minibatches", "1", "--n", "1", "--micro", "8", "--lr", "0.000452", "--seed", "0", "--steps", "1000",
        "--val-rollouts", "3200", "--val-n", "32", "--save-val-ckpts", "--warmup-updates", "10", "--patience", "1000000", "--collapse", "0.5",
        "--fast", "--decode-mem-gb", "7", "--distill-loss", "rkl", "--wandb-project", "synth-chess-opd", "--wandb-id", run.rsplit("/", 1)[1]]]}
    base = RO.job("b1", "200m", "BASE", 0, "20m", 500)  # a size's base as the teacher; the 20m at 4 x 1.6e-4
    c = base["cmds"][0]
    assert base["run"].endswith("/opd_rndb1_200m_base_to_20m_rkl4x_s500") and base["inputs"] == ["chess/bases/cot410tpp_rnd_20m@1875", "chess/bases/cot410tpp_rnd_200m@1875"]
    assert c[c.index("--lr") + 1] == "0.00064" and c[c.index("--teacher") + 1] == "chess/bases/cot410tpp_rnd_200m@1875" and c[c.index("--micro") + 1] == "16"
    small = RO.job("b1", "200m", "BASE", 0, "20m", 500, 32)  # at 32 prompts a step: 2 x 1.6e-4, still a validation every 25 steps
    c8 = small["cmds"][0]
    assert small["run"].endswith("/opd_rndb1_200m_base_to_20m_rkl2x_mb32_s500") and c8[c8.index("--wandb-id") + 1] == "opd_rndb1_200m_base_to_20m_rkl2x_mb32_s500"
    assert (c8[c8.index("--batch") + 1], c8[c8.index("--val-rollouts") + 1], c8[c8.index("--lr") + 1]) == ("32", "800", "0.00032")
    assert [x for x, y in zip(c, c8) if x != y] == [base["run"], "128", "0.00064", "3200", "opd_rndb1_200m_base_to_20m_rkl4x_s500"]  # nothing else differs
    c16 = RO.job("b2", "200m", "BASE", 0, "50m", 500, 16)["cmds"][0]  # the 50m at 16 prompts: 2 x 1.13e-4
    assert (c16[c16.index("--lr") + 1], c16[c16.index("--wandb-id") + 1]) == ("0.000226", "opd_rndb2_200m_base_to_50m_rkl2x_mb16_s500")
    c100 = RO.job("b2", "200m", "BASE", 0, "100m", 500, 8)["cmds"][0]  # the 100m at 8 prompts: 0.25 x 1.13e-4
    assert (c100[c100.index("--lr") + 1], c100[c100.index("--wandb-id") + 1]) == ("2.825e-05", "opd_rndb2_200m_base_to_100m_rkl0.25x_mb8_s500")


def test_rnd_opd_matched_pairs_use_the_start_matched_bases(d, world, tmp_path, capsys):
    """--matched: the teachers are the start-matched ladder's runs and bases, the students the start-matched bases (the
    20m's its rounded-law base); pairs opd_rndfkl<band>_..., pods chess-rndfklopd-<band>-g<k>; the recipe is unchanged."""
    run = "100m_rndfkl_B3_b32x4_n16_lr5.66e-05_lv"
    j, own = RO.job("b3", "100m", run, 524288, "50m", 1000, kind="rndfkl"), RO.job("b3", "100m", run.replace("_rndfkl_", "_rnd_"), 524288, "50m", 1000)
    name, ckpt = "opd_rndfklb3_100m_b32x4_lr5.66e-05_r00524288_to_50m_rkl4x_s1000", f"runs/chess_rlm_b3/rls/{run}/ckpts/r00524288"
    assert j["run"] == f"runs/chess_rlm_b3/opd/{name}" and j["inputs"] == ["chess/bases/fklrnd20m_50m", ckpt]
    assert [x for x, y in zip(j["cmds"][0], own["cmds"][0]) if x != y] == ["chess/bases/fklrnd20m_50m", ckpt, j["run"], name]  # nothing else differs
    base = RO.job("b3", "200m", "BASE", 0, "20m", 500, 32, kind="rndfkl")  # the 200m's student of the 20m into the 20m's own base
    assert base["run"].endswith("/opd_rndfklb3_200m_base_to_20m_rkl2x_mb32_s500") and base["inputs"] == ["chess/bases/cot410tpp_rnd_20m@1875", "chess/bases/fklrnd20m_200m"]
    # a pass: the matched ladder's ledger (one run per teacher size, all complete) and its own state dir
    name = lambda size: f"{size}_rndfkl_B3_b2x4_n16_lr8e-05_lv"
    rows = [{"run": name(size), "size": size, "B": 32, "lr": 8e-5, "budget": 2 ** 14, "share": 1.0} for size in RSP.RNDFKL_SIZES]
    ladder = tmp_path / "rnd_ladder.json"
    ladder.write_text(json.dumps({"code": CODE, "bands": ["b3"], "solo": True, "matched": True, "pods": [
        {"tag": "chess-rndfkl-b3-p0", "band": "b3", "gpus": 3, "rows": rows, "launched": "2026-12-15 20:00 UTC"}]}))
    for size in RSP.RNDFKL_SIZES:
        fake_run(tmp_path / "cache" / "chess_rlm_b3" / "rls", name(size), [[0, 0.1], [32, 0.2], [64, 0.3], [128, 0.4]],
                 [[0, 0.0], [32, 3000.0], [64, 6000.0], [128, 12000.0]], "max_steps")
    args = ["--state-dir", d, "--code-ref", CODE, "--ladder", str(ladder), "--cache", str(tmp_path / "cache"), "--bands", "b3"]
    with pytest.raises(SystemExit):
        RO.main(args)  # a start-matched ladder's ledger needs --matched (and a rounded-law ladder's refuses it)
    capsys.readouterr()
    RO.main(args + ["--matched", "--launch"])
    assert [(src, more[-1]) for src, _, more, _ in world.synced[:2]] == [
        (f"{paths.S3}/runs/chess_rlm_b3/rls", "*_rndfkl_B3_*/COMPLETE.json"), (f"{paths.S3}/runs/chess_rlm_b3/opd", "opd_rndfklb3_*/COMPLETE.json")]
    ledger = json.load(open(f"{d}/rnd_opd.json"))
    rls = tmp_path / "cache" / "chess_rlm_b3" / "rls"
    want = {f"{RO.pair('b3', t, r_, r, s, mb, 'rndfkl')}_s500" for t, students in RO.STUDENTS.items()
            for r_, r, *_, ok in T.picks([name(t)], rls, RSP.RND_FIRST[t], RSP.RND_LOW) if ok for s in students for mb in RO.mbs(t, r_, s)}
    assert set(ledger["runs"]) == want and all(w.startswith("opd_rndfklb3_") for w in want)
    assert [x["TAG"] for x in world.launched] == [f"chess-rndfklopd-b3-g{k}" for k in range(len(ledger["pods"]))]
    inputs = {i for p in ledger["pods"] for j_ in json.load(open(f"{d}/plans/{p['tag']}.json"))["jobs"] for i in j_["inputs"]}
    assert {i for i in inputs if i.startswith("chess/bases/")} == {"chess/bases/cot410tpp_rnd_20m@1875", *(f"chess/bases/fklrnd20m_{s}" for s in RSP.RNDFKL_SIZES)}
    assert all("_rndfkl_B3_" in i for i in inputs if i.startswith("runs/"))


def test_rnd_opd_batches():
    """mbs: 128 prompts a step for every pair; from a base teacher or a teacher of its size's two smallest RL batches (in
    compute the 20m's RL at 32 or 64 rollouts an update) the student's own smallest RL batch as well."""
    cell = lambda size, p, n=16: RSP.rnd_name(size, "b1", p, 8e-5).replace("_n16_", f"_n{n}_")
    least = {"20m": 32, "50m": 16, "100m": 8}  # no student below its own smallest RL batch
    assert all(RO.mbs(t, "BASE", s) == (128, least[s]) for t, students in RO.STUDENTS.items() for s in students)
    small = {"50m": [cell("50m", 1), cell("50m", 2)], "100m": [cell("100m", 1, 8), cell("100m", 1)], "200m": [cell("200m", 1, 4), cell("200m", 1, 8)]}
    for t, runs in small.items():  # the 50m at 16 or 32 rollouts an update, the 100m at 8 or 16, the 200m at 4 or 8
        assert [RO.mbs(t, run, s) for run in runs for s in RO.STUDENTS[t]] == [(128, least[s]) for _ in runs for s in RO.STUDENTS[t]]
    large = [("50m", cell("50m", 4)), ("100m", cell("100m", 2)), ("200m", cell("200m", 1)), ("200m", cell("200m", 256))]  # the next batch up, and the largest
    assert all(RO.mbs(t, run, s) == (128,) for t, run in large for s in RO.STUDENTS[t])
    assert cell("200m", 1, 4) == RSP.rnd_small_name("200m", "b1", 4, 8e-5) and cell("50m", 1) == RSP.rnd_small_name("50m", "b1", 16, 8e-5)
    assert RO.pair("b1", "200m", cell("200m", 1, 4), 1024, "100m", 8) == "opd_rndb1_200m_b1x4n4_lr8e-05_r00001024_to_100m_rkl0.25x_mb8"
    assert RO.pair("b1", "50m", cell("50m", 1), 4096, "20m", 32) == "opd_rndb1_50m_b1x4_lr8e-05_r00004096_to_20m_rkl2x_mb32"
    assert RO.pair("b1", "100m", "BASE", 0, "50m", 16) == "opd_rndb1_100m_base_to_50m_rkl2x_mb16"
    assert [RO.rate(s, mb) for s, mb in (("20m", 128), ("100m", 128), ("20m", 32), ("50m", 16), ("100m", 8))] == [4, 4, 2, 2, 0.25]
    assert RO.pair("b1", "200m", cell("200m", 1, 4), 1024, "100m", 128) == RO.pair("b1", "200m", cell("200m", 1, 4), 1024, "100m")


def test_rnd_opd_stages(tmp_path):
    """A pair's first stage; then the next one only once the last launched stage is complete with a late best, up to 2,000."""
    root, stem = tmp_path / "opd", "opd_rndb1_50m_base_to_20m_rkl4x"
    assert RO.due(root, stem, set()) == 500 and RO.due(root, stem, {f"{stem}_s500"}) is None  # launched, no record yet
    fake_run(root, f"{stem}_s500", [[0, 0.3], [475, 0.5]], best_step=475)
    assert RO.due(root, stem, {f"{stem}_s500"}) is None  # still running
    fake_run(root, f"{stem}_s500", [[0, 0.3], [475, 0.5]], complete="max_steps", best_step=300)
    assert RO.due(root, stem, {f"{stem}_s500"}) is None  # complete, its best 200 steps before the end: the pair is finished
    fake_run(root, f"{stem}_s500", [[0, 0.3], [475, 0.5]], complete="max_steps", best_step=325)
    assert RO.due(root, stem, {f"{stem}_s500"}) == 1000 and RO.due(root, stem, {f"{stem}_s500", f"{stem}_s1000"}) is None
    fake_run(root, f"{stem}_s2000", [[0, 0.3], [2000, 0.5]], complete="max_steps", best_step=2000)
    assert RO.due(root, stem, {f"{stem}_s{s}" for s in (500, 1000, 1500, 2000)}) is None  # 2,000 steps is the end


def test_rnd_opd_passes(d, world, tmp_path, capsys):
    ladder, name = rnd_ladder(tmp_path, complete=("50m", "100m"))
    cache = str(tmp_path / "cache")
    args = ["--state-dir", d, "--code-ref", CODE, "--ladder", ladder, "--cache", cache, "--bands", "b1"]
    RO.main(args)  # a dry pass mirrors the records, prints the runs due and writes nothing
    assert os.listdir(d) == [] and not world.launched and "would launch" in capsys.readouterr().out
    assert [(src, more[-1]) for src, _, more, _ in world.synced] == [
        (f"{paths.S3}/runs/chess_rlm_b1/rls", "*_rnd_B1_*/COMPLETE.json"), (f"{paths.S3}/runs/chess_rlm_b1/opd", "opd_rndb1_*/COMPLETE.json")]
    # the 50m's and 100m's picks are all final (their runs are complete); the 200m's run is not: its last validation's bin is open
    rls = tmp_path / "cache" / "chess_rlm_b1" / "rls"
    final = {t: [(run, r) for run, r, *_, ok in T.picks([name(t)], rls, RSP.RND_FIRST[t], RSP.RND_LOW) if ok] for t in RO.STUDENTS}
    assert [r for _, r in final["50m"]] == [r for _, r in final["100m"]] == [0, 4096, 8192, 16384] and [r for _, r in final["200m"]] == [0, 4096, 8192]
    # every pair at 128 prompts a step; the base teachers at the student's smallest batch as well; the 50m's run is at 32
    # rollouts an update, one of its two smallest batches, so its checkpoints go into the 20m at 32 as well (the 100m's and
    # 200m's at 32 are not small)
    want = {f"{RO.pair('b1', t, run, r, s, mb)}_s500" for t, students in RO.STUDENTS.items() for run, r in final[t] for s in students
            for mb in RO.mbs(t, run, s)}
    assert len(want) == (4 + 4) + (8 + 2) + (9 + 3) and [sum(f"_mb{mb}_" in w for w in want) for mb in (32, 16, 8)] == [4 + 1 + 1, 1 + 1, 1]
    RO.main(args + ["--no-sync", "--batches", "128"])  # --batches holds the other batches' runs back
    out = capsys.readouterr().out
    assert "b1: 21 runs due" in out and "_mb" not in out
    # the equal ladders: a 200m run at 4,096 rollouts per update is in the ladder as launched, but is no teacher (not planned: it
    # neither adds picks nor, unfinished as it is here, holds the 200m's bins open)
    wide = json.load(open(ladder))
    wide["pods"][0]["rows"].append({"run": RSP.rnd_name("200m", "b1", 256, 4e-5), "size": "200m", "B": 4096, "lr": 4e-5, "budget": 2 ** 20, "share": 1.0})
    (tmp_path / "wide.json").write_text(json.dumps(wide))
    RO.main(["--state-dir", d, "--code-ref", CODE, "--ladder", str(tmp_path / "wide.json"), "--cache", cache, "--bands", "b1", "--no-sync", "--batches", "128"])
    assert "b1: 21 runs due" in capsys.readouterr().out
    world.sessions.add("rl-chess-rnd-b1-p0")  # the ladder's pod holds 4 GPUs: with a cap of 6, two one-GPU pods
    RO.main(args + ["--cap", "6", "--launch"])
    ledger = json.load(open(f"{d}/rnd_opd.json"))
    assert [x["TAG"] for x in world.launched] == ["chess-rndopd-b1-g0", "chess-rndopd-b1-g1"] == [p["tag"] for p in ledger["pods"]]
    assert all((x["GPUS"], x["ALLOW_BORROWING"], x["CODE_REF"]) == ("1", "true", CODE) for x in world.launched)
    plans = [json.load(open(f"{d}/plans/{p['tag']}.json")) for p in ledger["pods"]]
    assert all(pl["data"] == ["chess_rlm_b1"] and sum(j["share"] for j in pl["jobs"]) == pytest.approx(1) for pl in plans)
    first = {j["run"].rsplit("/", 1)[1] for pl in plans for j in pl["jobs"]}
    assert first == set(ledger["runs"]) < want and [json.loads(l) for l in open(f"{d}/rnd_opd_pods.jsonl")] == [{"tag": p["tag"], "gpus": 1} for p in ledger["pods"]]
    world.sessions |= {"rl-chess-rndopd-b1-g0", "rl-chess-rndopd-b1-g1"}  # both up: the cap of 6 is reached
    RO.main(args + ["--cap", "6", "--dedicated", "1", "--launch"])  # so one more pod, on dedicated capacity: no borrowing, not in the borrowed pods' file
    ledger = json.load(open(f"{d}/rnd_opd.json"))
    assert [(x["TAG"], x["ALLOW_BORROWING"]) for x in world.launched[2:]] == [("chess-rndopd-b1-g2", "false")]
    assert [p.get("borrow", True) for p in ledger["pods"]] == [True, True, False] and len(open(f"{d}/rnd_opd_pods.jsonl").readlines()) == 2
    world.sessions.add("rl-chess-rndopd-b1-g2")
    capsys.readouterr()
    RO.main(args + ["--cap", "6", "--dedicated", "1", "--launch"])  # both pools are full
    assert len(world.launched) == 3 and "6 of 6 GPUs in use, 1 of 1 dedicated" in capsys.readouterr().out
    world.sessions -= {"rl-chess-rndopd-b1-g0", "rl-chess-rndopd-b1-g1", "rl-chess-rndopd-b1-g2"}
    RO.main(args + ["--launch"])  # no cap in the way: the rest, and nothing twice
    ledger = json.load(open(f"{d}/rnd_opd.json"))
    assert set(ledger["runs"]) == want and len(ledger["runs"]) == sum(len(json.load(open(f"{d}/plans/{p['tag']}.json"))["jobs"]) for p in ledger["pods"])
    n = len(world.launched)
    RO.main(args + ["--launch"])
    assert len(world.launched) == n
    # a finished stage whose best is in its last 200 steps continues: its run dir is copied, then one more pod
    stem = RO.pair("b1", "50m", "BASE", 0, "20m")
    fake_run(tmp_path / "cache" / "chess_rlm_b1" / "opd", f"{stem}_s500", [[0, 0.3], [500, 0.5]], complete="max_steps", best_step=500)
    world.synced.clear()
    RO.main(args + ["--no-sync", "--launch"])
    opd = f"{paths.S3}/runs/chess_rlm_b1/opd"
    assert world.synced == [(f"{opd}/{stem}_s500", f"{opd}/{stem}_s1000", ["--exclude", "COMPLETE.json", "--exclude", "wandb/*", "--exclude", "job.log",
                                                                           "--exclude", "ckpts/*"], "ml-worker")]
    last = json.load(open(f"{d}/plans/{world.launched[-1]['TAG']}.json"))["jobs"]
    assert len(world.launched) == n + 1 and [j["run"].rsplit("/", 1)[1] for j in last] == [f"{stem}_s1000"] and last[0]["share"] == 1
    with pytest.raises(SystemExit, match="was launched at code"):
        RO.main(["--state-dir", d, "--code-ref", "ffff0000", "--ladder", ladder, "--cache", cache, "--launch"])



def test_rnd_opd_reruns(d, world, tmp_path, capsys):
    """--rerun: the teachers are picked from the ladder with each rerun in its first run's place. A rerun's checkpoint,
    and a first run's that the rerun made the best of its bin, are distilled under the reruns' word with fastrl
    --keep-pad; a pick that is still the checkpoint it was (--earlier: the first distillations' ledger) is not launched
    again; a rerun that still trains holds its last bin open; the rerun's pod counts towards the cap once."""
    cache, rls = str(tmp_path / "cache"), tmp_path / "cache" / "chess_rlm_b2" / "rls"
    x, y, z = RSP.rnd_name("50m", "b2", 2, 8e-5), RSP.rnd_name("50m", "b2", 4, 8e-5), RSP.rnd_name("100m", "b2", 2, 8e-5)
    y2 = y.replace("_rnd_", "_rndkp_")
    row = lambda run, size, B, **kw: {"run": run, "size": size, "B": B, "lr": 8e-5, "budget": 2 ** 15, "share": 0.5, **kw}
    ladder = tmp_path / "rnd_ladder.json"
    ladder.write_text(json.dumps({"code": CODE, "bands": ["b2"], "pods": [{"tag": "chess-rnd-b2-p0", "band": "b2", "gpus": 4, "launched": "2026-12-14 06:32 UTC",
                                                                         "rows": [row(x, "50m", 32), row(y, "50m", 64), row(z, "100m", 32)]}]}))
    kp = tmp_path / "kp.json"
    kp.write_text(json.dumps({"code": CODE, "bands": ["b2"], "solo": True, "rerun": [y], "tag": "chess-rndkp", "pods": [
        {"tag": "chess-rndkp-b2-p0", "band": "b2", "gpus": 2, "launched": "2026-12-16 18:18 UTC", "rows": [row(y2, "50m", 64, of=y)]}]}))
    # validations before RL and at 4,096 ... 32,768 rollouts (x and z: 128 rollouts a step; y: 256)
    at = lambda per: [0] + [r // per for r in (4096, 8192, 16384, 32768)]
    run = lambda name, per, scores, tf, complete="max_steps": fake_run(rls, name, [[s, v] for s, v in zip(at(per), scores)],
                                                                      [[s, t] for s, t in zip(at(per), [0.0, *tf])], complete)
    run(x, 128, [.30, .40, .50, .60, .70], [3000.0, 6000.0, 12000.0, 24000.0])
    run(y, 256, [.30, .45, .56, .66, .76], [3500.0, 7000.0, 14000.0, 28000.0])  # the best of every bin, and the first checkpoint
    run(z, 128, [.30, .40, .50, .60, .70], [3000.0, 6000.0, 12000.0, 24000.0])
    run(y2, 256, [.30, .45, .30, .40, .95], [3500.0, 7000.0, 14000.0, 28000.0], complete=None)  # the rerun dips, then ends on top; still training
    d0 = str(tmp_path / "first")
    os.makedirs(d0)
    args = lambda state: ["--state-dir", state, "--code-ref", CODE, "--ladder", str(ladder), "--cache", cache, "--bands", "b2"]
    RO.main(args(d0) + ["--launch"])  # the first distillations: from the ladder as it was
    before = json.load(open(f"{d0}/rnd_opd.json"))["runs"]
    assert {f"opd_rndb2_50m_b4x4_lr8e-05_r{r:08d}_to_20m_rkl4x_s500" for r in (4096, 8192, 16384, 32768)} < set(before) and not any("_b2x4_" in n and "_50m_b" in n for n in before)
    n0 = len(world.launched)
    for bad in (["--earlier", f"{d0}/rnd_opd.json"], ["--rerun", str(ladder)], ["--rerun", str(kp), "--matched"]):
        with pytest.raises(SystemExit):
            RO.main(args(d) + bad)  # --earlier is --rerun's; --rerun takes rerun ledgers of the ladder's kind
    capsys.readouterr()
    world.synced.clear()
    redo = args(d) + ["--rerun", str(kp), "--earlier", f"{d0}/rnd_opd.json"]
    RO.main(redo + ["--launch"])
    assert [(src, [m for m in more if m.endswith("/best.json")]) for src, _, more, _ in world.synced[:2]] == [
        (f"{paths.S3}/runs/chess_rlm_b2/rls", ["*_rnd_B2_*/best.json", "*_rndkp_B2_*/best.json"]),
        (f"{paths.S3}/runs/chess_rlm_b2/opd", ["opd_rndb2_*/best.json", "opd_rndkpb2_*/best.json"])]
    ledger = json.load(open(f"{d}/rnd_opd.json"))
    # the rerun's first checkpoint; the first run x's checkpoints at 8,192 and 16,384, now the best of their bins (x is at
    # one of the 50m's two smallest batches: into the 20m at 32 prompts as well); the rerun's last bin is still open
    stem = lambda run_, r, mb=128: RO.pair("b2", "50m", run_, r, "20m", mb, "rndkp")
    want = {f"{stem(y2, 4096)}_s500", *(f"{stem(x, r, mb)}_s500" for r in (8192, 16384) for mb in (128, 32))}
    assert set(ledger["runs"]) == want and stem(y2, 4096) == "opd_rndkpb2_50m_b4x4_lr8e-05_r00004096_to_20m_rkl4x"
    assert stem(x, 8192, 32) == "opd_rndkpb2_50m_b2x4_lr8e-05_r00008192_to_20m_rkl2x_mb32"
    assert [e["TAG"] for e in world.launched[n0:]] == [f"chess-rndkpopd-b2-g{k}" for k in range(len(ledger["pods"]))]
    jobs = {j["run"].rsplit("/", 1)[1]: j for p in ledger["pods"] for j in json.load(open(f"{d}/plans/{p['tag']}.json"))["jobs"]}
    assert set(jobs) == want and all(j["cmds"][0][-1] == "--keep-pad" for j in jobs.values())
    assert arg(jobs[f"{stem(y2, 4096)}_s500"], "--teacher") == f"runs/chess_rlm_b2/rls/{y2}/ckpts/r00004096"
    assert arg(jobs[f"{stem(x, 8192)}_s500"], "--teacher") == f"runs/chess_rlm_b2/rls/{x}/ckpts/r00008192"
    first = RO.job("b2", "50m", x, 8192, "20m", 500)["cmds"][0]  # but for its name and the flag, the first distillations' recipe
    again = jobs[f"{stem(x, 8192)}_s500"]["cmds"][0]
    assert again[:-1] == [c.replace("opd_rndb2_", "opd_rndkpb2_") for c in first]
    # nothing from the base, from the 100m (no rerun: its picks are the checkpoints they were) or from the rerun's cell's first run
    assert not any("_base_" in n or "_100m_" in n for n in want) and all(f"{RO.pair('b2', '100m', 'BASE', 0, s)}_s500" in before for s in ("20m", "50m"))
    n1 = len(world.launched)
    RO.main(redo + ["--no-sync", "--launch"])
    assert len(world.launched) == n1  # nothing twice
    run(y2, 256, [.30, .45, .30, .40, .95], [3500.0, 7000.0, 14000.0, 28000.0])  # the rerun is complete: its last checkpoint is the last bin's pick
    RO.main(redo + ["--no-sync", "--launch"])
    ledger = json.load(open(f"{d}/rnd_opd.json"))
    assert set(ledger["runs"]) == want | {f"{stem(y2, 32768)}_s500"} and len(world.launched) == n1 + 1
    # the cap: the rerun's pod is in the ladder with reruns and in its own --also file, and counts once
    world.sessions.clear()
    world.sessions.add("rl-chess-rndkp-b2-p0")
    also = tmp_path / "ladder_kp.jsonl"
    also.write_text(json.dumps({"tag": "chess-rndkp-b2-p0", "gpus": 2}) + "\n")
    capsys.readouterr()
    RO.main(redo + ["--no-sync", "--also", str(also)])
    assert "b2: 0 runs due (0 continuations); 2 of 32 GPUs in use" in capsys.readouterr().out




def test_picks_from_an_earlier_first_checkpoint(tmp_path):
    """picks(first, low): the 200m's first checkpoint at 1,024 rollouts and bins from 1.25k TFLOPs, from a small-batch run
    (one prompt, a group of 4: 16 rollouts a step) that validates early; the default rule sees none of it below 4,096."""
    name = RSP.rnd_small_name("200m", "b1", 4, 4e-5)
    at = [0, 1024, 1536, 2048, 3072, 4096, 8192]  # rollouts; 1.4 TFLOPs a rollout
    fake_run(tmp_path, name, [[r // 16, 0.5 + r / 1e5] for r in at], [[r // 16, 1.4 * r] for r in at], "max_steps")
    early = T.picks([name], tmp_path, RSP.RND_FIRST["200m"], RSP.RND_LOW)
    assert [(run, r, final) for run, r, _, _, final in early] == [("BASE", 0, True), (name, 1024, True), (name, 1536, True), (name, 3072, True),
                                                                 (name, 4096, True), (name, 8192, True)]
    assert [r for _, r, *_ in T.picks([name], tmp_path)] == [0, 4096, 8192]
    assert RO.pair("b1", "200m", name, 1024, "20m") == "opd_rndb1_200m_b1x4n4_lr4e-05_r00001024_to_20m_rkl4x"


def t5_ladder(tmp_path, complete=("20m", "50m", "100m")):
    """A 500-token ladder's ledger with one B2 run per size at its smallest batch of 16-sample groups (32 rollouts per
    update for the 10m and 20m, 16 for the 50m and 100m), and the mirror of their records: validations before RL and at
    2,048 to 16,384 rollouts, the `complete` sizes finished."""
    batch = {"10m": 32, "20m": 32, "50m": 16, "100m": 16}
    name = lambda size: RSP.t5_name(size, "b2", batch[size], RSP.T5_LRS[size][0])
    rows = [{"run": name(size), "size": size, "B": batch[size], "lr": RSP.T5_LRS[size][0], "budget": 2 ** 14 * batch[size], "share": 1.0} for size in RSP.T5_LRS]
    ledger = tmp_path / "t5_ladder.json"
    ledger.write_text(json.dumps({"code": CODE, "bands": ["b2"], "pods": [
        {"tag": "chess-t5-b2-p0", "band": "b2", "gpus": 4, "rows": rows, "launched": "2026-12-21 02:20 UTC"}]}))
    for size in RSP.T5_LRS:
        per = 4 * batch[size]  # rollouts a step
        at = [0] + [r // per for r in (2048, 4096, 8192, 16384)]
        fake_run(tmp_path / "cache" / "chess_rl5_b2" / "rls", name(size), [[st, 0.3 + 0.05 * i] for i, st in enumerate(at)],
                 [[st, 1500.0 * 2 ** i if i else 0.0] for i, st in enumerate(at)], "max_steps" if size in complete else None)
    return str(ledger), name


def test_rnd_opd_t5_job_and_batches():
    """--t5's pairs: the 500-token bases and data, the 10m a student at the 20m's rate and memory; the smaller batch is
    32 prompts into the 10m and the 20m, 16 into the 50m, at 2x, from a base teacher or a teacher at its size's two
    smallest RL batches (the 20m at 16 or 32 rollouts an update, the 50m at 8 or 16, the 100m at 4 or 8)."""
    j = RO.job("b3", "100m", RSP.t5_name("100m", "b3", 1024, 5.66e-5), 524288, "10m", 1000, kind="t5")
    run = "runs/chess_rl5_b3/opd/opd_t5b3_100m_b64x4_lr5.66e-05_r00524288_to_10m_rkl4x_s1000"
    ckpt = "runs/chess_rl5_b3/rls/100m_t5_B3_b64x4_n16_lr5.66e-05_lv/ckpts/r00524288"
    c = j["cmds"][0]
    assert (j["run"], j["inputs"]) == (run, ["chess/bases/cot320k4x2_10m@10000", ckpt]) and arg(j, "--data") == "data/chess_rl5_b3"
    assert (arg(j, "--lr"), arg(j, "--micro"), arg(j, "--batch"), arg(j, "--teacher")) == ("0.00064", "16", "128", ckpt) and "--keep-pad" not in c
    twenty = RO.job("b3", "100m", RSP.t5_name("100m", "b3", 1024, 5.66e-5), 524288, "20m", 1000, kind="t5")["cmds"][0]
    assert [x for x, y in zip(c, twenty) if x != y] == ["chess/bases/cot320k4x2_10m@10000", run, run.rsplit("/", 1)[1]]  # the 20m's recipe, to the letter
    base = RO.job("b1", "20m", "BASE", 0, "10m", 500, 32, kind="t5")
    assert base["run"].endswith("/opd_t5b1_20m_base_to_10m_rkl2x_mb32_s500") and base["inputs"] == ["chess/bases/cot320k4x2_10m@10000", "chess/bases/cot320k4x2_20m@10000"]
    assert arg(base, "--lr") == "0.00032" and arg(RO.job("b1", "100m", "BASE", 0, "50m", 500, 16, kind="t5"), "--lr") == "0.000226"
    n = lambda size, b: RSP.t5_name(size, "b1", b, RSP.T5_LRS[size][0])
    assert RO.mbs("20m", "BASE", "10m", "t5") == (128, 32) and RO.mbs("100m", "BASE", "20m", "t5") == (128, 32) and RO.mbs("100m", "BASE", "50m", "t5") == (128, 16)
    assert [RO.mbs("20m", n("20m", b), "10m", "t5") for b in (16, 32, 64)] == [(128, 32), (128, 32), (128,)]
    assert [RO.mbs("50m", n("50m", b), "20m", "t5") for b in (8, 16, 32)] == [(128, 32), (128, 32), (128,)]
    assert [RO.mbs("100m", n("100m", b), "50m", "t5") for b in (4, 8, 16)] == [(128, 16), (128, 16), (128,)]
    assert RO.mbs("50m", RSP.rnd_name("50m", "b1", 2, 8e-5), "20m") == (128, 32) and RO.mbs("100m", "BASE", "50m") == (128, 16)  # the rounded-law rule is as it was
    assert RO.job("b2", "200m", "BASE", 0, "50m", 500)["inputs"] == ["chess/bases/cot410tpp_rnd_50m@1875", "chess/bases/cot410tpp_rnd_200m@1875"]


def test_rnd_opd_t5_matched_passes(d, world, tmp_path, capsys):
    """--t5 --matched on a start-matched 500-token ladder's ledger: the picks of its 20m, 50m and 100m runs
    (<size>_t5m_<BAND>_...) and their start-matched bases as teachers, into the start-matched bases of the smaller
    sizes and the 10m's own base; the 500-token recipe and batches; pairs opd_t5m<band>_..., pods chess-t5mopd-...;
    the flags must fit the ledger."""
    batch = {"20m": 32, "50m": 16, "100m": 16}
    name = lambda size: RSP.t5_name(size, "b3", batch[size], RSP.T5_LRS[size][0]).replace("_t5_", "_t5m_")
    rows = [{"run": name(size), "size": size, "B": batch[size], "lr": RSP.T5_LRS[size][0], "budget": 2 ** 14 * batch[size], "share": 1.0} for size in batch]
    ladder = tmp_path / "t5_ladder.json"
    ladder.write_text(json.dumps({"code": CODE, "bands": ["b3"], "matched": True, "pods": [
        {"tag": "chess-t5m-b3-p0", "band": "b3", "gpus": 4, "rows": rows, "launched": "2026-12-21 21:30 UTC"}]}))
    for size in batch:
        at = [0] + [r // (4 * batch[size]) for r in (2048, 4096, 8192, 16384)]
        fake_run(tmp_path / "cache" / "chess_rl5_b3" / "rls", name(size), [[st, 0.15 + 0.02 * i] for i, st in enumerate(at)],
                 [[st, 1500.0 * 2 ** i if i else 0.0] for i, st in enumerate(at)], "max_steps")
    cache = str(tmp_path / "cache")
    args = ["--state-dir", d, "--code-ref", CODE, "--ladder", str(ladder), "--cache", cache, "--t5", "--matched", "--bands", "b3"]
    RO.main(args)
    assert os.listdir(d) == [] and not world.launched and "would launch" in capsys.readouterr().out
    assert [(src, more[-1]) for src, _, more, _ in world.synced] == [
        (f"{paths.S3}/runs/chess_rl5_b3/rls", "*_t5m_B3_*/COMPLETE.json"), (f"{paths.S3}/runs/chess_rl5_b3/opd", "opd_t5mb3_*/COMPLETE.json")]
    rls = tmp_path / "cache" / "chess_rl5_b3" / "rls"
    final = {t: [(run, r) for run, r, *_, ok in T.picks([name(t)], rls, RSP.T5_FIRST[t], RSP.RND_LOW) if ok] for t in RO.T5_STUDENTS}
    want = {f"{RO.pair('b3', t, run, r, s, mb, 't5m')}_s500" for t, students in RO.T5_STUDENTS.items() for run, r in final[t] for s in students
            for mb in RO.mbs(t, run, s, "t5m")}
    assert all(w.startswith("opd_t5mb3_") for w in want) and {w.split("_to_")[1].split("_")[0] for w in want} == {"10m", "20m", "50m"}
    assert "opd_t5mb3_100m_base_to_50m_rkl2x_mb16_s500" in want and "opd_t5mb3_20m_base_to_10m_rkl4x_s500" in want
    RO.main(args + ["--no-sync", "--cap", "40", "--launch"])
    ledger = json.load(open(f"{d}/rnd_opd.json"))
    assert [x["TAG"] for x in world.launched] == [p["tag"] for p in ledger["pods"]] and all(p["tag"].startswith("chess-t5mopd-b3-g") for p in ledger["pods"])
    jobs = [j for p in ledger["pods"] for j in json.load(open(f"{d}/plans/{p['tag']}.json"))["jobs"]]
    assert {j["run"].rsplit("/", 1)[1] for j in jobs} == set(ledger["runs"]) == want and all(j["run"].startswith("runs/chess_rl5_b3/opd/") for j in jobs)
    by = {j["run"].rsplit("/", 1)[1]: j for j in jobs}
    base = by["opd_t5mb3_100m_base_to_50m_rkl4x_s500"]  # a start-matched base into a smaller start-matched base
    assert base["inputs"] == ["chess/bases/fklt5_10m_50m", "chess/bases/fklt5_10m_100m"] and arg(base, "--lr") == "0.000452" and arg(base, "--data") == "data/chess_rl5_b3"
    ten = by["opd_t5mb3_20m_base_to_10m_rkl4x_s500"]  # the 10m is its own 500-token base, at the 20m's rate
    assert ten["inputs"] == ["chess/bases/cot320k4x2_10m@10000", "chess/bases/fklt5_10m_20m"] and arg(ten, "--lr") == "0.00064"
    ckpt = next(j for n, j in by.items() if n.startswith("opd_t5mb3_50m_b1x4_lr5.66e-05_r00004096_to_20m_rkl4x"))  # a start-matched run's checkpoint
    assert ckpt["inputs"] == ["chess/bases/fklt5_10m_20m", f"runs/chess_rl5_b3/rls/{name('50m')}/ckpts/r00004096"]
    plain = RO.job("b3", "50m", name("50m").replace("_t5m_", "_t5_"), 4096, "20m", 500, kind="t5")["cmds"][0]
    assert len(plain) == len(ckpt["cmds"][0]) and sum(x != y for x, y in zip(plain, ckpt["cmds"][0])) == 4  # the base, the teacher, the run dir and its W&B id
    for bad in (["--t5"], ["--matched"], []):  # the ledger is a start-matched 500-token ladder's: both flags
        with pytest.raises(SystemExit):
            RO.main(["--state-dir", d, "--code-ref", CODE, "--ladder", str(ladder), "--cache", cache, *bad])
    with pytest.raises(SystemExit):  # and a 500-token ladder's ledger is not --matched's
        RO.main(["--state-dir", d, "--code-ref", CODE, "--ladder", t5_ladder(tmp_path)[0], "--cache", cache, "--t5", "--matched"])
    # a ledger with the word t5w (the weight-decay 0.1 students): its own pairs, bases and pods
    j = RO.job("b2", "100m", "BASE", 0, "50m", 500, kind="t5w")
    assert j["run"] == "runs/chess_rl5_b2/opd/opd_t5wb2_100m_base_to_50m_rkl4x_s500" and j["inputs"] == ["chess/bases/fklt5wd_10m_50m", "chess/bases/fklt5wd_10m_100m"]
    assert RO.job("b2", "20m", "BASE", 0, "10m", 500, kind="t5w")["inputs"] == ["chess/bases/cot320k4x2_10m@10000", "chess/bases/fklt5wd_10m_20m"]
    assert RO.mbs("100m", "BASE", "50m", "t5w") == (128, 16)
    # the data-constrained ladder's word t5k: its own bases, the 1,024-puzzle data for the teacher checkpoint, the student and the run
    j = RO.job("b2", "50m", "50m_t5k_B2_b4x4_n16_lr8e-05_lv", 4096, "10m", 500, kind="t5k")
    assert j["run"] == "runs/chess_rl5k_b2/opd/opd_t5kb2_50m_b4x4_lr8e-05_r00004096_to_10m_rkl4x_s500"
    assert j["inputs"] == ["chess/bases/cot320k4x2_10m@10000", "runs/chess_rl5k_b2/rls/50m_t5k_B2_b4x4_n16_lr8e-05_lv/ckpts/r00004096"]
    assert j["cmds"][0][j["cmds"][0].index("--data") + 1] == "data/chess_rl5k_b2" and RO.data_of("t5", "b2") == "chess_rl5_b2"


def test_rnd_opd_t5_passes(d, world, tmp_path, capsys):
    """--t5 on a 500-token ladder's ledger: the 20m's, 50m's and 100m's final picks into every smaller base, the 10m
    included; the mirrors, the plans and the pods are the generation's; the ledger must be the generation's."""
    ladder, name = t5_ladder(tmp_path, complete=("20m", "50m"))
    cache = str(tmp_path / "cache")
    args = ["--state-dir", d, "--code-ref", CODE, "--ladder", ladder, "--cache", cache, "--t5", "--bands", "b2"]
    RO.main(args)
    assert os.listdir(d) == [] and not world.launched and "would launch" in capsys.readouterr().out
    assert [(src, more[-1]) for src, _, more, _ in world.synced] == [
        (f"{paths.S3}/runs/chess_rl5_b2/rls", "*_t5_B2_*/COMPLETE.json"), (f"{paths.S3}/runs/chess_rl5_b2/opd", "opd_t5b2_*/COMPLETE.json")]
    rls = tmp_path / "cache" / "chess_rl5_b2" / "rls"
    final = {t: [(run, r) for run, r, *_, ok in T.picks([name(t)], rls, RSP.T5_FIRST[t], RSP.RND_LOW) if ok] for t in RO.T5_STUDENTS}
    assert [r for _, r in final["20m"]][:2] == [0, 8192] and [r for _, r in final["50m"]][:2] == [0, 4096] and [r for _, r in final["100m"]][:2] == [0, 2048]
    assert 16384 in [r for _, r in final["20m"]] and 16384 not in [r for _, r in final["100m"]]  # the 100m's run is unfinished: its last validation's bin is open
    want = {f"{RO.pair('b2', t, run, r, s, mb, 't5')}_s500" for t, students in RO.T5_STUDENTS.items() for run, r in final[t] for s in students
            for mb in RO.mbs(t, run, s, "t5")}
    assert {w.split("_to_")[1].split("_")[0] for w in want} == {"10m", "20m", "50m"} and all(w.startswith("opd_t5b2_") for w in want)
    RO.main(args + ["--no-sync", "--cap", "40", "--launch"])  # no pod of the ladder is up: room for every run, five to a GPU
    ledger = json.load(open(f"{d}/rnd_opd.json"))
    assert 1 < len(ledger["pods"]) <= 40 and "waits for a GPU" not in capsys.readouterr().out
    assert [x["TAG"] for x in world.launched] == [p["tag"] for p in ledger["pods"]] and all(p["tag"].startswith("chess-t5opd-b2-g") for p in ledger["pods"])
    plans = [json.load(open(f"{d}/plans/{p['tag']}.json")) for p in ledger["pods"]]
    assert all(pl["data"] == ["chess_rl5_b2"] and sum(j["share"] for j in pl["jobs"]) == pytest.approx(1) for pl in plans)
    assert {j["run"].rsplit("/", 1)[1] for pl in plans for j in pl["jobs"]} == set(ledger["runs"]) == want
    assert all(j["run"].startswith("runs/chess_rl5_b2/opd/") and j["inputs"][0].startswith("chess/bases/cot320k4x2_") for pl in plans for j in pl["jobs"])
    with pytest.raises(SystemExit):  # a rounded-law ladder's ledger is not --t5's, nor a 500-token ledger the default's
        RO.main(["--state-dir", d, "--code-ref", CODE, "--ladder", rnd_ladder(tmp_path)[0], "--cache", cache, "--t5"])
    with pytest.raises(SystemExit):
        RO.main(["--state-dir", d, "--code-ref", CODE, "--ladder", ladder, "--cache", cache])



# ---- the three-seed ladders (drivers/t5_seeds.py): the seed mean and the middle seed ----

def test_seed_mean_picks_the_middle_seed(tmp_path):
    """A cell over seeds 0, 1, 2: its record is the mean at the steps every seed has validated, the frontier and the
    picks are the mean's, and a pick is the checkpoint of the seed whose smoothed score is the median at that step;
    a seed without a record leaves the cell out and holds the picks open."""
    from drivers import t5_seeds as SD
    from reports import curves
    root, s1, s2 = str(tmp_path), SD.name(A, 1), SD.name(A, 2)
    assert (curves.seeded(A, 0), curves.seeded(A, 1)) == (A, s1) and curves.teacher_cell(s2) == "b4x4_lr8e-05s2" and curves.teacher_cell(A) == "b4x4_lr8e-05"
    rl(root, A, A_PTS, complete=True)
    rl(root, s1, [(s, v + .06, t + 30) for s, v, t in A_PTS], complete=True)
    assert curves.seed_mean(root, A, (0, 1, 2)) is None and T.picks([A], root, seeds=(0, 1, 2)) == [] and curves.frontier(root, "50m_5B_B3", seeds=(0, 1, 2))[0] == []
    rl(root, s2, [(s, v + (.03 if s < 64 else -.03), t) for s, v, t in A_PTS if s != 32] + [(256, .9, 48000.0)])  # no validation at step 32, one more at the end
    m = curves.seed_mean(root, A, (0, 1, 2))
    assert [s for s, _ in m["history"]] == [0, 16, 64, 128] and m["history"][1][1] == pytest.approx(.53) and m["tflops"][0] == [16, pytest.approx(3010.0)]
    assert m["middle"] == {0: s2, 16: s2, 64: A, 128: A}  # seed 2 is the middle one early and the lowest late
    front = curves.frontier(root, "50m_5B_B3", seeds=(0, 1, 2))[0]
    assert front == [[3010.0, 51.67, 64, 8e-05], [12010.0, 61.0, 64, 8e-05], [24010.0, 65.0, 64, 8e-05]]  # the mean, smoothed
    assert curves.frontier(root, "50m_5B_B3")[0][0][:2] == [3000.0, 50.0]  # without seeds: the seed-0 run alone, the other seeds' dirs are no ladder runs
    got = T.picks([A], root, seeds=(0, 1, 2))
    assert [(run, r, final) for run, r, _, _, final in got] == [("BASE", 0, True), (s2, 4096, True), (A, 16384, True)]  # seed 2 is unfinished: the last common validation waits
    rl(root, s2, [(s, v + (.03 if s < 64 else -.03), t) for s, v, t in A_PTS], complete=True)
    assert [(run, r, final) for run, r, _, _, final in T.picks([A], root, seeds=(0, 1, 2))][2:] == [(s2, 8192, True), (A, 16384, True), (A, 32768, True)]
    assert RO.pair("b3", "50m", s2, 8192, "20m") == "opd_rndb3_50m_b4x4_lr8e-05s2_r00008192_to_20m_rkl4x"


def test_rnd_opd_t5_seeds(d, world, tmp_path, capsys):
    """--t5 --seeds: the teachers are the middle seeds' checkpoints of the smaller-rate cells, a pair of another seed
    names it and reads that seed's checkpoint, and the runs of --earlier's ledgers are not launched again."""
    from drivers import t5_seeds as SD
    ladder, name = t5_ladder(tmp_path)
    rls, at = tmp_path / "cache" / "chess_rl5_b2" / "rls", [0, 16, 32, 64, 128]  # the 20m at 32 rollouts an update: steps of 128
    for seed, up in ((1, .02), (2, .01)):
        for size in RSP.T5_LRS:
            b = json.load(open(rls / name(size) / "best.json"))
            fake_run(rls, SD.name(name(size), seed), [[st, v + up] for st, v in b["history"]], b["tflops"], "max_steps")
    args = ["--state-dir", d, "--code-ref", CODE, "--ladder", ladder, "--cache", str(tmp_path / "cache"), "--t5", "--bands", "b2", "--no-sync", "--cap", "40"]
    with pytest.raises(SystemExit):
        RO.main(args + ["--earlier", ladder])  # --earlier needs --seeds or --rerun
    final = {t: [(run, r) for run, r, *_ in T.picks([name(t)], rls, RSP.T5_FIRST[t], RSP.RND_LOW, (0, 1, 2))] for t in RO.T5_STUDENTS}
    assert all(run in ("BASE", SD.name(name(t), 2)) for t in final for run, _ in final[t]) and len(final["20m"]) > 2  # seed 2 is the middle one everywhere
    want = {f"{RO.pair('b2', t, run, r, s, mb, 't5')}_s500" for t, students in RO.T5_STUDENTS.items() for run, r in final[t] for s in students
            for mb in RO.mbs(t, run, s, "t5")}
    before = tmp_path / "before.json"  # the distillation launched before: the base teachers' pairs
    before.write_text(json.dumps({"code": CODE, "pods": [], "runs": {w: "chess-t5opd-b2-g0" for w in want if "_base_to_" in w}}))
    RO.main(args + ["--seeds", "0", "1", "2", "--earlier", str(before), "--launch"])
    ledger = json.load(open(f"{d}/rnd_opd.json"))
    assert set(ledger["runs"]) == {w for w in want if "_base_to_" not in w} and all("s2_r" in w for w in ledger["runs"])
    jobs = [j for p in ledger["pods"] for j in json.load(open(f"{d}/plans/{p['tag']}.json"))["jobs"]]
    assert jobs and all(f"/rls/{SD.name(name(j['inputs'][1].split('/rls/')[1].split('_')[0]), 2)}/ckpts/r" in j["inputs"][1] for j in jobs)
    assert ledger["pods"] and all(p["tag"].startswith("chess-t5sdopd-b2-g") for p in ledger["pods"])  # not the earlier distillations' tags
    # --pretrain: the same picks, each into the start-matched (t5w) base of its own size; the base teacher is the regular base
    os.mkdir(f"{d}/pre")
    pre = [a if a != d else f"{d}/pre" for a in args] + ["--seeds", "0", "1", "2", "--pretrain"]
    with pytest.raises(SystemExit):
        RO.main([a if a != "b2" else "b1" for a in pre])  # the start-matched students have no B1 ladder
    with pytest.raises(SystemExit):
        RO.main(pre[:-4] + ["--pretrain"])  # needs --seeds
    RO.main(pre + ["--launch"])
    led = json.load(open(f"{d}/pre/rnd_opd.json"))
    want = {f"{RO.pair('b2', t, run, r, t, mb, 't5p')}_s500" for t in RO.T5P_STUDENTS for run, r in final[t] for mb in RO.mbs(t, run, t, "t5p")}
    assert set(led["runs"]) == want and any("_100m_base_to_100m_rkl4x_s500" in w for w in want) and not any("to_100m_rkl2x" in w or "to_10m" in w for w in want)
    assert all(p["tag"].startswith("chess-t5psdopd-b2-g") for p in led["pods"])
    for j in [j for p in led["pods"] for j in json.load(open(f"{d}/pre/plans/{p['tag']}.json"))["jobs"]]:
        size = j["run"].rsplit("_to_", 1)[1].split("_")[0]
        assert j["inputs"][0] == RSP.t5m_base(size, "t5w") and j["run"].startswith("runs/chess_rl5_b2/opd/opd_t5pb2_")
        assert j["inputs"][1] == RSP.t5_base(size) if "_base_to_" in j["run"] else f"/rls/{SD.name(name(size), 2)}/ckpts/r" in j["inputs"][1]


def test_rnd_opd_all_seeds(d, world, tmp_path, capsys):
    """--all-seeds: nothing more while a pick's middle-seed pair is unfinished; once its last stage is complete, one run
    per other seed from that seed's checkpoint at the same rollouts, of the middle seed's final steps and not copied
    from an earlier stage; a base teacher has none, and a seed's pair launched before is left alone."""
    from drivers import t5_seeds as SD
    ladder, name = t5_ladder(tmp_path)
    rls, opd = tmp_path / "cache" / "chess_rl5_b2" / "rls", tmp_path / "cache" / "chess_rl5_b2" / "opd"
    for seed, up in ((1, .02), (2, .01)):
        for size in RSP.T5_LRS:
            b = json.load(open(rls / name(size) / "best.json"))
            fake_run(rls, SD.name(name(size), seed), [[st, v + up] for st, v in b["history"]], b["tflops"], "max_steps")
    args = ["--state-dir", d, "--code-ref", CODE, "--ladder", ladder, "--cache", str(tmp_path / "cache"), "--t5", "--bands", "b2", "--no-sync", "--cap", "400",
            "--seeds", "0", "1", "2"]
    with pytest.raises(SystemExit):
        RO.main(args[:-4] + ["--all-seeds"])  # needs --seeds
    RO.main(args + ["--all-seeds", "--launch"])
    first = set(json.load(open(f"{d}/rnd_opd.json"))["runs"])
    assert first and all(w.endswith("_s500") and ("_base_to_" in w or "s2_r" in w) for w in first)  # the middle seed's first stages only
    RO.main(args + ["--all-seeds", "--launch"])
    assert set(json.load(open(f"{d}/rnd_opd.json"))["runs"]) == first  # unfinished: nothing more
    for w in first:  # every first stage done, its best early: no second stage
        fake_run(opd, w, [[0, .3], [250, .5], [500, .45]], [[0, 0.0], [250, 100.0], [500, 200.0]], "max_steps", best_step=250)
    stem = sorted(w for w in first if "_base_to_" not in w)[0][:-5]
    fake_run(opd, f"{stem}_s500", [[0, .3], [250, .4], [500, .5]], [[0, 0.0], [250, 100.0], [500, 200.0]], "max_steps", best_step=500)  # this one continues
    before = len(world.synced)
    RO.main(args + ["--all-seeds", "--launch"])
    runs = set(json.load(open(f"{d}/rnd_opd.json"))["runs"])
    new = runs - first
    mid = {w for w in first if "_base_to_" not in w and w != f"{stem}_s500"}
    want = {w.replace("s2_r", f"{s}_r") for w in mid for s in ("", "s1")} | {f"{stem}_s1000"}
    assert new == want and not any("_base_to_" in w for w in new)
    assert [c[1].rsplit("/", 1)[1] for c in world.synced[before:]] == [f"{stem}_s1000"]  # only the continuation is copied
    jobs = {j["run"].rsplit("/", 1)[1]: j for p in json.load(open(f"{d}/rnd_opd.json"))["pods"] for j in json.load(open(f"{d}/plans/{p['tag']}.json"))["jobs"]}
    a1 = next(w for w in new if "s1_r" in w)
    size = a1.split("_")[2]
    assert f"/rls/{SD.name(name(size), 1)}/ckpts/r" in jobs[a1]["inputs"][1] and jobs[a1]["cmds"][0][jobs[a1]["cmds"][0].index("--steps") + 1] == "500"
    fake_run(opd, f"{stem}_s1000", [[0, .3], [500, .5], [750, .6], [1000, .55]], [[0, 0.0], [500, 200.0], [750, 300.0], [1000, 400.0]], "max_steps", best_step=750)  # ends here
    RO.main(args + ["--all-seeds", "--launch"])
    last = set(json.load(open(f"{d}/rnd_opd.json"))["runs"]) - runs
    assert last == {f"{stem}_s1000".replace("s2_r", f"{s}_r") for s in ("", "s1")} and len(world.synced) == before + 1  # the other seeds run the 1,000 steps at once
    RO.main(args + ["--all-seeds", "--launch"])
    assert set(json.load(open(f"{d}/rnd_opd.json"))["runs"]) == runs | last  # launched once


def test_three_seed_picks_use_sqrt2_bins(tmp_path):
    """The three-seed ladders pick one teacher per sqrt(2) of RL TFLOPs (user 2026-12-30), the single-seed ladders one per 2x:
    two checkpoints inside one 2x bin, 11k and 15k TFLOPs, are both picked from the seed mean and only the better one without."""
    from drivers import t5_seeds as SD
    root, pts = str(tmp_path), [(0, .4, 0.0), (16, .5, 3000.0), (32, .6, 11000.0), (48, .7, 15000.0)]
    for s in (0, 1, 2):
        rl(root, SD.name(A, s) if s else A, pts, complete=True)
    assert [r for _, r, *_ in T.picks([A], root, seeds=(0, 1, 2))] == [0, 4096, 8192, 12288]
    assert [r for _, r, *_ in T.picks([A], root)] == [0, 4096, 12288]


# ---- a2_opd: the approach-2 comparison's distillations ----


def a2_cell(rls, size, level, matched, band, b, points, scores, per_rollout, complete=None):
    """An approach-2 RL cell at its three seeds: validated at the rollouts `points` (and before RL), pass@1 % scores(n)
    + the seed, per_rollout TFLOPs a rollout."""
    from drivers import a2_ladder as A2L
    from reports import curves
    per_step = 4 * b
    for seed in A2L.SEEDS:
        fake_run(rls, curves.seeded(A2L.name(size, level, matched, band, b), seed), [[0, .3]] + [[n // per_step, (scores(n) + seed) / 100] for n in points],
                 [[0, 0.0]] + [[n // per_step, per_rollout * n] for n in points], complete)


def test_a2_opd_picks_a_budget_once_it_is_settled(tmp_path):
    """A budget of a pair: the RL arm is the student's best seed-mean cell at the budget's rollouts and C its TFLOPs
    there; each setting's teacher checkpoint is the best cell's latest validation within C less the setting's cost (the
    base when none fits; a setting past C is left out), settings with one checkpoint and batch one run to the most
    steps; not picked while a student cell has not validated there or a teacher cell not past the compute."""
    from drivers import a2_ladder as A2L, a2_opd as A2O
    rls = tmp_path / "rls"
    s_at, t_at = [2 ** 18], [2 ** 15, 2 ** 16, 2 ** 17]
    for b, sc in zip((1024, 2048, 4096, 8192), (50, 48, 45, 40)):
        a2_cell(rls, "10m", 2, False, "b1", b, s_at, lambda n, sc=sc: sc, 0.1)
    assert A2O.rl_arm(rls, 2, "b1", "10m", False, 64) == (51.0, pytest.approx(26214.4), 1024)  # the seeds' mean: +0, +1, +2
    assert A2O.rl_arm(rls, 2, "b1", "10m", False, 16) is None and A2O.pick(rls, 2, "b1", "", "20m", "10m", 64) is None  # no teacher record yet
    for b, sc in zip((512, 1024, 2048, 4096), (40, 42, 41, 39)):
        a2_cell(rls, "20m", 2, False, "b1", b, t_at[:2] if b == 512 else t_at, lambda n, sc=sc: sc + (n == 2 ** 17), 0.2)
    assert A2O.teacher_pick(rls, 2, "b1", "20m", False, 24000.0) is None  # the 512 cell has not validated past it
    a2_cell(rls, "20m", 2, False, "b1", 512, t_at, lambda n: 40, 0.2)
    run = A2L.name("20m", 2, False, "b1", 1024)
    assert A2O.teacher_pick(rls, 2, "b1", "20m", False, 24000.0) == (run, 65536, pytest.approx(13107.2), 43.0)
    assert A2O.teacher_pick(rls, 2, "b1", "20m", False, 5754.0) == ("BASE", 0, 0.0, None)
    # the 4,096 cell's validation at 2^15 rollouts is its step 2, before 16 updates: the 2,048 cell's (step 4) is the best there
    assert A2O.teacher_pick(rls, 2, "b1", "20m", False, 7000.0)[:2] == (A2L.name("20m", 2, False, "b1", 1024), 32768)
    entry = A2O.pick(rls, 2, "b1", "", "20m", "10m", 64)
    assert entry["C"] == 26214.4 and entry["rl"] == [51.0, 1024]
    # 128 prompts: 500 steps leave 15,984 (the checkpoint at 2^16), 1,000 leave 5,754 (the base), 1,500 cost more than C;
    # 32 prompts: 500 to 2,000 steps leave 24,014 to 17,414: the checkpoint at 2^16 every time, one run of 2,000 steps
    assert entry["runs"] == [{"run": run, "rollouts": 65536, "ttf": 13107.2, "tscore": 43.0, "mb": 128, "steps": 500},
                             {"run": "BASE", "rollouts": 0, "ttf": 0.0, "tscore": None, "mb": 128, "steps": 1000},
                             {"run": run, "rollouts": 65536, "ttf": 13107.2, "tscore": 43.0, "mb": 32, "steps": 2000}]
    jobs = A2O.jobs_of(2, "", "b1", "20m", "10m", entry)
    names = [j["run"].rsplit("/", 1)[1] for j in jobs]
    assert names == [f"opd_a2l2b1_20m_b64x4_lr8e-05{s}_r00065536_to_10m_rkl4x_s500" for s in ("", "s1", "s2")] + ["opd_a2l2b1_20m_base_to_10m_rkl4x_s1000"] + [
        f"opd_a2l2b1_20m_b64x4_lr8e-05{s}_r00065536_to_10m_rkl2x_mb32_s2000" for s in ("", "s1", "s2")]
    # rnd_opd.job's command but for the models, the name and the steps
    own = RO.job("b1", "20m", run, 65536, "10m", 500, kind="t5")
    swap = lambda c: [x for i, x in enumerate(c) if c[i - 1] not in ("--base", "--teacher", "--out", "--wandb-id")]
    assert swap(jobs[0]["cmds"][0]) == swap(own["cmds"][0]) and jobs[0]["run"] == f"runs/chess_rl5_b1/opd/{names[0]}"
    assert jobs[0]["inputs"] == ["chess/bases/a2l2_10m@2500", f"runs/chess_rl5_b1/rls/{run}/ckpts/r00065536"]
    assert jobs[1]["inputs"][1] == f"runs/chess_rl5_b1/rls/{run[:-3]}_s1_lv/ckpts/r00065536" and jobs[3]["inputs"] == ["chess/bases/a2l2_10m@2500", "chess/bases/a2l2_20m@2500"]
    # the kinds' models: start-matched teachers, a start-matched student but for the 10m; size-matched: fine-tuned into start-matched
    j = A2O.job(3, "m", "b2", "50m", "BASE", 0, "20m", 500, 128)
    assert j["inputs"] == ["chess/bases/a2l3m_20m", "chess/bases/a2l3m_50m"] and "/opd_a2l3mb2_50m_base_to_20m_rkl4x_s500" in j["run"]
    assert A2O.job(3, "m", "b2", "50m", "BASE", 0, "10m", 500, 128)["inputs"] == ["chess/bases/a2l3_10m@5000", "chess/bases/a2l3m_50m"]
    j = A2O.job(4, "p", "b3", "50m", "BASE", 0, "50m", 500, 16)
    assert j["inputs"] == ["chess/bases/a2l4m_50m", "chess/bases/a2l4_50m@10000"] and j["run"].endswith("opd_a2l4pb3_50m_base_to_50m_rkl2x_mb16_s500")


def test_a2_opd_passes(d, world, tmp_path, capsys):
    """A pass picks the ready budgets into the ledger and launches their runs five to a one-GPU borrowed pod within the
    cap; nothing is written without --launch; a later pass keeps the picks and launches no run twice."""
    from drivers import a2_ladder as A2L, a2_opd as A2O
    cache = tmp_path / "cache"
    rls = cache / "chess_rl5_b1" / "rls"
    for b, sc in zip((1024, 2048, 4096, 8192), (50, 48, 45, 40)):
        a2_cell(rls, "10m", 2, False, "b1", b, [2 ** 18], lambda n, sc=sc: sc, 0.1)
    for b, sc in zip((512, 1024, 2048, 4096), (40, 42, 41, 39)):
        a2_cell(rls, "20m", 2, False, "b1", b, [2 ** 15, 2 ** 16, 2 ** 17], lambda n, sc=sc: sc, 0.2)
    args = ["--state-dir", d, "--code-ref", CODE, "--cache", str(cache), "--levels", "2", "--bands", "b1", "--no-sync"]
    A2O.main(args)
    out = capsys.readouterr().out
    assert os.listdir(d) == [] and not world.launched and "level 2 b1: 1 of 40 budgets picked, 7 runs due; 0 of 80 GPUs in use" in out and out.count("would launch") == 2
    A2O.main(args + ["--cap", "1", "--launch"])
    ledger = json.load(open(f"{d}/a2_opd.json"))
    assert list(ledger["picks"]) == ["l2/b1/base/20m>10m/64"] and [p["tag"] for p in ledger["pods"]] == ["chess-a2l2opd-b1-g0"] and len(ledger["runs"]) == 4  # seven runs dealt into two pods
    assert [(x["TAG"], x["GPUS"], x["ALLOW_BORROWING"]) for x in world.launched] == [("chess-a2l2opd-b1-g0", "1", "true")]
    assert [j["run"].rsplit("/", 1)[1] for j in json.load(open(f"{d}/plans/chess-a2l2opd-b1-g0.json"))["jobs"]] == list(ledger["runs"])
    # the teacher's record moves on (a better cell): the pick stays, and the next pass launches only the runs left
    a2_cell(rls, "20m", 2, False, "b1", 512, [2 ** 15, 2 ** 16, 2 ** 17], lambda n: 90, 0.2)
    world.sessions.clear()  # the first pod's supervisor is gone
    A2O.main(args + ["--cap", "1", "--launch"])
    after = json.load(open(f"{d}/a2_opd.json"))
    assert after["picks"] == ledger["picks"] and len(after["runs"]) == 7 and [x["TAG"] for x in world.launched][1:] == ["chess-a2l2opd-b1-g1"]
    A2O.main(args + ["--launch"])
    assert len(world.launched) == 2 and [json.loads(x)["tag"] for x in open(f"{d}/a2_opd_pods.jsonl")] == ["chess-a2l2opd-b1-g0", "chess-a2l2opd-b1-g1"]
