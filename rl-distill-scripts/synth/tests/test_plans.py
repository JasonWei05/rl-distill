"""The plan builders (plans/*.py): every family's runs, budgets, flags, GPU needs and gates, and the generated plans
themselves, which launched published runs and which the live drivers build again on every pass. No S3, no GPU:
pytest --noconftest tests/test_plans.py runs it on a machine without one."""

import collections
import hashlib
import json
import os
import re
import runpy
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SYNTH = os.path.dirname(HERE)
sys.path.insert(0, SYNTH)

from plans import opd_plan as O, rl_band_plan as B, rl_scale_plan as P  # noqa: E402

# the fastrl flags plans may emit (live pods run pinned code refs that know these and no others); --gpus: the 20m and 100m
# first grids only
FLAGS = set("--base --data --out --batch --minibatches --n --micro --lr --seed --steps --val-rollouts --val-at --val-n "
            "--save-val-ckpts --warmup-updates --patience --collapse --fast --decode-mem-gb --wandb-project --wandb-id "
            "--teacher --distill-loss --off-policy-steps --lr-decay --reward".split())
# the test-name fragments the gates select by (tests/test_fastrl.py, tests/test_chess.py)
GATE_WORDS = {"val_n_and_val_ckpts", "val_at", "val_rollouts_and_collapse", "leaves_out", "train_and_resume", "two_rank",
              "warmup_updates", "teacher", "opd"}
TEACHERS_200M = [["BASE", 0, 0.0, 80.3], ["200m_5B_noinj_b4x4_n16_lr5.66e-05_lv", 4096, 11210.7, 84.4],
                 ["200m_5B_noinj_b8x4_n16_lr5.66e-05_lv", 32768, 75002.9, 87.9], ["200m_5B_noinj_b32x4_n16_lr4e-05_lv", 2097152, 3008240.0, 93.5]]


def families(tmp):
    """family -> {pod: plan} of every generator, at the arguments the launches used."""
    with open(f"{tmp}/teachers.json", "w") as f:
        json.dump(TEACHERS_200M, f)
    one = lambda jobs: {"all": {"data": [P.DATA], "jobs": jobs}}
    return {"plans": P.plans(), "redo": P.redo_plans(), "cont": P.cont_plans(), "mid": P.mid_plans(), "wide": P.wide_plans(),
            "b5": P.b5_plans(), "big": P.big_plans(), "big_extra": P.big_extra_plans(), "lv": P.lv_plans(),
            "giant_a": P.giant_a_plans(), "giant_b": P.giant_b_plans(P.G_LRS),
            **{f"five_a_{s}": P.five_a_plans(s) for s in P.FIVE_B_MICRO},
            **{f"five_b_{s}": P.five_b_plans(s, P.BAND_LRS[s]) for s in P.FIVE_B_MICRO},  # the rates phase A picked
            "ext": P.ext_plans(), **{f"band_{b}": P.band_plans(b) for b in ("b2", "b3", "b4")},
            **{f"rnd_{b}": P.rnd_plans(b) for b in P.RND_BANDS}, **{f"rnd_small_{b}": P.rnd_small_plans(b) for b in P.RND_BANDS},
            **{f"t5_{b}": P.t5_plans(b) for b in P.RND_BANDS},
            "ev_s0": one(P.ev_jobs(0)), "ev_s1": one(P.ev_jobs(1)),
            "opd": O.opd_plans(), "opd_node": {"node": O.node_plan()[0]}, "opd_node1": {"node1": O.node1_plan()},
            "opd_node2": {"node2": O.node2_plan(f"{tmp}/teachers.json")[0]},
            "rl_band": {f"{s}-{b}": B.plan(s, b) for s in B.PROMPTS for b in B.BANDS}}


# family: (pods, runs, GPUs of a pod, most GPU shares planned on one pod, {rollout budget: runs}, sha256[:12] of the plans)
# A pod with more shares than GPUs queues the rest (pack.py). ev: no pods here (drivers/ev_sweep.py packs the jobs).
EXPECT = {
    "plans": (12, 40, 4, 5.5, {2 ** 15: 6, 2 ** 19: 5, 2 ** 20: 7, 2 ** 21: 22}, "89bf76aed625"),
    "redo": (15, 46, 2, 2.0, {16384: 5, 32768: 5, 65536: 5, 131072: 11, 229376: 5, 425984: 5, 819200: 5, 1638400: 5}, "cb9cc31bb426"),
    "cont": (15, 40, 2, 2.0, {2 ** 19: 5, 2 ** 20: 10, 2 ** 21: 25}, "010fd487b921"),
    "mid": (14, 32, 2, 2.0, {2 ** 19: 4, 2 ** 20: 12, 2 ** 21: 16}, "34351e0cb94c"),
    "wide": (8, 17, 2, 4.0, {2 ** 20: 12, 2 ** 21: 4}, "df0320ebe773"),
    "b5": (15, 40, 2, 2.0, {2 ** 19: 5, 2 ** 20: 10, 2 ** 21: 25}, "a02bef176d27"),
    "big": (16, 32, 2, 2.0, {2 ** 19: 4, 2 ** 20: 12, 2 ** 21: 16}, "7460ec0361f2"),
    "big_extra": (8, 16, 2, 2.0, {2 ** 19: 1, 2 ** 20: 1, 2 ** 21: 14}, "a41f87922c2d"),
    "lv": (33, 105, 2, 2.0, {2 ** 19: 105}, "1ac764b7926e"),
    "giant_a": (13, 25, 2, 2.0, {2 ** 18: 25}, "3f8a92afa93f"),
    "giant_b": (8, 16, 2, 2.0, {2 ** 19: 2, 2 ** 20: 2, 2 ** 21: 12}, "a38a051b4895"),
    "five_a_50m": (13, 25, 1, 2.0, {2 ** 18: 25}, "7e90966ef6a1"),
    "five_a_100m": (13, 25, 1, 2.0, {2 ** 18: 25}, "5d137f9a85e7"),
    "five_a_200m": (13, 25, 1, 2.0, {2 ** 18: 25}, "fbd79ea23a55"),
    "five_b_50m": (16, 16, 1, 1.0, {2 ** 19: 2, 2 ** 20: 2, 2 ** 21: 12}, "53fc8ce3398a"),
    "five_b_100m": (16, 16, 1, 1.0, {2 ** 19: 2, 2 ** 20: 2, 2 ** 21: 12}, "367bd32c8c6a"),
    "five_b_200m": (16, 16, 1, 1.0, {2 ** 19: 2, 2 ** 20: 2, 2 ** 21: 12}, "bb410d6d276d"),
    "ext": (16, 16, 1, 1.0, {2 ** 23: 16}, "a348d6491ec0"),
    "band_b2": (64, 64, 1, 1.0, {2 ** 19: 8, 2 ** 20: 20, 2 ** 21: 16, 2 ** 22: 12, 2 ** 23: 8}, "d4382ffddbf5"),
    "band_b3": (64, 64, 1, 1.0, {2 ** 19: 8, 2 ** 20: 20, 2 ** 21: 16, 2 ** 22: 12, 2 ** 23: 8}, "44400214adda"),
    "band_b4": (64, 64, 1, 1.0, {2 ** 19: 8, 2 ** 20: 20, 2 ** 21: 16, 2 ** 22: 12, 2 ** 23: 8}, "4cab738bd263"),
    "rnd_b1": (64, 64, 1, 1.0, {2 ** 19: 8, 2 ** 20: 20, 2 ** 21: 16, 2 ** 22: 12, 2 ** 23: 8}, "c7296f08f8d3"),
    "rnd_b2": (64, 64, 1, 1.0, {2 ** 19: 8, 2 ** 20: 20, 2 ** 21: 16, 2 ** 22: 12, 2 ** 23: 8}, "cb64a207febd"),
    "rnd_b3": (64, 64, 1, 1.0, {2 ** 19: 8, 2 ** 20: 20, 2 ** 21: 16, 2 ** 22: 12, 2 ** 23: 8}, "04d0cbe4fb1c"),
    "rnd_small_b1": (12, 12, 1, 1.0, {2 ** 16: 2, 2 ** 17: 4, 2 ** 18: 6}, "ab71611778c4"),
    "rnd_small_b2": (12, 12, 1, 1.0, {2 ** 16: 2, 2 ** 17: 4, 2 ** 18: 6}, "19fc05547de6"),
    "rnd_small_b3": (12, 12, 1, 1.0, {2 ** 16: 2, 2 ** 17: 4, 2 ** 18: 6}, "a3b1e5046e86"),
    "t5_b1": (80, 80, 1, 1.0, {2 ** 16: 2, 2 ** 17: 4, 2 ** 18: 6, 2 ** 19: 8, 2 ** 20: 8, 2 ** 21: 16, 2 ** 22: 14, 2 ** 23: 12, 2 ** 24: 10}, "401fb3aca84c"),
    "t5_b2": (80, 80, 1, 1.0, {2 ** 16: 2, 2 ** 17: 4, 2 ** 18: 6, 2 ** 19: 8, 2 ** 20: 8, 2 ** 21: 16, 2 ** 22: 14, 2 ** 23: 12, 2 ** 24: 10}, "3ff6e917163a"),
    "t5_b3": (80, 80, 1, 1.0, {2 ** 16: 2, 2 ** 17: 4, 2 ** 18: 6, 2 ** 19: 8, 2 ** 20: 8, 2 ** 21: 16, 2 ** 22: 14, 2 ** 23: 12, 2 ** 24: 10}, "05059a4b1371"),
    "ev_s0": (1, 108, None, None, {2 ** 18: 12, 2 ** 21: 96}, "18084626421e"),
    "ev_s1": (1, 108, None, None, {2 ** 18: 12, 2 ** 21: 96}, "9cc35e94e2eb"),
    "opd": (52, 52, 1, 1.0, {8000: 26, 32000: 26}, "9b07353b843c"),
    "opd_node": (1, 52, 8, 52 / 6, {8000: 26, 32000: 26}, "5bbda3302a85"),
    "opd_node1": (1, 16, 4, 4.0, {8000: 6, 32000: 6, 256000: 4}, "bad759603d97"),
    "opd_node2": (1, 24, 8, 4.0, {8000: 12, 32000: 12}, "a8ea7251dbbf"),
    "rl_band": (8, 32, 4, 4.0, {512000: 8, 1024000: 8, 2048000: 8, 4096000: 8}, "2ea4dfa9e8be"),
}


@pytest.fixture(scope="module")
def fam(tmp_path_factory):
    return families(tmp_path_factory.mktemp("plans"))


def value(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def jobs_of(plans):
    return [j for plan in plans.values() for j in plan["jobs"]]


def trainers(plans):
    """The fastrl.py commands of a family (a job's last command; the ones before it are gates)."""
    return [j["cmds"][-1] for j in jobs_of(plans) if j["cmds"][-1][0] == "fastrl.py"]


def rollouts(cmd):
    return int(value(cmd, "--steps")) * int(value(cmd, "--batch")) * int(value(cmd, "--n"))


def val_at(cmd):
    """The --val-at budgets of a fastrl command."""
    rest = cmd[cmd.index("--val-at") + 1:] if "--val-at" in cmd else []
    return [int(x) for x in rest[:next((i for i, x in enumerate(rest) if x.startswith("--")), len(rest))]]


def test_every_family_is_covered(fam):
    assert set(fam) == set(EXPECT)
    builders = {n for n in vars(P) if n.endswith("_plans") or n in ("plans", "ev_jobs")}
    assert builders == {"plans", "redo_plans", "cont_plans", "mid_plans", "wide_plans", "b5_plans", "big_plans", "big_extra_plans",
                        "lv_plans", "giant_a_plans", "giant_b_plans", "five_a_plans", "five_b_plans", "ext_plans", "band_plans", "rnd_plans", "rnd_small_plans", "t5_plans", "ev_jobs"}


@pytest.mark.parametrize("name", sorted(EXPECT))
def test_family(fam, name):
    """Pods, runs, budgets and GPU needs; every job is a pack.py job whose trainer writes the run dir the job names."""
    plans, (pods, runs, gpus, load, budgets, _) = fam[name], EXPECT[name]
    jobs = jobs_of(plans)
    assert (len(plans), len(jobs)) == (pods, runs)
    assert len({j["run"] for j in jobs}) == len(jobs)  # one job per run dir
    assert dict(collections.Counter(rollouts(c) for c in trainers(plans))) == budgets
    if gpus:
        assert max(j["gpus"] for j in jobs) <= gpus
        assert max(sum(j["share"] * j["gpus"] for j in plan["jobs"]) for plan in plans.values()) == pytest.approx(load)
    for plan in plans.values():
        assert set(plan) == {"data", "jobs"}
        for j in plan["jobs"]:
            assert set(j) == {"run", "done", "inputs", "share", "gpus", "cmds"} and 0 < j["share"] <= 1 and j["gpus"] >= 1
            c = j["cmds"][-1]
            if c[0] != "fastrl.py":  # the 100m wide grid's test job
                assert c[0] == "tests/run.py" and j["done"] == "DONE"
                continue
            data, kind, run = j["run"].split("/")[1:]
            assert j["done"] == "COMPLETE.json" and j["run"].startswith("runs/") and kind in ("rls", "opd", "rl2")
            assert plan["data"] == [data] and value(c, "--data") == f"data/{data}" and value(c, "--out") == j["run"]
            assert value(c, "--wandb-id") in (run, f"rls-{run}", f"rls-{run}-r2", f"rlb2-{data[-2:]}-{run}")
            assert j["inputs"] == [value(c, "--base")] + ([value(c, "--teacher")] if "--teacher" in c else [])
            assert int(value(c, "--gpus")) == j["gpus"] if "--gpus" in c else j["gpus"] == 1
            per_step = int(value(c, "--batch")) * int(value(c, "--n"))
            at = val_at(c)  # validation budgets: on a step boundary, below the last one
            assert all(x % per_step == 0 and x < rollouts(c) for x in at) and at == sorted(set(at))
            assert all(g[0] == "tests/run.py" for g in j["cmds"][:-1])


@pytest.mark.parametrize("name", sorted(EXPECT))
def test_plans_are_the_launched_ones(fam, name):
    """The plans byte for byte (as sorted JSON). Published runs were launched from them and the sweep driver rebuilds its
    jobs on every pass: a changed digest means a changed run, which needs a new run name, not a new digest."""
    digest = hashlib.sha256(json.dumps(fam[name], sort_keys=True).encode()).hexdigest()[:12]
    assert digest == EXPECT[name][5]


def test_flags_are_the_frozen_ones(fam):
    """Plans emit only the frozen fastrl flags, each one this checkout's fastrl.py still declares."""
    with open(os.path.join(SYNTH, "fastrl.py")) as f:
        declared = set(re.findall(r'add_argument\("(--[a-z0-9-]+)"', f.read()))
    for name, plans in fam.items():
        used = {x for c in trainers(plans) for x in c if x.startswith("--")}
        assert used <= FLAGS | ({"--gpus"} if name in ("plans", "wide") else set()), name
        assert used <= declared, name
    assert {"--teacher"} <= {x for c in trainers(fam["opd"]) for x in c}


def selects(expr, test):
    """pytest -k: a name fragment selects the tests whose name contains it."""
    return eval(re.sub(r"\b(?!and\b|or\b|not\b)(\w+)\b", lambda m: str(m.group(1) in test), expr))


def test_gates_name_existing_tests(fam):
    """Each gate (tests/run.py ... <file> -k <expression>) names a test file of this checkout and fragments of its tests'
    names; the RL gate runs the one-rank resume test and not the two-rank one."""
    gates = {tuple(g) for plans in fam.values() for j in jobs_of(plans) for g in j["cmds"][:-1]}
    gates |= {tuple(j["cmds"][-1]) for j in jobs_of(fam["wide"]) if j["cmds"][-1][0] == "tests/run.py"}
    assert len(gates) == 4 and tuple(P.GATE_WU) in gates and {tuple(g) for g in O.GATE_OPD} <= gates
    words = set()
    for g in gates:
        file = next(x for x in g if x.endswith(".py") and x != "tests/run.py")
        with open(os.path.join(HERE, file)) as f:
            tests = re.findall(r"^def (test_\w+)", f.read(), re.M)
        if "-k" not in g:
            continue
        expr = g[g.index("-k") + 1]
        mine = set(re.findall(r"\w+", expr)) - {"and", "or", "not"}
        words |= mine
        assert all(any(w in t for t in tests) for w in mine), (file, expr)
        assert any(selects(expr, t) for t in tests)
        if file == "test_fastrl.py":
            assert selects(expr, "test_train_and_resume") and not selects(expr, "test_two_rank_train_and_resume")
            assert all(selects(expr, t) for t in ("test_val_at", "test_val_n_and_val_ckpts", "test_val_rollouts_and_collapse"))
    assert words == GATE_WORDS
    assert selects(P.GATE_WU[-1], "test_warmup_updates") and not selects(P.GATE[-1], "test_warmup_updates")
    opd = O.GATE_OPD[0][-1]
    assert selects(opd, "test_opd_moves_the_student_to_the_teacher") and selects(opd, "test_teacher_logprobs_are_the_sampled_tokens")
    assert [len(j["cmds"]) for j in fam["opd_node"]["node"]["jobs"]] == [3] + [1] * 51  # the node runs the gate once


def test_continuations_keep_their_run_dirs(fam):
    """A continuation is its run's job again with a larger budget: the same run dir and W&B id."""
    ident = lambda plans: {(j["run"], value(j["cmds"][-1], "--wandb-id")) for j in jobs_of(plans) if j["cmds"][-1][0] == "fastrl.py"}
    assert ident(fam["cont"]) < ident(fam["redo"])
    assert ident(fam["ext"]) < ident(fam["cont"]) | ident(fam["b5"])
    assert len(ident(fam["big_extra"]) & ident(fam["big"])) == 8 and len(ident(fam["giant_b"]) & ident(fam["giant_a"])) == 10
    for s in P.FIVE_B_MICRO:
        assert len(ident(fam[f"five_b_{s}"]) & ident(fam[f"five_a_{s}"])) == 10
    node0 = {j["run"]: j for j in jobs_of(fam["opd"])}
    exts = [j for j in jobs_of(fam["opd_node1"]) if j["run"] in node0]
    assert len(exts) == 4 and all(value(j["cmds"][-1], "--steps") == str(O.EXT_STEPS) for j in exts)


def test_run_name_suffixes():
    assert P.run_name(8, 8e-5) == "20m_1B_noinj_b8x4_n16_lr8e-05" and P.run_name(8, 8e-5, "50m").endswith("_wu10")
    assert P.redo_job(8, 8e-5, 2 ** 17)["run"].endswith("lr8e-05_wu10") and P.job(4, 4e-5, early=True)["run"].endswith("_early")
    assert P.b5_name(8, 8e-5) == "20m_5B_noinj_b8x4_n16_lr8e-05_wu10" and P.big_name(8, 8e-5).endswith("_fast")
    assert P.lv_name("20m-5b", 8, 8e-5) == "20m_5B_noinj_b8x4_n16_lr8e-05_lv" and P.g_name(8, 8e-5) == "200m_1B_noinj_b8x4_n16_lr8e-05_lv"
    assert P.f_name("100m", 8, 8e-5) == "100m_5B_noinj_b8x4_n16_lr8e-05_lv" and P.f_base("100m") == "chess/bases/cot410noinj_100m_5B@1875"
    assert P.band_name("20m", "b3", 8, 1.13e-4) == "20m_5B_B3_b8x4_n16_lr0.000113_lv"
    assert P.ev_name("50m", 8, 2.83e-5, 1) == "50m_5B_B1_b8x4_n16_lr2.83e-05_s1_ev"
    assert [P.wandb_id(n) for n in ("x", *sorted(P.RENAMED))] == ["rls-x", "rls-100m_1B_noinj_b64x4_n16_lr4e-05-r2", "rls-100m_1B_noinj_b64x4_n16_lr8e-05-r2"]


def test_redo_budget():
    """The first validation budget of at least 400 x rollouts per update, never below the EARLY ones."""
    assert [P.redo_budget(p) for p in (2, 4, 8, 16, 32, 64, 128, 256)] == [16384, 32768, 65536, 131072, 229376, 425984, 819200, 1638400]


def test_ev_schedule():
    """37 budgets from 4,096 to 2^21, four per doubling; a run validates at each one rounded to its step."""
    assert len(P.EV_AT) == 37 and P.EV_AT[0] == 4096 and P.EV_AT[-1] == 2 ** 21 and list(P.EV_AT) == sorted(set(P.EV_AT))
    assert P.EV_AT[:5] == (4096, 4864, 5888, 6912, 8192) and all(P.EV_AT[k] == 4096 * 2 ** (k // 4) for k in range(0, 37, 4))
    assert all(abs(a / t - 1) < 0.04 for a, t in zip(P.EV_AT, P.EV_T))
    assert P.ev_val_at(1, 2 ** 18)[:3] == [4096, 4864, 5888] and P.ev_val_at(1, 2 ** 18)[-1] == 221184
    assert P.ev_val_at(256, 2 ** 21) == [16384, 32768, 49152, 65536, 81920, 98304, 114688, 131072, 163840, 196608, 229376, 262144,
                                         311296, 376832, 442368, 524288, 622592, 753664, 884736, 1048576, 1245184, 1507328, 1769472]
    for p in P.EV_PROMPTS:
        at = P.ev_val_at(p, P.ev_budget(p))
        assert all(x % (64 * p) == 0 for x in at) and at[-1] < P.ev_budget(p)
    assert [P.ev_budget(p) for p in P.EV_PROMPTS] == [2 ** 18] + [2 ** 21] * 8


def test_ev_job():
    """A sweep cell's job, spelled out: the driver and the pods' pinned code depend on every field."""
    assert P.ev_job("20m", 32, 8e-5, 0) == {
        "run": "runs/chess_rlb_b1full/rls/20m_5B_B1_b32x4_n16_lr8e-05_s0_ev", "done": "COMPLETE.json",
        "inputs": ["chess/bases/cot410noinj_20m_5B@1875"], "share": 0.5, "gpus": 1, "cmds": [[
            "fastrl.py", "--base", "chess/bases/cot410noinj_20m_5B@1875", "--data", "data/chess_rlb_b1full", "--out",
            "runs/chess_rlb_b1full/rls/20m_5B_B1_b32x4_n16_lr8e-05_s0_ev", "--batch", "128", "--minibatches", "4", "--n", "16",
            "--micro", "32", "--lr", "8e-05", "--seed", "0", "--steps", "1024", "--val-rollouts", "2097152", "--val-at",
            *map(str, P.ev_val_at(32, 2 ** 21)), "--val-n", "32", "--save-val-ckpts", "--warmup-updates", "10", "--patience", "1000000",
            "--collapse", "0.5", "--fast", "--decode-mem-gb", "24", "--wandb-project", "synth-chess-rls", "--wandb-id",
            "rls-20m_5B_B1_b32x4_n16_lr8e-05_s0_ev"]]}
    # a seed-1 run to a smaller budget: fewer steps and validations, the rest as the cell's seed-0 job
    full, part = P.ev_job("50m", 4, 5.66e-5, 1)["cmds"][0], P.ev_job("50m", 4, 5.66e-5, 1, 2 ** 17)["cmds"][0]
    assert (value(part, "--steps"), value(part, "--val-rollouts"), value(part, "--seed")) == ("512", "131072", "1")
    assert val_at(part) == [x for x in val_at(full) if x < 2 ** 17] and part[:part.index("--steps")] == full[:full.index("--steps")]
    assert part[part.index("--val-n"):] == full[full.index("--val-n"):]


def test_ev_jobs():
    for seed in (0, 1):
        jobs = P.ev_jobs(seed)
        names = [j["run"].rsplit("/", 1)[1] for j in jobs]
        assert len(set(names)) == 108 and all(n.endswith(f"_s{seed}_ev") for n in names)
        assert names == [P.ev_name(s, p, lr, seed) for s in P.EV_LRS for p in P.EV_PROMPTS for lr in P.EV_LRS[s]]
        for j in jobs:
            c, size = j["cmds"][0], j["run"].rsplit("/", 1)[1].split("_")[0]
            assert len(j["cmds"]) == 1  # no gate
            assert (int(value(c, "--micro")), int(value(c, "--decode-mem-gb"))) == P.EV_MEM[size, round(1 / j["share"])]
    assert collections.Counter(round(1 / j["share"]) for j in P.ev_jobs(0)) == {4: 12, 3: 24, 2: 42, 1: 30}


def test_rnd_plans():
    """A rounded-law ladder: the band ladder's runs from the rounded-law bases on the 2^20-puzzle band, --reward strict."""
    for band in P.RND_BANDS:
        plans = P.rnd_plans(band)
        assert list(plans) == [P.rnd_name(s, band, p, lr) for s, lrs in P.BAND_LRS.items() for lr in lrs for p in sorted(P.MID)]
        for (name, pl), old in zip(plans.items(), P.band_plans("b2").values()):
            (j,), (o,), size = pl["jobs"], old["jobs"], name.split("_")[0]
            c, w = j["cmds"][1], o["cmds"][1]
            assert pl["data"] == [f"chess_rlm_{band}"] and j["cmds"][0] == P.GATE_WU and c[-2:] == ["--reward", "strict"] and c[:-2] != w
            assert {w[i - 1] for i, (x, y) in enumerate(zip(c, w)) if x != y} == {"--base", "--data", "--out", "--wandb-id"}
            assert j["inputs"] == [value(c, "--base")] == [f"chess/bases/cot410tpp_rnd_{size}@1875"] and len(c) == len(w) + 2
            assert value(c, "--data") == f"data/chess_rlm_{band}" and value(c, "--out") == j["run"] == f"runs/chess_rlm_{band}/rls/{name}"
            assert value(c, "--wandb-id") == f"rls-{name}"
    assert P.rnd_name("100m", "b1", 32, 5.66e-5) == "100m_rnd_B1_b32x4_n16_lr5.66e-05_lv"


def test_rnd_small_plans():
    """The small-batch cells: one prompt per update; the 50m at 16 rollouts, the 100m at 16 and 8, the 200m at 16, 8 and 4, the
    group below 16 being the batch; 4,096 steps; the 16-rollout cell is rnd_job's at one prompt."""
    for band in P.RND_BANDS:
        plans = P.rnd_small_plans(band)
        assert list(plans) == [P.rnd_small_name(s, band, n, lr) for s, ns in P.RND_SMALL.items() for lr in P.BAND_LRS[s] for n in ns]
        for name, pl in plans.items():
            c, n = pl["jobs"][0]["cmds"][1], int(name.split("_n")[1].split("_")[0])
            assert (value(c, "--batch"), value(c, "--minibatches"), value(c, "--n"), value(c, "--steps")) == ("4", "4", str(n), "4096")
            assert rollouts(c) == int(value(c, "--val-rollouts")) == 2 ** 14 * n and c[-2:] == ["--reward", "strict"]
            size = name.split("_")[0]
            assert val_at(c) == [x for x in P.rnd_at(size) if x < 2 ** 14 * n] and pl["data"] == [f"chess_rlm_{band}"]
            assert val_at(c)[0] == P.RND_FIRST[size] and value(c, "--wandb-id") == f"rls-{name}" + "-r2" * (size != "50m")
    assert P.RND_SMALL == {"50m": (16,), "100m": (16, 8), "200m": (16, 8, 4)} and P.rnd_small_job("50m", "b2", 16, 8e-5) == P.rnd_job("50m", "b2", 1, 8e-5)
    assert P.rnd_small_name("200m", "b1", 4, 4e-5) == "200m_rnd_B1_b1x4_n4_lr4e-05_lv"
    # the first distilled checkpoint: 4,096 rollouts of the 50m, 2,048 of the 100m, 1,024 of the 200m, then four validations per doubling
    assert P.RND_FIRST == {"50m": 4096, "100m": 2048, "200m": 1024} and P.rnd_at("50m") == P.F_AT
    assert P.rnd_at("200m")[:9] == (1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096) and P.rnd_at("100m")[:5] == (2048, 2560, 3072, 3584, 4096)


def test_band_plans():
    """A band's ladder: 4 sizes x 2 rates x 8 batch sizes, one plan per run, keyed by the run name."""
    for band in ("b2", "B3"):
        plans = P.band_plans(band)
        assert list(plans) == [P.band_name(s, band, p, lr) for s, lrs in P.BAND_LRS.items() for lr in lrs for p in sorted(P.MID)]
        assert all(pl["data"] == [f"chess_rlb_{band.lower()}full"] and len(pl["jobs"]) == 1 for pl in plans.values())
        for name, pl in plans.items():
            c, size, p = pl["jobs"][0]["cmds"][1], name.split("_")[0], int(name.split("_b")[1].split("x")[0])
            assert rollouts(c) == int(value(c, "--val-rollouts")) == P.band_budget(size, p) == min(P.BAND_BUDGET[size], 2 ** 18 * p)
            assert int(value(c, "--steps")) <= 4096 and pl["jobs"][0]["cmds"][0] == P.GATE_WU
    assert P.band_job("200m", "b4", 256, 4e-5) == {
        "run": "runs/chess_rlb_b4full/rls/200m_5B_B4_b256x4_n16_lr4e-05_lv", "done": "COMPLETE.json",
        "inputs": ["chess/bases/cot410noinj_200m_5B@1875"], "share": 1.0, "gpus": 1, "cmds": [P.GATE_WU, [
            "fastrl.py", "--base", "chess/bases/cot410noinj_200m_5B@1875", "--data", "data/chess_rlb_b4full", "--out",
            "runs/chess_rlb_b4full/rls/200m_5B_B4_b256x4_n16_lr4e-05_lv", "--batch", "1024", "--minibatches", "4", "--n", "16",
            "--micro", "16", "--lr", "4e-05", "--seed", "0", "--steps", "64", "--val-rollouts", "1048576", "--val-at",
            *[str(x) for x in P.F_AT if x % 16384 == 0 and x < 2 ** 20], "--val-n", "32", "--save-val-ckpts", "--warmup-updates", "10",
            "--patience", "1000000", "--collapse", "0.5", "--fast", "--decode-mem-gb", "60", "--wandb-project", "synth-chess-rls",
            "--wandb-id", "rls-200m_5B_B4_b256x4_n16_lr4e-05_lv"]]}
    assert P.F_AT[:6] == (4096, 5120, 6144, 7168, 8192, 10240) and len(P.F_AT) == 48


def test_choose_giant_lrs(tmp_path):
    """Phase B's rates: the adjacent pair with the best mean score over the 64k .. 256k budgets."""
    for i, lr in enumerate(P.LRS):
        for p in P.G_A_PROMPTS:
            d = tmp_path / P.g_name(p, lr)
            d.mkdir()
            score = 0.5 + (0.2, 0.3, 0.35, 0.1, 0.0)[i] - 0.1 * (p != 2)  # the smallest batch, which validates at every budget, is best
            (d / "best.json").write_text(json.dumps({"history": [[k, score] for k in range(1, 2 ** 18 // (64 * p) + 1)]}))
    lrs, means = P.choose_giant_lrs(str(tmp_path))
    assert lrs == (P.LRS[1], P.LRS[2]) and means[P.LRS[2]] == pytest.approx(85) and means[P.LRS[4]] == pytest.approx(50)
    assert P.choose_giant_lrs(str(tmp_path / "none"))[1] == {lr: float("-inf") for lr in P.LRS}


def test_opd_plans(fam):
    """Every (teacher checkpoint, student, mb): the teacher is a validation's weights of an RL run, the rate 2x the
    student's RL rate at both mbs, one optimizer step per batch."""
    jobs = jobs_of(fam["opd"])
    assert len(jobs) == sum(len(ts) * len(O.STUDENTS[t]) * len(O.MBS) for t, ts in O.TEACHERS.items()) == 52
    for j in jobs:
        c = j["cmds"][-1]
        student = value(c, "--base").split("_")[1]
        assert re.fullmatch(r"runs/chess_rlb_b1full/rls/\w+5B_noinj_[\w.-]+_lv/ckpts/r\d{8}", value(c, "--teacher"))
        assert float(value(c, "--lr")) == O.OPD_LR[student] == pytest.approx(2 * O.STUDENT_LR[student], rel=0.01)
        assert (value(c, "--minibatches"), value(c, "--n"), value(c, "--steps")) == ("1", "1", "250")
        assert int(value(c, "--val-rollouts")) == 25 * int(value(c, "--batch")) and j["cmds"][:-1] == O.GATE_OPD
    assert O.opd_name("100m", "100m_5B_noinj_b2x4_n16_lr8e-05_lv", 6144, "20m", 32) == "opd_100m5B_b2x4_lr8e-05_r00006144_to_20m5B_mb32"
    node2 = jobs_of(fam["opd_node2"])  # the base as a teacher: the teacher size's base dir, named ..._base_to_...
    base = [j for j in node2 if "_base_to_" in j["run"]]
    assert len(base) == 6 and all(value(j["cmds"][-1], "--teacher") == P.f_base("200m") and j["inputs"][1] == P.f_base("200m") for j in base)
    assert all(j["share"] == 1 / 6 for j in node2) and {value(j["cmds"][-1], "--base") for j in node2} == {P.f_base(s) for s in ("20m", "50m", "100m")}


def test_chess_rl_plan(monkeypatch):
    """The first chess grid: runs done or stopped on S3 are left out; each pod's jobs are its own."""
    from plans import chess_rl_plan as C
    done = {"runs/chess/rl/20m_16B_s0_b16x4_n4_lr5e-05/COMPLETE.json", "runs/chess/rl/50m_1.1B_s0_b8x4_n16_lr2.5e-05/STOPPED.json"}
    monkeypatch.setattr(C, "s3_keys", lambda configs: set())
    all1, all2 = C.jobs("chess-rl1"), C.jobs("chess-rl2")
    assert (len(all1), len(all2)) == (19, 9) and not {j["run"] for j in all1} & {j["run"] for j in all2}
    assert all(value(j["cmds"][0], "--lr") == "2.5e-05" and value(j["cmds"][0], "--n") == "16" for j in all2)
    assert {x for j in all1 + all2 for x in j["cmds"][0] if x.startswith("--")} <= FLAGS
    monkeypatch.setattr(C, "s3_keys", lambda configs: done)
    assert (len(C.jobs("chess-rl1")), len(C.jobs("chess-rl2"))) == (18, 8)


def test_pt_iso_plan(tmp_path, monkeypatch):
    """The lr tuning of the chess_iso recipe: per size five rates sqrt-2 apart around 8e-3 (20m), 4e-3 (50m), 1.13e-2
    (10m) and 1.6e-2 (5m); every size at 1B tokens and at 1B x its forward FLOPs over the 5m's; 35 runs on 10 one-GPU
    pods, the five longest alone, the others in pods of about equal time, shortest first."""
    from plans import pt_iso_plan as T
    assert T.LRS == {"5m": [8e-3, 1.13e-2, 1.6e-2, 2.26e-2, 3.2e-2], "10m": [5.66e-3, 8e-3, 1.13e-2, 1.6e-2, 2.26e-2],
                     "20m": [4e-3, 5.66e-3, 8e-3, 1.13e-2, 1.6e-2], "50m": [2e-3, 2.83e-3, 4e-3, 5.66e-3, 8e-3]}
    assert T.budgets() == {"5m": [1e9], "10m": [1e9, 1.96e9], "20m": [1e9, 3.23e9], "50m": [1e9, 8.73e9]}
    plans, pods = T.plans(), T.pods()
    jobs = [j for p in plans.values() for j in p["jobs"]]
    assert list(plans) == [f"pt-iso-{i}" for i in range(10)] and all(p["data"] == ["chess_iso"] for p in plans.values())
    assert len(jobs) == len({j["run"] for j in jobs}) == 35 and all((j["share"], j["gpus"], j["done"]) == (1.0, 1, "DONE") for j in jobs)
    cmd = plans["pt-iso-0"]["jobs"][0]["cmds"][0]
    assert cmd[:9] == ["pretrain.py", "--data", "data/chess_iso", "--size", "50m", "--tokens", "8.73e+09", "--lr", "0.002"]
    assert value(cmd, "--out") == "runs/chess_iso/pretrain/50m_8.73B_lr0.002_s0" and value(cmd, "--wandb-project") == "synth-chess_iso"
    assert value(cmd, "--state-minutes") == "10" and value(cmd, "--wandb-id") == "chess_iso-50m_8.73B_lr0.002_s0"
    assert [p for p in pods if len(p) == 1] == [[("50m", 8.73e9, lr, 0)] for lr in T.LRS["50m"]]
    rest = [p for p in pods if len(p) > 1]
    times = [sum(T.hours(*r[:2]) for r in p) for p in rest]
    assert len(rest) == 5 and max(times) < 1.1 * min(times) < 1.1 * T.hours("50m", 8.73e9)
    assert all([T.hours(*r[:2]) for r in p] == sorted(T.hours(*r[:2]) for r in p) for p in rest)
    script("plans/pt_iso_plan.py", [str(tmp_path)], monkeypatch)
    assert sorted(os.listdir(tmp_path)) == [f"pt-iso-{i}.json" for i in range(10)]
    assert json.load(open(tmp_path / "pt-iso-7.json")) == plans["pt-iso-7"]
    # the later rounds: lower rates where the best one was the grid's lowest; no run twice
    more = {r: [j["run"].rsplit("/", 1)[1] for p in T.plans(r).values() for j in p["jobs"]] for r in T.MORE}
    assert set(more[1]) == {f"5m_1B_lr{lr}_s0" for lr in ("0.002", "0.00283", "0.004", "0.00566")} and list(T.plans(1)) == ["pt-iso-x1-0", "pt-iso-x1-1"]
    assert len(more[2]) == 12 and list(T.plans(2)) == [f"pt-iso-x2-{i}" for i in range(4)] and T.pods(2)[0] == [("50m", 8.73e9, 1.41e-3, 0)]
    assert len(more[3]) == 9 and all(n.endswith("_s1") for n in more[3]) and {n[:-1] + "0" for n in more[3]} <= set(every := [
        j["run"].rsplit("/", 1)[1] for j in jobs] + more[1] + more[2])  # a second seed of runs that exist
    assert len(every + more[3]) == len(set(every + more[3])) == 60
    script("plans/pt_iso_plan.py", [str(tmp_path), "2"], monkeypatch)
    assert json.load(open(tmp_path / "pt-iso-x2-3.json")) == T.plans(2)["pt-iso-x2-3"]


def test_pt_tpp_plan_off_the_line():
    """Round 17: the 5m, 10m and 20m at 200 and 500 tokens a parameter and the 20m and 50m at 20, a sweep of four steps
    by four rates each (128 runs on 24 one-GPU pods); a run's budget is its own tokens a parameter x the parameters, in
    the step's config, which holds that many tokens and the size; the earlier rounds' runs are as they were."""
    import plan as base
    from plans import pt_tpp_plan as T
    runs = T.runs(17)
    assert len(runs) == len(set(runs)) == 128 and {(r[0], r[4]) for r in runs} == set(T.OFF) and all(r[2] == 0 for r in runs)
    cells = {key: sorted((int(r[3].rsplit("_b", 1)[1]) if "_b" in r[3] else 512, r[1]) for r in runs if (r[0], r[4]) == key)
             for key in T.OFF}
    ladder = lambda first: [T.RUNG(k) for k in range(first, first + 4)]
    assert cells[("20m", 500)] == [(rows, lr) for rows in (64, 128, 256, 512) for lr in ladder(0)]
    assert cells[("5m", 200)] == [(rows, lr) for rows in (16, 32, 64, 128) for lr in ladder(1)] == cells[("20m", 20)]
    assert ladder(0) == [1e-3, 1.41e-3, 2e-3, 2.83e-3] and ladder(1)[-1] == 4e-3
    assert all(len(v) == 16 for v in cells.values())
    assert {(s, k): T.tokens(s, k) for s, k in T.OFF} == {
        ("5m", 200): 1.023e9, ("5m", 500): 2.558e9, ("10m", 200): 2.302e9, ("10m", 500): 5.754e9, ("20m", 200): 4.091e9,
        ("20m", 500): 1.023e10, ("20m", 20): 4.091e8, ("50m", 20): 9.44e8} and T.tokens("20m") == T.tokens("20m", 100) == 2.046e9
    plans = T.plans(17)
    jobs = [j for p in plans.values() for j in p["jobs"]]
    assert sorted(plans) == sorted(f"pt-tpp-r17-{i}" for i in range(24)) and len(jobs) == len({j["run"] for j in jobs}) == 128
    for (size, lr, seed, cfg, tpp), j in zip([r for rs in T.pods(17).values() for r in rs], jobs):
        train, export, _ = j["cmds"]
        tokens, c = T.tokens(size, tpp), base.config(cfg)
        assert j["run"] == f"runs/{cfg}/pretrain/{size}_{tokens / 1e9:g}B_lr{lr:g}_s0" and j["gpus"] == 1 and j["done"] == "NOCOT.json"
        assert value(train, "--tokens") == f"{tokens:g}" and value(train, "--data") == f"data/{cfg}" and value(train, "--lr") == f"{lr:g}"
        assert value(export, "--step") == str(int(tokens) // c["pretrain"]["step_tokens"])
        assert tokens <= 293.5e6 * c["corpus"]["files"] // c["corpus"]["part_files"] and size in c["pack"]["pretrain"]
    hours = [sum(T.hours(r[0], r[3], r[4]) for r in rs) for rs in T.pods(17).values()]
    assert 90 < sum(hours) < 110 and max(hours) < 1.25 * min(hours)
    assert abs(T.hours("20m", "chess_tpp100_b64", 500) / T.hours("20m", "chess_tpp100_b64") - 5) < 1e-9 and len(T.runs(16)[0]) == 4


def test_pt_tpp_plan_edges():
    """Round 18: the runs past the edges of round 17's sweeps (14 on 6 one-GPU pods): each is a cell round 17 lacks, of
    the same size and tokens a parameter, a step or a rate beyond that sweep's; its config holds the size and the tokens."""
    import plan as base
    from plans import pt_tpp_plan as T
    rows = lambda cfg: int(cfg.rsplit("_b", 1)[1]) if "_b" in cfg else 512
    runs, before = T.runs(18), T.runs(17)
    assert len(runs) == len(set(runs)) == 14 and not set(runs) & set(before) and all(r[2] == 0 for r in runs)
    assert {(r[0], r[4]) for r in runs} == set(T.EDGES) <= set(T.OFF)
    for size, lr, _, cfg, tpp in runs:
        steps_, first = T.OFF[(size, tpp)]
        lrs = [T.RUNG(k) for k in range(first, first + 4)]
        assert rows(cfg) < steps_[0] or lr < lrs[0] or lr > lrs[-1]  # past an edge of the sweep
        c = base.config(cfg)
        assert size in c["pack"]["pretrain"] and T.tokens(size, tpp) <= 293.5e6 * c["corpus"]["files"] // c["corpus"]["part_files"]
    cells = sorted((r[0], r[4], rows(r[3]), r[1]) for r in runs)
    assert cells == sorted([*(("20m", 20, 8, lr) for lr in (7.07e-4, 1e-3, 1.41e-3, 2e-3, 2.83e-3)), ("20m", 20, 16, 7.07e-4),
                            ("20m", 20, 16, 1e-3), ("20m", 20, 32, 1e-3), ("10m", 200, 64, 5.66e-3), ("10m", 200, 128, 5.66e-3),
                            *(("50m", 20, 16, lr) for lr in (1e-3, 1.41e-3, 2e-3)), ("5m", 500, 128, 5.66e-3)])
    plans = T.plans(18)
    jobs = [j for p in plans.values() for j in p["jobs"]]
    assert sorted(plans) == sorted(f"pt-tpp-r18-{i}" for i in range(6)) and len(jobs) == len({j["run"] for j in jobs}) == 14
    assert all(j["gpus"] == 1 and j["done"] == "NOCOT.json" for j in jobs)
    assert "runs/chess_tpp100_b8/pretrain/20m_0.4091B_lr0.000707_s0" in {j["run"] for j in jobs}
    assert max(sum(T.hours(r[0], r[3], r[4]) for r in rs) for rs in T.pods(18).values()) < 2


def test_pt_tpp_plan_edges_again():
    """Round 19: the 20m at 20 tokens a parameter at a step of 4,000 tokens (6 rows, its own config: the 20m's budget
    fits its two parts) from 2.5e-4 to 7.07e-4, and at 8,000 at 3.54e-4 and 5e-4: six runs no earlier round has, a pod each."""
    import plan as base
    from plans import pt_tpp_plan as T
    runs = T.runs(19)
    assert sorted((r[3], r[1]) for r in runs) == [*(("chess_tpp100_b4", lr) for lr in (2.5e-4, 3.54e-4, 5e-4, 7.07e-4)),
                                                  ("chess_tpp100_b8", 3.54e-4), ("chess_tpp100_b8", 5e-4)]
    assert all(r[0] == "20m" and r[2] == 0 and r[4] == 20 for r in runs) and not set(runs) & {*T.runs(17), *T.runs(18)}
    c = base.config("chess_tpp100_b4")
    same = lambda cfg: {k: v for k, v in cfg["pretrain"].items() if k not in ("batch", "step_tokens", "val_every", "log_every")}
    assert same(c) == same(base.config("chess_tpp100_b8")) and c["pretrain"]["step_tokens"] == 4000 and c["pretrain"]["batch"] == 6
    assert c["pretrain"]["val_every"] * 4000 == base.config("chess_tpp100")["pretrain"]["val_every"] * 512000
    assert T.tokens("20m", 20) <= 293.5e6 * c["corpus"]["files"] // c["corpus"]["part_files"] and "20m" in c["pack"]["pretrain"]
    plans = T.plans(19)
    jobs = [j for p in plans.values() for j in p["jobs"]]
    assert len(plans) == 6 and all(len(p["jobs"]) == 1 for p in plans.values())
    assert "runs/chess_tpp100_b4/pretrain/20m_0.4091B_lr0.00025_s0" in {j["run"] for j in jobs}
    train, export, _ = next(j for j in jobs if "b4" in j["run"])["cmds"]
    assert value(train, "--chunk") == "6" and value(export, "--step") == "102275" and value(train, "--data") == "data/chess_tpp100_b4"


def test_pt_tpp_plan_edges_10m_500():
    """Round 20: the 10m at 500 tokens a parameter past the ends of its sweep: 512k tokens a step (chess_tpp100) from
    2.83e-3 to 8e-3, 256k at 5.66e-3 and 8e-3, 128k and 64k at 1e-3; eight runs no earlier round has, a pod each."""
    import plan as base
    from plans import pt_tpp_plan as T
    runs = T.runs(20)
    assert sorted((r[3], r[1]) for r in runs) == sorted([*(("chess_tpp100", lr) for lr in (2.83e-3, 4e-3, 5.66e-3, 8e-3)),
        ("chess_tpp100_b256", 5.66e-3), ("chess_tpp100_b256", 8e-3), ("chess_tpp100_b128", 1e-3), ("chess_tpp100_b64", 1e-3)])
    assert all(r[0] == "10m" and r[2] == 0 and r[4] == 500 for r in runs) and not set(runs) & {r for k in (17, 18, 19) for r in T.runs(k)}
    for _, _, _, cfg, tpp in runs:
        c = base.config(cfg)
        assert "10m" in c["pack"]["pretrain"] and T.tokens("10m", tpp) == 5.754e9 <= 293.5e6 * c["corpus"]["files"] // c["corpus"]["part_files"]
    plans = T.plans(20)
    assert len(plans) == 8 and all(len(p["jobs"]) == 1 and p["jobs"][0]["gpus"] == 1 for p in plans.values())
    assert "runs/chess_tpp100/pretrain/10m_5.754B_lr0.008_s0" in {p["jobs"][0]["run"] for p in plans.values()}


def test_pt_tpp_plan_edges_20m_500():
    """Round 21: the 20m at 500 tokens a parameter past both ends of its sweep's diagonal: 1,024k tokens a step from
    2.83e-3 to 5.66e-3, 512k (chess_tpp100) at 4e-3 and 5.66e-3, 64k at 7.07e-4, 32k at 7.07e-4 and 1e-3; eight runs no
    earlier round has, a pod each."""
    import plan as base
    from plans import pt_tpp_plan as T
    runs = T.runs(21)
    assert sorted((r[3], r[1]) for r in runs) == sorted([*(("chess_tpp100_b1024", lr) for lr in (2.83e-3, 4e-3, 5.66e-3)),
        ("chess_tpp100", 4e-3), ("chess_tpp100", 5.66e-3), ("chess_tpp100_b64", 7.07e-4), ("chess_tpp100_b32", 7.07e-4),
        ("chess_tpp100_b32", 1e-3)])
    assert all(r[0] == "20m" and r[2] == 0 and r[4] == 500 for r in runs) and not set(runs) & {r for k in range(17, 21) for r in T.runs(k)}
    for _, _, _, cfg, tpp in runs:
        c = base.config(cfg)
        assert "20m" in c["pack"]["pretrain"] and T.tokens("20m", tpp) == 10.23e9 <= 293.5e6 * c["corpus"]["files"] // c["corpus"]["part_files"]
    plans = T.plans(21)
    assert len(plans) == 8 and all(len(p["jobs"]) == 1 and p["jobs"][0]["gpus"] == 1 for p in plans.values())
    assert "runs/chess_tpp100_b1024/pretrain/20m_10.23B_lr0.004_s0" in {p["jobs"][0]["run"] for p in plans.values()}


def test_pt_tpp_plan_standard():
    """The standard step and rate: the law continued in the compute (parameters x tokens) and rounded to a power of two
    and a rung. At 100 tokens a parameter the rounded law's recipes; at 500 the 5m, 10m and 20m are cells round 17 ran;
    a 410m on the 200m's tokens (twice its compute; not trained) would keep the step at a rung less."""
    from plans import pt_tpp_plan as T
    assert {size: T.standard(size, T.tokens(size)) for size in T.GPUS} == {
        "5m": (32, 2.83e-3), "10m": (64, 2.83e-3), "20m": (64, 2e-3), "50m": (128, 2e-3), "100m": (256, 2e-3),
        "200m": (512, 1.41e-3), "410m": (512, 1.41e-3)}
    assert {size: T.standard(size, T.tokens(size, tpp)) for size, tpp in T.BASES.items()} == {
        "5m": (64, 2.83e-3), "10m": (128, 2e-3), "20m": (128, 2e-3), "50m": (256, 2e-3), "100m": (512, 1.41e-3),
        "200m": (1024, 1.41e-3)}
    assert T.tokens("200m", 500) == 101.5e9 and T.standard("410m", 101.5e9) == (1024, 1e-3)
    assert T.standard("20m", T.tokens("20m")) == T.standard("50m", T.tokens("50m", 100 * (20455424 / 47201792) ** 2))  # one compute
    done = set(T.runs(17))
    for size in ("5m", "10m", "20m"):
        rows, lr = T.standard(size, T.tokens(size, 500))
        assert (size, lr, 0, f"chess_tpp100_b{rows}", 500) in done


def test_pt_tpp_plan_bases():
    """Round 22 (stopped): the 50m and the 100m at 500 tokens a parameter at their standard step and rate in the Lichess
    2022 corpus as released: the 50m alone in a one-GPU pod, the 100m on 2 GPUs with its own token budget."""
    from plans import pt_tpp_plan as T
    assert sorted(T.runs(22)) == [("100m", 1.41e-3, 0, "chess_l22", 500), ("50m", 2e-3, 0, "chess_l22_b256", 500)]
    plans = T.plans(22)
    assert sorted(plans) == ["pt-tpp-r22-0", "pt-tpp-r22-100m-lr0.00141-l22"]
    (small,), (big,) = plans["pt-tpp-r22-0"]["jobs"], plans["pt-tpp-r22-100m-lr0.00141-l22"]["jobs"]
    assert (small["run"], small["gpus"]) == ("runs/chess_l22_b256/pretrain/50m_23.6B_lr0.002_s0", 1)
    assert (big["run"], big["gpus"]) == ("runs/chess_l22/pretrain/100m_50.74B_lr0.00141_s0", 2)  # not the 10.15B of 100 a parameter
    assert small["cmds"][1][:5] == ["export.py", "--run", small["run"], "--step", "92187"] and big["cmds"][1][4] == "99101"


def test_pt_tpp_plan_bases_shuffled():
    """Round 23: the six models at 500 tokens a parameter, each at its standard step and rate in the shuffled Lichess 2022
    corpus's config of that step: the 5m to the 50m a one-GPU pod each, the 100m on 2 GPUs, the 200m on 8. Every config
    has chess_tpp100's recipe at its step with a validation every 20.48M tokens, rows that divide over the GPUs'
    forwards, and (corpus.parts) the parts its runs read."""
    import plan as base
    from plans import pt_tpp_plan as T
    want = {"5m": ("chess_l22s_b64", 2.83e-3, "2.558B", 39968, 1), "10m": ("chess_l22s_b128", 2e-3, "5.754B", 44953, 1),
            "20m": ("chess_l22s_b128", 2e-3, "10.23B", 79921, 1), "50m": ("chess_l22s_b256", 2e-3, "23.6B", 92187, 1),
            "100m": ("chess_l22s", 1.41e-3, "50.74B", 99101, 2), "200m": ("chess_l22s_b1024", 1.41e-3, "101.5B", 99121, 8)}
    assert sorted(T.runs(23)) == sorted((size, lr, 0, cfg, 500) for size, (cfg, lr, *_) in want.items())
    plans = T.plans(23)
    assert sorted(plans) == sorted(["pt-tpp-r23-0", "pt-tpp-r23-1", "pt-tpp-r23-2", "pt-tpp-r23-3", "pt-tpp-r23-100m-lr0.00141-l22s",
                                    "pt-tpp-r23-200m-lr0.00141-b1024"])
    jobs = {j["run"].split("/")[-1].split("_")[0]: (pod, j) for pod, p in plans.items() for j in p["jobs"]}
    assert all(len(p["jobs"]) == 1 for p in plans.values()) and sorted(jobs) == sorted(want)
    ref = base.config("chess_tpp100")["pretrain"]
    rest = lambda p: {k: v for k, v in p.items() if k not in ("batch", "step_tokens", "val_every", "log_every")}
    for size, (cfg, lr, budget, steps, gpus) in want.items():
        pod, job = jobs[size]
        assert (job["run"], job["gpus"]) == (f"runs/{cfg}/pretrain/{size}_{budget}_lr{lr:g}_s0", gpus)
        assert job["cmds"][1][job["cmds"][1].index("--step") + 1] == str(steps) and plans[pod]["data"] == [cfg, "chess_nocot"]
        c = base.config(cfg)
        p = c["pretrain"]
        assert p["batch"] * 1000 == p["step_tokens"] and p["batch"] % (c["pack"]["pretrain"][size]["chunk"] * gpus) == 0
        assert p["val_every"] * p["step_tokens"] == 20_480_000 and p["log_every"] == p["val_every"] and rest(p) == rest(ref)
        assert {k: v for k, v in c["corpus"].items() if k != "parts"} == base.config("chess_l22s")["corpus"]
        assert c["corpus"].get("parts", 10 ** 6) * 290e6 > T.tokens(size, 500)  # a part is about 293M tokens


def test_pt_tpp_plan(tmp_path, monkeypatch):
    """Pretraining at 100 tokens per non-embedding parameter: the budgets; round 0, seven rates sqrt-2 apart for the 5m ...
    100m (the 5m, 10m and 20m with two seeds); a job trains, exports its last checkpoint and runs the puzzles without CoT;
    the 100m's runs on 2 GPUs in pods of their own, the others over 12 one-GPU pods of about equal time."""
    from model import hf_config, init_weights
    from plans import pt_tpp_plan as T
    for size in ("5m", "20m"):
        w = init_weights(hf_config(size, 81, 1024, pad=None), 0)
        every = sum(v.numel() for v in w.values())
        assert T.parameters(size) == (every, every - w["model.embed_tokens.weight"].numel())
    assert T.parameters("100m") == (101_534_208, 101_472_000) and T.parameters("410m")[0] == 411_190_272
    assert {s: T.tokens(s) for s in T.GPUS} == {"5m": 5.117e8, "10m": 1.151e9, "20m": 2.046e9, "50m": 4.72e9, "100m": 1.015e10,
                                               "200m": 2.029e10, "410m": 4.111e10}
    assert [T.steps(s) for s in T.GPUS] == [999, 2248, 3996, 9218, 19824, 39628, 80292]
    rates = [2e-3, 2.83e-3, 4e-3, 5.66e-3, 8e-3, 1.13e-2, 1.6e-2]
    assert T.ROUNDS[0][1][("5m", 1)] == T.ROUNDS[0][1][("20m", 0)] == rates and T.ROUNDS[0][1][("50m", 0)] == [1.41e-3, *rates[:-1]]
    assert T.ROUNDS[0][1][("100m", 0)] == [1e-3, 1.41e-3, *rates[:-2]] and len(T.runs()) == 56
    plans, pods = T.plans(), T.pods()
    jobs = [j for p in plans.values() for j in p["jobs"]]
    assert len(jobs) == len({j["run"] for j in jobs}) == 56 and all(p["data"] == ["chess_tpp100", "chess_nocot"] for p in plans.values())
    assert all((j["share"], j["done"]) == (1.0, "NOCOT.json") and [c[0] for c in j["cmds"]] == ["pretrain.py", "export.py", "pretrain_eval.py"]
               for j in jobs)
    big = {pod: p for pod, p in plans.items() if "100m" in pod}
    assert sorted(big) == sorted(f"pt-tpp-r0-100m-lr{lr:g}" for lr in T.ROUNDS[0][1][("100m", 0)])
    assert all(len(p["jobs"]) == 1 and p["jobs"][0]["gpus"] == 2 for p in big.values())
    train, export, nocot = big["pt-tpp-r0-100m-lr0.004"]["jobs"][0]["cmds"]
    run = "runs/chess_tpp100/pretrain/100m_10.15B_lr0.004_s0"
    assert train[:9] == ["pretrain.py", "--data", "data/chess_tpp100", "--size", "100m", "--tokens", "1.015e+10", "--lr", "0.004"]
    assert value(train, "--out") == run and value(train, "--chunk") == "32" and value(train, "--wandb-id") == "chess_tpp100-100m_10.15B_lr0.004_s0"
    assert export == ["export.py", "--run", run, "--step", "19824", "--out", f"{run}/hf"]
    assert nocot == ["pretrain_eval.py", "eval", "--model", f"{run}/hf", "--puzzles", "data/chess_nocot/puzzles.json", "--out", f"{run}/NOCOT.json"]
    single = {pod: rs for pod, rs in pods.items() if pod not in big}
    assert list(single) == [f"pt-tpp-r0-{i}" for i in range(12)] and all(j["gpus"] == 1 for pod in single for j in plans[pod]["jobs"])
    assert [rs for rs in single.values() if len(rs) == 1] == [[("50m", lr, 0, "chess_tpp100")] for lr in T.ROUNDS[0][1][("50m", 0)]]
    rest = [rs for rs in single.values() if len(rs) > 1]
    times = [sum(T.hours(r[0]) for r in rs) for rs in rest]
    assert len(rest) == 5 and max(times) < 1.05 * min(times) < T.hours("50m")
    assert all([T.hours(r[0]) for r in rs] == sorted(T.hours(r[0]) for r in rs) for rs in rest)
    script("plans/pt_tpp_plan.py", [str(tmp_path)], monkeypatch)
    assert sorted(os.listdir(tmp_path)) == sorted(f"{pod}.json" for pod in plans)
    assert json.load(open(tmp_path / "pt-tpp-r0-9.json")) == plans["pt-tpp-r0-9"]
    # round 1: the 5m at two lower rates and with seeds 2 and 3; no run of round 0 again
    more = [j["run"].rsplit("/", 1)[1] for p in T.plans(1).values() for j in p["jobs"]]
    assert list(T.plans(1)) == [f"pt-tpp-r1-{i}" for i in range(3)] and len(more) == len(set(more)) == 22
    assert not set(more) & {j["run"].rsplit("/", 1)[1] for j in jobs} and all(n.startswith("5m_0.5117B_lr") for n in more)
    assert sum(n.endswith(("_s0", "_s1")) for n in more) == 4 and {n for n in more if n.endswith("_s0")} == {"5m_0.5117B_lr0.001_s0", "5m_0.5117B_lr0.00141_s0"}
    script("plans/pt_tpp_plan.py", [str(tmp_path), "1"], monkeypatch)
    assert json.load(open(tmp_path / "pt-tpp-r1-2.json")) == T.plans(1)["pt-tpp-r1-2"]
    # round 2: the 20m from 1e-3 to 3.2e-2, the 10m and the 20m with seeds 2 and 3; no earlier run again
    wide = [j["run"].rsplit("/", 1)[1] for p in T.plans(2).values() for j in p["jobs"]]
    assert list(T.plans(2)) == [f"pt-tpp-r2-{i}" for i in range(10)] and len(wide) == len(set(wide)) == 44
    assert not set(wide) & ({j["run"].rsplit("/", 1)[1] for j in jobs} | set(more))
    assert {n for n in wide if n.endswith("_s0")} == {f"20m_2.046B_lr{lr}_s0" for lr in ("0.001", "0.00141", "0.0226", "0.032")}
    assert sum(n.startswith("10m_1.151B_lr") for n in wide) == 14 and sum(n.endswith("_s3") for n in wide) == 18
    # round 3: the 200m at three rates, 8 GPUs a run, a pod each
    big = T.plans(3)
    assert list(big) == [f"pt-tpp-r3-200m-lr{lr}" for lr in ("0.001", "0.00141", "0.002")]
    job = big["pt-tpp-r3-200m-lr0.002"]["jobs"][0]
    assert job["gpus"] == 8 and job["run"] == "runs/chess_tpp100/pretrain/200m_20.29B_lr0.002_s0" and value(job["cmds"][0], "--chunk") == "32"
    assert job["cmds"][1] == ["export.py", "--run", job["run"], "--step", "39628", "--out", f"{job['run']}/hf"]
    # round 4: the 200m at one higher rate and the 410m at one rate, 8 GPUs a run, a pod each
    last = T.plans(4)
    assert list(last) == ["pt-tpp-r4-200m-lr0.00283", "pt-tpp-r4-410m-lr0.00141"]
    assert last["pt-tpp-r4-200m-lr0.00283"]["jobs"][0]["run"] == "runs/chess_tpp100/pretrain/200m_20.29B_lr0.00283_s0"
    job = last["pt-tpp-r4-410m-lr0.00141"]["jobs"][0]
    assert job["gpus"] == 8 and job["run"] == "runs/chess_tpp100/pretrain/410m_41.11B_lr0.00141_s0" and value(job["cmds"][0], "--chunk") == "16"
    assert job["cmds"][1] == ["export.py", "--run", job["run"], "--step", "80292", "--out", f"{job['run']}/hf"]
    assert job["done"] == "NOCOT.json" and job["cmds"][2][:2] == ["pretrain_eval.py", "eval"]
    # round 5: the 5m, 10m and 20m at a smaller step (their own configs and data), nine or ten rates, seeds 0 to 3
    small = T.plans(5)
    assert list(small) == [f"pt-tpp-r5-{i}" for i in range(12)]
    sjobs = [j for p in small.values() for j in p["jobs"]]
    assert len(sjobs) == len({j["run"] for j in sjobs}) == 4 * (9 + 9 + 10)
    for size, cfg, n, lrs in (("5m", "chess_tpp100_b64", 7995, ("0.0005", "0.008")), ("10m", "chess_tpp100_b128", 8992, ("0.000707", "0.0113")),
                              ("20m", "chess_tpp100_b256", 7992, ("0.001", "0.0226"))):
        mine = [j for j in sjobs if j["run"].startswith(f"runs/{cfg}/pretrain/{size}_")]
        rates = sorted({float(value(j["cmds"][0], "--lr")) for j in mine})
        assert len(mine) == 4 * len(rates) and (f"{rates[0]:g}", f"{rates[-1]:g}") == lrs
        assert all(abs(b / a - 2 ** 0.5) < 0.01 for a, b in zip(rates, rates[1:]))
        for j in mine:
            assert value(j["cmds"][0], "--data") == f"data/{cfg}" and value(j["cmds"][0], "--chunk") == "64" and j["gpus"] == 1
            assert value(j["cmds"][0], "--wandb-project") == f"synth-{cfg}" and j["cmds"][1][2:5] == [j["run"], "--step", str(n)]
    assert sum(len(p["jobs"]) for p in small.values()) == len(sjobs)
    for p in small.values():
        assert p["data"] == sorted({j["run"].split("/")[1] for j in p["jobs"]}) + ["chess_nocot"]
    # round 6: the 5m and the 10m at two higher rates each, at their smaller step; no run of round 5 again
    more = [j["run"] for p in T.plans(6).values() for j in p["jobs"]]
    assert list(T.plans(6)) == [f"pt-tpp-r6-{i}" for i in range(4)] and len(more) == len(set(more)) == 16 and not set(more) & {j["run"] for j in sjobs}
    assert {r.rsplit("_s", 1)[0] for r in more} == {f"runs/chess_tpp100_b64/pretrain/5m_0.5117B_lr{lr}" for lr in ("0.0113", "0.016")} | \
        {f"runs/chess_tpp100_b128/pretrain/10m_1.151B_lr{lr}" for lr in ("0.016", "0.0226")}
    # round 7: the 5m, 10m and 20m at half and a quarter of their step (a key's third item: the config), three rates, two seeds
    half = [j for p in T.plans(7).values() for j in p["jobs"]]
    assert list(T.plans(7)) == [f"pt-tpp-r7-{i}" for i in range(4)] and len(half) == len({j["run"] for j in half}) == 36
    assert not {j["run"] for j in half} & ({j["run"] for j in sjobs} | set(more))
    for size, cfg, rows, n in (("5m", "chess_tpp100_b32", 34, 15990), ("5m", "chess_tpp100_b16", 18, 31981), ("10m", "chess_tpp100_b64", 64, 17984),
                               ("10m", "chess_tpp100_b32", 34, 35968), ("20m", "chess_tpp100_b128", 64, 15984), ("20m", "chess_tpp100_b64", 64, 31968)):
        mine = [j for j in half if j["run"].startswith(f"runs/{cfg}/pretrain/{size}_")]
        assert len(mine) == 6 and {value(j["cmds"][0], "--chunk") for j in mine} == {str(rows)} and {j["cmds"][1][4] for j in mine} == {str(n)}
        assert T.plan.config(cfg)["pretrain"]["batch"] % rows == 0 and {value(j["cmds"][0], "--data") for j in mine} == {f"data/{cfg}"}
    # round 8: the 50m (one-GPU pods) and the 100m (a two-GPU pod a run, its config in the pod's name) at 256 and 128 rows
    big = T.plans(8)
    assert sorted(big) == sorted([f"pt-tpp-r8-{i}" for i in range(6)] + [f"pt-tpp-r8-100m-lr{lr}-b256" for lr in ("0.001", "0.002", "0.004")]
                                 + [f"pt-tpp-r8-100m-lr{lr}-b128" for lr in ("0.000707", "0.00141", "0.00283")])
    job = big["pt-tpp-r8-100m-lr0.00141-b128"]["jobs"][0]
    assert job["gpus"] == 2 and job["run"] == "runs/chess_tpp100_b128/pretrain/100m_10.15B_lr0.00141_s0" and job["cmds"][1][4] == "79296"
    assert value(job["cmds"][0], "--chunk") == "32" and big["pt-tpp-r8-100m-lr0.00141-b128"]["data"] == ["chess_tpp100_b128", "chess_nocot"]
    # round 9: the 10m and the 20m at 64 rows on the ladder with seeds 0 to 3 (the runs round 7 lacks), the 20m at 34 rows
    fine = [j for p in T.plans(9).values() for j in p["jobs"]]
    both = {j["run"] for j in fine} | {j["run"] for j in half}
    assert list(T.plans(9)) == [f"pt-tpp-r9-{i}" for i in range(6)] and len(fine) == 36 and len(both) == 72
    assert {f"runs/chess_tpp100_b64/pretrain/10m_1.151B_lr{lr}_s{s}" for lr in ("0.00141", "0.002", "0.00283", "0.004", "0.00566") for s in range(4)} <= both
    assert {f"runs/chess_tpp100_b64/pretrain/20m_2.046B_lr{lr}_s{s}" for lr in ("0.001", "0.00141", "0.002", "0.00283", "0.004") for s in range(4)} <= both
    deep = [j for j in fine if "_b32/" in j["run"]]
    assert sorted(j["run"] for j in deep) == sorted(f"runs/chess_tpp100_b32/pretrain/20m_2.046B_lr{lr}_s{s}"
                                                    for lr in ("0.000707", "0.00141", "0.00283") for s in (0, 1))
    assert {j["cmds"][1][4] for j in deep} == {"63937"} and {value(j["cmds"][0], "--chunk") for j in deep} == {"34"}
    # round 10: the 50m at 256 rows at the two ladder neighbours of 4e-3, a pod each
    assert {pod: [j["run"] for j in p["jobs"]] for pod, p in T.plans(10).items()} == {
        f"pt-tpp-r10-{i}": [f"runs/chess_tpp100_b256/pretrain/50m_4.72B_lr{lr}_s0"] for i, lr in enumerate(("0.00283", "0.00566"))}
    assert {j["cmds"][1][4] for p in T.plans(10).values() for j in p["jobs"]} == {"18437"}
    # round 11: the 10m at 64 rows at 8e-3, seeds 0 to 3 over two pods
    assert sorted(j["run"] for p in T.plans(11).values() for j in p["jobs"]) == [f"runs/chess_tpp100_b64/pretrain/10m_1.151B_lr0.008_s{s}" for s in range(4)]
    assert [len(p["jobs"]) for p in T.plans(11).values()] == [2, 2] and list(T.plans(11)) == ["pt-tpp-r11-0", "pt-tpp-r11-1"]
    fifty = [j for i in range(6) for j in big[f"pt-tpp-r8-{i}"]["jobs"]]
    assert len(fifty) == 6 and {j["cmds"][1][4] for j in fifty} == {"18437", "36875"} and all(len(big[f"pt-tpp-r8-{i}"]["jobs"]) == 1 for i in range(6))
    # rounds 12 to 14: the full sweeps for the law of the step and the rate (GRID), only the runs rounds 0 to 11 lack
    before = {r for rnd in range(12) for r in T.runs(rnd)}
    grid = {rnd: T.runs(rnd) for rnd in (12, 13, 14)}
    every = [r for rs in grid.values() for r in rs]
    assert [len(grid[rnd]) for rnd in (12, 13, 14)] == [264, 7, 8] and len(set(every)) == len(every) and not set(every) & before
    for size, cfgs in T.GRID.items():  # with the earlier rounds every sweep of GRID is whole
        for cfg, (first, last, seeds) in cfgs.items():
            assert {(size, T.RUNG(k), seed, cfg) for k in range(first, last + 1) for seed in range(seeds)} <= before | set(every)
    assert {r[0] for r in grid[12]} == {"5m", "10m", "20m", "50m"} and {r[0] for r in grid[13] + grid[14]} == {"100m"}
    wide = T.plans(12)
    assert list(wide) == [f"pt-tpp-r12-{i}" for i in range(16)] and sum(len(p["jobs"]) for p in wide.values()) == 264
    load = [sum(T.hours(r[0], r[3]) for r in rs) for rs in T.pods(12).values()]  # by the measured minutes of a job at its step
    assert max(load) - min(load) < 0.5 and 100 < sum(load) < 110
    wjobs = {j["run"]: j for p in wide.values() for j in p["jobs"]}
    for run, rows, n in (("runs/chess_tpp100_b8/pretrain/5m_0.5117B_lr0.001_s3", 10, 63962), ("runs/chess_tpp100_b16/pretrain/10m_1.151B_lr0.002_s1", 18, 71937),
                         ("runs/chess_tpp100_b16/pretrain/20m_2.046B_lr0.000354_s0", 18, 127875), ("runs/chess_tpp100_b64/pretrain/50m_4.72B_lr0.000707_s0", 64, 73750),
                         ("runs/chess_tpp100_b256/pretrain/10m_1.151B_lr0.016_s2", 64, 4496), ("runs/chess_tpp100_b128/pretrain/5m_0.5117B_lr0.0113_s0", 128, 3997)):
        j, cfg = wjobs[run], run.split("/")[1]
        assert value(j["cmds"][0], "--chunk") == str(rows) and j["cmds"][1][4] == str(n) and j["gpus"] == 1
        assert T.plan.config(cfg)["pretrain"]["batch"] % rows == 0 and value(j["cmds"][0], "--data") == f"data/{cfg}"
    assert "runs/chess_tpp100_b16/pretrain/10m_1.151B_lr0.002_s2" not in wjobs  # two seeds at 18 rows for the 10m and the 20m
    top, low = T.plans(13), T.plans(14)
    assert sorted(top) == sorted([f"pt-tpp-r13-100m-lr{lr}-b1024" for lr in ("0.00141", "0.002", "0.00283", "0.004", "0.00566")]
                                 + [f"pt-tpp-r13-100m-lr{lr}-b256" for lr in ("0.00141", "0.00283")])
    assert sorted(low) == sorted([f"pt-tpp-r14-100m-lr{lr}-b128" for lr in ("0.0005", "0.001", "0.002")]
                                 + [f"pt-tpp-r14-100m-lr{lr}-b64" for lr in ("0.00025", "0.000354", "0.0005", "0.000707", "0.001")])
    job = top["pt-tpp-r13-100m-lr0.004-b1024"]["jobs"][0]
    assert job["gpus"] == 2 and job["run"] == "runs/chess_tpp100_b1024/pretrain/100m_10.15B_lr0.004_s0" and job["cmds"][1][4] == "9912"
    assert value(job["cmds"][0], "--chunk") == "32" and top["pt-tpp-r13-100m-lr0.004-b1024"]["data"] == ["chess_tpp100_b1024", "chess_nocot"]
    job = low["pt-tpp-r14-100m-lr0.0005-b64"]["jobs"][0]
    assert job["gpus"] == 2 and job["run"] == "runs/chess_tpp100_b64/pretrain/100m_10.15B_lr0.0005_s0" and job["cmds"][1][4] == "158593"
    assert value(job["cmds"][0], "--chunk") == "32"
    # round 15: a second seed of the 50m at every rate of its 64, 128 and 256 rows, a pod a run
    again = T.plans(15)
    assert list(again) == [f"pt-tpp-r15-{i}" for i in range(16)] and all(len(p["jobs"]) == 1 and p["jobs"][0]["gpus"] == 1 for p in again.values())
    assert {p["jobs"][0]["run"] for p in again.values()} == {
        f"runs/chess_tpp100_b{rows}/pretrain/50m_4.72B_lr{lr}_s1"
        for rows, lrs in ((64, ("0.000707", "0.001", "0.00141", "0.002", "0.00283")), (128, ("0.001", "0.00141", "0.002", "0.00283", "0.004", "0.00566")),
                          (256, ("0.002", "0.00283", "0.004", "0.00566", "0.008"))) for lr in lrs}
    assert {(size, lr, 0, cfg) for size, lr, _, cfg in T.runs(15)} <= before | set(every)  # each the second seed of a run of an earlier round
    # round 16: every size at the law's step (a config of its own) and rate
    law = T.plans(16)
    assert sorted(law) == sorted([f"pt-tpp-r16-{i}" for i in range(4)] + ["pt-tpp-r16-100m-lr0.00171-b255", "pt-tpp-r16-200m-lr0.00149-b423", "pt-tpp-r16-410m-lr0.0013-b709"])
    ljobs = {j["run"]: j for p in law.values() for j in p["jobs"]}
    assert len(ljobs) == 17 and sum(len(law[f"pt-tpp-r16-{i}"]["jobs"]) for i in range(4)) == 14
    n = {z: T.parameters(z)[1] for z in T.LAW}
    for size, (cfg, lr) in T.LAW.items():  # the law, to 1,000 tokens and 3 figures
        st = T.plan.config(cfg)["pretrain"]["step_tokens"]
        assert st == round(79.3e3 * (n[size] / n["20m"]) ** 0.73, -3) and cfg == f"chess_tpp100_b{st // 1000}"
        assert lr == float(f"{2.36e-3 * (n[size] / n['20m']) ** -0.20:.3g}")
    for run, gpus, chunk, steps in (("runs/chess_tpp100_b29/pretrain/5m_0.5117B_lr0.00311_s3", 1, 31, 17644), ("runs/chess_tpp100_b52/pretrain/10m_1.151B_lr0.00265_s0", 1, 53, 22134),
                                    ("runs/chess_tpp100_b79/pretrain/20m_2.046B_lr0.00236_s2", 1, 40, 25898), ("runs/chess_tpp100_b146/pretrain/50m_4.72B_lr0.002_s1", 1, 49, 32328),
                                    ("runs/chess_tpp100_b255/pretrain/100m_10.15B_lr0.00171_s0", 2, 32, 39803), ("runs/chess_tpp100_b423/pretrain/200m_20.29B_lr0.00149_s0", 8, 26, 47966),
                                    ("runs/chess_tpp100_b709/pretrain/410m_41.11B_lr0.0013_s0", 8, 15, 57983)):
        j, cfg = ljobs[run], T.plan.config(run.split("/")[1])
        assert j["gpus"] == gpus and value(j["cmds"][0], "--chunk") == str(chunk) and j["cmds"][1][4] == str(steps)
        assert cfg["pretrain"]["batch"] % (chunk * gpus) == 0 and cfg["pretrain"]["batch"] * 1024 >= cfg["pretrain"]["step_tokens"] + 2000
        assert {k: v for k, v in cfg["pretrain"].items() if k in ("context", "warmup", "min_lr", "weight_decay", "data_seed", "saves")} == {
            k: v for k, v in T.plan.config("chess_tpp100")["pretrain"].items() if k in ("context", "warmup", "min_lr", "weight_decay", "data_seed", "saves")}
    assert "runs/chess_tpp100_b146/pretrain/50m_4.72B_lr0.002_s2" not in ljobs and "runs/chess_tpp100_b255/pretrain/100m_10.15B_lr0.00171_s1" not in ljobs


def script(path, argv, monkeypatch, env=()):
    for k, v in env:
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sys, "argv", [path, *argv])
    runpy.run_path(os.path.join(SYNTH, path), run_name="__main__")


def test_scripts_write_their_plans(tmp_path, monkeypatch, capsys):
    """The builders as commands: the plan files they write."""
    files = lambda d: sorted(os.listdir(d))
    for d in ("rls", "band", "sft"):
        (tmp_path / d).mkdir()
    script("plans/rl_scale_plan.py", [str(tmp_path / "rls")], monkeypatch)
    names = files(tmp_path / "rls")
    assert collections.Counter(n.split("-")[0] for n in names) == {"rls20r": 15, "rls50m": 14, "rls100m": 8, "rls2": 12}
    assert json.load(open(tmp_path / "rls" / "rls2-big.json")) == P.plans()["big"]
    script("plans/opd_plan.py", [str(tmp_path / "opd")], monkeypatch)
    script("plans/opd_plan.py", [str(tmp_path / "opd"), "node"], monkeypatch)
    assert len(files(tmp_path / "opd")) == 53 and json.load(open(tmp_path / "opd" / "opd-node.json")) == O.node_plan()[0]
    script("plans/rl_band_plan.py", [str(tmp_path / "band")], monkeypatch)
    assert files(tmp_path / "band") == sorted(f"rlb-{s}-{b}.json" for s in B.PROMPTS for b in B.BANDS)
    script("plans/sft_plan_cot410.py", [str(tmp_path / "sft"), "20m_5B_lr0.003_s0", "410m_1B_lr1e-3_s0"], monkeypatch)
    assert files(tmp_path / "sft") == ["cot410-20m-5B.json", "cot410-410m-1B.json"]
    plan = json.load(open(tmp_path / "sft" / "cot410-410m-1B.json"))
    assert plan["data"] == ["chess_cot410_inj", "chess_cot410_noinj"] and [j["cmds"][0][0] for j in plan["jobs"]] == ["sft.py"] * 2 + ["eval_curve.py"] * 2
    sft, ev = plan["jobs"][1], plan["jobs"][3]
    assert sft["run"] == "runs/chess_cot410_noinj/sft/410m_1B_lr1e-3_s0_sftlr0.001" and ev["inputs"] == [sft["run"]]
    assert sft["inputs"] == ["chess/bases_pt/410m_1B_lr1e-3_s0"] and sft["cmds"][0][sft["cmds"][0].index("--chunk") + 1] == "4"
    script("plans/sft_plan_cot410.py", [str(tmp_path / "sft"), "20m_5B_lr0.003_s0"], monkeypatch, env=[("VARIANTS", "noinj")])
    assert [j["run"].split("/")[1:3] for j in json.load(open(tmp_path / "sft" / "cot410-20m-5B.json"))["jobs"]] == [
        ["chess_cot410_noinj", "sft"], ["chess_cot410_noinj", "sft_eval"]]
    script("plans/sft_plan_cot410.py", [str(tmp_path / "sft"), "100m_10.15B_lr0.004_s0"], monkeypatch, env=[("VARIANTS", "noinj"), ("TRACES", "cot410tpp")])
    plan = json.load(open(tmp_path / "sft" / "cot410tpp-100m-10.15B.json"))
    assert plan["data"] == ["chess_cot410tpp_noinj"] and [j["run"] for j in plan["jobs"]] == [
        "runs/chess_cot410tpp_noinj/sft/100m_10.15B_lr0.004_s0_sftlr0.004", "runs/chess_cot410tpp_noinj/sft_eval/100m_10.15B_lr0.004_s0_sftlr0.004"]
    sft = plan["jobs"][0]["cmds"][0]
    assert sft[:3] == ["sft.py", "--data", "data/chess_cot410tpp_noinj"] and value(sft, "--init") == "chess/bases_pt/100m_10.15B_lr0.004_s0"
    assert value(sft, "--lr") == "0.004" and value(sft, "--chunk") == "8" and value(sft, "--wandb-project") == "synth-chess_cot410tpp_noinj-sft"
    (tmp_path / "gen").mkdir()
    script("plans/cot_gen_plan.py", [str(tmp_path / "gen"), "410m_41.11B_lr0.002_s0", "cot410tpp"], monkeypatch)
    assert files(tmp_path / "gen") == [f"cotgen-cot410tpp-{i}.json" for i in range(4)]
    gen = [json.load(open(tmp_path / "gen" / f)) for f in files(tmp_path / "gen")]
    shards = [j["run"] for p in gen for j in p["jobs"]]
    assert all(p["data"] == [] and len(p["jobs"]) == 4 for p in gen) and sorted(shards) == [f"chess/cot410tpp/gen/shard-{k:02d}" for k in range(16)]
    job = gen[1]["jobs"][2]
    assert job["run"] == "chess/cot410tpp/gen/shard-09" and job["inputs"] == ["chess/bases_pt/410m_41.11B_lr0.002_s0", "chess/pylib", "chess/cot410/in"]
    assert job["cmds"] == [["datagen/cot_gen.py", "gen", "--puzzles", "chess/cot410/in/puzzles.json", "--model", "chess/bases_pt/410m_41.11B_lr0.002_s0",
                            "--pylib", "chess/pylib", "--shard", "9", "--shards", "16", "--out", "chess/cot410tpp/gen/shard-09"]]


def test_trace_length_ablation(tmp_path, monkeypatch):
    """The trace-length ablation (2026-12-19): the three datasets differ in their traces only and are
    chess_cot410tpp_full_noinj otherwise (full answers, no <eos> in the SFT loss); the traces come from the 200m of round
    23; each of that round's six models is fine-tuned on each dataset at its pretraining rate, with its evaluation curve."""
    import plan as base
    from plans import pt_tpp_plan as T
    sets = ("cot200", "cot200k4", "cot200k2", "cot200c4k2")  # c4k2: a search over 4 first moves (samples of its own)
    files = lambda d: sorted(os.listdir(d))
    ref = base.config("chess_cot410tpp_full_noinj")
    for name in sets:
        c = base.config(f"chess_{name}_noinj")
        assert c["task"]["traces"] == f"/tmp/jw_chess/traces/{name}_noinj" and c["sft"]["eos_loss"] is False
        assert {**c, "name": ref["name"], "task": {**c["task"], "traces": ref["task"]["traces"]}} == ref
    runs = {j["run"].split("/")[-1].split("_")[0]: j["run"].split("/")[-1] + "_l22s" for p in T.plans(23).values() for j in p["jobs"]}
    assert runs == {"5m": "5m_2.558B_lr0.00283_s0_l22s", "10m": "10m_5.754B_lr0.002_s0_l22s", "20m": "20m_10.23B_lr0.002_s0_l22s",
                    "50m": "50m_23.6B_lr0.002_s0_l22s", "100m": "100m_50.74B_lr0.00141_s0_l22s", "200m": "200m_101.5B_lr0.00141_s0_l22s"}
    (tmp_path / "gen").mkdir()
    script("plans/cot_gen_plan.py", [str(tmp_path / "gen"), runs["200m"], "cot200"], monkeypatch)
    gen = [j for f in files(tmp_path / "gen") for j in json.load(open(tmp_path / "gen" / f))["jobs"]]
    assert sorted(j["run"] for j in gen) == [f"chess/cot200/gen/shard-{k:02d}" for k in range(16)]
    assert all(value(j["cmds"][0], "--model") == j["inputs"][0] == "chess/bases_pt/200m_101.5B_lr0.00141_s0_l22s" for j in gen)
    assert all("--candidates" not in j["cmds"][0] for j in gen)
    (tmp_path / "gen4").mkdir()
    script("plans/cot_gen_plan.py", [str(tmp_path / "gen4"), runs["200m"], "cot200c4"], monkeypatch, env=[("CANDIDATES", "4")])
    monkeypatch.delenv("CANDIDATES")
    gen4 = [j for f in files(tmp_path / "gen4") for j in json.load(open(tmp_path / "gen4" / f))["jobs"]]
    assert sorted(j["run"] for j in gen4) == [f"chess/cot200c4/gen/shard-{k:02d}" for k in range(16)]
    assert all(j["cmds"][0][-2:] == ["--candidates", "4"] and j["cmds"][0][:-2] == [c.replace("cot200", "cot200c4") for c in g["cmds"][0]]
               for j, g in zip(sorted(gen4, key=lambda j: j["run"]), sorted(gen, key=lambda j: j["run"])))
    for name in sets:
        (tmp_path / name).mkdir()
        script("plans/sft_plan_cot410.py", [str(tmp_path / name), *runs.values()], monkeypatch, env=[("VARIANTS", "noinj"), ("TRACES", name)])
        assert len(files(tmp_path / name)) == 6
        for size, run in runs.items():
            plan = json.load(open(tmp_path / name / f"{name}-{size}-{run.split('_')[1]}.json"))
            sft, ev = plan["jobs"]
            lr = run.split("_lr")[1].split("_")[0]
            assert plan["data"] == [f"chess_{name}_noinj"] and sft["run"] == f"runs/chess_{name}_noinj/sft/{run}_sftlr{lr}"
            assert ev["run"] == f"runs/chess_{name}_noinj/sft_eval/{run}_sftlr{lr}" and ev["inputs"] == [sft["run"]]
            c = sft["cmds"][0]
            assert c[:3] == ["sft.py", "--data", f"data/chess_{name}_noinj"] and value(c, "--init") == f"chess/bases_pt/{run}" == sft["inputs"][0]
            assert value(c, "--lr") == lr and value(c, "--chunk") == ("8" if size in ("100m", "200m") else "16")
            assert value(ev["cmds"][0], "--n") == "16" and value(ev["cmds"][0], "--every") == "250"


def test_sft_on_320k_traces_outside_the_rl_sets(tmp_path, monkeypatch):
    """The cot320 sets (2026-12-20): chess_cot200_noinj with their own traces and an SFT of 5,000 steps, one pass over
    320,000 traces of 64 a step, warmup 250 (5%); the samples come from the puzzles of datagen/sft_pool.py; the
    evaluation curve reads every 1,000th step, each of them a saved checkpoint."""
    import plan as base
    from datagen import sft_pool
    ref = base.config("chess_cot200_noinj")
    assert sum(sft_pool.N_TRAIN.values()) == 320_000 == 5000 * ref["sft"]["batch"] and sft_pool.BANDS == ("B1", "B2", "B3")
    for name in ("cot320", "cot320k4", "cot320k2"):
        c = base.config(f"chess_{name}_noinj")
        s = c["sft"]
        assert c["task"]["traces"] == f"/tmp/jw_chess/traces/{name}_noinj" and c["task"]["bos"] is True and s["eos_loss"] is False
        assert (s["max_steps"], s["decay_steps"], s["warmup"], s["save_every"]) == (5000, 5000, 250, 500) and 1000 % s["save_every"] == 0
        same = lambda cfg: {**cfg, "name": "", "task": {**cfg["task"], "traces": ""},
                            "sft": {k: v for k, v in cfg["sft"].items() if k not in ("max_steps", "decay_steps", "warmup", "save_every", "screen_every", "val_every")}}
        assert same(c) == same(ref)
    run = "100m_50.74B_lr0.00141_s0_l22s"
    for d in ("gen", "sft"):
        (tmp_path / d).mkdir()
    script("plans/cot_gen_plan.py", [str(tmp_path / "gen"), run, "cot320"], monkeypatch, env=[("PUZZLES", "chess/cot320/in")])
    monkeypatch.delenv("PUZZLES")
    job = json.load(open(tmp_path / "gen" / "cotgen-cot320-2.json"))["jobs"][1]
    assert job["run"] == "chess/cot320/gen/shard-06" and job["inputs"] == [f"chess/bases_pt/{run}", "chess/pylib", "chess/cot320/in"]
    assert value(job["cmds"][0], "--puzzles") == "chess/cot320/in/puzzles.json" and "--candidates" not in job["cmds"][0]
    (tmp_path / "gen32").mkdir()
    script("plans/cot_gen_plan.py", [str(tmp_path / "gen32"), run, "cot320", "8"], monkeypatch, env=[("PUZZLES", "chess/cot320/in"), ("SHARDS", "32")])
    monkeypatch.delenv("PUZZLES")
    monkeypatch.delenv("SHARDS")
    wide = [json.load(open(tmp_path / "gen32" / f)) for f in sorted(os.listdir(tmp_path / "gen32"))]
    assert len(wide) == 8 and all(len(p["jobs"]) == 4 for p in wide)
    assert sorted(j["run"] for p in wide for j in p["jobs"]) == [f"chess/cot320/gen/shard-{k:02d}" for k in range(32)]
    assert all(value(j["cmds"][0], "--shards") == "32" for p in wide for j in p["jobs"])
    script("plans/sft_plan_cot410.py", [str(tmp_path / "sft"), run], monkeypatch, env=[("VARIANTS", "noinj"), ("TRACES", "cot320k4"), ("EVERY", "1000")])
    monkeypatch.delenv("EVERY")
    sft, ev = json.load(open(tmp_path / "sft" / "cot320k4-100m-50.74B.json"))["jobs"]
    assert sft["cmds"][0][:3] == ["sft.py", "--data", "data/chess_cot320k4_noinj"] and value(sft["cmds"][0], "--lr") == "0.00141"
    assert value(ev["cmds"][0], "--every") == "1000" and ev["inputs"] == [sft["run"]]


def test_the_500_token_ladders():
    """The RL ladders of the 500-token bases (user 2026-12-20): the 10m, 20m, 50m and 100m; ten doubling batch sizes a
    size, 32 ... 16,384 rollouts per update for the 10m and a rung down with each size up; the 10m's budget is the
    band's 2^20 puzzles once at 16 samples, the others the standard ones; the 10m runs at the 20m's rates; a run stops
    at 4,096 steps where that is earlier; batches under 16 are one prompt whose group is the batch."""
    from plans import rl_scale_plan as P
    assert list(P.T5_LRS) == ["10m", "20m", "50m", "100m"] and P.T5_LRS["10m"] == P.T5_LRS["20m"] == P.BAND_LRS["20m"] == (8e-5, 1.13e-4)
    assert P.T5_LRS["50m"] == P.T5_LRS["100m"] == P.BAND_LRS["50m"] == P.BAND_LRS["100m"] == (5.66e-5, 8e-5)
    assert P.T5_BUDGET == {"10m": 16 * 2 ** 20, "20m": 2 ** 23, "50m": 2 ** 22, "100m": 2 ** 21}
    assert {size: (b[0], b[-1], len(b)) for size in P.T5_LRS for b in [P.t5_batches(size)]} == {
        "10m": (32, 16384, 10), "20m": (16, 8192, 10), "50m": (8, 4096, 10), "100m": (4, 2048, 10)}
    assert all(b[i + 1] == 2 * b[i] for size in P.T5_LRS for b in [P.t5_batches(size)] for i in range(9))
    assert [P.t5_cell(b) for b in (4, 8, 16, 32, 16384)] == [(1, 4), (1, 8), (1, 16), (2, 16), (1024, 16)]
    for band in ("b1", "b2", "b3"):
        runs = P.t5_runs(band)
        assert len(runs) == 80 == len(P.t5_plans(band)) and len(set(runs)) == 80
        for size, b, lr in runs:
            j = P.t5_job(size, band, b, lr)
            c, (prompts, n) = j["cmds"][1], P.t5_cell(b)
            steps, budget = int(value(c, "--steps")), int(value(c, "--val-rollouts"))
            assert j["run"] == f"runs/chess_rl5_{band}/rls/{size}_t5_{band.upper()}_b{prompts}x4_n{n}_lr{lr:g}_lv" and j["inputs"] == [f"chess/bases/cot320k4x2_{size}@10000"]
            assert (value(c, "--base"), value(c, "--data"), value(c, "--out")) == (j["inputs"][0], f"data/chess_rl5_{band}", j["run"])
            assert (int(value(c, "--batch")), value(c, "--minibatches"), int(value(c, "--n")), float(value(c, "--lr"))) == (4 * prompts, "4", n, lr)
            assert budget == steps * 4 * b == min(P.T5_BUDGET[size], 4096 * 4 * b) == P.t5_budget(size, b) and steps <= 4096
            assert c[-2:] == ["--reward", "strict"] and "--save-val-ckpts" in c and "--pad" not in c and value(c, "--wandb-id") == f"rls-{j['run'].rsplit('/', 1)[1]}"
            at = [int(x) for x in c[c.index("--val-at") + 1:c.index("--val-n")]]
            assert at == sorted(at) and all(x % (4 * b) == 0 and x < budget for x in at) and len(at) >= 8
        full = [(size, b) for size, b, lr in runs if P.t5_budget(size, b) == P.T5_BUDGET[size]]
        assert collections.Counter(size for size, _ in full) == {size: 10 for size in P.T5_LRS}  # five batch sizes x two rates reach the budget
    early = P.t5_job("100m", "b1", 4, 8e-5)["cmds"][1]  # a teacher size's one-prompt cells validate from its first distilled checkpoint
    assert early[early.index("--val-at") + 1] == "2048" and P.t5_job("10m", "b1", 32, 8e-5)["cmds"][1][P.t5_job("10m", "b1", 32, 8e-5)["cmds"][1].index("--val-at") + 1] == "4096"
    assert P.rnd_job("20m", "b1", 2, 8e-5)["run"] == "runs/chess_rlm_b1/rls/20m_rnd_B1_b2x4_n16_lr8e-05_lv"  # the rounded-law ladder is as it was


def test_the_500_token_start_matched_ladder():
    """The start-matched ladder of the 500-token bases (user 2026-12-21): the 20m, 50m and 100m from the 10m's forward-KL
    students (chess/bases/fklt5_10m_<size>), each run the 500-token ladder's job to the letter but for the base and
    the name's word (t5m); the 10m keeps its own base and has no start-matched run."""
    from plans import rl_scale_plan as P
    assert P.T5M_SIZES == ("20m", "50m", "100m") and P.t5m_base("10m") == P.t5_base("10m") == "chess/bases/cot320k4x2_10m@10000"
    assert [P.t5m_base(size) for size in P.T5M_SIZES] == [f"chess/bases/fklt5_10m_{size}" for size in ("20m", "50m", "100m")]
    runs = P.t5m_runs("b3")
    assert len(runs) == 60 and runs == [cell for cell in P.t5_runs("b3") if cell[0] != "10m"]
    for size, b, lr in runs:
        own, j = P.t5_job(size, "b3", b, lr), P.t5m(P.t5_job(size, "b3", b, lr), size, "b3")
        prompts, n = P.t5_cell(b)
        name = f"{size}_t5m_B3_b{prompts}x4_n{n}_lr{lr:g}_lv"
        assert j["run"] == f"runs/chess_rl5_b3/rls/{name}" and j["inputs"] == [f"chess/bases/fklt5_10m_{size}"] and j["done"] == own["done"]
        c, o = j["cmds"][1], own["cmds"][1]
        assert (value(c, "--base"), value(c, "--data"), value(c, "--out"), value(c, "--wandb-id")) == (j["inputs"][0], "data/chess_rl5_b3", j["run"], f"rls-{name}")
        differ = [(x, y) for x, y in zip(c, o) if x != y]
        assert len(c) == len(o) and [y for _, y in differ] == [P.t5_base(size), own["run"], f"rls-{own['run'].rsplit('/', 1)[1]}"]  # nothing else changes
        assert "cot320k4x2" not in json.dumps(j) and "_t5_" not in json.dumps(j)
    with pytest.raises(AssertionError):
        P.t5m(P.t5_job("10m", "b3", 32, 8e-5), "10m", "b3")
    w = P.t5m(P.t5_job("50m", "b2", 64, 8e-5), "50m", "b2", "t5w")  # the weight-decay 0.1 students: their own bases and word
    assert w["run"] == "runs/chess_rl5_b2/rls/50m_t5w_B2_b4x4_n16_lr8e-05_lv" and w["inputs"] == ["chess/bases/fklt5wd_10m_50m"] == [P.t5m_base("50m", "t5w")]
    assert "_t5m_" not in json.dumps(w) and "fklt5_10m" not in json.dumps(w) and P.t5m_base("10m", "t5w") == P.t5_base("10m")


def test_sft_twice_as_long_on_two_traces_a_puzzle(tmp_path, monkeypatch):
    """chess_cot320k4x2_noinj (2026-12-20): the half-length 320,000-trace SFT with a second trace of every puzzle and
    twice the steps: 10,000 of 64 = one pass over 640,000 traces, warmup 500 (5%), checkpoints every 1,000 steps, so
    the evaluation curve reads every 2,000th; everything else is chess_cot320k4_noinj's."""
    import plan as base
    c, ref = base.config("chess_cot320k4x2_noinj"), base.config("chess_cot320k4_noinj")
    s = c["sft"]
    assert c["task"]["traces"] == "/tmp/jw_chess/traces/cot320k4x2_noinj" and ref["task"]["traces"] == "/tmp/jw_chess/traces/cot320k4_noinj"
    assert (s["max_steps"], s["decay_steps"], s["warmup"]) == tuple(2 * ref["sft"][k] for k in ("max_steps", "decay_steps", "warmup")) == (10000, 10000, 500)
    assert s["max_steps"] * s["batch"] == 2 * 320_000 and 2000 % s["save_every"] == 0 and s["screen_every"] % s["save_every"] == 0
    same = lambda cfg: {**cfg, "name": "", "task": {**cfg["task"], "traces": ""},
                        "sft": {k: v for k, v in cfg["sft"].items() if k not in ("max_steps", "decay_steps", "warmup", "save_every", "screen_every", "val_every")}}
    assert same(c) == same(ref)
    run = "200m_101.5B_lr0.00141_s0_l22s"
    script("plans/sft_plan_cot410.py", [str(tmp_path), run], monkeypatch, env=[("VARIANTS", "noinj"), ("TRACES", "cot320k4x2"), ("EVERY", "2000")])
    monkeypatch.delenv("EVERY")
    sft, ev = json.load(open(tmp_path / "cot320k4x2-200m-101.5B.json"))["jobs"]
    assert sft["cmds"][0][:3] == ["sft.py", "--data", "data/chess_cot320k4x2_noinj"] and value(sft["cmds"][0], "--lr") == "0.00141"
    assert sft["run"] == f"runs/chess_cot320k4x2_noinj/sft/{run}_sftlr0.00141" and value(ev["cmds"][0], "--every") == "2000" and ev["inputs"] == [sft["run"]]


@pytest.mark.parametrize("path", ["plans/opd_plan.py", "plans/rl_scale_plan.py", "plans/rl_band_plan.py", "plans/sft_plan_cot410.py",
                                  "plans/pt_iso_plan.py", "plans/pt_tpp_plan.py", "plans/cot_gen_plan.py"])
@pytest.mark.parametrize("argv", [[], ["--help"], ["-h", "node"]])
def test_plan_scripts_print_usage(path, argv, tmp_path, monkeypatch):
    """Without an out dir, or with an option for one, a plan script prints its docstring and writes nothing (--help made a
    directory of that name with the plans in it)."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        script(path, argv, monkeypatch)
    assert e.value.code == open(os.path.join(SYNTH, path)).read().split('"""')[1] and os.listdir(tmp_path) == []
    if path.endswith("sft_plan_cot410.py"):  # an out dir alone names no run
        with pytest.raises(SystemExit):
            script(path, [str(tmp_path)], monkeypatch)
        assert os.listdir(tmp_path) == []


def test_keep_pad_reruns_a_ladder_job_under_a_name_of_its_own():
    """keep_pad: a rounded-law or start-matched ladder job with fastrl --keep-pad as its last flag, its run dir, --out
    and W&B id under the keep-pad word; the base, the data and every other flag as they were. rnd_parse reads a run's
    name back."""
    import fastrl
    for size, band, prompts, lr in (("50m", "b2", 16, 5.66e-5), ("100m", "b3", 256, 8e-5), ("20m", "b1", 1024, 1.13e-4)):
        own = P.rnd_job(size, band, prompts, lr)
        assert P.rnd_parse(own["run"].rsplit("/", 1)[1]) == (size, "rnd", band, prompts, P.N, lr)
        for job, word in ((own, "rndkp"),) + (((P.rndfkl(own, size, band), "rndfklkp"),) if size in P.RNDFKL_SIZES else ()):
            j = P.keep_pad(job, size, band)
            name = f"{size}_{word}_{band.upper()}_b{prompts}x4_n16_lr{lr:g}_lv"
            (test, c), (_, w) = j["cmds"], job["cmds"]
            assert j["run"] == f"runs/chess_rlm_{band}/rls/{name}" == c[c.index("--out") + 1] and c[c.index("--wandb-id") + 1] == f"rls-{name}"
            assert test == job["cmds"][0] and c[-1] == "--keep-pad" and len(c) == len(w) + 1 and j["inputs"] == job["inputs"]
            assert {w[i - 1] for i, (x, y) in enumerate(zip(c, w)) if x != y} == {"--out", "--wandb-id"}
            a = fastrl.parser().parse_args(c[1:])
            assert a.keep_pad and a.reward == "strict" and not fastrl.parser().parse_args(w[1:]).keep_pad
    small = P.rnd_small_job("200m", "b3", 4, 4e-5)
    j = P.keep_pad(P.rndfkl(small, "200m", "b3"), "200m", "b3")
    assert j["run"].endswith("/200m_rndfklkp_B3_b1x4_n4_lr4e-05_lv") and j["cmds"][1][-1] == "--keep-pad"
    assert P.rnd_parse("200m_rndfkl_B3_b1x4_n4_lr4e-05_lv") == ("200m", "rndfkl", "b3", 1, 4, 4e-5)
    with pytest.raises(AssertionError):
        P.keep_pad(P.keep_pad(own, "20m", "b1"), "20m", "b1")  # a keep-pad job is not rerun again


def test_t5k_is_the_500_token_ladder_on_the_constrained_data():
    """t5k: the same job on chess_rl5k_<band> under its own run name; nothing else changes (base, flags, budget)."""
    j = P.t5_job("10m", "b2", 16384, 8e-5)
    k = P.t5k(j, "10m", "b2")
    assert k["run"] == "runs/chess_rl5k_b2/rls/10m_t5k_B2_b1024x4_n16_lr8e-05_lv" and k["inputs"] == j["inputs"]
    c = k["cmds"][1]
    assert c[c.index("--data") + 1] == "data/chess_rl5k_b2" and c[c.index("--out") + 1] == k["run"] and c[c.index("--batch") + 1] == "4096"
    assert json.dumps(k).replace("rl5k", "rl5").replace("_t5k_", "_t5_") == json.dumps(j) and "chess_rl5_" not in json.dumps(k)


def test_a2_plan_levels_1_to_3():
    """The approach-2 starting models: four sizes at the same token counts, each at its standard step and rate. Levels 1
    to 3: 11 runs (the 10m at level 2 is round 23's run), every one in a chess_l22x config whose first parts hold its
    tokens and whose rows divide over its GPUs' forwards; the 100m at level 2 and the 50m at level 3 on 2 GPUs, the 100m
    at level 3 on 4, each a pod of its own; the one-GPU runs over four pods."""
    import plan as base
    from plans import a2_plan as A
    want = {("10m", 1): ("chess_l22x_b64", 2.83e-3, 1), ("20m", 1): ("chess_l22x_b64", 2.83e-3, 1), ("50m", 1): ("chess_l22x_b64", 2e-3, 1),
            ("100m", 1): ("chess_l22x_b128", 2e-3, 1), ("20m", 2): ("chess_l22x_b128", 2e-3, 1), ("50m", 2): ("chess_l22x_b128", 2e-3, 1),
            ("100m", 2): ("chess_l22x_b256", 2e-3, 2), ("10m", 3): ("chess_l22x_b128", 2e-3, 1), ("20m", 3): ("chess_l22x_b256", 2e-3, 1),
            ("50m", 3): ("chess_l22x_b256", 1.41e-3, 2), ("100m", 3): ("chess_l22x", 1.41e-3, 4)}
    assert A.recipe("10m", 2) == ("chess_l22x_b128", 2e-3) and A.run("10m", 2) == "runs/chess_l22s_b128/pretrain/10m_5.754B_lr0.002_s0"
    assert [A.recipe(s, 4) for s in A.SIZES] == [("chess_l22x4_b256", 1.41e-3), ("chess_l22x4_b256", 1.41e-3), ("chess_l22x4", 1.41e-3),
                                                 ("chess_l22x4", 1.41e-3)]
    plans = A.plans([1, 2, 3])
    jobs = {j["run"]: (pod, j) for pod, p in plans.items() for j in p["jobs"]}
    assert len(jobs) == len(want) == 11
    assert sorted(plans) == ["pt-a2-100m-l2", "pt-a2-100m-l3", "pt-a2-50m-l3", "pt-a2-l123-0", "pt-a2-l123-1", "pt-a2-l123-2", "pt-a2-l123-3"]
    ref, budget = base.config("chess_l22s"), {1: "1.151B", 2: "5.754B", 3: "28.77B"}
    for (size, level), (cfg, lr, gpus) in want.items():
        pod, job = jobs[f"runs/{cfg}/pretrain/{size}_{budget[level]}_lr{lr:g}_s0"]
        c = base.config(cfg)
        p, steps = c["pretrain"], int(A.LEVELS[level]) // c["pretrain"]["step_tokens"]
        assert job["gpus"] == gpus and cfg in plans[pod]["data"] and (gpus == 1 or len(plans[pod]["jobs"]) == 1)
        assert job["cmds"][0][job["cmds"][0].index("--tokens") + 1] == f"{A.LEVELS[level]:g}"
        assert job["cmds"][1][job["cmds"][1].index("--step") + 1] == str(steps) and job["done"] == "NOCOT.json"
        assert p["batch"] * 1000 == p["step_tokens"] and p["batch"] % (c["pack"]["pretrain"][size]["chunk"] * gpus) == 0
        assert p["val_every"] * p["step_tokens"] == 20_480_000 and p["log_every"] == p["val_every"]
        assert {k: v for k, v in p.items() if k not in ("batch", "step_tokens", "val_every", "log_every")} == \
            {k: v for k, v in ref["pretrain"].items() if k not in ("batch", "step_tokens", "val_every", "log_every")}
        assert {k: v for k, v in c["corpus"].items() if k != "parts"} == ref["corpus"]
        assert c["corpus"]["parts"] * 290e6 > A.LEVELS[level]  # a part is about 293M tokens


def test_a2_plan_level_4():
    """Level 4 (115.1B tokens, past chess_l22s's 105.82B): the configs of the corpus with the games added after it, the
    first 393 parts; the 10m and the 20m a one-GPU pod each, the 50m on 4 GPUs, the 100m on 8."""
    import plan as base
    from plans import a2_plan as A
    plans = A.plans([4])
    assert sorted(plans) == ["pt-a2-100m-l4", "pt-a2-50m-l4", "pt-a2-l4-0", "pt-a2-l4-1"] and all(len(p["jobs"]) == 1 for p in plans.values())
    want = {"10m": ("chess_l22x4_b256", 1), "20m": ("chess_l22x4_b256", 1), "50m": ("chess_l22x4", 4), "100m": ("chess_l22x4", 8)}
    jobs = {j["run"].split("/")[-1].split("_")[0]: (p, j) for p in plans.values() for j in p["jobs"]}
    ref = base.config("chess_l22s")
    for size, (cfg, gpus) in want.items():
        p, job = jobs[size]
        c = base.config(cfg)
        assert (job["run"], job["gpus"], p["data"]) == (f"runs/{cfg}/pretrain/{size}_115.1B_lr0.00141_s0", gpus, [cfg, "chess_nocot"])
        assert job["cmds"][1][job["cmds"][1].index("--step") + 1] == str(int(115.1e9) // c["pretrain"]["step_tokens"])
        assert c["pretrain"]["batch"] % (c["pack"]["pretrain"][size]["chunk"] * gpus) == 0
        assert c["pretrain"]["val_every"] * c["pretrain"]["step_tokens"] == 20_480_000
        assert {k: v for k, v in c["corpus"].items() if k not in ("parts", "added")} == ref["corpus"]
        assert (c["corpus"]["parts"], c["corpus"]["added"]["after_part"]) == (393, 361)
