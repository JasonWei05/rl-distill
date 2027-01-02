"""The RL launch drivers (drivers/: pods, ev_sweep, racer, pack_ladder, split_pods, rnd_ladder) against fakes. subprocess is stubbed for
every test, so no launcher, aws, kubectl, tmux or scale-train command leaves it; state and supervisor dirs are tmp dirs
(the sweep's cache is in its state dir). No GPU: pytest --noconftest tests/test_drivers_rl.py runs it on a machine
without one."""

import collections
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SYNTH = os.path.dirname(HERE)
sys.path.insert(0, SYNTH)

from drivers import ev_sweep as E, pack_ladder as K, paths, pods, racer as R, rnd_ladder as L, split_pods as S, t5_double as X2, t5_ladder as T5  # noqa: E402
from drivers import t5_seeds as SD  # noqa: E402
from plans import rl_scale_plan as P  # noqa: E402

LAUNCH_ENV = ("CODE_REF", "TAG", "GPUS", "PLAN", "ALLOW_BORROWING", "DEADLINE_HOURS")
CODE = "0123abcd"


class World:
    """What the drivers reach through subprocess: the launcher (it makes the supervisor's state dir, a job id and a tmux
    session, or fails for a pool or a tag in `fail`), S3 markers and syncs, tmux sessions, kubectl's Running pods,
    ScaleTrain cancels. tests/test_drivers_opd.py uses it too."""

    def __init__(self, sup):
        self.sup, self.calls, self.launched, self.cancelled, self.moved, self.spawned, self.synced = sup, [], [], [], [], [], []
        self.s3, self.sessions, self.up, self.fail, self.refuse, self.mv_rc, self.jobs = set(), set(), set(), set(), set(), 0, {}

    def run(self, cmd, **kw):
        self.calls.append(cmd)
        out, rc = "", 0
        if cmd == ["bash", paths.LAUNCHER]:
            env = kw["env"]
            self.launched.append({k: env.get(k) for k in LAUNCH_ENV})
            if self.fail & {"borrowing" if env["ALLOW_BORROWING"] == "true" else "dedicated", env["TAG"]}:
                out, rc = "upload failed\n", 1
            else:
                d = self.sup / f"{env['TAG']}-20261204"
                d.mkdir()
                self.jobs[env["TAG"]] = f"job_x{len(self.launched)}"
                (d / "launch.log").write_text(f"submitted job_id={self.jobs[env['TAG']]}\n")
                self.sessions.add(f"rl-{env['TAG']}")
                out = f"uploading\nstarted supervisor rl-{env['TAG']} (state {d}, code {env['CODE_REF']})\n"
        elif cmd[:3] == ["aws", "s3", "ls"]:
            rc = 0 if cmd[3] in self.s3 else 1
        elif cmd[:3] == ["aws", "s3", "mv"]:
            self.moved.append((cmd[3], cmd[4], kw["env"].get("AWS_PROFILE")))
            rc = self.mv_rc
        elif cmd[:2] == ["tmux", "has-session"]:  # "=name" is tmux's exact match; a bare name would match by prefix
            rc = 0 if cmd[3][:1] == "=" and cmd[3][1:] in self.sessions else 1
        elif cmd[:2] == ["tmux", "kill-session"]:
            assert cmd[3][:1] == "="
            self.sessions.discard(cmd[3][1:])
        elif cmd[0] == "kubectl":
            assert "AWS_PROFILE" not in kw["env"]
            out = "".join(f"{t}-{paths.POD_USER}-ab12c 1/1 Running 0 5m\n" for t in sorted(self.up))
            out += f"chess-swp77-{paths.POD_USER}-zz9zz 0/1 Pending 0 1m\nchess-swp78-someoneelse-q1 1/1 Running 0 1d\n"
        elif cmd[:3] == ["scale-train", "cancel", "job"]:
            self.cancelled.append(cmd[3])
            out = f"Result: {cmd[3] not in self.refuse}\n"
        else:
            assert cmd[:3] == ["aws", "s3", "sync"], cmd
            src, dst, *more = [x for x in cmd[3:] if x != "--only-show-errors"]
            self.synced.append((src, dst, more, kw.get("env", os.environ).get("AWS_PROFILE")))
        return types.SimpleNamespace(returncode=rc, stdout=out, stderr="")

    def popen(self, cmd, **kw):
        self.spawned.append(cmd)

    def started(self, tag, at="2026-12-04T21:07:21.557370", job="job_q"):
        """The supervisor of `tag` logs its job IN_PROGRESS at `at`."""
        line = f"{at}+00:00 name={tag} job_id={self.jobs.get(tag, job)} status="
        with open(self.sup / f"{tag}-20261204" / "supervisor.out", "a") as f:
            f.write(f"{line}QUEUED\n{line}IN_PROGRESS\n")


@pytest.fixture(autouse=True)
def world(tmp_path, monkeypatch):
    w = World(tmp_path / "supervisors")
    w.sup.mkdir()
    monkeypatch.setattr(subprocess, "run", w.run)
    monkeypatch.setattr(subprocess, "Popen", w.popen)
    monkeypatch.setenv("SYNTH_SUPERVISORS", str(w.sup))
    monkeypatch.setattr(E, "CACHE", str(tmp_path / "state" / "cache"))  # where a pass on the state dir `d` keeps it
    monkeypatch.setattr(R.time, "sleep", lambda s: pytest.fail("a driver sleeps"))
    for k in ("DEADLINE_HOURS", "AWS_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    return w


@pytest.fixture()
def clock(monkeypatch):
    t = [1_000_000.0]
    monkeypatch.setattr(E, "now", lambda: t[0])
    return t


@pytest.fixture()
def d(tmp_path):
    (tmp_path / "state").mkdir()
    return str(tmp_path / "state")


def name(size, p, lr, seed=0):
    return P.ev_name(size, p, lr, seed)


def cache(run, history=None, complete=False):
    """A run's files in the driver's cache: best.json with history [(rollouts, score)], COMPLETE.json."""
    os.makedirs(f"{E.CACHE}/{run}", exist_ok=True)
    if history is not None:
        per = 64 * E.parts(run)[1]
        with open(f"{E.CACHE}/{run}/best.json", "w") as f:
            json.dump({"history": [[r // per, s] for r, s in history]}, f)
    if complete:
        open(f"{E.CACHE}/{run}/COMPLETE.json", "w").close()


def rows(*cells, seed=0):
    return [E.row(name(size, p, lr, seed), P.ev_budget(p), 0) for size, p, lr in cells]


def state(**kw):
    return {"n": 0, "pods": {}, "queue": {}, "flagged": {}, "seed1": {}, **kw}


# ---- paths and pods ----

def test_paths_agree_with_the_launcher():
    """The drivers use this checkout's synth dir and the launcher's own S3 root, main checkout and env interface."""
    assert paths.SYNTH == SYNTH and os.path.samefile(paths.LAUNCHER, os.path.join(SYNTH, "launch_synth_st.sh"))
    sh = open(paths.LAUNCHER).read()
    assert f"MAIN={paths.main_checkout()};" in sh and os.path.isabs(paths.main_checkout())
    assert 'S3="${S3:-s3://scale-ml/genai/rl-distill/synth}"' in sh and paths.S3 == os.environ.get("S3", "s3://scale-ml/genai/rl-distill/synth")
    assert all(re.search(r"\$\{%s\b" % v, sh) for v in LAUNCH_ENV)
    assert 'sup=".scale_train_supervisors/${TAG}-$(date -u +%Y%m%d)"' in sh  # the state dirs pods.supervisor globs


def test_the_s3_root_is_written_once():
    """Outside the frozen plan.py and pack.py only drivers/paths.py names the study's S3 root: report.py, the pages and
    fkl_local.py take paths.S3, so the S3 variable the launcher reads moves them all."""
    code = [os.path.join(top, f) for top, _, fs in os.walk(SYNTH) for f in fs if f.endswith(".py") and "/tests" not in top and "/chess_hf" not in top]
    named = sorted(os.path.relpath(f, SYNTH) for f in code if "s3://scale-ml/genai/rl-distill/synth" in open(f).read())
    assert named == ["drivers/paths.py", "pack.py", "plan.py"]


def load(mod, alias):
    """A second copy of a driver module, executed from its file."""
    spec = importlib.util.spec_from_file_location(alias, os.path.join(SYNTH, "drivers", f"{mod}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_paths_env_overrides(monkeypatch):
    for k in ("S3", "SYNTH_SUPERVISORS"):
        monkeypatch.delenv(k, raising=False)
    m = load("paths", "paths_default")
    assert (m.S3, m.supervisors()) == ("s3://scale-ml/genai/rl-distill/synth", os.path.join(m.main_checkout(), ".scale_train_supervisors"))
    for k, v in (("S3", "s3://bucket/x"), ("SYNTH_SUPERVISORS", "/sup"), ("USER", "someone")):
        monkeypatch.setenv(k, v)
    m = load("paths", "paths_env")
    assert (m.S3, m.supervisors(), m.POD_USER, m.SYNTH) == ("s3://bucket/x", "/sup", "someone", SYNTH)


def test_the_launcher_is_read_on_demand(tmp_path, monkeypatch):
    """Importing paths (every page builder does, for the S3 root) opens no file; the main checkout is read from the
    launcher when a driver asks for it, and a launcher without its MAIN= line is named."""
    opened, real = [], open
    monkeypatch.setattr("builtins.open", lambda f, *a, **k: (opened.append(str(f)), real(f, *a, **k))[1])
    m = load("paths", "paths_lazy")
    assert opened == []
    monkeypatch.delenv("SYNTH_SUPERVISORS")
    assert m.supervisors() == os.path.join(paths.main_checkout(), ".scale_train_supervisors") and opened == [paths.LAUNCHER] * 2
    (tmp_path / "launch_synth_st.sh").write_text('export MAIN="/somewhere"\n')
    monkeypatch.setattr(m, "LAUNCHER", str(tmp_path / "launch_synth_st.sh"))
    with pytest.raises(SystemExit, match="launch_synth_st.sh: no MAIN= line"):
        m.supervisors()


@pytest.mark.parametrize("mod", ["paths", "pods", "ev_sweep", "racer", "pack_ladder", "split_pods", "rnd_ladder", "rnd_opd", "t5_double"])
def test_import_does_nothing(mod, world, tmp_path, monkeypatch):
    """Importing a driver runs no command and writes nothing, the scripts only run under __main__, and none names a
    checkout: the synth dir is the file's own."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    load(mod, f"again_{mod}")
    assert world.calls == [] and world.spawned == [] and os.listdir(tmp_path) == ["supervisors"]
    src = open(os.path.join(SYNTH, "drivers", f"{mod}.py")).read()
    assert "/mnt/" not in src and "/home/" not in src
    assert mod in ("paths", "pods") or src.endswith('\n\nif __name__ == "__main__":\n    main()\n')


def test_launch_passes_the_launcher_its_env(world, d, monkeypatch):
    out = pods.launch("chess-x-p0", "plans/p.json", 4, True, CODE, 120)
    assert out == (0, f"started supervisor rl-chess-x-p0 (state {world.sup}/chess-x-p0-20261204, code {CODE})")  # the exit status, the last line
    pods.launch("chess-x-p1", f"{d}/p.json", 1, False, CODE)
    assert world.launched == [
        {"CODE_REF": CODE, "TAG": "chess-x-p0", "GPUS": "4", "PLAN": os.path.abspath("plans/p.json"), "ALLOW_BORROWING": "true", "DEADLINE_HOURS": "120"},
        {"CODE_REF": CODE, "TAG": "chess-x-p1", "GPUS": "1", "PLAN": f"{d}/p.json", "ALLOW_BORROWING": "false", "DEADLINE_HOURS": None}]
    world.fail.add("dedicated")
    assert pods.launch("chess-x-p2", f"{d}/p.json", 1, False, CODE) == (1, "upload failed")


def test_launch_refuses_a_live_tag(world, d):
    """The launcher replaces a tmux session rl-<TAG> that exists and submits a second job: a tag whose supervisor is up is
    not launched, and the drivers name it as not submitted."""
    world.sessions |= {"rl-chess-x-p0", "rl-chess-b4-p3", "rl-chess-x-g1"}
    assert pods.launch("chess-x-p0", f"{d}/p.json", 4, True, CODE) == (1, "rl-chess-x-p0 is up: not launched again")
    assert world.launched == [] and world.calls == [["tmux", "has-session", "-t", "=rl-chess-x-p0"]]
    assert pods.launch("chess-x-p", f"{d}/p.json", 4, True, CODE)[0] == 0  # the exact session name, not a prefix of one
    with pytest.raises(SystemExit, match=r"not submitted: chess-b4-p3\. Their runs are in"):
        K.main(["b4", "--state-dir", d, "--code-ref", CODE, "--launch"])
    with open(f"{d}/p.json", "w") as f:
        json.dump(K.ladder("b3", d, True)[1][0]["plan"], f)
    with pytest.raises(SystemExit, match="^not submitted: chess-x-g1$"):
        S.main(["--state-dir", d, "--code-ref", CODE, "--prefix", "chess-x-", "--launch", f"{d}/p.json"])
    assert not {"chess-x-p0", "chess-b4-p3", "chess-x-g1"} & {x["TAG"] for x in world.launched} and len(world.launched) == 1 + 10 + 7
    assert world.sessions >= {"rl-chess-x-p0", "rl-chess-b4-p3", "rl-chess-x-g1"} and world.cancelled == []


def test_pods_env_is_read_at_call_time(world, d, monkeypatch):
    """kubectl and aws get this process's environment as it is at the call (a PATH set after the import is theirs),
    without AWS_PROFILE; the commands that write on S3 get the profile that may."""
    seen = {}
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: (seen.__setitem__(cmd[0], kw["env"]), world.run(cmd, **kw))[1])
    monkeypatch.setenv("PATH", "/fakes:" + os.environ["PATH"])
    monkeypatch.setenv("AWS_PROFILE", "someone")
    pods.running()
    E.sh(["aws", "s3", "ls", "s3://bucket/x"])
    assert all(seen[c]["PATH"].startswith("/fakes:") and "AWS_PROFILE" not in seen[c] for c in ("kubectl", "aws"))
    E.sh(["aws", "s3", "mv", "s3://bucket/x", "s3://bucket/y"], AWS_PROFILE="ml-worker")
    assert seen["aws"]["PATH"].startswith("/fakes:") and seen["aws"]["AWS_PROFILE"] == "ml-worker" and os.environ["AWS_PROFILE"] == "someone"


def test_supervisor_state(world):
    assert pods.supervisor("chess-swp1") == (None, None, None, None)
    old, new = world.sup / "chess-swp1-20261203", world.sup / "chess-swp1-20261204"
    for x in (old, new, world.sup / "chess-swp10-20261204", world.sup / "chess-swp1-g0-20261204"):
        x.mkdir()
    (old / "launch.log").write_text("job_id=job_old\n")
    assert pods.supervisor("chess-swp1") == (None, None, None, str(new))  # the newest launch; being submitted: no job id yet
    (new / "launch.log").write_text("x job_id=job_a1\n")
    assert pods.supervisor("chess-swp1") == ("job_a1", None, None, str(new))
    (new / "supervisor.out").write_text("2026-12-04T21:00:00.000001+00:00 name=chess-swp1 job_id=job_b2 status=QUEUED\n"
                                        "2026-12-04T21:07:21.557370+00:00 name=chess-swp1 job_id=job_b2 status=IN_PROGRESS\n"
                                        "2026-12-04T22:07:21.557370+00:00 name=chess-swp1 job_id=job_b2 status=IN_PROGRESS\n"
                                        "2026-12-04T23:07:21.557370+00:00 name=chess-swp1 job_id=job_b2 status=COMPLETED_RECEIPTS\n")
    assert pods.supervisor("chess-swp1") == ("job_b2", "2026-12-04T21:07:21.557370", "COMPLETED_RECEIPTS", str(new))


def test_running_and_cancel(world):
    world.up |= {"chess-swp1", "chess-swp10", "chess-fkl-b3s-g2"}
    assert pods.running() == {"chess-swp1", "chess-swp10", "chess-fkl-b3s-g2"}  # not the Pending pod, not another user's
    world.sessions.add("rl-chess-swp1")
    assert pods.alive("chess-swp1") and not pods.alive("chess-swp10")
    (world.sup / "chess-swp1-20261204").mkdir()
    assert pods.cancel("chess-swp1", "job_a1", str(world.sup / "chess-swp1-20261204")) is True
    assert (world.sup / "chess-swp1-20261204" / "STOP").exists() and world.cancelled == ["job_a1"] and not pods.alive("chess-swp1")
    world.refuse.add("job_a2")
    assert pods.cancel("chess-swp1", "job_a2", str(world.sup / "chess-swp1-20261204")) is False
    assert ["tmux", "kill-session", "-t", "=rl-chess-swp1"] in world.calls  # the exact-match target


# ---- ev_sweep: packing ----

def test_info_and_row():
    j = P.ev_job("50m", 4, 5.66e-5, 0)
    i = E.info(j)
    assert i == {"name": "50m_5B_B1_b4x4_n16_lr5.66e-05_s0_ev", "size": "50m", "p": 4, "B": 64, "lr": 5.66e-5, "seed": 0, "budget": 2 ** 21,
                 "share": 0.5, "h": 2 ** 21 / (41 * 0.72) / 3600}
    assert E.parts(i["name"]) == ("50m", 4, 5.66e-5) and E.schedule(j) == P.ev_val_at(4, 2 ** 21) + [2 ** 21]
    r = E.row(name("50m", 4, 5.66e-5, 1), 2 ** 17, 2 ** 16)  # a seed-1 run to 2^17, half done
    assert r["job"] == P.ev_job("50m", 4, 5.66e-5, 1, 2 ** 17) and r["h"] == pytest.approx(2 ** 17 / (41 * 0.72) / 3600 / 2)
    assert E.row(name("50m", 4, 5.66e-5), 2 ** 21, 2 ** 21)["h"] == pytest.approx(0.02 * i["h"])  # never below 2% of the run
    for n in E.RESTARTED:  # the two restarted runs log to a new W&B id
        c = E.row(n, 2 ** 21, 0)["job"]["cmds"][0]
        assert c[c.index("--wandb-id") + 1] == f"rls-{n}-r2" and n in {j["run"].rsplit("/", 1)[1] for j in P.ev_jobs(0)}


def test_simulate_is_packs_placement():
    """pack.py's rule: plan order (longest first), each job on the fullest GPU with room; the makespan."""
    job = lambda h, share: {"h": h, "share": share}
    assert E.simulate([job(3, 1.0), job(2, 0.5), job(2, 0.5), job(1, 1.0)], gpus=2) == 3  # the halves share a GPU, the last waits for it
    assert E.simulate([job(3, 1.0), job(2, 0.5), job(2, 0.5), job(1, 1.0)], gpus=1) == 6  # one after another, the halves together
    assert E.simulate([job(1, 1 / 3)] * 6, gpus=2) == 1 and E.simulate([job(1, 1 / 3)] * 7, gpus=2) == 2
    assert E.simulate([job(5, 0.25)]) == 5 and E.simulate([]) == 0


def test_pack_now_starts_every_run_at_once():
    all0 = [E.row(j["run"].rsplit("/", 1)[1], E.info(j)["budget"], 0) for j in P.ev_jobs(0)]
    out = E.pack_now(all0)
    assert sorted(r["name"] for pod in out for r in pod) == sorted(r["name"] for r in all0) and len(out) == 16
    for pod in out:
        assert sum(r["share"] for r in pod) <= E.GPUS + 1e-9
        assert E.simulate(pod) == max(r["h"] for r in pod)  # nothing waits for a GPU
    assert [max(r["h"] for r in pod) for pod in out] == sorted((max(r["h"] for r in pod) for pod in out), reverse=True)  # the longest runs first
    r = lambda n, h, share: {"name": n, "h": h, "share": share}
    out = E.pack_now([r("d", 7, 1.0), r("a", 10, 0.5), r("f", 5, 1.0), r("b", 9, 0.5), r("c", 8, 1.0), r("e", 6, 1.0)])
    assert [[x["name"] for x in pod] for pod in out] == [["a", "b", "c", "d", "e"], ["f"]]  # the halves share a GPU: the fullest with room


# ---- ev_sweep: seed 1 ----

def test_need_budget():
    """Twice the flagging budget, up to a power of two, at least 2^16, at most the cell's budget."""
    assert [E.need_budget(32, t) for t in (4096, 32768, 38912, 47104, 2 ** 19, 884736, 2 ** 21)] == [2 ** 16, 2 ** 16, 2 ** 17, 2 ** 17, 2 ** 20, 2 ** 21, 2 ** 21]
    assert E.need_budget(1, 2 ** 16) == 2 ** 17 and E.need_budget(1, 2 ** 18) == 2 ** 18


def cell(scores, ended=False, sched=(4096, 8192, 16384)):
    return {"sched": list(sched), "hist": dict(scores), "ended": ended, "last": max(scores) if scores else 0}


def test_flag_waits_for_every_cell_of_a_budget():
    """A budget is final once every cell that validates near it has, or ended before it; then the cells within NEAR (1.5
    points) of its best are flagged, at the last such budget."""
    a, b, c = cell({4096: 0.50, 8192: 0.60}), cell({4096: 0.49, 8192: 0.50}), cell({4096: 0.40})
    flagged = {}
    assert E.flag({"a": a, "b": b, "c": c}, flagged) == (1, [("a", 4096, 0.50, 0.50), ("b", 4096, 0.49, 0.50)])  # 8,192 waits for c
    assert flagged == {"a": 4096, "b": 4096}
    c.update(ended=True)  # c collapsed before 8,192: it no longer holds the budget open; 16,384 is still open for a and b
    assert E.flag({"a": a, "b": b, "c": c}, flagged) == (2, []) and flagged == {"a": 8192, "b": 4096}
    b["hist"][8192] = 0.5851  # 1.49 points below the best
    assert E.flag({"a": a, "b": b, "c": c}, flagged)[0] == 2 and flagged == {"a": 8192, "b": 8192}
    late = cell({16384: 0.9}, sched=(16384,))  # a cell joins only the budgets within TOL of one of its validations
    assert E.flag({"a": a, "late": late}, {}) == (2, [("a", 4096, 0.50, 0.50)])
    a["hist"][16384], b["hist"][16384] = 0.5, 0.5
    assert E.flag({"a": a, "b": b, "late": late}, flagged) == (3, [("late", 16384, 0.9, 0.9)]) and flagged == {"a": 8192, "b": 8192, "late": 16384}
    assert E.flag({}, {}) == (0, [])
    edge = cell({4096: 0.6 - E.NEAR}, ended=True)  # exactly NEAR below the best is still near
    assert E.flag({"a": cell({4096: 0.6}, ended=True), "edge": edge}, {})[1] == [("a", 4096, 0.6, 0.6), ("edge", 4096, 0.6 - E.NEAR, 0.6)]
    gap = cell({16384: 0.5}, ended=True)  # ended, but with a later validation and none at 4,096 or 8,192: they stay open
    assert E.flag({"a": a, "gap": gap}, {})[0] == 1
    assert E.NEAR == 0.015 and E.TOL == 0.125


def all_ended():
    for j in P.ev_jobs(0):
        cache(j["run"].rsplit("/", 1)[1], complete=True)


def test_seed1_pass_queues_flagged_cells(d, clock):
    all_ended()
    a, b, c = (name("20m", 32, lr) for lr in (8e-5, 1.13e-4, 4e-5))
    for n, s in ((a, 0.80), (b, 0.79), (c, 0.70)):
        cache(n, [(r, s) for r in E.schedule(P.ev_job(*E.parts(n), 0))])
    st = state()
    lines, waiting, done0 = E.seed1_pass(st, d)
    assert st["flagged"] == {a: 2 ** 21, b: 2 ** 21} and waiting == 0 and done0
    a1, b1 = a.replace("_s0_", "_s1_"), b.replace("_s0_", "_s1_")
    assert st["queue"] == {a1: {"budget": 2 ** 21, "since": clock[0]}, b1: {"budget": 2 ** 21, "since": clock[0]}} and st["seed1"] == {a1: 2 ** 21, b1: 2 ** 21}
    # batch 32 validates every 2,048 rollouts: none within TOL of the budgets 4,864 and 6,912, which no cell scored at
    assert lines == ["20m: 54/54 seed-0 runs done, 35/37 budgets final, 2 cells flagged for seed 1",
                     "50m: 54/54 seed-0 runs done, 0/37 budgets final, 0 cells flagged for seed 1"]
    log = open(f"{d}/driver.log").read()
    assert f"flag {a} at 4096 rollouts (80.0 vs best 80.0)" in log and f"flag {b} at 4096 rollouts (79.0 vs best 80.0)" in log
    again = json.loads(json.dumps(st))
    assert E.seed1_pass(again, d)[1:] == (0, True) and again == st  # nothing new on the next pass


def test_seed1_pass_leaves_a_run_queued_to_its_budget(d, clock):
    all_ended()
    a = name("20m", 32, 8e-5)
    a1 = a.replace("_s0_", "_s1_")
    st = state(flagged={a: 4096}, queue={a1: {"budget": 2 ** 16, "since": 5.0}})
    assert E.seed1_pass(st, d)[1] == 0 and st["queue"] == {a1: {"budget": 2 ** 16, "since": 5.0}} and st["seed1"] == {}


def test_seed1_continuation_moves_the_done_marker(d, clock, world):
    """A seed-1 run flagged beyond its budget: once it has finished, its COMPLETE.json is moved aside on S3 (with the
    profile that may delete) and in the cache, and the run is queued to the new budget."""
    all_ended()
    a = name("20m", 32, 8e-5)
    a1 = a.replace("_s0_", "_s1_")
    cache(a, [(r, 0.8) for r in E.schedule(P.ev_job("20m", 32, 8e-5, 0))])
    st = state(flagged={a: 47104}, seed1={a1: 2 ** 17})
    assert E.seed1_pass(st, d)[1] == 1 and st["queue"] == {} and world.moved == []  # still running to 2^17: waits
    cache(a1, complete=True)
    world.mv_rc = 1
    assert E.seed1_pass(st, d)[1] == 0 and st["queue"] == {} and os.path.exists(f"{E.CACHE}/{a1}/COMPLETE.json")  # the move failed: next pass
    world.mv_rc = 0
    E.seed1_pass(st, d)
    assert world.moved[-1] == (f"{E.RUNS}/{a1}/COMPLETE.json", f"{E.RUNS}/{a1}/COMPLETE_131072.json", "ml-worker")
    assert E.RUNS == "s3://scale-ml/genai/rl-distill/synth/runs/chess_rlb_b1full/rls"
    assert st["queue"] == {a1: {"budget": 2 ** 21, "since": clock[0]}} and st["seed1"] == {a1: 2 ** 21}
    assert not os.path.exists(f"{E.CACHE}/{a1}/COMPLETE.json") and f"continue {a1}: 131072 -> 2097152 rollouts" in open(f"{d}/driver.log").read()


# ---- ev_sweep: pods ----

def test_fill_submits_every_pod_to_both_pools(d, clock, world):
    cells = [("20m", 256, 8e-5), ("20m", 256, 1.13e-4), ("50m", 256, 8e-5), ("50m", 128, 8e-5), ("50m", 64, 8e-5), ("50m", 32, 8e-5), ("20m", 1, 8e-5)]
    st = state(queue={r["name"]: {"budget": r["budget"], "since": 0} for r in rows(*cells)})
    E.fill(st, d, CODE)
    assert st["queue"] == {} and st["n"] == 4 and list(st["pods"]) == ["chess-swp0", "chess-swp1", "chess-swp2", "chess-swp3"]
    p0, p1, p2 = (st["pods"][f"chess-swp{k}"] for k in range(3))
    assert (p0["borrow"], p0["twin"], p1["borrow"], p1["twin"]) == (False, "chess-swp1", True, "chess-swp0") and p0["runs"] == p1["runs"]
    assert set(p0["runs"]) | set(p2["runs"]) == {name(*c) for c in cells} and len(p0["runs"]) == 4 and not set(p0["runs"]) & set(p2["runs"])
    assert p0["state"] == "queued" and p0["submitted"] == p0["queued_since"] == clock[0] and p0["plan"] == f"{d}/plans/chess-swp0.json"
    assert p0["h"] == round(max(r["h"] for r in rows(*cells)), 1) and p2["runs"][name("20m", 1, 8e-5)] == 2 ** 18
    plan = json.load(open(p1["plan"]))
    assert plan["data"] == ["chess_rlb_b1full"] and [j["run"].rsplit("/", 1)[1] for j in plan["jobs"]] == list(p1["runs"])
    assert plan["jobs"][0] == P.ev_job("50m", 128, 8e-5, 0)  # the longest first
    assert world.launched == [{"CODE_REF": CODE, "TAG": f"chess-swp{k}", "GPUS": "4", "PLAN": f"{d}/plans/chess-swp{k}.json",
                               "ALLOW_BORROWING": "true" if k % 2 else "false", "DEADLINE_HOURS": "120"} for k in range(4)]
    log = open(f"{d}/driver.log").read()
    assert "submit chess-swp1 (borrowing, 4 runs, ~" in log and ", twin of chess-swp0): started supervisor rl-chess-swp1" in log
    E.fill(st, d, CODE)  # an empty queue submits nothing
    assert len(world.launched) == 4


def test_fill_skips_a_pool_that_just_failed(d, clock, world):
    queue = lambda: {r["name"]: {"budget": r["budget"], "since": 0} for r in rows(("20m", 256, 8e-5))}
    st = state(queue=queue(), fails={"dedicated": clock[0] - 100})
    E.fill(st, d, CODE)
    assert [(p["borrow"], p["twin"]) for p in st["pods"].values()] == [(True, None)]
    st = state(n=1, queue=queue(), fails={"dedicated": clock[0] - 100, "borrowing": clock[0] - 1700})
    E.fill(st, d, CODE)
    assert st["pods"] == {} and len(st["queue"]) == 1  # both failed within 30 min: back off
    clock[0] += 200
    E.fill(st, d, CODE)
    assert [(p["borrow"], p["twin"]) for p in st["pods"].values()] == [(True, None)] and E.pool_ok(st, True) and not E.pool_ok(st, False)


def test_fill_holds_a_few_seed1_runs(d, clock, world):
    """Seed-1 runs alone wait until they fill 3.5 GPUs or the oldest has waited 45 min, unless seed 0 has ended."""
    s1 = [name("50m", p, 8e-5, 1) for p in (256, 128, 64, 32)]  # a GPU each
    queue = lambda names: {n: {"budget": 2 ** 17, "since": clock[0]} for n in names}
    st = state(queue=queue(s1[:3]))
    assert sum(E.row(n, 2 ** 17, 0)["share"] for n in s1[:3]) == 3 and (E.HOLD_GPUS, E.HOLD_MIN) == (3.5, 45)
    clock[0] += 45 * 60 - 1
    E.fill(st, d, CODE)
    assert st["pods"] == {} and len(st["queue"]) == 3 and world.launched == []
    for more in (dict(done0=True), dict(wait=1), dict(queue=queue(s1[3:])), dict(queue=queue([name("20m", 1, 8e-5)]))):
        st = state(n=len(world.launched), queue={**queue(s1[:3]), **more.get("queue", {})})
        for q in st["queue"].values():
            q["since"] = clock[0] - 45 * 60 + 1 - more.get("wait", 0)
        E.fill(st, d, CODE, more.get("done0", False))
        assert st["queue"] == {} and len(st["pods"]) == 2, more  # seed 0 ended; 45 min; 4 GPUs' worth; a seed-0 run queued


def submitted(d, world, *cells):
    """A state with one pod pair running `cells`."""
    st = state(queue={r["name"]: {"budget": r["budget"], "since": 0} for r in rows(*cells)})
    E.fill(st, d, CODE)
    return st


def test_pods_pass_done_cancelled_running(d, clock, world):
    st = submitted(d, world, ("20m", 256, 8e-5), ("50m", 256, 8e-5), ("50m", 128, 8e-5), ("50m", 64, 8e-5), ("50m", 32, 8e-5))
    assert list(st["pods"]) == ["chess-swp0", "chess-swp1", "chess-swp2", "chess-swp3"]
    world.up.add("chess-swp0")
    world.s3.add(f"{paths.S3}/pods/chess-swp2.COMPLETE")
    with open(f"{d}/race_decisions.json", "w") as f:
        json.dump({"chess-swp1": "chess-swp0"}, f)
    clock[0] += 60
    E.pods_pass(st, d, CODE)
    assert [pd["state"] for pd in st["pods"].values()] == ["running", "cancelled", "done", "queued"]
    assert st["pods"]["chess-swp0"]["queued_since"] is None and st["queue"] == {} and len(world.launched) == 4
    log = open(f"{d}/driver.log").read()
    assert "chess-swp0 running (job_x1)" in log and "chess-swp1 cancelled by the race (chess-swp0 started first)" in log and "chess-swp2 complete" in log
    world.up.clear()  # preempted: queued again, from now
    clock[0] += 60
    E.pods_pass(st, d, CODE)
    assert st["pods"]["chess-swp0"]["state"] == "queued" and st["pods"]["chess-swp0"]["queued_since"] == clock[0]


def test_pods_pass_requeues_only_without_an_active_twin(d, clock, world):
    """A failed submission (no supervisor, no job id after 2 min) marks its pool; a supervisor gone after 15 min is dead.
    Either gives its unfinished runs back to the queue only when the twin is not queued or running."""
    world.fail.add("borrowing")
    cells = (("20m", 256, 8e-5), ("20m", 128, 8e-5))
    st = submitted(d, world, *cells)
    clock[0] += 100
    E.pods_pass(st, d, CODE)
    assert [pd["state"] for pd in st["pods"].values()] == ["queued", "queued"]  # not yet 2 min
    clock[0] += 30
    E.pods_pass(st, d, CODE)
    assert [pd["state"] for pd in st["pods"].values()] == ["queued", "failed"] and st["fails"] == {"borrowing": clock[0]} and st["queue"] == {}
    assert "chess-swp1 submission failed on borrowing\n" in open(f"{d}/driver.log").read()
    world.sessions.clear()  # the dedicated copy's supervisor dies; it has a job id
    cache(name(*cells[0]), complete=True)
    clock[0] += 700
    E.pods_pass(st, d, CODE)
    assert st["pods"]["chess-swp0"]["state"] == "queued" and len(st["pods"]) == 2  # 830 s after the submission: not yet; no twin on the failing pool
    clock[0] += 100
    E.pods_pass(st, d, CODE)
    assert st["pods"]["chess-swp0"]["state"] == "dead" and st["queue"] == {name(*cells[1]): {"budget": 2 ** 21, "since": clock[0]}}  # the finished run stays out
    assert "chess-swp0 supervisor gone without completing: its unfinished runs go back to the queue" in open(f"{d}/driver.log").read()


def test_pods_pass_keeps_a_dead_copys_runs_with_its_twin(d, clock, world):
    st = submitted(d, world, ("20m", 256, 8e-5))
    world.sessions.discard("rl-chess-swp1")
    clock[0] += 901
    E.pods_pass(st, d, CODE)
    assert [pd["state"] for pd in st["pods"].values()] == ["queued", "dead"] and st["queue"] == {} and len(world.launched) == 2
    assert open(f"{d}/driver.log").read().endswith("chess-swp1 supervisor gone without completing\n")


def test_pods_pass_adds_a_twin_on_the_other_pool(d, clock, world):
    world.fail.add("borrowing")
    cells = (("20m", 256, 8e-5), ("20m", 128, 8e-5))
    st = submitted(d, world, *cells)
    clock[0] += 130
    E.pods_pass(st, d, CODE)  # the borrowing copy failed; the dedicated one is queued alone, but borrowing failed just now
    assert [pd["state"] for pd in st["pods"].values()] == ["queued", "failed"] and len(world.launched) == 2
    world.fail.clear()
    cache(name(*cells[0]), [(2 ** 20, 0.5)])  # half done
    cache(name(*cells[1]), complete=True)
    clock[0] += 1799
    E.pods_pass(st, d, CODE)
    assert len(st["pods"]) == 2  # borrowing failed a submission less than 30 min ago
    clock[0] += 1
    E.pods_pass(st, d, CODE)
    assert list(st["pods"]) == ["chess-swp0", "chess-swp1", "chess-swp2"]
    twin = st["pods"]["chess-swp2"]
    assert (twin["borrow"], twin["twin"], st["pods"]["chess-swp0"]["twin"]) == (True, "chess-swp0", "chess-swp2")
    assert twin["runs"] == {name(*cells[0]): 2 ** 21} and twin["h"] == round(E.info(P.ev_job(*cells[0], 0))["h"] / 2, 1)  # the unfinished run's rest
    clock[0] += 600
    E.pods_pass(st, d, CODE)
    assert len(st["pods"]) == 3  # the twin is active: no third copy


# ---- ev_sweep: a pass, the state file ----

def test_state_round_trip(d, clock, world):
    """A pass with nothing to do rewrites driver_state.json whole and unchanged (unknown keys too) and writes status.txt."""
    all_ended()
    st = submitted(d, world, ("20m", 256, 8e-5))
    st["pods"]["chess-swp0"].update(state="done", flips=1)
    st["pods"]["chess-swp1"].update(state="cancelled")
    st.update(fails={"borrowing": 5.0}, note="kept")
    with open(f"{d}/driver_state.json", "w") as f:
        json.dump(st, f)
    calls = len(world.calls)
    E.main(["--state-dir", d, "--code-ref", CODE, "--launch"])
    assert json.load(open(f"{d}/driver_state.json")) == st and not os.path.exists(f"{d}/driver_state.json.tmp")
    assert open(f"{d}/driver_state.json").read() == json.dumps(st, indent=1)
    assert world.calls[calls] == ["aws", "s3", "sync", E.RUNS, f"{d}/cache", "--only-show-errors", "--exclude", "*", "--include", "*_ev/best.json",
                                  "--include", "*_ev/COMPLETE.json"]  # the cache is the state dir's
    status = open(f"{d}/status.txt").read().splitlines()
    assert status[1:] == ["20m: 54/54 seed-0 runs done, 0/37 budgets final, 0 cells flagged for seed 1",
                          "50m: 54/54 seed-0 runs done, 0/37 budgets final, 0 cells flagged for seed 1",
                          "seed 1: 0 runs planned, 0 complete, 0 waiting to continue", "queue: 0 runs; jobs active 0: "]
    assert os.path.exists(f"{d}/DONE") and "seed 0 and seed 1 complete: done" in open(f"{d}/driver.log").read()


def test_state_is_replaced_whole(d, clock, world, monkeypatch):
    """The pass writes the new state beside the old one and renames it over: racer.py never reads half a file."""
    with open(f"{d}/driver_state.json", "w") as f:
        json.dump(state(queue={name("20m", 256, 8e-5): {"budget": 2 ** 21, "since": 0}}), f)
    seen, replace = [], os.replace

    def spy(src, dst):
        if dst == f"{d}/driver_state.json":  # the old file is whole until now
            seen.append((src, len(json.load(open(dst))["pods"]), len(json.load(open(src))["pods"])))
        replace(src, dst)
    monkeypatch.setattr(os, "replace", spy)
    E.main(["--state-dir", d, "--code-ref", CODE, "--launch"])
    assert seen == [(f"{d}/driver_state.json.tmp", 0, 2)] and len(json.load(open(f"{d}/driver_state.json"))["pods"]) == 2


def test_pass_launches_the_last_seed1_runs_at_once(d, clock, world):
    """Every seed-0 run has ended, so no more flags will come: the pass that flags the last cells also launches them."""
    all_ended()
    a, b = (name("20m", 32, lr) for lr in (8e-5, 1.13e-4))
    for n in (a, b):
        cache(n, [(r, 0.8) for r in E.schedule(P.ev_job(*E.parts(n), 0))])
    with open(f"{d}/driver_state.json", "w") as f:
        json.dump(state(), f)
    E.main(["--state-dir", d, "--code-ref", CODE, "--launch"])
    st = json.load(open(f"{d}/driver_state.json"))
    assert st["queue"] == {} and [sorted(pd["runs"]) for pd in st["pods"].values()] == [sorted(n.replace("_s0_", "_s1_") for n in (a, b))] * 2
    assert not os.path.exists(f"{d}/DONE") and open(f"{d}/status.txt").read().splitlines()[3:] == [
        "seed 1: 2 runs planned, 0 complete, 0 waiting to continue",
        "queue: 0 runs; jobs active 2: chess-swp0 queued dedicated 2 runs, chess-swp1 queued borrowing 2 runs"]


def test_pass_is_not_done_while_runs_are_out(d, clock, world):
    with open(f"{d}/driver_state.json", "w") as f:
        json.dump(state(), f)
    E.main(["--state-dir", d, "--code-ref", CODE, "--launch"])
    assert not os.path.exists(f"{d}/DONE") and world.launched == []  # seed 0 has not ended and nothing is queued


def test_init_queues_the_whole_sweep(d, clock, world):
    done = name("20m", 256, 8e-5)
    cache(done, complete=True)
    E.main(["--state-dir", d, "--code-ref", CODE, "--init", "--launch"])
    st = json.load(open(f"{d}/driver_state.json"))
    runs = [n for pd in st["pods"].values() if not pd["borrow"] for n in pd["runs"]]
    assert len(runs) == len(set(runs)) == 107 and done not in runs and st["queue"] == {} and st["n"] == len(st["pods"]) == len(world.launched)
    assert all(st["pods"][pd["twin"]]["twin"] == t and st["pods"][pd["twin"]]["runs"] == pd["runs"] for t, pd in st["pods"].items())
    assert {x["CODE_REF"] for x in world.launched} == {CODE}
    for more in ([], ["--launch"]):
        with pytest.raises(SystemExit, match="exists: a sweep is recorded here"):
            E.main(["--state-dir", d, "--code-ref", CODE, "--init", *more])


def tree(top):
    """Every file under `top`: its content and modification time."""
    return {os.path.join(p, f): (open(os.path.join(p, f), "rb").read(), os.stat(os.path.join(p, f)).st_mtime_ns)
            for p, _, fs in os.walk(top) for f in fs}


def test_a_pass_without_launch_runs_and_writes_nothing(d, clock, world, capsys):
    """The default is a dry run: no command, no file; it prints the flags, the continuations and the pods of the pass."""
    all_ended()
    a, b = (name("20m", 32, lr) for lr in (8e-5, 1.13e-4))
    for n in (a, b):
        cache(n, [(r, 0.8) for r in E.schedule(P.ev_job(*E.parts(n), 0))])
    a1 = a.replace("_s0_", "_s1_")
    cache(a1, complete=True)  # a's seed-1 run finished at 2^17 and is flagged beyond it
    st = state(n=7, flagged={a: 47104}, seed1={a1: 2 ** 17}, queue={name("50m", 256, 8e-5): {"budget": 2 ** 21, "since": 0}})
    with open(f"{d}/driver_state.json", "w") as f:
        json.dump(st, f)
    before = tree(d)
    E.main(["--state-dir", d, "--code-ref", CODE])
    assert world.calls == [] and world.spawned == [] and tree(d) == before and os.path.exists(f"{E.CACHE}/{a1}/COMPLETE.json")
    out = capsys.readouterr().out.splitlines()
    assert out[:2] == [f"flag {b} at 4096 rollouts (80.0 vs best 80.0)", f"continue {a1}: 131072 -> 2097152 rollouts"]
    assert [re.sub(r"~[\d.]+ h", "~N h", x) for x in out[2:4]] == [  # the queued run and the two seed-1 runs share a pod
        "submit chess-swp7 (dedicated, 3 runs, ~N h): not submitted: a dry run",
        "submit chess-swp8 (borrowing, 3 runs, ~N h, twin of chess-swp7): not submitted: a dry run"]
    assert out[4:] == ["20m: 54/54 seed-0 runs done, 35/37 budgets final, 2 cells flagged for seed 1",
                       "50m: 54/54 seed-0 runs done, 0/37 budgets final, 0 cells flagged for seed 1",
                       "seed 1: 2 runs planned, 1 complete, 0 waiting to continue",
                       "queue: 0 runs; jobs active 2: chess-swp7 queued dedicated 3 runs, chess-swp8 queued borrowing 3 runs"]


def test_init_without_launch_starts_nothing(tmp_path, clock, world, capsys):
    """--init alone shows the sweep's first pass: nothing is submitted and the state dir stays empty."""
    (tmp_path / "state").mkdir()
    E.main(["--state-dir", str(tmp_path / "state"), "--code-ref", CODE, "--init"])
    out = capsys.readouterr().out.splitlines()
    assert world.calls == [] and os.listdir(tmp_path / "state") == []
    assert sum(x.startswith("submit chess-swp") for x in out) == 32 and out[-1].startswith("queue: 0 runs; jobs active 32: chess-swp0 queued dedicated")


def test_a_pass_stops_before_anything_when_a_later_tag_was_launched(d, clock, world):
    """A state behind its pods, or a second sweep under the same tags: the launcher would replace a live supervisor. The
    pass stops before it syncs, moves a seed-1 run's marker or submits a pod, also when the next tag itself is free."""
    all_ended()
    a = name("20m", 32, 8e-5)
    a1 = a.replace("_s0_", "_s1_")
    cache(a, [(r, 0.8) for r in E.schedule(P.ev_job("20m", 32, 8e-5, 0))])
    cache(a1, complete=True)  # finished at 2^17 and flagged beyond it: the pass would move its marker aside and queue it
    st = state(n=3, flagged={a: 47104}, seed1={a1: 2 ** 17}, queue={name("50m", 256, 8e-5): {"budget": 2 ** 21, "since": 0}})
    with open(f"{d}/driver_state.json", "w") as f:
        json.dump(st, f)
    for x in ("chess-swp2-20261203", "chess-swp4-20261203", "chess-swp12-20261204", "chess-swp3-g0-20261204", "chess-swpx-20261204"):
        (world.sup / x).mkdir()  # tag 3, the next one, is free; 4 and 12 were launched; the others are not the sweep's
    before = tree(d)
    for more in ([], ["--launch"]):  # the dry run says so too
        with pytest.raises(SystemExit, match=r"the next tag is chess-swp3, but 2 of the tags from it on were launched "
                                             r"\(.*/chess-swp12-20261204\): the state in .* is behind its pods"):
            E.main(["--state-dir", d, "--code-ref", CODE, *more])
    assert world.calls == [] and world.moved == [] and tree(d) == before and os.path.exists(f"{E.CACHE}/{a1}/COMPLETE.json")
    for x in ("chess-swp4-20261203", "chess-swp12-20261204"):
        (world.sup / x).rmdir()
    E.main(["--state-dir", d, "--code-ref", CODE, "--launch"])  # no later tag: the pass moves the marker and submits
    assert len(world.moved) == 1 and [x["TAG"] for x in world.launched] == ["chess-swp3", "chess-swp4"]
    with pytest.raises(SystemExit, match="exists: a sweep is recorded here"):
        E.main(["--state-dir", d, "--code-ref", CODE, "--init"])
    os.remove(f"{d}/driver_state.json")
    with pytest.raises(SystemExit, match="the next tag is chess-swp0, but 3 of the tags from it on were launched"):
        E.main(["--state-dir", d, "--code-ref", CODE, "--init", "--launch"])  # a new sweep under the tags of another
    assert len(world.launched) == 2 and not os.path.exists(f"{d}/driver_state.json")


# ---- refusals ----

@pytest.mark.parametrize("main, args", [
    (E.main, []), (E.main, ["--code-ref", CODE]), (E.main, ["--state-dir", "{d}"]), (E.main, ["--state-dir", "{d}/none", "--code-ref", CODE]),
    (E.main, ["--state-dir", "{d}", "--code-ref", CODE]),  # a dir without driver_state.json is not a sweep's
    (E.main, ["--state-dir", "{d}", "--code-ref", CODE, "--launch"]),
    (R.main, []), (R.main, ["--state-dir", "{d}/none"]), (R.main, ["--state-dir", "{d}"]), (R.main, ["--state-dir", "{d}", "--launch"]),
    (R.main, ["--state-dir", "{d}", "--prefix", "chess-x-", "--launch"]),
    (K.main, ["b3", "--code-ref", CODE, "--launch"]), (K.main, ["b3", "--state-dir", "{d}", "--launch"]),
    (K.main, ["b3", "--state-dir", "{d}/none", "--code-ref", CODE, "--launch"]),
    (S.main, ["--code-ref", CODE, "--prefix", "chess-x-", "--launch", "{d}/p.json"]),
    (S.main, ["--state-dir", "{d}", "--prefix", "chess-x-", "--launch", "{d}/p.json"]),
    (S.main, ["--state-dir", "{d}/none", "--code-ref", CODE, "--prefix", "chess-x-", "--launch", "{d}/p.json"]),
])
def test_refuses_without_a_state_dir_or_code_ref(main, args, d, world, capsys):
    """No default state dir and no default code ref: without them nothing is read, written or launched."""
    with open(f"{d}/p.json", "w") as f:
        json.dump({"data": ["x"], "jobs": [{"share": 1.0}]}, f)
    before = sorted(os.listdir(d))
    with pytest.raises(SystemExit) as e:
        main([a.replace("{d}", d) for a in args])
    assert e.value.code not in (0, None) and world.calls == [] and world.spawned == [] and sorted(os.listdir(d)) == before


# ---- racer ----

def sup(job=None, first=None, status=None, d="/sup"):
    return job, first, status, d


def test_decide():
    """The copy that started first wins; both started: the earlier IN_PROGRESS, the first of the pair on a tie."""
    a, b = "chess-x-g0", "chess-x-d0"
    on = lambda job, first: sup(job, first, "IN_PROGRESS")
    assert R.decide(a, b, sup("ja"), sup("jb"), set()) is None
    assert R.decide(a, b, sup("ja"), sup("jb"), {b})[:2] == (b, a) and R.decide(a, b, sup("ja"), sup("jb"), {a})[:2] == (a, b)
    assert R.decide(a, b, on("ja", "2026-12-04T21:07"), sup("jb"), set())[:2] == (a, b)
    assert R.decide(a, b, sup("ja"), sup("jb", status="COMPLETED_RECEIPTS"), set())[:2] == (b, a)
    assert R.decide(a, b, on("ja", "2026-12-04T21:07"), on("jb", "2026-12-04T21:06"), set()) == (b, a, f"both started; keeping the earlier copy, {b}")
    assert R.decide(a, b, on("ja", "2026-12-04T21:07"), on("jb", "2026-12-04T21:07"), {a, b})[:2] == (a, b)
    assert R.decide(a, b, sup("ja"), on("jb", "2026-12-04T21:07"), {a, b})[:2] == (b, a)  # Running without a logged start counts as later
    assert R.decide(a, b, sup("ja"), sup("jb"), {a, b}) == (a, b, f"both started; keeping the earlier copy, {a}")
    assert R.decide(a, b, sup("ja"), sup("jb"), {a}) == (a, b, f"{a} started first")
    # a ran and was preempted: its supervisor queued the job again (IN_PROGRESS is in its log, QUEUED is its last status)
    again = sup("ja", "2026-12-04T21:07", "QUEUED")
    assert R.decide(a, b, again, sup("jb"), set()) is None and R.decide(a, b, again, sup("jb"), {b}) == (b, a, f"{b} started first")
    assert R.decide(a, b, again, on("jb", "2026-12-04T22:00"), {a})[:2] == (a, b)  # both run now: a's first start is the earlier


def test_twins_are_the_active_undecided_pairs():
    pod = lambda state, twin: {"state": state, "twin": twin}
    st = {"pods": {"p0": pod("queued", "p1"), "p1": pod("running", "p0"), "p2": pod("queued", "p3"), "p3": pod("failed", "p2"),
                   "p4": pod("queued", None), "p5": pod("queued", "p6"), "p6": pod("queued", "p5"), "p10": pod("queued", "p9"), "p9": pod("queued", "p10")}}
    assert R.twins(st, {}) == [("p0", "p1"), ("p10", "p9"), ("p5", "p6")] and R.twins(st, {"p6": "p5"}) == [("p0", "p1"), ("p10", "p9")]


def test_racer_cancels_the_twin_that_starts_second(d, clock, world, monkeypatch, capsys):
    st = submitted(d, world, ("20m", 256, 8e-5), ("50m", 256, 8e-5), ("50m", 128, 8e-5), ("50m", 64, 8e-5), ("50m", 32, 8e-5))
    with open(f"{d}/driver_state.json", "w") as f:
        json.dump(st, f)
    world.up.add("chess-swp1")  # the borrowing copy of the first pair runs; the second pair is still queued
    polls = []
    R.main(["--state-dir", d])  # without --launch: the decision as it stands, and nothing else
    assert capsys.readouterr().out == "chess-swp0 / chess-swp1: chess-swp1 started first; chess-swp0 would be cancelled\nchess-swp2 / chess-swp3: neither has started\n"
    assert world.cancelled == [] and sorted(os.listdir(d)) == ["driver.log", "driver_state.json", "plans"] and not list(world.sup.glob("*/STOP"))
    monkeypatch.setattr(R.time, "sleep", lambda s: (polls.append(s), open(f"{d}/DONE", "w").close()))  # one poll, then the sweep is done
    R.main(["--state-dir", d, "--launch"])
    assert polls == [30] and json.load(open(f"{d}/race_decisions.json")) == {"chess-swp0": "chess-swp1"}
    assert world.cancelled == ["job_x1"] and os.path.exists(world.sup / "chess-swp0-20261204" / "STOP")
    assert not os.path.exists(world.sup / "chess-swp1-20261204" / "STOP") and world.sessions == {"rl-chess-swp1", "rl-chess-swp2", "rl-chess-swp3"}
    log = open(f"{d}/racer.log").read().splitlines()
    assert [x.split(" ", 1)[1] for x in log] == ["start", "cancel chess-swp0 (job_x1): chess-swp1 started first -> True", "DONE exists: exiting"]
    assert json.load(open(f"{d}/driver_state.json")) == st  # the racer never writes the driver's state
    E.pods_pass(st, d, CODE)  # the driver's next pass takes the decision
    assert [pd["state"] for pd in st["pods"].values()] == ["cancelled", "running", "queued", "queued"]


def test_racer_waits_for_a_loser_without_a_job_id(d, world):
    log = []
    for tag in ("chess-x-g0", "chess-x-d0"):
        (world.sup / f"{tag}-20261204").mkdir()
    (world.sup / "chess-x-g0-20261204" / "launch.log").write_text("job_id=job_g\n")
    world.started("chess-x-g0", job="job_g")
    assert R.settle("chess-x-g0", "chess-x-d0", set(), log.append) is None and world.cancelled == []  # d0 is being submitted
    (world.sup / "chess-x-d0-20261204" / "launch.log").write_text("job_id=job_d\n")
    assert R.settle("chess-x-g0", "chess-x-d0", set(), log.append) == ("chess-x-d0", "chess-x-g0") and world.cancelled == ["job_d"]
    assert log == ["cancel chess-x-d0 (job_d): chess-x-g0 started first -> True"]
    assert R.settle("chess-y-g0", "chess-y-d0", {"chess-y-d0"}, log.append) is None  # the sweep waits for a copy without a state dir
    assert R.settle("chess-y-g0", "chess-y-d0", {"chess-y-d0"}, log.append, absent_loses=True) == ("chess-y-g0", "chess-y-d0") and len(log) == 1


def test_racer_pairs_of_a_prefix(d, world, monkeypatch, capsys):
    """<prefix>g<k> against <prefix>d<k>: the later start is cancelled, the borrowing copy kept on a tie."""
    for k in range(3):
        for side in "gd":
            pods.launch(f"chess-x-{side}{k}", f"{d}/p.json", 1, side == "g", CODE)
    world.started("chess-x-d0", "2026-12-04T21:00:00.000001")
    world.started("chess-x-g0", "2026-12-04T21:00:09.000001")
    world.up |= {"chess-x-g1", "chess-x-d1"}
    polls = []
    R.main(["--state-dir", d, "--prefix", "chess-x-", "--pairs", "3"])  # without --launch
    assert capsys.readouterr().out.splitlines() == [
        "chess-x-g0 / chess-x-d0: both started; keeping the earlier copy, chess-x-d0; chess-x-g0 would be cancelled",
        "chess-x-g1 / chess-x-d1: both started; keeping the earlier copy, chess-x-g1; chess-x-d1 would be cancelled",
        "chess-x-g2 / chess-x-d2: neither has started"]
    assert world.cancelled == [] and os.listdir(d) == [] and len(world.sessions) == 6
    monkeypatch.setattr(R.time, "sleep", lambda s: (polls.append(s), world.up.add("chess-x-d2")))  # the third pair starts after the first poll
    R.main(["--state-dir", d, "--prefix", "chess-x-", "--pairs", "3", "--launch"])
    assert len(polls) == 2 and world.sessions == {"rl-chess-x-d0", "rl-chess-x-g1", "rl-chess-x-d2"}
    log = [x.split(" ", 1)[1] for x in open(f"{d}/race_chess-x.log").read().splitlines()]
    assert log == ["start, 3 pairs", "cancel chess-x-g0 (job_x1): both started; keeping the earlier copy, chess-x-d0 -> True",
                   "cancel chess-x-d1 (job_x4): both started; keeping the earlier copy, chess-x-g1 -> True",
                   "cancel chess-x-g2 (job_x5): chess-x-d2 started first -> True", "all pairs decided"]


def test_racer_leaves_out_a_pair_that_was_not_launched(d, world, monkeypatch):
    """A pair neither copy of which has a state dir (the launcher refused both) cannot start: the watcher does not wait
    for it. A pair with one copy is decided when that copy starts."""
    for tag, borrow in (("chess-x-g0", True), ("chess-x-d0", False), ("chess-x-d1", False)):
        pods.launch(tag, f"{d}/p.json", 1, borrow, CODE)
    assert R.pairs_of("chess-x-", 3) == {0: ("chess-x-g0", "chess-x-d0"), 1: ("chess-x-g1", "chess-x-d1")}
    world.up |= {"chess-x-g0", "chess-x-d1"}
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    R.main(["--state-dir", d, "--prefix", "chess-x-", "--pairs", "3", "--launch"])
    log = [x.split(" ", 1)[1] for x in open(f"{d}/race_chess-x.log").read().splitlines()]
    assert log == ["start, 3 pairs, 1 of them not launched or stopped", "cancel chess-x-d0 (job_x2): chess-x-g0 started first -> True", "all pairs decided"]


def test_a_second_watcher_leaves_the_decided_pairs_alone(d, world, monkeypatch, capsys):
    """Prefix mode keeps no decisions, and a cancelled loser's last status stays IN_PROGRESS for good (its supervisor is
    gone), so to a watcher started again a loser looks started and a winner that was preempted since does not. The
    loser's STOP file is the decision: its pair is not watched again."""
    for k in range(2):
        for side in "gd":
            pods.launch(f"chess-x-{side}{k}", f"{d}/p.json", 1, side == "g", CODE)
    world.started("chess-x-d0", "2026-12-04T21:00:00.000001")
    world.started("chess-x-g0", "2026-12-04T21:00:09.000001")  # both started: g0 is cancelled, IN_PROGRESS its last status
    monkeypatch.setattr(R.time, "sleep", lambda s: world.up.add("chess-x-d1"))
    R.main(["--state-dir", d, "--prefix", "chess-x-", "--pairs", "2", "--launch"])
    assert world.cancelled == ["job_x1", "job_x3"] and world.sessions == {"rl-chess-x-d0", "rl-chess-x-d1"}
    with open(world.sup / "chess-x-d0-20261204" / "supervisor.out", "a") as f:  # the winner is preempted and queued again
        f.write("2026-12-04T22:00:00.000001+00:00 name=chess-x-d0 job_id=job_x2 status=QUEUED\n")
    world.up.clear()
    assert R.decide("chess-x-g0", "chess-x-d0", pods.supervisor("chess-x-g0"), pods.supervisor("chess-x-d0"), set())[:2] == ("chess-x-g0", "chess-x-d0")
    assert R.pairs_of("chess-x-", 2) == {}
    capsys.readouterr()
    R.main(["--state-dir", d, "--prefix", "chess-x-", "--pairs", "2"])
    assert capsys.readouterr().out == ""
    monkeypatch.setattr(R.time, "sleep", lambda s: pytest.fail("nothing is left to watch"))
    R.main(["--state-dir", d, "--prefix", "chess-x-", "--pairs", "2", "--launch"])
    assert world.cancelled == ["job_x1", "job_x3"] and world.sessions == {"rl-chess-x-d0", "rl-chess-x-d1"}  # the survivors stay
    assert not os.path.exists(world.sup / "chess-x-d0-20261204" / "STOP")
    log = [x.split(" ", 1)[1] for x in open(f"{d}/race_chess-x.log").read().splitlines()]
    assert log[-2:] == ["start, 2 pairs, 2 of them not launched or stopped", "all pairs decided"]
    pods.launch("chess-x-d2", f"{d}/p.json", 1, False, CODE)  # a pair launched since is watched; one stopped by hand is not
    pods.launch("chess-x-g3", f"{d}/p.json", 1, True, CODE)
    open(world.sup / "chess-x-g3-20261204" / "STOP", "w").close()
    assert R.pairs_of("chess-x-", 4) == {2: ("chess-x-g2", "chess-x-d2")}


# ---- pack_ladder ----

# (band, fkl): (pods, runs, sha256[:12] of the pod plans as sorted JSON: the plans launched as chess-b3-p*, chess-b4-p*, chess-fkl-b3-p*)
LADDERS = {("b3", False): (11, 64, "b078854f7e0a"), ("b4", False): (11, 64, "e6100534cb48"), ("b3", True): (10, 48, "9a027707d242")}
# (size, at the size's standard budget): runs per GPU
PER_GPU = {("20m", True): 2, ("20m", False): 3, ("50m", True): 2, ("50m", False): 2, ("100m", True): 1, ("100m", False): 2, ("200m", True): 1, ("200m", False): 2}


@pytest.mark.parametrize("band, fkl", sorted(LADDERS))
def test_ladder_pods(band, fkl, capsys):
    npods, nruns, digest = LADDERS[band, fkl]
    ledger, packed = K.ladder(band, "/state", fkl)
    stem = f"chess-fkl-{band}" if fkl else f"chess-{band}"
    assert ledger == ("/state/runs.json" if fkl else f"/state/runs_{band}.json") and [p["tag"] for p in packed] == [f"{stem}-p{k}" for k in range(npods)]
    assert [p["path"] for p in packed] == [f"/state/{'plans' if fkl else 'plans_' + band}/{p['tag']}.json" for p in packed]
    assert [p["borrow"] for p in packed] == [k >= (npods + 1) // 2 for k in range(npods)]  # the longer half dedicated
    names = [r["run"] for p in packed for r in p["rows"]]
    sizes = K.FKL_SIZES if fkl else tuple(P.BAND_LRS)
    want = [P.band_name(s, band, p, lr).replace("_5B_", "_fkl_" if fkl else "_5B_") for s in sizes for lr in P.BAND_LRS[s] for p in sorted(P.MID)]
    assert sorted(names) == sorted(want) and len(names) == nruns
    for p in packed:
        jobs, groups = p["plan"]["jobs"], S.gpu_groups(p["plan"])  # whole GPUs: every group's shares sum to 1
        assert p["plan"]["data"] == [f"chess_rlb_{band}full"] and len(groups) == p["gpus"] <= K.GPUS
        assert [j["run"].rsplit("/", 1)[1] for j in jobs] == [r["run"] for r in p["rows"]]
        assert all(j["share"] == 1 / len(g) and len({x["run"].split("_")[0] for x in g}) == 1 for g in groups for j in g)
        for j, r in zip(jobs, p["rows"]):
            c, size, want = j["cmds"][0], r["size"], P.band_job(r["size"], band, r["B"] // 16, r["lr"])
            assert r == {**r, "tag": p["tag"], "borrow": p["borrow"], "plan": p["path"], "deadline": 120, "gpus": p["gpus"], "share": round(j["share"], 3)}
            assert len(j["cmds"]) == 1 and int(c[c.index("--val-rollouts") + 1]) == r["budget"] == P.band_budget(size, r["B"] // 16)
            if fkl:
                assert j["inputs"] == [f"chess/bases/fkl20m_{size}_5B"] == [c[c.index("--base") + 1]] and c[c.index("--wandb-id") + 1] == f"rls-{r['run']}"
                assert c[c.index("--out") + 1] == j["run"] == f"runs/chess_rlb_{band}full/rls/{r['run']}"
            else:
                assert {k: v for k, v in j.items() if k not in ("share", "cmds")} == {k: v for k, v in want.items() if k not in ("share", "cmds")}
            # band_job's command without the startup tests, but for the memory settings (and the fkl base, run dir and id)
            changed = {c[i - 1] for i, (x, y) in enumerate(zip(c, want["cmds"][1])) if x != y}
            assert len(c) == len(want["cmds"][1]) and changed <= {"--micro", "--decode-mem-gb"} | ({"--base", "--out", "--wandb-id"} if fkl else set())
            per = PER_GPU[size, r["budget"] == P.BAND_BUDGET[size]]
            assert round(1 / j["share"]) <= per  # a short last group's runs get the GPU between them
            assert (int(c[c.index("--micro") + 1]), int(c[c.index("--decode-mem-gb") + 1])) == (K.MEM[size, 1 / per] if per > 1 else (P.BAND_MICRO[size], 60))
    assert hashlib.sha256(json.dumps([p["plan"] for p in packed], sort_keys=True).encode()).hexdigest()[:12] == digest


def test_pack_ladder_launch(d, world, capsys):
    K.main(["b3", "--state-dir", d, "--code-ref", CODE])  # a dry run prints the pods and writes nothing
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "chess-b3-p0: 4 GPUs,  8 runs, ~33 h, dedicated: 20mx2 | 20mx2 | 20mx2 | 20mx2" and out[-1] == "64 runs in 11 pods"
    assert os.listdir(d) == [] and world.calls == []
    K.main(["b3", "--fkl", "--state-dir", d, "--code-ref", CODE, "--launch"])
    ledger, packed = K.ladder("b3", d, True)
    assert sorted(os.listdir(d)) == ["plans", "runs.json"] and sorted(os.listdir(f"{d}/plans")) == sorted(f"chess-fkl-b3-p{k}.json" for k in range(10))
    assert all(json.load(open(p["path"])) == p["plan"] for p in packed)
    led = json.load(open(ledger))
    assert (led["band"], led["code"], len(led["runs"])) == ("B3", CODE, 48) and re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d UTC", led["launched"])
    assert led["runs"] == [r for p in packed for r in p["rows"]]
    assert set(led["runs"][0]) == {"tag", "run", "size", "B", "lr", "budget", "borrow", "plan", "deadline", "gpus", "share"}
    assert world.launched == [{"CODE_REF": CODE, "TAG": p["tag"], "GPUS": str(p["gpus"]), "PLAN": p["path"],
                               "ALLOW_BORROWING": "true" if p["borrow"] else "false", "DEADLINE_HOURS": "120"} for p in packed]
    assert [x["GPUS"] for x in world.launched] == ["4"] * 9 + ["1"]
    with pytest.raises(SystemExit, match="runs.json exists: this ladder was launched"):  # a second launch would replace live supervisors
        K.main(["b3", "--fkl", "--state-dir", d, "--code-ref", CODE, "--launch"])
    os.mkdir(f"{d}/other")  # the same from another state dir: the pods' supervisor state dirs say so, and nothing is written
    with pytest.raises(SystemExit, match=r"^chess-fkl-b3-p0 .* chess-fkl-b3-p9 were launched before .*: this ladder was launched from another state dir$"):
        K.main(["b3", "--fkl", "--state-dir", f"{d}/other", "--code-ref", CODE, "--launch"])
    os.rmdir(f"{d}/other")
    assert len(world.launched) == 10
    K.main(["B3", "--state-dir", d, "--code-ref", CODE, "--launch"])  # the band's own ladder: its own ledger and plans dir
    assert sorted(os.listdir(d)) == ["plans", "plans_b3", "runs.json", "runs_b3.json"] and len(world.launched) == 21


def test_pack_ladder_names_the_pods_the_launcher_refused(d, world, capsys):
    world.fail |= {"chess-b4-p3", "chess-b4-p7"}
    with pytest.raises(SystemExit, match=r"not submitted: chess-b4-p3 chess-b4-p7\. Their runs are in .*/runs_b4.json"):
        K.main(["b4", "--state-dir", d, "--code-ref", CODE, "--launch"])
    assert len(world.launched) == 11 and len(world.sessions) == 9 and len(json.load(open(f"{d}/runs_b4.json"))["runs"]) == 64  # every pod was tried


# ---- split_pods ----

def test_gpu_groups():
    job = lambda run, share: {"run": run, "share": share}
    plan = {"data": ["x"], "jobs": [job("a0", 0.5), job("a1", 0.5), job("a2", 1.0)] + [job("b0", 1 / 3)] * 3 + [job("b1", 0.25)] * 4}
    assert [[j["run"] for j in g] for g in S.gpu_groups(plan)] == [["a0", "a1"], ["a2"], ["b0"] * 3, ["b1"] * 4]
    with pytest.raises(AssertionError, match="ragged.json: the last group's shares sum to 0.5"):
        S.gpu_groups({"data": ["x"], "jobs": [job("c0", 1.0), job("c1", 0.5)]}, "ragged.json")


def test_split_pods_launch(d, world, capsys):
    _, packed = K.ladder("b3", d, True)
    files = []
    for p in packed[:2]:
        files.append(f"{d}/{p['tag']}.json")
        with open(files[-1], "w") as f:
            json.dump(p["plan"], f)
    capsys.readouterr()
    S.main(["--state-dir", d, "--code-ref", CODE, "--prefix", "chess-fkl-b3s-", "--stem", "split", "--deadline-hours", "120", *files])
    assert capsys.readouterr().out == "chess-fkl-b3s-: 14 runs in 8 one-GPU pod pairs\n" and world.calls == [] and "plans" not in os.listdir(d)
    S.main(["--state-dir", d, "--code-ref", CODE, "--prefix", "chess-fkl-b3s-", "--stem", "split", "--deadline-hours", "120", "--launch", *files])
    assert sorted(os.listdir(f"{d}/plans")) == [f"split-p{k}.json" for k in range(8)]
    plans = [json.load(open(f"{d}/plans/split-p{k}.json")) for k in range(8)]
    assert [j for pl in plans for j in pl["jobs"]] == [j for p in packed[:2] for j in p["plan"]["jobs"]]
    assert all(pl["data"] == ["chess_rlb_b3full"] and sum(j["share"] for j in pl["jobs"]) == pytest.approx(1) for pl in plans)
    assert world.launched == [{"CODE_REF": CODE, "TAG": f"chess-fkl-b3s-{side}{k}", "GPUS": "1", "PLAN": f"{d}/plans/split-p{k}.json",
                               "ALLOW_BORROWING": "true" if side == "g" else "false", "DEADLINE_HOURS": "120"} for k in range(8) for side in "gd"]
    assert world.spawned == [["setsid", "nohup", sys.executable, os.path.join(SYNTH, "drivers", "racer.py"), "--state-dir", d,
                              "--prefix", "chess-fkl-b3s-", "--pairs", "8", "--launch"]] and os.path.exists(f"{d}/race_split.out")
    with pytest.raises(SystemExit, match="split-p0.json exists: this split was launched"):
        S.main(["--state-dir", d, "--code-ref", CODE, "--prefix", "chess-fkl-b3s-", "--stem", "split", "--launch", *files])
    # the default stem and deadline: a distillation wave's prefix, the launcher's 48 h
    S.main(["--state-dir", d, "--code-ref", CODE, "--prefix", "chess-opd-b3s0-", "--launch", files[0]])
    assert os.path.exists(f"{d}/plans/b3s0-p3.json") and os.path.exists(f"{d}/race_b3s0.out") and world.launched[-1]["DEADLINE_HOURS"] is None
    assert world.spawned[-1][-5:] == ["--prefix", "chess-opd-b3s0-", "--pairs", "4", "--launch"]
    world.fail.add("chess-opd-b3s1-d1")  # a tag the launcher refuses is named; the others and the watcher start
    with pytest.raises(SystemExit, match="^not submitted: chess-opd-b3s1-d1$"):
        S.main(["--state-dir", d, "--code-ref", CODE, "--prefix", "chess-opd-b3s1-", "--launch", files[0]])
    assert [x["TAG"] for x in world.launched[-8:]] == [f"chess-opd-b3s1-{side}{k}" for k in range(4) for side in "gd"]
    assert world.spawned[-1][-5:] == ["--prefix", "chess-opd-b3s1-", "--pairs", "4", "--launch"] and "rl-chess-opd-b3s1-d1" not in world.sessions


def test_split_pods_launches_nothing_twice(d, world):
    """A tag with a supervisor state dir was launched before (from another state dir): nothing is written or launched.
    A split none of whose tags the launcher accepted starts no watcher and leaves no plans, so it can be launched again."""
    with open(f"{d}/p.json", "w") as f:
        json.dump(K.ladder("b3", d, True)[1][0]["plan"], f)
    args = ["--state-dir", d, "--code-ref", CODE, "--prefix", "chess-opd-zz-", "--launch", f"{d}/p.json"]
    (world.sup / "chess-opd-zz-d2-20261203").mkdir()
    with pytest.raises(SystemExit, match="^chess-opd-zz-d2 were launched before .*: use another --prefix$"):
        S.main(args)
    assert world.calls == [] and world.spawned == [] and os.listdir(d) == ["p.json"]
    (world.sup / "chess-opd-zz-d2-20261203").rmdir()
    world.fail |= {"borrowing", "dedicated"}
    with pytest.raises(SystemExit, match=r"^no pod was submitted \(chess-opd-zz-g0 chess-opd-zz-d0 .* chess-opd-zz-d3\)$"):
        S.main(args)
    assert len(world.launched) == 8 and world.spawned == [] and os.listdir(f"{d}/plans") == [] and not os.path.exists(f"{d}/race_zz.out")
    world.fail = set()
    S.main(args)
    assert len(world.launched) == 16 and len(world.spawned) == 1 and len(os.listdir(f"{d}/plans")) == 4


# ---- rnd_ladder ----

def test_rnd_runs_are_the_band_ladders_from_the_rounded_law_bases():
    for band in P.RND_BANDS:
        new, old = K.runs(band, rnd=True), K.runs("b2")
        assert len(new) == len(old) == 64
        for r, o in zip(new, old):
            c, w = r["job"]["cmds"][0], o["job"]["cmds"][0]
            assert r["name"] == P.rnd_name(r["size"], band, r["p"], r["lr"]) and c[-2:] == ["--reward", "strict"] and len(c) == len(w) + 2
            assert {k: r[k] for k in ("size", "p", "lr", "budget", "share", "h")} == {k: o[k] for k in ("size", "p", "lr", "budget", "share", "h")}
            assert {w[i - 1] for i, (x, y) in enumerate(zip(c, w)) if x != y} == {"--base", "--data", "--out", "--wandb-id"}
            assert r["job"]["inputs"] == [c[c.index("--base") + 1]] == [P.rnd_base(r["size"])] and r["job"]["run"] == c[c.index("--out") + 1]
            assert c[c.index("--data") + 1] == f"data/chess_rlm_{band}" and r["job"]["run"] == f"runs/chess_rlm_{band}/rls/{r['name']}"


def test_rnd_ladders_take_the_bands_in_turn():
    packed = L.ladders("/state", ["b1", "b2"])
    assert [p["tag"] for p in packed] == [f"chess-rnd-{b}-p{k}" for k in range(11) for b in ("b1", "b2")]
    for band in ("b1", "b2"):
        mine = [p for p in packed if p["band"] == band]
        assert sorted(r["run"] for p in mine for r in p["rows"]) == sorted(P.rnd_plans(band)) and [p["h"] for p in mine] == sorted((p["h"] for p in mine), reverse=True)
        for p in mine:
            assert p["path"] == f"/state/plans/{p['tag']}.json" and p["plan"]["data"] == [f"chess_rlm_{band}"] and len(S.gpu_groups(p["plan"])) == p["gpus"] <= 4
            assert [j["run"].rsplit("/", 1)[1] for j in p["plan"]["jobs"]] == [r["run"] for r in p["rows"]] and all(len(j["cmds"]) == 1 for j in p["plan"]["jobs"])


def test_rnd_ladder_passes_keep_to_the_cap_and_wait_for_bases(d, world, tmp_path, capsys):
    args = ["--state-dir", d, "--code-ref", CODE]
    L.main(args)  # a dry pass prints the pods and writes nothing
    assert os.listdir(d) == [] and not world.launched and "waits for" in capsys.readouterr().out
    base = {size: f"{paths.S3}/{P.rnd_base(size)}/config.json" for size in P.BAND_LRS}
    world.s3 |= {base["20m"], base["50m"]}
    world.sessions.add("rl-chess-tpp-x")  # 8 GPUs of another ledger are in use; chess-tpp-y has finished
    also = tmp_path / "also.jsonl"
    also.write_text('{"tag": "chess-tpp-x", "gpus": 8}\n{"tag": "chess-tpp-y", "gpus": 8}\n')
    args += ["--also", str(also), "--cap", "20", "--launch"]
    L.main(args)
    ledger = json.load(open(f"{d}/rnd_ladder.json"))
    small = [p for p in ledger["pods"] if {r["size"] for r in p["rows"]} <= {"20m", "50m"}]
    assert ledger["code"] == CODE and [p["tag"] for p in ledger["pods"]] == [p["tag"] for p in L.small(d, ["b1", "b2"]) + L.ladders(d, ["b1", "b2"])]
    assert [x["TAG"] for x in world.launched] == [p["tag"] for p in small[:3]] == [p["tag"] for p in ledger["pods"] if p["launched"]]
    assert sum(p["gpus"] for p in small[:3]) == 12  # 8 + 12 = the cap
    assert all((x["ALLOW_BORROWING"], x["CODE_REF"], x["DEADLINE_HOURS"], x["GPUS"]) == ("true", CODE, "120", "4") for x in world.launched)
    for p in L.small(d, ["b1", "b2"]) + L.ladders(d, ["b1", "b2"]):
        assert json.load(open(p["path"])) == p["plan"]
    L.main(args)  # the cap is full: nothing more
    assert len(world.launched) == 3
    world.sessions.discard(f"rl-{small[0]['tag']}")  # a pod finishes and every base is exported: the next pod in ledger order
    world.s3 |= set(base.values())
    L.main(args)
    left = [p["tag"] for p in ledger["pods"] if not p["launched"]]
    assert [x["TAG"] for x in world.launched[3:]] == left[:1] == ["chess-rnd-b1-s1"]  # the small-batch pods lead the ledger
    world.fail.add(left[1])  # the launcher refuses a pod: the pass says so and the next one tries it again
    world.sessions.discard("rl-chess-tpp-x")
    with pytest.raises(SystemExit, match=f"not submitted: {left[1]}"):
        L.main(args)
    after = {p["tag"]: p["launched"] for p in json.load(open(f"{d}/rnd_ladder.json"))["pods"]}
    assert not after[left[1]] and after[left[2]] and after[left[3]] and [x["TAG"] for x in world.launched[4:]] == left[1:4]  # 12 + 8 GPUs
    with pytest.raises(SystemExit, match="was launched at code"):
        L.main(["--state-dir", d, "--code-ref", "ffff0000", "--launch"])


def test_rnd_solo_ladder_runs_one_per_gpu_and_the_longest_on_two(d, world):
    """--solo: every run of the band's ladder alone on a GPU with rnd_job's own flags; the 20m's and 50m's standard-budget
    runs on two GPUs (fastrl --gpus 2), two to a pod; the first pass of a new state dir launches the small-batch pod and these."""
    packed = L.solo(d, ["b3"])
    jobs = [j for p in packed for j in p["plan"]["jobs"]]
    assert sorted(j["run"].rsplit("/", 1)[1] for j in jobs) == sorted(P.rnd_plans("b3")) and [p["tag"] for p in packed] == [f"chess-rnd-b3-p{k}" for k in range(21)]
    for p in packed:
        assert sum(j["gpus"] for j in p["plan"]["jobs"]) == p["gpus"] <= 4 and len({j["gpus"] for j in p["plan"]["jobs"]}) == 1
        assert [j["run"].rsplit("/", 1)[1] for j in p["plan"]["jobs"]] == [r["run"] for r in p["rows"]] and p["plan"]["data"] == ["chess_rlm_b3"]
        for j, r in zip(p["plan"]["jobs"], p["rows"]):
            (c,), own = j["cmds"], P.rnd_job(r["size"], "b3", r["B"] // 16, r["lr"])["cmds"][1]
            two = r["size"] in ("20m", "50m") and r["budget"] == P.BAND_BUDGET[r["size"]]
            assert j["share"] == r["share"] == 1.0 and j["gpus"] == r.get("gpus", 1) == 1 + two and c == own + ["--gpus", "2"] * two
            assert int(c[c.index("--batch") + 1]) // 4 % j["gpus"] == 0  # a rank's share of a mini-batch's prompts
    assert collections.Counter(j["gpus"] for j in jobs) == {2: 18, 1: 46} and sum(p["gpus"] for p in packed) == 82
    world.s3 |= {f"{paths.S3}/{P.rnd_base(size)}/config.json" for size in P.BAND_LRS}
    L.main(["--state-dir", d, "--code-ref", CODE, "--bands", "b3", "--solo", "--cap", "86", "--launch"])
    ledger = json.load(open(f"{d}/rnd_ladder.json"))
    assert ledger["solo"] and ledger["bands"] == ["b3"] and [p["tag"] for p in ledger["pods"]] == ["chess-rnd-b3-s1"] + [p["tag"] for p in packed]
    assert [(x["TAG"], x["GPUS"]) for x in world.launched] == [(p["tag"], str(p["gpus"])) for p in ledger["pods"]] and all(p["launched"] for p in ledger["pods"])
    assert sum(int(x["GPUS"]) for x in world.launched) == 86 and json.load(open(f"{d}/plans/chess-rnd-b3-p0.json")) == packed[0]["plan"]


def test_rnd_prompts_are_more_rungs_of_the_solo_ladder(d, world, capsys):
    """--prompts 512 --sizes 20m 50m: the 8,192-rollout batch, past the ladder's largest, for the two sizes: rnd_job's runs
    to the standard budgets on two GPUs each, two to a pod under chess-rndbig tags, no small-batch pod; the ledger records it."""
    bands = ["b1", "b2", "b3"]
    packed = L.solo(d, bands, prompts=[512], sizes=["20m", "50m"])
    assert [p["tag"] for p in packed] == [f"chess-rndbig-{b}-p{k}" for k in (0, 1) for b in bands] and all(p["gpus"] == 4 for p in packed)
    for p in packed:
        assert p["plan"]["data"] == [f"chess_rlm_{p['band']}"] and len(p["rows"]) == 2 and len({r["size"] for r in p["rows"]}) == 1
        for j, r in zip(p["plan"]["jobs"], p["rows"]):
            (c,), own = j["cmds"], P.rnd_job(r["size"], p["band"], 512, r["lr"])["cmds"][1]
            assert r["run"] == f"{r['size']}_rnd_{p['band'].upper()}_b512x4_n16_lr{r['lr']:g}_lv" == j["run"].rsplit("/", 1)[1]
            assert (r["B"], r["budget"], r["gpus"], j["gpus"], j["share"]) == (8192, P.BAND_BUDGET[r["size"]], 2, 2, 1.0) and c == own + ["--gpus", "2"]
            assert (c[c.index("--batch") + 1], c[c.index("--steps") + 1]) == ("2048", str(r["budget"] // 32768)) and "strict" in c
    assert sorted((p["band"], r["size"], r["lr"]) for p in packed for r in p["rows"]) == sorted(
        (b, size, lr) for b in bands for size in ("20m", "50m") for lr in P.BAND_LRS[size])
    assert not {r["run"] for p in packed for r in p["rows"]} & {name for b in bands for name in P.rnd_plans(b)}  # none of the ladder's own
    for bad in (["--prompts", "512"], ["--solo", "--sizes", "20m"], ["--solo", "--tag", "chess-x"]):
        with pytest.raises(SystemExit):
            L.main(["--state-dir", d, "--code-ref", CODE, "--bands", *bands, *bad])
    capsys.readouterr()
    world.s3 |= {f"{paths.S3}/{P.rnd_base(size)}/config.json" for size in P.BAND_LRS}
    L.main(["--state-dir", d, "--code-ref", CODE, "--bands", *bands, "--solo", "--prompts", "512", "--sizes", "20m", "50m", "--cap", "24", "--launch"])
    ledger = json.load(open(f"{d}/rnd_ladder.json"))
    assert (ledger["solo"], ledger["prompts"], ledger["sizes"]) == (True, [512], ["20m", "50m"]) and [p["tag"] for p in ledger["pods"]] == [p["tag"] for p in packed]
    assert [(x["TAG"], x["GPUS"]) for x in world.launched] == [(p["tag"], "4") for p in packed] and all(p["launched"] for p in ledger["pods"])
    assert json.load(open(f"{d}/plans/chess-rndbig-b2-p0.json")) == packed[1]["plan"]
    L.main(["--state-dir", d, "--code-ref", CODE, "--cap", "24", "--launch"])  # a later pass: the ledger's pods, no small-batch pod added
    assert [p["tag"] for p in json.load(open(f"{d}/rnd_ladder.json"))["pods"]] == [p["tag"] for p in packed] and len(world.launched) == 6
    assert ledger["tag"] == "chess-rndbig"


def test_rnd_equal_ladders_and_their_other_rungs(d, world, tmp_path):
    """The equal ladders (rl_scale_plan.RND_TOP): ten batch sizes a size, 512 updates of the standard budget at the largest.
    The 20m's 16,384 under its own tag; the start-matched 50m's 8,192 from its start-matched base (--matched --prompts)."""
    have = {size: sorted({16 * p for p in P.MID} | set(P.RND_SMALL.get(size, ())) | ({8192, 16384} if size == "20m" else {8192} if size == "50m" else set()))
            for size in P.BAND_LRS}
    for size, top in P.RND_TOP.items():
        mine = [B for B in have[size] if P.rnd_in_range(size, B)]
        assert len(mine) == 10 and mine[-1] == 16 * top and P.BAND_BUDGET[size] // mine[-1] == 512 and not P.rnd_in_range(size, 2 * mine[-1])
    assert [B for B in have["200m"] if not P.rnd_in_range("200m", B)] == [4096] and all(P.rnd_in_range(s, B) for s in ("20m", "50m", "100m") for B in have[s])
    packed = L.solo(d, ["b1", "b2", "b3"], prompts=[1024], sizes=["20m"], tag="chess-rndbig16")
    assert [p["tag"] for p in packed] == [f"chess-rndbig16-{b}-p0" for b in ("b1", "b2", "b3")] and all(p["gpus"] == 4 and len(p["rows"]) == 2 for p in packed)
    for p in packed:
        for j, r in zip(p["plan"]["jobs"], p["rows"]):
            (c,) = j["cmds"]
            assert r["run"] == f"20m_rnd_{p['band'].upper()}_b1024x4_n16_lr{r['lr']:g}_lv" and (r["B"], r["budget"], j["gpus"]) == (16384, 2 ** 23, 2)
            assert (c[c.index("--batch") + 1], c[c.index("--steps") + 1], c[-2:]) == ("4096", "128", ["--gpus", "2"])
            assert all(int(x) % 65536 == 0 for x in c[c.index("--val-at") + 1:c.index("--val-n")])
    (pod,) = L.solo(d, ["b3"], matched=True, prompts=[512], sizes=["50m"])
    assert pod["tag"] == "chess-rndfklbig-b3-p0" and pod["gpus"] == 4 and [r["run"] for r in pod["rows"]] == [
        f"50m_rndfkl_B3_b512x4_n16_lr{lr:g}_lv" for lr in P.BAND_LRS["50m"]]
    for j, r in zip(pod["plan"]["jobs"], pod["rows"]):
        own = P.rnd_job("50m", "b3", 512, r["lr"])
        assert j["inputs"] == [P.rndfkl_base("50m")] and j["cmds"] == [P.rndfkl(own, "50m", "b3")["cmds"][1] + ["--gpus", "2"]] and r["budget"] == 2 ** 22
    world.s3 |= {f"{paths.S3}/{P.rnd_base(size)}/config.json" for size in P.BAND_LRS}  # the start-matched base is not there yet
    args = ["--state-dir", d, "--code-ref", CODE, "--bands", "b3", "--solo", "--matched", "--prompts", "512", "--sizes", "50m", "--cap", "8", "--launch"]
    L.main(args)
    assert not world.launched
    world.s3.add(f"{paths.S3}/{P.rndfkl_base('50m')}/config.json")
    L.main(["--state-dir", d, "--code-ref", CODE, "--cap", "8", "--launch"])
    ledger = json.load(open(f"{d}/rnd_ladder.json"))
    assert (ledger["matched"], ledger["prompts"], ledger["sizes"], ledger["tag"]) == (True, [512], ["50m"], "chess-rndfklbig")
    assert [(x["TAG"], x["GPUS"]) for x in world.launched] == [("chess-rndfklbig-b3-p0", "4")] and [p["tag"] for p in ledger["pods"]] == ["chess-rndfklbig-b3-p0"]


def test_rnd_matched_ladder_is_the_solo_ladder_of_the_bigger_sizes_from_their_matched_bases(d, world, capsys):
    """--matched: the 50m's, 100m's and 200m's runs of the band's ladder and small-batch cells, each the rounded-law run
    from its size's start-matched base under a _rndfkl_ name; packed as --solo packs; pods chess-rndfkl-<band>-..."""
    for size in P.RNDFKL_SIZES:  # rndfkl: only the base and the run's name change
        own = P.rnd_job(size, "b3", 16, 8e-5)
        j = P.rndfkl(own, size, "b3")
        name = f"{size}_rndfkl_B3_b16x4_n16_lr8e-05_lv"
        assert j["run"] == f"runs/chess_rlm_b3/rls/{name}" and j["inputs"] == [f"chess/bases/fklrnd20m_{size}"] == [P.rndfkl_base(size)]
        (test, c), (_, w) = j["cmds"], own["cmds"]
        assert test == own["cmds"][0] and len(c) == len(w)  # the startup test is the rounded-law job's
        assert [x for x, y in zip(c, w) if x != y] == [f"chess/bases/fklrnd20m_{size}", j["run"], f"rls-{name}"]
        assert {k: v for k, v in j.items() if k not in ("run", "inputs", "cmds")} == {k: v for k, v in own.items() if k not in ("run", "inputs", "cmds")}
    assert P.rndfkl_base("20m") == P.rnd_base("20m")
    with pytest.raises(AssertionError):
        P.rndfkl(P.rnd_job("20m", "b3", 16, 8e-5), "20m", "b3")  # the 20m is not distilled
    packed, plain = L.solo(d, ["b3"], matched=True), L.solo(d, ["b3"])
    jobs = [j for p in packed for j in p["plan"]["jobs"]]
    theirs = {j["run"]: j for p in plain for j in p["plan"]["jobs"]}
    assert [p["tag"] for p in packed] == [f"chess-rndfkl-b3-p{k}" for k in range(len(packed))] and len(jobs) == 48
    assert collections.Counter(j["gpus"] for j in jobs) == {2: 10, 1: 38} and sum(p["gpus"] for p in packed) == 58
    for p in packed:
        assert sum(j["gpus"] for j in p["plan"]["jobs"]) == p["gpus"] <= 4 and p["plan"]["data"] == ["chess_rlm_b3"]
        assert [j["run"].rsplit("/", 1)[1] for j in p["plan"]["jobs"]] == [r["run"] for r in p["rows"]]
        for j, r in zip(p["plan"]["jobs"], p["rows"]):
            assert r["size"] in P.RNDFKL_SIZES and r["run"].startswith(f"{r['size']}_rndfkl_B3_b")
            assert j == P.rndfkl(theirs[j["run"].replace("_rndfkl_", "_rnd_")], r["size"], "b3")  # the solo ladder's job, flags and GPUs
    (pod,), (rnd,) = L.small(d, ["b3"], matched=True), L.small(d, ["b3"])
    assert pod["tag"] == "chess-rndfkl-b3-s1" and (pod["gpus"], len(pod["rows"])) == (4, 12)
    for j, r, w in zip(pod["plan"]["jobs"], pod["rows"], rnd["plan"]["jobs"]):
        assert j == P.rndfkl(w, r["size"], "b3") and j["run"].rsplit("/", 1)[1] == r["run"] and "_rndfkl_B3_b1x4_n" in r["run"]
    with pytest.raises(SystemExit):
        L.main(["--state-dir", d, "--code-ref", CODE, "--bands", "b3", "--matched"])  # packs as --solo: both flags
    capsys.readouterr()
    world.s3 |= {f"{paths.S3}/{P.rnd_base(size)}/config.json" for size in P.BAND_LRS}  # the rounded-law bases alone: nothing to launch from
    L.main(["--state-dir", d, "--code-ref", CODE, "--bands", "b3", "--solo", "--matched", "--cap", "62", "--launch"])
    assert not world.launched and "waits for chess/bases/fklrnd20m_" in capsys.readouterr().out
    world.s3 |= {f"{paths.S3}/{P.rndfkl_base(size)}/config.json" for size in P.RNDFKL_SIZES}
    L.main(["--state-dir", d, "--code-ref", CODE, "--bands", "b3", "--cap", "62", "--launch"])  # the ledger knows it is matched
    ledger = json.load(open(f"{d}/rnd_ladder.json"))
    assert ledger["solo"] and ledger["matched"] and [p["tag"] for p in ledger["pods"]] == ["chess-rndfkl-b3-s1"] + [p["tag"] for p in packed]
    assert [(x["TAG"], x["GPUS"]) for x in world.launched] == [(p["tag"], str(p["gpus"])) for p in ledger["pods"]] and all(p["launched"] for p in ledger["pods"])
    assert sum(int(x["GPUS"]) for x in world.launched) == 62 and json.load(open(f"{d}/plans/chess-rndfkl-b3-p0.json")) == packed[0]["plan"]


def test_rnd_small_pods_and_an_older_ledger(d, world, capsys):
    """A band's small-batch pod: its 12 runs three to a GPU with a third-GPU memory setting, no startup tests. A ledger
    written before these pods existed gets them on the next pass, ahead of its pods not launched yet."""
    pods_ = L.small(d, ["b1", "b2"])
    assert [(p["tag"], p["gpus"], len(p["rows"])) for p in pods_] == [("chess-rnd-b1-s1", 4, 12), ("chess-rnd-b2-s1", 4, 12)]
    for p in pods_:
        assert [j["run"].rsplit("/", 1)[1] for j in p["plan"]["jobs"]] == list(P.rnd_small_plans(p["band"])) == [r["run"] for r in p["rows"]]
        assert len(S.gpu_groups(p["plan"])) == 4 and all(j["share"] == 1 / 3 and len(j["cmds"]) == 1 for j in p["plan"]["jobs"])
        assert sorted({r["B"] for r in p["rows"]}) == [4, 8, 16] and {(r["size"], r["B"]) for r in p["rows"]} == {(s, n) for s, ns in P.RND_SMALL.items() for n in ns}
        for j, r in zip(p["plan"]["jobs"], p["rows"]):
            c = j["cmds"][0]
            assert (int(c[c.index("--micro") + 1]), int(c[c.index("--decode-mem-gb") + 1])) == L.SMALL_MEM[r["size"]] and int(c[c.index("--n") + 1]) == r["B"]
    old = L.ladders(d, ["b1", "b2"])
    ledger = {"code": CODE, "bands": ["b1", "b2"], "pods": [{**{k: v for k, v in p.items() if k != "plan"}, "launched": "t" if i < 2 else None} for i, p in enumerate(old)]}
    with open(f"{d}/rnd_ladder.json", "w") as f:
        json.dump(ledger, f)
    world.s3 |= {f"{paths.S3}/{P.rnd_base(size)}/config.json" for size in P.BAND_LRS}
    L.main(["--state-dir", d, "--code-ref", CODE, "--cap", "8", "--launch"])
    new = json.load(open(f"{d}/rnd_ladder.json"))["pods"]
    assert [p["tag"] for p in new] == [p["tag"] for p in old[:2]] + ["chess-rnd-b1-s1", "chess-rnd-b2-s1"] + [p["tag"] for p in old[2:]]
    assert [x["TAG"] for x in world.launched] == ["chess-rnd-b1-s1", "chess-rnd-b2-s1"] and os.path.exists(f"{d}/plans/chess-rnd-b2-s1.json")



def test_rnd_rerun_repeats_the_named_runs_with_keep_pad(d, world, tmp_path, capsys):
    """--rerun FILE: the named ladder runs, rungs and small-batch cells again with fastrl --keep-pad under their keep-pad
    names, each alone on a GPU (the 50m's standard-budget runs on two), packed as --solo packs; the ledger records the
    names and each row the run it repeats, and a later pass adds no small-batch pod. With --matched the start-matched
    ladder's runs, from their start-matched bases."""
    names = ["50m_rnd_B2_b16x4_n16_lr5.66e-05_lv", "50m_rnd_B3_b128x4_n16_lr8e-05_lv", "50m_rnd_B3_b512x4_n16_lr8e-05_lv",
             "100m_rnd_B3_b1x4_n8_lr8e-05_lv", "20m_rnd_B3_b2x4_n16_lr8e-05_lv"]
    packed = L.rerun(d, names)
    assert [(p["tag"], p["gpus"], len(p["rows"])) for p in packed] == [("chess-rndkp-b2-p0", 2, 1), ("chess-rndkp-b3-p0", 4, 2), ("chess-rndkp-b3-p1", 2, 2)]
    assert sorted(r["of"] for p in packed for r in p["rows"]) == sorted(names)
    for p in packed:
        assert p["path"] == f"{d}/plans/{p['tag']}.json" and p["plan"]["data"] == [f"chess_rlm_{p['band']}"] and len(S.gpu_groups(p["plan"])) <= p["gpus"]
        for j, r in zip(p["plan"]["jobs"], p["rows"]):
            size, kind, band, prompts, n, lr = P.rnd_parse(r["of"])
            own = (P.rnd_small_job(size, band, n, lr) if prompts == 1 else P.rnd_job(size, band, prompts, lr))["cmds"][1]
            (c,), two = j["cmds"], r.get("gpus") == 2
            assert r["run"] == r["of"].replace("_rnd_", "_rndkp_") and j["run"] == f"runs/chess_rlm_{band}/rls/{r['run']}" == c[c.index("--out") + 1]
            assert c[len(own):] == ["--keep-pad"] + (["--gpus", "2"] if two else []) and j["gpus"] == (2 if two else 1) and j["inputs"] == [P.rnd_base(size)]
            assert [x.replace("_rndkp_", "_rnd_") for x in c[:len(own)]] == own and (band, r["B"], r["lr"]) == (p["band"], prompts * n, lr)
            assert c[c.index("--wandb-id") + 1] == f"rls-{r['run']}" + ("-r2" if (size, prompts) == ("100m", 1) else "")
            assert two == (size == "50m" and r["budget"] == P.BAND_BUDGET["50m"])
    (pod,) = L.rerun(d, ["100m_rndfkl_B3_b256x4_n16_lr8e-05_lv", "200m_rndfkl_B3_b1x4_n4_lr4e-05_lv"], matched=True)
    assert pod["tag"] == "chess-rndfklkp-b3-p0" and pod["gpus"] == 2 and sorted(r["run"] for r in pod["rows"]) == [
        "100m_rndfklkp_B3_b256x4_n16_lr8e-05_lv", "200m_rndfklkp_B3_b1x4_n4_lr4e-05_lv"]
    for j, r in zip(pod["plan"]["jobs"], pod["rows"]):
        assert j["inputs"] == [P.rndfkl_base(r["size"])] and j["cmds"][0][-1] == "--keep-pad" and "_rndfkl_" not in json.dumps(j)
    for bad, matched in ((["50m_rnd_B3_b128x4_n16_lr8e-05_lv"], True), (["50m_rndfkl_B3_b128x4_n16_lr8e-05_lv"], False)):
        with pytest.raises(AssertionError):
            L.rerun(d, bad, matched)
    path = tmp_path / "names.txt"
    path.write_text("\n".join(names) + "\n\n")
    with pytest.raises(SystemExit):
        L.main(["--state-dir", d, "--code-ref", CODE, "--rerun", str(path)])  # packs as --solo does
    args = ["--state-dir", d, "--code-ref", CODE, "--solo", "--rerun", str(path), "--cap", "8"]
    L.main(args)
    assert os.listdir(d) == [] and not world.launched and "waits for" in capsys.readouterr().out
    world.s3 |= {f"{paths.S3}/{P.rnd_base(size)}/config.json" for size in P.BAND_LRS}
    L.main(args + ["--launch"])
    ledger = json.load(open(f"{d}/rnd_ladder.json"))
    assert (ledger["rerun"], ledger["tag"], ledger["bands"], ledger["solo"]) == (names, "chess-rndkp", ["b2", "b3"], True) and "matched" not in ledger
    assert [(x["TAG"], x["GPUS"]) for x in world.launched] == [("chess-rndkp-b2-p0", "2"), ("chess-rndkp-b3-p0", "4"), ("chess-rndkp-b3-p1", "2")]
    assert json.load(open(f"{d}/plans/chess-rndkp-b3-p0.json")) == packed[1]["plan"]
    L.main(["--state-dir", d, "--code-ref", CODE, "--cap", "8", "--launch"])  # nothing more: no small-batch pod joins a rerun ledger
    assert [p["tag"] for p in json.load(open(f"{d}/rnd_ladder.json"))["pods"]] == [p["tag"] for p in packed] and len(world.launched) == 3


def test_t5_ladder_runs_one_per_gpu_and_the_longest_on_two(d):
    """The 500-token ladder of a band: its 80 runs (rl_scale_plan.t5_runs) each alone on a GPU with t5_job's own flags,
    the 10m's, 20m's and 50m's standard-budget runs on two (fastrl --gpus 2), two to a pod, the others four to a pod,
    each kind longest first; the bands take turns."""
    packed = T5.pack(d, "b2")
    jobs = [j for p in packed for j in p["plan"]["jobs"]]
    assert sorted(j["run"].rsplit("/", 1)[1] for j in jobs) == sorted(P.t5_plans("b2")) and len(jobs) == 80
    assert [p["tag"] for p in packed] == [f"chess-t5-b2-p{k}" for k in range(28)]
    for p in packed:
        assert sum(j["gpus"] for j in p["plan"]["jobs"]) == p["gpus"] <= 4 and len({j["gpus"] for j in p["plan"]["jobs"]}) == 1
        assert [j["run"].rsplit("/", 1)[1] for j in p["plan"]["jobs"]] == [r["run"] for r in p["rows"]] and p["plan"]["data"] == ["chess_rl5_b2"]
        assert p["path"] == f"{d}/plans/{p['tag']}.json"
        for j, r in zip(p["plan"]["jobs"], p["rows"]):
            (c,), own = j["cmds"], P.t5_job(r["size"], "b2", r["B"], r["lr"])["cmds"][1]
            two = r["size"] in ("10m", "20m", "50m") and r["budget"] == P.T5_BUDGET[r["size"]]
            assert j["share"] == r["share"] == 1.0 and j["gpus"] == r.get("gpus", 1) == 1 + two and c == own + ["--gpus", "2"] * two
            assert int(c[c.index("--batch") + 1]) // 4 % j["gpus"] == 0  # a rank's share of a mini-batch's prompts
            assert int(c[c.index("--batch") + 1]) // 4 * int(c[c.index("--n") + 1]) == r["B"]  # rollouts per update
    assert collections.Counter(j["gpus"] for j in jobs) == {2: 30, 1: 50} and sum(p["gpus"] for p in packed) == 110
    for kind in (2, 1):
        hs = [p["h"] for p in packed if p["plan"]["jobs"][0]["gpus"] == kind]
        assert hs == sorted(hs, reverse=True)
    both = T5.ladder(d, ["b1", "b3"])
    assert [p["tag"] for p in both] == [f"chess-t5-{b}-p{k}" for k in range(28) for b in ("b1", "b3")]


def test_t5_ladder_matched_runs_from_the_start_matched_bases(d, world, capsys):
    """--matched: the band's 60 start-matched runs (rl_scale_plan.t5m_runs: the 20m, 50m and 100m from the 10m's
    forward-KL students), packed as the 500-token ladder packs them, pods chess-t5m-<band>-p<k>; a pod waits for its
    start-matched bases; the ledger says matched and takes no other kind of pass."""
    packed = T5.pack(d, "b3", matched=True)
    jobs, rows = [j for p in packed for j in p["plan"]["jobs"]], [r for p in packed for r in p["rows"]]
    assert len(jobs) == 60 and {r["size"] for r in rows} == {"20m", "50m", "100m"} and [p["tag"] for p in packed] == [f"chess-t5m-b3-p{k}" for k in range(len(packed))]
    for j, r in zip(jobs, rows):
        own = P.t5m(P.t5_job(r["size"], "b3", r["B"], r["lr"]), r["size"], "b3")
        two = r["size"] in ("20m", "50m") and r["budget"] == P.T5_BUDGET[r["size"]]
        assert j["run"] == own["run"] and j["run"].rsplit("/", 1)[1] == r["run"] and f"{r['size']}_t5m_B3_" in r["run"]
        assert j["inputs"] == [f"chess/bases/fklt5_10m_{r['size']}"] and j["cmds"] == [own["cmds"][1] + ["--gpus", "2"] * two] and j["gpus"] == 1 + two
    plain = {(r["size"], r["B"], r["lr"]): (p["gpus"], r.get("gpus", 1)) for p in T5.pack(d, "b3") for r in p["rows"]}
    assert all(plain[(r["size"], r["B"], r["lr"])][1] == r.get("gpus", 1) for r in rows)  # a run's GPUs are the 500-token ladder's
    assert collections.Counter(j["gpus"] for j in jobs) == {2: 20, 1: 40} and sum(p["gpus"] for p in packed) == 80
    args = ["--state-dir", d, "--code-ref", CODE, "--bands", "b3", "--matched", "--cap", "8", "--launch"]
    world.s3 |= {f"{paths.S3}/data/chess_rl5_b3/meta.json", f"{paths.S3}/chess/bases/fklt5_10m_20m/config.json"} | {
        f"{paths.S3}/{P.t5_base(size)}/config.json" for size in P.T5_LRS}  # the 500-token bases are no start-matched run's
    T5.main(args)
    ledger = json.load(open(f"{d}/t5_ladder.json"))
    assert ledger["matched"] is True and ledger["bands"] == ["b3"] and [p["tag"] for p in ledger["pods"]] == [p["tag"] for p in packed]
    launched = [p for p in ledger["pods"] if p["launched"]]
    assert [x["TAG"] for x in world.launched] == [p["tag"] for p in launched] and sum(p["gpus"] for p in launched) == 8
    assert all({r["size"] for r in p["rows"]} == {"20m"} for p in launched) and "waits for chess/bases/fklt5_10m_50m" in capsys.readouterr().out
    assert json.load(open(launched[0]["path"])) == next(p["plan"] for p in packed if p["tag"] == launched[0]["tag"])
    with pytest.raises(SystemExit, match="is a start-matched ladder's ledger"):
        T5.main(["--state-dir", d, "--code-ref", CODE, "--bands", "b3", "--launch"])
    with pytest.raises(SystemExit, match="is the t5m ladder's ledger, not t5w's"):
        T5.main(["--state-dir", d, "--code-ref", CODE, "--bands", "b3", "--matched", "--word", "t5w", "--launch"])


def test_t5_ladder_word_t5k(d, world):
    """--word t5k (without --matched): the data-constrained ladder: every run of the 500-token ladder as
    <size>_t5k_<BAND>_... on chess_rl5k_<band>, pods chess-t5k-<band>-p<k>, the ledger records the word; a pod waits for
    its band's 1,024-puzzle data; --matched with it and the other ledgers are refused."""
    world.s3 |= {f"{paths.S3}/chess/bases/cot320k4x2_{s}@10000/config.json" for s in P.T5_LRS} | {f"{paths.S3}/data/chess_rl5k_b1/meta.json"}
    with pytest.raises(SystemExit):
        T5.main(["--state-dir", d, "--code-ref", CODE, "--matched", "--word", "t5k"])
    T5.main(["--state-dir", d, "--code-ref", CODE, "--bands", "b1", "b2", "--word", "t5k", "--cap", "8", "--launch"])
    ledger = json.load(open(f"{d}/t5_ladder.json"))
    rows = [r for p in ledger["pods"] for r in p["rows"]]
    assert ledger["word"] == "t5k" and "matched" not in ledger and len(rows) == 160 and all("_t5k_B" in r["run"] for r in rows)
    assert [x["TAG"] for x in world.launched] == ["chess-t5k-b1-p0", "chess-t5k-b1-p1"]  # b2's data is not there yet
    plan = json.load(open(f"{d}/plans/chess-t5k-b1-p0.json"))
    assert plan["data"] == ["chess_rl5k_b1"] and all(j["run"].startswith("runs/chess_rl5k_b1/rls/") for j in plan["jobs"])
    assert max(p["gpus"] for p in ledger["pods"]) == 4
    two = T5.ladder(d, ["b1"], word="t5k", pod_gpus=2)  # --pod-gpus 2: a two-GPU run alone, the others two to a pod
    assert max(p["gpus"] for p in two) == 2 and sum(len(p["rows"]) for p in two) == 80 and {len(p["rows"]) for p in two} == {1, 2}
    with pytest.raises(SystemExit, match="is the data-constrained ladder's ledger"):
        T5.main(["--state-dir", d, "--code-ref", CODE, "--bands", "b1", "b2", "--launch"])


def test_t5_ladder_matched_word_t5w(d, world):
    """--matched --word t5w: the weight-decay 0.1 students' ladder: runs <size>_t5w_<BAND>_... from
    chess/bases/fklt5wd_10m_<size>, pods chess-t5w-<band>-p<k>, the ledger records the word."""
    world.s3 |= {f"{paths.S3}/data/chess_rl5_{b}/meta.json" for b in ("b2", "b3")} | {f"{paths.S3}/chess/bases/fklt5wd_10m_{s}/config.json" for s in P.T5M_SIZES}
    T5.main(["--state-dir", d, "--code-ref", CODE, "--bands", "b2", "b3", "--matched", "--word", "t5w", "--cap", "8", "--launch"])
    ledger = json.load(open(f"{d}/t5_ladder.json"))
    rows = [r for p in ledger["pods"] for r in p["rows"]]
    assert (ledger["matched"], ledger["word"], len(rows)) == (True, "t5w", 120) and all("_t5w_B" in r["run"] for r in rows)
    assert [p["tag"] for p in ledger["pods"]][:2] == ["chess-t5w-b2-p0", "chess-t5w-b3-p0"] and [x["TAG"] for x in world.launched] == ["chess-t5w-b2-p0", "chess-t5w-b3-p0"]
    plan = json.load(open(ledger["pods"][0]["path"]))
    assert all(j["inputs"] == [f"chess/bases/fklt5wd_10m_{j['run'].rsplit('/', 1)[1].split('_')[0]}"] for j in plan["jobs"])


def test_t5_ladder_passes_keep_to_the_cap_and_wait_for_bases_and_data(d, world, tmp_path, capsys):
    args = ["--state-dir", d, "--code-ref", CODE, "--bands", "b1", "b2"]
    T5.main(args)  # a dry pass prints the pods and writes nothing
    assert os.listdir(d) == [] and not world.launched and "waits for chess/bases/cot320k4x2_" in capsys.readouterr().out
    world.s3 |= {f"{paths.S3}/{P.t5_base(size)}/config.json" for size in P.T5_LRS} | {f"{paths.S3}/data/chess_rl5_b1/meta.json"}
    world.sessions.add("rl-chess-tpp5-sft-x")  # 2 GPUs of another ledger are in use
    also = tmp_path / "also.jsonl"
    also.write_text('{"tag": "chess-tpp5-sft-x", "gpus": 2}\n{"tag": "chess-tpp5-sft-y", "gpus": 2}\n')
    args += ["--also", str(also), "--cap", "14", "--launch"]
    T5.main(args)
    ledger = json.load(open(f"{d}/t5_ladder.json"))
    assert ledger["code"] == CODE and [p["tag"] for p in ledger["pods"]] == [p["tag"] for p in T5.ladder(d, ["b1", "b2"])]
    b1 = [p["tag"] for p in ledger["pods"] if p["band"] == "b1"]
    assert [x["TAG"] for x in world.launched] == b1[:3] == [p["tag"] for p in ledger["pods"] if p["launched"]]  # 2 + 12 = the cap; b2 has no data yet
    assert all((x["ALLOW_BORROWING"], x["CODE_REF"], x["DEADLINE_HOURS"], x["GPUS"]) == ("true", CODE, "120", "4") for x in world.launched)
    assert "chess-t5-b2-p0: 4 GPUs, 2 runs" in capsys.readouterr().out
    for p in T5.ladder(d, ["b1", "b2"]):
        assert json.load(open(p["path"])) == p["plan"]
    T5.main(args)  # the cap is full: nothing more
    assert len(world.launched) == 3
    world.sessions.discard(f"rl-{b1[0]}")  # a pod finishes and b2's data lands: the next pod in ledger order is b2's first
    world.s3.add(f"{paths.S3}/data/chess_rl5_b2/meta.json")
    T5.main(args)
    assert [x["TAG"] for x in world.launched[3:]] == ["chess-t5-b2-p0"]
    world.fail.add("chess-t5-b2-p1")  # the launcher refuses a pod: the pass says so and the next one tries it again
    world.sessions.discard(f"rl-{b1[1]}")
    with pytest.raises(SystemExit, match="not submitted: chess-t5-b2-p1"):
        T5.main(args)
    after = {p["tag"]: p["launched"] for p in json.load(open(f"{d}/t5_ladder.json"))["pods"]}
    assert not after["chess-t5-b2-p1"] and after["chess-t5-b2-p2"] and not after[b1[3]]  # the next pod in ledger order takes the 4 GPUs
    assert [x["TAG"] for x in world.launched[4:]] == ["chess-t5-b2-p1", "chess-t5-b2-p2"]
    with pytest.raises(SystemExit, match="was launched at code"):
        T5.main(["--state-dir", d, "--code-ref", "ffff0000", "--launch"])



# ---- t5_double: the largest batches continued to twice their rollouts ----

def first_launch(tmp_path, world, bands, matched=False):
    """A fully launched t5_ladder.py ledger in its own state dir; returns its path."""
    src = tmp_path / "ladder"
    src.mkdir()
    base = (lambda size: P.t5m_base(size, "t5w")) if matched else P.t5_base
    world.s3 |= {f"{paths.S3}/{base(size)}/config.json" for size in P.T5_LRS} | {f"{paths.S3}/data/chess_rl5_{b}/meta.json" for b in bands}
    T5.main(["--state-dir", str(src), "--code-ref", CODE, "--bands", *bands, "--cap", "1000", "--launch",
             *(["--matched", "--word", "t5w"] if matched else [])])
    world.sessions.clear()  # the ladder's pods are over
    world.launched.clear()
    return str(src / "t5_ladder.json")


def test_doubled_changes_only_the_steps_and_the_validations():
    """A continued run is its first launch's job with --steps doubled and validations at 5/4, 6/4 and 7/4 of the old
    budget added: the old budget and the new end are --val-rollouts', which stays."""
    for size, b in (("10m", 16384), ("20m", 2048), ("50m", 1024), ("100m", 512)):
        j = P.t5_job(size, "b3", b, P.T5_LRS[size][0])
        job, budget = {**j, "cmds": [j["cmds"][1] + ["--gpus", "2"] * (size != "100m")]}, P.T5_BUDGET[size]
        (old,), new = job["cmds"], X2.doubled(job, budget)
        (c,) = new["cmds"]
        at = lambda cmd: [int(x) for x in cmd[cmd.index("--val-at") + 1:cmd.index("--val-n")]]
        assert {k: v for k, v in new.items() if k != "cmds"} == {k: v for k, v in job.items() if k != "cmds"}
        assert int(c[c.index("--steps") + 1]) == 2 * int(old[old.index("--steps") + 1]) == 2 * budget // (4 * b)
        assert at(c) == at(old) + [budget * 5 // 4, budget * 6 // 4, budget * 7 // 4] and at(c) == sorted(at(c))
        assert all(x % (4 * b) == 0 for x in at(c)) and c[c.index("--val-rollouts") + 1] == str(budget)
        rest = lambda cmd: [x for i, x in enumerate(cmd) if i != cmd.index("--steps") + 1 and not cmd.index("--val-at") < i < cmd.index("--val-n")]
        assert rest(c) == rest(old)  # the run dir, the rate, the batch, the seed, the W&B id: as they were
    with pytest.raises(AssertionError):
        X2.doubled(job, budget // 2)  # not the budget the run was launched to
    with pytest.raises(AssertionError):
        X2.doubled({**job, "cmds": [old + ["--lr-decay", "0.1"]]}, budget)  # a decayed run's --steps is checked on a resume


def test_double_packs_the_three_largest_batches(d, world, tmp_path):
    """Of a band's 80 runs the 24 at each size's three largest batch sizes, both rates: the two-GPU runs two to a pod (a
    batch size's rates together), the 100m's six on a 4-GPU and a 2-GPU pod; pods chess-t5x2-<band>-p<k>."""
    ladder = json.load(open(first_launch(tmp_path, world, ["b1", "b3"])))
    packed = X2.pack(d, ladder, "b3")
    rows = [r for p in packed for r in p["rows"]]
    want = {(size, P.T5_TOP[size] >> k, lr) for size, lrs in P.T5_LRS.items() for lr in lrs for k in range(3)}
    assert {(r["size"], r["B"], r["lr"]) for r in rows} == want and len(rows) == 24
    assert all(r["budget"] == 2 * P.T5_BUDGET[r["size"]] and "_t5_B3_" in r["run"] for r in rows)
    assert [p["tag"] for p in packed] == [f"chess-t5x2-b3-p{k}" for k in range(11)] and [p["gpus"] for p in packed] == [4] * 10 + [2]
    for p in packed:
        assert [j["run"].rsplit("/", 1)[1] for j in p["plan"]["jobs"]] == [r["run"] for r in p["rows"]] and p["plan"]["data"] == ["chess_rl5_b3"]
        assert sum(j["gpus"] for j in p["plan"]["jobs"]) == p["gpus"] and p["path"] == f"{d}/plans/{p['tag']}.json"
        if p["rows"][0]["size"] != "100m":
            assert len(p["rows"]) == 2 and len({(r["size"], r["B"]) for r in p["rows"]}) == 1 and all(j["gpus"] == 2 for j in p["plan"]["jobs"])
        else:
            assert all(j["gpus"] == 1 and r["size"] == "100m" for j, r in zip(p["plan"]["jobs"], p["rows"]))
        for j, r in zip(p["plan"]["jobs"], p["rows"]):
            first = next(x for q in ladder["pods"] for x in json.load(open(q["path"]))["jobs"] if x["run"] == j["run"])
            assert j == X2.doubled(first, r["budget"] // 2)
    both = X2.packs(d, ladder)
    assert [p["tag"] for p in both] == [f"chess-t5x2-{b}-p{k}" for k in range(11) for b in ("b1", "b3")]
    hs = [p["h"] for p in packed if p["rows"][0].get("gpus") == 2]
    assert hs == sorted(hs, reverse=True)


def test_double_passes_reopen_the_runs_and_keep_to_the_cap(d, world, tmp_path, capsys):
    """A pass moves a pod's runs' COMPLETE.json aside (S3 with the profile that may delete, and the cache) and launches
    it at the ladder's code ref, within the cap; a pod with an unfinished run or a failed move waits; a dry pass does nothing."""
    src = first_launch(tmp_path, world, ["b2", "b3"], matched=True)
    ladder, cache = json.load(open(src)), tmp_path / "cache"
    args = ["--state-dir", d, "--ladder", src, "--cache", str(cache), "--cap", "10"]
    marker = lambda p, r, name="COMPLETE.json": f"{paths.S3}/runs/chess_rl5_{p['band']}/rls/{r['run']}/{name}"
    packed = X2.packs(d, ladder)
    assert len(packed) == 16 and sum(len(p["rows"]) for p in packed) == 36 and packed[0]["tag"] == "chess-t5wx2-b2-p0"
    for p in packed[2:]:
        world.s3 |= {marker(p, r) for r in p["rows"]}
    world.s3.add(marker(packed[0], packed[0]["rows"][0]))  # the first pod's second run did not finish
    local = cache / f"chess_rl5_{packed[2]['band']}" / "rls" / packed[2]["rows"][0]["run"]
    local.mkdir(parents=True)
    (local / "COMPLETE.json").write_text("{}")
    X2.main(args)  # dry
    assert os.listdir(d) == [] and not world.launched and not world.moved and "would launch" in capsys.readouterr().out
    world.sessions.add("rl-other")
    also = tmp_path / "also.jsonl"
    also.write_text('{"tag": "other", "gpus": 2}\n')
    args += ["--also", str(also), "--launch"]
    X2.main(args)
    ledger = json.load(open(f"{d}/t5_ladder.json"))
    assert (ledger["code"], ledger["double"], ledger["source"], ledger["matched"], ledger["word"], ledger["bands"]) == (CODE, True, src, True, "t5w", ["b2", "b3"])
    assert [p["tag"] for p in ledger["pods"]] == [p["tag"] for p in packed] and json.load(open(packed[2]["path"])) == packed[2]["plan"]
    # 2 GPUs of another ledger + two 4-GPU pods = the cap; the first two pods' runs have no marker, so the next two go
    assert [x["TAG"] for x in world.launched] == [p["tag"] for p in packed[2:4]] == [p["tag"] for p in ledger["pods"] if p["launched"]]
    assert all((x["ALLOW_BORROWING"], x["CODE_REF"], x["DEADLINE_HOURS"], x["GPUS"]) == ("true", CODE, "120", "4") for x in world.launched)
    moved = [(marker(p, r), marker(p, r, f"COMPLETE_{r['budget'] // 2}.json"), "ml-worker") for p in packed[2:4] for r in p["rows"]]
    assert world.moved == moved  # the first pod, with an unfinished run, moved nothing
    assert not (local / "COMPLETE.json").exists() and "waits for its runs' completion markers" in capsys.readouterr().out
    X2.main(args)  # the cap is full
    assert len(world.launched) == 2
    world.sessions.discard(f"rl-{packed[2]['tag']}")
    world.s3 |= {marker(packed[0], packed[0]["rows"][0], f"COMPLETE_{2 ** 23}.json"), marker(packed[0], packed[0]["rows"][1])}
    world.s3.discard(marker(packed[0], packed[0]["rows"][0]))
    world.mv_rc = 1  # the first run was moved aside by an earlier pass; the second run's move fails: the pod waits
    n = len(world.moved)
    X2.main(args)
    assert len(world.launched) == 2 and world.moved[n][0] == marker(packed[0], packed[0]["rows"][1])
    assert marker(packed[0], packed[0]["rows"][0]) not in [m[0] for m in world.moved]  # a run moved before is not moved again
    world.mv_rc = 0
    X2.main(args)
    assert [x["TAG"] for x in world.launched[2:]] == [packed[0]["tag"]]  # 2 + 4 + 4: the cap again
    world.fail.add(packed[4]["tag"])
    world.sessions.clear()
    with pytest.raises(SystemExit, match=f"not submitted: {packed[4]['tag']}"):
        X2.main(args)
    after = {p["tag"]: p["launched"] for p in json.load(open(f"{d}/t5_ladder.json"))["pods"]}
    assert not after[packed[4]["tag"]] and not after[packed[1]["tag"]] and after[packed[5]["tag"]] and after[packed[6]["tag"]]
    done = len(world.launched)
    world.sessions.clear()
    world.fail.clear()
    X2.main(args)
    again = [x["TAG"] for x in world.launched[done:]]
    assert packed[4]["tag"] in again and not {p["tag"] for p in packed[:4]} & set(again)  # a pod is launched once


def test_double_refuses_the_wrong_ledgers(d, world, tmp_path):
    src = first_launch(tmp_path, world, ["b1"])
    with pytest.raises(SystemExit):
        X2.main(["--state-dir", os.path.dirname(src), "--ladder", src, "--cache", str(tmp_path)])  # the ladder's own state dir
    ladder = json.load(open(src))
    ladder["pods"][0]["launched"] = None
    other = tmp_path / "other.json"
    other.write_text(json.dumps(ladder))
    with pytest.raises(SystemExit):
        X2.main(["--state-dir", d, "--ladder", str(other), "--cache", str(tmp_path)])  # not fully launched
    for p in X2.packs(d, json.load(open(src))):
        world.s3 |= {f"{paths.S3}/runs/chess_rl5_b1/rls/{r['run']}/COMPLETE.json" for r in p["rows"]}
    X2.main(["--state-dir", d, "--ladder", src, "--cache", str(tmp_path), "--launch"])
    with pytest.raises(SystemExit):
        X2.main(["--state-dir", d, "--ladder", f"{d}/t5_ladder.json", "--cache", str(tmp_path)])  # a doubling ledger, and this state dir's
    again = tmp_path / "again"
    again.mkdir()
    (again / "t5_ladder.json").write_text(open(src).read())
    with pytest.raises(SystemExit, match="continues"):
        X2.main(["--state-dir", d, "--ladder", str(again / "t5_ladder.json"), "--cache", str(tmp_path)])


# ---- t5_seeds: more seeds of the smaller-rate runs ----

def test_seeds_pack_the_smaller_rate_runs_to_seed_0s_budgets(d, world, tmp_path):
    """Of a band's 80 runs the 40 at each size's smaller rate, again at the seed under <run>_s<S>_lv: the three largest
    batch sizes with t5_double's flags (twice the budget in one run), the others as first launched; the two-GPU runs
    alone, the one-GPU runs two to a pod; pods chess-t5sd<S>-<band>-p<k>."""
    ladder = json.load(open(first_launch(tmp_path, world, ["b1", "b3"])))
    packed = SD.pack(d, ladder, "b3", 2)
    rows = [r for p in packed for r in p["rows"]]
    assert {(r["size"], r["B"], r["lr"]) for r in rows} == {(size, b, min(lrs)) for size, lrs in P.T5_LRS.items() for b in P.t5_batches(size)}
    assert len(rows) == 40 and all(r["seed"] == 2 and r["run"].endswith("_s2_lv") and "_t5_B3_" in r["run"] for r in rows)
    assert [p["tag"] for p in packed] == [f"chess-t5sd2-b3-p{k}" for k in range(len(packed))] and {p["gpus"] for p in packed} <= {1, 2}
    firsts = {x["run"]: x for q in ladder["pods"] for x in json.load(open(q["path"]))["jobs"]}
    for p in packed:
        assert sum(j["gpus"] for j in p["plan"]["jobs"]) == p["gpus"] and p["plan"]["data"] == ["chess_rl5_b3"]
        for j, r in zip(p["plan"]["jobs"], p["rows"]):
            top = r["B"] >= P.T5_TOP[r["size"]] >> 2
            assert r["budget"] == (2 if top else 1) * P.t5_budget(r["size"], r["B"])
            old = firsts[j["run"].replace("_s2_lv", "_lv")]
            want = X2.doubled(old, r["budget"] // 2) if top else old
            (c,), (w,) = j["cmds"], want["cmds"]
            assert j["run"] == old["run"][:-3] + "_s2_lv" and j["inputs"] == old["inputs"] and j["gpus"] == old["gpus"]
            assert c[c.index("--seed") + 1] == "2" and c[c.index("--out") + 1] == j["run"] and c[c.index("--wandb-id") + 1].endswith("_s2_lv")
            fixed = lambda cmd: [x for i, x in enumerate(cmd) if i not in (cmd.index("--seed") + 1, cmd.index("--out") + 1, cmd.index("--wandb-id") + 1)]
            assert fixed(c) == fixed(w)  # the base, data, batch, rate, steps and validations: seed 0's
            per = int(c[c.index("--batch") + 1]) * int(c[c.index("--n") + 1])
            assert int(c[c.index("--steps") + 1]) * per == r["budget"]
    both = SD.packs(d, ladder, [1, 2])
    assert [p["tag"] for p in both[:4]] == ["chess-t5sd1-b1-p0", "chess-t5sd2-b1-p0", "chess-t5sd1-b3-p0", "chess-t5sd2-b3-p0"]
    assert len({r["run"] for p in both for r in p["rows"]}) == 160 and len({p["tag"] for p in both}) == len(both)


def test_seeds_passes_keep_to_the_cap_and_launch_once(d, world, tmp_path, capsys):
    src = first_launch(tmp_path, world, ["b2", "b3"], matched=True)
    args = ["--state-dir", d, "--ladder", src, "--seeds", "1", "2", "--cap", "6"]
    SD.main(args)  # dry
    assert os.listdir(d) == [] and not world.launched and "would launch" in capsys.readouterr().out
    SD.main(args + ["--launch"])
    ledger = json.load(open(f"{d}/t5_ladder.json"))
    assert (ledger["code"], ledger["seeds"], ledger["source"], ledger["word"]) == (CODE, [1, 2], src, "t5w")
    assert sum(len(p["rows"]) for p in ledger["pods"]) == 120 and ledger["pods"][0]["tag"] == "chess-t5wsd1-b2-p0"
    assert [x["TAG"] for x in world.launched] == [p["tag"] for p in ledger["pods"][:3]] and all(p["launched"] for p in ledger["pods"][:3])
    assert all((x["ALLOW_BORROWING"], x["CODE_REF"], x["DEADLINE_HOURS"], x["GPUS"]) == ("true", CODE, "120", "2") for x in world.launched)
    SD.main(args + ["--launch"])  # the cap is full
    assert len(world.launched) == 3
    world.sessions.clear()
    SD.main(args + ["--launch"])
    assert [x["TAG"] for x in world.launched[3:]] == [p["tag"] for p in ledger["pods"][3:6]]  # a pod is launched once
    with pytest.raises(SystemExit):
        SD.main(["--state-dir", d, "--ladder", src, "--seeds", "3"])  # another seed set on this state dir
    with pytest.raises(SystemExit):
        SD.main(["--state-dir", d, "--ladder", src, "--seeds", "0", "1"])
    with pytest.raises(SystemExit):
        SD.main(["--state-dir", os.path.dirname(src), "--ladder", src, "--seeds", "1"])


# ---- a2_ladder: the approach-2 ladders ----


def test_a2_ladder_runs_and_pods(d):
    """One level, band and seed: 22 runs (the 10m, 20m and 50m from the level's fine-tuned bases, the 20m and 50m again
    from its start-matched ones) at the size's smaller rate, the two largest batch sizes to the size's budget on two
    GPUs, the smaller ones to a quarter on one; each is the 500-token ladder's command but for its base, name, seed
    and budget; two-GPU pods, the longest first."""
    from drivers import a2_ladder as A
    assert len(A.cells()) == 22 and A.base(3, "20m") == "chess/bases/a2l3_20m@5000" and A.base(4, "50m", True) == "chess/bases/a2l4m_50m"
    packed = A.pack(d, 3, "b2", 1)
    jobs, rows = [j for p in packed for j in p["plan"]["jobs"]], [r for p in packed for r in p["rows"]]
    assert len(jobs) == 22 and len({j["run"] for j in jobs}) == 22 and [p["tag"] for p in packed] == [f"chess-a2l3-b2-s1-p{k}" for k in range(16)]
    assert collections.Counter((r["size"], r["matched"]) for r in rows) == {("10m", False): 4, ("20m", False): 4, ("50m", False): 5, ("20m", True): 4, ("50m", True): 5}
    for p in packed:
        assert p["gpus"] == 2 == sum(j["gpus"] for j in p["plan"]["jobs"]) and p["plan"]["data"] == ["chess_rl5_b2"] and p["path"] == f"{d}/plans/{p['tag']}.json"
    for j, r in zip(jobs, rows):
        (c,), size, full = j["cmds"], r["size"], r["B"] in A.FULL[r["size"]]
        own = P.t5_job(size, "b2", r["B"], min(P.T5_LRS[size]))["cmds"][1]
        word = f"a2l3{'m' * r['matched']}"
        assert r["run"] == f"{size}_{word}_B2_b{r['B'] // 16}x4_n16_lr{r['lr']:g}_s1_lv" and j["run"] == f"runs/chess_rl5_b2/rls/{r['run']}"
        assert j["inputs"] == [A.base(3, size, r["matched"])] and j["gpus"] == r.get("gpus", 1) == 1 + full and r["lr"] == min(P.T5_LRS[size])
        assert r["budget"] == P.T5_BUDGET[size] // (1 if full else 4) and int(c[c.index("--val-rollouts") + 1]) == r["budget"]
        assert int(c[c.index("--steps") + 1]) * 4 * r["B"] == r["budget"] and c[c.index("--seed") + 1] == "1" and c[c.index("--reward") + 1] == "strict"
        at = [int(x) for x in c[c.index("--val-at") + 1:c.index("--val-n")]]
        for over in A.BUDGETS:  # every compute budget of the comparison the run reaches is a kept validation
            assert r["budget"] // over in at + [r["budget"]] or P.T5_BUDGET[size] // over > r["budget"]
        same = lambda cmd: [x for i, x in enumerate(cmd) if not any(cmd[k] in ("--base", "--out", "--seed", "--steps", "--val-rollouts", "--wandb-id") for k in (i - 1,))
                            and not (cmd.index("--val-at") < i < cmd.index("--val-n")) and x not in ("--gpus", "2")]
        assert same(c) == same(own)  # the same flags as the 500-token run
    assert A.name("10m", 2, False, "b1", 4096) == "10m_a2l2_B1_b256x4_n16_lr8e-05_lv"  # seed 0 unnamed
    pods_ = A.ladder(d, [2, 3], ["b1", "b2"], [0, 1])
    assert [(p["level"], p["band"]) for p in pods_] == [(lv, b) for lv in (2, 3) for b in ("b1", "b2") for _ in range(32)]  # a level and band at a time
    assert all([p["h"] for p in pods_[i:i + 32]] == sorted((p["h"] for p in pods_[i:i + 32]), reverse=True) for i in range(0, 128, 32))


def test_a2_ladder_passes(d, world, capsys):
    """Without --launch nothing is written; with it the ledger and plans, and pods within the cap (counting --also)
    whose bases are on S3, longest first; a later pass launches no pod twice."""
    from drivers import a2_ladder as A
    args = ["--state-dir", d, "--code-ref", CODE, "--levels", "2", "--bands", "b1", "--seeds", "0", "1"]
    world.s3 |= {f"{paths.S3}/data/chess_rl5_b1/meta.json"} | {f"{paths.S3}/{A.base(2, s)}/config.json" for s in A.SIZES}
    A.main(args + ["--cap", "64"])
    out = capsys.readouterr().out
    assert os.listdir(d) == [] and not world.launched and "44 runs in 32 pods, 0 launched; 0 of 64 GPUs in use" in out
    assert out.count("would launch") == 14 and out.count("waits for chess/bases/a2l2m_") == 18  # a one-GPU pair can mix bases
    A.main(args + ["--cap", "8", "--launch"])
    ledger = json.load(open(f"{d}/a2_ladder.json"))
    launched = [p for p in ledger["pods"] if p["launched"]]
    assert [x["TAG"] for x in world.launched] == [p["tag"] for p in launched] and len(launched) == 4
    assert all(x["GPUS"] == "2" and x["ALLOW_BORROWING"] == "true" and x["CODE_REF"] == CODE for x in world.launched)
    assert not any(r["matched"] for p in launched for r in p["rows"])
    assert [json.loads(x) for x in open(f"{d}/a2_ladder_pods.jsonl")] == [{"tag": p["tag"], "gpus": 2} for p in launched]
    assert json.load(open(launched[0]["path"]))["jobs"][0]["run"].endswith(launched[0]["rows"][0]["run"])
    world.s3 |= {f"{paths.S3}/{A.base(2, s, True)}/config.json" for s in A.MATCHED}
    other = f"{d}/other.jsonl"
    open(other, "w").write(json.dumps({"tag": launched[0]["tag"], "gpus": 2}) + "\n")  # a live pod of another ledger
    A.main(args + ["--cap", "14", "--also", other, "--launch"])
    tags = [x["TAG"] for x in world.launched]
    assert len(tags) == 6 == len(set(tags))  # 8 + 2 (--also) in use: room for two more pods
    with pytest.raises(SystemExit, match="was launched at code"):
        A.main(["--state-dir", d, "--code-ref", "ffff0000", "--launch"])
