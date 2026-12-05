"""plan.py's rl stage, run as the script on conftest's fake `aws` (no real S3): the runs --levels and --positions pick."""

import json
import os
import runpy
import shutil
import sys

import fastrl
import plan

PLAN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plan.py")


def rl_plan(tmp_path, monkeypatch, *flags):
    """The jobs of `plan.py rl` for sudoku9, size 2XS, seed 0, with these flags."""
    out = str(tmp_path / "plan.json")
    monkeypatch.setattr(sys, "argv", ["plan.py", "rl", "--configs", "sudoku9", "--sizes", "2XS", "--seeds", "0", *flags, "--out", out])
    runpy.run_path(PLAN, run_name="__main__")
    with open(out) as f:
        return json.load(f)["jobs"]


def test_rl_levels_and_positions(fake_s3, tmp_path, monkeypatch, capsys):
    """One fastrl job per level x prompts per step: --levels of the SFT run's tuned bases (default p1 p3 p10; one the
    tuning did not reach is left out), --positions of the size's rl.batches (default all four; 2XS: 64, 256, 1024,
    4096). A run whose COMPLETE.json is on S3 is left out; the heaviest jobs (GPUs x share) come first."""
    runs = tmp_path / "fake_s3" / plan.S3[len("s3://"):] / "runs" / "sudoku9"
    for path, text in (("sft/2XS_s0/tune.json", json.dumps({"p1": {"reachable": True}, "p3": {"reachable": False},
                                                             "p10": {"reachable": True}})),
                       ("rl/2XS_p10_s0_b4096/COMPLETE.json", "{}")):
        os.makedirs(os.path.dirname(runs / path))
        (runs / path).write_text(text)
    assert shutil.which("aws").startswith(str(tmp_path))  # plan.py lists and reads S3 through the fake only
    jobs = rl_plan(tmp_path, monkeypatch, "--levels", "p3", "p10", "--positions", "1", "3", "--steps", "50")
    assert "skip sudoku9 2XS s0 p3" in capsys.readouterr().out
    assert [j["run"] for j in jobs] == ["runs/sudoku9/rl/2XS_p10_s0_b256"]  # p3 not reached, p10 at 4096 done
    jobs = rl_plan(tmp_path, monkeypatch, "--levels", "p1", "--positions", "3", "0", "--steps", "50")
    assert [(j["run"], j["gpus"], j["share"]) for j in jobs] == [("runs/sudoku9/rl/2XS_p1_s0_b4096", 2, 1.0),
                                                                 ("runs/sudoku9/rl/2XS_p1_s0_b64", 1, 0.15)]
    assert jobs[0]["done"] == "COMPLETE.json" and jobs[0]["inputs"] == ["runs/sudoku9/sft/2XS_s0/tune/p1"]
    script, *args = jobs[0]["cmds"][0]
    a = fastrl.parser().parse_args(args)
    assert script == "fastrl.py" and (a.base, a.data, a.out) == (jobs[0]["inputs"][0], "data/sudoku9", jobs[0]["run"])
    assert (a.batch, a.gpus, a.steps, a.minibatches, a.lr, a.patience) == (4096, 2, 50, 1, None, None)
    jobs = rl_plan(tmp_path, monkeypatch)  # the defaults: p1 and p10 (p3 not reached) x four batch sizes, less the done run
    assert sorted(j["run"].rsplit("/", 1)[1] for j in jobs) == sorted(
        [f"2XS_p1_s0_b{b}" for b in (64, 256, 1024, 4096)] + [f"2XS_p10_s0_b{b}" for b in (64, 256, 1024)])
