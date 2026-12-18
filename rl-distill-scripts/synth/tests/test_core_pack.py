"""pack.py's done-marker check, job restore and --gpu-ids against conftest's fake `aws` (no real S3)."""

import argparse
import json
import os
import subprocess
import sys

import pytest

import pack

HERE = os.path.dirname(os.path.abspath(__file__))


def put(uri, text=""):
    subprocess.run(["aws", "s3", "cp", "--only-show-errors", "-", uri], input=text, text=True, check=True)


def test_s3_exists_is_the_exact_key(fake_s3):
    """`aws s3 ls <uri>` also lists keys that only start with the name, and prefixes under it: a job is done only if its
    marker itself is there."""
    for key in ("runs/a/DONE.json", "runs/a/DONE_old", "runs/b/DONE", "runs/b/DONE.json", "runs/c/DONE/x", "runs/d/COMPLETE_2M.json",
                "runs/e/COMPLETE.json", "runs/f/a b"):
        put(f"{fake_s3}/{key}")
    listed = subprocess.run(["aws", "s3", "ls", f"{fake_s3}/runs/a/DONE"], capture_output=True, text=True)
    assert listed.returncode == 0 and [line.split()[-1] for line in listed.stdout.splitlines()] == ["DONE.json", "DONE_old"]
    assert not pack.s3_exists(f"{fake_s3}/runs/a/DONE")  # DONE.json and DONE_old only
    assert pack.s3_exists(f"{fake_s3}/runs/b/DONE") and pack.s3_exists(f"{fake_s3}/runs/b/DONE.json")
    assert not pack.s3_exists(f"{fake_s3}/runs/c/DONE")  # a prefix (PRE DONE/), not an object
    assert not pack.s3_exists(f"{fake_s3}/runs/d/COMPLETE.json") and pack.s3_exists(f"{fake_s3}/runs/e/COMPLETE.json")
    assert not pack.s3_exists(f"{fake_s3}/runs/none/DONE")  # nothing listed: exit 1, no error
    assert pack.s3_exists(f"{fake_s3}/runs/f/a b") and not pack.s3_exists(f"{fake_s3}/runs/f/a")


@pytest.mark.parametrize("output,found", [
    ("2026-11-19 17:23:40          0 DONE\n", True),
    ("2026-11-19 17:23:40         57 DONE.json\n2026-11-19 17:23:41          0 DONE_old\n", False),
    ("                           PRE DONE/\n", False),
    ("                           PRE DONE/\n2026-11-19 17:23:40          0 DONE\n2026-11-19 17:23:40         57 DONE.json\n", True),
    ("", False)])
def test_s3_exists_reads_the_listing(tmp_path, monkeypatch, output, found):
    """The CLI's listing lines (date, time, size, name; "PRE name/" for a prefix), as aws-cli 2 prints them."""
    (tmp_path / "aws").write_text(f"#!/bin/sh\nprintf '%s' '{output}'\n")
    (tmp_path / "aws").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    assert pack.s3_exists("s3://FAKE_S3/synth/runs/x/DONE") == found


@pytest.mark.parametrize("output,code,found", [("", 1, False), ("2026-11-19 17:23:40          0 DONE\n", 0, True)])
def test_s3_exists_goes_by_the_exit_code(tmp_path, monkeypatch, output, code, found):
    """Text on stderr (a warning of the CLI's Python) is not an error: exit 1 still means nothing is listed, at once and
    without a retry, and exit 0 still reads the listing."""
    (tmp_path / "aws").write_text(f"#!/bin/sh\necho 'InsecureRequestWarning: unverified HTTPS request' >&2\nprintf '%s' '{output}'\nexit {code}\n")
    (tmp_path / "aws").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    waits = []
    monkeypatch.setattr(pack.time, "sleep", waits.append)
    assert pack.s3_exists("s3://FAKE_S3/synth/runs/x/DONE") == found and waits == []


def test_s3_exists_does_not_read_an_error_as_missing(fake_s3, tmp_path, monkeypatch):
    """An AWS error (here an expired token: exit 254) is retried after 30 s and 60 s and then raised with the CLI's
    message; it never reads as "the marker is not there", which would rerun a finished job."""
    put(f"{fake_s3}/runs/a/DONE")
    waits = []
    monkeypatch.setattr(pack.time, "sleep", waits.append)
    (tmp_path / "fake_s3_fail").write_text("2")
    assert pack.s3_exists(f"{fake_s3}/runs/a/DONE") and waits == [30, 60]
    (tmp_path / "fake_s3_fail").write_text("3")
    with pytest.raises(RuntimeError, match="exit 254.*ExpiredToken"):
        pack.s3_exists(f"{fake_s3}/runs/a/DONE")
    assert (tmp_path / "fake_s3_fail").read_text() == "0" and waits == [30, 60, 30, 60]
    assert pack.s3_exists(f"{fake_s3}/runs/a/DONE")


def test_prepare_restores_a_job_that_is_not_done(fake_s3, tmp_path):
    """Packer.prepare: False for a job whose done marker is on S3 (nothing is downloaded); otherwise its run dir and
    inputs come back from S3. A marker that only shares the name's start (DONE.json for DONE) does not make a job done."""
    for key, text in (("runs/done/DONE", ""), ("runs/done/state", "s"), ("runs/part/DONE.json", "{}"), ("runs/part/state", "half"),
                      ("inputs/base/model", "weights")):
        put(f"{fake_s3}/{key}", text)
    p = pack.Packer.__new__(pack.Packer)
    p.a = argparse.Namespace(root=str(tmp_path / "root"), s3=fake_s3)
    job = lambda name: {"run": f"runs/{name}", "done": "DONE", "inputs": ["inputs/base"]}
    assert not p.prepare(job("done")) and not (tmp_path / "root").exists()
    assert p.prepare(job("part"))
    assert (tmp_path / "root" / "runs" / "part" / "state").read_text() == "half"
    assert (tmp_path / "root" / "inputs" / "base" / "model").read_text() == "weights"
    assert p.prepare(job("new")) and not (tmp_path / "root" / "runs" / "new").exists()  # nothing on S3 yet: run() makes the dir


def test_gpu_ids_are_the_jobs_devices(fake_s3, tmp_path):
    """--gpu-ids 1 2 6 (a shared machine): a job's CUDA_VISIBLE_DEVICES holds the devices of its GPU slots, here a
    two-GPU job on the first two and a one-GPU job on the third; a list of another length than --gpus is refused."""
    job = lambda name, gpus: {"run": f"runs/{name}", "done": "DONE", "inputs": [], "share": 1.0, "gpus": gpus,
                              "cmds": [["tests/fake_job.py", "--out", f"runs/{name}", "--seconds", "0"]]}
    (tmp_path / "plan.json").write_text(json.dumps({"data": [], "jobs": [job("two", 2), job("one", 1)]}))
    run = lambda gpus: subprocess.run([sys.executable, os.path.join(os.path.dirname(HERE), "pack.py"), "--plan", str(tmp_path / "plan.json"),
                                       "--gpus", gpus, "--gpu-ids", "1", "2", "6", "--root", str(tmp_path / "root"), "--s3", fake_s3],
                                      capture_output=True, text=True)
    r = run("3")
    assert r.returncode == 0 and r.stdout.count("JOB_DONE") == 2, r.stdout + r.stderr
    devices = {name: open(tmp_path / "root" / "runs" / name / "times").readline().split()[2] for name in ("two", "one")}
    assert devices == {"two": "1,2", "one": "6"}
    # a run's job.log opens with how it was started: the time, its devices and the plan's commands
    head = open(tmp_path / "root" / "runs" / "two" / "job.log").readline().split()
    assert head[0] == "CMD" and len(head[1]) == 20 and head[1].endswith("Z") and head[2] == "CUDA_VISIBLE_DEVICES=1,2"
    assert head[3:] == ["tests/fake_job.py", "--out", "runs/two", "--seconds", "0"]
    refused = run("2")
    assert refused.returncode == 1 and "AssertionError" in refused.stderr and "JOB_START" not in refused.stdout
