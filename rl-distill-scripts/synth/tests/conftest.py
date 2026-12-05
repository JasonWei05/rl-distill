"""What the synth tests share. The suite runs on any machine: a test that needs GPUs is skipped where fewer are visible
(gpus), a test of real S3 unless SYNTH_TEST_S3=1 (S3; fake_s3 is a local stand-in for the aws CLI).

    cd rl-distill-scripts/synth && CUDA_VISIBLE_DEVICES= python -m pytest -q tests   # CPU: the GPU tests are skipped
    CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 python -m pytest -q tests            # everything but real S3
"""

import os
import sys

import pytest
import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ["WANDB_MODE"] = "disabled"

from data import build, load_config  # noqa: E402

S3 = pytest.mark.skipif(os.environ.get("SYNTH_TEST_S3") != "1", reason="reads or writes real S3: set SYNTH_TEST_S3=1")


def gpus(n):
    """The mark of a test (as pytestmark: of a file's tests) that needs n visible GPUs: skipped with fewer."""
    return pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"needs {n} visible GPU{'s' if n > 1 else ''}")


def small_config(name, **task):
    """A configs/<name>.yaml with a 3000-example train split and short SFT, optionally another task spec."""
    cfg = load_config(os.path.join(os.path.dirname(HERE), "configs", f"{name}.yaml"))
    cfg["task"].update(task)
    cfg["data"]["n_train"] = 3000
    cfg["sft"].update(max_steps=60, log_every=10, save_every=10, screen_every=20, screen_k=2)
    cfg["tune"].update(k=4, confirm_k=4, window=10)
    cfg["rl"].update(test_freq=2, val_prompts=8, val_n=4, micro={"2": 32, "4": 32})
    return cfg


@pytest.fixture(scope="session", autouse=True)
def one_rank():
    """fastrl runs in a process group; in-process tests are its only rank: NCCL as in a run, Gloo where no GPU is visible
    (no teardown: destroying it after failed tests can hang, and the process exit frees it)."""
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo", store=dist.HashStore(), rank=0, world_size=1)


@pytest.fixture(scope="session")
def sudoku_data(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("data") / "sudoku")
    build(small_config("sudoku9"), out, workers=8)
    return out


@pytest.fixture(scope="session")
def maze_data(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("data") / "maze")
    cfg = small_config("maze33", size=13)
    cfg["max_response"], cfg["decode"]["max_new"] = 96, 96
    build(cfg, out, workers=8)
    return out


# `aws s3 ls | cp | sync | rm` on a local directory: s3://<bucket>/<key> is the file $FAKE_S3_ROOT/<bucket>/<key>. Output
# and exit codes are the real CLI's (2.33) in what pack.py and plan.py read: ls matches by prefix within one level ("PRE
# <name>/" for a level below) and exits 1 without output when nothing matches; sync copies what is missing, of another
# size or newer, minus --exclude patterns, and never deletes. While the file $FAKE_S3_FAIL holds a count above 0, a call
# fails as an expired token does (exit 254, the error on stderr) and lowers the count.
FAKE_AWS = r"""#!{python} -SE
import fnmatch, os, shutil, sys, time

ROOT, FAIL = os.environ["FAKE_S3_ROOT"], os.environ.get("FAKE_S3_FAIL", "")
args = [a for a in sys.argv[1:] if a not in ("--only-show-errors", "--quiet", "--no-progress")]
recursive = "--recursive" in args
excludes = [args[i + 1] for i, a in enumerate(args) if a == "--exclude"]
args = [a for i, a in enumerate(args) if a not in ("--recursive", "--exclude") and (i == 0 or args[i - 1] != "--exclude")]
assert args[0] == "s3", args
cmd, paths = args[1], args[2:]


def fail(message, code):
    sys.stderr.write(f"\n{message}\n")
    sys.exit(code)


def local(path):
    return os.path.join(ROOT, path[len("s3://"):]) if path.startswith("s3://") else path


def files(top):
    for d, _, names in os.walk(top):
        for n in names:
            yield os.path.relpath(os.path.join(d, n), top)


def line(path, name):
    return f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(path)))} {os.path.getsize(path):10d} {name}"


left = int(open(FAIL).read() or 0) if os.path.exists(FAIL) else 0
if left > 0:
    open(FAIL, "w").write(str(left - 1))
    fail("An error occurred (ExpiredToken) when calling the ListObjectsV2 operation: The provided token has expired.", 254)
if cmd == "ls":
    path = local(paths[0])
    if recursive:  # every key that starts with the prefix, relative to the bucket
        bucket = os.path.join(ROOT, paths[0][len("s3://"):].split("/")[0])
        keys = sorted(k for k in files(bucket) if os.path.join(bucket, k).startswith(path)) if os.path.isdir(bucket) else []
        lines = [line(os.path.join(bucket, k), k) for k in keys]
    else:
        top, prefix = (path, "") if paths[0].endswith("/") else os.path.split(path)
        names = sorted(n for n in os.listdir(top) if n.startswith(prefix)) if os.path.isdir(top) else []
        lines = [" " * 27 + f"PRE {n}/" for n in names if any(files(os.path.join(top, n)))] + [
            line(os.path.join(top, n), n) for n in names if os.path.isfile(os.path.join(top, n))]
    sys.stdout.write("".join(x + "\n" for x in lines))
    sys.exit(0 if lines else 1)
if cmd == "rm":
    shutil.rmtree(local(paths[0]), ignore_errors=True) if recursive else os.remove(local(paths[0]))
    sys.exit(0)
src, dst = paths
if cmd == "cp":
    data = sys.stdin.buffer.read() if src == "-" else open(local(src), "rb").read()
    if dst == "-":
        sys.stdout.buffer.write(data)
    else:
        os.makedirs(os.path.dirname(local(dst)) or ".", exist_ok=True)
        open(local(dst), "wb").write(data)
    sys.exit(0)
assert cmd == "sync", cmd
if not src.startswith("s3://") and not os.path.isdir(src):
    fail(f"The user-provided path {src} does not exist.", 255)
for rel in sorted(files(local(src))):
    a, b = os.path.join(local(src), rel), os.path.join(local(dst), rel)
    if any(fnmatch.fnmatch(rel, pattern) for pattern in excludes):
        continue
    if not os.path.exists(b) or os.path.getsize(a) != os.path.getsize(b) or os.path.getmtime(a) > os.path.getmtime(b):
        os.makedirs(os.path.dirname(b), exist_ok=True)
        shutil.copyfile(a, b + ".part")
        os.replace(b + ".part", b)
"""


@pytest.fixture()
def fake_s3(tmp_path, monkeypatch):
    """An S3 root served by FAKE_AWS, first on PATH as `aws`, for this test and the processes it starts: nothing reaches
    AWS (and the bucket name is not a valid one, so the real CLI would refuse it). The fixture's value is the root URI;
    its files are under tmp_path / "fake_s3" / "FAKE_S3", and tmp_path / "fake_s3_fail" is the failure count."""
    bin_dir = tmp_path / "fake_aws_bin"
    bin_dir.mkdir()
    (bin_dir / "aws").write_text(FAKE_AWS.replace("{python}", sys.executable))
    (bin_dir / "aws").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_S3_ROOT", str(tmp_path / "fake_s3"))
    monkeypatch.setenv("FAKE_S3_FAIL", str(tmp_path / "fake_s3_fail"))
    return "s3://FAKE_S3/synth"
