"""Exercise real spawned workers: timeout cleanup, memory bounds and recovery."""

import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from verl.utils.reward_score import math_verify as mv

# Cold imports through a shared filesystem can take over a minute. Keep this
# separate from the strict post-startup timeout/reaping assertion below.
WORKER_STARTUP_TIMEOUT = 180


def _delayed_verify(_gold_boxed, _output, _gold, prediction):
    time.sleep(30 if prediction == "slow" else 1)
    return 1.0


def _allocate_over_budget():
    try:
        bytearray(512 * 1024**2)
    except MemoryError:
        return "bounded"
    return "unbounded"


def _worker_pid():
    time.sleep(0.1)
    return os.getpid()


@pytest.fixture(autouse=True)
def fresh_pool(monkeypatch):
    if mv._pool is not None:
        mv._discard_verify_pool(mv._pool)
    monkeypatch.setenv("VERL_MATH_VERIFY_POOL_WORKERS", "2")
    monkeypatch.delenv("VERL_MATH_VERIFY_TIMEOUT", raising=False)
    yield
    if mv._pool is not None:
        mv._discard_verify_pool(mv._pool)


def test_timeout_kills_workers_and_next_answer_still_scores(monkeypatch):
    pool = mv._get_pool()
    pid = pool.submit(os.getpid).result(timeout=WORKER_STARTUP_TIMEOUT)
    with monkeypatch.context() as patch:
        patch.setattr(mv, "_verify_in_subprocess", _delayed_verify)
        started = time.monotonic()
        assert mv.compute_score(r"\boxed{slow}", "1", timeout=0.2) == 0
        assert time.monotonic() - started < 5
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert mv.compute_score(r"\boxed{42}", "42", timeout=WORKER_STARTUP_TIMEOUT) == 1


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux allocation guard")
def test_worker_allocation_bound_preserves_parent_and_next_task(monkeypatch):
    original_parent_limit = resource.getrlimit(resource.RLIMIT_AS)
    monkeypatch.setenv("VERL_MATH_VERIFY_WORKER_MEMORY_GB", "0.125")
    pool = mv._get_pool()
    assert pool.submit(_allocate_over_budget).result(timeout=WORKER_STARTUP_TIMEOUT) == "bounded"
    assert pool.submit(abs, -42).result(timeout=60) == 42
    assert resource.getrlimit(resource.RLIMIT_AS) == original_parent_limit


def test_neighbor_timeout_retries_interrupted_answer(monkeypatch):
    pool = mv._get_pool()
    futures = [pool.submit(_worker_pid) for _ in range(2)]
    for future in futures:
        future.result(timeout=WORKER_STARTUP_TIMEOUT)
    monkeypatch.setattr(mv, "_verify_in_subprocess", _delayed_verify)
    with ThreadPoolExecutor(max_workers=2) as callers:
        slow = callers.submit(mv.compute_score, r"\boxed{slow}", "1", timeout=0.5)
        normal = callers.submit(mv.compute_score, r"\boxed{normal}", "1", timeout=WORKER_STARTUP_TIMEOUT)
        assert slow.result(timeout=10) == 0
        assert normal.result(timeout=WORKER_STARTUP_TIMEOUT) == 1
