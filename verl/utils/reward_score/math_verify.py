# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import multiprocessing
import os
import re
import signal
import sys
import threading
import time
from concurrent.futures import CancelledError, ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures.process import BrokenProcessPool

try:
    from math_verify.errors import TimeoutException
except ImportError:

    class TimeoutException(Exception):
        pass

    print("To use Math-Verify, please install it first by running `pip install math-verify`.")

_pool = None
_pool_lock = threading.Lock()
_BOXED_COMMAND_PATTERN = re.compile(r"\\(?:boxed|fbox)\s*")
_SAFE_BOXED_CONTENT_PATTERN = re.compile(r"^[0-9A-Za-z\\{}()[\].,;:+*/^_=<>|!&%$\s-]+$")
_ALLOWED_MATH_WORDS = {
    "begin",
    "end",
    "frac",
    "sqrt",
    "sin",
    "cos",
    "tan",
    "cot",
    "sec",
    "csc",
    "log",
    "ln",
    "exp",
    "pi",
    "theta",
    "alpha",
    "beta",
    "gamma",
    "delta",
    "pmatrix",
    "bmatrix",
    "matrix",
    "left",
    "right",
    "cdot",
    "times",
    "sum",
    "prod",
    "int",
}


class _SympyFallbackTimeout(BaseException):
    pass


def _sympy_timeout_handler(_signum, _frame):
    raise _SympyFallbackTimeout


def _initialize_verify_worker():
    """Bound parser allocations without limiting the parent Ray/GPU worker."""
    memory_gb = float(os.getenv("VERL_MATH_VERIFY_WORKER_MEMORY_GB", "8"))
    if memory_gb <= 0 or not sys.platform.startswith("linux"):
        return
    import resource

    # Account for Python/torch mappings and lazy grader imports before imposing
    # a fixed additional allocation budget. Do this once, so leaked allocations
    # cannot increase the budget with each new answer.
    from math_verify import grader, parser  # noqa: F401
    from verl.utils.reward_score import miles_sympy  # noqa: F401

    with open("/proc/self/statm") as stream:
        baseline = int(stream.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limits = [baseline + int(memory_gb * 1024**3)]
    limits.extend(value for value in (soft, hard) if value != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_AS, (min(limits), hard))


def _get_pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            max_workers = int(os.getenv("VERL_MATH_VERIFY_POOL_WORKERS", "4"))
            _pool = ProcessPoolExecutor(
                max_workers=max_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize_verify_worker,
            )
        return _pool


def _discard_verify_pool(pool):
    """Actually stop timed-out computations; Future.cancel cannot stop a worker."""
    global _pool
    with _pool_lock:
        if _pool is not pool:
            return
        _pool = None
        # Python 3.12 has no public kill_workers(). Snapshot before shutdown,
        # which clears the executor's process table, then reap only this pool.
        processes = list((pool._processes or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for process in processes:
            if process.is_alive():
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
        for process in processes:
            process.join(timeout=1)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _extract_fast_boxed_answer(model_output: str) -> str | None:
    """Fast guard for fresh base-model gibberish before spawning math-verify.

    The DAPO reward only accepts extracted LaTeX answers. For fresh PT rollouts,
    most long responses contain no usable boxed answer and can safely receive
    zero reward without running the expensive parser/verifier.
    """
    matches = list(_BOXED_COMMAND_PATTERN.finditer(model_output))
    if not matches:
        return None
    start = matches[-1].end()
    if start >= len(model_output):
        return None

    if model_output[start] == "{":
        depth = 0
        end = None
        for i in range(start, min(len(model_output), start + 1024)):
            if model_output[i] == "{":
                depth += 1
            elif model_output[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            return None
        content = model_output[start + 1 : end].strip()
        boxed = model_output[matches[-1].start() : end + 1]
    else:
        end = start
        while end < len(model_output) and not model_output[end].isspace() and model_output[end] not in "$\n\r":
            end += 1
        content = model_output[start:end].strip()
        boxed = model_output[matches[-1].start() : end]

    if not content or len(content) > 256:
        return None
    if not any(ch.isdigit() for ch in content):
        return None
    lowered = content.lower()
    if any(bad in lowered for bad in ("http", "www.", "text:", "@blank", "projectid")):
        return None
    if not any(ch.isdigit() or ch.isalpha() for ch in content):
        return None
    if not _SAFE_BOXED_CONTENT_PATTERN.match(content):
        return None
    words = [word.lower() for word in re.findall(r"[A-Za-z]{2,}", content)]
    if any(word not in _ALLOWED_MATH_WORDS for word in words):
        return None
    return boxed


def _all_boxed_contents(model_output: str) -> list[str]:
    """Return the contents of every \\boxed{}/\\fbox{} (balanced braces) in order.

    Used for boxed-only scoring: bare-LaTeX echoes get no credit, and when a
    response contains corrections, only its last well-formed box is graded.
    """
    outs = []
    for m in _BOXED_COMMAND_PATTERN.finditer(model_output):
        start = m.end()
        if start >= len(model_output) or model_output[start] != "{":
            continue
        depth = 0
        end = None
        for i in range(start, min(len(model_output), start + 1024)):
            if model_output[i] == "{":
                depth += 1
            elif model_output[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is not None:
            outs.append(model_output[start + 1 : end].strip())
    return outs


def _has_plausible_boxed_answer(model_output: str) -> bool:
    return _extract_fast_boxed_answer(model_output) is not None


def _is_plausible_ground_truth(ground_truth: str) -> bool:
    content = ground_truth.strip()
    if not content or len(content) > 256:
        return False
    lowered = content.lower()
    if "[answer]" in lowered or lowered in {"answer", "n/a", "none"}:
        return False
    if any(bad in lowered for bad in ("http", "www.", "text:", "@blank", "projectid")):
        return False
    if not any(ch.isdigit() for ch in content):
        return False
    if not _SAFE_BOXED_CONTENT_PATTERN.match(content):
        return False
    words = [word.lower() for word in re.findall(r"[A-Za-z]{2,}", content)]
    return not any(word not in _ALLOWED_MATH_WORDS for word in words)


def extract_prediction(model_output: str) -> str:
    """Extract the model's final \\boxed{} answer content for maj@k majority voting.

    Select the last well-formed balanced box, matching compute_score(). Unlike
    _extract_fast_boxed_answer, this does not reject valid answer contents, so
    identical answers vote together. Return ``""`` if no valid box exists.
    """
    boxes = _all_boxed_contents(model_output)
    return boxes[-1][:256] if boxes else ""


def _grade_answer_sympy_with_timeout(prediction: str, ground_truth: str) -> float:
    """Run the Miles SymPy fallback under a hard worker-local deadline."""
    from verl.utils.reward_score.miles_sympy import grade_answer_sympy

    timeout = max(0.1, float(os.getenv("VERL_MATH_SYMPY_TIMEOUT", "5.0")))
    old_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _sympy_timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        return 1.0 if grade_answer_sympy(prediction, ground_truth) else 0.0
    except _SympyFallbackTimeout:
        return 0.0
    except Exception:
        return 0.0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def _verify_in_subprocess(
    ground_truth_boxed: str,
    model_output: str,
    ground_truth: str | None = None,
    prediction: str | None = None,
) -> float:
    """Accept when math_verify or the bounded Miles SymPy grader succeeds."""
    from math_verify.grader import verify
    from math_verify.parser import LatexExtractionConfig, parse

    gold_targets = (LatexExtractionConfig(),)
    # Only extract from \boxed{} to prevent reward hacking with bare numbers
    pred_targets = (LatexExtractionConfig(),)

    extracted_gold = parse(ground_truth_boxed, gold_targets)
    extracted_pred = parse(model_output, pred_targets)
    if extracted_gold and extracted_pred:
        math_verify_score = max(1.0 if any(verify(g, p) for g in extracted_gold) else 0.0 for p in extracted_pred)
        if math_verify_score > 0:
            return 1.0
    if ground_truth is not None and prediction is not None:
        return _grade_answer_sympy_with_timeout(prediction, ground_truth)
    return 0.0


def compute_score(model_output: str, ground_truth: str, timeout_score: float = 0, timeout: float = 30.0) -> float:
    ret_score = 0.0
    ground_truth_boxed = "\\boxed{" + ground_truth + "}"
    prediction = None
    timeout = float(os.getenv("VERL_MATH_VERIFY_TIMEOUT", timeout))
    max_chars = int(os.getenv("VERL_MATH_VERIFY_MAX_CHARS", "0"))
    if max_chars > 0 and len(model_output) > max_chars:
        model_output = model_output[-max_chars:]
    # Boxed-only scoring (default on): require at least one well-formed box and
    # verify only the last one. This rejects bare-LaTeX echoes while allowing a
    # model to correct an earlier boxed answer. Set VERL_MATH_VERIFY_STRICT_BOXED=0
    # to restore the old lenient whole-output extraction.
    strict_boxed = _env_flag("VERL_MATH_VERIFY_STRICT_BOXED", True)
    if strict_boxed:
        boxes = _all_boxed_contents(model_output)
        if not boxes:
            return 0.0
        prediction = boxes[-1]
        model_output = "\\boxed{" + prediction + "}"
    if _env_flag("VERL_MATH_VERIFY_FAST_INVALID", False):
        if not _is_plausible_ground_truth(ground_truth):
            return timeout_score
        boxed_answer = _extract_fast_boxed_answer(model_output)
        if boxed_answer is None:
            return timeout_score
        model_output = boxed_answer
        if _env_flag("VERL_MATH_VERIFY_FAST_EQUIV", False) and not strict_boxed:
            from verl.utils.reward_score.math_reward import is_equiv, remove_boxed

            try:
                return 1.0 if is_equiv(remove_boxed(boxed_answer), ground_truth) else 0.0
            except Exception:
                return timeout_score
    deadline = time.monotonic() + timeout
    for attempt in range(2):
        pool = _get_pool()
        try:
            future = pool.submit(
                _verify_in_subprocess,
                ground_truth_boxed,
                model_output,
                ground_truth if strict_boxed else None,
                prediction,
            )
            ret_score = future.result(timeout=max(0, deadline - time.monotonic()))
            break
        except (FuturesTimeoutError, TimeoutException):
            _discard_verify_pool(pool)
            return timeout_score
        except (BrokenProcessPool, CancelledError):
            _discard_verify_pool(pool)
            # A different caller may have discarded a shared pool. Retry an
            # interrupted answer once within its original deadline.
            if attempt or time.monotonic() >= deadline:
                return timeout_score
        except RuntimeError as e:
            # Another caller can discard the pool between selection and submit.
            if not pool._shutdown_thread:
                print(f"Error in math_verify compute_score: {e}")
                break
            if attempt or time.monotonic() >= deadline:
                return timeout_score
        except MemoryError:
            _discard_verify_pool(pool)
            return timeout_score
        except Exception as e:
            print(f"Error in math_verify compute_score: {e}")
            break
    return ret_score
