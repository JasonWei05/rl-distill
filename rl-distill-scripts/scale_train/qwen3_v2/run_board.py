"""Validation curves and cumulative FLOPs of runs, as the run board (rl-distill-scripts/analysis/run_board) parses them from
supervisor state and pod logs.

The board's parse cache (plan_dirs.BOARD_CACHE / parse_cache.json) is used when it exists and is never written here; the
directory plan_dirs.BOARD_CACHE is created when it is missing."""
import json
import sys

import plan_dirs as P


def _board():
    scripts = str(P.CODE.parents[1])
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from analysis.run_board import build, build_tis_r3
    build_tis_r3.configure(P.SUP, P.BOARD_CACHE)   # the TIS board's band set (easy / hard / very_hard / extreme)
    return build, json.loads(build.CACHE.read_text()) if build.CACHE.exists() else {}


def sweep_runs(*plan_dirs):
    """{run id: {val: [(step, validation)], cum: {step: FLOPs}, status, ...}} of the RL runs of the given plan directories."""
    B, cache = _board()
    out = {}
    for d in plan_dirs:
        out.update(B.load_sweep(cache, d))
    return out


def opd_runs(opd_dir):
    """{run id: {val, status, band, ...}} of the OPD runs listed in <opd_dir>/opd_plan.json."""
    B, cache = _board()
    return B.load_opd(cache, opd_dir, 'opd_plan.json')
