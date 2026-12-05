"""The paper's Section 5 figure scripts on the committed snapshots (rl-distill-scripts/paper/data): each runs, writes
its figures and prints the leads, crossovers and final gaps the text quotes."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")  # the scripts plot; .venv has matplotlib, .venv-gemma4 does not

RESULTS = Path(__file__).resolve().parents[2] / "rl-distill-scripts/paper/results"


def run(script, out):
    cmd = [sys.executable, "-B", str(RESULTS / script), str(out)]
    return subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300).stdout


def final_gaps(out):
    return [float(g) for g in re.findall(r"final gap ([+-][\d.]+)", out)]


def test_chess_detour(tmp_path):
    out = run("chess_detour.py", tmp_path)
    # the 20M student on B1, B2, B3 (teachers 50M, 100M, 200M), then the 50M student (teachers 100M, 200M)
    assert final_gaps(out) == [10.3, 12.9, 16.3, 14.2, 13.2, 15.5, 6.0, 6.9, 7.4, 4.7, 6.4, 7.4, 9.4, 7.1, 6.4]
    assert out.count("crossover    crossover") == 15  # direct RL ends ahead of every detour
    assert "50M->20M: crossover    crossover 6.1e+16" in out and "(1.3e+15-3e+16, max lead 2.5)" in out
    assert {p.name for p in tmp_path.glob("*.pdf")} == {"chess_rl_vs_detour.pdf", "chess_rl_vs_detour_50m.pdf"}


def test_matched(tmp_path):
    out = run("matched.py", tmp_path)
    assert "built 2026-12-03 17:52 UTC, 116/136 distillation runs done" in out
    assert final_gaps(out) == [5.4, 6.6, 6.7, 8.6, 9.7]
    assert (tmp_path / "chess_matched_detour.pdf").exists()


def test_math_detour(tmp_path):
    out = run("math_detour.py", tmp_path)
    assert "Easy: 8 OPD runs; RL 61.1->76.6 at 1.7e+19" in out
    assert "crossover 1.9e+18 | detour leads at 1/17 (4.1e+17-4.1e+17, max 5.6)" in out
    assert "crossover 1.3e+19 | detour leads at 2/23 (9.7e+17-1.2e+18, max 3.2)" in out
    assert "Hard: parity | detour leads at 0/18" in out and "Extreme: parity | detour leads at 0/24" in out
    assert (tmp_path / "math_rl_vs_detour.pdf").exists()


@pytest.mark.parametrize("script", ["chess_detour.py", "matched.py", "math_detour.py"])
def test_without_an_output_directory_the_usage_is_printed(script, tmp_path):
    for args in (["--help"], []):
        cmd = [sys.executable, "-B", str(RESULTS / script), *args]
        done = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=300)
        assert (done.returncode, done.stdout) == (1, "") and f"python {script} OUTDIR" in done.stderr
    assert not list(tmp_path.iterdir())  # no figures in a directory named --help
