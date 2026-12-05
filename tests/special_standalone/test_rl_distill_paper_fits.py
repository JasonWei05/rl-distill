"""The paper's Section 4 scripts on the committed snapshot (rl-distill-scripts/paper/data/20m5b.json): Table 1, its fit
errors and the frontier's error power law come out as the paper states them."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")  # the scripts plot; .venv has matplotlib, .venv-gemma4 does not

SCALING = Path(__file__).resolve().parents[2] / "rl-distill-scripts/paper/scaling"


def run(script, *args):
    cmd = [sys.executable, "-B", str(SCALING / script), *map(str, args)]
    return subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300).stdout


def test_table1_laws():
    out = run("table_fits.py")
    row = r"^ *(\w+) vs ([DC]): (\S+) x\^(\S+)  90% CI \[(\S+), (\S+)\]"
    laws = {(q, x): tuple(map(float, rest)) for q, x, *rest in re.findall(row, out, re.M)}
    exponents = {("r", "D"): 0.603, ("r", "C"): 0.633, ("lr", "D"): -0.013, ("lr", "C"): -0.015,
                 ("B", "D"): 0.577, ("B", "C"): 0.603, ("U", "D"): 0.423, ("U", "C"): 0.447}
    assert {k: v[1] for k, v in laws.items()} == pytest.approx(exponents, abs=5e-4)
    # B / lr^2 = 1.2e7 D^0.603 [0.495, 0.703] = 0.423 C^0.633 [0.522, 0.749], over 66 budgets
    assert laws["r", "D"][0] == pytest.approx(1.2e7, rel=0.01)
    assert laws["r", "C"][0] == pytest.approx(0.423, rel=0.01)
    assert laws["r", "D"][2:] == pytest.approx((0.495, 0.703), abs=2e-3)
    assert laws["r", "C"][2:] == pytest.approx((0.522, 0.749), abs=2e-3)
    assert out.splitlines()[-1] == "budgets 66 24576 2097152"


def test_frontier_error_law(tmp_path):
    law = json.loads(run("plot_sec4.py", tmp_path).splitlines()[-1])
    # 100 - S = 5.99e4 C^-0.191, RMS residual 0.70 points, fit through the 59 frontier points from 65,536 rollouts on
    assert law["alpha"] == pytest.approx(0.1914, abs=5e-4)
    assert law["k"] == pytest.approx(5.99e4, rel=5e-3)
    assert law["rms"] == pytest.approx(0.704, abs=5e-3)
    assert (law["fit_pts"], law["frontier_pts"]) == (59, 76)
    figures = ["rl_frontier.pdf", "rl_frontier.png", "rl_grid.pdf", "rl_grid.png"]
    assert sorted(p.name for p in tmp_path.iterdir()) == figures


def test_law_figure_fit_errors(tmp_path):
    # the four panels fit Table 1's laws against training FLOPs; RMS error in log10 and in percent
    assert run("plot_fits.py", tmp_path).splitlines() == [
        "r exp 0.633 rms_log10 0.045 pct 10.8", "lr exp -0.015 rms_log10 0.074 pct 18.6",
        "B exp 0.603 rms_log10 0.142 pct 38.8", "U exp 0.447 rms_log10 0.135 pct 36.4"]
    run("plot_fits.py", tmp_path, "best")
    figures = ["rl_laws.pdf", "rl_laws.png", "rl_laws_best.pdf", "rl_laws_best.png"]
    assert sorted(p.name for p in tmp_path.iterdir()) == figures


@pytest.mark.parametrize("script", ["plot_sec4.py", "plot_fits.py"])
def test_without_an_output_directory_the_usage_is_printed(script, tmp_path):
    for args in (["--help"], []):
        cmd = [sys.executable, "-B", str(SCALING / script), *args]
        done = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=300)
        assert (done.returncode, done.stdout) == (1, "") and f"python {script} OUTDIR" in done.stderr
    assert not list(tmp_path.iterdir())  # no figures in a directory named --help


def test_plot_scripts_do_nothing_on_import(tmp_path):
    code = f"import sys; sys.path.insert(0, {str(SCALING)!r}); import plot_fits, plot_sec4"
    subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path / "out")], check=True, timeout=300)
    assert not (tmp_path / "out").exists()  # argv[1] is the output directory only when a script is run
