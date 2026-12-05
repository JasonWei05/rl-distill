"""The fits behind the published scaling numbers, on synthetic data with known exponents: rls_report.laws (ridge, score,
batch and rate laws of a batch x rate grid), ladder_report.fit_all (the six compute-performance forms, with held-out
doublings), ladder_report's frontier pieces and ev_sweep_report.fit."""

import math

import numpy as np
import pytest

from reports import ev_sweep_report, ladder_report, rls_report

LRS = (4e-5, 5.66e-5, 8e-5, 1.13e-4, 1.6e-4)


def grid(b_exp, lr_exp, slope, s0=30.0, last=21):
    """rls_report batches: 8 batch sizes (32 ... 4,096 rollouts per update) x 5 rates, each validated before RL (s0) and
    at every doubling from 4,096 to 2^last rollouts. At budget n the score peaks at batch 64 (n / 16384)^b_exp and rate
    8e-5 (n / 16384)^lr_exp, where it is s0 + slope log10(n / 1024), and falls by one point per squared doubling of the
    batch and four per squared doubling of the rate; TFLOPs are 3 per rollout."""
    out = []
    for prompts in (2, 4, 8, 16, 32, 64, 128, 256):
        B, runs = 16 * prompts, []
        for lr in LRS:
            val = [[0, s0, 0.0, 0.0]]
            for e in range(12, last + 1):
                n = 2 ** e
                off = math.log2(B / (64 * (n / 2 ** 14) ** b_exp)) ** 2 + (2 * math.log2(lr / (8e-5 * (n / 2 ** 14) ** lr_exp))) ** 2
                val.append([n, s0 + slope * math.log10(n / 2 ** 10) - off, 3.0 * n, 3.0 * n])
            runs.append({"lr": f"{lr:g}", "val": val})
        out.append({"rollouts": B, "runs": runs})
    return out


@pytest.mark.parametrize("b_exp, lr_exp", [(0.5, 0.0), (0.6, -0.1), (0.4, 0.05)])
def test_laws_recover_planted_exponents(b_exp, lr_exp):
    laws = rls_report.laws(grid(b_exp, lr_exp, slope=8.0))
    assert [p["rollouts"] for p in laws["points"]] == [2 ** e for e in range(14, 22)] and all(p["bracketed"] for p in laws["points"])
    assert laws["s0"] == 30.0 and laws["fit_from"] == rls_report.FIT_FROM and laws["near"] == rls_report.NEAR
    for axis in ("rollouts", "tflops"):  # TFLOPs proportional to rollouts: the same exponents on both axes
        f = laws[axis]
        assert f["ridge"]["slope"] == pytest.approx(b_exp - 2 * lr_exp, abs=0.05)  # B* / lr*^2
        assert f["batch"]["slope"] == pytest.approx(b_exp, abs=0.05) and f["lr"]["slope"] == pytest.approx(lr_exp, abs=0.02)
        assert f["loglin"]["slope"] == pytest.approx(8.0, abs=0.5) and f["loglin"]["scatter"] < 0.5
        assert f["sigmoid"]["s0"] == 30.0 and f["sigmoid"]["top"] <= 100.0
    # the ridge's own position: 64 / 8e-5^2 at 16,384 rollouts
    ridge = laws["rollouts"]["ridge"]
    assert ridge["intercept"] + ridge["slope"] * math.log10(2 ** 14) == pytest.approx(math.log10(64 / 8e-5 ** 2), abs=0.1)
    first = laws["points"][0]
    assert first["cell"] == [64, "8e-05"] and [64, 8e-5] in first["near"] and len(first["cells"]) == 6 * 5  # 16+ updates: batch <= 1,024


def test_laws_need_four_budgets():
    assert rls_report.laws(grid(0.5, 0.0, 8.0, last=16)) is None  # budgets 16k, 32k, 64k only
    assert rls_report.laws([{"rollouts": 64, "runs": [None, {"lr": "8e-05", "val": []}]}]) is None


FRONTIER_AT = [2 ** k * q // 4 for k in range(14, 21) for q in (4, 5, 6, 7)] + [2 ** 21]  # 16k ... 2M, four per doubling
FORMS = {  # form: (its curve in x = rollouts, the parameters fit_all reports, its asymptote)
    "pow": (lambda x: 100 - 300 * x ** -0.25, [300, 0.25], 100.0),
    "pow_floor": (lambda x: 100 - 4 - 250 * x ** -0.3, [4, 250, 0.3], 96.0),
    "sig_s0": (lambda x: 30 + (95 - 30) / (1 + 10 ** (0.8 * (5 - np.log10(x)))), [95, 0.8, 5], 95.0),
    "logit": (lambda x: 100 / (1 + np.exp(-(-3 + 1.0 * np.log10(x)))), [-3, 1.0], 100.0),
    "loglin": (lambda x: 20 + 10 * np.log10(x), [20, 10], None),
}


@pytest.mark.parametrize("form", FORMS)
def test_fit_all_recovers_each_form(form):
    curve, params, asym = FORMS[form]
    points = [[1024, 0.0], [4096, 99.0]] + [[x, float(curve(x))] for x in FRONTIER_AT]  # the two below 16k are not fitted
    fits = ladder_report.fit_all(points, s0=30.0)
    assert set(fits) == {f"{hold}:{f}" for hold in (0, 1, 2, 3) for f in ("pow", "pow_floor", "sig_s0", "sig_free", "logit", "loglin")}
    for hold in (0, 1, 2, 3):  # fitted up to 2M / 2^hold rollouts
        f = fits[f"{hold}:{form}"]
        assert f["ok"] and f["cut"] == 2 ** 21 / 2 ** hold and f["rms"] < 0.01
        assert f["params"] == pytest.approx(params, rel=0.02) and f["asym"] == pytest.approx(asym, abs=0.1)
        if hold:  # the held-out doublings are predicted
            assert abs(f["err_last"]) < 0.05 and f["mae"] < 0.05
        else:
            assert "err_last" not in f and "mae" not in f
    if form == "pow":  # a form with another shape misses: the straight line in log rollouts overshoots a saturating curve
        assert fits["2:loglin"]["err_last"] > 1.0 and fits["0:loglin"]["rms"] > 0.2 and fits["0:pow_floor"]["rms"] < 0.01


def test_fit_all_needs_six_points():
    line = lambda xs: [[x, 20 + 10 * math.log10(x)] for x in xs]
    assert ladder_report.fit_all(line(FRONTIER_AT[:5]), 30.0) == {}
    assert ladder_report.fit_all(line([1024, 2048, 4096, 8192, 10000, 12000, 16384]), 30.0) == {}  # one point from 16k on
    fits = ladder_report.fit_all(line([2 ** k for k in range(14, 22)]), 30.0)  # 8 points, one per doubling
    assert {k.split(":")[0] for k in fits} == {"0", "1", "2"}  # holding 3 doublings out would leave 5 points


def test_best_batch_and_value_at():
    cells = {B: 80 - (math.log2(B) - 7.3) ** 2 for B in (32, 64, 128, 256, 512)}  # a parabola in log2 B peaking at 2^7.3
    assert ladder_report.best_batch(cells) == (128, pytest.approx(2 ** 7.3), True)
    assert ladder_report.best_batch({32: 3.0, 64: 2.0, 128: 1.0}) == (32, 32, False)  # at the edge: the argmax itself
    assert ladder_report.best_batch({32: 1.0, 64: 2.0}) == (64, 64, False)
    assert ladder_report.best_batch({32: 1.0, 64: 5.0, 128: 1.5})[1] == pytest.approx(2 ** (6 + 1 / 30))  # the parabola through the three
    curve = [[0, 30.0, 31.0], [4096, 40.0, 41.0], [8192, 50.0, 51.0]]  # [rollouts, pass@1, smoothed]
    assert ladder_report.value_at(curve, 8192, 256) == 51.0 and ladder_report.value_at(curve, 10000, 256) == 51.0
    assert ladder_report.value_at(curve, 10241, 256) is None  # the latest validation is more than a quarter-doubling back
    assert ladder_report.value_at(curve, 4096, 256) == 41.0 and ladder_report.value_at(curve, 4096, 512) is None  # under 16 updates


def test_ev_fit_power_law():
    xs = [2 ** k for k in range(14, 22)]
    assert ev_sweep_report.fit(xs, [3 * x ** 0.5 for x in xs]) == {"b": 0.5, "a": round(math.log10(3), 4), "rms": 0.0, "ci": 0.0, "n": 8}
    noisy = ev_sweep_report.fit(xs, [3 * x ** 0.5 * (1.1 if i % 2 else 1 / 1.1) for i, x in enumerate(xs)])
    assert noisy["b"] == pytest.approx(0.5, abs=noisy["ci"]) and noisy["rms"] == pytest.approx(math.log10(1.1), abs=0.005) and noisy["ci"] > 0
    assert ev_sweep_report.fit(xs[:2], [1.0, 2.0]) is None and ev_sweep_report.fit([1, 1, 1], [1.0, 2.0, 3.0]) is None
    assert ev_sweep_report.fit(xs, [8e-5] * 8)["b"] == 0.0  # a constant rate
    assert ev_sweep_report.gmean([16, 64]) == pytest.approx(32)
