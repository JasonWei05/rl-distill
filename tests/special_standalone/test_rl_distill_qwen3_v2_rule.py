"""The paper's checkpoint rule (rl-distill-scripts/scale_train/qwen3_v2/rule.py) on synthetic validation curves.

For a group-16 seed-42 run the rule checkpoints are the steps START, 2 * START, 4 * START, ... up to and including the run's
best-validation step on the 50-step grid, where START is 100 for the smallest batch size of the model and 200 for the middle and
largest. The x32 evals and the OPD teachers of the paper are these checkpoints."""
import hashlib
import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / 'rl-distill-scripts/scale_train/qwen3_v2/rule.py'
SPEC = importlib.util.spec_from_file_location('qwen3_v2_rule', PATH)
rule = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rule)


def tent(peak, last, every=10):
    """Validation every `every` steps that rises to `peak` and falls after it."""
    return {s: 0.5 - abs(s - peak) / 4000 for s in range(0, last + 1, every)}


def test_the_file_is_byte_for_byte_the_rule_the_evals_and_teachers_were_selected_with():
    # sha256 of <plan root>/qwen3-v2-tis-pareto-eval32-20261201/rule.py, the file prepare_rule.py and launch_opd.py imported
    assert hashlib.sha256(PATH.read_bytes()).hexdigest() == '892cced120800c9165e721473484fdee0902e93b4ee7008b53e7f6b24cdbe7d7'


def test_optimal_is_the_best_validation_on_the_50_step_grid():
    val = {0: 0.9, 10: 0.8, 50: 0.3, 60: 0.99, 100: 0.4, 125: 0.7, 150: 0.35}
    assert rule.optimal(val) == 100                # step 0 and the off-grid steps 10, 60, 125 do not count
    assert rule.optimal(val, grid=25) == 125
    assert rule.optimal(val, grid=10) == 60
    assert rule.optimal(tent(550, 850)) == 550


def test_optimal_ties_go_to_the_earlier_step():
    assert rule.optimal({50: 0.4, 100: 0.5, 150: 0.5, 200: 0.5, 250: 0.45}) == 100
    assert rule.optimal({200: 0.5, 150: 0.5, 100: 0.5}) == 100     # whatever the order of the curve
    assert rule.optimal({50: 0.0, 100: 0.0}) == 50


def test_optimal_can_be_the_first_grid_step():
    assert rule.optimal({0: 0.2, 50: 0.6, 100: 0.5, 150: 0.4}) == 50
    assert rule.optimal({50: 0.1}) == 50


def test_a_curve_without_a_grid_step_has_no_optimal_checkpoint():
    with pytest.raises(ValueError):
        rule.optimal({0: 0.2, 10: 0.3, 40: 0.4})
    with pytest.raises(ValueError):
        rule.steps({}, 0)


@pytest.mark.parametrize('best, rank, expected', [
    (550, 0, [100, 200, 400, 550]),
    (550, 1, [200, 400, 550]),
    (550, 2, [200, 400, 550]),
    (1650, 0, [100, 200, 400, 800, 1600, 1650]),
    (1650, 2, [200, 400, 800, 1600, 1650]),
    (400, 0, [100, 200, 400]),          # the best step is one of the doublings: listed once
    (800, 1, [200, 400, 800]),
    (100, 0, [100]),
    (200, 2, [200]),
    (150, 0, [100, 150]),
    (50, 0, [50]),                      # best at the first grid step, below START: only the best step
    (50, 1, [50]),
    (100, 1, [100]),
    (150, 2, [150]),
])
def test_steps_double_from_start_up_to_and_including_the_best_step(best, rank, expected):
    assert rule.steps(tent(best, best + 300), rank) == expected


def test_steps_stop_at_the_earlier_step_of_a_tie():
    val = tent(800, 1100) | {400: 0.9, 600: 0.9}       # two grid steps share the maximum
    assert rule.steps(val, 0) == [100, 200, 400]
    assert rule.steps(val, 1) == [200, 400]


def test_steps_ignore_validations_off_the_grid_when_picking_the_best_step():
    val = tent(300, 600) | {410: 0.99, 990: 0.99}
    assert rule.steps(val, 0) == [100, 200, 300]
    assert rule.steps(val, 2) == [200, 300]


@pytest.mark.parametrize('rank', [0, 1, 2])
def test_every_listed_step_is_a_doubling_of_start_or_the_best_step(rank):
    for best in range(50, 2001, 50):
        steps = rule.steps(tent(best, best + 300), rank)
        doublings = [rule.START[rank] * 2 ** k for k in range(12)]
        assert steps == sorted(set(steps)) and steps[-1] == best
        assert steps[:-1] == [s for s in doublings if s < best]
