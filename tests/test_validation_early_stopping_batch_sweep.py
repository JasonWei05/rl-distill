import math

import pytest

from dapo.validation_early_stopping import ValidationEarlyStopping


def tracker(equal=True):
    return ValidationEarlyStopping(metric="score", patience=15, equal_resets_patience=equal)


def test_tie_resets_streak_and_retains_earliest_best():
    stop = tracker()
    stop.observe({"score": 0.5}, step=0)
    for step in range(1, 15):
        assert not stop.observe({"score": 0.4}, step=step)[0]
    assert stop.non_improving_rounds == 14
    assert not stop.observe({"score": 0.5}, step=15)[0]
    assert stop.non_improving_rounds == 0 and stop.best_step == 0
    stop.observe({"score": 0.6}, step=16)
    assert stop.best_score == 0.6 and stop.best_step == 16


def test_fifteenth_below_best_stops_across_checkpoint_resume(tmp_path):
    stop = tracker()
    stop.observe({"score": 0.5}, step=0)
    for step in range(1, 10):
        stop.observe({"score": 0.4}, step=step)
    stop.save(tmp_path)
    resumed = tracker()
    resumed.load(tmp_path)
    assert resumed.non_improving_rounds == 9
    for step in range(10, 15):
        assert not resumed.observe({"score": 0.4}, step=step)[0]
    assert resumed.observe({"score": 0.4}, step=15)[0]
    assert resumed.non_improving_rounds == 15


def test_exact_equality_has_no_near_best_tolerance():
    stop = tracker()
    stop.observe({"score": 0.5}, step=0)
    stop.observe({"score": math.nextafter(0.5, 0.0)}, step=1)
    assert stop.non_improving_rounds == 1


def test_historical_default_and_checkpoint_policy_are_preserved():
    old = tracker(equal=False)
    old.observe({"score": 0.5}, step=0)
    old.observe({"score": 0.5}, step=1)
    assert old.non_improving_rounds == 1
    assert "equal_resets_patience" not in old.state_dict()["config"]
    with pytest.raises(ValueError, match="configuration does not match"):
        tracker().load_state_dict(old.state_dict())


def test_config_flag_and_duplicate_observation():
    stop = ValidationEarlyStopping.from_trainer_config({"early_stopping": {
        "enabled": True, "metric": "score", "patience": 15, "equal_resets_patience": True,
    }})
    stop.observe({"score": 0.5}, step=0)
    stop.observe({"score": 0.4}, step=10)
    _, metrics = stop.observe({"score": 0.5}, step=10)
    assert metrics["trainer/early_stopping/duplicate_observation"] == 1
    assert stop.non_improving_rounds == 1
