import math

import numpy as np
import pytest

from fairness_report._bootstrap import bootstrap_replicates, summary_intervals


def test_same_seed_repeats_intervals_and_different_seed_changes_them():
    rng = np.random.default_rng(4)
    sensitive = np.repeat(["a", "b"], 40)
    y_true = rng.integers(0, 2, size=80)
    y_pred = rng.integers(0, 2, size=80)

    first = summary_intervals(y_true, y_pred, sensitive, n_boot=200, random_state=10)
    repeated = summary_intervals(y_true, y_pred, sensitive, n_boot=200, random_state=10)
    other = summary_intervals(y_true, y_pred, sensitive, n_boot=200, random_state=11)

    assert first == repeated
    assert first != other


def test_bootstrap_replicates_count_and_structure():
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 0])
    sensitive = np.array(["a", "a", "b", "b"])

    results = bootstrap_replicates(y_true, y_pred, sensitive, n_boot=200, random_state=0)

    assert len(results) == 200
    assert all(set(result) == {"summary", "by_group"} for result in results)


def test_small_group_stays_in_every_replicate():
    sensitive = np.array(["a"] * 97 + ["b"] * 3)
    y_true = np.tile([0, 1], 50)
    y_pred = np.tile([0, 1, 1, 0], 25)

    results = bootstrap_replicates(y_true, y_pred, sensitive, n_boot=200, random_state=0)

    assert all(not math.isnan(result["summary"]["selection_rate_gap"]) for result in results)


def test_tpr_interval_width_shrinks_with_more_data():
    rng = np.random.default_rng(0)

    def make_data(n):
        sensitive = rng.choice(["a", "b"], size=n)
        y_true = rng.integers(0, 2, size=n)
        agree = rng.random(size=n) < 0.75
        y_pred = np.where(agree, y_true, 1 - y_true)
        return y_true, y_pred, sensitive

    small = summary_intervals(*make_data(100), n_boot=200, random_state=1)
    large = summary_intervals(*make_data(4000), n_boot=200, random_state=1)
    small_width = small["tpr_gap"]["high"] - small["tpr_gap"]["low"]
    large_width = large["tpr_gap"]["high"] - large["tpr_gap"]["low"]

    assert large_width < small_width


def test_tpr_interval_is_nan_when_one_group_has_no_actual_positives():
    y_true = np.array([1, 0] * 50)
    y_pred = np.array([1, 0] * 50)
    sensitive = np.array(["a"] * 50 + ["b"] * 50)
    y_true[50:] = 0

    result = summary_intervals(y_true, y_pred, sensitive, n_boot=200, random_state=0)

    assert math.isnan(result["tpr_gap"]["low"])
    assert math.isnan(result["tpr_gap"]["high"])
    assert result["tpr_gap"]["n_valid"] == 0


@pytest.mark.parametrize("confidence", [0, 1, 1.5])
def test_invalid_confidence_raises(confidence):
    with pytest.raises(ValueError, match="confidence"):
        summary_intervals(
            np.array([0, 1]),
            np.array([0, 1]),
            np.array(["a", "b"]),
            n_boot=200,
            confidence=confidence,
        )


def test_zero_bootstrap_replicates_raises():
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_replicates(
            np.array([0, 1]), np.array([0, 1]), np.array(["a", "b"]), n_boot=0
        )
