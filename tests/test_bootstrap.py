import math

import numpy as np
import pytest

from fairness_report._bootstrap import (
    bootstrap_intervals,
    bootstrap_replicates,
    summary_intervals,
)
from fairness_report._metrics import compute_metrics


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


def test_bootstrap_intervals_structure():
    y_true = np.array([0, 1, 0, 1] * 25)
    y_pred = np.array([0, 1, 1, 0] * 25)
    sensitive = np.repeat(["a", "b"], 50)

    result = bootstrap_intervals(y_true, y_pred, sensitive, n_boot=200, random_state=0)

    assert set(result) == {"summary", "by_group"}
    assert set(result["by_group"]) == {"selection_rate", "tpr", "fpr", "precision"}
    for metric in result["by_group"].values():
        assert set(metric) == {"a", "b"}
        assert all(set(group_interval) == {"low", "high", "n_valid"} for group_interval in metric.values())


def test_bootstrap_summary_matches_summary_intervals_with_same_seed():
    rng = np.random.default_rng(2)
    sensitive = rng.choice(["a", "b"], size=200)
    y_true = rng.integers(0, 2, size=200)
    y_pred = rng.integers(0, 2, size=200)

    combined = bootstrap_intervals(y_true, y_pred, sensitive, n_boot=200, random_state=7)
    summary = summary_intervals(y_true, y_pred, sensitive, n_boot=200, random_state=7)

    for name in summary:
        for field in ("low", "high"):
            if math.isnan(summary[name][field]):
                assert math.isnan(combined["summary"][name][field])
            else:
                assert combined["summary"][name][field] == summary[name][field]
        assert combined["summary"][name]["n_valid"] == summary[name]["n_valid"]


def test_group_selection_rate_estimates_are_inside_intervals():
    rng = np.random.default_rng(0)
    n = 2000
    sensitive = rng.choice(["a", "b"], size=n)
    y_true = rng.integers(0, 2, size=n)
    agree = rng.random(size=n) < 0.75
    y_pred = np.where(agree, y_true, 1 - y_true)

    intervals = bootstrap_intervals(y_true, y_pred, sensitive, n_boot=200, random_state=0)
    estimates = compute_metrics(y_true, y_pred, sensitive)["by_group"]["selection_rate"]

    for group, estimate in estimates.items():
        group_interval = intervals["by_group"]["selection_rate"][group]
        assert group_interval["low"] <= estimate <= group_interval["high"]


def test_small_group_selection_rate_interval_is_wider():
    rng = np.random.default_rng(0)
    sensitive = np.array(["a"] * 1980 + ["b"] * 20)
    y_true = rng.integers(0, 2, size=2000)
    y_pred = rng.integers(0, 2, size=2000)

    intervals = bootstrap_intervals(y_true, y_pred, sensitive, n_boot=200, random_state=0)
    rates = intervals["by_group"]["selection_rate"]
    width_a = rates["a"]["high"] - rates["a"]["low"]
    width_b = rates["b"]["high"] - rates["b"]["low"]

    assert width_b > width_a


def test_group_tpr_is_nan_when_group_has_no_actual_positives():
    rng = np.random.default_rng(0)
    sensitive = np.array(["a"] * 100 + ["b"] * 100)
    y_true = rng.integers(0, 2, size=200)
    y_true[100:] = 0
    y_pred = rng.integers(0, 2, size=200)

    intervals = bootstrap_intervals(y_true, y_pred, sensitive, n_boot=200, random_state=0)

    assert math.isnan(intervals["by_group"]["tpr"]["b"]["low"])
    assert math.isnan(intervals["by_group"]["tpr"]["b"]["high"])


def test_by_group_intervals_are_reproducible_and_invalid_confidence_raises():
    rng = np.random.default_rng(3)
    sensitive = rng.choice(["a", "b"], size=200)
    y_true = rng.integers(0, 2, size=200)
    y_pred = rng.integers(0, 2, size=200)

    first = bootstrap_intervals(y_true, y_pred, sensitive, n_boot=200, random_state=9)
    second = bootstrap_intervals(y_true, y_pred, sensitive, n_boot=200, random_state=9)

    for metric_name, groups in first["by_group"].items():
        for group, values in groups.items():
            repeated = second["by_group"][metric_name][group]
            for field in ("low", "high"):
                if math.isnan(values[field]):
                    assert math.isnan(repeated[field])
                else:
                    assert values[field] == repeated[field]
            assert values["n_valid"] == repeated["n_valid"]

    with pytest.raises(ValueError, match="confidence"):
        bootstrap_intervals(y_true, y_pred, sensitive, n_boot=200, confidence=1.5)
