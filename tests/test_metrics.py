import math

import numpy as np
import pytest

from fairness_report._metrics import (
    _gap,
    disparate_impact_ratio,
    selection_rate_gap,
    selection_rates,
)


def test_selection_rates_and_gap_hand_example():
    y_pred = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    sensitive = np.array(["a"] * 4 + ["b"] * 4)

    rates = selection_rates(y_pred, sensitive)
    assert rates == {"a": 0.5, "b": 0.25}
    assert selection_rate_gap(y_pred, sensitive) == pytest.approx(0.25)


def test_selection_rate_gap_equal_groups():
    y_pred = np.array([1, 0, 1, 0, 1, 0])
    sensitive = np.array(["a", "a", "b", "b", "c", "c"])

    assert selection_rate_gap(y_pred, sensitive) == pytest.approx(0.0)


def test_selection_rate_gap_three_groups():
    # Group 'a': 3/3 = 1.0, Group 'b': 1/2 = 0.5, Group 'c': 0/2 = 0.0 -> gap = 1.0 - 0.0 = 1.0
    y_pred = np.array([1, 1, 1, 1, 0, 0, 0])
    sensitive = np.array(["a", "a", "a", "b", "b", "c", "c"])

    rates = selection_rates(y_pred, sensitive)
    assert list(rates.keys()) == ["a", "b", "c"]
    assert rates == {"a": 1.0, "b": 0.5, "c": 0.0}
    assert selection_rate_gap(y_pred, sensitive) == pytest.approx(1.0)


def test_gap_empty_dict_raises():
    with pytest.raises(ValueError, match="empty"):
        _gap({})


def test_disparate_impact_ratio_hand_example():
    y_pred = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    sensitive = np.array(["a"] * 4 + ["b"] * 4)

    assert disparate_impact_ratio(y_pred, sensitive) == pytest.approx(0.5)


def test_disparate_impact_ratio_equal_rates():
    y_pred = np.array([1, 0, 1, 0])
    sensitive = np.array(["a", "a", "b", "b"])

    assert disparate_impact_ratio(y_pred, sensitive) == pytest.approx(1.0)


def test_disparate_impact_ratio_one_zero_group():
    y_pred = np.array([1, 1, 0, 0])
    sensitive = np.array(["a", "a", "b", "b"])

    assert disparate_impact_ratio(y_pred, sensitive) == pytest.approx(0.0)


def test_disparate_impact_ratio_all_zero_returns_nan():
    y_pred = np.array([0, 0, 0, 0])
    sensitive = np.array(["a", "a", "b", "b"])

    assert math.isnan(disparate_impact_ratio(y_pred, sensitive))


def test_disparate_impact_ratio_three_groups():
    # Rates: 'a' = 2/4 = 0.5, 'b' = 1/4 = 0.25, 'c' = 2/5 = 0.4 -> 0.25 / 0.5 = 0.5
    y_pred = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0])
    sensitive = np.array(["a"] * 4 + ["b"] * 4 + ["c"] * 5)

    assert disparate_impact_ratio(y_pred, sensitive) == pytest.approx(0.5)

