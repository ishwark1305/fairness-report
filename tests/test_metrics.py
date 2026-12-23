import math

import numpy as np
import pytest

from fairness_report._metrics import (
    _gap,
    compute_metrics,
    disparate_impact_ratio,
    false_positive_rates,
    fpr_gap,
    precision_gap,
    precisions,
    selection_rate_gap,
    selection_rates,
    tpr_gap,
    true_positive_rates,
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


def test_tpr_hand_example():
    y_true = np.array([1, 1, 0, 0, 1, 1, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 1, 1, 0, 0])
    sensitive = np.array(["a"] * 4 + ["b"] * 4)

    rates = true_positive_rates(y_true, y_pred, sensitive)
    assert rates["a"] == pytest.approx(0.5)
    assert rates["b"] == pytest.approx(2 / 3)
    assert tpr_gap(y_true, y_pred, sensitive) == pytest.approx(1 / 6)


def test_tpr_perfect_predictions():
    y_true = np.array([1, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 0])
    sensitive = np.array(["a", "a", "b", "b", "c", "c"])

    rates = true_positive_rates(y_true, y_pred, sensitive)
    assert rates == {"a": 1.0, "b": 1.0, "c": 1.0}
    assert tpr_gap(y_true, y_pred, sensitive) == pytest.approx(0.0)


def test_tpr_one_group_no_positives_two_groups():
    # Group 'a' has 1/2 TPR; group 'b' has no actual positives -> TPR is nan, gap is nan
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    sensitive = np.array(["a", "a", "b", "b"])

    rates = true_positive_rates(y_true, y_pred, sensitive)
    assert rates["a"] == pytest.approx(0.5)
    assert math.isnan(rates["b"])
    assert math.isnan(tpr_gap(y_true, y_pred, sensitive))


def test_tpr_three_groups_one_no_positives():
    # Group 'a': 1/1 = 1.0, Group 'b': 1/2 = 0.5, Group 'c': 0 positives -> nan
    # Gap uses 'a' and 'b': 1.0 - 0.5 = 0.5
    y_true = np.array([1, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 0])
    sensitive = np.array(["a", "a", "b", "b", "c", "c"])

    rates = true_positive_rates(y_true, y_pred, sensitive)
    assert rates["a"] == pytest.approx(1.0)
    assert rates["b"] == pytest.approx(0.5)
    assert math.isnan(rates["c"])
    assert tpr_gap(y_true, y_pred, sensitive) == pytest.approx(0.5)


def test_gap_ignores_nan_and_all_nan_returns_nan():
    assert _gap({"a": 0.2, "b": float("nan"), "c": 0.7}) == pytest.approx(0.5)
    assert math.isnan(_gap({"a": float("nan"), "b": float("nan")}))
    assert math.isnan(_gap({"a": 0.5, "b": float("nan")}))


def test_fpr_hand_example():
    y_true = np.array([1, 1, 0, 0, 1, 1, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 1, 1, 0, 0])
    sensitive = np.array(["a"] * 4 + ["b"] * 4)

    rates = false_positive_rates(y_true, y_pred, sensitive)
    assert rates["a"] == pytest.approx(0.5)
    assert rates["b"] == pytest.approx(0.0)
    assert fpr_gap(y_true, y_pred, sensitive) == pytest.approx(0.5)


def test_fpr_perfect_predictions():
    y_true = np.array([1, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 0])
    sensitive = np.array(["a", "a", "b", "b", "c", "c"])

    rates = false_positive_rates(y_true, y_pred, sensitive)
    assert rates == {"a": 0.0, "b": 0.0, "c": 0.0}
    assert fpr_gap(y_true, y_pred, sensitive) == pytest.approx(0.0)


def test_fpr_approves_everyone():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 1, 1, 1])
    sensitive = np.array(["a", "a", "b", "b"])

    rates = false_positive_rates(y_true, y_pred, sensitive)
    assert rates == {"a": 1.0, "b": 1.0}
    assert fpr_gap(y_true, y_pred, sensitive) == pytest.approx(0.0)


def test_fpr_one_group_no_negatives_two_groups():
    # Group 'a' has 1/2 FPR; group 'b' has no actual negatives -> FPR is nan, gap is nan
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 0, 1, 0])
    sensitive = np.array(["a", "a", "b", "b"])

    rates = false_positive_rates(y_true, y_pred, sensitive)
    assert rates["a"] == pytest.approx(0.5)
    assert math.isnan(rates["b"])
    assert math.isnan(fpr_gap(y_true, y_pred, sensitive))


def test_precision_hand_example():
    y_true = np.array([1, 1, 0, 0, 1, 1, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 1, 1, 0, 0])
    sensitive = np.array(["a"] * 4 + ["b"] * 4)

    rates = precisions(y_true, y_pred, sensitive)
    assert rates["a"] == pytest.approx(0.5)
    assert rates["b"] == pytest.approx(1.0)
    assert precision_gap(y_true, y_pred, sensitive) == pytest.approx(0.5)


def test_precision_perfect_predictions():
    y_true = np.array([1, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 0])
    sensitive = np.array(["a", "a", "b", "b", "c", "c"])

    rates = precisions(y_true, y_pred, sensitive)
    assert rates == {"a": 1.0, "b": 1.0, "c": 1.0}
    assert precision_gap(y_true, y_pred, sensitive) == pytest.approx(0.0)


def test_precision_one_group_no_predicted_positives_two_groups():
    # Group 'a' has 1/2 precision; group 'b' has no predicted positives -> nan, gap is nan
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 1, 0, 0])
    sensitive = np.array(["a", "a", "b", "b"])

    rates = precisions(y_true, y_pred, sensitive)
    assert rates["a"] == pytest.approx(0.5)
    assert math.isnan(rates["b"])
    assert math.isnan(precision_gap(y_true, y_pred, sensitive))


def test_precision_all_zero_predictions():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([0, 0, 0, 0])
    sensitive = np.array(["a", "a", "b", "b"])

    rates = precisions(y_true, y_pred, sensitive)
    assert math.isnan(rates["a"])
    assert math.isnan(rates["b"])
    assert math.isnan(precision_gap(y_true, y_pred, sensitive))


def test_compute_metrics_hand_example_and_structure():
    y_true = np.array([1, 1, 0, 0, 1, 1, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 1, 1, 0, 0])
    sensitive = np.array(["a"] * 4 + ["b"] * 4)

    result = compute_metrics(y_true, y_pred, sensitive)

    assert set(result.keys()) == {"summary", "by_group"}
    assert set(result["summary"].keys()) == {
        "selection_rate_gap",
        "disparate_impact_ratio",
        "tpr_gap",
        "fpr_gap",
        "precision_gap",
    }
    assert set(result["by_group"].keys()) == {
        "selection_rate",
        "tpr",
        "fpr",
        "precision",
    }

    summary = result["summary"]
    assert summary["selection_rate_gap"] == pytest.approx(0.0)
    assert summary["disparate_impact_ratio"] == pytest.approx(1.0)
    assert summary["tpr_gap"] == pytest.approx(1 / 6)
    assert summary["fpr_gap"] == pytest.approx(0.5)
    assert summary["precision_gap"] == pytest.approx(0.5)





