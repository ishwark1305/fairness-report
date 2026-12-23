import math

import numpy as np
import pandas as pd
import pytest

from fairness_report import Report, audit
from fairness_report._metrics import compute_metrics


def _random_data(n=2000):
    rng = np.random.default_rng(0)
    sensitive = rng.choice(["a", "b"], size=n)
    y_true = rng.integers(0, 2, size=n)
    agree = rng.random(size=n) < 0.75
    y_pred = np.where(agree, y_true, 1 - y_true)
    return y_true, y_pred, sensitive


def _assert_nan_safe_equal(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_nan_safe_equal(left[key], right[key])
    elif isinstance(left, float) and math.isnan(left):
        assert isinstance(right, float) and math.isnan(right)
    else:
        assert left == right


def test_public_audit_returns_report():
    report = audit([0, 1, 0, 1], [0, 1, 1, 0], ["a", "a", "b", "b"], n_boot=200)

    assert isinstance(report, Report)


def test_report_metrics_shapes_and_estimates_match_compute_metrics():
    y_true, y_pred, sensitive = _random_data()
    report = audit(y_true, y_pred, sensitive, n_boot=200, random_state=0)
    estimates = compute_metrics(y_true, y_pred, sensitive)

    assert set(report.metrics["summary"]) == {
        "selection_rate_gap",
        "disparate_impact_ratio",
        "tpr_gap",
        "fpr_gap",
        "precision_gap",
    }
    for name, values in report.metrics["summary"].items():
        assert set(values) == {"estimate", "low", "high", "n_valid"}
        assert values["estimate"] == pytest.approx(estimates["summary"][name])

    assert set(report.metrics["by_group"]) == {"selection_rate", "tpr", "fpr", "precision"}
    for metric, groups in report.metrics["by_group"].items():
        assert set(groups) == {"a", "b"}
        for group, values in groups.items():
            assert set(values) == {"estimate", "low", "high", "n_valid", "n"}
            assert values["estimate"] == pytest.approx(estimates["by_group"][metric][group])

    for group, values in report.metrics["by_group"]["selection_rate"].items():
        assert values["low"] <= values["estimate"] <= values["high"]


def test_same_seed_has_same_metrics_and_expected_settings():
    y_true, y_pred, sensitive = _random_data()
    first = audit(y_true, y_pred, sensitive, n_boot=200, confidence=0.9, random_state=8)
    second = audit(y_true, y_pred, sensitive, n_boot=200, confidence=0.9, random_state=8)

    _assert_nan_safe_equal(first.metrics, second.metrics)
    assert first.settings == {
        "n_rows": 2000,
        "groups": ["a", "b"],
        "n_boot": 200,
        "confidence": 0.9,
        "random_state": 8,
    }


def test_accepts_lists_and_pandas_series():
    report = audit(
        pd.Series([0, 1, 0, 1]),
        [0, 1, 1, 0],
        pd.Series(["a", "a", "b", "b"]),
        n_boot=200,
    )

    assert isinstance(report, Report)
    assert report.settings["n_rows"] == 4


def test_invalid_predictions_and_single_group_raise_clear_errors():
    with pytest.raises(ValueError, match="threshold"):
        audit([0, 1], [0.7, 1], ["a", "b"], n_boot=200)
    with pytest.raises(ValueError, match="at least 2 distinct groups"):
        audit([0, 1], [0, 1], ["a", "a"], n_boot=200)


def test_small_data_has_warnings_and_large_balanced_data_does_not():
    small = audit(
        np.array([0, 1] * 6),
        np.array([0, 1] * 6),
        np.array(["a"] * 6 + ["b"] * 6),
        n_boot=200,
        random_state=0,
    )
    y_true, y_pred, sensitive = _random_data()
    large = audit(y_true, y_pred, sensitive, n_boot=200, random_state=0)

    assert small.warnings
    assert large.warnings == []
