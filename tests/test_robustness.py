import math
import re

import numpy as np
import pandas as pd
import pytest

from fairness_report import audit


def _assert_metrics_equal(left, right):
    """Compare nested metric dictionaries while treating two NaNs as equal."""
    assert left.keys() == right.keys()
    for key in left:
        left_value = left[key]
        right_value = right[key]
        if isinstance(left_value, dict):
            _assert_metrics_equal(left_value, right_value)
        elif isinstance(left_value, (float, np.floating)):
            if math.isnan(left_value):
                assert math.isnan(right_value)
            else:
                assert left_value == pytest.approx(right_value)
        else:
            assert left_value == right_value


def _data(n=80):
    rng = np.random.default_rng(13)
    sensitive = rng.choice(["a", "b"], size=n)
    y_true = rng.integers(0, 2, size=n)
    y_pred = rng.integers(0, 2, size=n)
    return y_true, y_pred, sensitive


def test_integer_group_labels_render_as_text():
    report = audit([0, 1, 0, 1], [0, 1, 1, 0], [0, 0, 1, 1], n_boot=100, random_state=4)

    assert "Group '0'" in report.to_markdown()
    assert "Group '1'" in report.to_markdown()


def test_boolean_group_labels_work():
    report = audit([0, 1, 0, 1], [0, 1, 1, 0], [False, False, True, True], n_boot=100, random_state=4)

    assert report.settings["groups"] == ["False", "True"]


def test_categorical_sensitive_ignores_unused_category():
    sensitive = pd.Series(pd.Categorical(["a"] * 30 + ["b"] * 30, categories=["a", "b", "unused"]))

    report = audit([0, 1] * 30, [0, 1] * 30, sensitive, n_boot=100, random_state=4)

    assert report.settings["groups"] == ["a", "b"]


def test_shuffled_series_indexes_keep_positional_matching():
    y_true, y_pred, sensitive = _data()
    index = np.random.default_rng(9).permutation(len(y_true))
    indexed = audit(
        pd.Series(y_true, index=index),
        y_pred,
        pd.Series(sensitive, index=index),
        n_boot=100,
        random_state=4,
    )
    plain = audit(y_true.tolist(), y_pred.tolist(), sensitive.tolist(), n_boot=100, random_state=4)

    _assert_metrics_equal(indexed.metrics, plain.metrics)


def test_float_binary_labels_match_integer_labels():
    y_true, y_pred, sensitive = _data()
    integer_report = audit(y_true, y_pred, sensitive, n_boot=100, random_state=4)
    float_report = audit(y_true.astype(float), y_pred.astype(float), sensitive, n_boot=100, random_state=4)

    _assert_metrics_equal(float_report.metrics, integer_report.metrics)


@pytest.mark.parametrize(
    "y_true",
    [
        ["0", "1", "0", "1"],
        [0.0, float("nan"), 0.0, 1.0],
    ],
)
def test_string_and_nan_true_labels_raise_value_error(y_true):
    with pytest.raises(ValueError):
        audit(y_true, [0, 1, 1, 0], ["a", "a", "b", "b"], n_boot=100, random_state=4)


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
def test_missing_sensitive_values_raise_value_error(missing):
    sensitive = np.array(["a", "a", "b", missing], dtype=object)

    with pytest.raises(ValueError):
        audit([0, 1, 0, 1], [0, 1, 1, 0], sensitive, n_boot=100, random_state=4)


@pytest.mark.parametrize("n_groups", [3, 12])
def test_three_and_twelve_groups_are_all_rendered(n_groups):
    group_labels = [f"g{number}" for number in range(n_groups)]
    sensitive = np.repeat(group_labels, 4)
    y_true = np.tile([0, 1, 0, 1], n_groups)
    y_pred = np.tile([0, 1, 1, 0], n_groups)

    report = audit(y_true, y_pred, sensitive, n_boot=100, random_state=4)
    markdown = report.to_markdown()

    for group in group_labels:
        assert f"Group '{group}'" in markdown


def test_tiny_dataset_warns_and_rendering_has_no_nan_or_inf():
    report = audit([0, 1, 0, 1], [0, 1, 1, 0], ["a", "a", "b", "b"], n_boot=100, random_state=4)

    assert report.warnings
    assert re.search(r"\bnan\b|\binf\b", report.to_markdown(), flags=re.IGNORECASE) is None


def test_group_with_exactly_one_row_works():
    sensitive = ["a"] * 29 + ["b"]
    y_true = [0, 1] * 15
    y_pred = [0, 1] * 15

    report = audit(y_true, y_pred, sensitive, n_boot=100, random_state=4)

    assert report.settings["groups"] == ["a", "b"]


def test_all_true_positive_labels_render_undefined_fpr_without_nan_or_inf():
    report = audit(
        [1] * 20,
        [0, 1] * 10,
        ["a"] * 10 + ["b"] * 10,
        n_boot=100,
        random_state=4,
    )
    markdown = report.to_markdown()

    assert "## False positive rate" in markdown
    fpr_section = markdown.split("## False positive rate", 1)[1].split("## Precision", 1)[0]
    assert "cannot be computed" in fpr_section
    assert re.search(r"\bnan\b|\binf\b", markdown, flags=re.IGNORECASE) is None


def test_all_zero_predictions_render_undefined_disparate_impact_ratio():
    report = audit(
        [0, 1] * 10,
        [0] * 20,
        ["a"] * 10 + ["b"] * 10,
        n_boot=100,
        random_state=4,
    )
    markdown = report.to_markdown()

    assert "Disparate impact ratio: cannot be computed" in markdown
    assert re.search(r"\bnan\b|\binf\b", markdown, flags=re.IGNORECASE) is None


def test_audit_does_not_mutate_numpy_or_pandas_inputs():
    y_true = np.array([0, 1, 0, 1] * 10)
    y_pred = np.array([0, 1, 1, 0] * 10)
    sensitive = pd.Series(["a", "a", "b", "b"] * 10)
    y_true_before = y_true.copy()
    y_pred_before = y_pred.copy()
    sensitive_before = sensitive.copy(deep=True)

    audit(y_true, y_pred, sensitive, n_boot=100, random_state=4)

    np.testing.assert_array_equal(y_true, y_true_before)
    np.testing.assert_array_equal(y_pred, y_pred_before)
    pd.testing.assert_series_equal(sensitive, sensitive_before)


def test_one_bootstrap_replicate_works():
    report = audit([0, 1, 0, 1], [0, 1, 1, 0], ["a", "a", "b", "b"], n_boot=1, random_state=4)

    assert report.settings["n_boot"] == 1


def test_lists_arrays_and_series_give_identical_metrics():
    y_true, y_pred, sensitive = _data()
    from_lists = audit(y_true.tolist(), y_pred.tolist(), sensitive.tolist(), n_boot=100, random_state=4)
    from_arrays = audit(y_true, y_pred, sensitive, n_boot=100, random_state=4)
    from_series = audit(
        pd.Series(y_true), pd.Series(y_pred), pd.Series(sensitive), n_boot=100, random_state=4
    )

    _assert_metrics_equal(from_lists.metrics, from_arrays.metrics)
    _assert_metrics_equal(from_lists.metrics, from_series.metrics)
