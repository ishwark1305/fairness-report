import numpy as np

from fairness_report._warnings import denominator_counts, small_sample_warnings


def test_denominator_counts_hand_example():
    y_true = np.array([1, 1, 0, 0, 1, 1, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 1, 1, 0, 0])
    sensitive = np.array(["a"] * 4 + ["b"] * 4)

    counts = denominator_counts(y_true, y_pred, sensitive)

    assert counts == {
        "selection_rate": {"a": 4, "b": 4},
        "tpr": {"a": 2, "b": 3},
        "fpr": {"a": 2, "b": 1},
        "precision": {"a": 2, "b": 2},
    }
    assert all(isinstance(n, int) for metric in counts.values() for n in metric.values())


def test_warning_levels_at_each_count_boundary():
    counts = {
        "selection_rate": {"zero": 0, "five": 5, "nine": 9, "ten": 10, "twenty_nine": 29, "thirty": 30},
        "tpr": {},
        "fpr": {},
        "precision": {},
    }

    warnings = small_sample_warnings(counts)

    levels = {warning["group"]: warning["level"] for warning in warnings}
    assert levels == {
        "zero": "undefined",
        "five": "very_small",
        "nine": "very_small",
        "ten": "small",
        "twenty_nine": "small",
    }
    five_warning = next(warning for warning in warnings if warning["group"] == "five")
    assert "five" in five_warning["message"]
    assert "5" in five_warning["message"]


def test_large_balanced_data_has_no_warnings():
    rng = np.random.default_rng(0)
    sensitive = np.repeat(["a", "b"], 1000)
    y_true = rng.integers(0, 2, size=2000)
    y_pred = rng.integers(0, 2, size=2000)

    counts = denominator_counts(y_true, y_pred, sensitive)

    assert small_sample_warnings(counts) == []


def test_few_actual_positives_warns_for_tpr_only():
    sensitive = np.repeat(["a", "b"], 500)
    y_true = np.zeros(1000, dtype=int)
    y_true[:8] = 1
    y_pred = np.zeros(1000, dtype=int)

    warnings = small_sample_warnings(denominator_counts(y_true, y_pred, sensitive))

    assert any(warning["metric"] == "tpr" and warning["level"] == "very_small" for warning in warnings)
    assert not any(warning["metric"] == "selection_rate" for warning in warnings)
