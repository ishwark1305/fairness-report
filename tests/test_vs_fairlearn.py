import numpy as np
import pytest
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_ratio,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import precision_score

from fairness_report._metrics import compute_metrics


def test_compute_metrics_matches_fairlearn():
    rng = np.random.default_rng(0)
    n = 2000

    sensitive = rng.choice(["a", "b", "c"], size=n)
    y_true = rng.integers(0, 2, size=n)
    # Agree with y_true ~75% of the time, flip ~25% of the time.
    agree = rng.random(size=n) < 0.75
    y_pred = np.where(agree, y_true, 1 - y_true)

    ours = compute_metrics(y_true, y_pred, sensitive)["summary"]

    frame = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "tpr": true_positive_rate,
            "fpr": false_positive_rate,
            "precision": precision_score,
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )
    diffs = frame.difference(method="between_groups")
    dp_ratio = demographic_parity_ratio(y_true, y_pred, sensitive_features=sensitive)

    assert ours["selection_rate_gap"] == pytest.approx(diffs["selection_rate"], abs=1e-9)
    assert ours["disparate_impact_ratio"] == pytest.approx(dp_ratio, abs=1e-9)
    assert ours["tpr_gap"] == pytest.approx(diffs["tpr"], abs=1e-9)
    assert ours["fpr_gap"] == pytest.approx(diffs["fpr"], abs=1e-9)
    assert ours["precision_gap"] == pytest.approx(diffs["precision"], abs=1e-9)
