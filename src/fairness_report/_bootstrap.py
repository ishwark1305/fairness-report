import math

import numpy as np

from fairness_report._metrics import compute_metrics


def bootstrap_replicates(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    n_boot: int,
    random_state=None,
) -> list:
    """Return metric results from group-stratified bootstrap samples."""
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1.")

    rng = np.random.default_rng(random_state)

    # Keep each row's index with its group so every group remains represented.
    group_indices = [np.flatnonzero(sensitive == group) for group in np.unique(sensitive)]
    results = []

    for _ in range(n_boot):
        sampled_indices = []
        for indices in group_indices:
            # Resample inside each group so small groups cannot disappear by chance.
            sampled_indices.append(rng.choice(indices, size=len(indices), replace=True))

        # Join the sampled rows and compute metrics on the resampled arrays.
        indices = np.concatenate(sampled_indices)
        results.append(
            compute_metrics(y_true[indices], y_pred[indices], sensitive[indices])
        )

    return results


def _interval(values: list, confidence: float) -> tuple:
    """Return percentile bounds when at least half of the values are defined."""
    # Remove undefined metric values before finding the percentile bounds.
    valid = [value for value in values if not math.isnan(value)]
    if not valid or len(valid) / len(values) < 0.5:
        return float("nan"), float("nan")

    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(valid, [tail, (1 + confidence) / 2 * 100])
    return float(low), float(high)


def _summary_from_replicates(replicates: list, confidence: float) -> dict:
    """Build intervals for each overall metric from bootstrap results."""
    intervals = {}
    for name in replicates[0]["summary"]:
        # Gather this metric's value from every resampled dataset.
        values = [replicate["summary"][name] for replicate in replicates]
        low, high = _interval(values, confidence)
        intervals[name] = {
            "low": low,
            "high": high,
            "n_valid": sum(not math.isnan(value) for value in values),
        }
    return intervals


def _by_group_from_replicates(replicates: list, confidence: float) -> dict:
    """Build intervals for each metric and each group."""
    intervals = {}
    for metric_name, first_groups in replicates[0]["by_group"].items():
        intervals[metric_name] = {}
        for group in first_groups:
            # Gather this group's rate from every resampled dataset.
            values = [replicate["by_group"][metric_name][group] for replicate in replicates]
            low, high = _interval(values, confidence)
            intervals[metric_name][group] = {
                "low": low,
                "high": high,
                "n_valid": sum(not math.isnan(value) for value in values),
            }
    return intervals


def summary_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    n_boot: int = 1000,
    confidence: float = 0.95,
    random_state=None,
) -> dict:
    """Return bootstrap confidence intervals for the five summary metrics."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be greater than 0 and less than 1.")

    replicates = bootstrap_replicates(
        y_true, y_pred, sensitive, n_boot, random_state=random_state
    )
    return _summary_from_replicates(replicates, confidence)


def bootstrap_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    n_boot: int = 1000,
    confidence: float = 0.95,
    random_state=None,
) -> dict:
    """Return overall and per-group intervals from the same bootstrap samples."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be greater than 0 and less than 1.")

    # Reuse one set of samples so overall and per-group intervals stay in sync.
    replicates = bootstrap_replicates(
        y_true, y_pred, sensitive, n_boot, random_state=random_state
    )
    return {
        "summary": _summary_from_replicates(replicates, confidence),
        "by_group": _by_group_from_replicates(replicates, confidence),
    }
