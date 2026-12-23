import math

import numpy as np


def _gap(values: dict) -> float:
    """Return the difference between the largest and smallest non-NaN metric values."""
    # Reject empty dictionaries because a range cannot be computed without values.
    if not values:
        raise ValueError("Cannot compute gap from an empty dictionary of group values.")

    # Ignore NaN values because a NaN means that group's rate was undefined (e.g. zero
    # denominator), so it should not poison the comparison among groups that do have data.
    valid = [v for v in values.values() if not math.isnan(v)]

    # Need at least two groups with defined rates to compute a meaningful gap.
    if len(valid) < 2:
        return float("nan")

    # Compute max minus min across valid groups and return as a standard Python float.
    return float(max(valid) - min(valid))


def _rate_given(
    event: np.ndarray,
    condition: np.ndarray,
    sensitive: np.ndarray,
) -> dict:
    """Compute P(event | condition) for each group in sorted order."""
    rates = {}

    # np.unique returns the distinct group labels in sorted order.
    for group in np.unique(sensitive):
        in_group = sensitive == group
        # Count how many samples in this group satisfy the conditioning event.
        cond_in_group = condition & in_group
        denominator = int(cond_in_group.sum())

        # Convert numpy scalar keys (e.g. np.str_) to plain Python values for clean dict keys.
        key = group.item() if isinstance(group, np.generic) else group

        # If the denominator is 0, the conditional rate is undefined, so store NaN.
        if denominator == 0:
            rates[key] = float("nan")
        else:
            numerator = int((event & cond_in_group).sum())
            rates[key] = float(numerator / denominator)

    return rates


def true_positive_rates(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
) -> dict:
    """Compute the true positive rate P(y_pred == 1 | y_true == 1) for each group."""
    return _rate_given(y_pred == 1, y_true == 1, sensitive)


def tpr_gap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
) -> float:
    """Return the difference between the highest and lowest group true positive rates."""
    return _gap(true_positive_rates(y_true, y_pred, sensitive))


def false_positive_rates(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
) -> dict:
    """Compute the false positive rate P(y_pred == 1 | y_true == 0) for each group."""
    # A false positive happens when the true label is negative (0) but the model
    # incorrectly predicts positive (1). FPR is the fraction of actual negatives
    # in each group that received a positive prediction.
    return _rate_given(y_pred == 1, y_true == 0, sensitive)


def fpr_gap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
) -> float:
    """Return the difference between the highest and lowest group false positive rates."""
    return _gap(false_positive_rates(y_true, y_pred, sensitive))


def precisions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
) -> dict:
    """Compute the precision P(y_true == 1 | y_pred == 1) for each group."""
    # Unlike TPR, which conditions on actual positives (y_true == 1), precision
    # conditions on predicted positives (y_pred == 1): among everyone the model
    # approved/flagged in a group, how many were truly positive.
    return _rate_given(y_true == 1, y_pred == 1, sensitive)


def precision_gap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
) -> float:
    """Return the difference between the highest and lowest group precisions."""
    return _gap(precisions(y_true, y_pred, sensitive))


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
) -> dict:
    """Compute all 5 summary fairness metrics and per-group rates.

    Assumes inputs have already been validated as 1-D numpy arrays.
    """
    # Compute overall disparity metrics across groups for the summary section.
    summary = {
        "selection_rate_gap": selection_rate_gap(y_pred, sensitive),
        "disparate_impact_ratio": disparate_impact_ratio(y_pred, sensitive),
        "tpr_gap": tpr_gap(y_true, y_pred, sensitive),
        "fpr_gap": fpr_gap(y_true, y_pred, sensitive),
        "precision_gap": precision_gap(y_true, y_pred, sensitive),
    }

    # Compute the underlying per-group rates so callers can see which group is affected.
    by_group = {
        "selection_rate": selection_rates(y_pred, sensitive),
        "tpr": true_positive_rates(y_true, y_pred, sensitive),
        "fpr": false_positive_rates(y_true, y_pred, sensitive),
        "precision": precisions(y_true, y_pred, sensitive),
    }

    return {
        "summary": summary,
        "by_group": by_group,
    }


def selection_rates(y_pred: np.ndarray, sensitive: np.ndarray) -> dict:
    """Compute the positive prediction rate (y_pred == 1) for each group."""
    rates = {}

    # np.unique returns the distinct group labels in sorted order.
    for group in np.unique(sensitive):
        # Select only the predictions belonging to the current group.
        mask = sensitive == group

        # Convert numpy scalar keys (e.g. np.str_) to plain Python values for clean dict keys.
        key = group.item() if isinstance(group, np.generic) else group

        # The selection rate is the fraction of group members predicted positive (1).
        rates[key] = float(np.mean(y_pred[mask] == 1))

    return rates


def selection_rate_gap(y_pred: np.ndarray, sensitive: np.ndarray) -> float:
    """Return the difference between the highest and lowest group selection rates."""
    return _gap(selection_rates(y_pred, sensitive))


def disparate_impact_ratio(y_pred: np.ndarray, sensitive: np.ndarray) -> float:
    """Return the ratio of the lowest to highest group selection rate."""
    # Compute the selection rate for each group.
    rates = selection_rates(y_pred, sensitive)

    min_rate = min(rates.values())
    max_rate = max(rates.values())

    # If no group has any positive predictions (max_rate == 0), the ratio 0/0 is
    # undefined, so return NaN instead of raising a ZeroDivisionError.
    if max_rate == 0:
        return float("nan")

    return float(min_rate / max_rate)

