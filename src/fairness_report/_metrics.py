import numpy as np


def _gap(values: dict) -> float:
    """Return the difference between the largest and smallest metric values."""
    # Reject empty dictionaries because a range cannot be computed without values.
    if not values:
        raise ValueError("Cannot compute gap from an empty dictionary of group values.")

    # Compute max minus min and return as a standard Python float.
    return float(max(values.values()) - min(values.values()))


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

