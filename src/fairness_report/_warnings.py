import numpy as np


# Warn when a metric's denominator has fewer than 30 observations.
SMALL_N = 30
# Treat fewer than 10 observations as especially unreliable.
VERY_SMALL_N = 10


def denominator_counts(y_true: np.ndarray, y_pred: np.ndarray, sensitive: np.ndarray) -> dict:
    """Count the rows used as the denominator for each group rate."""
    counts = {
        "selection_rate": {},
        "tpr": {},
        "fpr": {},
        "precision": {},
    }

    # Visit groups in sorted order so the result is predictable and easy to read.
    for group in np.unique(sensitive):
        mask = sensitive == group
        key = group.item() if isinstance(group, np.generic) else group

        # Selection rate uses everyone in the group as its denominator.
        counts["selection_rate"][key] = int(mask.sum())
        # TPR asks about actual positives, so only those rows are counted.
        counts["tpr"][key] = int(np.sum(mask & (y_true == 1)))
        # FPR asks about actual negatives, so only those rows are counted.
        counts["fpr"][key] = int(np.sum(mask & (y_true == 0)))
        # Precision asks about predicted positives, so count rows predicted as 1.
        counts["precision"][key] = int(np.sum(mask & (y_pred == 1)))

    return counts


def small_sample_warnings(counts: dict) -> list:
    """Explain when a group's rate has too few rows behind it."""
    metric_names = {
        "selection_rate": "selection rate",
        "tpr": "true positive rate",
        "fpr": "false positive rate",
        "precision": "precision",
    }
    descriptions = {
        "selection_rate": "people in group",
        "tpr": "people whose true outcome was positive",
        "fpr": "people whose true outcome was negative",
        "precision": "people the model predicted as positive",
    }
    warnings = []

    # Keep this metric order and sort labels so messages always appear consistently.
    for metric, display_name in metric_names.items():
        for group in sorted(counts[metric]):
            n = counts[metric][group]
            if n == 0:
                level = "undefined"
                message = (
                    f"Group '{group}' has no {descriptions[metric]}, so the "
                    f"{display_name} cannot be computed for it."
                )
            elif n < VERY_SMALL_N:
                level = "very_small"
                message = (
                    f"Only {n} {descriptions[metric]} in group '{group}', so the "
                    f"{display_name} for this group is very unreliable."
                )
            elif n < SMALL_N:
                level = "small"
                message = (
                    f"Only {n} {descriptions[metric]} in group '{group}', so read the "
                    f"{display_name} for this group with caution."
                )
            else:
                continue

            warnings.append(
                {
                    "metric": metric,
                    "group": group,
                    "n": int(n),
                    "level": level,
                    "message": message,
                }
            )

    return warnings
