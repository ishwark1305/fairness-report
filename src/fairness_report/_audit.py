"""Run a fairness audit and collect estimates, intervals, and warnings.

Example:
    >>> report = audit([0, 1, 0, 1], [0, 1, 1, 0], ["a", "a", "b", "b"], n_boot=200)
    >>> report.metrics["summary"]["tpr_gap"]["estimate"]
"""

from fairness_report._bootstrap import bootstrap_intervals
from fairness_report._metrics import compute_metrics
from fairness_report._report import Report
from fairness_report._validation import validate_inputs
from fairness_report._warnings import denominator_counts, small_sample_warnings


def audit(
    y_true,
    y_pred,
    sensitive,
    *,
    n_boot: int = 1000,
    confidence: float = 0.95,
    random_state=None,
) -> Report:
    """Audit binary predictions across groups and return a ``Report``.

    Example:
        ``report = audit(y_true, y_pred, sensitive, n_boot=200, random_state=0)``
    """
    # First, check the inputs and turn them into consistent one-dimensional arrays.
    y_true_arr, y_pred_arr, sensitive_arr = validate_inputs(y_true, y_pred, sensitive)

    # Calculate the observed metric values from the original data.
    estimates = compute_metrics(y_true_arr, y_pred_arr, sensitive_arr)

    # Calculate summary and group intervals using bootstrap samples.
    intervals = bootstrap_intervals(
        y_true_arr,
        y_pred_arr,
        sensitive_arr,
        n_boot=n_boot,
        confidence=confidence,
        random_state=random_state,
    )

    # Count the rows behind each group's rate and make beginner-friendly warnings.
    counts = denominator_counts(y_true_arr, y_pred_arr, sensitive_arr)
    warnings = small_sample_warnings(counts)

    # Put each summary estimate beside its interval and valid replicate count.
    summary = {}
    for name, estimate in estimates["summary"].items():
        interval = intervals["summary"][name]
        summary[name] = {
            "estimate": estimate,
            "low": interval["low"],
            "high": interval["high"],
            "n_valid": interval["n_valid"],
        }

    # Do the same for each group, also recording its denominator count.
    by_group = {}
    for metric, group_estimates in estimates["by_group"].items():
        by_group[metric] = {}
        for group, estimate in group_estimates.items():
            interval = intervals["by_group"][metric][group]
            by_group[metric][group] = {
                "estimate": estimate,
                "low": interval["low"],
                "high": interval["high"],
                "n_valid": interval["n_valid"],
                "n": counts[metric][group],
            }

    metrics = {"summary": summary, "by_group": by_group}

    # Save the run options and readable, sorted group labels with the results.
    settings = {
        "n_rows": len(y_true_arr),
        "groups": [str(group) for group in sorted(set(sensitive_arr.tolist()))],
        "n_boot": n_boot,
        "confidence": confidence,
        "random_state": random_state,
    }

    # Return all parts together as one report object.
    return Report(settings=settings, metrics=metrics, warnings=warnings)
