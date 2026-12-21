import numpy as np
import pandas as pd


def _to_1d_array(value, name: str) -> np.ndarray:
    """Convert a list, numpy array, or pandas Series to a 1-D numpy array."""
    if isinstance(value, pd.Series):
        arr = value.to_numpy()
    else:
        arr = np.asarray(value)

    if arr.ndim != 1:
        raise ValueError(
            f"{name} must be a 1-D array, list, or pandas Series (got {arr.ndim}-D). "
            f"Flatten or select a single column before passing {name}."
        )
    return arr


def validate_inputs(y_true, y_pred, sensitive) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and normalize inputs for fairness auditing.

    Parameters
    ----------
    y_true : list, np.ndarray, or pd.Series
        True binary labels (0/1 or boolean).
    y_pred : list, np.ndarray, or pd.Series
        Hard binary predictions (0/1 or boolean).
    sensitive : list, np.ndarray, or pd.Series
        Group membership labels with at least 2 distinct non-missing groups.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Three 1-D numpy arrays ``(y_true, y_pred, sensitive)`` with
        ``y_true`` and ``y_pred`` cast to integer dtype.
    """
    # Convert lists, numpy arrays, and pandas Series into 1-D numpy arrays.
    y_true_arr = _to_1d_array(y_true, "y_true")
    y_pred_arr = _to_1d_array(y_pred, "y_pred")
    sensitive_arr = _to_1d_array(sensitive, "sensitive")

    # Reject empty inputs because metrics cannot be computed with zero samples.
    n_true, n_pred, n_sens = len(y_true_arr), len(y_pred_arr), len(sensitive_arr)
    if n_true == 0 or n_pred == 0 or n_sens == 0:
        raise ValueError(
            f"Inputs must not be empty (got lengths y_true={n_true}, y_pred={n_pred}, "
            f"sensitive={n_sens}). Provide non-empty inputs with at least one sample per group."
        )

    # Ensure all three inputs have the exact same number of samples.
    if not (n_true == n_pred == n_sens):
        raise ValueError(
            f"Inputs must have the same length (got y_true={n_true}, y_pred={n_pred}, "
            f"sensitive={n_sens}). Ensure all three inputs are aligned and have equal length."
        )

    # Check that y_true contains only 0/1 (or booleans) and cast to integer.
    if not np.all(np.isin(y_true_arr, [0, 1])):
        raise ValueError(
            "y_true must contain only binary 0/1 values (or booleans). "
            "Convert your target labels to 0 and 1 before calling audit()."
        )
    y_true_int = y_true_arr.astype(int)

    # Check that y_pred contains only hard 0/1 predictions (or booleans) and cast to integer.
    if not np.all(np.isin(y_pred_arr, [0, 1])):
        raise ValueError(
            "y_pred must be hard 0/1 predictions. If your model outputs probabilities, "
            "apply a threshold first, e.g. (probs >= 0.5).astype(int)."
        )
    y_pred_int = y_pred_arr.astype(int)

    # Reject missing values (NaN, None, or pandas NA) in the sensitive attribute.
    # Check the original input as well so a list like ["A", np.nan] is caught before
    # numpy coerces np.nan into the string "nan".
    if np.any(pd.isna(sensitive)) or np.any(pd.isna(sensitive_arr)):
        raise ValueError(
            "sensitive contains missing values (NaN or None). "
            "Drop or impute missing values in the sensitive attribute before calling audit()."
        )

    # Require at least two distinct groups so group comparisons are meaningful.
    n_groups = len(np.unique(sensitive_arr))
    if n_groups < 2:
        raise ValueError(
            f"sensitive must contain at least 2 distinct groups (found {n_groups}). "
            "Check that your sensitive attribute is not constant or filtered to a single group."
        )

    return y_true_int, y_pred_int, sensitive_arr
