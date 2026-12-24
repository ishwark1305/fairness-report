import numpy as np
import pandas as pd
import pytest

from fairness_report._validation import validate_inputs


def test_valid_inputs_lists_numpy_series():
    # Lists
    yt, yp, s = validate_inputs([0, 1, 0, 1], [0, 1, 1, 0], ["A", "A", "B", "B"])
    assert isinstance(yt, np.ndarray) and yt.ndim == 1 and np.issubdtype(yt.dtype, np.integer)
    assert isinstance(yp, np.ndarray) and yp.ndim == 1 and np.issubdtype(yp.dtype, np.integer)
    assert isinstance(s, np.ndarray) and s.ndim == 1
    assert np.array_equal(yt, [0, 1, 0, 1])
    assert np.array_equal(yp, [0, 1, 1, 0])
    assert np.array_equal(s, ["A", "A", "B", "B"])

    # Numpy arrays
    yt2, yp2, s2 = validate_inputs(
        np.array([1, 0, 1, 0]),
        np.array([1, 1, 0, 0]),
        np.array([0, 0, 1, 1]),
    )
    assert np.issubdtype(yt2.dtype, np.integer)
    assert np.issubdtype(yp2.dtype, np.integer)
    assert np.array_equal(s2, [0, 0, 1, 1])

    # Pandas Series
    yt3, yp3, s3 = validate_inputs(
        pd.Series([0, 1, 1, 0]),
        pd.Series([0, 0, 1, 0]),
        pd.Series(["group1", "group2", "group1", "group2"]),
    )
    assert isinstance(yt3, np.ndarray) and np.issubdtype(yt3.dtype, np.integer)
    assert isinstance(yp3, np.ndarray) and np.issubdtype(yp3.dtype, np.integer)
    assert isinstance(s3, np.ndarray)


def test_boolean_input_accepted():
    yt, yp, s = validate_inputs(
        [True, False, True, False],
        np.array([False, False, True, True]),
        ["A", "B", "A", "B"],
    )
    assert np.issubdtype(yt.dtype, np.integer)
    assert np.issubdtype(yp.dtype, np.integer)
    assert np.array_equal(yt, [1, 0, 1, 0])
    assert np.array_equal(yp, [0, 0, 1, 1])


def test_length_mismatch():
    with pytest.raises(ValueError, match="3.*4.*2"):
        validate_inputs([0, 1, 0], [0, 1, 0, 1], ["A", "B"])


def test_two_dimensional_input_raises_clear_error():
    with pytest.raises(ValueError, match=r"y_true must be a 1-D array.*2-D"):
        validate_inputs([[0, 1], [0, 1]], [0, 1, 0, 1], ["A", "A", "B", "B"])


def test_empty_input():
    with pytest.raises(ValueError, match="empty"):
        validate_inputs([], [], [])


def test_y_pred_probabilities():
    expected_msg = (
        "y_pred must be hard 0/1 predictions. If your model outputs probabilities, "
        "apply a threshold first, e.g. (probs >= 0.5).astype(int)."
    )
    with pytest.raises(ValueError, match=r"y_pred must be hard 0/1 predictions"):
        validate_inputs([0, 1, 0, 1], [0.7, 0.2, 0.9, 0.1], ["A", "A", "B", "B"])
    try:
        validate_inputs([0, 1, 0, 1], [0.7, 0.2, 0.9, 0.1], ["A", "A", "B", "B"])
    except ValueError as exc:
        assert str(exc) == expected_msg


def test_y_true_invalid_value():
    with pytest.raises(ValueError, match="y_true"):
        validate_inputs([0, 1, 2, 0], [0, 1, 1, 0], ["A", "A", "B", "B"])


def test_nan_in_sensitive():
    with pytest.raises(ValueError, match="missing"):
        validate_inputs([0, 1, 0, 1], [0, 1, 1, 0], ["A", np.nan, "B", "B"])

    with pytest.raises(ValueError, match="missing"):
        validate_inputs([0, 1, 0, 1], [0, 1, 1, 0], ["A", None, "B", "B"])


def test_single_group_in_sensitive():
    with pytest.raises(ValueError, match="at least 2 distinct groups"):
        validate_inputs([0, 1, 0, 1], [0, 1, 1, 0], ["A", "A", "A", "A"])
