"""Tests with expected values worked out by hand.

Every case here is small enough to verify on paper. That is deliberate: a
test whose expected value came out of the code it is testing proves nothing.
"""

import pytest

from src.evaluation import (
    accuracy,
    calibration_bins,
    expected_calibration_error,
    per_class_accuracy,
)


# --- accuracy ---------------------------------------------------------------


def test_accuracy_three_of_four():
    y_true = ["net", "db", "net", "app"]
    y_pred = ["net", "db", "net", "db"]
    assert accuracy(y_true, y_pred) == 0.75


def test_accuracy_all_correct():
    assert accuracy(["a", "b"], ["a", "b"]) == 1.0


def test_accuracy_none_correct():
    assert accuracy(["a", "b"], ["b", "a"]) == 0.0


def test_accuracy_rejects_empty_input():
    with pytest.raises(ValueError):
        accuracy([], [])


def test_accuracy_rejects_length_mismatch():
    with pytest.raises(ValueError):
        accuracy(["a", "b"], ["a"])


# --- calibration ------------------------------------------------------------


def test_ece_certain_and_right_is_zero():
    assert expected_calibration_error([1.0, 1.0], [True, True]) == 0.0


def test_ece_certain_and_wrong_is_one():
    assert expected_calibration_error([1.0, 1.0], [False, False]) == 1.0


def test_ece_unsure_but_honest_is_zero():
    # 50% confident, right half the time: badly informed, perfectly calibrated
    assert expected_calibration_error([0.5, 0.5], [True, False]) == 0.0


def test_ece_overconfident_by_a_known_margin():
    # 90% confident, right half the time -> gap of 0.4 in a single bin
    ece = expected_calibration_error([0.9, 0.9], [True, False])
    assert ece == pytest.approx(0.4)


def test_ece_weights_bins_by_size():
    # bin 9: three predictions, confidence 1.0, all wrong        -> gap 1.0
    # bin 5: one prediction,  confidence 0.5, right              -> gap 0.5
    # weighted: 3/4 * 1.0 + 1/4 * 0.5 = 0.875
    confidences = [1.0, 1.0, 1.0, 0.5]
    correct = [False, False, False, True]
    assert expected_calibration_error(confidences, correct) == pytest.approx(0.875)


def test_calibration_bins_reports_claim_against_reality():
    bins = calibration_bins([0.95, 0.95], [True, False])
    assert len(bins) == 1
    assert bins[0]["n"] == 2
    assert bins[0]["avg_confidence"] == pytest.approx(0.95)
    assert bins[0]["accuracy"] == 0.5


def test_confidence_of_exactly_one_lands_in_the_last_bin():
    bins = calibration_bins([1.0], [True], n_bins=10)
    assert bins[0]["bin"] == 9


def test_calibration_rejects_confidence_outside_range():
    with pytest.raises(ValueError):
        calibration_bins([1.4], [True])


def test_calibration_rejects_empty_input():
    with pytest.raises(ValueError):
        expected_calibration_error([], [])


# --- per class --------------------------------------------------------------


def test_per_class_accuracy_sorts_worst_first():
    y_true = ["card", "card", "pin", "pin"]
    y_pred = ["card", "card", "card", "pin"]
    rows = per_class_accuracy(y_true, y_pred)
    assert rows[0]["label"] == "pin"
    assert rows[0]["accuracy"] == 0.5
    assert rows[1]["label"] == "card"
    assert rows[1]["accuracy"] == 1.0
