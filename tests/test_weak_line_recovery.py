import numpy as np
import pytest

from src.metrics.weak_line_recovery import recovery_outcome


@pytest.mark.parametrize(("after", "outcome"), [
    ([101.1, 101.0], "correct"),
    ([102.9, 103.0], "wrong_neighbor"),
    ([np.nan, np.nan], "lost"),
    ([101.0, 103.0], "abstain"),
    ([101.0, np.nan], "abstain"),
])
def test_recovery_scores_the_pre_valley_id(after, outcome):
    truth = np.array([[101.] * 6, [103.] * 6])
    valid = np.ones_like(truth, dtype=bool)
    tracks = np.array([[101., 101.1, np.nan, np.nan, *after],
                       [np.nan, np.nan, np.nan, np.nan, 101., 101.]])
    result = recovery_outcome(truth, valid, np.arange(6), 2., 4., tracks)
    assert result == dict(outcome=outcome, before=[0, 1], after=[4, 5], prediction_row=0)


def test_recovery_separates_truth_missing_from_prediction_abstention():
    truth = np.array([[101.] * 6, [102.] * 6])
    valid = np.ones_like(truth, dtype=bool)
    tracks = np.array([[101.5, 101.5, np.nan, np.nan, 101., 101.]])
    assert recovery_outcome(truth, valid, np.arange(6), 2., 4., tracks)["outcome"] == "abstain"
    valid[0, 5] = False
    assert recovery_outcome(truth, valid, np.arange(6), 2., 4., tracks)["outcome"] == "truth_undecidable"
    valid[0, 5] = True
    assert recovery_outcome(truth, valid, np.arange(6), 2., 4., tracks[:0])["outcome"] == "lost"


def test_recovery_keeps_predicted_intervals_in_abstention():
    truth = np.array([[101.] * 6, [103.] * 6])
    tracks = np.array([[101., 101., np.nan, np.nan, np.nan, np.nan]])
    intervals = np.full((1, 6, 2), np.nan)
    intervals[0, 4] = (100.5, 102.5)
    valid = np.ones_like(truth, dtype=bool)
    result = recovery_outcome(truth, valid, np.arange(6), 2., 4., tracks, intervals)
    assert result["outcome"] == "abstain"
