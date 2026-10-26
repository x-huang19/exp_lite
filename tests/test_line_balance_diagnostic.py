import torch

from scripts.trajectory_line_balance_diagnose import peaks
from src.metrics.paired_scene_evaluator import _match, _runs


def test_plateau_is_one_peak_and_intermediate_peak_cannot_match_two_lines():
    assert peaks([0., 1., 1., 0.]) == [1]
    assert len(_match([1., 3.], [{'center': 2.}], 2.)) == 1


def test_connected_run_can_remove_second_above_threshold_peak_without_nms():
    row = torch.tensor([.1, .85, .81, .9, .1])
    local = [{'center': float(i)} for i in peaks(row.tolist()) if row[i] > .7927]
    assert len(_match([1., 3.], local, .5)) == 2
    assert len(_match([1., 3.], _runs(row, .7927), .5)) == 1


def test_global_matching_conflict_is_not_missing_local_output_peak():
    predictions = [{'center': 2.}, {'center': 7.}]
    assert len(_match([3., 7.], predictions, 1.)) == 2
    global_assignment = _match([2., 3., 7.], predictions, 2.)
    assert 1 not in global_assignment and 2 in global_assignment
