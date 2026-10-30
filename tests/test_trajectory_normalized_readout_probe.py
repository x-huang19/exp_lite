import torch

from scripts.trajectory_normalized_readout_probe import shape_info


def meta(target, neighbor):
    def track(component_id, role, frequency):
        return {'component_id': component_id, 'role': role, 'f_emit_hz': [frequency],
                'active': [True], 'unknown': [False], 'boundary': [False]}
    return {'target_component_id': 0, 'frequency_origin_hz': 0,
            'line_tracks': [track(0, 'target', target), track(1, 'background_neighbor', neighbor)]}


def test_two_peaks_can_share_one_threshold_run():
    p = torch.tensor([0., 0., .8, .6, .9, 0., 0.])
    result = shape_info(p, meta(2., 4.), 0, .5)
    assert result['shape_two'] and result['above_two'] and result['same_run']
    assert not result['separate_runs'] and not result['one_to_one_both']


def test_distinct_runs_with_cross_tolerance_remain_ambiguous():
    p = torch.tensor([0., 0., .8, 0., .9, 0., 0.])
    result = shape_info(p, meta(2., 4.), 0, .5)
    assert result['shape_two'] and result['separate_runs'] and result['one_to_one_both']
    assert result['target_ambiguous'] and not result['both_confirmed']


def test_strict_threshold_and_far_separate_truths():
    p = torch.tensor([0., .9, 0., 0., 0., .5, 0., 0.])
    result = shape_info(p, meta(1., 5.), 0, .5)
    assert result['shape_two'] and not result['above_two'] and not result['one_to_one_both']
    p[5] = .9
    assert shape_info(p, meta(1., 5.), 0, .5)['both_confirmed']
