from scripts.trajectory_position_results import interval


def test_pair_interval_keeps_zero_pairs_and_excludes_only_undefined_errors():
    value = interval([0., 0., 0., 1., None])
    assert value['pairs'] == 4 and value['mean'] == .25
    assert value['ci95'][0] <= .25 <= value['ci95'][1]
    assert interval([0.]*120)['ci95'] == [0., 0.]
    assert interval([None]) == {'pairs': 0, 'mean': None, 'ci95': None}
    assert interval([0., .5, -.5]) == interval([0., .5, -.5])
