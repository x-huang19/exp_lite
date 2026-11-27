import torch

from src.model.direct_line_query_owner import observable_reports


def labels(hz, truth, valid, intervals, *, real=False, off=False, active=None):
    centers = torch.tensor(hz, dtype=torch.float32)[None, :, None]
    f = torch.tensor(truth, dtype=torch.float64)[None, :, None]
    position = torch.tensor(valid)[None, :, None]
    activity = torch.ones_like(position) if active is None else torch.tensor(active)[None, :, None]
    audited = torch.zeros_like(activity)
    audited[0, 0, 0] = off
    batch = dict(f_hz=f, position_valid=position, position_interval_hz=torch.tensor(
        intervals, dtype=torch.float64)[None, :, None], native_background_unknown=torch.tensor([real]),
        audited_off=audited)
    ids = torch.arange(len(truth))
    assigned = torch.stack((ids * 0, ids, ids))
    result = observable_reports(centers, batch, activity, assigned)
    return [v[0, :, 0].tolist() for v in result]


def test_merged_unknown_and_outside_points_match_scoring_boundaries():
    args = ([190.4, 190.5, 193.5, 193.6], [191, 193], [False, False], [[190.5, 193.5]] * 2)
    pos, neg, owners = labels(*args)
    assert pos == [False] * 4 and owners == [-1] * 4
    assert neg == [True, False, False, True]
    assert labels(*args, real=True)[1] == [False] * 4


def test_scored_pair_single_duplicates_and_shared_candidate():
    pos, neg, owners = labels([191,193,191.25,197], [191,193], [True,True], [[190.5,191.5],[192.5,193.5]])
    assert pos == [True,True,False,False] and neg == [False,False,True,True] and owners == [0,1,0,-1]
    args = ([191,191.6,195], [191], [True], [[190.5,191.5]])
    assert labels(*args) == [[True,False,False], [False,True,True], [0,0,-1]]
    assert labels(*args, real=True)[1] == [False,True,False]
    assert labels([191,192,191.5], [191,192], [True,True], [[190,192],[191,193]])[2] == [0,1,-1]


def test_audited_off_leaves_one_strong_and_unknown_real_background():
    pos, neg, owners = labels([191,193,196,193.2], [191,193], [False,False], [[190.5,193.5]] * 2,
                              active=[False,True], off=True, real=True)
    assert pos == [False,True,False,False] and neg == [True,False,False,True]
    assert owners == [-1,1,-1,1]
    pos, neg, _ = labels([191,193], [191,193], [False,True], [[190,194],[192.5,193.5]])
    assert pos == [False,True] and neg == [False,False]


def test_empty_scene_and_original_frequency_precision():
    assert labels([100,150], [0], [False], [[0,0]], active=[False])[1] == [True,True]
    pos, neg, _ = labels([100.75], [99.999999], [True], [[99,101]])
    assert pos == [False] and neg == [True]
