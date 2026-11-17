import torch
from scripts.motion_cache_diagnose import weak_class


def test_exhaustive_weak_miss_classes():
    row = torch.zeros(24)
    assert weak_class(row, .8, 10., 0, [10.], 0) == 'no_above_threshold_near_pixel'
    row[10] = .9
    assert weak_class(row, .8, 10., 0, [10.], 0) == 'matched'
    row[10] = 0
    row[11] = .9
    assert weak_class(row, .8, 10., 0, [11., 10.], 1) == 'candidate_assigned_elsewhere'
    row[8:15] = .85
    row[14] = .99
    assert weak_class(row, .8, 10., 0, [10.], 0) == 'near_pixel_run_peak_outside'
