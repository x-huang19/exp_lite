import torch
from scripts.trajectory_paired_peak_errors import detect_pair


def test_two_peaks_one_to_one_and_errors():
    p=torch.tensor([0.,.8,0.,0.,0.,.9,0.])
    out=detect_pair(p,.5,[1.2,5.1],0,1)
    assert out['both'] and not out['ambiguous']
    assert abs(out['weak_error_hz']-.2)<1e-6
    assert abs(out['neighbor_error_hz']-.1)<1e-6


def test_connected_region_or_overlapping_tolerance():
    merged=torch.tensor([0.,.8,.7,.9,0.])
    assert not detect_pair(merged,.5,[1.,3.],0,1)['both']
    separated=torch.tensor([0.,.8,0.,.9,0.])
    out=detect_pair(separated,.5,[1.,3.],0,1)
    assert out['both'] and out['ambiguous']
