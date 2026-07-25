import numpy as np

from scripts.verify_freq_line_new_dataset import compute_min_gap


def test_compute_min_gap_uses_full_trajectory():
    tracks = np.asarray([[10.0, 12.0, 11.0], [12.0, 14.0, 13.0], [17.0, 15.0, 16.0]])
    assert compute_min_gap(tracks) == 1.0
