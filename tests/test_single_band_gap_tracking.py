import numpy as np

from scripts.single_band_gap_tracking import decode_gap, reconnect


CONFIG = dict(max_missing_frames=12, max_extrapolation_error_hz=0.6,
              unmatched_cost_hz=0.7)


def test_empty_and_missing_frames_stay_empty():
    hz = np.full((2, 20), np.nan)
    prob = np.zeros_like(hz)
    assert decode_gap((hz, prob, True), .75, CONFIG).shape == (0, 20)
    hz[0, [0, 1, 9, 10]] = [50, 50.1, 50.9, 51]
    prob[0, [0, 1, 9, 10]] = 1
    result = decode_gap((hz, prob, True), .75, CONFIG)
    assert result.shape == (1, 20)
    assert np.isnan(result[0, 2:9]).all()
    np.testing.assert_allclose(result[0, [0, 1, 9, 10]], hz[0, [0, 1, 9, 10]])


def test_competition_is_one_to_one_and_deterministic():
    tracks = np.full((3, 20), np.nan)
    tracks[0, [0, 1]] = [50, 50]
    tracks[1, [0, 1]] = [50.2, 50.2]
    tracks[2, [8, 9]] = [50.05, 50.05]
    result = reconnect(tracks, CONFIG)
    assert result.shape == (2, 20)
    assert np.isfinite(result[:, 8]).sum() == 1
    np.testing.assert_array_equal(result, reconnect(tracks, CONFIG))
    assert np.count_nonzero(np.isfinite(result)) == np.count_nonzero(np.isfinite(tracks))


def test_exact_tie_uses_one_predecessor_repeatably():
    tracks = np.full((3, 20), np.nan)
    tracks[0, [0, 1]] = [50, 50]
    tracks[1, [0, 1]] = [50, 50]
    tracks[2, [8, 9]] = [50, 50]
    first = reconnect(tracks, CONFIG)
    assert first.shape == (2, 20)
    assert np.isfinite(first[:, 8]).sum() == 1
    np.testing.assert_array_equal(first, reconnect(tracks, CONFIG))
