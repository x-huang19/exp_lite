import numpy as np

from scripts.audit_single_band_recovery_recipe import GRID, peak_groups
from scripts.single_band_recovery_recipe import near_requests, recovery_family, render_condition, scene_requests
from scripts.weak_line_single_band import single_band_family, weak_band_powers


def test_merged_group_requires_a_bright_peak_and_counts_a_resolved_valley():
    row = np.ones_like(GRID)
    peaks = [np.searchsorted(GRID, hz) for hz in (191., 193.)]
    assert peak_groups(row, (191., 193.)) == 0
    row[peaks[0]] = 25
    assert peak_groups(row, (191., 193.)) == 1
    row[peaks[1]] = 20
    assert peak_groups(row, (191., 193.)) == 2
    row[peaks[0] + 1:peaks[1]] = 16
    assert peak_groups(row, (191., 193.)) == 1


def test_source_calibration_preserves_background_and_target_in_neighbor_controls():
    req = next(r for r in near_requests("recipe_test", [26112201]) if r["group"] == "visible")
    original_background = next(single_band_family(req["original"]))[-1]
    p = req["p"]
    family = recovery_family(req, far_spacing_hz=8., include_h0=True)
    _, waves, tracks, bg = next(family)
    np.testing.assert_array_equal(original_background, bg)
    stats = weak_band_powers(p, waves, tracks, bg)
    np.testing.assert_allclose([stats["same_band_snr_db"], stats["contrast_db"]],
                               [p["target_band_snr_db"], p["neighbor_band_delta_db"]], atol=1e-8)
    checked = set()
    for kind, changed, freq, background in family:
        assert background is bg
        if kind in ("isolated", "far", "swap"):
            np.testing.assert_array_equal(changed[0], waves[0])
            np.testing.assert_array_equal(freq[0], tracks[0])
            checked.add(kind)
        if kind == "background":
            assert not changed and not freq
    assert checked == {"isolated", "far", "swap"}


def test_variable_counts_replay_and_core_controls_preserve_extra_ids():
    plans = list(scene_requests("test", [26112301, 26112302]))
    assert plans == list(scene_requests("test", [26112301])) + list(scene_requests("test", [26112302]))
    assert sorted(r["line_count"] for r in plans[:12]) == [0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4]
    assert [r["line_count"] for r in plans[:12]] != [r["line_count"] for r in plans[12:]]
    req = next(r for r in plans if r["line_count"] == 4)
    family = recovery_family(req, include_h0=True, far_spacing_hz=10.)
    _, waves, freq, bg = next(family)
    for label, changed, frequencies, background in family:
        assert background is bg
        if changed is None or label == "background":
            continue
        assert len(changed) == (3 if label == "without_neighbor" else 4)
        for j in (-1, -2):
            assert changed[j] is waves[j] and frequencies[j] is freq[j]
        if label == "without_neighbor":
            result = render_condition(req, label, changed, frequencies, background)
            np.testing.assert_array_equal(result["physical_id"], [0, 2, 3])
    zero = next(r for r in plans if r["line_count"] == 0)
    empty = render_condition(zero, *next(recovery_family(zero)), check_clean=True)
    assert empty["activity"].shape == (0, 256) and empty["q"].shape == (0, 256, 17)
    assert empty["mixture_peak_hz"].shape == empty["clean_position_valid"].shape == (0, 256)
    assert empty["valid"].all() and not empty["target"].any()
