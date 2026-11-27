import numpy as np

from scripts.direct_line_query_far import ReplacedBank
from scripts.direct_line_query_switch import grade_pair
from scripts.weak_line_single_band import render_single_band
from src.data.preprocess.trajectory_attribution import FRAMES, FS


def test_joint_labels_preserve_third_line_when_the_first_pair_shares_a_peak():
    p = dict(crop_sample=0, onset_s=100., duration_s=8., fall_s=2., rise_s=2.,
             spacing_hz=3., recording=None)
    time = (np.arange(FS * FRAMES) + .5) / FS
    noise = np.random.default_rng(42).standard_normal(len(time)) * .04
    for centers, separate in (([100., 103.2, 115.], True), ([100., 100.85, 115.], False)):
        waves = [a * np.cos(2*np.pi*f*time) for f, a in zip(centers, [.5, .95, .75])]
        tracks = [np.full_like(time, f) for f in centers]
        sample = render_single_band(p, waves, tracks, noise, joint=True)
        visible = sample["position_valid"]
        assert sample["activity"].all() and visible[2].all()
        if separate:
            assert visible.all()
            legacy = render_single_band(p, waves, tracks, noise)
            np.testing.assert_array_equal(sample["mixture"], legacy["mixture"])
        else:
            assert (visible[:2].sum(axis=0) <= 1).all()
            unresolved = ~visible
            low = sample["position_interval_hz"][..., 0]
            assert (low[unresolved] <= sample["f_hz"][unresolved] - .75).all()


def test_switch_credits_a_surviving_third_source_before_counting_weak_residue():
    truth = np.array([[100.], [102.], [99.3]])
    on = np.ones_like(truth, dtype=bool)
    off = on.copy()
    off[0] = False
    result = grade_pair(truth, truth[1:], truth, [0], on_valid=on, off_valid=off)
    assert result[0]["success"] and not result[0]["off_weak_extra"]
    result = grade_pair(truth, truth, truth, [0], on_valid=on, off_valid=off)
    assert result[0]["off_weak_extra"]
    assert grade_pair(truth[:2], truth[1:], truth[:2], [0])[0]["off_weak_extra"]


def test_far_feature_rows_replace_without_reordering_or_writing_the_reference():
    original = np.arange(12, dtype=np.float16).reshape(4, 3)
    replacements = np.array([[7, 8, 9], [np.nan, -1, -1]], dtype=np.float16)
    bank = ReplacedBank(original, replacements, [3, 1])
    np.testing.assert_array_equal(bank[0], original[0])
    np.testing.assert_array_equal(bank[[3, 0, 1, 3]], np.stack(
        [replacements[0], original[0], replacements[1], replacements[0]]))
    np.testing.assert_array_equal(original, np.arange(12, dtype=np.float16).reshape(4, 3))
