import json

import numpy as np
import pytest

from scripts.single_band_frame_detection import prepare, score_scene
from scripts.single_band_scale_train_data import render
from scripts.weak_line_single_band import render_single_band
from src.data.preprocess.native_background import (
    FRAMES, FS, apply_native_overlap, eligible_pair, native_overlap, native_support, persistent_peaks,
)


def test_native_half_power_support_and_intermittent_frames():
    spec = np.ones((FRAMES, 310))
    spec[20:23, 191:193] = [10, 9]
    spec[80, 281] = 10
    support = native_support(spec)
    tracks = np.tile([[192.8], [195.], [281.]], (1, FRAMES))
    overlap = native_overlap(tracks, support)
    assert np.flatnonzero(overlap[0]).tolist() == [20, 21, 22]
    assert not overlap[1].any() and np.flatnonzero(overlap[2]).tolist() == [80]
    assert support[0][persistent_peaks(support)].tolist() == [21]
    assert native_overlap(tracks[:0], support).shape == (0, FRAMES)


def test_injection_coincides_with_existing_tone_preserves_waveform_and_physical_truth():
    time = (np.arange(FRAMES * FS) + .5) / FS
    tone = np.sin(2 * np.pi * 191.2 * time)
    track = np.full_like(tone, 191.2)
    p = dict(crop_sample=0, onset_s=100., duration_s=8., fall_s=2., rise_s=2.,
             recording="example", spacing_hz=None)
    old = render_single_band(p, [.5 * tone], [track], tone)
    new = render_single_band(p, [.5 * tone], [track], tone, native_aware=True)
    for name in ("mixture", "f_hz", "activity", "physical_id", "h", "q", "shape_valid"):
        np.testing.assert_array_equal(old[name], new[name])
    assert old["position_valid"].all() and new["native_overlap"].all()
    assert not new["position_valid"].any() and not new["attribution_valid"].any()
    assert not new["valid"].any() and np.isnan(new["mixture_peak_hz"]).all()


def test_switch_checks_both_views_both_lanes_and_shared_pre_anchors():
    original = [100, 101, 102, 103]
    pos = np.ones((2, FRAMES), dtype=bool)
    on = dict(native_overlap=~pos.copy(), attribution_valid=pos.copy())
    off = dict(native_overlap=~pos.copy(), attribution_valid=pos.copy())
    on["native_overlap"][1, 101] = True
    off["native_overlap"][0, 102] = True
    before = np.arange(FRAMES) < 3
    on["native_overlap"][0, 2] = True
    assert eligible_pair(on, off, original, before) == dict(frames=[100, 103], anchors_before=[0, 1])
    off["native_overlap"][1, 1] = True
    assert not eligible_pair(on, off, original, before)["frames"]


def test_weak_scoring_retains_a_clear_source_when_only_its_neighbor_is_contested():
    activity = np.ones((2, FRAMES), dtype=bool)
    f = np.tile([[191.], [194.]], (1, FRAMES))
    overlap = np.zeros_like(activity)
    overlap[0, 60], overlap[1, 61] = True, True
    item = dict(activity=activity, f_hz=f, position_valid=activity.copy(), native_background_unknown=True,
                position_interval_hz=f[..., None] + [-.5, .5])
    item = apply_native_overlap(item, overlap)
    record = dict(key="pair", background="real", request=dict(line_count=2, group="natural"),
                  event=dict(visible=[60, 61]))
    hz = np.vstack((f, f[0] + .1))
    result = score_scene(prepare(record, item, hz, np.ones_like(hz)), .5)
    assert result["weak_points"] == result["weak_hit"] == 1
    assert result["fp"] == 0 and item["position_valid"][1, 60]


def test_native_bulk_render_rejects_a_legacy_resume_ledger(tmp_path):
    row = {"key": "same-mother"}
    folder = tmp_path / "rows"
    folder.mkdir()
    receipt = folder / "same-mother.json"
    receipt.write_text(json.dumps({"plan_row": row, "views": []}))
    with pytest.raises(ValueError, match="resume request differs"):
        render(row, tmp_path, native_aware=True)
