import numpy as np
import pytest
import json

from scripts import audit_single_band_scale_development as scale
from scripts.weak_line_single_band import render_single_band, weak_band_powers
from src.data.preprocess.trajectory_attribution import FS


def _parameters():
    return dict(root=26120800, index=0, crop_sample=0, onset_s=60., duration_s=8.,
                fall_s=2., rise_s=2., weak_snr_1hz_db=2., target_band_snr_db=6.,
                neighbor_band_delta_db=3., spacing_hz=2.5, recording=None)


def _waves():
    t = np.arange(272 * FS) / FS
    target = .3 * np.cos(2*np.pi*191*t)
    neighbor = .4 * np.cos(2*np.pi*193.5*t)
    background = np.random.default_rng(17).normal(0., 2., len(t))
    tracks = [np.full_like(t, 191.), np.full_like(t, 193.5)]
    return [target, neighbor], tracks, background


def test_real_background_calibrates_sources_and_preserves_shared_samples(monkeypatch):
    p = _parameters()
    waves, tracks, background = _waves()
    source = background.copy()
    recording = dict(path="toy", encounter="toy", start_sample=0, stop_sample=272*32000, audio_sha256="toy")
    row = dict(group="visible", recording=recording, request=dict(p=p))
    monkeypatch.setattr(scale, "recording_wave", lambda *args: background)
    monkeypatch.setattr(scale, "recovery_family", lambda *args: iter([
        ("reference", waves, tracks, np.ones_like(background)),
    ]))
    cases, gains = scale.family(row)
    converted, frequency, preserved = cases["reference"]
    assert preserved is background
    np.testing.assert_array_equal(background, source)
    np.testing.assert_array_equal(converted[0], waves[0] * gains[0])
    np.testing.assert_array_equal(converted[1], waves[1] * gains[1])
    measured = weak_band_powers(p, converted, frequency, preserved)
    assert measured["same_band_snr_db"] == pytest.approx(6., abs=1e-8)
    assert measured["contrast_db"] == pytest.approx(3., abs=1e-8)


def test_real_zero_injection_keeps_all_background_pixels_unknown():
    p = dict(_parameters(), recording="toy", spacing_hz=None)
    _, _, background = _waves()
    sample = render_single_band(p, [], [], background)
    assert sample["native_background_unknown"]
    assert sample["activity"].shape == (0, 256)
    assert not sample["target"].any()
    assert not sample["valid"].any()


def test_completed_mother_requires_its_unchanged_sample(tmp_path):
    (tmp_path / "rows").mkdir()
    (tmp_path / "samples").mkdir()
    sample = tmp_path / "samples" / "sample.npz"
    sample.write_bytes(b"first")
    row = {"key": "example"}
    result = dict(plan_row=row, sample_file="samples/sample.npz", sample_sha256=scale.sha(sample))
    (tmp_path / "rows" / "example.json").write_text(json.dumps(result))
    assert scale.one(row, tmp_path) == result
    sample.write_bytes(b"changed")
    with pytest.raises(ValueError, match="saved sample"):
        scale.one(row, tmp_path)
