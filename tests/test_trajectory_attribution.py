import numpy as np

from scripts.trajectory_attribution_pilot import anchored_readout
from src.data.preprocess.trajectory_attribution import (
    FRAMES,
    FS,
    component_reference,
    waveform_family,
)


def test_interventions_change_only_the_intended_component():
    rows = {
        name: (waves, noise, f, event, origin)
        for name, waves, noise, f, event, origin in waveform_family(48, 315.25, 3.0, sigma=0.12)
    }
    (target, neighbor), noise, f, (lo, hi), origin = rows["reference"]
    assert origin > 0
    for waves, other_noise, _, event, tile in rows.values():
        assert np.array_equal(noise, other_noise) and event == (lo, hi) and tile == origin
    for name in ("isolated", "swap"):
        assert np.array_equal(rows[name][0][0], target)
    for name in ("shape", "move"):
        assert np.array_equal(rows[name][0][1], neighbor)
    assert np.array_equal(rows["shape"][2], f) and np.array_equal(rows["swap"][2], f)
    assert np.allclose(abs(rows["move"][2][0, lo:hi] - f[0, lo:hi]), 2.0)
    assert np.all(abs(rows["move"][2][0] - f[1]) >= 2.0)
    assert np.array_equal(rows["swap"][0][1][: 40 * FS], neighbor[: 40 * FS])
    assert np.allclose(rows["swap"][0][1][lo * FS : hi * FS], 10 * neighbor[lo * FS : hi * FS])
    refs = {}
    for name in ("reference", "shape", "move"):
        waves, _, freqs, _, _ = rows[name]
        refs[name] = component_reference(waves[0][lo * FS : hi * FS], freqs[0, lo:hi])
    base, shape = refs["reference"], refs["shape"]
    assert np.allclose(base["energy"], shape["energy"], rtol=1e-10)
    assert np.allclose(shape["q"].sum(1), 1.0)
    assert np.allclose(base["q"], base["h"], atol=0.003)
    assert np.max(abs(np.median(base["width_hz"]) - 1.44)) < 0.02
    assert np.median(shape["width_hz"]) >= 2.0
    assert np.allclose(refs["move"]["q"], base["q"], atol=0.003)
    assert np.allclose(np.median(refs["move"]["width_hz"]), 1.44, atol=0.02)


def test_readout_keeps_anchor_identity_through_neighbor_capture_or_loss():
    truth = np.tile([[101.0], [103.0]], (1, FRAMES))
    peaks = [[101.0] if t < 90 else [103.0] for t in range(FRAMES)]
    report, _ = anchored_readout(peaks, truth, 90, 122)
    assert report["recovery_id"] == "neighbor" and report["b_shift_hz"] == 2.0
    peaks[90:100] = [[] for _ in range(10)]
    report, _ = anchored_readout(peaks, truth, 90, 122)
    assert report["recovery_id"] == "lost" and report["b_shift_hz"] is None
