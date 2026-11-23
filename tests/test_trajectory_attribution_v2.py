import numpy as np

from src.data.preprocess.trajectory_attribution import FS, FRAMES, _width
from src.data.preprocess.trajectory_attribution_v2 import LAYERS, ROOTS, parameters, waveform_family_v2


def test_layout_has_each_layer_and_balances_neighbor_side_per_root():
    for root in ROOTS:
        rows = [parameters(root, i) for i in range(48)]
        for layer in LAYERS:
            group = [row for row in rows if row["layer"] == layer]
            assert len(group) == 8
            assert len({row["band"] for row in group}) == 3
            if layer != "isolated":
                assert sum(row["side"] == 1 for row in group) == 4
    assert parameters(ROOTS[0], 0)["center_hz"] != parameters(ROOTS[1], 0)["center_hz"]


def test_sample_waveform_pair_and_window_energy_replay():
    p = next(p for i in range(48) if (p := parameters(ROOTS[0], i))["layer"] == "near"
             and p["recipe"] != "dalian" and p["am_grade"] == "moderate")
    family = {name: (waves, f, bg) for name, waves, f, bg, _, _ in waveform_family_v2(p)}
    assert np.array_equal(family["reference"][0][0], family["swap"][0][0])
    assert np.array_equal(family["reference"][1], family["swap"][1])
    assert np.array_equal(family["reference"][0][1], family["move"][0][1])
    assert np.array_equal(family["reference"][1], family["shape"][1])
    for name, waves, frequency, noise, _, _ in waveform_family_v2(p):
        assert np.array_equal(noise, family[name][2])
        assert np.array_equal(waves, family[name][0])
        assert np.array_equal(frequency, family[name][1])
    start = p["crop_sample"]
    selection = slice(start, start + FRAMES*FS)
    power = [(family[n][0][0][selection].reshape(FRAMES, FS)*np.hanning(FS))**2 for n in ("reference", "shape")]
    assert np.allclose(power[0].sum(1), power[1].sum(1), rtol=1e-10, atol=1e-12)


def test_two_maxima_in_connected_half_power_lobe_have_no_single_width():
    assert np.isnan(_width(np.array([0., .55, 1., .72, .9, .55, 0.]), 1.))
