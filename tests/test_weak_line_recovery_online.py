from collections import Counter

import numpy as np

from scripts import trajectory_attribution_v2 as renderer
from scripts.weak_line_recovery_train import OnlineMothers, ordered_indices, requests, online_mother
from src.data.preprocess.trajectory_attribution_v2 import waveform_family_v2


def test_v3_online_labels_match_full_renderer():
    p = requests(19117100)[2]
    _, waves, tracks, noise, _, _ = next(waveform_family_v2(p))
    full, *_ = renderer.evaluate_view(p, waves, tracks, noise, 0, None)
    fast, *_ = renderer.evaluate_view(p, waves, tracks, noise, 0, None, diagnostics=False)
    assert full.keys() == fast.keys()
    for key in full:
        np.testing.assert_array_equal(full[key], fast[key])
    samples, first = online_mother(p)
    _, second = online_mother(p)
    assert first == second
    assert len(samples) == 2 and samples[0]["mixture"].shape == (2, 256, 256)
    assert abs(first["snr_1hz_db"]-p["weak_snr_1hz_db"]) < 1e-6


def test_online_seed_and_order_contract():
    dataset = OnlineMothers(400, 2, 19112100)
    order = list(ordered_indices(dataset, 0))
    assert set(order[:400]) == set(range(400))
    assert set(order[400:]) == set(range(400, 800))
    assert order[400:] == list(ordered_indices(dataset, 1))
    group = requests(19112100)
    assert {p["version"] for p in group} == {3}
    assert Counter(p["online_snr_band"] for p in group) == {0: 16, 1: 16, 2: 16}
    assert all(-7 <= p["weak_snr_1hz_db"] <= 6 for p in group)
