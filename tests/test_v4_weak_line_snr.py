import numpy as np
import pytest

from src.data.preprocess.spec_augment import generate_spec_v4_mainline


def test_calibrated_weak_snr_and_paired_source_states():
    options = dict(seed=26111701, snr=-26, fade_frames=(32,), fade_db=(6,),
                   background_boost_db=0, weak_line_snr_1hz_db=-3.0)
    rows = {v: generate_spec_v4_mainline(variant=v, **options) for v in ('A', 'B', 'C', 'D', 'H0')}
    noises = [row[2]['noise_power'] for row in rows.values()]
    assert np.allclose(noises, noises[0], rtol=0, atol=1e-10)
    for variant in ('B', 'C'):
        meta = rows[variant][2]
        target = next(line for line in meta['line_tracks'] if line['role'] == 'target')
        weak = target['weak']
        assert weak.sum() == 32 and target['active'][weak].all()
        # weak_snr_db is per-frame signal/noise: reconstruct the ratio of sums
        # using the deterministic actual noise waveform, as the simulator does.
        from src.data.preprocess.spec_augment import generate_background_noise
        rng = np.random.default_rng(options['seed'] + 503)
        noise = generate_background_noise(256 * 2000, 1.0, rng).reshape(256, 2000)
        weights = np.mean(noise ** 2, axis=1)[weak]
        actual = 10 * np.log10(np.sum(weights * 10 ** (target['weak_snr_db'][weak] / 10)) /
                               (weights.sum() / 1000))
        assert abs(actual - options['weak_line_snr_1hz_db']) < 0.001
    target = next(line for line in rows['D'][2]['line_tracks'] if line['role'] == 'target')
    off = target['true_off']
    assert off.sum() == 32 and not target['active'][off].any()
    assert not rows['H0'][1].any()


def test_calibration_rejects_incompatible_background():
    with pytest.raises(ValueError, match='white noise'):
        generate_spec_v4_mainline(weak_line_snr_1hz_db=0, background_boost_db=6)
