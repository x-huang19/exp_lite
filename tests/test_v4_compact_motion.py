import numpy as np

from src.data.preprocess.line_scene import generate_stateful_track
from src.data.preprocess.spec_augment import generate_spec_v4_mainline


def test_local_bump_is_compact_interior_random_and_bounded():
    peaks = []
    for seed in (1, 2, 3):
        track = generate_stateful_track(256, 100., (2., 254.), np.random.default_rng(seed),
                                       'local_bump', variation_range=(3., 3.))
        changed = np.flatnonzero(np.abs(track-track[0]) > 1e-8)
        assert 28 <= len(changed) <= 62
        assert changed[0] > 0 and changed[-1] < 255
        assert np.allclose(track[:changed[0]], track[0])
        assert np.allclose(track[changed[-1]+1:], track[0])
        assert np.isclose(np.ptp(track), 3.)
        assert np.max(np.abs(np.diff(track))) < .31  # Hz per 1-s frame
        assert np.max(np.abs(np.diff(track, n=2))) < .07
        peaks.append(int(np.argmax(np.abs(track-track[0]))))
    assert len(set(peaks)) > 1


def test_compact_motion_pair_keeps_short_off_and_fixed_background():
    kwargs = dict(seed=33, n_frames=96, num_lines_type='S', track_types={'local_bump': 1.},
                  cluster_config={'enabled': False}, dynamics_version='compact_motion_v1',
                  motion_fade_fraction=1., fade_frames=(2,))
    samples = {v: generate_spec_v4_mainline(variant=v, **kwargs) for v in ('A','B','C','D')}
    metas = [sample[2] for sample in samples.values()]
    assert len({m['fade_start_frame'] for m in metas}) == 1
    assert len({m['noise_seed'] for m in metas}) == 1
    assert len({m['background_power'] for m in metas}) == 1
    for variant in ('B','C','D'):
        _, label, meta = samples[variant]
        tr = next(t for t in meta['line_tracks'] if t['role'] == 'target')
        assert meta['motion_fade_selected']
        a, z = meta['fade_start_frame'], meta['fade_end_frame']
        assert z-a == 2
        assert np.abs(np.diff(tr['f_emit_hz'], prepend=tr['f_emit_hz'][0]))[a:z].max() > 1e-4
        if variant == 'D':
            assert tr['true_off'].sum() == 2
            assert not tr['active'][a:z].any()
        else:
            assert tr['active'][a:z].all() and (tr['amplitude'][a:z] > 0).all()
