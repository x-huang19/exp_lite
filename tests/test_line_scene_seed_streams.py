import numpy as np

from src.data.preprocess.line_scene import make_render_seed, make_scene_seed


def test_scene_seed_is_snr_independent_and_render_seed_is_snr_epoch_specific():
    base = 20260724
    assert make_scene_seed(base, 17) == make_scene_seed(base, 17)
    assert make_render_seed(base, 17, -20, 0) != make_render_seed(base, 17, -22, 0)
    assert make_render_seed(base, 17, -20, 0) != make_render_seed(base, 17, -20, 1)
    assert np.random.default_rng(make_scene_seed(base, 17)).integers(2**31) == np.random.default_rng(make_scene_seed(base, 17)).integers(2**31)
