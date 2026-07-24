import numpy as np

from src.data.preprocess.line_scene import SimLine
from src.data.preprocess.line_targets import (
    build_line_targets,
    build_observability_valid_mask,
    build_valid_mask,
)


def test_observed_and_latent_masks_are_distinct_when_track_is_shifted():
    latent = np.full(4, 10.0)
    observed = np.full(4, 11.0)
    line = SimLine(0, 0, latent, observed, np.ones(4), np.ones(4), np.ones(4))
    observed_mask, latent_mask = build_line_targets([line], 4, 32)
    assert observed_mask[:, 11].all() and latent_mask[:, 10].all()
    assert not observed_mask[:, 10].any()


def test_time_mask_only_invalidates_supervision():
    valid = build_valid_mask(8, 4, time_mask=(2, 5))
    assert valid[2:5].sum() == 0
    assert valid[:2].sum() > 0 and valid[5:].sum() > 0


def test_latent_but_unobserved_pixels_are_not_negative_supervision():
    observed = np.zeros((2, 8), dtype=np.float32)
    latent = np.zeros_like(observed)
    observed[0, 3] = 1.0
    latent[0, 3] = 1.0
    latent[1, 4] = 1.0
    valid = build_observability_valid_mask(observed, latent)
    assert valid[0, 3] == 1.0
    assert valid[1, 4] == 0.0
    assert valid[0, 0] == 1.0
