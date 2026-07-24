import random

import numpy as np
import torch

from src.data.preprocess.spec_augment import SpectralTimeMaskingAugment
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate, SimulateConfig


def test_time_mask_returns_binary_observation_mask():
    random.seed(7)
    augment = SpectralTimeMaskingAugment("time", masking_length=2, masking_value=0.0)
    spec = torch.ones(1, 6, 4)
    masked, valid = augment.process_with_valid_mask(spec)
    assert masked.shape == valid.shape == spec.shape
    assert set(valid.unique().tolist()).issubset({0.0, 1.0})
    assert valid.sum().item() == 16
    assert torch.equal(masked[valid == 1], spec[valid == 1])
    assert torch.all(masked[valid == 0] == 0)


def test_zero_length_time_mask_keeps_all_pixels_observed():
    augment = SpectralTimeMaskingAugment("time", masking_length=0)
    spec = torch.randn(1, 4, 3)
    masked, valid = augment.process_with_valid_mask(spec)
    assert torch.equal(masked, spec)
    assert torch.equal(valid, torch.ones_like(spec))


def test_time_mask_accepts_explicit_rng_without_global_state():
    augment = SpectralTimeMaskingAugment("time", masking_length=2, masking_value=0.0)
    spec = torch.ones(1, 8, 2)
    first, first_valid = augment.process_with_valid_mask(
        spec, rng=np.random.default_rng(123)
    )
    second, second_valid = augment.process_with_valid_mask(
        spec, rng=np.random.default_rng(123)
    )
    assert torch.equal(first, second)
    assert torch.equal(first_valid, second_valid)


def test_h0_online_sample_skips_time_masking():
    class FailingPipeline:
        def process_spec_time_masking(self, *args, **kwargs):
            raise AssertionError("H0 must not be time-masked")

    cfg = SimulateConfig(
        len_each_epoch=1,
        n_frames=4,
        n_freq=4,
        snr=-20,
        allow_noise_only=True,
        h0_ratio=1.0,
        time_masking=True,
    )
    sample = DatasetOnlineGenerate(cfg, [FailingPipeline()])[0]
    assert sample.is_noise_only is True
    assert torch.equal(sample.valid_mask, torch.ones_like(sample.ground_truth))
