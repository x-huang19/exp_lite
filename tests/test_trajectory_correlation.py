import math

import pytest
import torch

from src.module.blocks.trajectory_correlation import (
    TrajectoryCorrelation,
    _build_valid_mask,
    _shift_tensor,
)


@pytest.mark.parametrize(
    "shift_t, expected",
    [
        (2, [True, True, True, False, False]),
        (-2, [False, False, True, True, True]),
    ],
)
def test_time_shift_valid_mask(shift_t, expected):
    mask = _build_valid_mask(5, 3, shift_t, 0, torch.device("cpu"))
    assert mask[:, 0].tolist() == expected
    assert torch.equal(mask, mask[:, :1].expand_as(mask))


@pytest.mark.parametrize(
    "shift_f, expected",
    [
        (2, [True, True, True, False, False]),
        (-2, [False, False, True, True, True]),
    ],
)
def test_frequency_shift_valid_mask(shift_f, expected):
    mask = _build_valid_mask(3, 5, 0, shift_f, torch.device("cpu"))
    assert mask[0].tolist() == expected
    assert torch.equal(mask, mask[:1].expand_as(mask))


@pytest.mark.parametrize("shift_t,shift_f", [(2, 1), (-2, 1), (1, -2), (-1, -2)])
def test_valid_mask_matches_shift_source_coordinates(shift_t, shift_f):
    t, f = 5, 6
    source = torch.arange(t * f).view(1, 1, t, f).float()
    shifted = _shift_tensor(source, shift_t, shift_f)
    valid = _build_valid_mask(t, f, shift_t, shift_f, source.device)
    for output_t, output_f in valid.nonzero().tolist():
        assert shifted[0, 0, output_t, output_f] == source[
            0, 0, output_t + shift_t, output_f + shift_f
        ]


def test_temperature_scales_normalized_correlation_only():
    normalized = TrajectoryCorrelation(
        in_channels=4,
        embed_dim=4,
        temporal_lags=[0],
        frequency_offsets=[0],
        normalize_qk=True,
        temperature=0.25,
    )
    q = torch.ones(1, 4, 2, 2)
    q = torch.nn.functional.normalize(q, dim=1)
    corr, _ = normalized._compute_correlation(q, q)
    assert torch.allclose(corr, torch.full_like(corr, 1.0 / 0.25))

    unnormalized = TrajectoryCorrelation(
        in_channels=4,
        embed_dim=4,
        temporal_lags=[0],
        frequency_offsets=[0],
        normalize_qk=False,
        temperature=0.01,
    )
    corr, _ = unnormalized._compute_correlation(
        torch.ones(1, 4, 2, 2), torch.ones(1, 4, 2, 2)
    )
    assert torch.allclose(corr, torch.full_like(corr, 4.0 / math.sqrt(4.0)))
