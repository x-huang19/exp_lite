import pytest
import torch

from scripts.trajectory_coordinate_probe import coordinate_probe, fixed_frequency_logits, state_digest
from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from src.module.blocks.trajectory_aligned_mixer import TrajectoryAlignedMixer
from src.module.blocks.trajectory_correlation import _build_valid_mask
from tests.test_bi_eg_traj_lg_forward import _tiny_config


def test_fixed_coordinate_reads_same_frequency_and_rejects_time_padding():
    mixer = TrajectoryAlignedMixer(4, temporal_lags=(1,), frequency_offsets=(-1, 0, 1))
    values = torch.zeros(1, 1, 3, 4)
    values[0, 0, 1, 1] = 2
    values[0, 0, 1, 2] = 7
    logits = torch.full((1, 1, 3, 3, 4), -1e4)
    logits[:, :, 2] = 0  # Learned reader selects the neighboring frequency.
    valid = torch.stack([_build_valid_mask(3, 4, 1, d, torch.device('cpu')) for d in (-1, 0, 1)])[None, None]
    lag_weights = torch.ones(1, 1, 3, 4)
    learned, _ = mixer._soft_align(values, logits, valid, lag_weights)
    fixed, entropy = mixer._soft_align(values, fixed_frequency_logits(logits, (-1, 0, 1)), valid, lag_weights)
    assert learned[0, 0, 0, 1] == 7
    assert fixed[0, 0, 0, 1] == 2
    assert torch.count_nonzero(fixed[:, :, -1]) == 0
    assert torch.isfinite(entropy).all()
    assert torch.equal(logits[:, :, 2], torch.zeros_like(logits[:, :, 2]))


def test_fixed_coordinate_is_not_uniform_and_requires_zero_candidate():
    logits = torch.randn(1, 2, 3, 4, 5)
    fixed = fixed_frequency_logits(logits, (1, 0, -1)).softmax(2)
    assert torch.equal(fixed[:, :, 1], torch.ones_like(fixed[:, :, 1]))
    assert torch.count_nonzero(fixed[:, :, (0, 2)]) == 0
    with pytest.raises(ValueError, match='offset0'):
        fixed_frequency_logits(logits, (-2, -1, 1))


def test_coordinate_probe_replays_decoder_and_preserves_model_state():
    torch.manual_seed(31)
    cfg = _tiny_config()
    cfg.pglg['experiment_variant'] = 'A2'
    model = BiEGTrajLGNet(cfg).eval()
    before = state_digest(model)
    result = coordinate_probe(model, torch.randn(1, 1, 16, 32))
    assert result['decoder_replay_max_abs'] == 0
    assert result['lag_logits_identical'] and result['drift_identical']
    assert result['fixed'].shape == result['learned'].shape == (16, 32)
    assert result['mixer_change_mean_abs'] > 0
    assert state_digest(model) == before
    assert not any(p.grad is not None for p in model.parameters())
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
