import pytest
import torch

from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from src.module.blocks.relation_gated_restore import RelationGatedRestore
from src.module.blocks.trajectory_aligned_mixer import TrajectoryAlignedMixer
from src.module.blocks.trajectory_memory import TrajectoryMemory
from tests.test_bi_eg_traj_lg_forward import _tiny_config


def test_default_full_model_has_no_dead_parameters():
    # Torch 1.11's CPU grouped-convolution backward is nondeterministic with
    # high thread counts; the production CUDA path is covered by the full-size
    # forward/backward smoke test.
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(0)
        model = BiEGTrajLGNet(_tiny_config())
        x = torch.randn(2, 1, 16, 32, requires_grad=True)
        label = torch.randint(0, 2, (2, 1, 16, 32)).float()
        _, loss = model.forward_train(x, label)
        loss.backward()

        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None, name
                assert torch.isfinite(parameter.grad).all(), name
        assert model.trajectory_correlation.offset_logits_head.weight.grad is not None
    finally:
        torch.set_num_threads(previous_threads)


def test_residual_and_restore_scales_are_exact_positive_and_bounded():
    mixer = TrajectoryAlignedMixer(
        channels=8,
        temporal_lags=[1],
        frequency_offsets=[0],
        align_channels=4,
        residual_scale_init=0.05,
        residual_scale_max=0.30,
    )
    restore = RelationGatedRestore(
        local_channels=8,
        memory_dim=16,
        alpha_init=0.05,
        alpha_max=0.30,
    )
    scale = mixer._residual_scale()
    alpha = restore.alpha_max * torch.sigmoid(restore.alpha_param)
    assert scale.item() == pytest.approx(0.05)
    assert alpha.item() == pytest.approx(0.05)
    assert 0.0 < scale.item() < mixer.residual_scale_max
    assert 0.0 < alpha.item() < restore.alpha_max

    with pytest.raises(ValueError):
        TrajectoryAlignedMixer(
            channels=8,
            residual_scale_init=0.30,
            residual_scale_max=0.30,
        )
    with pytest.raises(ValueError):
        RelationGatedRestore(
            local_channels=8,
            memory_dim=16,
            alpha_init=0.0,
            alpha_max=0.30,
        )


@pytest.mark.parametrize(
    "use_local_evidence,use_local_uncertainty",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_memory_boolean_configs_forward_backward(
    use_local_evidence, use_local_uncertainty
):
    memory = TrajectoryMemory(
        input_channels=8,
        num_tokens=4,
        memory_dim=16,
        depth=1,
        heads=2,
        use_local_evidence=use_local_evidence,
        use_local_uncertainty=use_local_uncertainty,
        use_coordinate_moments=True,
        norm="group",
    )
    feature = torch.randn(2, 8, 6, 7, requires_grad=True)
    local_logits = torch.randn(2, 1, 12, 14, requires_grad=True)
    outputs = memory(feature, local_logits)
    outputs["trajectory_memory"].square().mean().backward()

    token_mass = outputs["token_mass"]
    effective = outputs["memory/effective_token_count"]
    assert token_mass.shape == (2, 4)
    assert not torch.allclose(token_mass, torch.ones_like(token_mass))
    assert 1.0 <= effective.item() <= 4.0
    assert feature.grad is not None and torch.isfinite(feature.grad).all()
    for name, parameter in memory.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
