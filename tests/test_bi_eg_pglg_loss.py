import pytest
import torch

from src.loss.bi_eg_pglg_loss import BiEGPGLGLoss, masked_asymmetric_focal


def test_masked_objective_has_only_segmentation_and_local_terms():
    loss_fn = BiEGPGLGLoss()
    outputs = {
        "seg": torch.zeros(1, 1, 2, 2),
        "local": torch.zeros(1, 1, 2, 2),
    }
    target = torch.zeros(1, 1, 2, 2)
    loss, logs = loss_fn(outputs, target, torch.ones_like(target))
    assert torch.isfinite(loss)
    assert set(("loss_seg", "loss_local", "loss_total")).issubset(logs)
    assert "loss_support" not in logs


def test_loss_uses_and_logs_focal_config():
    loss_fn = BiEGPGLGLoss(
        {
            "seg": {
                "weight": 1.0,
                "gamma_pos": 1.5,
                "gamma_neg": 2.5,
                "clip": 0.1,
            },
            "local": {"weight": 0.25},
        }
    )
    outputs = {
        "seg": torch.zeros(1, 1, 2, 2),
        "local": torch.zeros(1, 1, 2, 2),
    }
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    total, logs = loss_fn(outputs, target)
    expected_seg = masked_asymmetric_focal(
        outputs["seg"],
        target,
        gamma_pos=1.5,
        gamma_neg=2.5,
        clip=0.1,
    )
    assert torch.isfinite(total)
    assert torch.allclose(logs["loss_seg"], expected_seg)
    assert logs["config_gamma_pos"].item() == pytest.approx(1.5)
    assert logs["config_gamma_neg"].item() == pytest.approx(2.5)
    assert logs["config_focal_clip"].item() == pytest.approx(0.1)
    assert logs["config_local_weight"].item() == pytest.approx(0.25)
