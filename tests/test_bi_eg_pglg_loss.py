import torch

from src.loss.bi_eg_pglg_loss import BiEGPGLGLoss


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
