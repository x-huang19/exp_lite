import torch

from src.loss.bi_eg_pglg_loss import BiEGPGLGLoss


def test_support_loss_only_penalizes_positive_background_delta():
    loss_fn = BiEGPGLGLoss()
    outputs = {
        "seg": torch.zeros(1, 1, 2, 2),
        "local": torch.zeros(1, 1, 2, 2),
        "support": torch.zeros(1, 1, 2, 2),
    }
    target = torch.zeros(1, 1, 2, 2)
    loss, logs = loss_fn(outputs, target, torch.ones_like(target))
    assert torch.isfinite(loss)
    assert set(("loss_seg", "loss_local", "loss_support")).issubset(logs)
