import torch

from src.loss.freq_line_false_alarm_loss import (
    AsymmetricFocalLoss,
    FrequencyRingLoss,
    H0TopKLoss,
    TopKHardNegativeLoss,
)


def test_asymmetric_focal_is_finite_for_empty_and_positive_masks():
    logits = torch.tensor([[[[4.0, -4.0], [0.0, 1.0]]]], requires_grad=True)
    target = torch.tensor([[[[0.0, 0.0], [1.0, 1.0]]]])
    result = AsymmetricFocalLoss()(logits, target)
    result["loss"].backward()
    assert torch.isfinite(result["loss"])
    assert torch.isfinite(logits.grad).all()
    empty = AsymmetricFocalLoss()(torch.zeros_like(logits), torch.zeros_like(target))
    assert torch.isfinite(empty["loss"])


def test_frequency_ring_excludes_true_line_and_hard_negative_uses_top_k():
    logits = torch.zeros(1, 1, 2, 8)
    target = torch.zeros_like(logits)
    target[:, :, :, 3] = 1.0
    logits[:, :, :, 1] = 3.0
    logits[:, :, :, 7] = 2.0
    ring = FrequencyRingLoss(radius=2)(logits, target)
    hard = TopKHardNegativeLoss(negative_positive_ratio=1.0, min_k=1, max_k=2)(logits, target)
    assert ring["ring_pixel_count"].item() > 0
    assert hard["hard_negative_k_mean"].item() == 2
    assert hard["hard_negative_prob_max"].item() > 0.9


def test_h0_top_k_only_uses_marked_samples():
    logits = torch.zeros(2, 1, 2, 8)
    logits[0, :, :, 2] = 5.0
    result = H0TopKLoss(topk_ratio=0.02, min_k=1, max_k=4)(logits, torch.tensor([True, False]))
    assert result["h0_fraction"].item() == 0.5
    assert result["h0_max_probability"].item() > 0.99


def test_valid_mask_excludes_focal_ring_and_hard_negative_pixels():
    logits = torch.zeros(1, 1, 1, 6, requires_grad=True)
    target = torch.zeros_like(logits)
    target[..., 2] = 1.0
    valid = torch.ones_like(logits)
    valid[..., 0] = 0.0
    valid[..., 1] = 0.0
    valid[..., 3] = 0.0
    focal = AsymmetricFocalLoss()(logits, target, valid)["loss"]
    focal.backward()
    assert logits.grad[..., :2].abs().sum().item() == 0.0
    ring = FrequencyRingLoss(radius=1)(logits.detach(), target, valid)
    assert ring["ring_pixel_count"].item() == 0.0
    hard = TopKHardNegativeLoss(negative_positive_ratio=1.0, min_k=1, max_k=4)(
        logits.detach(), target, valid
    )
    assert hard["hard_negative_k_mean"].item() <= 3
