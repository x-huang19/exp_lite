"""Shared target preparation and pixel-level diagnostics for FreqLineNetV3."""

from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor


def prepare_segmentation_target(target: Tensor, threshold: Optional[float]) -> Tensor:
    """Normalize labels once for train, validation, and standalone inference."""
    target = torch.nan_to_num(
        target.float(), nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    if threshold is not None:
        target = (target > float(threshold)).to(target.dtype)
    return target


def compute_segmentation_diagnostics(
    logits: Tensor,
    target: Tensor,
    threshold: float = 0.5,
) -> Dict[str, Tensor]:
    """Return sums/counts so epoch metrics are globally weighted, not batch means."""
    # Diagnostics are epoch accumulators.  Keeping counts in the model's AMP
    # dtype would overflow immediately for a 256x256 FP16 batch.
    logits = logits.float()
    target = prepare_segmentation_target(target, None)
    probability = torch.sigmoid(logits)
    target_mask = target > 0.5
    prediction_mask = probability > float(threshold)
    pixel_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    positive = target_mask
    negative = ~positive
    zero = logits.sum() * 0.0

    def _sum_and_count(values: Tensor, mask: Tensor):
        return values[mask].sum() if mask.any() else zero, mask.sum().to(torch.float32)

    bce_positive_sum, positive_count = _sum_and_count(pixel_bce, positive)
    bce_negative_sum, negative_count = _sum_and_count(pixel_bce, negative)
    prob_positive_sum, _ = _sum_and_count(probability, positive)
    prob_negative_sum, _ = _sum_and_count(probability, negative)
    true_positive = (prediction_mask & positive).sum().to(torch.float32)
    false_positive = (prediction_mask & negative).sum().to(torch.float32)
    false_negative = ((~prediction_mask) & positive).sum().to(torch.float32)
    return {
        "loss_numel": torch.tensor(float(target.numel()), device=logits.device, dtype=torch.float32),
        "bce_positive_sum": bce_positive_sum,
        "bce_negative_sum": bce_negative_sum,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "prob_positive_sum": prob_positive_sum,
        "prob_negative_sum": prob_negative_sum,
        "pred_positive_count": prediction_mask.sum().to(logits.dtype),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "logit_abs_sum": logits.detach().abs().sum(),
        "logit_abs_max": logits.detach().abs().amax(),
    }
