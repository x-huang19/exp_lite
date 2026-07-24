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
    include_false_alarm_geometry: bool = False,
    valid_mask: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    """Return sums/counts so epoch metrics are globally weighted, not batch means."""
    # FreqLineNetV3's task-facing validation API removes the single output
    # channel and passes [B, T, F], while the standalone/evaluation callers
    # commonly use [B, 1, T, F].  Normalize both forms before any pooling or
    # per-frame indexing.  Without this, ``shape[-2]`` was interpreted as the
    # frame count but indexing still used dimension 2, causing an out-of-range
    # access when T != F (the first epoch validation crash).
    if logits.ndim == 3:
        logits = logits.unsqueeze(1)
    if target.ndim == 3:
        target = target.unsqueeze(1)
    if logits.ndim != 4 or target.ndim != 4:
        raise ValueError(
            "FreqLine diagnostics expect [B,T,F] or [B,1,T,F], got "
            f"logits={tuple(logits.shape)} target={tuple(target.shape)}"
        )
    if logits.shape != target.shape:
        raise ValueError(
            f"FreqLine diagnostics shape mismatch: {tuple(logits.shape)} != {tuple(target.shape)}"
        )
    if valid_mask is None:
        valid = torch.ones_like(target, dtype=torch.float32)
    else:
        if valid_mask.ndim == 3:
            valid_mask = valid_mask.unsqueeze(1)
        if valid_mask.shape != target.shape:
            raise ValueError(
                "FreqLine diagnostics valid_mask mismatch: "
                f"{tuple(valid_mask.shape)} != {tuple(target.shape)}"
            )
        valid = valid_mask.float().clamp(0.0, 1.0)
    # Diagnostics are epoch accumulators.  Keeping counts in the model's AMP
    # dtype would overflow immediately for a 256x256 FP16 batch.
    logits = logits.float()
    target = prepare_segmentation_target(target, None)
    probability = torch.sigmoid(logits)
    target_mask = (target > 0.5) & (valid > 0.5)
    prediction_mask = (probability > float(threshold)) & (valid > 0.5)
    pixel_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    positive = target_mask
    negative = (target <= 0.5) & (valid > 0.5)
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
    expanded_1 = F.max_pool2d(target_mask.float(), kernel_size=(1, 3), stride=1, padding=(0, 1)) > 0.5
    expanded_2 = F.max_pool2d(target_mask.float(), kernel_size=(1, 5), stride=1, padding=(0, 2)) > 0.5
    # Precision and recall need different dilations.  Counting predicted
    # points against the target ring is precision-compatible; recall must
    # count each target point at most once against expanded predictions.
    expanded_prediction_1 = F.max_pool2d(
        prediction_mask.float(), kernel_size=(1, 3), stride=1, padding=(0, 1)
    ) > 0.5
    expanded_prediction_2 = F.max_pool2d(
        prediction_mask.float(), kernel_size=(1, 5), stride=1, padding=(0, 2)
    ) > 0.5
    precision_tolerance_tp_1 = (prediction_mask & expanded_1).sum().to(torch.float32)
    precision_tolerance_tp_2 = (prediction_mask & expanded_2).sum().to(torch.float32)
    recall_tolerance_tp_1 = (target_mask & expanded_prediction_1).sum().to(torch.float32)
    recall_tolerance_tp_2 = (target_mask & expanded_prediction_2).sum().to(torch.float32)
    ring = expanded_2 & ~target_mask & (valid > 0.5)
    ring_count = ring.sum().to(torch.float32)
    probability_on_ring = (probability * ring.float()).sum()

    # Nearest-frequency and predicted-run-width statistics are useful for
    # validation diagnostics, but the per-frame Python loops are too costly
    # to execute on every training batch.  Callers opt in explicitly.
    if include_false_alarm_geometry:
        fp_distances = []
        widths = []
        for sample_index in range(prediction_mask.shape[0]):
            for frame_index in range(prediction_mask.shape[-2]):
                predicted = prediction_mask[sample_index, 0, frame_index]
                truth = target_mask[sample_index, 0, frame_index]
                fp = torch.nonzero(predicted & ~truth, as_tuple=False).flatten()
                true_frequency = torch.nonzero(truth, as_tuple=False).flatten()
                if fp.numel() and true_frequency.numel():
                    fp_distances.append((fp[:, None] - true_frequency[None, :]).abs().amin(dim=1).float())
                elif fp.numel():
                    fp_distances.append(torch.full_like(fp.float(), float(predicted.shape[-1])))
                padded = F.pad(predicted.float().view(1, 1, -1), (1, 1))
                transitions = torch.diff((padded > 0.5).to(torch.int8), dim=-1).flatten()
                starts = torch.nonzero(transitions == 1, as_tuple=False).flatten()
                ends = torch.nonzero(transitions == -1, as_tuple=False).flatten()
                if starts.numel() and ends.numel():
                    widths.append((ends[: starts.numel()] - starts[: ends.numel()]).float())
        all_fp_distances = torch.cat(fp_distances) if fp_distances else logits.new_zeros((0,), dtype=torch.float32)
        all_widths = torch.cat(widths) if widths else logits.new_zeros((0,), dtype=torch.float32)
        fp_distance_p95 = torch.quantile(all_fp_distances, 0.95) if all_fp_distances.numel() else logits.new_tensor(0.0)
        predicted_line_width_p95 = torch.quantile(all_widths, 0.95) if all_widths.numel() else logits.new_tensor(0.0)
    else:
        all_fp_distances = logits.new_zeros((0,), dtype=torch.float32)
        all_widths = logits.new_zeros((0,), dtype=torch.float32)
        fp_distance_p95 = logits.new_tensor(0.0)
        predicted_line_width_p95 = logits.new_tensor(0.0)
    return {
        "loss_numel": valid.sum().to(torch.float32),
        "valid_pixel_count": valid.sum().to(torch.float32),
        "masked_pixel_count": (1.0 - valid).sum().to(torch.float32),
        "masked_positive_count": ((target > 0.5).float() * (1.0 - valid)).sum().to(torch.float32),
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
        "logit_abs_sum": (logits.detach().abs() * valid).sum(),
        "logit_abs_max": (logits.detach().abs() * valid).amax(),
        "precision_tolerance_tp_1bin": precision_tolerance_tp_1,
        "recall_tolerance_tp_1bin": recall_tolerance_tp_1,
        "precision_tolerance_tp_2bin": precision_tolerance_tp_2,
        "recall_tolerance_tp_2bin": recall_tolerance_tp_2,
        # Deprecated aliases retain the historical precision numerator.
        "tolerance_true_positive_1bin": precision_tolerance_tp_1,
        "tolerance_true_positive_2bin": precision_tolerance_tp_2,
        "fp_within_1bin_count": ((prediction_mask & ~positive) & expanded_1).sum().to(torch.float32),
        "fp_within_2bin_count": ((prediction_mask & ~positive) & expanded_2).sum().to(torch.float32),
        "fp_far_count": ((prediction_mask & ~positive) & ~expanded_2).sum().to(torch.float32),
        "fp_distance_sum": all_fp_distances.sum(),
        "fp_distance_count": all_fp_distances.new_tensor(float(all_fp_distances.numel())),
        "fp_distance_p95": fp_distance_p95,
        "predicted_line_width_sum": all_widths.sum(),
        "predicted_line_width_count": all_widths.new_tensor(float(all_widths.numel())),
        "predicted_line_width_p95": predicted_line_width_p95,
        "ring_pixel_count": ring_count,
        "probability_on_ring_sum": probability_on_ring,
    }
