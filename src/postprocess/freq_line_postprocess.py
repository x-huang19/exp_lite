"""Small, deterministic post-processing helpers for frequency-line outputs."""

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


def _as_4d(probability: Tensor) -> Tuple[Tensor, bool]:
    if probability.ndim == 3:
        return probability.unsqueeze(1), True
    if probability.ndim == 4:
        if probability.shape[1] != 1:
            raise ValueError(f"expected a single output channel, got {tuple(probability.shape)}")
        return probability, False
    raise ValueError(f"expected [B,T,F] or [B,1,T,F], got {tuple(probability.shape)}")


def frequency_nms(probability: Tensor, radius: int = 1, strict: bool = False) -> Tensor:
    """Suppress non-maximal responses along frequency, independently per frame.

    ``strict=False`` keeps ties (safer for a quantized frequency grid); with
    ``strict=True`` a response must be the unique maximum in its window.
    """
    radius = int(radius)
    if radius < 0:
        raise ValueError(f"radius must be non-negative, got {radius}")
    values, squeezed = _as_4d(probability.float())
    if radius == 0:
        result = values.clone()
    else:
        kernel = 2 * radius + 1
        padded = F.pad(values, (radius, radius, 0, 0), mode="replicate")
        pooled = F.max_pool2d(padded, kernel_size=(1, kernel), stride=1)
        keep = values >= pooled
        if strict:
            equal = (values == pooled).to(values.dtype)
            equal = F.pad(equal, (radius, radius, 0, 0), mode="constant", value=0.0)
            equal_count = F.avg_pool2d(
                equal, kernel_size=(1, kernel), stride=1,
            ) * kernel
            keep &= equal_count <= 1.0
        result = values * keep.to(values.dtype)
    return result[:, 0] if squeezed else result


def compute_threshold_metrics(
    probability: Tensor,
    target: Tensor,
    threshold: float,
    tolerance_bins: Tuple[int, ...] = (1, 2),
) -> Dict[str, float]:
    """Compute exact and frequency-tolerance metrics for a probability map."""
    probability, _ = _as_4d(probability.float())
    target, _ = _as_4d(target.float())
    if probability.shape != target.shape:
        raise ValueError(f"probability/target shape mismatch: {tuple(probability.shape)} vs {tuple(target.shape)}")
    pred = probability > float(threshold)
    truth = target > 0.5
    tp = (pred & truth).sum().float()
    fp = (pred & ~truth).sum().float()
    fn = ((~pred) & truth).sum().float()
    tn = ((~pred) & ~truth).sum().float()
    precision = tp / (tp + fp).clamp_min(1.0)
    recall = tp / (tp + fn).clamp_min(1.0)
    f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-9)
    output = {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_alarm_rate": float(fp / (fp + tn).clamp_min(1.0)),
        "pred_positive_ratio": float(pred.float().mean()),
    }
    for radius in tolerance_bins:
        if radius < 0:
            raise ValueError("tolerance bins must be non-negative")
        expanded_target = F.max_pool2d(
            truth.float(), kernel_size=(1, 2 * radius + 1), stride=1,
            padding=(0, radius),
        ) > 0.5
        expanded_prediction = F.max_pool2d(
            pred.float(), kernel_size=(1, 2 * radius + 1), stride=1,
            padding=(0, radius),
        ) > 0.5
        precision_tp = (pred & expanded_target).sum().float()
        recall_tp = (truth & expanded_prediction).sum().float()
        output[f"precision_tol_{radius}bin"] = float(
            (precision_tp / pred.sum().clamp_min(1.0)).clamp(0.0, 1.0)
        )
        output[f"recall_tol_{radius}bin"] = float(
            (recall_tp / truth.sum().clamp_min(1.0)).clamp(0.0, 1.0)
        )
    return output


def threshold_sweep(
    probability: Tensor,
    target: Tensor,
    minimum: float = 0.2,
    maximum: float = 0.9,
    step: float = 0.05,
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    """Evaluate a reproducible inclusive threshold grid and return its best F1."""
    if step <= 0 or maximum < minimum:
        raise ValueError("invalid threshold sweep range")
    rows: List[Dict[str, float]] = []
    count = int(round((maximum - minimum) / step))
    for index in range(count + 1):
        threshold = min(maximum, minimum + index * step)
        rows.append(compute_threshold_metrics(probability, target, threshold))
    best = max(rows, key=lambda row: (row["f1"], -row["threshold"]))
    return rows, dict(best)
