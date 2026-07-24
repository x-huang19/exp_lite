"""False-alarm-focused losses for FreqLineNetV3.

All losses consume logits and keep their reductions in FP32.  The small
statistics dictionaries are intentionally detached so they can be logged
without extending the autograd graph.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _check_shapes(logits: Tensor, target: Tensor) -> None:
    if logits.shape != target.shape:
        raise ValueError(f"Loss shape mismatch: {tuple(logits.shape)} != {tuple(target.shape)}")
    if logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("FreqLine losses expect [B,1,T,F] tensors")


def _valid_or_ones(logits: Tensor, valid_mask: Optional[Tensor]) -> Tensor:
    if valid_mask is None:
        return torch.ones_like(logits, dtype=torch.float32)
    if valid_mask.ndim == 3:
        valid_mask = valid_mask.unsqueeze(1)
    if valid_mask.shape != logits.shape:
        raise ValueError(
            f"valid_mask shape mismatch: {tuple(valid_mask.shape)} != {tuple(logits.shape)}"
        )
    return valid_mask.float().clamp(0.0, 1.0)


class AsymmetricFocalLoss(nn.Module):
    """Asymmetric focal BCE with separately weighted positive/negative terms."""

    def __init__(
        self,
        alpha_pos: float = 0.35,
        alpha_neg: float = 0.65,
        gamma_pos: float = 1.0,
        gamma_neg: float = 2.0,
        normalization: str = "global_mean",
        positive_term_weight: float = 1.0,
        negative_term_weight: float = 1.0,
        eps: float = 1e-8,
    ):
        super().__init__()
        if alpha_pos < 0 or alpha_neg < 0 or gamma_pos < 0 or gamma_neg < 0:
            raise ValueError("Asymmetric focal weights and gammas must be non-negative")
        self.alpha_pos = float(alpha_pos)
        self.alpha_neg = float(alpha_neg)
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        if normalization not in ("global_mean", "per_class"):
            raise ValueError(f"Unsupported asymmetric focal normalization: {normalization}")
        if positive_term_weight < 0 or negative_term_weight < 0:
            raise ValueError("Asymmetric focal term weights must be non-negative")
        if positive_term_weight + negative_term_weight <= 0:
            raise ValueError("At least one asymmetric focal term weight must be positive")
        self.normalization = str(normalization)
        self.positive_term_weight = float(positive_term_weight)
        self.negative_term_weight = float(negative_term_weight)
        self.eps = float(eps)

    def forward(self, logits: Tensor, target: Tensor, valid_mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
        _check_shapes(logits, target)
        logits_fp32 = logits.float()
        target_fp32 = target.float().clamp(0.0, 1.0)
        valid = _valid_or_ones(logits, valid_mask).to(logits_fp32)
        bce = F.binary_cross_entropy_with_logits(logits_fp32, target_fp32, reduction="none")
        probability = torch.sigmoid(logits_fp32)
        positive_factor = (1.0 - probability).clamp_min(self.eps).pow(self.gamma_pos)
        negative_factor = probability.clamp_min(self.eps).pow(self.gamma_neg)
        positive = self.alpha_pos * positive_factor * bce * target_fp32 * valid
        negative = self.alpha_neg * negative_factor * bce * (1.0 - target_fp32) * valid
        if self.normalization == "per_class":
            positive_count = (target_fp32 * valid).sum().clamp_min(1.0)
            negative_count = ((1.0 - target_fp32) * valid).sum().clamp_min(1.0)
            loss_pos = positive.sum() / positive_count
            loss_neg = negative.sum() / negative_count
        else:
            denominator = valid.sum().clamp_min(1.0)
            loss_pos = positive.sum() / denominator
            loss_neg = negative.sum() / denominator
        return {
            "loss": self.positive_term_weight * loss_pos + self.negative_term_weight * loss_neg,
            "loss_pos": loss_pos,
            "loss_neg": loss_neg,
        }


class FrequencyRingLoss(nn.Module):
    """Penalize responses in the frequency-only ring around true lines."""

    def __init__(self, radius: int = 2, mode: str = "bce", eps: float = 1e-8):
        super().__init__()
        if int(radius) < 1:
            raise ValueError("Frequency ring radius must be >= 1")
        if mode not in ("bce", "square"):
            raise ValueError(f"Unsupported frequency ring mode: {mode}")
        self.radius = int(radius)
        self.mode = str(mode)
        self.eps = float(eps)

    def forward(self, logits: Tensor, target: Tensor, valid_mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
        _check_shapes(logits, target)
        logits_fp32 = logits.float()
        valid = _valid_or_ones(logits, valid_mask).to(torch.bool)
        target_binary = (target.float().clamp(0.0, 1.0) > 0.5) & valid
        expanded = F.max_pool2d(
            target_binary.float(),
            kernel_size=(1, 2 * self.radius + 1),
            stride=1,
            padding=(0, self.radius),
        ) > 0.5
        ring = expanded & ~target_binary & valid
        ring_count = ring.sum().float()
        probability = torch.sigmoid(logits_fp32)
        if self.mode == "bce":
            values = F.softplus(logits_fp32)
        else:
            values = probability.pow(2)
        loss = (values * ring.float()).sum() / ring_count.clamp_min(1.0)
        probability_on_ring = (probability * ring.float()).sum() / ring_count.clamp_min(1.0)
        zero = logits.sum() * 0.0
        has_ring = ring_count > 0.0
        loss = torch.where(has_ring, loss, zero)
        probability_on_ring = torch.where(has_ring, probability_on_ring, zero)
        return {
            "loss": loss,
            "ring_pixel_count": ring_count.detach(),
            "probability_on_ring": probability_on_ring.detach(),
        }


class TopKHardNegativeLoss(nn.Module):
    """Per-sample top-k loss over the highest-logit negative pixels."""

    def __init__(
        self,
        negative_positive_ratio: float = 4.0,
        min_k: int = 32,
        max_k: int = 8192,
    ):
        super().__init__()
        if negative_positive_ratio < 0 or min_k < 1 or max_k < min_k:
            raise ValueError("Invalid hard-negative top-k configuration")
        self.negative_positive_ratio = float(negative_positive_ratio)
        self.min_k = int(min_k)
        self.max_k = int(max_k)

    def forward(self, logits: Tensor, target: Tensor, valid_mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
        _check_shapes(logits, target)
        logits_fp32 = logits.float()
        target_binary = target.float() > 0.5
        valid = _valid_or_ones(logits, valid_mask).to(torch.bool)
        batch = logits_fp32.shape[0]
        selected_losses = []
        selected_probabilities = []
        selected_k = []
        for index in range(batch):
            flat_logits = logits_fp32[index].reshape(-1)
            negative = (~target_binary[index] & valid[index]).reshape(-1)
            negative_logits = flat_logits[negative]
            if negative_logits.numel() == 0:
                continue
            positive_count = int((target_binary[index] & valid[index]).sum().item())
            k = int(self.negative_positive_ratio * positive_count)
            k = max(self.min_k, min(self.max_k, k))
            k = min(k, int(negative_logits.numel()))
            selected, _ = torch.topk(negative_logits, k=k, largest=True, sorted=False)
            selected_losses.append(F.softplus(selected).mean())
            selected_probabilities.append(torch.sigmoid(selected))
            selected_k.append(float(k))
        if not selected_losses:
            zero = logits.sum() * 0.0
            return {
                "loss": zero,
                "hard_negative_k_mean": zero.detach(),
                "hard_negative_prob_mean": zero.detach(),
                "hard_negative_prob_max": zero.detach(),
            }
        loss = torch.stack(selected_losses).mean()
        probabilities = torch.cat(selected_probabilities)
        return {
            "loss": loss,
            "hard_negative_k_mean": logits_fp32.new_tensor(selected_k).mean().detach(),
            "hard_negative_prob_mean": probabilities.mean().detach(),
            "hard_negative_prob_max": probabilities.max().detach(),
        }


class H0TopKLoss(TopKHardNegativeLoss):
    """Top-k negative loss restricted to all-zero (pure-noise) samples."""

    def __init__(self, topk_ratio: float = 0.02, min_k: int = 32, max_k: int = 8192):
        super().__init__(negative_positive_ratio=topk_ratio, min_k=min_k, max_k=max_k)

    def forward(
        self,
        logits: Tensor,
        h0_mask: Tensor,
        valid_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        _check_shapes(logits, torch.zeros_like(logits))
        if h0_mask.numel() != logits.shape[0]:
            raise ValueError("h0_mask must contain one flag per batch sample")
        selected = logits[h0_mask.bool()]
        selected_valid = None
        if valid_mask is not None:
            selected_valid = _valid_or_ones(logits, valid_mask)[h0_mask.bool()]
        if selected.numel() == 0:
            zero = logits.sum() * 0.0
            return {"loss": zero, "h0_fraction": h0_mask.float().mean().detach()}
        flat = selected.float().reshape(selected.shape[0], -1)
        if selected_valid is not None:
            flat_valid = selected_valid.reshape(selected_valid.shape[0], -1).bool()
        else:
            flat_valid = torch.ones_like(flat, dtype=torch.bool)
        values = []
        probabilities = []
        for row, row_valid in zip(flat, flat_valid):
            candidates = row[row_valid]
            if candidates.numel() == 0:
                continue
            k = min(max(self.min_k, int(self.topk_ratio * candidates.numel())), self.max_k, candidates.numel())
            top = torch.topk(candidates, k=k, largest=True, sorted=False).values
            values.append(F.softplus(top).mean())
            probabilities.append(torch.sigmoid(top))
        if not values:
            zero = logits.sum() * 0.0
            return {"loss": zero, "h0_fraction": h0_mask.float().mean().detach()}
        probs = torch.cat(probabilities)
        return {
            "loss": torch.stack(values).mean(),
            "h0_fraction": h0_mask.float().mean().detach(),
            "h0_max_probability": probs.max().detach(),
            "h0_topk_probability": probs.mean().detach(),
        }

    @property
    def topk_ratio(self) -> float:
        return self.negative_positive_ratio
