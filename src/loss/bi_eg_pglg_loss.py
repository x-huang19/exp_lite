"""Three-term masked objective for BiEGPGLGNetLite."""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mask4(mask: Optional[torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
    if mask is None:
        return torch.ones_like(reference)
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.ndim != 4:
        raise ValueError("mask must be [B,T,F] or [B,1,T,F]")
    if mask.shape[-2:] != reference.shape[-2:]:
        mask = mask[..., :reference.shape[-2], :reference.shape[-1]]
    if mask.shape != reference.shape:
        raise ValueError(f"mask shape {tuple(mask.shape)} != reference {tuple(reference.shape)}")
    return mask.to(device=reference.device, dtype=reference.dtype).clamp(0., 1.)


def masked_asymmetric_focal(logits, target, valid_mask=None, gamma_pos=0., gamma_neg=4., clip=0.05):
    target = target.to(device=logits.device, dtype=logits.dtype)
    valid = _mask4(valid_mask, logits)
    prob = torch.sigmoid(logits)
    xs_pos = prob
    xs_neg = 1.0 - prob
    if clip:
        xs_neg = (xs_neg + clip).clamp(max=1.)
    loss = target * torch.log(xs_pos.clamp_min(1e-8)) + (1. - target) * torch.log(xs_neg.clamp_min(1e-8))
    if gamma_pos or gamma_neg:
        pt = xs_pos * target + xs_neg * (1. - target)
        gamma = gamma_pos * target + gamma_neg * (1. - target)
        loss = loss * (1. - pt).pow(gamma)
    return -(loss * valid).sum() / valid.sum().clamp_min(1.)


def masked_bce(logits, target, valid_mask=None):
    target = target.to(device=logits.device, dtype=logits.dtype)
    valid = _mask4(valid_mask, logits)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * valid).sum() / valid.sum().clamp_min(1.)


class BiEGPGLGLoss(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or {}
        self.seg_weight = float(cfg.get("seg", {}).get("weight", 1.0))
        self.local_weight = float(cfg.get("local", {}).get("weight", .2))
        self.support_weight = float(cfg.get("support", {}).get("weight", .05))

    def forward(self, outputs: Dict[str, torch.Tensor], mask_obs: torch.Tensor, valid_mask=None):
        target = mask_obs
        if target.ndim == 3:
            target = target.unsqueeze(1)
        target = target.to(outputs["seg"].device, dtype=outputs["seg"].dtype)
        valid = _mask4(valid_mask, target)
        seg_target = target if target.shape[-2:] == outputs["seg"].shape[-2:] else F.interpolate(target, size=outputs["seg"].shape[-2:], mode="nearest")
        seg_valid = valid if valid.shape[-2:] == outputs["seg"].shape[-2:] else F.interpolate(valid, size=outputs["seg"].shape[-2:], mode="nearest")
        loss_seg = masked_asymmetric_focal(outputs["seg"], seg_target, seg_valid)
        local_target = target if target.shape[-2:] == outputs["local"].shape[-2:] else F.interpolate(target, size=outputs["local"].shape[-2:], mode="nearest")
        local_valid = valid if valid.shape[-2:] == outputs["local"].shape[-2:] else F.interpolate(valid, size=outputs["local"].shape[-2:], mode="nearest")
        loss_local = masked_bce(outputs["local"], local_target, local_valid)
        local_prob = torch.sigmoid(F.interpolate(outputs["local"], size=outputs["seg"].shape[-2:], mode="bilinear", align_corners=False))
        final_prob = torch.sigmoid(outputs["seg"])
        support = F.interpolate(outputs["support"], size=outputs["seg"].shape[-2:], mode="bilinear", align_corners=False)
        bg = (seg_target <= .5).to(final_prob.dtype)
        weight = seg_valid * bg * (1. - support).clamp_min(0.)
        loss_support = (F.relu(final_prob - local_prob) * weight).sum() / weight.sum().clamp_min(1.)
        total = self.seg_weight * loss_seg + self.local_weight * loss_local + self.support_weight * loss_support
        logs = {"loss_seg": loss_seg.detach(), "loss_local": loss_local.detach(), "loss_support": loss_support.detach(), "loss_total": total.detach()}
        return total, logs
