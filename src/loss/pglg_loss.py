from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.loss.line_target_utils import build_centerline_target, build_distance_map, ensure_b1tf


def _cfg_get(cfg, name, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _enabled(cfg, default=True) -> bool:
    return bool(_cfg_get(cfg, "enable", default))


def _resolve_pos_weight(logits: torch.Tensor, target: torch.Tensor, cfg):
    pos_weight = _cfg_get(cfg, "pos_weight", None)
    if pos_weight is None:
        return None
    if isinstance(pos_weight, str) and pos_weight.lower() == "auto":
        positive = (target > 0.5).to(logits.dtype).sum()
        total = target.numel()
        negative = target.new_tensor(float(total)) - positive
        if positive <= 0:
            weight = logits.new_tensor(1.0)
        else:
            weight = (negative / positive.clamp_min(1.0)).to(logits.device)
        weight_min = float(_cfg_get(cfg, "pos_weight_min", 1.0))
        weight_max = float(_cfg_get(cfg, "pos_weight_max", 50.0))
        return weight.clamp(weight_min, weight_max)
    return logits.new_tensor(float(pos_weight))


def weighted_bce_with_logits(logits: torch.Tensor, target: torch.Tensor, cfg, reduction: str = "mean") -> torch.Tensor:
    pos_weight = _resolve_pos_weight(logits, target, cfg)
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight, reduction=reduction)


def dice_loss_with_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    prob = prob.reshape(prob.shape[0], -1)
    target = target.reshape(target.shape[0], -1)
    inter = (prob * target).sum(dim=1)
    denom = prob.sum(dim=1) + target.sum(dim=1)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def focal_bce_with_logits(logits: torch.Tensor, target: torch.Tensor, cfg, gamma: float = 2.0) -> torch.Tensor:
    bce = weighted_bce_with_logits(logits, target, cfg, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * target + (1.0 - p) * (1.0 - target)
    return ((1.0 - pt).pow(gamma) * bce).mean()


class PGLGLoss(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or {}

    def _seg_loss(self, logits: torch.Tensor, target: torch.Tensor, cfg) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        loss_type = str(_cfg_get(cfg, "type", "bce_dice")).lower()
        bce_weight = float(_cfg_get(cfg, "bce_weight", 1.0))
        dice_weight = float(_cfg_get(cfg, "dice_weight", 0.5))
        if loss_type == "focal_bce":
            bce = focal_bce_with_logits(logits, target, cfg)
            dice = logits.new_tensor(0.0)
        else:
            bce = weighted_bce_with_logits(logits, target, cfg)
            dice = dice_loss_with_logits(logits, target) if loss_type == "bce_dice" else logits.new_tensor(0.0)
        return bce_weight * bce + dice_weight * dice, {"bce": bce.detach(), "dice": dice.detach()}

    def forward(self, outputs, target):
        if not isinstance(outputs, dict):
            outputs = {"seg": outputs}
        target = ensure_b1tf(target).to(outputs["seg"].device)
        if target.shape[-2:] != outputs["seg"].shape[-2:]:
            target = F.interpolate(target, size=outputs["seg"].shape[-2:], mode="nearest")

        total = outputs["seg"].new_tensor(0.0)
        logs: Dict[str, torch.Tensor] = {}

        seg_cfg = _cfg_get(self.cfg, "seg", {})
        if _enabled(seg_cfg, True):
            seg_loss, seg_logs = self._seg_loss(outputs["seg"], target, seg_cfg)
            total = total + seg_loss
            logs["loss_seg"] = seg_loss.detach()
            logs["loss_seg_bce"] = seg_logs["bce"]
            logs["loss_seg_dice"] = seg_logs["dice"]

        center_cfg = _cfg_get(self.cfg, "centerline", {})
        if _enabled(center_cfg, False) and "center" in outputs:
            center_target = build_centerline_target(target, mode=_cfg_get(center_cfg, "target_mode", "from_mask"))
            center_loss, _ = self._seg_loss(outputs["center"], center_target, center_cfg)
            center_loss = center_loss * float(_cfg_get(center_cfg, "weight", 0.3))
            total = total + center_loss
            logs["loss_center"] = center_loss.detach()

        distance_cfg = _cfg_get(self.cfg, "distance", {})
        if _enabled(distance_cfg, False):
            distance_map = build_distance_map(target)
            if distance_map.shape[-2:] != outputs["seg"].shape[-2:]:
                distance_map = F.interpolate(distance_map, size=outputs["seg"].shape[-2:], mode="nearest")
            seg_prob = torch.sigmoid(outputs["seg"])
            if bool(_cfg_get(distance_cfg, "detach_distance", True)):
                distance_map = distance_map.detach()
            dist_loss = (seg_prob * distance_map).mean() * float(_cfg_get(distance_cfg, "weight", 0.1))
            total = total + dist_loss
            logs["loss_dist"] = dist_loss.detach()

        fp_cfg = _cfg_get(self.cfg, "false_positive", {})
        if _enabled(fp_cfg, False):
            seg_prob = torch.sigmoid(outputs["seg"])
            background = (target <= 0.5).to(seg_prob.dtype)
            fp_loss = (seg_prob * background).mean() * float(_cfg_get(fp_cfg, "weight", 0.1))
            total = total + fp_loss
            logs["loss_false_positive"] = fp_loss.detach()

        ridge_cfg = _cfg_get(self.cfg, "ridge_aux", {})
        if _enabled(ridge_cfg, False) and "ridge" in outputs:
            ridge_target = target
            if ridge_target.shape[-2:] != outputs["ridge"].shape[-2:]:
                ridge_target = F.interpolate(ridge_target, size=outputs["ridge"].shape[-2:], mode="nearest")
            ridge_loss = weighted_bce_with_logits(outputs["ridge"], ridge_target, ridge_cfg)
            ridge_loss = ridge_loss * float(_cfg_get(ridge_cfg, "weight", 0.05))
            total = total + ridge_loss
            logs["loss_ridge"] = ridge_loss.detach()

        ds_cfg = _cfg_get(self.cfg, "deep_supervision", {})
        if _enabled(ds_cfg, False) and "aux" in outputs:
            weights = list(_cfg_get(ds_cfg, "weights", [0.1, 0.2, 0.3, 0.4]))
            ds_total = total.new_tensor(0.0)
            for idx, aux_logits in enumerate(outputs["aux"]):
                aux_target = target
                if aux_target.shape[-2:] != aux_logits.shape[-2:]:
                    aux_target = F.interpolate(aux_target, size=aux_logits.shape[-2:], mode="nearest")
                weight = weights[min(idx, len(weights) - 1)]
                ds_total = ds_total + weighted_bce_with_logits(aux_logits, aux_target, ds_cfg) * float(weight)
            total = total + ds_total
            logs["loss_deep_supervision"] = ds_total.detach()

        logs["loss_total"] = total.detach()
        return total, logs
