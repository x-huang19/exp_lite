"""Training-compatible wrapper for the independent FreqLineNetV3 network."""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torch import Tensor

from src.metrics.freq_line_diagnostics import (
    compute_segmentation_diagnostics,
    prepare_segmentation_target,
)
from src.loss.freq_line_false_alarm_loss import (
    AsymmetricFocalLoss,
    FrequencyRingLoss,
    H0TopKLoss,
    TopKHardNegativeLoss,
)
from src.module.FreqLineNetV3 import FreqLineNetV3


@dataclass
class FreqLineNetV3ModelConfig:
    model_name: str = "FreqLineNetV3"
    in_channels: int = 1
    input_mode: str = "equalized"
    input_size: Sequence[int] = (256, 256)
    channels: Sequence[int] = (32, 64, 128, 256)
    depths: Sequence[int] = (2, 2, 3, 3)
    downsample_strides: Sequence[Sequence[int]] = (
        (1, 1), (2, 1), (2, 2), (2, 2),
    )
    local: Any = field(default_factory=dict)
    global_config: Any = field(default_factory=dict)
    interaction: Any = field(default_factory=dict)
    decoder: Any = field(default_factory=dict)
    loss: Any = field(default_factory=dict)
    frame_num_max: int = 256
    freq_num: int = 256
    is_random_length_train: bool = False
    use_ls_loss: bool = True
    ls_loss_weight: float = 0.1
    use_focal_loss: bool = False
    use_mask_balance_loss: bool = False
    focal_alpha: float = 0.5
    focal_gamma: float = 2.0
    target_threshold: Optional[float] = 0.2
    gate_regularization_weight: float = 1.0e-4
    use_pair_consistency: bool = False
    pair_consistency_weight: float = 0.1


class SafeLocalStructureLoss(nn.Module):
    """Local continuity/edge loss with a finite zero for empty masks."""

    def __init__(
        self,
        patch_size: int = 5,
        continuity_weight: float = 0.25,
        edge_weight: float = 0.75,
    ):
        super().__init__()
        if continuity_weight < 0 or edge_weight < 0 or continuity_weight + edge_weight <= 0:
            raise ValueError("Local structure weights must be non-negative and not both zero")
        self.patch_size = int(patch_size)
        total = float(continuity_weight + edge_weight)
        self.continuity_weight = float(continuity_weight) / total
        self.edge_weight = float(edge_weight) / total
        self.last_stats: Dict[str, Tensor] = {}

    def forward(self, logits: Tensor, target: Tensor, valid_mask: Optional[Tensor] = None) -> Tensor:
        if logits.shape != target.shape:
            raise ValueError(f"Loss shape mismatch: {logits.shape} != {target.shape}")
        probability = torch.sigmoid(logits).unsqueeze(1)
        target = (target > 0.5).to(probability.dtype).unsqueeze(1)
        valid = (
            torch.ones_like(target)
            if valid_mask is None
            else valid_mask.float().unsqueeze(1) if valid_mask.ndim == 3 else valid_mask.float()
        ).clamp(0.0, 1.0)
        if valid.shape != target.shape:
            raise ValueError(f"Local-structure valid_mask mismatch: {valid.shape} != {target.shape}")
        padding = self.patch_size // 2
        pred_patches = F.unfold(probability, self.patch_size, padding=padding)
        target_patches = F.unfold(target, self.patch_size, padding=padding)
        valid_patches = F.unfold(valid, self.patch_size, padding=padding)
        domain_patches = F.unfold(torch.ones_like(valid), self.patch_size, padding=padding)
        center_index = (self.patch_size * self.patch_size) // 2
        valid_ratio = valid_patches.sum(dim=1) / domain_patches.sum(dim=1).clamp_min(1.0)
        positive_centers = (target_patches[:, center_index] > 0.5) & (valid_patches[:, center_index] > 0.5)
        positive_centers &= valid_ratio >= 0.8
        if not bool(positive_centers.any()):
            zero = logits.sum() * 0.0
            self.last_stats = {
                "loss_ls_continuity": zero.detach(),
                "loss_ls_edge": zero.detach(),
                "loss_ls_total": zero.detach(),
            }
            return zero
        center = pred_patches[:, center_index:center_index + 1]
        positive_count = (target_patches * valid_patches).sum(dim=1).clamp_min(1.0)
        negative_mask = (1.0 - target_patches) * valid_patches
        negative_count = negative_mask.sum(dim=1).clamp_min(1.0)
        continuity = (((pred_patches - center) ** 2) * target_patches * valid_patches).sum(dim=1) / positive_count
        edge = ((pred_patches ** 2) * negative_mask).sum(dim=1) / negative_count
        continuity_value = continuity[positive_centers].mean()
        edge_value = edge[positive_centers].mean()
        total = self.continuity_weight * continuity_value + self.edge_weight * edge_value
        self.last_stats = {
            "loss_ls_continuity": continuity_value.detach(),
            "loss_ls_edge": edge_value.detach(),
            "loss_ls_total": total.detach(),
        }
        return total


class FreqLineNetV3Model(LightningModule):
    def __init__(self, cfg: FreqLineNetV3ModelConfig):
        super().__init__()
        self.is_freq_line_v3 = True
        self.cfg = cfg
        if cfg.input_mode not in ("raw", "equalized", "raw_plus_equalized"):
            raise ValueError(f"Unsupported input_mode: {cfg.input_mode}")
        adapted_channels = cfg.in_channels * (2 if cfg.input_mode == "raw_plus_equalized" else 1)
        global_cfg = getattr(cfg, "global_config", None)
        self.network = FreqLineNetV3(
            adapted_channels,
            cfg.channels,
            cfg.depths,
            cfg.downsample_strides,
            cfg.local,
            global_cfg,
            cfg.interaction,
            cfg.decoder,
        )
        self.frame_num_max = int(cfg.frame_num_max)
        self.freq_num = int(cfg.freq_num)
        self.input_mode = cfg.input_mode
        self.is_random_length_train = bool(cfg.is_random_length_train)
        self.use_ls_loss = bool(cfg.use_ls_loss)
        self.ls_loss_weight = float(cfg.ls_loss_weight)
        self.use_focal_loss = bool(cfg.use_focal_loss)
        self.use_mask_balance_loss = bool(cfg.use_mask_balance_loss)
        self.focal_alpha = float(cfg.focal_alpha)
        self.focal_gamma = float(cfg.focal_gamma)
        self.target_threshold = cfg.target_threshold
        self.gate_regularization_weight = float(cfg.gate_regularization_weight)
        loss_cfg = getattr(cfg, "loss", {}) or {}

        def loss_section(name: str):
            if isinstance(loss_cfg, dict):
                return loss_cfg.get(name, {}) or {}
            return getattr(loss_cfg, name, {}) or {}

        def loss_value(section, name: str, default):
            if isinstance(section, dict):
                return section.get(name, default)
            return getattr(section, name, default)

        self.loss_primary_type = str(
            loss_value(loss_cfg, "primary_type", "focal_bce" if self.use_focal_loss else "bce")
        )
        focal_cfg = loss_section("asymmetric_focal")
        self.asymmetric_focal = AsymmetricFocalLoss(
            alpha_pos=float(loss_value(focal_cfg, "alpha_pos", 0.35)),
            alpha_neg=float(loss_value(focal_cfg, "alpha_neg", 0.65)),
            gamma_pos=float(loss_value(focal_cfg, "gamma_pos", 1.0)),
            gamma_neg=float(loss_value(focal_cfg, "gamma_neg", 2.0)),
            normalization=str(loss_value(focal_cfg, "normalization", "global_mean")),
            positive_term_weight=float(loss_value(focal_cfg, "positive_term_weight", 1.0)),
            negative_term_weight=float(loss_value(focal_cfg, "negative_term_weight", 1.0)),
        )
        local_cfg = loss_section("local_structure")
        local_enable = bool(loss_value(local_cfg, "enable", self.use_ls_loss))
        self.local_structure_enable = local_enable
        self.local_structure_weight = float(loss_value(local_cfg, "weight", self.ls_loss_weight))
        self.structure_loss = SafeLocalStructureLoss(
            patch_size=int(loss_value(local_cfg, "kernel_size", 5)),
            continuity_weight=float(loss_value(local_cfg, "continuity_weight", 0.25)),
            edge_weight=float(loss_value(local_cfg, "edge_weight", 0.75)),
        )
        ring_cfg = loss_section("frequency_ring")
        self.frequency_ring_enable = bool(loss_value(ring_cfg, "enable", False))
        self.frequency_ring_weight = float(loss_value(ring_cfg, "weight", 0.10))
        self.frequency_ring = FrequencyRingLoss(
            radius=int(loss_value(ring_cfg, "radius", 2)),
            mode=str(loss_value(ring_cfg, "mode", "bce")),
        )
        hard_cfg = loss_section("hard_negative")
        self.hard_negative_enable = bool(loss_value(hard_cfg, "enable", False))
        self.hard_negative_exclude_h0 = bool(loss_value(hard_cfg, "exclude_h0", True))
        self.hard_negative_weight = float(loss_value(hard_cfg, "weight", 0.05))
        self.hard_negative = TopKHardNegativeLoss(
            negative_positive_ratio=float(loss_value(hard_cfg, "negative_positive_ratio", 4.0)),
            min_k=int(loss_value(hard_cfg, "min_k", 32)),
            max_k=int(loss_value(hard_cfg, "max_k", 8192)),
        )
        gate_cfg = loss_section("gate_regularization")
        self.gate_regularization_enable = bool(loss_value(gate_cfg, "enable", True))
        self.gate_regularization_weight = float(
            loss_value(gate_cfg, "weight", self.gate_regularization_weight)
        )
        h0_cfg = loss_section("h0")
        self.h0_enable = bool(loss_value(h0_cfg, "enable", False))
        self.h0_weight = float(loss_value(h0_cfg, "weight", 0.05))
        self.h0_loss = H0TopKLoss(
            topk_ratio=float(loss_value(h0_cfg, "topk_ratio", 0.02)),
            min_k=int(loss_value(h0_cfg, "min_k", 32)),
            max_k=int(loss_value(h0_cfg, "max_k", 8192)),
        )
        if self.use_focal_loss and self.use_mask_balance_loss:
            raise ValueError("FreqLineNetV3 enables at most one primary loss: focal or mask-balanced BCE")
        if not 0.0 <= self.focal_alpha <= 1.0:
            raise ValueError(f"focal_alpha must be in [0, 1], got {self.focal_alpha}")
        if self.focal_gamma < 0.0:
            raise ValueError(f"focal_gamma must be non-negative, got {self.focal_gamma}")
        self.use_pair_consistency = bool(cfg.use_pair_consistency)
        self.pair_consistency_weight = float(cfg.pair_consistency_weight)
        self.last_loss_logs: Dict[str, Any] = {}
        self.last_batch_diagnostics: Dict[str, Tensor] = {}
        self.last_input_stats: Dict[str, Tensor] = {}
        self.last_interaction_stats: Dict[str, Tensor] = {}
        self.last_decoder_stats: Dict[str, Tensor] = {}

    def set_local_structure_weight(self, value: float) -> None:
        """Update the effective LS weight while retaining the legacy alias."""
        value = float(value)
        if value < 0.0:
            raise ValueError(f"local structure weight must be non-negative, got {value}")
        self.local_structure_weight = value
        self.ls_loss_weight = value

    @staticmethod
    def _as_4d(x: Tensor, name: str) -> Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.ndim != 4:
            raise ValueError(f"{name} must have shape [B,C,T,F] or [B,T,F], got {tuple(x.shape)}")
        return x

    @staticmethod
    def _equalize(x: Tensor, eps: float = 1e-6) -> Tensor:
        """Vectorized form of the repository's three-bin OTA background equalization."""
        batch, channels, frames, frequencies = x.shape
        spectrum = x.permute(0, 1, 3, 2).reshape(batch * channels, frequencies, frames)
        padded = F.pad(spectrum.unsqueeze(1), (0, 0, 1, 1), mode="replicate").squeeze(1)
        windows = padded.unfold(1, 3, 1).sort(dim=-1).values
        mean = windows.float().mean(dim=-1, keepdim=True).to(windows.dtype)
        accepted = windows < (1.2 * mean)
        denominator = accepted.sum(dim=-1).to(windows.dtype).clamp_min(1.0)
        background = (windows * accepted).sum(dim=-1) / denominator
        residual = spectrum - background
        background_min = background.amin(dim=1, keepdim=True)
        background_range = (background.amax(dim=1, keepdim=True) - background_min).clamp_min(eps)
        compensation = (background - background_min) / background_range
        compensated = residual / (1.0 + compensation + eps)
        value_min = compensated.amin(dim=1, keepdim=True)
        value_range = (compensated.amax(dim=1, keepdim=True) - value_min).clamp_min(eps)
        normalized = (compensated - value_min) / value_range
        return normalized.reshape(batch, channels, frequencies, frames).permute(0, 1, 3, 2)

    def _adapt_input(self, x: Tensor) -> Tensor:
        x_fp32 = torch.nan_to_num(
            x.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        if self.input_mode == "raw":
            adapted = x_fp32
        else:
            with torch.autocast(device_type=x_fp32.device.type, enabled=False):
                equalized = self._equalize(x_fp32)
            adapted = torch.cat((x_fp32, equalized), dim=1) if self.input_mode == "raw_plus_equalized" else equalized
        self.last_input_stats = {
            "mean": adapted.detach().mean(),
            "std": adapted.detach().std(unbiased=False),
            "min": adapted.detach().amin(),
            "max": adapted.detach().amax(),
        }
        if not torch.isfinite(adapted).all():
            raise FloatingPointError("FreqLineNetV3 input adaptation produced non-finite values")
        return adapted

    def _prepare(
        self,
        x: Tensor,
        label: Optional[Tensor] = None,
        valid_mask: Optional[Tensor] = None,
        frame_start: Optional[int] = None,
        crop: bool = True,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor], Optional[int], Tensor]:
        x = self._as_4d(x, "input")
        raw = x
        if label is not None:
            label = self._as_4d(label, "label")
            if label.shape[0] != x.shape[0] or label.shape[-2:] != x.shape[-2:]:
                raise ValueError(f"Input/label shape mismatch: {tuple(x.shape)} vs {tuple(label.shape)}")
        if valid_mask is None:
            valid_mask = torch.ones(
                (x.shape[0], 1, x.shape[-2], x.shape[-1]),
                dtype=torch.float32,
                device=x.device,
            )
        else:
            valid_mask = self._as_4d(valid_mask, "valid_mask").float().clamp(0.0, 1.0)
            if valid_mask.shape[0] != x.shape[0] or valid_mask.shape[-2:] != x.shape[-2:]:
                raise ValueError(
                    f"Input/valid_mask shape mismatch: {tuple(x.shape)} vs {tuple(valid_mask.shape)}"
                )
        frames = x.shape[-2]
        frequencies = min(x.shape[-1], self.freq_num)
        if crop and not self.is_random_length_train and frames > self.frame_num_max:
            max_start = frames - self.frame_num_max
            if frame_start is None:
                frame_start = int(torch.randint(max_start + 1, (1,), device=x.device).item())
            if not 0 <= frame_start <= max_start:
                raise ValueError(f"frame_start={frame_start} is invalid for T={frames}")
            frame_end = frame_start + self.frame_num_max
        else:
            frame_start = 0 if frame_start is None else frame_start
            frame_end = frames
        raw = raw[:, :, frame_start:frame_end, :frequencies]
        valid_mask = valid_mask[:, :1, frame_start:frame_end, :frequencies]
        x = self._adapt_input(raw)
        if label is not None:
            label = label[:, :1, frame_start:frame_end, :frequencies]
            label = prepare_segmentation_target(label, self.target_threshold)
        return x, label, valid_mask, frame_start, raw

    def _segmentation_loss(
        self,
        logits: Tensor,
        target: Tensor,
        is_noise_only: Optional[Tensor] = None,
        valid_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        target = prepare_segmentation_target(target, None)
        if valid_mask is None:
            valid_mask = torch.ones_like(target, dtype=torch.float32)
        else:
            valid_mask = self._as_4d(valid_mask, "valid_mask").float().clamp(0.0, 1.0)
            if valid_mask.shape != target.shape:
                raise ValueError(
                    f"Loss valid_mask shape mismatch: {tuple(valid_mask.shape)} != {tuple(target.shape)}"
                )
        if self.loss_primary_type == "asymmetric_focal":
            primary_parts = self.asymmetric_focal(logits, target, valid_mask)
            primary = primary_parts["loss"]
            loss_focal_positive = primary_parts["loss_pos"]
            loss_focal_negative = primary_parts["loss_neg"]
        elif self.loss_primary_type in ("focal", "focal_bce") or self.use_focal_loss:
            target_for_loss = target.to(logits.dtype)
            bce = F.binary_cross_entropy_with_logits(logits, target_for_loss, reduction="none")
            probability = torch.sigmoid(logits)
            pt = probability * target_for_loss + (1.0 - probability) * (1.0 - target_for_loss)
            alpha = self.focal_alpha * target_for_loss + (1.0 - self.focal_alpha) * (1.0 - target_for_loss)
            valid = valid_mask.to(bce)
            primary = (alpha * (1.0 - pt).pow(self.focal_gamma) * bce * valid).sum() / valid.sum().clamp_min(1.0)
            positive_mask = target_for_loss > 0.5
            negative_mask = ~positive_mask
            positive_mask &= valid_mask > 0.5
            negative_mask &= valid_mask > 0.5
            loss_focal_positive = bce[positive_mask].float().mean() if positive_mask.any() else primary * 0.0
            loss_focal_negative = bce[negative_mask].float().mean() if negative_mask.any() else primary * 0.0
        elif self.loss_primary_type == "mask_balance_bce" or self.use_mask_balance_loss:
            target_for_loss = target.to(logits.dtype)
            valid = valid_mask.to(target_for_loss)
            positive = (target_for_loss * valid).sum()
            negative = ((1.0 - target_for_loss) * valid).sum()
            pos_weight = (negative / positive.clamp_min(1.0)).clamp(1.0, 20.0)
            bce = F.binary_cross_entropy_with_logits(logits, target_for_loss, reduction="none", pos_weight=pos_weight)
            primary = (bce * valid).sum() / valid.sum().clamp_min(1.0)
            loss_focal_positive = primary * 0.0
            loss_focal_negative = primary * 0.0
        else:
            valid = valid_mask.to(logits)
            bce = F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype), reduction="none")
            primary = (bce * valid).sum() / valid.sum().clamp_min(1.0)
            loss_focal_positive = primary * 0.0
            loss_focal_negative = primary * 0.0
        if self.local_structure_enable and self.use_ls_loss:
            structure = self.structure_loss(logits[:, 0], target[:, 0], valid_mask[:, 0])
            local_structure_weight = self.local_structure_weight
        else:
            structure = logits.sum() * 0.0
            local_structure_weight = 0.0
            self.structure_loss.last_stats = {
                "loss_ls_continuity": structure.detach(),
                "loss_ls_edge": structure.detach(),
                "loss_ls_total": structure.detach(),
            }
        ring_parts = self.frequency_ring(logits, target, valid_mask) if self.frequency_ring_enable else {
            "loss": logits.sum() * 0.0,
            "ring_pixel_count": logits.new_tensor(0.0).detach(),
            "probability_on_ring": logits.sum().detach() * 0.0,
        }
        if is_noise_only is None:
            h0_mask = target.sum(dim=(1, 2, 3)) <= 0.0
            h0_source = "target_empty_fallback"
        else:
            h0_mask = torch.as_tensor(is_noise_only, device=target.device, dtype=torch.bool).flatten()
            if h0_mask.numel() != logits.shape[0]:
                raise ValueError(
                    "is_noise_only must contain one flag per sample, "
                    f"got {h0_mask.numel()} for batch {logits.shape[0]}"
                )
            h0_source = "explicit_metadata"
        h1_mask = ~h0_mask
        hard_logits = logits[h1_mask] if self.hard_negative_exclude_h0 else logits
        hard_target = target[h1_mask] if self.hard_negative_exclude_h0 else target
        hard_valid = valid_mask[h1_mask] if self.hard_negative_exclude_h0 else valid_mask
        hard_parts = self.hard_negative(hard_logits, hard_target, hard_valid) if self.hard_negative_enable else {
            "loss": logits.sum() * 0.0,
            "hard_negative_k_mean": logits.new_tensor(0.0).detach(),
            "hard_negative_prob_mean": logits.sum().detach() * 0.0,
            "hard_negative_prob_max": logits.sum().detach() * 0.0,
        }
        h0_parts = self.h0_loss(logits, h0_mask, valid_mask) if self.h0_enable else {
            "loss": logits.sum() * 0.0,
            "h0_fraction": h0_mask.float().mean().detach(),
            "h0_max_probability": logits.sum().detach() * 0.0,
            "h0_topk_probability": logits.sum().detach() * 0.0,
        }
        h0_probability = torch.sigmoid(logits.float())[h0_mask]
        h0_false_alarm_count = (h0_probability > 0.5).sum().float() if h0_probability.numel() else logits.sum().detach() * 0.0
        h0_pixel_count = logits.new_tensor(float(h0_probability.numel()))
        gate_values = [
            block.last_gate_reg
            for block in getattr(self.network, "interactions", [])
            if getattr(block, "last_gate_reg", None) is not None
        ]
        if gate_values and self.gate_regularization_enable:
            gate_reg = torch.stack([item.float() for item in gate_values]).mean()
        else:
            gate_reg = logits.sum() * 0.0
        total = (
            primary
            + local_structure_weight * structure
            + self.frequency_ring_weight * ring_parts["loss"]
            + self.hard_negative_weight * hard_parts["loss"]
            + self.gate_regularization_weight * gate_reg
            + self.h0_weight * h0_parts["loss"]
        )
        primary_name = self.loss_primary_type
        self.last_loss_logs = {
            "loss_primary": primary.detach(),
            "loss_asymmetric_focal": primary.detach() if self.loss_primary_type == "asymmetric_focal" else logits.sum() * 0.0,
            "loss_focal_positive": loss_focal_positive.detach(),
            "loss_focal_negative": loss_focal_negative.detach(),
            "loss_focal": primary.detach() if self.use_focal_loss or self.loss_primary_type == "asymmetric_focal" else logits.sum() * 0.0,
            "loss_bce": primary.detach() if self.loss_primary_type in ("bce", "mask_balance_bce") else logits.sum() * 0.0,
            "loss_ls": structure.detach(),
            "loss_ls_continuity": self.structure_loss.last_stats["loss_ls_continuity"],
            "loss_ls_edge": self.structure_loss.last_stats["loss_ls_edge"],
            "loss_ring": ring_parts["loss"].detach(),
            "loss_hard_negative": hard_parts["loss"].detach(),
            "loss_gate_reg": gate_reg.detach(),
            "loss_h0": h0_parts["loss"].detach(),
            "loss_total": total.detach(),
            "ring_pixel_count": ring_parts["ring_pixel_count"],
            "probability_on_ring": ring_parts["probability_on_ring"],
            "hard_negative_k_mean": hard_parts["hard_negative_k_mean"],
            "hard_negative_prob_mean": hard_parts["hard_negative_prob_mean"],
            "hard_negative_prob_max": hard_parts["hard_negative_prob_max"],
            "hard_negative_h1_fraction": h1_mask.float().mean().detach(),
            "hard_negative_exclude_h0": self.hard_negative_exclude_h0,
            "h0_fraction": h0_parts["h0_fraction"],
            "h0_source": h0_source,
            "h0_max_probability": h0_parts.get("h0_max_probability", logits.sum().detach() * 0.0),
            "h0_topk_probability": h0_parts.get("h0_topk_probability", logits.sum().detach() * 0.0),
            "h0_false_alarm_count": h0_false_alarm_count.detach(),
            "h0_pixel_count": h0_pixel_count.detach(),
        }
        self.last_loss_logs["primary_loss_type"] = primary_name
        # Keep the hot training path vectorized.  Validation adds the optional
        # per-frame false-alarm geometry diagnostics in the task module.
        self.last_batch_diagnostics = compute_segmentation_diagnostics(
            logits, target, valid_mask=valid_mask
        )
        return total, structure

    def _forward_loss(
        self,
        x: Tensor,
        label: Tensor,
        frame_start: Optional[int] = None,
        crop: bool = True,
        is_noise_only: Optional[Tensor] = None,
        valid_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, int]:
        prepared, target, valid_mask, frame_start, _ = self._prepare(
            x,
            label,
            valid_mask=valid_mask,
            frame_start=frame_start,
            crop=crop,
        )
        logits = self.network(prepared)
        self.last_decoder_stats = dict(getattr(self.network.decoder, "last_stats", {}))
        if target is None or logits.shape != target.shape:
            raise ValueError(f"Prediction/target shape mismatch: {logits.shape} vs {None if target is None else target.shape}")
        total, structure = self._segmentation_loss(
            logits, target, is_noise_only=is_noise_only, valid_mask=valid_mask
        )
        self.last_interaction_stats = {
            f"stage{index}_{name}": value
            for index, block in enumerate(self.network.interactions)
            for name, value in getattr(block, "last_stats", {}).items()
        }
        return logits, target, total, frame_start

    def forward(self, x: Tensor) -> Tensor:
        prepared, _, _, _, _ = self._prepare(x, crop=False)
        return self.network(prepared)

    def forward_train(
        self,
        x: Tensor,
        label: Tensor,
        is_noise_only: Optional[Tensor] = None,
        valid_mask: Optional[Tensor] = None,
    ):
        _, _, total, _ = self._forward_loss(
            x, label, is_noise_only=is_noise_only, valid_mask=valid_mask
        )
        return self.last_loss_logs["loss_ls"], total

    def forward_val(
        self,
        x: Tensor,
        label: Tensor,
        is_noise_only: Optional[Tensor] = None,
        valid_mask: Optional[Tensor] = None,
    ):
        # Validation and inference never use the training random crop.
        logits, target, total, _ = self._forward_loss(
            x,
            label,
            frame_start=0,
            crop=False,
            is_noise_only=is_noise_only,
            valid_mask=valid_mask,
        )
        return self.last_loss_logs["loss_ls"], total, torch.sigmoid(logits[:, 0]), target[:, 0], logits[:, 0]

    def forward_inference(
        self,
        x: Tensor,
        label: Tensor,
        return_features: bool = False,
        return_logits: bool = False,
        valid_mask: Optional[Tensor] = None,
    ):
        prepared, target, _, _, raw = self._prepare(
            x, label, valid_mask=valid_mask, crop=False
        )
        if return_features:
            logits, features = self.network.forward_with_features(prepared)
            return raw[:, 0], torch.sigmoid(logits[:, 0]), target[:, 0], features
        logits = self.network(prepared)
        if return_logits:
            return raw[:, 0], torch.sigmoid(logits[:, 0]), target[:, 0], logits[:, 0]
        return raw[:, 0], torch.sigmoid(logits[:, 0]), target[:, 0]

    def forward_inference_x(self, x: Tensor):
        prepared, _, _, _, raw = self._prepare(x, crop=False)
        logits = self.network(prepared)
        return raw[:, 0], torch.sigmoid(logits[:, 0])

    def forward_pair(
        self,
        pos_x: Tensor,
        pos_label: Tensor,
        neg_x: Tensor,
        neg_label: Tensor,
        pos_valid_mask: Optional[Tensor] = None,
        neg_valid_mask: Optional[Tensor] = None,
    ):
        pos_logits, _, pos_loss, frame_start = self._forward_loss(
            pos_x, pos_label, valid_mask=pos_valid_mask
        )
        pos_logs = dict(self.last_loss_logs)
        neg_logits, _, neg_loss, _ = self._forward_loss(
            neg_x, neg_label, frame_start=frame_start, valid_mask=neg_valid_mask
        )
        neg_logs = dict(self.last_loss_logs)
        if pos_logits.shape != neg_logits.shape:
            raise ValueError(f"Pair prediction shape mismatch: {pos_logits.shape} != {neg_logits.shape}")
        consistency = F.mse_loss(torch.sigmoid(pos_logits), torch.sigmoid(neg_logits))
        total = pos_loss + neg_loss + self.pair_consistency_weight * consistency
        component_names = (
            "loss_primary", "loss_asymmetric_focal", "loss_focal_positive",
            "loss_focal_negative", "loss_focal", "loss_bce", "loss_ls",
            "loss_ls_continuity", "loss_ls_edge", "loss_ring",
            "loss_hard_negative", "loss_gate_reg", "loss_h0",
        )
        self.last_loss_logs = {
            name: pos_logs.get(name, consistency.detach() * 0.0)
            + neg_logs.get(name, consistency.detach() * 0.0)
            for name in component_names
        }
        self.last_loss_logs.update({
            "loss_consistency": consistency.detach(),
            "loss_total": total.detach(),
        })
        return consistency, total

    @staticmethod
    def _clean_state_dict(state_dict: Dict[str, Tensor]) -> OrderedDict:
        cleaned = OrderedDict()
        wrapper_prefixes = ("model.", "module.")
        for key, value in state_dict.items():
            while True:
                prefix = next((candidate for candidate in wrapper_prefixes if key.startswith(candidate)), None)
                if prefix is None:
                    break
                key = key[len(prefix):]
            if key.startswith("encoder."):
                key = "network." + key[len("encoder."):]
            cleaned[key] = value
        return cleaned

    @staticmethod
    def build(cfg: FreqLineNetV3ModelConfig, checkpoint: Optional[str], **kwargs):
        model = FreqLineNetV3Model(cfg)
        if checkpoint:
            checkpoint_data = torch.load(checkpoint, map_location="cpu")
            state_dict = checkpoint_data.get("state_dict", checkpoint_data)
            cleaned = FreqLineNetV3Model._clean_state_dict(state_dict)
            incompatible = model.load_state_dict(cleaned, strict=False)
            loaded = len(model.state_dict()) - len(incompatible.missing_keys)
            if loaded <= 0:
                raise RuntimeError(f"No FreqLineNetV3 parameters were loaded from {checkpoint}")
            if incompatible.missing_keys:
                print(
                    "FreqLineNetV3 checkpoint compatibility warning: "
                    f"missing={incompatible.missing_keys[:8]}"
                )
            print(
                f"FreqLineNetV3 loaded {checkpoint}: {loaded} tensors, "
                f"missing={len(incompatible.missing_keys)}, unexpected={len(incompatible.unexpected_keys)}"
            )
        return model
