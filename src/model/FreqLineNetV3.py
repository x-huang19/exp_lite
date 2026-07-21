"""Training-compatible wrapper for the independent FreqLineNetV3 network."""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torch import Tensor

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
    frame_num_max: int = 256
    freq_num: int = 256
    is_random_length_train: bool = False
    use_ls_loss: bool = True
    ls_loss_weight: float = 0.1
    use_focal_loss: bool = False
    use_mask_balance_loss: bool = False
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    use_pair_consistency: bool = False
    pair_consistency_weight: float = 0.1


class SafeLocalStructureLoss(nn.Module):
    """Local continuity/edge loss with a finite zero for empty masks."""

    def __init__(self, patch_size: int = 5):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        if logits.shape != target.shape:
            raise ValueError(f"Loss shape mismatch: {logits.shape} != {target.shape}")
        probability = torch.sigmoid(logits).unsqueeze(1)
        target = (target > 0.5).to(probability.dtype).unsqueeze(1)
        padding = self.patch_size // 2
        pred_patches = F.unfold(probability, self.patch_size, padding=padding)
        target_patches = F.unfold(target, self.patch_size, padding=padding)
        center_index = (self.patch_size * self.patch_size) // 2
        positive_centers = target_patches[:, center_index] > 0.5
        if not bool(positive_centers.any()):
            return logits.sum() * 0.0
        center = pred_patches[:, center_index:center_index + 1]
        positive_count = target_patches.sum(dim=1).clamp_min(1.0)
        negative_mask = 1.0 - target_patches
        negative_count = negative_mask.sum(dim=1).clamp_min(1.0)
        continuity = (((pred_patches - center) ** 2) * target_patches).sum(dim=1) / positive_count
        edge = ((pred_patches ** 2) * negative_mask).sum(dim=1) / negative_count
        per_center = 0.5 * (continuity + edge)
        return per_center[positive_centers].mean()


class FreqLineNetV3Model(LightningModule):
    def __init__(self, cfg: FreqLineNetV3ModelConfig):
        super().__init__()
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
        self.use_pair_consistency = bool(cfg.use_pair_consistency)
        self.pair_consistency_weight = float(cfg.pair_consistency_weight)
        self.structure_loss = SafeLocalStructureLoss()
        self.last_loss_logs: Dict[str, Tensor] = {}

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
        x = torch.nan_to_num(x)
        if self.input_mode == "raw":
            return x
        equalized = self._equalize(x)
        if self.input_mode == "raw_plus_equalized":
            return torch.cat((x, equalized), dim=1)
        return equalized

    def _prepare(
        self,
        x: Tensor,
        label: Optional[Tensor] = None,
        frame_start: Optional[int] = None,
        crop: bool = True,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[int], Tensor]:
        x = self._as_4d(x, "input")
        raw = x
        if label is not None:
            label = self._as_4d(label, "label")
            if label.shape[0] != x.shape[0] or label.shape[-2:] != x.shape[-2:]:
                raise ValueError(f"Input/label shape mismatch: {tuple(x.shape)} vs {tuple(label.shape)}")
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
        x = self._adapt_input(raw)
        if label is not None:
            label = label[:, :1, frame_start:frame_end, :frequencies]
        return x, label, frame_start, raw

    def _segmentation_loss(self, logits: Tensor, target: Tensor) -> Tuple[Tensor, Tensor]:
        target = target.to(logits.dtype).clamp(0.0, 1.0)
        if self.use_focal_loss:
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            probability = torch.sigmoid(logits)
            pt = probability * target + (1.0 - probability) * (1.0 - target)
            alpha = self.focal_alpha * target + (1.0 - self.focal_alpha) * (1.0 - target)
            primary = (alpha * (1.0 - pt).pow(self.focal_gamma) * bce).mean()
        elif self.use_mask_balance_loss:
            positive = target.sum()
            negative = target.numel() - positive
            pos_weight = (negative / positive.clamp_min(1.0)).clamp(1.0, 20.0)
            primary = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
        else:
            primary = F.binary_cross_entropy_with_logits(logits, target)
        structure = self.structure_loss(logits[:, 0], target[:, 0]) if self.use_ls_loss else logits.sum() * 0.0
        total = primary + self.ls_loss_weight * structure
        self.last_loss_logs = {
            "loss_bce": primary.detach(),
            "loss_ls": structure.detach(),
            "loss_total": total.detach(),
        }
        return total, structure

    def _forward_loss(
        self, x: Tensor, label: Tensor, frame_start: Optional[int] = None
    ) -> Tuple[Tensor, Tensor, Tensor, int]:
        prepared, target, frame_start, _ = self._prepare(x, label, frame_start, crop=True)
        logits = self.network(prepared)
        if target is None or logits.shape != target.shape:
            raise ValueError(f"Prediction/target shape mismatch: {logits.shape} vs {None if target is None else target.shape}")
        total, structure = self._segmentation_loss(logits, target)
        return logits, target, total, frame_start

    def forward(self, x: Tensor) -> Tensor:
        prepared, _, _, _ = self._prepare(x, crop=False)
        return self.network(prepared)

    def forward_train(self, x: Tensor, label: Tensor):
        _, _, total, _ = self._forward_loss(x, label)
        return self.last_loss_logs["loss_ls"], total

    def forward_val(self, x: Tensor, label: Tensor):
        logits, target, total, _ = self._forward_loss(x, label)
        return self.last_loss_logs["loss_ls"], total, torch.sigmoid(logits[:, 0]), target[:, 0]

    def forward_inference(self, x: Tensor, label: Tensor, return_features: bool = False):
        prepared, target, _, raw = self._prepare(x, label, crop=False)
        if return_features:
            logits, features = self.network.forward_with_features(prepared)
            return raw[:, 0], torch.sigmoid(logits[:, 0]), target[:, 0], features
        logits = self.network(prepared)
        return raw[:, 0], torch.sigmoid(logits[:, 0]), target[:, 0]

    def forward_inference_x(self, x: Tensor):
        prepared, _, _, raw = self._prepare(x, crop=False)
        logits = self.network(prepared)
        return raw[:, 0], torch.sigmoid(logits[:, 0])

    def forward_pair(self, pos_x: Tensor, pos_label: Tensor, neg_x: Tensor, neg_label: Tensor):
        pos_logits, _, pos_loss, frame_start = self._forward_loss(pos_x, pos_label)
        pos_logs = dict(self.last_loss_logs)
        neg_logits, _, neg_loss, _ = self._forward_loss(neg_x, neg_label, frame_start)
        neg_logs = dict(self.last_loss_logs)
        if pos_logits.shape != neg_logits.shape:
            raise ValueError(f"Pair prediction shape mismatch: {pos_logits.shape} != {neg_logits.shape}")
        consistency = F.mse_loss(torch.sigmoid(pos_logits), torch.sigmoid(neg_logits))
        total = pos_loss + neg_loss + self.pair_consistency_weight * consistency
        self.last_loss_logs = {
            "loss_bce": pos_logs["loss_bce"] + neg_logs["loss_bce"],
            "loss_ls": pos_logs["loss_ls"] + neg_logs["loss_ls"],
            "loss_consistency": consistency.detach(),
            "loss_total": total.detach(),
        }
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
            print(
                f"FreqLineNetV3 loaded {checkpoint}: {loaded} tensors, "
                f"missing={len(incompatible.missing_keys)}, unexpected={len(incompatible.unexpected_keys)}"
            )
        return model
