"""Local trajectory correlation volume for spectrogram line detection."""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.module.blocks.ridge_encoder import build_activation, build_norm


def _cfg_get(cfg, name, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _shift_tensor(x: torch.Tensor, shift_t: int, shift_f: int, pad_mode: str = "replicate") -> torch.Tensor:
    """Shift a [B,C,T,F] tensor by (shift_t, shift_f) with padding.

    Positive shift_t means the output at time t contains the input at time t+shift_t
    (i.e. looking into the future). Positive shift_f looks at higher frequencies.
    """
    b, c, t, f = x.shape
    pad_top = max(-shift_t, 0)
    pad_bottom = max(shift_t, 0)
    pad_left = max(-shift_f, 0)
    pad_right = max(shift_f, 0)
    x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode=pad_mode)
    start_t = max(shift_t, 0)
    start_f = max(shift_f, 0)
    return x[:, :, start_t : start_t + t, start_f : start_f + f]


def _build_valid_mask(t: int, f: int, shift_t: int, shift_f: int, device: torch.device) -> torch.Tensor:
    """Return a [T,F] boolean mask that is True where the shift stays inside the original tensor."""
    tt = torch.arange(t, device=device)
    ff = torch.arange(f, device=device)
    source_t = tt + shift_t
    source_f = ff + shift_f
    valid_t = (source_t >= 0) & (source_t < t)
    valid_f = (source_f >= 0) & (source_f < f)
    return valid_t.unsqueeze(1) & valid_f.unsqueeze(0)


class TrajectoryCorrelation(nn.Module):
    """Compute a local correlation volume at a given feature stage.

    Output correlation shape: [B, N_lag, N_offset, T, F]
    trajectory_confidence shape: [B, 1, T, F]
    offset_logits shape: [B, N_lag, N_offset, T, F]
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int = 32,
        temporal_lags: Sequence[int] = (1, 2, 4, 8),
        frequency_offsets: Sequence[int] = (-3, -2, -1, 0, 1, 2, 3),
        normalize_qk: bool = True,
        temperature: float = 0.2,
        correlation_conv_kernel: Sequence[int] = (3, 3),
        norm: str = "group",
        activation: str = "gelu",
        enable: bool = True,
        null_enabled: bool = False,
        structure_channels: Optional[int] = None,
        candidate_score: str = "category",
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.temporal_lags = tuple(int(v) for v in temporal_lags)
        self.frequency_offsets = tuple(int(v) for v in frequency_offsets)
        self.normalize_qk = bool(normalize_qk)
        self.temperature = float(temperature)
        self.enable = bool(enable)
        self.null_enabled = bool(null_enabled)
        self.candidate_score = str(candidate_score)
        if self.candidate_score not in ("category", "shared_correlation"):
            raise ValueError(f"unknown candidate_score: {self.candidate_score}")
        if self.candidate_score == "shared_correlation" and self.null_enabled:
            raise ValueError("shared_correlation currently supports A2 without null")

        if not self.enable:
            self.q_proj = self.k_proj = None
            self.structure_encoder = None
            self.confidence_head = None
            self.null_logits_head = None
            return

        self.q_proj = nn.Conv2d(self.in_channels, self.embed_dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(self.in_channels, self.embed_dim, kernel_size=1, bias=False)

        num_pairs = len(self.temporal_lags) * len(self.frequency_offsets)
        mid_ch = int(structure_channels) if structure_channels is not None else max(num_pairs, 16)
        k_t, k_f = correlation_conv_kernel
        padding_t = k_t // 2
        padding_f = k_f // 2
        self.structure_encoder = nn.Sequential(
            nn.Conv2d(num_pairs, mid_ch, kernel_size=(k_t, k_f), padding=(padding_t, padding_f), groups=1, bias=False),
            build_norm(norm, mid_ch),
            build_activation(activation),
        )
        # A2-S extends the existing per-lag offset projection by one null
        # logit; it does not add a second correspondence subnetwork.
        # With one non-null candidate the offset probability is identically
        # one; omit the otherwise unidentifiable/dead prediction head. This
        # keeps fixed-frequency controls on the same aligned fusion path.
        self.offset_logits_head = None if (self.candidate_score == "shared_correlation" or
                                            (len(self.frequency_offsets) == 1 and not self.null_enabled)) else nn.Conv2d(
            mid_ch, num_pairs + (len(self.temporal_lags) if self.null_enabled else 0),
            kernel_size=1, bias=True,
        )
        # A single scale is shared by every lag and offset. No category-specific
        # bias; init exp(0)=1 preserves the actual Q/K correlation scale.
        self.shared_score_log_scale = (nn.Parameter(torch.zeros(()))
                                       if self.candidate_score == "shared_correlation" else None)
        if self.null_enabled:
            self.null_logits_head = None
            self.confidence_head = None
        else:
            self.confidence_head = nn.Sequential(
                nn.Conv2d(mid_ch, 1, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
            self.null_logits_head = None

    def _compute_correlation(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns correlation [B,N_lag,N_offset,T,F] and valid_mask [B,N_lag,N_offset,T,F]."""
        b, c, t, f = q.shape
        device = q.device
        correlations = []
        valid_masks = []
        scale = 1.0 / max(self.temperature, 1e-6) if self.normalize_qk else 1.0 / math.sqrt(self.embed_dim)

        for lag in self.temporal_lags:
            for offset in self.frequency_offsets:
                k_shifted = _shift_tensor(k, lag, offset)
                corr = (q * k_shifted).sum(dim=1, keepdim=True) * scale
                correlations.append(corr)
                valid = _build_valid_mask(t, f, lag, offset, device).unsqueeze(0).unsqueeze(0).expand(b, 1, -1, -1)
                valid_masks.append(valid)

        correlation = torch.cat(correlations, dim=1)  # [B, N_pairs, T, F]
        valid_mask = torch.cat(valid_masks, dim=1)  # [B, N_pairs, T, F]
        n_lag = len(self.temporal_lags)
        n_offset = len(self.frequency_offsets)
        correlation = correlation.view(b, n_lag, n_offset, t, f)
        valid_mask = valid_mask.view(b, n_lag, n_offset, t, f)
        return correlation, valid_mask

    def forward(self, feature: torch.Tensor) -> Dict[str, torch.Tensor]:
        if not self.enable or self.q_proj is None:
            b, c, t, f = feature.shape
            n_lag = len(self.temporal_lags)
            n_offset = len(self.frequency_offsets)
            dummy = feature.new_zeros(b, n_lag, n_offset, t, f)
            return {
                "trajectory_correlation": dummy,
                "offset_logits": dummy,
                # Neutral confidence = 1 so a disabled correlation stage can
                # never zero out the mixer's temporal delta downstream.
                "trajectory_confidence": feature.new_ones(b, 1, t, f),
                "correlation_valid_mask": dummy.new_ones(b, n_lag, n_offset, t, f).bool(),
            }

        q = self.q_proj(feature)
        k = self.k_proj(feature)
        if self.normalize_qk:
            q = F.normalize(q, dim=1, eps=1e-6)
            k = F.normalize(k, dim=1, eps=1e-6)

        correlation, valid_mask = self._compute_correlation(q, k)
        b, n_lag, n_offset, t, f = correlation.shape

        # Structure encoding over (lag, offset) dimension.
        # Invalid cells carry replicate-padded content, never real similarity
        # evidence: neutral-fill them to zero before encoding so fabricated
        # correlations cannot reach the structure encoder (semantics-fixes S3).
        corr_pairs = correlation.view(b, n_lag * n_offset, t, f)
        flat_valid = valid_mask.view(b, n_lag * n_offset, t, f)
        corr_pairs_in = corr_pairs.masked_fill(~flat_valid, 0.0)
        encoded = self.structure_encoder(corr_pairs_in)
        projected_logits = (encoded.new_zeros(b, n_lag, t, f) if self.offset_logits_head is None
                            else self.offset_logits_head(encoded))
        if self.null_enabled:
            joint_logits = projected_logits.view(b, n_lag, n_offset + 1, t, f)
            offset_logits, null_logits = joint_logits[:, :, :-1], joint_logits[:, :, -1:]
            joint_valid = torch.cat([valid_mask, torch.ones_like(null_logits, dtype=torch.bool)], dim=2)
            correspondence_probs = F.softmax(joint_logits.masked_fill(~joint_valid, float("-inf")), dim=2)
            confidence = None
        else:
            offset_logits = (correlation * self.shared_score_log_scale.exp()
                             if self.candidate_score == "shared_correlation"
                             else projected_logits.view(b, n_lag, n_offset, t, f))
            confidence = self.confidence_head(encoded).view(b, 1, t, f)
            joint_logits = joint_valid = correspondence_probs = null_logits = None

        # Diagnostics.
        with torch.no_grad():
            corr_valid = correlation[valid_mask]
            corr_max = correlation.amax(dim=(1, 2), keepdim=True)
            flat_correlation = corr_pairs
            corr_softmax = F.softmax(flat_correlation.masked_fill(~flat_valid, -1e4), dim=1)
            corr_softmax = corr_softmax * flat_valid.to(corr_softmax)
            corr_softmax = corr_softmax / corr_softmax.sum(dim=1, keepdim=True).clamp_min(1e-8)
            entropy = -(corr_softmax * torch.log(corr_softmax.clamp_min(1e-8))).sum(dim=1).mean(dim=(1, 2), keepdim=True)

        logs = {
            "traj/correlation_max_mean": corr_max.mean().detach(),
            "traj/correlation_mean": corr_valid.mean().detach() if corr_valid.numel() else correlation.mean().detach(),
            "traj/correlation_entropy": entropy.mean().detach(),
            "traj/valid_candidate_mean": flat_valid.float().mean().detach(),
            "traj/all_invalid_pair_ratio": (~flat_valid).all(dim=1).float().mean().detach(),
        }

        if confidence is not None:
            logs["traj/confidence_mean"] = confidence.mean().detach()
        if correspondence_probs is not None:
            logs["traj/null_mass_mean"] = correspondence_probs[:, :, -1].mean().detach()
        out = {
            "trajectory_correlation": correlation,
            "offset_logits": offset_logits,
            "correlation_valid_mask": valid_mask,
            **logs,
        }
        if self.null_enabled:
            out.update({
                "correspondence_logits": joint_logits,
                "correspondence_valid_mask": joint_valid,
                "correspondence_probs": correspondence_probs,
                "null_logits": null_logits,
            })
        else:
            out["trajectory_confidence"] = confidence
        return out

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, embed_dim={self.embed_dim}, "
            f"lags={self.temporal_lags}, offsets={self.frequency_offsets}, "
            f"normalize_qk={self.normalize_qk}, enable={self.enable}"
        )
