"""Trajectory-aligned temporal aggregation at L3."""

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.module.blocks.line_reasoner import TemporalConvSSMBlock
from src.module.blocks.ridge_encoder import build_activation, build_norm
from src.module.blocks.trajectory_correlation import _shift_tensor


def _cfg_get(cfg, name, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


class DriftAwareFrequencyMixing(nn.Module):
    """Reused-style frequency-drift mixing with multiple kernel/dilation branches."""

    def __init__(
        self,
        channels: int,
        kernel_sizes: Sequence[int] = (5, 7),
        dilations: Sequence[int] = (1, 2),
        norm: str = "group",
        activation: str = "gelu",
        enable: bool = True,
    ):
        super().__init__()
        self.enable = enable
        if not enable:
            self.net = nn.Identity()
            return
        branches = []
        for kernel_size in kernel_sizes:
            for dilation in dilations:
                pad_f = (kernel_size - 1) * dilation // 2
                branches.append(
                    nn.Sequential(
                        nn.Conv2d(
                            channels,
                            channels,
                            kernel_size=(1, kernel_size),
                            padding=(0, pad_f),
                            dilation=(1, dilation),
                            groups=channels,
                            bias=False,
                        ),
                        nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                        build_norm(norm, channels),
                        build_activation(activation),
                    )
                )
        self.branches = nn.ModuleList(branches)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * len(branches), channels, kernel_size=1, bias=False),
            build_norm(norm, channels),
            build_activation(activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enable:
            return x
        return x + self.fuse(torch.cat([branch(x) for branch in self.branches], dim=1))


class TrajectoryAlignedMixer(nn.Module):
    """Align L3 features along estimated trajectories and mix temporally."""

    def __init__(
        self,
        channels: int,
        temporal_lags: Sequence[int] = (1, 2, 4, 8),
        frequency_offsets: Sequence[int] = (-3, -2, -1, 0, 1, 2, 3),
        short_kernel: int = 5,
        long_kernel: int = 9,
        groups: int = 4,
        use_bidirectional: bool = True,
        long_mixer_type: str = "conv_ssm",
        align_channels: int = 32,
        norm: str = "group",
        activation: str = "gelu",
        residual_scale_init: float = 0.05,
        residual_scale_max: float = 0.30,
        enable: bool = True,
        enable_alignment: bool = True,
        null_enabled: bool = False,
    ):
        super().__init__()
        self.channels = int(channels)
        self.temporal_lags = tuple(int(v) for v in temporal_lags)
        self.frequency_offsets = tuple(int(v) for v in frequency_offsets)
        self.use_bidirectional = bool(use_bidirectional)
        self.long_mixer_type = str(long_mixer_type).lower()
        self.align_channels = int(align_channels)
        self.enable = bool(enable)
        self.null_enabled = bool(null_enabled)
        # Alignment heads are only meaningful when a correlation stage feeds
        # them; rungs without correlation omit them entirely so no trainable
        # parameter is left out of the loss graph (semantics-fixes S1).
        self.enable_alignment = bool(enable_alignment)
        self.residual_scale_init = float(residual_scale_init)
        self.residual_scale_max = float(residual_scale_max)
        if self.align_channels <= 0:
            raise ValueError("align_channels must be positive")
        if not 0.0 < self.residual_scale_init < self.residual_scale_max:
            raise ValueError("residual_scale_init must satisfy 0 < init < residual_scale_max")

        if not self.enable:
            self.drift = nn.Identity()
            self.short_temporal = nn.Identity()
            self.long_temporal = nn.Identity()
            self.align_proj = None
            self.lag_weight_proj = None
            self.value_proj = None
            self.value_out = None
            self.residual_scale_param = None
            return

        self.drift = DriftAwareFrequencyMixing(
            self.channels,
            kernel_sizes=(5, 7),
            dilations=(1, 2),
            norm=norm,
            activation=activation,
            enable=True,
        )
        self.short_temporal = nn.Sequential(
            nn.Conv2d(
                self.channels,
                self.channels,
                kernel_size=(short_kernel, 1),
                padding=(short_kernel // 2, 0),
                groups=self.channels,
                bias=False,
            ),
            build_norm(norm, self.channels),
            build_activation(activation),
        )

        if self.long_mixer_type == "conv_ssm":
            self.long_temporal = TemporalConvSSMBlock(
                self.channels,
                kernel_size=long_kernel,
                groups=groups,
                depth=1,
                norm="layer",
                activation=activation,
            )
        else:
            raise ValueError(f"Unsupported long_mixer_type: {self.long_mixer_type}")

        # Project concatenation [current, aligned contexts] back to channels.
        # Omitted entirely on non-alignment rungs.
        if self.enable_alignment:
            self.align_proj = nn.Sequential(
                nn.Conv2d(self.channels * 2, self.channels, kernel_size=1, bias=False),
                build_norm(norm, self.channels),
                build_activation(activation),
            )

            # Predict lag weights [B, N_lag, T, F].
            self.lag_weight_proj = nn.Sequential(
                nn.Conv2d(self.channels, len(self.temporal_lags), kernel_size=1, bias=True),
            )

            # Perform offset alignment in a compact value space.
            self.value_proj = nn.Conv2d(self.channels, self.align_channels, kernel_size=1, bias=False)
            self.value_out = nn.Conv2d(self.align_channels, self.channels, kernel_size=1, bias=False)
        else:
            self.align_proj = None
            self.lag_weight_proj = None
            self.value_proj = None
            self.value_out = None

        # Learnable strictly positive, bounded residual scale.
        ratio = self.residual_scale_init / self.residual_scale_max
        init = math.log(ratio / (1.0 - ratio))
        self.residual_scale_param = nn.Parameter(torch.tensor(init, dtype=torch.float32))

    def _soft_align(
        self,
        x: torch.Tensor,
        alignment_logits: torch.Tensor,
        valid_mask: torch.Tensor,
        lag_weights: torch.Tensor,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Use learned offset logits to soft-sample neighbor features for each lag.

        Mask-aware normalization (semantics-fixes S3): softmax support is
        restricted to valid candidates, weights are renormalized over the
        valid support only, and a lag whose candidate set is entirely invalid
        contributes a neutral zero. A location where every lag is invalid
        therefore receives a zero aligned context instead of a uniform
        average over replicate-padded content.

        Returns the lag-weighted aligned context [B,C,T,F] and per-lag
        offset-distribution entropy over valid support [B,N_lag,1,1].
        """
        b, c, t, f = x.shape
        n_lag = len(self.temporal_lags)
        n_offset = len(self.frequency_offsets)

        logits = alignment_logits.view(b, n_lag, n_offset, t, f)
        # 1e-8 underflows in FP16: normalize invalid/all-invalid rows in FP32.
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        logits = logits.masked_fill(~valid_mask, -1e4)
        weights = F.softmax(logits, dim=2)
        # Zero out invalid candidates, then renormalize over valid support.
        weights = weights * valid_mask.to(weights.dtype)
        offset_mass = weights.sum(dim=2, keepdim=True)  # [B,N_lag,1,T,F]
        weights = weights / offset_mass.clamp_min(1e-8)  # all-invalid rows -> exact zeros
        lag_valid = (offset_mass.squeeze(2) > 0).to(x.dtype)  # [B,N_lag,T,F]

        aligned_context = torch.zeros_like(x)
        for lag_idx, lag in enumerate(self.temporal_lags):
            aligned_lag = torch.zeros_like(x)
            for offset_idx, offset in enumerate(self.frequency_offsets):
                shifted = _shift_tensor(x, lag, offset)
                aligned_lag = aligned_lag + shifted * weights[:, lag_idx, offset_idx : offset_idx + 1]
            # Invalid lags contribute zero without renormalizing across lags;
            # locations where every lag is invalid retain zero context.
            lag_w = lag_weights[:, lag_idx : lag_idx + 1] * lag_valid[:, lag_idx : lag_idx + 1]
            aligned_context = aligned_context + aligned_lag * lag_w

        with torch.no_grad():
            w = weights.detach()
            ent_terms = torch.where(w > 0, -w * torch.log(w.clamp_min(1e-8)), torch.zeros_like(w))
            entropy = ent_terms.sum(dim=2).mean(dim=(2, 3), keepdim=True)  # [B,N_lag,1,1]
        return (aligned_context, entropy, weights) if return_weights else (aligned_context, entropy)

    def forward(
        self,
        feature: torch.Tensor,
        alignment_logits: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        confidence: Optional[torch.Tensor] = None,
        correspondence_probs: Optional[torch.Tensor] = None,
        capture_alignment_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if not self.enable:
            return {"output": feature}

        x = self.drift(feature)

        if alignment_logits is None or valid_mask is None:
            # No trajectory guidance: fall back to plain temporal mixing.
            fused = x + self.short_temporal(x)
            if self.use_bidirectional:
                forward = self.long_temporal(fused)
                backward = torch.flip(self.long_temporal(torch.flip(fused, dims=[-2])), dims=[-2])
                mixed = 0.5 * (forward + backward)
            else:
                mixed = self.long_temporal(fused)
            residual_scale = self._residual_scale()
            delta = mixed - x
            output = x + residual_scale * delta
            return {
                "output": output,
                "traj/aligned_residual_ratio": (
                    (output - x).abs().mean() / (x.abs().mean() + 1e-8)
                ).detach(),
                "traj/residual_scale": residual_scale.detach(),
            }

        b, c, t, f = x.shape
        if not self.enable_alignment or self.align_proj is None:
            raise RuntimeError("alignment inputs provided but alignment heads are not constructed")
        lag_logits = self.lag_weight_proj(x)  # [B, N_lag, T, F]
        lag_weights = F.softmax(lag_logits, dim=1)  # [B, N_lag, T, F]

        if self.null_enabled:
            if capture_alignment_weights:
                raise ValueError('positive offset supervision is defined for A2 without null')
            if correspondence_probs is None:
                raise ValueError("A2-S requires correspondence_probs including a null class")
            # Query, key, and value all refer to the same pre-Drift L3 tensor.
            # Accumulate in bounded lag/offset blocks, never materialize BxLxOxCxTxF.
            value_feature = self.value_proj(feature)
            nonnull_probs = correspondence_probs[:, :, :-1]
            nonnull_mass = nonnull_probs.sum(dim=2)
            mass = (lag_weights * nonnull_mass).sum(dim=1, keepdim=True)
            numerator = torch.zeros_like(value_feature)
            for lag_idx, lag in enumerate(self.temporal_lags):
                for offset_idx, offset in enumerate(self.frequency_offsets):
                    weight = lag_weights[:, lag_idx : lag_idx + 1] * nonnull_probs[:, lag_idx, offset_idx : offset_idx + 1]
                    numerator = numerator + _shift_tensor(value_feature, lag, offset) * weight
            aligned_context = (numerator.float() / mass.float().clamp_min(1e-8)).to(value_feature.dtype)
            aligned_weighted = self.value_out(aligned_context)
            # Entropy of the actual joint offset/null distribution, in nats.
            p = correspondence_probs.float()
            offset_entropy = -(p * p.clamp_min(1e-8).log()).sum(dim=2)
        else:
            value_feature = self.value_proj(x)
            alignment = self._soft_align(
                value_feature,
                alignment_logits,
                valid_mask,
                lag_weights,
                return_weights=capture_alignment_weights,
            )
            aligned_weighted, offset_entropy = alignment[:2]
            if capture_alignment_weights:
                offset_probabilities = alignment[2]
            aligned_weighted = self.value_out(aligned_weighted)
            mass = confidence

        # Fuse current + aligned contexts, then apply short and long temporal mixing.
        fused = self.align_proj(torch.cat([x, aligned_weighted], dim=1))
        fused = fused + self.short_temporal(fused)

        if self.use_bidirectional:
            forward = self.long_temporal(fused)
            backward = torch.flip(self.long_temporal(torch.flip(fused, dims=[-2])), dims=[-2])
            mixed = 0.5 * (forward + backward)
        else:
            mixed = self.long_temporal(fused)

        residual_scale = self._residual_scale()
        delta = mixed - fused
        if self.null_enabled:
            # Null mass attenuates the complete contextual correction once.
            delta = delta * mass
        elif confidence is not None:
            delta = delta * confidence
        output = x + residual_scale * delta

        with torch.no_grad():
            n_offset = len(self.frequency_offsets)
            offset_values = torch.tensor(self.frequency_offsets, device=feature.device, dtype=feature.dtype)
            masked_logits = alignment_logits.masked_fill(~valid_mask, -1e4)
            offset_idx = masked_logits.view(b, len(self.temporal_lags), n_offset, t, f).mean(dim=1).argmax(dim=1)
            offset_abs = offset_values[offset_idx].abs().mean().detach()

        logs = {
            "traj/offset_abs_mean": offset_abs,
            "traj/offset_entropy": offset_entropy.mean().detach(),
            "traj/lag_weight_uniform": (lag_weights - 1.0 / len(self.temporal_lags)).abs().mean().detach(),
            "traj/aligned_residual_ratio": ((output - x).abs().mean() / (x.abs().mean() + 1e-8)).detach(),
            "traj/residual_scale": residual_scale.detach(),
            "traj/valid_candidate_ratio": valid_mask.float().mean().detach(),
            "traj/all_invalid_location_ratio": (
                valid_mask.view(b, len(self.temporal_lags), n_offset, t, f).sum(dim=(1, 2)) == 0
            ).float().mean().detach(),
        }
        for lag_idx, lag in enumerate(self.temporal_lags):
            logs[f"traj/lag_weight_{lag}"] = lag_weights[:, lag_idx].mean().detach()
        if self.null_enabled:
            logs["traj/non_null_mass_mean"] = mass.mean().detach()

        result = {"output": output, **logs}
        if capture_alignment_weights:
            result['offset_probabilities'] = offset_probabilities
        if self.null_enabled:
            result["non_null_mass"] = mass
        return result

    def _residual_scale(self) -> torch.Tensor:
        return self.residual_scale_max * torch.sigmoid(self.residual_scale_param)

    def extra_repr(self) -> str:
        return (
            f"channels={self.channels}, lags={self.temporal_lags}, offsets={self.frequency_offsets}, "
            f"align_channels={self.align_channels}, bidirectional={self.use_bidirectional}, "
            f"mixer={self.long_mixer_type}, enable={self.enable}"
        )
