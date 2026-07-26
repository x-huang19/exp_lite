"""Trajectory-aligned temporal aggregation at L3."""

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
        norm: str = "group",
        activation: str = "gelu",
        residual_scale_init: float = 0.05,
        residual_scale_max: float = 0.30,
        enable: bool = True,
    ):
        super().__init__()
        self.channels = int(channels)
        self.temporal_lags = tuple(int(v) for v in temporal_lags)
        self.frequency_offsets = tuple(int(v) for v in frequency_offsets)
        self.use_bidirectional = bool(use_bidirectional)
        self.long_mixer_type = str(long_mixer_type).lower()
        self.enable = bool(enable)
        self.residual_scale_max = float(residual_scale_max)

        if not self.enable:
            self.drift = nn.Identity()
            self.short_temporal = nn.Identity()
            self.long_temporal = nn.Identity()
            self.align_proj = None
            self.lag_weight_proj = None
            self.residual_scale = None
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
        self.align_proj = nn.Sequential(
            nn.Conv2d(self.channels * 2, self.channels, kernel_size=1, bias=False),
            build_norm(norm, self.channels),
            build_activation(activation),
        )

        # Predict lag weights [B, N_lag, T, F].
        self.lag_weight_proj = nn.Sequential(
            nn.Conv2d(self.channels, len(self.temporal_lags), kernel_size=1, bias=True),
        )

        # Learnable bounded residual scale.
        self.residual_scale = nn.Parameter(torch.zeros(()))
        self.residual_scale_init = float(residual_scale_init)

    def _soft_align(self, x: torch.Tensor, correlation: torch.Tensor, valid_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Use correlation logits to soft-sample neighbor features for each lag.

        Returns aligned [B, N_lag, C, T, F] and per-lag offset distribution entropy [B, N_lag, 1, 1].
        """
        b, c, t, f = x.shape
        n_lag = len(self.temporal_lags)
        n_offset = len(self.frequency_offsets)

        # Mask invalid correlations with a large negative value.
        logits = correlation.masked_fill(~valid_mask, -1e4)
        weights = F.softmax(logits.view(b, n_lag, n_offset, t, f) / max(1e-6, 1.0), dim=2)

        aligned_by_lag = []
        for lag_idx, lag in enumerate(self.temporal_lags):
            offset_features = []
            for offset_idx, offset in enumerate(self.frequency_offsets):
                shifted = _shift_tensor(x, lag, offset)
                offset_features.append(shifted * weights[:, lag_idx, offset_idx : offset_idx + 1])
            aligned_by_lag.append(torch.stack(offset_features, dim=0).sum(dim=0))

        aligned = torch.stack(aligned_by_lag, dim=1)  # [B, N_lag, C, T, F]

        with torch.no_grad():
            entropy = -(weights * torch.log(weights.clamp_min(1e-8))).sum(dim=2).mean(dim=(2, 3), keepdim=True)  # [B,N_lag,1,1]
        return aligned, entropy

    def forward(
        self,
        feature: torch.Tensor,
        correlation: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        confidence: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if not self.enable:
            return {"output": feature}

        x = self.drift(feature)

        if correlation is None or valid_mask is None:
            # No trajectory guidance: fall back to plain temporal mixing.
            x = x + self.short_temporal(x)
            if self.use_bidirectional:
                forward = self.long_temporal(x)
                backward = torch.flip(self.long_temporal(torch.flip(x, dims=[-2])), dims=[-2])
                mixed = 0.5 * (forward + backward)
            else:
                mixed = self.long_temporal(x)
            residual_scale = self._residual_scale()
            return {"output": x + residual_scale * (mixed - x), "traj/residual_scale": residual_scale.detach()}

        b, c, t, f = x.shape
        aligned, offset_entropy = self._soft_align(x, correlation, valid_mask)  # [B,N_lag,C,T,F]

        # Lag-level aggregation weights.
        lag_logits = self.lag_weight_proj(x)  # [B, N_lag, T, F]
        lag_weights = F.softmax(lag_logits, dim=1)  # [B, N_lag, T, F]

        # Weighted sum over lags.
        aligned_weighted = (aligned * lag_weights.unsqueeze(2)).sum(dim=1)  # [B,C,T,F]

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
        if confidence is not None:
            mixed = mixed * (1.0 + confidence)
        output = x + residual_scale * mixed

        with torch.no_grad():
            n_offset = len(self.frequency_offsets)
            offset_values = torch.tensor(self.frequency_offsets, device=feature.device, dtype=feature.dtype)
            offset_idx = correlation.view(b, len(self.temporal_lags), n_offset, t, f).mean(dim=1).argmax(dim=1)
            offset_abs = offset_values[offset_idx].abs().mean().detach()

        logs = {
            "traj/offset_abs_mean": offset_abs,
            "traj/offset_entropy": offset_entropy.mean().detach(),
            "traj/lag_weight_uniform": (lag_weights - 1.0 / len(self.temporal_lags)).abs().mean().detach(),
            "traj/aligned_residual_ratio": ((mixed - x).abs().mean() / (x.abs().mean() + 1e-8)).detach(),
            "traj/residual_scale": residual_scale.detach(),
        }
        for lag_idx, lag in enumerate(self.temporal_lags):
            logs[f"traj/lag_weight_{lag}"] = lag_weights[:, lag_idx].mean().detach()

        return {"output": output, **logs}

    def _residual_scale(self) -> torch.Tensor:
        return self.residual_scale_max * torch.tanh(self.residual_scale) + self.residual_scale_init

    def extra_repr(self) -> str:
        return (
            f"channels={self.channels}, lags={self.temporal_lags}, offsets={self.frequency_offsets}, "
            f"bidirectional={self.use_bidirectional}, mixer={self.long_mixer_type}, enable={self.enable}"
        )
