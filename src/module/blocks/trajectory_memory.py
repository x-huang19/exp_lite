"""Compact trajectory memory with evidence-guided token assignment."""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.module.blocks.ridge_encoder import build_activation


def _cfg_get(cfg, name, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


class TrajectoryMemory(nn.Module):
    """Compress feature + evidence into K trajectory-memory tokens.

    Input:
        feature: [B, C, T, F]
        local_logits: [B, 1, T0, F0] (full resolution)
    Output:
        memory: [B, K, memory_dim]
    """

    def __init__(
        self,
        input_channels: int,
        num_tokens: int = 16,
        memory_dim: int = 192,
        depth: int = 2,
        heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        use_local_evidence: bool = True,
        use_local_uncertainty: bool = True,
        use_coordinate_moments: bool = True,
        norm: str = "layer",
        enable: bool = True,
    ):
        super().__init__()
        self.input_channels = int(input_channels)
        self.num_tokens = int(num_tokens)
        self.memory_dim = int(memory_dim)
        self.use_local_evidence = bool(use_local_evidence)
        self.use_local_uncertainty = bool(use_local_uncertainty)
        self.use_coordinate_moments = bool(use_coordinate_moments)
        self.enable = bool(enable)

        if not self.enable:
            # Parameter-free disabled shell (semantics-fixes S1): no trainable
            # memory bank may linger on inactive rungs. The forward is only
            # reachable through explicit probing; it returns zeros, not a
            # learnable tensor.
            self.memory = None
            return

        extra_in = 0
        if self.use_local_evidence:
            extra_in += 1
        if self.use_local_uncertainty:
            extra_in += 1

        self.token_assigner = nn.Sequential(
            nn.Conv2d(input_channels + extra_in, input_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, input_channels), input_channels) if norm == "group" else nn.Identity(),
            build_activation("gelu"),
            nn.Conv2d(input_channels, num_tokens, kernel_size=1, bias=True),
        )

        self.feature_pool_proj = nn.Linear(input_channels, memory_dim)

        moment_dim = 0
        if self.use_coordinate_moments:
            moment_dim = 5  # mean_t, mean_f, var_t, var_f, evidence_mean
            self.moment_proj = nn.Linear(moment_dim, memory_dim)

        heads = max(1, min(heads, memory_dim))
        while memory_dim % heads != 0 and heads > 1:
            heads -= 1
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=memory_dim,
            nhead=heads,
            dim_feedforward=int(memory_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def _downsample_logits(self, logits: torch.Tensor, target_size: torch.Size) -> torch.Tensor:
        if logits.shape[-2:] == target_size:
            return logits
        return F.interpolate(logits, size=target_size, mode="bilinear", align_corners=False)

    def forward(self, feature: torch.Tensor, local_logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, c, t, f = feature.shape
        device = feature.device

        if not self.enable:
            if self.memory is None:
                raise RuntimeError("TrajectoryMemory forward called while disabled")
            return {
                "trajectory_memory": self.memory.expand(b, -1, -1).to(device),
                "memory/assignment_entropy": feature.new_zeros(()),
                "memory/token_mass_min": feature.new_zeros(()),
                "memory/token_mass_max": feature.new_zeros(()),
                "memory/token_mass_mean": feature.new_zeros(()),
                "memory/effective_token_count": feature.new_zeros(()),
                "memory/token_cosine_mean": feature.new_zeros(()),
            }

        local_logits_ds = self._downsample_logits(local_logits, feature.shape[-2:])
        evidence = torch.sigmoid(local_logits_ds)
        uncertainty = 4.0 * evidence * (1.0 - evidence)

        parts = [feature]
        if self.use_local_evidence:
            parts.append(evidence)
        if self.use_local_uncertainty:
            parts.append(uncertainty)
        assignment_input = torch.cat(parts, dim=1)
        assignment_logits = self.token_assigner(assignment_input)  # [B, K, T, F]

        # Tokens compete for each spatial location.
        assignment = F.softmax(assignment_logits, dim=1)

        # Weighted feature pooling.
        feature_flat = feature.view(b, c, -1)  # [B, C, T*F]
        weights_flat = assignment.view(b, self.num_tokens, -1)  # [B, K, T*F]
        token_mass = weights_flat.sum(dim=-1)
        pooled = torch.bmm(weights_flat, feature_flat.transpose(1, 2))  # [B, K, C]
        pooled = pooled / (token_mass.unsqueeze(-1) + 1e-6)
        memory = self.feature_pool_proj(pooled)  # [B, K, memory_dim]

        if self.use_coordinate_moments:
            normalized_weights = assignment / (
                token_mass[:, :, None, None] + 1e-6
            )
            tt = torch.linspace(-1.0, 1.0, t, device=device).view(1, 1, t, 1)
            ff = torch.linspace(-1.0, 1.0, f, device=device).view(1, 1, 1, f)
            # [B, K]
            mean_t = (normalized_weights * tt).sum(dim=(2, 3))
            mean_f = (normalized_weights * ff).sum(dim=(2, 3))
            var_t = (normalized_weights * (tt - mean_t.view(b, self.num_tokens, 1, 1)) ** 2).sum(dim=(2, 3))
            var_f = (normalized_weights * (ff - mean_f.view(b, self.num_tokens, 1, 1)) ** 2).sum(dim=(2, 3))
            evidence_mean = (normalized_weights * evidence).sum(dim=(2, 3))
            moments = torch.stack([mean_t, mean_f, var_t, var_f, evidence_mean], dim=-1)  # [B, K, 5]
            memory = memory + self.moment_proj(moments)

        memory = self.encoder(memory)

        with torch.no_grad():
            assignment_entropy = -(assignment * torch.log(assignment.clamp_min(1e-8))).sum(dim=1).mean()
            token_cosine = F.cosine_similarity(memory.unsqueeze(2), memory.unsqueeze(1), dim=-1)
            mask = ~torch.eye(self.num_tokens, device=device).bool()
            token_cosine_mean = token_cosine[:, mask].mean() if mask.any() else token_cosine.mean()
            effective_tokens = (token_mass > 0.01 * t * f).float().sum(dim=1).mean()

        logs = {
            "memory/assignment_entropy": assignment_entropy.detach(),
            "memory/token_cosine_mean": token_cosine_mean.detach(),
            "memory/token_mass_min": token_mass.min().detach(),
            "memory/token_mass_max": token_mass.max().detach(),
            "memory/token_mass_mean": token_mass.mean().detach(),
            "memory/effective_token_count": effective_tokens.detach(),
        }

        return {
            "trajectory_memory": memory,
            "token_mass": token_mass,
            **logs,
        }

    def extra_repr(self) -> str:
        return (
            f"input_channels={self.input_channels}, num_tokens={self.num_tokens}, "
            f"memory_dim={self.memory_dim}, use_local_evidence={self.use_local_evidence}, "
            f"use_local_uncertainty={self.use_local_uncertainty}, "
            f"use_coordinate_moments={self.use_coordinate_moments}, "
            f"enable={self.enable}"
        )
