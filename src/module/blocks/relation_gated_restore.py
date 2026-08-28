"""Relation-gated aggregate-and-restore from compact memory to local grids."""

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cfg_get(cfg, name, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


class RelationGatedRestore(nn.Module):
    """Restore global trajectory memory to a local feature stage.

    Uses local evidence, uncertainty, local-global agreement, and neighborhood
    support to decide how much the global correction should modify each location.
    """

    def __init__(
        self,
        local_channels: int,
        memory_dim: int,
        heads: int = 4,
        alpha_init: float = 0.05,
        alpha_max: float = 0.30,
        use_local_evidence: bool = True,
        use_local_uncertainty: bool = True,
        use_agreement: bool = True,
        use_neighborhood_support: bool = True,
        restore_mode: str = "additive",
        enable: bool = True,
    ):
        super().__init__()
        self.local_channels = int(local_channels)
        self.memory_dim = int(memory_dim)
        self.use_local_evidence = bool(use_local_evidence)
        self.use_local_uncertainty = bool(use_local_uncertainty)
        self.use_agreement = bool(use_agreement)
        self.use_neighborhood_support = bool(use_neighborhood_support)
        self.restore_mode = str(restore_mode).strip().lower()
        if self.restore_mode not in ("additive", "local_modulation"):
            raise ValueError(f"unknown restore_mode {restore_mode!r}; expected 'additive' or 'local_modulation'")
        self.enable = bool(enable)
        self.alpha_init = float(alpha_init)
        self.alpha_max = float(alpha_max)
        if not 0.0 < self.alpha_init < self.alpha_max:
            raise ValueError("alpha_init must satisfy 0 < init < alpha_max")

        if not self.enable:
            self.global_proj = None
            self.query_proj = None
            self.cross_attn = None
            self.gate_mlp = None
            self.alpha_param = None
            return

        self.global_proj = nn.Linear(memory_dim, local_channels)
        self.query_proj = nn.Conv2d(local_channels, local_channels, kernel_size=1, bias=False)

        heads = max(1, min(heads, local_channels))
        while local_channels % heads != 0 and heads > 1:
            heads -= 1
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=local_channels,
            num_heads=heads,
            batch_first=True,
        )

        gate_in = 0
        if use_local_evidence:
            gate_in += 1
        if use_local_uncertainty:
            gate_in += 1
        if use_agreement:
            gate_in += 1
        if use_neighborhood_support:
            gate_in += 1
        gate_in += 1  # global norm
        hidden = max(gate_in * 2, 16)
        self.gate_mlp = nn.Sequential(
            nn.Conv2d(gate_in, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, local_channels, kernel_size=1),
            nn.Sigmoid(),
        )

        ratio = self.alpha_init / self.alpha_max
        init = math.log(ratio / (1.0 - ratio))
        self.alpha_param = nn.Parameter(torch.tensor(init, dtype=torch.float32))

    def _downsample_logits(self, logits: torch.Tensor, target_size: torch.Size) -> torch.Tensor:
        if logits.shape[-2:] == target_size:
            return logits
        return F.interpolate(logits, size=target_size, mode="bilinear", align_corners=False)

    def forward(
        self,
        local_feature: torch.Tensor,
        memory: torch.Tensor,
        local_logits: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        b, c, t, f = local_feature.shape
        device = local_feature.device

        if not self.enable:
            return {"restored": local_feature}

        local_logits_ds = self._downsample_logits(local_logits, local_feature.shape[-2:])
        p = torch.sigmoid(local_logits_ds)  # [B, 1, T, F]
        uncertainty = 4.0 * p * (1.0 - p)

        # Cross-attention: local feature as query, memory as key/value.
        q_local = self.query_proj(local_feature)  # [B, C, T, F]
        q = q_local.view(b, c, -1).transpose(1, 2)  # [B, T*F, C]
        kv = self.global_proj(memory)  # [B, K, C]
        global_context, _ = self.cross_attn(q, kv, kv, need_weights=False)  # [B, T*F, C]
        global_context = global_context.transpose(1, 2).view(b, c, t, f)  # [B, C, T, F]

        # Agreement cosine.
        agreement = F.cosine_similarity(
            q_local.flatten(2),
            global_context.flatten(2),
            dim=1,
            eps=1e-4,
        ).view(b, 1, t, f)

        # Neighborhood support via small average pool of local probability.
        if self.use_neighborhood_support:
            support = F.avg_pool2d(
                p, kernel_size=3, stride=1, padding=1, count_include_pad=False
            )
        else:
            support = p

        # Relation gate inputs.
        gate_parts = []
        if self.use_local_evidence:
            gate_parts.append(p)
        if self.use_local_uncertainty:
            gate_parts.append(uncertainty)
        if self.use_agreement:
            gate_parts.append(agreement)
        if self.use_neighborhood_support:
            gate_parts.append(support)
        global_norm = global_context.norm(dim=1, keepdim=True)
        local_norm = q_local.norm(dim=1, keepdim=True)
        norm_ratio = torch.log1p(global_norm) - torch.log1p(local_norm)
        gate_parts.append(norm_ratio)
        gate_input = torch.cat(gate_parts, dim=1)
        relation_gate = self.gate_mlp(gate_input)  # [B, C, T, F]

        alpha = self.alpha_max * torch.sigmoid(self.alpha_param)
        if self.restore_mode == "local_modulation":
            restored = local_feature * (1.0 + alpha * relation_gate * agreement)
        else:
            restored = local_feature + alpha * relation_gate * global_context

        with torch.no_grad():
            # Four-state gate buckets based on local evidence and global norm.
            g_norm = global_context.norm(dim=1, keepdim=True)
            local_high = p > 0.5
            global_high = g_norm > g_norm.mean()
            eps = 1e-8
            gate_mean = relation_gate.mean()
            bucket = {
                "restore/gate_local_high_global_high": relation_gate[(local_high & global_high).expand_as(relation_gate)].mean().detach() if (local_high & global_high).any() else gate_mean.detach(),
                "restore/gate_local_low_global_high": relation_gate[(~local_high & global_high).expand_as(relation_gate)].mean().detach() if (~local_high & global_high).any() else gate_mean.detach(),
                "restore/gate_local_high_global_low": relation_gate[(local_high & ~global_high).expand_as(relation_gate)].mean().detach() if (local_high & ~global_high).any() else gate_mean.detach(),
                "restore/gate_local_low_global_low": relation_gate[(~local_high & ~global_high).expand_as(relation_gate)].mean().detach() if (~local_high & ~global_high).any() else gate_mean.detach(),
            }
            correction_ratio = (restored - local_feature).abs().mean() / (local_feature.abs().mean() + eps)
            norm_ratio_p95 = torch.quantile(norm_ratio.detach().float().flatten(), 0.95)

        logs = {
            "restore/alpha": alpha.detach(),
            "restore/agreement_mean": agreement.mean().detach(),
            "restore/correction_to_local_ratio": correction_ratio.detach(),
            "restore/norm_ratio_mean": norm_ratio.mean().detach(),
            "restore/norm_ratio_p95": norm_ratio_p95,
            "restore/gate_saturation_low": (relation_gate < 0.05).float().mean().detach(),
            "restore/gate_saturation_high": (relation_gate > 0.95).float().mean().detach(),
            **bucket,
        }

        return {"restored": restored, **logs}

    def extra_repr(self) -> str:
        return (
            f"local_channels={self.local_channels}, memory_dim={self.memory_dim}, "
            f"alpha_init={self.alpha_init}, alpha_max={self.alpha_max}, "
            f"restore_mode={self.restore_mode!r}, enable={self.enable}"
        )
