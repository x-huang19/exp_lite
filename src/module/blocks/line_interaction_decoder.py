from typing import Dict, Optional, Sequence, Tuple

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


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: str = "batch", activation: str = "gelu"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            build_norm(norm, out_ch),
            build_activation(activation),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            build_norm(norm, out_ch),
            build_activation(activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TokenToMap(nn.Module):
    def __init__(self, token_dim: int, out_ch: int, mode: str = "broadcast_attn"):
        super().__init__()
        self.mode = (mode or "none").lower()
        self.out_ch = out_ch
        if self.mode == "none":
            self.proj = None
            self.query_proj = None
            self.key_proj = None
            self.value_proj = None
        elif self.mode == "broadcast_attn":
            self.proj = None
            self.query_proj = nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False)
            self.key_proj = nn.Linear(token_dim, out_ch)
            self.value_proj = nn.Linear(token_dim, out_ch)
            self.scale = out_ch ** -0.5
        else:
            self.proj = nn.Linear(token_dim, out_ch)
            self.query_proj = None
            self.key_proj = None
            self.value_proj = None

    def forward(self, tokens: Optional[torch.Tensor], query: torch.Tensor) -> Optional[torch.Tensor]:
        if tokens is None:
            return None
        b, _, h, w = query.shape
        if self.mode == "learned_projection":
            token_map = self.proj(tokens)
            pooled = token_map.mean(dim=1).view(b, self.out_ch, 1, 1)
            return pooled.expand(-1, -1, h, w)
        if self.mode == "broadcast_attn":
            q = self.query_proj(query).flatten(2).transpose(1, 2)
            k = self.key_proj(tokens)
            v = self.value_proj(tokens)
            weights = torch.softmax(torch.bmm(q, k.transpose(1, 2)) * self.scale, dim=-1)
            context = torch.bmm(weights, v)
            return context.transpose(1, 2).reshape(b, self.out_ch, h, w)
        if self.proj is None:
            return None
        token_map = self.proj(tokens)
        pooled = token_map.mean(dim=1).view(b, self.out_ch, 1, 1)
        return pooled.expand(-1, -1, h, w)


class LCIDBlock(nn.Module):
    def __init__(
        self,
        local_ch: int,
        global_ch: int,
        in_ch: int,
        out_ch: int,
        cfg,
        token_dim: int,
    ):
        super().__init__()
        norm = _cfg_get(cfg, "norm", "batch")
        activation = _cfg_get(cfg, "activation", "gelu")
        self.use_global_to_local_gate = bool(_cfg_get(cfg, "use_global_to_local_gate", True))
        self.use_local_to_global_gate = bool(_cfg_get(cfg, "use_local_to_global_gate", True))
        self.use_difference_feature = bool(_cfg_get(cfg, "use_difference_feature", True))
        self.use_token_to_map = bool(_cfg_get(cfg, "use_token_to_map", True))
        self.use_residual = bool(_cfg_get(cfg, "use_residual", True))

        self.local_proj = nn.Conv2d(local_ch, out_ch, kernel_size=1, bias=False)
        self.global_proj = nn.Conv2d(global_ch, out_ch, kernel_size=1, bias=False) if global_ch > 0 else None
        self.d_proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

        self.global_to_local_gate = nn.Sequential(nn.Conv2d(out_ch * 2, out_ch, kernel_size=1), nn.Sigmoid())
        self.local_to_global_gate = nn.Sequential(nn.Conv2d(out_ch * 2, out_ch, kernel_size=1), nn.Sigmoid())
        self.token_to_map = (
            TokenToMap(token_dim, out_ch, mode=_cfg_get(cfg, "token_to_map_mode", "broadcast_attn"))
            if self.use_token_to_map
            else None
        )

        concat_ch = out_ch * 2
        if global_ch > 0:
            concat_ch += out_ch
        if self.use_difference_feature and global_ch > 0:
            concat_ch += out_ch
        if self.token_to_map is not None:
            concat_ch += out_ch
        self.fuse = ConvBlock(concat_ch, out_ch, norm=norm, activation=activation)

    def forward(
        self,
        d_up: torch.Tensor,
        local: torch.Tensor,
        global_feature: Optional[torch.Tensor] = None,
        tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        d = F.interpolate(d_up, size=local.shape[-2:], mode="bilinear", align_corners=False)
        d = self.d_proj(d)
        l = self.local_proj(local)
        if global_feature is not None and self.global_proj is not None:
            g = self.global_proj(global_feature)
        elif self.global_proj is not None:
            # Keep projection parameters in the graph for DDP when a shallow
            # stage has no LISR feature but LCID is configured with global gates.
            g = self.global_proj(torch.zeros_like(local))
        else:
            g = None

        parts = [d]
        if g is not None and self.use_global_to_local_gate:
            l = l * self.global_to_local_gate(torch.cat([g, d], dim=1))
        parts.append(l)

        if g is not None:
            if self.use_local_to_global_gate:
                g = g * self.local_to_global_gate(torch.cat([l, d], dim=1))
            parts.append(g)
            if self.use_difference_feature:
                parts.append(torch.abs(l - g))

        if self.token_to_map is not None:
            z_map = self.token_to_map(tokens, d)
            if z_map is None:
                z_map = torch.zeros_like(d)
            parts.append(z_map)

        out = self.fuse(torch.cat(parts, dim=1))
        if self.use_residual:
            out = out + d
        return out


class LineAwareCrossInteractionDecoder(nn.Module):
    def __init__(self, cfg, local_channels: Sequence[int], global_channels=None, token_dim: int = 256):
        super().__init__()
        self.cfg = cfg
        self.local_channels = list(local_channels)
        decoder_channels = list(_cfg_get(cfg, "decoder_channels", [512, 256, 128, 64, 32]))
        if len(decoder_channels) < len(self.local_channels):
            raise ValueError("lcid.decoder_channels must have at least len(local_channels) entries")
        norm = _cfg_get(cfg, "norm", "batch")
        activation = _cfg_get(cfg, "activation", "gelu")
        self.deep_proj = ConvBlock(self.local_channels[-1], decoder_channels[0], norm=norm, activation=activation)
        blocks = []
        prev_ch = decoder_channels[0]
        for out_idx, stage in enumerate(range(len(self.local_channels) - 2, -1, -1), start=1):
            local_ch = self.local_channels[stage]
            global_ch = local_ch
            out_ch = decoder_channels[out_idx]
            blocks.append(LCIDBlock(local_ch, global_ch, prev_ch, out_ch, cfg, token_dim=token_dim))
            prev_ch = out_ch
        self.blocks = nn.ModuleList(blocks)
        self.out_channels = prev_ch

    def forward(self, local_features, global_features: Optional[Dict[int, torch.Tensor]] = None, line_tokens=None):
        d = self.deep_proj(local_features[-1])
        aux_outputs = []
        for block, stage in zip(self.blocks, range(len(local_features) - 2, -1, -1)):
            g = None
            if global_features is not None:
                g = global_features.get(stage)
            d = block(d, local_features[stage], g, line_tokens)
            aux_outputs.append(d)
        return d, aux_outputs


class UNetFallbackDecoder(LineAwareCrossInteractionDecoder):
    def __init__(self, cfg, local_channels: Sequence[int], token_dim: int = 256):
        no_global_cfg = {
            "decoder_channels": _cfg_get(cfg, "decoder_channels", [512, 256, 128, 64, 32]),
            "use_global_to_local_gate": False,
            "use_local_to_global_gate": False,
            "use_difference_feature": False,
            "use_token_to_map": False,
            "use_residual": _cfg_get(cfg, "use_residual", True),
            "norm": _cfg_get(cfg, "norm", "batch"),
            "activation": _cfg_get(cfg, "activation", "gelu"),
        }
        super().__init__(no_global_cfg, local_channels, token_dim=token_dim)
