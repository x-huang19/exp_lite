"""Thin-line preserving decoder with directional frequency/temporal refinement."""

from typing import List, Sequence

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


class _RefineBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_frequency_refine: bool, use_temporal_refine: bool, norm: str, activation: str):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            build_norm(norm, out_ch),
            build_activation(activation),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            build_norm(norm, out_ch),
            build_activation(activation),
        )
        self.use_frequency_refine_init = use_frequency_refine
        self.use_temporal_refine_init = use_temporal_refine
        self.refine_proj = nn.Conv2d(out_ch * 2, out_ch, kernel_size=1, bias=False)
        nn.init.zeros_(self.refine_proj.weight)

    def forward(self, x: torch.Tensor, disable_frequency_refine: bool = False) -> torch.Tensor:
        out = self.conv(x)
        time_part = F.conv2d(
            out, weight=self._time_weight(out), padding=(1, 0), groups=out.shape[1]
        )
        if not self.use_temporal_refine_init:
            time_part = torch.zeros_like(time_part)
        if self.use_frequency_refine_init and not disable_frequency_refine:
            freq_part = F.conv2d(
                out, weight=self._freq_weight(out), padding=(0, 1), groups=out.shape[1]
            )
        else:
            freq_part = torch.zeros_like(time_part)
        sharpened = self.refine_proj(torch.cat([freq_part, time_part], dim=1))
        out = out + sharpened
        return out

    @staticmethod
    def _freq_weight(x: torch.Tensor) -> torch.Tensor:
        # Depthwise kernel (1,3) emphasizing the center frequency.
        c = x.shape[1]
        w = x.new_zeros(c, 1, 1, 3)
        w[:, :, :, 0] = -0.25
        w[:, :, :, 1] = 1.5
        w[:, :, :, 2] = -0.25
        return w

    @staticmethod
    def _time_weight(x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        w = x.new_zeros(c, 1, 3, 1)
        w[:, :, 0, :] = -0.25
        w[:, :, 1, :] = 1.5
        w[:, :, 2, :] = -0.25
        return w


class ThinLineDecoder(nn.Module):
    """U-Net-like decoder with direction-aware sharpening residuals."""

    def __init__(
        self,
        local_channels: Sequence[int],
        decoder_channels: Sequence[int] = (512, 256, 128, 64, 32),
        use_frequency_refine: bool = True,
        use_temporal_refine: bool = True,
        norm: str = "group",
        activation: str = "gelu",
    ):
        super().__init__()
        local_channels = list(local_channels)
        decoder_channels = list(decoder_channels)
        if len(decoder_channels) < len(local_channels):
            raise ValueError("decoder_channels must cover all encoder stages")
        self.local_channels = local_channels
        self.decoder_channels = decoder_channels

        self.deep = _RefineBlock(
            local_channels[-1],
            decoder_channels[0],
            use_frequency_refine,
            use_temporal_refine,
            norm,
            activation,
        )

        blocks = []
        prev_ch = decoder_channels[0]
        for index, stage in enumerate(range(len(local_channels) - 2, -1, -1), start=1):
            skip_ch = local_channels[stage]
            out_ch = decoder_channels[index]
            blocks.append(
                _RefineBlock(prev_ch + skip_ch, out_ch, use_frequency_refine, use_temporal_refine, norm, activation)
            )
            prev_ch = out_ch
        self.blocks = nn.ModuleList(blocks)
        self.out_channels = prev_ch

    def forward(self, bottleneck: torch.Tensor, skips: List[torch.Tensor], disable_frequency_refine: bool = False) -> torch.Tensor:
        out = self.deep(
            bottleneck,
            disable_frequency_refine=disable_frequency_refine,
        )
        for block, skip in zip(self.blocks, skips):
            out = F.interpolate(out, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            out = block(torch.cat([out, skip], dim=1), disable_frequency_refine=disable_frequency_refine)
        return out


class ThinLineHead(nn.Module):
    """Final segmentation head preserving thin frequency structures."""

    def __init__(self, in_ch: int, num_classes: int = 1, norm: str = "group", activation: str = "gelu"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, bias=False),
            build_norm(norm, in_ch),
            build_activation(activation),
            nn.Conv2d(in_ch, in_ch, kernel_size=(1, 3), padding=(0, 1), bias=False),
            build_norm(norm, in_ch),
            build_activation(activation),
            nn.Conv2d(in_ch, num_classes, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
