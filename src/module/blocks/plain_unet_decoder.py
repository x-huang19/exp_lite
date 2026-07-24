"""Plain local-skip U-Net decoder used by the lite model."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.module.blocks.ridge_encoder import build_activation, build_norm


class _ConvNormGelu(nn.Module):
    def __init__(self, in_ch, out_ch, norm="group", activation="gelu"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), build_norm(norm, out_ch), build_activation(activation),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), build_norm(norm, out_ch), build_activation(activation),
        )

    def forward(self, x):
        return self.net(x)


class PlainUNetDecoder(nn.Module):
    def __init__(self, local_channels, decoder_channels=(512, 256, 128, 64, 32), norm="group", activation="gelu"):
        super().__init__()
        local_channels = list(local_channels)
        decoder_channels = list(decoder_channels)
        if len(decoder_channels) < len(local_channels):
            raise ValueError("decoder_channels must cover all encoder stages")
        self.deep = _ConvNormGelu(local_channels[-1], decoder_channels[0], norm, activation)
        blocks, prev = [], decoder_channels[0]
        for index, stage in enumerate(range(len(local_channels) - 2, -1, -1), start=1):
            out = decoder_channels[index]
            blocks.append(_ConvNormGelu(prev + local_channels[stage], out, norm, activation))
            prev = out
        self.blocks = nn.ModuleList(blocks)
        self.out_channels = prev

    def forward(self, bottleneck, skips):
        out = self.deep(bottleneck)
        for block, skip in zip(self.blocks, skips):
            out = F.interpolate(out, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            out = block(torch.cat([out, skip], dim=1))
        return out
