"""Single deep short/long temporal context mixer for BiEGPGLGNetLite."""

import torch
import torch.nn as nn

from src.module.blocks.line_reasoner import TemporalConvSSMBlock
from src.module.blocks.ridge_encoder import build_norm


class ShortLongTemporalMixer(nn.Module):
    def __init__(self, channels: int, temporal_kernel: int = 7, reasoner_type: str = "shared_bi_conv_ssm",
                 long_kernel: int = 9, groups: int = 4, norm: str = "layer"):
        super().__init__()
        if str(reasoner_type).lower() != "shared_bi_conv_ssm":
            raise ValueError("ShortLongTemporalMixer supports only reasoner_type='shared_bi_conv_ssm'")
        self.short_temporal_dwconv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(temporal_kernel, 1), padding=(temporal_kernel // 2, 0),
                      groups=channels, bias=False),
            build_norm(norm, channels),
            nn.GELU(),
        )
        # This is intentionally one shared module.  Reverse scanning reuses
        # the exact weights, avoiding two independent global branches.
        self.temporal_reasoner = TemporalConvSSMBlock(
            channels, kernel_size=long_kernel, groups=groups, depth=1, norm="layer", activation="gelu"
        )
        self.global_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            build_norm(norm, channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u5 = x + self.short_temporal_dwconv(x)
        forward = self.temporal_reasoner(u5)
        backward = torch.flip(self.temporal_reasoner(torch.flip(u5, dims=[-2])), dims=[-2])
        context = 0.5 * ((forward - u5) + (backward - u5))
        return u5 + self.global_proj(context)
