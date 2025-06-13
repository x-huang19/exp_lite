from typing import Tuple
from dataclasses import dataclass

import torch.nn as nn
from torch import Tensor
from speechbrain.lobes.models.ECAPA_TDNN import TDNNBlock


@dataclass
class Decoder1dModuleConfig:
    dec1d_channels: Tuple[int] = (512, 512, 512, 512, 80)
    dec1d_kernels: Tuple[int] = (3, 3, 3, 5)
    dec1d_dilations: Tuple[int] = (4, 3, 2, 1)

class Decoder1dModule(nn.Module):
    def __init__(
        self,
        cfg: Decoder1dModuleConfig
    ):
        super().__init__()
        self.cfg = cfg
        assert (len(cfg.dec1d_channels)-1) == len(cfg.dec1d_kernels), \
            f'unmatched channel and kernel num: {len(cfg.dec1d_channels)}, {len(cfg.dec1d_kernels)}'
        assert len(cfg.dec1d_kernels) == len(cfg.dec1d_dilations), \
            f'kernel and dilation must be same, but got {len(cfg.dec1d_kernels)}, {len(cfg.dec1d_dilations)}'
        self.decoder = nn.ModuleList()
        for i in range(len(cfg.dec1d_channels)-1):
            self.decoder.append(
                TDNNBlock(
                    cfg.dec1d_channels[i],
                    cfg.dec1d_channels[i+1],
                    cfg.dec1d_kernels[i],
                    cfg.dec1d_dilations[i],
                )
            )

    def forward(self, x: Tensor) -> Tensor:
        for module in self.decoder:
            x = module(x)
        return x