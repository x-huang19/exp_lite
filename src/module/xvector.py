from typing import Tuple
from dataclasses import dataclass

import torch.nn as nn
from src.module.layer import ACT2FN
from speechbrain.lobes.models.Xvector import Xvector


@dataclass
class XvectorModuleConfig:
    xvector_activation: str = 'leakyrelu'
    xvector_tdnn_blocks: int = 5
    xvector_tdnn_channels: Tuple[int] = (512, 512, 512, 512, 1500)
    xvector_tdnn_kernel_sizes: Tuple[int] = (5, 3, 3, 1, 1)
    xvector_tdnn_dilations: Tuple[int] = (1, 2, 3, 1, 1)
    xvector_lin_neurons: int = 512
    xvector_in_channels: int = 40

class XvectorModule(nn.Module):
    def __init__(
        self, 
        cfg: XvectorModuleConfig
    ):
        super().__init__()
        self.backbone = Xvector(
            activation=ACT2FN[cfg.xvector_activation],
            tdnn_blocks=cfg.xvector_tdnn_blocks,
            tdnn_channels=cfg.xvector_tdnn_channels,
            tdnn_kernel_sizes=cfg.xvector_tdnn_kernel_sizes,
            tdnn_dilations=cfg.xvector_tdnn_dilations,
            lin_neurons=cfg.xvector_lin_neurons,
            in_channels=cfg.xvector_in_channels
        )

    def forward(self, x):
        return self.backbone(x)
