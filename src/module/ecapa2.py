from math import ceil
from typing import Tuple, Optional, Union
from dataclasses import dataclass

from numpy import identity
import torch
import torch.nn as nn
from torch import Tensor
from timm.models.layers.drop import DropPath
from src.module.layer import (AttentiveStatPool, ChannelWiseCorrelationPooling, FlattenLayer,
                              MultiQueryMultiHeadAttentionPooling)
from src.module.conformer import Transpose
from src.module.resnet import SeLayer as SeLayer2d


def conv2d1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

def conv2d3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)

def conv1d1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv1d:
    """1x1 convolution"""
    return nn.Conv1d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

def conv1d3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv1d:
    """3x3 convolution with padding"""
    return nn.Conv1d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)

class ConvActBn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv: Union[nn.Conv1d, nn.Conv2d]
        self.act: Union[nn.ReLU, nn.GELU]
        self.bn: Union[nn.BatchNorm1d, nn.BatchNorm2d]
    
    def forward(self, x):
        return self.bn(self.act(self.conv(x)))

class Conv2d3x3ReluBn(ConvActBn):
    def __init__(
        self, in_channel, out_channel, stride
    ):
        super().__init__()
        self.conv = conv2d3x3(in_channel, out_channel, stride)
        self.act = nn.ReLU(inplace=True)
        self.bn = nn.BatchNorm2d(out_channel)

class LocalFeatureExtractor(nn.Module):
    def __init__(
        self,
        in_channel: int,
        out_channel: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        drop_path: float = 0.
    ):
        super().__init__()
        self.block1 = Conv2d3x3ReluBn(in_channel, out_channel, stride)
        self.block2 = Conv2d3x3ReluBn(out_channel, out_channel, 1)
        self.block3 = Conv2d3x3ReluBn(out_channel, out_channel, 1)
        self.se = SeLayer2d(out_channel)
        self.downsample = downsample if downsample \
            else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 \
            else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        identity = self.downsample(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.se(x)
        x = self.drop_path(x) + identity
        return x

class Conv1d1x1ReluBn(ConvActBn):
    def __init__(
        self,
        in_channel: int,
        out_channel: int
    ):
        super().__init__()
        self.conv = conv1d1x1(in_channel, out_channel)
        self.act = nn.ReLU(inplace=True)
        self.bn = nn.BatchNorm1d(out_channel)

class Conv1d3x3ReluBn(ConvActBn):
    def __init__(
        self,
        in_channel: int,
        out_channel: int
    ):
        super().__init__()
        self.conv = conv1d3x3(in_channel, out_channel)
        self.act = nn.ReLU(inplace=True)
        self.bn = nn.BatchNorm1d(out_channel)
    
class Res2Block1d(nn.Module):
    def __init__(
        self,
        in_channel: int,
        out_channel: int,
        scale: int = 8
    ) -> None:
        super().__init__()
        assert in_channel % scale == 0
        assert out_channel % scale == 0

        hidden_in = in_channel // scale
        hidden_out = out_channel // scale

        self.blocks = nn.ModuleList(
            [Conv1d3x3ReluBn(hidden_in, hidden_out) for _ in range(scale - 1)]
        )
        self.scale = scale

    def forward(self, x):
        """ Processes the input tensor x and returns an output tensor."""
        y = []
        for i, x_i in enumerate(torch.chunk(x, self.scale, dim=1)):
            if i == 0:
                y_i = x_i
            elif i == 1:
                y_i = self.blocks[i - 1](x_i)
            else:
                y_i = self.blocks[i - 1](x_i + y_i)
            y.append(y_i)
        y = torch.cat(y, dim=1)
        return y
    
class SeLayer1d(nn.Module):
    def __init__(self, channel, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
                nn.Linear(channel, channel // reduction),
                nn.ReLU(inplace=True),
                nn.Linear(channel // reduction, channel),
                nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y

class GlobalFeatureExtractor(nn.Module):
    def __init__(
        self, 
        in_channel: int,
        out_channel: int,
        downsample: Optional[nn.Module] = None,
        drop_path: float = 0.0
    ):
        super().__init__()
        self.block1 = Conv1d1x1ReluBn(in_channel, out_channel)
        self.block2 = Res2Block1d(out_channel, out_channel)
        self.block3 = Conv1d1x1ReluBn(out_channel, out_channel)
        self.se = SeLayer1d(out_channel)
        self.downsample = downsample if downsample \
            else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 \
            else nn.Identity()
    
    def forward(self, x):
        identity = self.downsample(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.se(x)
        x = self.drop_path(x) + identity
        return x

@dataclass
class Ecapa2ModuleConfig:
    ecapa2_input_channel: int = 1
    ecapa2_feature_dim: int = 256
    ecapa2_local_channel_num: Tuple[int] = (1, 128, 128, 128, 256, 256)
    ecapa2_local_layer_num: Tuple[int] = (3, 4, 4, 4, 5)
    ecapa2_local_blocks: Union[str, Tuple[str]] = 'LocalFeatureExtractor'
    ecapa2_global_hidden_channel: int = 1024
    ecapa2_global_out_channel: int = 1024
    ecapa2_global_layer_num: int = 2
    ecapa2_global_blocks: str = 'GlobalFeatureExtractor'
    ecapa2_drop_path: float = 0.3
    ecapa2_pooling: str = 'ASP'
    ecapa2_embedding_dim: int = 192
    ecapa2_dropout: float = 0.3
    ecapa2_out_bn: bool = True

block_map = {
    'LocalFeatureExtractor': LocalFeatureExtractor,
    'GlobalFeatureExtractor': GlobalFeatureExtractor
}

LOCAL_BLOCK = Union[
    LocalFeatureExtractor
]

GLOBAL_BLOCK = Union[
    GlobalFeatureExtractor
]

class Ecapa2Module(nn.Module):
    def __init__(
        self,
        cfg: Ecapa2ModuleConfig
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.drop_path = cfg.ecapa2_drop_path

        local_block = block_map[cfg.ecapa2_local_blocks]
        self.local_blocks = []
        for i in range(len(cfg.ecapa2_local_layer_num)):
            layer_num = cfg.ecapa2_local_layer_num[i]
            in_channel = cfg.ecapa2_local_channel_num[i]
            out_channel = cfg.ecapa2_local_channel_num[i+1]
            stride = 1 if i == 0 else (2, 1)
            self.local_blocks.append(self._make_local_layer(local_block, layer_num, in_channel, out_channel, stride))
        self.local_blocks = nn.Sequential(*self.local_blocks)
        
        global_in_channel = cfg.ecapa2_local_channel_num[-1] * \
            (cfg.ecapa2_feature_dim // (2**(len(cfg.ecapa2_local_layer_num)-1)))
        global_block = block_map[cfg.ecapa2_global_blocks]
        self.global_blocks = self._make_global_layer(
            global_block, 
            cfg.ecapa2_global_layer_num,
            global_in_channel,
            cfg.ecapa2_global_hidden_channel,
            cfg.ecapa2_global_out_channel
        )

        self.pooling, out_dim = self._get_pooling(cfg.ecapa2_global_out_channel)
        self.fc = nn.Linear(out_dim, cfg.ecapa2_embedding_dim)
        self.bn = nn.BatchNorm1d(cfg.ecapa2_embedding_dim) if cfg.ecapa2_out_bn \
            else nn.Identity()
        self.dropout = nn.Dropout(cfg.ecapa2_dropout)

        self.apply(self._init_weights)  

    def _get_pooling(self, backbone_out_dim):
        if self.cfg.ecapa2_pooling == 'ASP':
            pooling = AttentiveStatPool(backbone_out_dim)
            out_dim = backbone_out_dim * 2
        elif self.cfg.ecapa2_pooling == 'MQMHA':
            pooling = nn.Sequential(
                Transpose((1, 2)),
                MultiQueryMultiHeadAttentionPooling(backbone_out_dim, 16, 4))
            out_dim = backbone_out_dim * 2
        else:
            raise ValueError(f'invalid pooling: {self.cfg.ecapa2_pooling}')
        return pooling, out_dim   

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def _make_local_layer(self, block_type: LOCAL_BLOCK, block_num, in_channel, out_channel, stride):
        downsample = None
        if stride != 1:
            downsample = nn.Sequential(
                conv2d1x1(in_channel, out_channel, stride),
                nn.BatchNorm2d(out_channel),
            )

        layers = []
        layers.append(block_type(in_channel, out_channel, stride, 
            downsample=downsample, drop_path=self.drop_path))
        for _ in range(1, block_num):
            layers.append(block_type(out_channel, out_channel, 
                drop_path=self.drop_path))
        return nn.Sequential(*layers)

    def _make_global_layer(self, block_type: GLOBAL_BLOCK, block_num, in_channel, hidden_channel, out_channel):
        downsample = None
        if in_channel != hidden_channel:
            downsample = nn.Sequential(
                conv1d1x1(in_channel, out_channel),
                nn.BatchNorm1d(out_channel),
            )
        block_in = block_type(in_channel, hidden_channel, 
            downsample=downsample, drop_path=self.drop_path)
        block_out = block_type(hidden_channel, out_channel, drop_path=self.drop_path)
        layers = [block_in, block_out]
        for i in range(1, block_num-1):
            layers.insert(i, block_type(in_channel, out_channel, 
                drop_path=self.drop_path)
        )
        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        x = self.local_blocks(x)
        x = x.flatten(1, 2)
        x = self.global_blocks(x)
        x = self.pooling(x)
        x = self.fc(x)
        x = self.bn(x)
        embedding = self.dropout(x)
        return embedding

if __name__ == '__main__':
    cfg = Ecapa2ModuleConfig()
    model = Ecapa2Module(cfg)
    x = torch.randn(4, 1, 256, 10)
    embedding = model(x)
    print(embedding.shape)