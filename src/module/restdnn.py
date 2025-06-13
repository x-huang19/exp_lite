from typing import Tuple, Optional, Union
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
from speechbrain.lobes.models.ECAPA_TDNN import (Conv1d, TDNNBlock,
                                                 BatchNorm1d, SERes2NetBlock,
                                                 AttentiveStatisticsPooling)

from src.module.layer import ACT2FN, SqueezeLayer


# reimplementation
class TdnnBlock(nn.Module):
    def __init__(
        self, 
        in_channel, 
        out_channel, 
        kernel, 
        stride, 
        dilation, 
        group=1, 
        activation=nn.ReLU
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channel, out_channel, kernel, stride, 
            dilation, dilation, group, False, 'reflect'
        )
        self.bn = nn.BatchNorm1d(out_channel)
        self.act = activation()
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self, 
        in_channel, 
        out_channel, 
        kernel, 
        stride, 
        dilation, 
        group, 
        activation,
        downsample = None
    ):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channel, out_channel, kernel, stride, 
                dilation, dilation, group, False, 'reflect'
            ),
            nn.BatchNorm1d(out_channel),
            activation(),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(out_channel, out_channel, kernel, 1,
                dilation, dilation, group, False, 'reflect'
            ),
            nn.BatchNorm1d(out_channel),
            activation()
        )
        self.downsample = downsample if downsample \
            else nn.Identity()
    
    def forward(self, x):
        return self.block2(self.block1(x)+self.downsample(x))

class BasicBlockV2(nn.Module):
    # swap activation and batchnorm
    expansion = 1

    def __init__(
        self, 
        in_channel, 
        out_channel, 
        kernel, 
        stride, 
        dilation, 
        group, 
        activation,
        downsample = None
    ):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channel, out_channel, kernel, stride, 
                dilation, dilation, group, True, 'reflect'
            ),
            activation(),
            nn.BatchNorm1d(out_channel),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(out_channel, out_channel, kernel, 1,
                dilation, dilation, group, True, 'reflect'
            ),
            activation(),
            nn.BatchNorm1d(out_channel)
        )
        self.downsample = downsample if downsample \
            else nn.Identity()
    
    def forward(self, x):
        return self.block2(self.block1(x)+self.downsample(x))

class Bottleneck(nn.Module):
    pass

class Res2Block(nn.Module):
    def __init__(
        self, 
        in_channel, 
        out_channel, 
        kernel, 
        stride, 
        dilation, 
        group, 
        activation,
        downsample = None,
        scale = 8
    ):
        super().__init__()


class Res2NetBlockC(torch.nn.Module):
    def __init__(
        self, in_channels, out_channels, scale=8, kernel_size=3, dilation=1
    ):
        super().__init__()
        assert in_channels % scale == 0
        assert out_channels % scale == 0

        in_channel = in_channels // scale
        hidden_channel = out_channels // scale

        self.blocks1 = nn.ModuleList(
            [
                TDNNBlock(
                    in_channel,
                    hidden_channel,
                    kernel_size=kernel_size,
                    dilation=dilation,
                )
                for i in range(scale - 1)
            ]
        )
        self.blocks2 = nn.ModuleList(
            [
                TDNNBlock(
                    in_channel,
                    hidden_channel,
                    kernel_size=1,
                    dilation=dilation,
                )
                for i in range(scale - 1)
            ]
        )
        self.scale = scale

    def forward(self, x):
        y = []
        for i, x_i in enumerate(torch.chunk(x, self.scale, dim=1)):
            if i == 0:
                y_i = x_i
            elif i == 1:
                y_i_1 = self.blocks1[i-1](x_i)
                y_i_2 = self.blocks2[i-1](x_i)
                y_i = y_i_1 + y_i_2
            else:
                y_i_1 = self.blocks1[i-1](x_i + y_i_1)
                y_i_2 = self.blocks2[i-1](x_i + y_i_2)
                y_i = y_i_1 + y_i_2
            y.append(y_i)
            
        y = torch.cat(y, dim=1)
        return y

class SeRes2NetBlockC(SERes2NetBlock):
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1,
    ):
        super().__init__(
            in_channels, 
            out_channels, 
            res2net_scale=res2net_scale, 
            se_channels=se_channels, 
            kernel_size=kernel_size,
            dilation=dilation,
            activation=activation,
            groups=groups
        )
        self.res2net_block = Res2NetBlockC(
            out_channels, out_channels, res2net_scale, kernel_size, dilation
        )

@dataclass
class ResTdnnModuleConfig:
    restdnn_feature_dim: int = 80
    restdnn_channel_num: Tuple[int] = (64, 128, 256, 512)
    restdnn_stem: Tuple[int] = (5, 1, 1) # kernel, dilation, group
    restdnn_layer_num: Tuple[int] = (3, 4, 6, 3)
    restdnn_kernel_num: Tuple[int] = (3, 3, 3, 3)
    restdnn_stride_num: Tuple[int] = (1, 2, 2, 2)
    restdnn_dilation_num: Tuple[int] = (1, 1, 1, 1)
    restdnn_group_num: Tuple[int] = (1, 1, 1, 1)
    restdnn_blocks: Tuple[str] = ('BasicBlock', ) * 4
    restdnn_block_kwargs: Optional[dict] = None
    restdnn_activation: str = 'relu'
    restdnn_pooling: str = 'asp'
    restdnn_attention_channel: int = 128
    restdnn_global_context: bool = True
    restdnn_embedding_dim: int = 512
    restdnn_out_bn: bool = False
    restdnn_dropout: float = 0.3

block_map = {
    'BasicBlock': BasicBlock
}

BLOCK = Union[BasicBlock, None]

class ResTdnnModule(nn.Module):
    def __init__(
        self,
        cfg: ResTdnnModuleConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.layer = cfg.restdnn_layer_num
        self.channel = cfg.restdnn_channel_num
        self.kernel = cfg.restdnn_kernel_num
        self.stride = cfg.restdnn_stride_num
        self.dilation = cfg.restdnn_dilation_num
        self.group = cfg.restdnn_group_num
        self.blocks = cfg.restdnn_blocks
        self.activation = ACT2FN[cfg.restdnn_activation]

        self.cur_channel = self.channel[0]
        stem_cfg = cfg.restdnn_stem
        self.stem = TDNNBlock(
            cfg.restdnn_feature_dim, self.channel[0],
            stem_cfg[0], stem_cfg[1], 
            self.activation, stem_cfg[2]
        )
        self.layer1 = self._make_layer(block_map[self.blocks[0]], 0)
        self.layer2 = self._make_layer(block_map[self.blocks[1]], 1)
        self.layer3 = self._make_layer(block_map[self.blocks[2]], 2)
        self.layer4 = self._make_layer(block_map[self.blocks[3]], 3)
        self.pooling, out_dim = self._get_pooling()
        self.fc = nn.Linear(out_dim, cfg.restdnn_embedding_dim)
        self.bn = nn.BatchNorm1d(cfg.restdnn_embedding_dim) if cfg.restdnn_out_bn \
            else nn.Identity()
        self.dropout = nn.Dropout(cfg.restdnn_dropout)

    def _make_layer(self, block: BLOCK, layer_id):
        out_channel = self.channel[layer_id]
        layer_num = self.layer[layer_id]
        kernel = self.kernel[layer_id]
        stride = self.stride[layer_id]
        dilation = self.dilation[layer_id]
        group = self.group[layer_id]

        downsample = None
        if stride != 1 or self.cur_channel != out_channel * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(self.cur_channel, out_channel * block.expansion, 
                    1, stride, groups=group, bias=False
                ),
                nn.BatchNorm1d(out_channel * block.expansion)
            )
        
        layers = []
        layers.append(
            block(self.cur_channel, out_channel, kernel, stride, dilation, group, 
                self.activation, downsample=downsample
            )
        )
        self.cur_channel = out_channel * block.expansion
        for _ in range(1, layer_num):
            layers.append(
                block(
                    out_channel, out_channel, kernel, 1, dilation, group, self.activation
                )
            )
        return nn.Sequential(*layers)

    def _get_pooling(self):
        if self.cfg.restdnn_pooling == 'asp':
            pooling = nn.Sequential(
                AttentiveStatisticsPooling(
                    self.channel[-1], 
                    self.cfg.restdnn_attention_channel, 
                    self.cfg.restdnn_global_context
                ),
                SqueezeLayer(-1),
                nn.BatchNorm1d(self.channel[-1] * 2)
            )
            out_dim = self.channel[-1] * 2
        else:
            raise ValueError(f'invalid restdnn_pooling: {self.cfg.restdnn_pooling}')
        return pooling, out_dim
    
    def forward(self, x: Tensor):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pooling(x)
        x = self.fc(x)
        x = self.bn(x)
        embedding = self.dropout(x)
        return embedding
