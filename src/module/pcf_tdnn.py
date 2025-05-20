import math
from typing import List, Tuple, Union, Optional
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from speechbrain.lobes.models.ECAPA_TDNN import (Conv1d, TDNNBlock,
                                                 BatchNorm1d, Res2NetBlock,
                                                 SERes2NetBlock,
                                                 AttentiveStatisticsPooling)

from src.module.layer import ACT2FN


def gen_shuffle_id(channel, group, fusion):
    # channel = torch.tensor(range(channel)).reshape(8, 8, 8)
    # return torch.cat([torch.cat(channel[i*2:(i+1)*2, :, :].reshape(2, 8, 8, 1).chunk(2), dim=-1).reshape(2, 8, -1).sort()[0] for i in range(4)], dim=-1).transpose(0, 1).contiguous().view(-1)
    ids = torch.tensor(range(channel)).reshape(group, group, channel // group // group, 1)
    return torch.cat(
        [
            torch.cat(
                ids[i*fusion:(i+1)*fusion, :, :].chunk(fusion), 
                dim=-1
            ).reshape(fusion, group, -1).sort()[0] 
            for i in range(group // fusion)
        ], 
        dim=-1
    ).transpose(0, 1).contiguous().view(-1)

def gen_shuffle_id_v2(channel, group, fusion):
    ids = torch.tensor(range(channel)).reshape(group, fusion, -1)
    return torch.cat(
        [
            torch.cat(
                ids[i*fusion:(i+1)*fusion].chunk(fusion), 
                dim=-1
            ).reshape(fusion, -1)
            for i in range(group // fusion)
        ]
    ).view(-1)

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

class Res2NetBlockD(torch.nn.Module):
    def __init__(
        self, in_channels, out_channels, scale=8, kernel_size=3, dilation=1, group=1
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
                    groups=group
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
                    groups=group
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

class SEBlockV2(nn.Module):
    """An implementation of squeeze-and-excitation block.

    Arguments
    ---------
    in_channels : int
        The number of input channels.
    se_channels : int
        The number of output channels after squeeze.
    out_channels : int
        The number of output channels.

    Example
    -------
    >>> inp_tensor = torch.rand([8, 120, 64]).transpose(1, 2)
    >>> se_layer = SEBlock(64, 16, 64)
    >>> lengths = torch.rand((8,))
    >>> out_tensor = se_layer(inp_tensor, lengths).transpose(1, 2)
    >>> out_tensor.shape
    torch.Size([8, 120, 64])
    """
    # add groups

    def __init__(self, in_channels, se_channels, out_channels, groups=1):
        super().__init__()

        self.conv1 = Conv1d(
            in_channels=in_channels, out_channels=se_channels, kernel_size=1, groups=groups
        )
        self.relu = torch.nn.ReLU(inplace=True)
        self.conv2 = Conv1d(
            in_channels=se_channels, out_channels=out_channels, kernel_size=1, groups=groups
        )
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, x: Tensor):
        """ Processes the input tensor x and returns an output tensor."""
        L = x.shape[-1]
        s = x.mean(dim=2, keepdim=True)

        s = self.relu(self.conv1(s))
        s = self.sigmoid(self.conv2(s))

        return s * x

class SeRes2NetBlockD(nn.Module):
    const_group = 8
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1 # used as fusion, true group is const_group
    ):
        super().__init__()
        self.tdnn1 = TDNNBlock(
            in_channels,
            out_channels,
            kernel_size=1,
            dilation=1,
            activation=activation,
            groups=self.const_group,
        )
        self.res2net_block = Res2NetBlockD(
            out_channels, out_channels, res2net_scale, kernel_size, dilation, self.const_group
        )
        self.shortcut = nn.Identity()
        self.tdnn2 = TDNNBlock(
            out_channels,
            out_channels,
            kernel_size=1,
            dilation=1,
            activation=activation,
            groups=self.const_group,
        )
        self.se_block = SEBlockV2(out_channels, se_channels, out_channels, self.const_group)
        permutation = gen_shuffle_id(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation', permutation)
    
    def forward(self, x):
        """ Processes the input tensor x and returns an output tensor."""
        residual = x

        x = self.tdnn1(x)
        x = self.res2net_block(x[:, self.permutation, :])
        x = self.tdnn2(x[:, self.permutation, :])
        x = self.se_block(x)

        return x + residual

class SeRes2NetBlockDV2(SeRes2NetBlockD):
    # add permutation 2
    const_group = 8
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1 # used as fusion, true group is const_group
    ):
        super().__init__(in_channels=in_channels, 
            out_channels=out_channels, 
            res2net_scale=res2net_scale, 
            se_channels=se_channels,
            kernel_size=kernel_size,
            dilation=dilation, 
            activation=activation,
            groups=groups
        )

        permutation = gen_shuffle_id(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation', permutation)
        permutation_2 = gen_shuffle_id_v2(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation_2', permutation_2)
        permutation_3 = permutation[permutation_2]
        self.register_buffer('permutation_3', permutation_3)
    
    def forward(self, x):
        """ Processes the input tensor x and returns an output tensor."""
        residual = x

        x = self.tdnn1(x[:, self.permutation_2])
        x = self.res2net_block(x[:, self.permutation])
        x = self.tdnn2(x[:, self.permutation_3])
        x = self.se_block(x[:, self.permutation_2])

        return x + residual

class SeRes2NetBlockDV3(nn.Module):
    # remove permutation
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1 # used as fusion, true group is const_group
    ):
        super().__init__()
        self.tdnn1 = TDNNBlock(
            in_channels,
            out_channels,
            kernel_size=1,
            dilation=1,
            activation=activation,
            groups=groups,
        )
        self.res2net_block = Res2NetBlockD(
            out_channels, out_channels, res2net_scale, kernel_size, dilation, groups
        )
        self.shortcut = nn.Identity()
        self.tdnn2 = TDNNBlock(
            out_channels,
            out_channels,
            kernel_size=1,
            dilation=1,
            activation=activation,
            groups=groups,
        )
        self.se_block = SEBlockV2(out_channels, se_channels, out_channels, groups)
    
    def forward(self, x):
        """ Processes the input tensor x and returns an output tensor."""
        residual = x

        x = self.tdnn1(x)
        x = self.res2net_block(x)
        x = self.tdnn2(x)
        x = self.se_block(x)

        return x + residual

class Res2NetBlockE(nn.Module):
    # remove branch, retain group
    def __init__(
        self, in_channels, out_channels, scale=8, kernel_size=3, dilation=1, group=1
    ):
        super().__init__()
        assert in_channels % scale == 0
        assert out_channels % scale == 0

        in_channel = in_channels // scale
        hidden_channel = out_channels // scale

        self.blocks = nn.ModuleList(
            [
                TDNNBlock(
                    in_channel,
                    hidden_channel,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    groups=group
                )
                for i in range(scale - 1)
            ]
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

class SeRes2NetBlockE(SeRes2NetBlockD):
    const_group = 8
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1 # used as fusion, true group is const_group
    ):
        super().__init__(
            in_channels=in_channels, 
            out_channels=out_channels, 
            res2net_scale=res2net_scale, 
            se_channels=se_channels,
            kernel_size=kernel_size,
            dilation=dilation, 
            activation=activation,
            groups=groups
        )
        self.res2net_block = Res2NetBlockE(
            out_channels, 
            out_channels, 
            res2net_scale, 
            kernel_size, 
            dilation, 
            self.const_group
        )

class SeRes2NetBlockEV2(SeRes2NetBlockE):
    # add permutation 2
    const_group = 8
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1 # used as fusion, true group is const_group
    ):
        super().__init__(
            in_channels=in_channels, 
            out_channels=out_channels, 
            res2net_scale=res2net_scale, 
            se_channels=se_channels,
            kernel_size=kernel_size,
            dilation=dilation, 
            activation=activation,
            groups=groups
        )

        permutation = gen_shuffle_id(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation', permutation)
        permutation_2 = gen_shuffle_id_v2(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation_2', permutation_2)
        permutation_3 = permutation[permutation_2]
        self.register_buffer('permutation_3', permutation_3)

    def forward(self, x):
        """ Processes the input tensor x and returns an output tensor."""
        residual = x

        x = self.tdnn1(x[:, self.permutation_2])
        x = self.res2net_block(x[:, self.permutation])
        x = self.tdnn2(x[:, self.permutation_3])
        x = self.se_block(x[:, self.permutation_2])

        return x + residual

class SeRes2NetBlockEV3(SeRes2NetBlockE):
    # add permutation 2, add drop out
    const_group = 8
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1 # used as fusion, true group is const_group
    ):
        super().__init__(
            in_channels=in_channels, 
            out_channels=out_channels, 
            res2net_scale=res2net_scale, 
            se_channels=se_channels,
            kernel_size=kernel_size,
            dilation=dilation, 
            activation=activation,
            groups=groups
        )

        permutation = gen_shuffle_id(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation', permutation)
        permutation_2 = gen_shuffle_id_v2(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation_2', permutation_2)
        permutation_3 = permutation[permutation_2]
        self.register_buffer('permutation_3', permutation_3)
        self.drop = nn.Dropout(p=0.3)

    def forward(self, x):
        """ Processes the input tensor x and returns an output tensor."""
        residual = x

        x = self.tdnn1(x[:, self.permutation_2])
        x = self.res2net_block(x[:, self.permutation])
        x = self.tdnn2(x[:, self.permutation_3])
        x = self.se_block(x[:, self.permutation_2])

        return self.drop(x + residual)

class Res2NetBlockF(torch.nn.Module):
    # remove identity link of first subbands
    def __init__(
        self, in_channels, out_channels, scale=8, kernel_size=3, dilation=1, group=1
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
                    groups=group
                )
                for _ in range(scale)
            ]
        )
        self.blocks2 = nn.ModuleList(
            [
                TDNNBlock(
                    in_channel,
                    hidden_channel,
                    kernel_size=1,
                    dilation=dilation,
                    groups=group
                )
                for _ in range(scale)
            ]
        )
        self.scale = scale

    def forward(self, x):
        y = []
        for i, x_i in enumerate(torch.chunk(x, self.scale, dim=1)):
            if i == 0:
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

class SeRes2NetBlockF(nn.Module):
    const_group = 8
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1 # used as fusion, true group is const_group
    ):
        super().__init__()
        self.tdnn1 = TDNNBlock(
            in_channels,
            out_channels,
            kernel_size=1,
            dilation=1,
            activation=activation,
            groups=self.const_group,
        )
        self.res2net_block = Res2NetBlockF(
            out_channels, out_channels, res2net_scale, kernel_size, dilation, self.const_group
        )
        self.shortcut = nn.Identity()
        self.tdnn2 = TDNNBlock(
            out_channels,
            out_channels,
            kernel_size=1,
            dilation=1,
            activation=activation,
            groups=self.const_group,
        )
        self.se_block = SEBlockV2(out_channels, se_channels, out_channels, self.const_group)
        permutation = gen_shuffle_id(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation', permutation)
        permutation_2 = gen_shuffle_id_v2(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation_2', permutation_2)
        permutation_3 = permutation[permutation_2]
        self.register_buffer('permutation_3', permutation_3)
    
    def forward(self, x):
        """ Processes the input tensor x and returns an output tensor."""
        residual = x

        x = self.tdnn1(x[:, self.permutation_2])
        x = self.res2net_block(x[:, self.permutation])
        x = self.tdnn2(x[:, self.permutation_3])
        x = self.se_block(x[:, self.permutation_2])

        return x + residual

class RepvggBlock(nn.Module):
    # to do
    def __init__(self, in_channels, out_channels, kernel, dilation, group) -> None:
        super().__init__()
        assert kernel == 3
        self.conv3x3 = nn.Conv1d(in_channels, out_channels, kernel_size=3, dilation=dilation, groups=group)
        self.bn3 = nn.BatchNorm1d(out_channels)
        self.conv1x1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, dilation=dilation, groups=group)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(True)
    
    def forward(self, x):
        return self.act()

class RepeatBlock(nn.Module):
    def __init__(self, in_channel, out_channel, dim) -> None:
        super().__init__()
        assert out_channel % in_channel == 0
        self.ext_num = out_channel // in_channel
        self.dim = dim
    
    def forward(self, x: Tensor):
        return x.repeat_interleave(self.ext_num, self.dim)

class NecttBlock(nn.Module):
    # NEC-TT Speaker Verification System for SRE’19 CTS Challenge
    # interspeech 2020
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size=1,
            dilation=1,
            activation=torch.nn.ReLU,
            groups=1,
            **kwargs
        ) -> None:
        super().__init__()
        self.tdnn1 = TDNNBlock(
            in_channels,
            out_channels,
            kernel_size,
            dilation,
            activation,
            groups
        )
        self.tdnn2 = TDNNBlock(
            out_channels,
            out_channels,
            1, 1,
            activation,
            groups
        )
    
    def forward(self, x):
        x = self.tdnn1(x)
        x = self.tdnn2(x)
        return x

class NecttBlockSe(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1,
        **kwargs
    ):
        super().__init__()
        self.block = NecttBlock(
            in_channels, out_channels, kernel_size, dilation, activation, groups
        )
        self.se = SEBlockV2(
            out_channels, se_channels, out_channels, groups
        )
    
    def forward(self, x):
        identity = x
        x = self.block(x)
        x = self.se(x)
        return x + identity

class NecttBlockSeV2(NecttBlockSe):
    const_group=8

    def __init__(
        self,
        in_channels,
        out_channels,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1,
        **kwargs
    ):
        super().__init__(
            in_channels,
            out_channels,
            se_channels,
            kernel_size,
            dilation,
            activation,
            self.const_group
        )
        permutation = gen_shuffle_id_v2(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation', permutation)
    
    def forward(self, x: Tensor) -> Tensor:
        identity = x
        x = self.block(x[:, self.permutation])
        x = self.se(x)
        return x + identity

class Bottleneck(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1
    ):
        super().__init__()
        self.tdnn1 = TDNNBlock(
            in_channels,
            out_channels,
            1, 1,
            activation,
            groups
        )
        self.tdnn2 = TDNNBlock(
            out_channels,
            out_channels,
            kernel_size, dilation,
            activation,
            groups=groups
        )
        self.tdnn3 = TDNNBlock(
            out_channels,
            out_channels,
            1, 1,
            activation,
            groups
        )

    def forward(self, x):
        x = self.tdnn1(x)
        x = self.tdnn2(x)
        x = self.tdnn3(x)
        return x
    
class BottleneckSe(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1
    ) -> None:
        super().__init__()
        self.btnk = Bottleneck(
            in_channels, out_channels, kernel_size,
            dilation, activation, groups
        )
        self.se = SEBlockV2(
            out_channels, se_channels,
            out_channels, groups
        )
    
    def forward(self, x):
        identity = x
        x = self.btnk(x)
        x = self.se(x)
        return x + identity

class BottleneckSeV2(BottleneckSe):
    const_group = 8
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            res2net_scale,
            se_channels,
            kernel_size,
            dilation,
            activation,
            self.const_group
        )
        permutation = gen_shuffle_id_v2(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation', permutation)
    
    def forward(self, x):
        identity = x
        x = self.btnk(x[:, self.permutation])
        x = self.se(x)
        return x + identity

class BottleneckDw(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1
    ):
        super().__init__()
        self.tdnn1 = TDNNBlock(
            in_channels,
            out_channels,
            1, 1,
            activation,
            groups
        )
        self.tdnn2 = TDNNBlock(
            out_channels,
            out_channels,
            kernel_size, dilation,
            activation,
            groups=out_channels
        )
        self.tdnn3 = TDNNBlock(
            out_channels,
            out_channels,
            1, 1,
            activation,
            groups
        )
    
    def forward(self, x):
        x = self.tdnn1(x)
        x = self.tdnn2(x)
        x = self.tdnn3(x)
        return x

class BottleneckDwSe(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1 # used as fusion, true group is const_group
    ) -> None:
        super().__init__()
        self.btnk = BottleneckDw(
            in_channels, out_channels, kernel_size,
            dilation, activation, groups
        )
        self.se = SEBlockV2(
            out_channels, se_channels,
            out_channels, groups
        )
    
    def forward(self, x: Tensor) -> Tensor:
        identity = x
        x = self.btnk(x)
        x = self.se(x)
        return x + identity

class BottleneckDwSeV2(BottleneckDwSe):
    const_group = 8
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            res2net_scale,
            se_channels,
            kernel_size,
            dilation,
            activation,
            self.const_group
        )
        permutation = gen_shuffle_id_v2(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation', permutation)
    
    def forward(self, x):
        identity = x
        x = self.btnk(x[:, self.permutation])
        x = self.se(x)
        return x + identity

# add expansion
class BottleneckV2(nn.Module):
    expansion=4
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1
    ):
        super().__init__()
        hidden_channel = in_channels*self.expansion
        self.tdnn1 = TDNNBlock(
            in_channels,
            hidden_channel,
            1, 1,
            activation,
            groups
        )
        self.tdnn2 = TDNNBlock(
            hidden_channel,
            hidden_channel,
            kernel_size, dilation,
            activation,
            groups=groups
        )
        self.tdnn3 = TDNNBlock(
            hidden_channel,
            out_channels,
            1, 1,
            activation,
            groups
        )

    def forward(self, x):
        x = self.tdnn1(x)
        x = self.tdnn2(x)
        x = self.tdnn3(x)
        return x
    
class BottleneckV2Se(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1
    ) -> None:
        super().__init__()
        self.btnk = BottleneckV2(
            in_channels, out_channels, kernel_size,
            dilation, activation, groups
        )
        self.se = SEBlockV2(
            out_channels, se_channels,
            out_channels, groups
        )
    
    def forward(self, x):
        identity = x
        x = self.btnk(x)
        x = self.se(x)
        return x + identity

class BottleneckV2SeV2(BottleneckV2Se):
    const_group = 8
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            res2net_scale,
            se_channels,
            kernel_size,
            dilation,
            activation,
            self.const_group
        )
        permutation = gen_shuffle_id_v2(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation', permutation)
    
    def forward(self, x):
        identity = x
        x = self.btnk(x[:, self.permutation])
        x = self.se(x)
        return x + identity

class BottleneckDwV2(nn.Module):
    expansion=4
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1
    ):
        super().__init__()
        hidden_channel = in_channels * self.expansion
        self.tdnn1 = TDNNBlock(
            in_channels,
            hidden_channel,
            1, 1,
            activation,
            groups
        )
        self.tdnn2 = TDNNBlock(
            hidden_channel,
            hidden_channel,
            kernel_size, dilation,
            activation,
            groups=hidden_channel
        )
        self.tdnn3 = TDNNBlock(
            hidden_channel,
            out_channels,
            1, 1,
            activation,
            groups
        )
    
    def forward(self, x):
        x = self.tdnn1(x)
        x = self.tdnn2(x)
        x = self.tdnn3(x)
        return x

class BottleneckDwV2Se(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1 # used as fusion, true group is const_group
    ) -> None:
        super().__init__()
        self.btnk = BottleneckDwV2(
            in_channels, out_channels, kernel_size,
            dilation, activation, groups
        )
        self.se = SEBlockV2(
            out_channels, se_channels,
            out_channels, groups
        )
    
    def forward(self, x: Tensor) -> Tensor:
        identity = x
        x = self.btnk(x)
        x = self.se(x)
        return x + identity

class BottleneckDwV2SeV2(BottleneckDwV2Se):
    const_group = 8
    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=torch.nn.ReLU,
        groups=1
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            res2net_scale,
            se_channels,
            kernel_size,
            dilation,
            activation,
            self.const_group
        )
        permutation = gen_shuffle_id_v2(in_channels, self.const_group, self.const_group // groups)
        self.register_buffer('permutation', permutation)
    
    def forward(self, x):
        identity = x
        x = self.btnk(x[:, self.permutation])
        x = self.se(x)
        return x + identity

@dataclass
class PcfTdnnModuleConfig:
    pcf_version: int = 1
    pcf_feature_dim: int = 80
    pcf_embedding_dim: int = 192
    pcf_activation: str = 'gelu'
    pcf_layer_num: Tuple[int] = (2, 2, 2, 2)
    pcf_link: str = 'TDNNBlock'
    pcf_block: Union[str, list[str]] = 'SeRes2NetBlockC'
    pcf_block_kwargs: Optional[dict] = None
    pcf_channels: Tuple[int] = (512, 512, 512, 512, 512, 2048)
    pcf_kernel_sizes: Tuple[int] = (5, 3, 3, 3, 3, 1)
    pcf_dilations: Tuple[int] = (1, 1, 2, 3, 4, 1)
    pcf_groups: Tuple[int] = (8, 8, 4, 2, 1, 1)
    pcf_attention_channels: int = 128
    pcf_res2net_scale: int = 8
    pcf_se_channels: int = 128
    pcf_global_context: bool = True
    pcf_fix_mfa: bool = True
    pcf_link_type: int = 1
    pcf_pooling_type: int = 1
    pcf_linear_type: int = 1

    def __post_init__(self):
        if self.pcf_block_kwargs is None:
            self.pcf_block_kwargs = {}

block_map = {
    'SeRes2NetBlock': SERes2NetBlock,
    'SeRes2NetBlockC': SeRes2NetBlockC,
    'SeRes2NetBlockD': SeRes2NetBlockD,
    'SeRes2NetBlockE': SeRes2NetBlockE,
    'SeRes2NetBlockDV2': SeRes2NetBlockDV2,
    'SeRes2NetBlockEV2': SeRes2NetBlockEV2,
    'SeRes2NetBlockF': SeRes2NetBlockF,
    'NecttBlockSe': NecttBlockSe,
    'NecttBlockSeV2': NecttBlockSeV2,
    'BottleneckSe': BottleneckSe,
    'BottleneckSeV2': BottleneckSeV2,
    'BottleneckDwSe': BottleneckDwSe,
    'BottleneckDwSeV2': BottleneckDwSeV2,
    'BottleneckV2Se': BottleneckV2Se,
    'BottleneckV2SeV2': BottleneckV2SeV2,
    'BottleneckDwV2Se': BottleneckDwV2Se,
    'BottleneckDwV2SeV2': BottleneckDwV2SeV2,
}

# origin
class PcfTdnnModule(nn.Module):
    def __init__(
        self,
        cfg: PcfTdnnModuleConfig
    ):
        super().__init__()
        self.cfg = cfg
        assert len(cfg.pcf_channels) == len(cfg.pcf_kernel_sizes)
        assert len(cfg.pcf_channels) == len(cfg.pcf_dilations)
        self.channels = cfg.pcf_channels
        self.links = nn.ModuleList()
        self.blocks = nn.ModuleList()
        self.act = ACT2FN[cfg.pcf_activation]

        for i in range(1, len(cfg.pcf_channels) - 1):
            self.links.append(TDNNBlock(
                cfg.pcf_feature_dim,
                cfg.pcf_channels[0],
                cfg.pcf_kernel_sizes[0],
                cfg.pcf_dilations[0],
                self.act,
                cfg.pcf_groups[i])
            )

        # SE-Res2Net layers
        for i in range(1, len(cfg.pcf_channels) - 1):
            tblocks = nn.Sequential(
                SeRes2NetBlockC(
                    cfg.pcf_channels[i - 1], cfg.pcf_channels[i],
                    res2net_scale=cfg.pcf_res2net_scale,
                    se_channels=cfg.pcf_se_channels,
                    kernel_size=cfg.pcf_kernel_sizes[i],
                    dilation=cfg.pcf_dilations[i],
                    activation=self.act,
                    groups=cfg.pcf_groups[i],
                ),
                SeRes2NetBlockC(
                    cfg.pcf_channels[i - 1], cfg.pcf_channels[i],
                    res2net_scale=cfg.pcf_res2net_scale,
                    se_channels=cfg.pcf_se_channels,
                    kernel_size=cfg.pcf_kernel_sizes[i],
                    dilation=cfg.pcf_dilations[i],
                    activation=self.act,
                    groups=cfg.pcf_groups[i],
                )
            )
            self.blocks.append(tblocks)

        pooling_dim = 1536 if cfg.pcf_fix_mfa else cfg.pcf_channels[-1]
        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            cfg.pcf_channels[-1],
            pooling_dim,
            cfg.pcf_kernel_sizes[-1],
            cfg.pcf_dilations[-1],
            self.act,
            groups=cfg.pcf_groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            pooling_dim,
            attention_channels=cfg.pcf_attention_channels,
            global_context=cfg.pcf_global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=pooling_dim * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=pooling_dim * 2,
            out_channels=cfg.pcf_embedding_dim,
            kernel_size=1,
        )

    def forward(self, x: Tensor) -> Tensor:
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links[0](identity))
        x1 = self.blocks[1](x + self.links[1](identity))
        x2 = self.blocks[2](x1 + self.links[2](identity))
        x3 = self.blocks[3](x2 + self.links[3](identity))

        # Multi-layer feature aggregation
        x = torch.cat([x, x1, x2, x3], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2).squeeze(1)
        return x

# add inblock shuffle
class PcfTdnnV2Module(nn.Module):
    def __init__(
        self,
        cfg: PcfTdnnModuleConfig
    ):
        super().__init__()
        self.cfg = cfg
        assert len(cfg.pcf_channels) == len(cfg.pcf_kernel_sizes)
        assert len(cfg.pcf_channels) == len(cfg.pcf_dilations)
        self.channels = cfg.pcf_channels
        self.links = nn.ModuleList()
        self.blocks = nn.ModuleList()
        self.act = ACT2FN[cfg.pcf_activation]
        block = block_map[cfg.pcf_block]

        for i in range(1, len(cfg.pcf_channels) - 1):
            if cfg.pcf_link == 'TDNNBlock':
                self.links.append(TDNNBlock(
                    cfg.pcf_feature_dim,
                    cfg.pcf_channels[0],
                    cfg.pcf_kernel_sizes[0],
                    cfg.pcf_dilations[0],
                    self.act,
                    cfg.pcf_groups[i])
                )
            elif cfg.pcf_link == 'RepeatBlock':
                self.links.append(RepeatBlock(
                    cfg.pcf_feature_dim,
                    cfg.pcf_channels[0],
                    1)
                )

        # SE-Res2Net layers
        for i in range(1, len(cfg.pcf_channels) - 1):
            t = [block(
                    cfg.pcf_channels[i - 1], cfg.pcf_channels[i],
                    res2net_scale=cfg.pcf_res2net_scale,
                    se_channels=cfg.pcf_se_channels,
                    kernel_size=cfg.pcf_kernel_sizes[i],
                    dilation=cfg.pcf_dilations[i],
                    activation=self.act,
                    groups=cfg.pcf_groups[i],
                    **cfg.pcf_block_kwargs
                ) for _ in range(cfg.pcf_layer_num[i-1])]
            tblocks = nn.Sequential(*t)
            self.blocks.append(tblocks)

        pooling_dim = 1536 if cfg.pcf_fix_mfa else cfg.pcf_channels[-1]
        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            cfg.pcf_channels[-1],
            pooling_dim,
            cfg.pcf_kernel_sizes[-1],
            cfg.pcf_dilations[-1],
            self.act,
            groups=cfg.pcf_groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            pooling_dim,
            attention_channels=cfg.pcf_attention_channels,
            global_context=cfg.pcf_global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=pooling_dim * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=pooling_dim * 2,
            out_channels=cfg.pcf_embedding_dim,
            kernel_size=1,
        )

    def forward(self, x: Tensor) -> Tensor:
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links[0](identity))
        x1 = self.blocks[1](x + self.links[1](identity))
        x2 = self.blocks[2](x1 + self.links[2](identity))
        x3 = self.blocks[3](x2 + self.links[3](identity))

        # Multi-layer feature aggregation
        x = torch.cat([x, x1, x2, x3], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2).squeeze(1)
        return x

# replace last block with origin block 
class PcfTdnnV3Module(nn.Module):
    def __init__(
        self,
        cfg: PcfTdnnModuleConfig
    ):
        super().__init__()
        self.cfg = cfg
        assert len(cfg.pcf_channels) == len(cfg.pcf_kernel_sizes)
        assert len(cfg.pcf_channels) == len(cfg.pcf_dilations)
        self.channels = cfg.pcf_channels
        self.links = nn.ModuleList()
        self.blocks = nn.ModuleList()
        self.act = ACT2FN[cfg.pcf_activation]
        block = block_map[cfg.pcf_block]

        for i in range(1, len(cfg.pcf_channels) - 1):
            if cfg.pcf_link == 'TDNNBlock':
                self.links.append(TDNNBlock(
                    cfg.pcf_feature_dim,
                    cfg.pcf_channels[0],
                    cfg.pcf_kernel_sizes[0],
                    cfg.pcf_dilations[0],
                    self.act,
                    cfg.pcf_groups[i])
                )
            elif cfg.pcf_link == 'RepeatBlock':
                self.links.append(RepeatBlock(
                    cfg.pcf_feature_dim,
                    cfg.pcf_channels[0],
                    1)
                )

        # SE-Res2Net layers
        for i in range(1, len(cfg.pcf_channels) - 2):
            t = [block(
                    cfg.pcf_channels[i - 1], cfg.pcf_channels[i],
                    res2net_scale=cfg.pcf_res2net_scale,
                    se_channels=cfg.pcf_se_channels,
                    kernel_size=cfg.pcf_kernel_sizes[i],
                    dilation=cfg.pcf_dilations[i],
                    activation=self.act,
                    groups=cfg.pcf_groups[i],
                    **cfg.pcf_block_kwargs
                ) for _ in range(cfg.pcf_layer_num[i-1])]
            self.blocks.append(nn.Sequential(*t))
        t = [SeRes2NetBlockC(cfg.pcf_channels[-2], cfg.pcf_channels[-2],
                    res2net_scale=cfg.pcf_res2net_scale,
                    se_channels=cfg.pcf_se_channels,
                    kernel_size=cfg.pcf_kernel_sizes[-2],
                    dilation=cfg.pcf_dilations[-2],
                    activation=self.act,
                    groups=cfg.pcf_groups[-2],
                ) for _ in range(cfg.pcf_layer_num[-1])]
        self.blocks.append(nn.Sequential(*t))

        pooling_dim = 1536 if cfg.pcf_fix_mfa else cfg.pcf_channels[-1]
        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            cfg.pcf_channels[-1],
            pooling_dim,
            cfg.pcf_kernel_sizes[-1],
            cfg.pcf_dilations[-1],
            self.act,
            groups=cfg.pcf_groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            pooling_dim,
            attention_channels=cfg.pcf_attention_channels,
            global_context=cfg.pcf_global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=pooling_dim * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=pooling_dim * 2,
            out_channels=cfg.pcf_embedding_dim,
            kernel_size=1,
        )

    def forward(self, x: Tensor) -> Tensor:
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links[0](identity))
        x1 = self.blocks[1](x + self.links[1](identity))
        x2 = self.blocks[2](x1 + self.links[2](identity))
        x3 = self.blocks[3](x2 + self.links[3](identity))

        # Multi-layer feature aggregation
        x = torch.cat([x, x1, x2, x3], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2).squeeze(1)
        return x

# based on v3, remove mfa
class PcfTdnnV4Module(PcfTdnnV3Module):
    def forward(self, x: Tensor):
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links[0](identity))
        x = self.blocks[1](x + self.links[1](identity))
        x = self.blocks[2](x + self.links[2](identity))
        x = self.blocks[3](x + self.links[3](identity))

        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2).squeeze(1)
        return x

# based on v2, remove mfa
class PcfTdnnV5Module(PcfTdnnV2Module):
    def forward(self, x: Tensor):
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links[0](identity))
        x = self.blocks[1](x + self.links[1](identity))
        x = self.blocks[2](x + self.links[2](identity))
        x = self.blocks[3](x + self.links[3](identity))

        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2).squeeze(1)
        return x
    
# origin without mfa
class PcfTdnnV6Module(PcfTdnnModule):
    def forward(self, x: Tensor) -> Tensor:
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links[0](identity))
        x = self.blocks[1](x + self.links[1](identity))
        x = self.blocks[2](x + self.links[2](identity))
        x = self.blocks[3](x + self.links[3](identity))

        # Multi-layer feature aggregation
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2).squeeze(1)
        return x

# v7
class PcfTdnnV7Module(nn.Module):
    def __init__(
        self,
        cfg: PcfTdnnModuleConfig
    ) -> None:
        super().__init__()
        self.cfg = cfg
        assert len(cfg.pcf_channels) == len(cfg.pcf_kernel_sizes)
        assert len(cfg.pcf_channels) == len(cfg.pcf_dilations)
        self.channels = cfg.pcf_channels
        self.act = ACT2FN[cfg.pcf_activation]
        self.links: Union[nn.Module, nn.ModuleList] = self._get_links(cfg)
        self.blocks: nn.ModuleList = self._get_blocks(cfg)

        pooling_dim = 1536 if cfg.pcf_fix_mfa else cfg.pcf_channels[-1]
        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            cfg.pcf_channels[-1],
            pooling_dim,
            cfg.pcf_kernel_sizes[-1],
            cfg.pcf_dilations[-1],
            self.act,
            groups=cfg.pcf_groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            pooling_dim,
            attention_channels=cfg.pcf_attention_channels,
            global_context=cfg.pcf_global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=pooling_dim * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=pooling_dim * 2,
            out_channels=cfg.pcf_embedding_dim,
            kernel_size=1,
        )

        self.forward = self._get_forward(cfg)

    def _get_links(self, cfg: PcfTdnnModuleConfig):
        assert cfg.pcf_link_type in [1, 2, 3], \
            f'invalid link version: {cfg.pcf_link_type}'
        assert cfg.pcf_link in ['TDNNBlock', 'RepeatBlock', 'NecttBlock'], \
            f'invalid link block: {cfg.pcf_link}'
        
        if cfg.pcf_link_type in [1, 2]:
            if cfg.pcf_link == 'TDNNBlock':
                return TDNNBlock(
                    cfg.pcf_feature_dim,
                    cfg.pcf_channels[0],
                    cfg.pcf_kernel_sizes[0],
                    cfg.pcf_dilations[0],
                    self.act,
                    cfg.pcf_groups[0]
                )
            elif cfg.pcf_link == 'RepeatBlock':
                return RepeatBlock(
                    cfg.pcf_feature_dim,
                    cfg.pcf_channels[0],
                    1
                )
            elif cfg.pcf_link == 'NecttBlock':
                return NecttBlock(
                    cfg.pcf_feature_dim,
                    cfg.pcf_channels[0],
                    cfg.pcf_kernel_sizes[0],
                    cfg.pcf_dilations[0],
                    self.act
                )
        elif cfg.pcf_link_type == 3:
            links = nn.ModuleList()
            for i in range(1, len(cfg.pcf_channels) - 1):
                if cfg.pcf_link == 'TDNNBlock':
                    links.append(TDNNBlock(
                        cfg.pcf_feature_dim,
                        cfg.pcf_channels[0],
                        cfg.pcf_kernel_sizes[0],
                        cfg.pcf_dilations[0],
                        self.act,
                        cfg.pcf_groups[i])
                    )
                elif cfg.pcf_link == 'RepeatBlock':
                    links.append(RepeatBlock(
                        cfg.pcf_feature_dim,
                        cfg.pcf_channels[0],
                        1)
                    )
                elif cfg.pcf_link == 'NecttBlock':
                    links.append(NecttBlock(
                        cfg.pcf_feature_dim,
                        cfg.pcf_channels[0],
                        cfg.pcf_kernel_sizes[0],
                        cfg.pcf_dilations[0],
                        self.act)
                    )
            return links
        
    def _get_blocks(self, cfg: PcfTdnnModuleConfig):
        if type(cfg.pcf_block) == str:
            blocks = nn.ModuleList()
            for i in range(1, len(cfg.pcf_channels) - 1):
                t = [block_map[cfg.pcf_block](
                        cfg.pcf_channels[i - 1], cfg.pcf_channels[i],
                        res2net_scale=cfg.pcf_res2net_scale,
                        se_channels=cfg.pcf_se_channels,
                        kernel_size=cfg.pcf_kernel_sizes[i],
                        dilation=cfg.pcf_dilations[i],
                        activation=self.act,
                        groups=cfg.pcf_groups[i],
                        **cfg.pcf_block_kwargs
                    ) for _ in range(cfg.pcf_layer_num[i-1])]
                tblocks = nn.Sequential(*t)
                blocks.append(tblocks)
            return blocks
        elif type(cfg.pcf_block) == List:
            assert len(cfg.pcf_block) % 2 == 0 \
                and all([type(i) == str for i in cfg.pcf_block[0::2]]) \
                and all([type(i) == int for i in cfg.pcf_block[1::2]]), \
                f'expected block list format: [blocka, num, blockb, num], but got {cfg.pcf_block}'
            blocks = nn.ModuleList()
            start = 1
            for i in range(len(cfg.pcf_block) // 2):
                block, num = cfg.pcf_block[2*i:2*(i+1)]
                block = block_map[block]
                for _ in range(num):
                    t = [
                        block(
                            cfg.pcf_channels[start - 1], cfg.pcf_channels[start],
                            res2net_scale=cfg.pcf_res2net_scale,
                            se_channels=cfg.pcf_se_channels,
                            kernel_size=cfg.pcf_kernel_sizes[start],
                            dilation=cfg.pcf_dilations[start],
                            activation=self.act,
                            groups=cfg.pcf_groups[start],
                            **cfg.pcf_block_kwargs
                        ) for _ in range(cfg.pcf_layer_num[start - 1])
                    ]
                    start += 1
                    blocks.append(nn.Sequential(*t))
            return blocks

    def _get_forward(self, cfg: PcfTdnnModuleConfig):
        assert cfg.pcf_link_type in [1, 2, 3]
        fb = self._forward_link_1 if cfg.pcf_link_type == 1 \
            else self._forward_link_2 if cfg.pcf_link_type == 2 \
            else self._forward_link_3
        assert cfg.pcf_pooling_type in [1, 2, 3, 4]
        if cfg.pcf_pooling_type == 3:
            self.layer_weight = nn.Parameter(torch.zeros(4))
        fp = self._forward_pooling_1 if cfg.pcf_pooling_type == 1 \
            else self._forward_pooling_2 if cfg.pcf_pooling_type == 2 \
            else self._forward_pooling_3 if cfg.pcf_pooling_type == 3 \
            else self._forward_pooling_4
        assert cfg.pcf_linear_type in [1, ]
        fl = self._forward_linear_1
        print(f'pcftdnn v7 forward config: {cfg.pcf_link_type} {cfg.pcf_pooling_type} {cfg.pcf_linear_type}')
        return lambda x: fl(fp(*fb(x)))

    """
    forward version:
        1. link: 
            1. no link with 1 tdnn
            2. 4 link with 1 tdnn
            3. 4 link with 4 tdnn
        2. mfa:
            1. mfa 4 layers
            2. no mfa
    """
    def _forward_link_1(self, x: Tensor):
        link = self.links(x.transpose(1, 2))
        x = self.blocks[0](link)
        x1 = self.blocks[1](x)
        x2 = self.blocks[2](x1)
        x3 = self.blocks[3](x2)
        return x, x1, x2, x3
    
    def _forward_link_2(self, x: Tensor):
        link = self.links(x.transpose(1, 2))
        x = self.blocks[0](link)
        x1 = self.blocks[1](x + link)
        x2 = self.blocks[2](x1 + link)
        x3 = self.blocks[3](x2 + link)
        return x, x1, x2, x3
    
    def _forward_link_3(self, x: Tensor):
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links[0](identity))
        x1 = self.blocks[1](x + self.links[1](identity))
        x2 = self.blocks[2](x1 + self.links[2](identity))
        x3 = self.blocks[3](x2 + self.links[3](identity))
        return x, x1, x2, x3

    def _forward_pooling_1(self, x, x1, x2, x3):
        return self.mfa(torch.cat([x, x1, x2, x3], dim=1))
    
    def _forward_pooling_2(self, x, x1, x2, x3):
        return self.mfa(x3)
    
    def _forward_pooling_3(self, x, x1, x2, x3):
        norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
        x = torch.stack([x, x1, x2, x3], dim=0)
        x = (norm_weights * x).sum(dim=0)
        return self.mfa(x)

    def _forward_pooling_4(self, x, x1, x2, x3):
        return self.mfa(torch.cat([x1, x2, x3], dim=1))
    
    def _forward_linear_1(self, x: Tensor):
        x = self.asp(x)
        x = self.asp_bn(x)
        # Final linear transformation
        x = self.fc(x).transpose(1, 2).squeeze(1)
        return x


# origin without mfa and link
class PcfTdnnV8Module(PcfTdnnModule):
    def __init__(self, cfg: PcfTdnnModuleConfig):
        super().__init__(cfg)
        self.links = TDNNBlock(
            cfg.pcf_feature_dim,
            cfg.pcf_channels[0],
            cfg.pcf_kernel_sizes[0],
            cfg.pcf_dilations[0],
            self.act,
            cfg.pcf_groups[0]
        )
    def forward(self, x: Tensor) -> Tensor:
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links(identity))
        x = self.blocks[1](x)
        x = self.blocks[2](x)
        x = self.blocks[3](x)

        # Multi-layer feature aggregation
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2).squeeze(1)
        return x