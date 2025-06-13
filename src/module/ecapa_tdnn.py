import math
from typing import Tuple
from dataclasses import dataclass
import numpy as np

import torch
import torch.nn as nn
import torchaudio
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange
from src.module.layer import ACT2FN, PreEmphasis
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN, TDNNBlock, SERes2NetBlock, AttentiveStatisticsPooling, BatchNorm1d, Conv1d


@dataclass
class EcapaTdnnModuleConfig:
    ecapa_version: float = 1
    ecapa_feature_dim: int = 80
    ecapa_embedding_dim: int = 192
    ecapa_activation: str = 'gelu'
    ecapa_channels: Tuple[int] = (512, 512, 512, 512, 1536)
    ecapa_kernel_sizes: Tuple[int] = (5, 3, 3, 3, 1)
    ecapa_dilations: Tuple[int] = (1, 2, 3, 4, 1)
    ecapa_groups: Tuple[int] = (1, 1, 1, 1, 1)
    ecapa_attention_channels: int = 128
    ecapa_res2net_scale: int = 8
    ecapa_se_channels: int = 128
    ecapa_global_context: bool = True
    ecapa_fix_mfa: bool = False

class Res2NetBlockB(torch.nn.Module):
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
                y_i = self.blocks1[i-1](x_i) + self.blocks2[i-1](x_i)
            else:
                y_i = self.blocks1[i-1](x_i + y_i) + self.blocks2[i-1](x_i + y_i)
            y.append(y_i)
        y = torch.cat(y, dim=1)
        return y

class SeRes2NetBlockB(SERes2NetBlock):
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
        self.res2net_block = Res2NetBlockB(
            out_channels, out_channels, res2net_scale, kernel_size, dilation
        )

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

class ECAPA_TDNNB(ECAPA_TDNN):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 1536],
        kernel_sizes=[5, 3, 3, 3, 1],
        dilations=[1, 2, 3, 4, 1],
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=[1, 1, 1, 1, 1],
    ):
        super().__init__(
            input_size=input_size,
            lin_neurons=lin_neurons,
            activation=activation,
            channels=channels,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            groups=groups,
            attention_channels=attention_channels,
            res2net_scale=res2net_scale,
            se_channels=se_channels,
            global_context=global_context

        )
        self.blocks = nn.ModuleList()

        # The initial TDNN layer
        self.blocks.append(
            TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[0],
            )
        )

        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            self.blocks.append(
                SeRes2NetBlockB(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )

class ECAPA_TDNNC(ECAPA_TDNNB):
    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        """
        # Minimize transpose for efficiency
        x = x.transpose(1, 2)

        xl = []
        for layer in self.blocks:
            try:
                x = layer(x, lengths=lengths)
            except TypeError:
                x = layer(x)
            xl.append(x)

        # Multi-layer feature aggregation
        x = torch.cat(xl[4::2], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x

class ECAPA_TDNND(ECAPA_TDNNC):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 512, 512, 512, 512, 512, 2048],
        kernel_sizes=[1, 3, 3, 3, 3, 3, 3, 3, 3, 1],
        dilations=[1, 1, 1, 1, 1, 2, 2, 3 ,3, 1],
        attention_channels=256,
        res2net_scale=8,
        se_channels=256,
        global_context=True,
        groups=[8, 8, 8, 4, 4, 2, 2, 1, 1, 1],
    ):
        super().__init__(
            input_size=input_size,
            lin_neurons=lin_neurons,
            activation=activation,
            channels=channels,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            groups=groups,
            attention_channels=attention_channels,
            res2net_scale=res2net_scale,
            se_channels=se_channels,
            global_context=global_context

        )

        self.pre = TDNNBlock(
            input_size,
            channels[0],
            kernel_sizes[0],
            dilations[0],
            activation,
            groups[0],
        )
        self.pre1 = TDNNBlock(
            input_size,
            channels[0],
            kernel_sizes[0],
            dilations[0],
            activation,
            math.ceil(groups[0] / 2),
        )
        self.pre2 = TDNNBlock(
            input_size,
            channels[0],
            kernel_sizes[0],
            dilations[0],
            activation,
            math.ceil(groups[0] / 4),
        )
        self.pre3 = TDNNBlock(
            input_size,
            channels[0],
            kernel_sizes[0],
            dilations[0],
            activation,
            math.ceil(groups[0] / 8),
        )
        
        
        blocks = []
        for i in range(1, 3):
            blocks.append(
                SeRes2NetBlockB(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
        self.blocks = nn.Sequential(*blocks)

        blocks1 = []
        for i in range(3, 5):
            blocks1.append(
                SeRes2NetBlockB(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
        self.blocks1 = nn.Sequential(*blocks1)

        blocks2 = []
        for i in range(5, 7):
            blocks2.append(
                SeRes2NetBlockB(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
        self.blocks2 = nn.Sequential(*blocks2)

        blocks3 = []
        for i in range(7, 9):
            blocks3.append(
                SeRes2NetBlockB(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
        self.blocks3 = nn.Sequential(*blocks3)
            

    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        """
        # Minimize transpose for efficiency
        identity = x.transpose(1, 2)
        x = self.pre(identity)
        x = self.blocks(x)
        x1 = self.pre1(identity)
        x1 = self.blocks1(x+x1)    
        x2 = self.pre2(identity)
        x2 = self.blocks2(x1+x2)
        x3 = self.pre3(identity)
        x3 = self.blocks3(x2+x3)

        # Multi-layer feature aggregation
        x = torch.cat([x, x1, x2, x3], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x

class ECAPA_TDNND_A1(ECAPA_TDNND):
    # remove brance in res2block
    # use SeRes2NetBlock instead of SeRes2NetBlockB
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 512, 512, 512, 512, 512, 2048],
        kernel_sizes=[1, 3, 3, 3, 3, 3, 3, 3, 3, 1],
        dilations=[1, 1, 1, 1, 1, 2, 2, 3 ,3, 1],
        attention_channels=256,
        res2net_scale=8,
        se_channels=256,
        global_context=True,
        groups=[8, 8, 8, 4, 4, 2, 2, 1, 1, 1],
    ):
        super().__init__(
            input_size=input_size,
            lin_neurons=lin_neurons,
            activation=activation,
            channels=channels,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            groups=groups,
            attention_channels=attention_channels,
            res2net_scale=res2net_scale,
            se_channels=se_channels,
            global_context=global_context

        )
        
        blocks = []
        for i in range(1, 3):
            blocks.append(
                SERes2NetBlock(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
        self.blocks = nn.Sequential(*blocks)

        blocks1 = []
        for i in range(3, 5):
            blocks1.append(
                SERes2NetBlock(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
        self.blocks1 = nn.Sequential(*blocks1)

        blocks2 = []
        for i in range(5, 7):
            blocks2.append(
                SERes2NetBlock(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
        self.blocks2 = nn.Sequential(*blocks2)

        blocks3 = []
        for i in range(7, 9):
            blocks3.append(
                SERes2NetBlock(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
        self.blocks3 = nn.Sequential(*blocks3)

class ECAPA_TDNND_A2(ECAPA_TDNND):
    # remove identity link
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 512, 512, 512, 512, 512, 2048],
        kernel_sizes=[1, 3, 3, 3, 3, 3, 3, 3, 3, 1],
        dilations=[1, 1, 1, 1, 1, 2, 2, 3 ,3, 1],
        attention_channels=256,
        res2net_scale=8,
        se_channels=256,
        global_context=True,
        groups=[8, 8, 8, 4, 4, 2, 2, 1, 1, 1],
    ):
        super().__init__(
            input_size=input_size,
            lin_neurons=lin_neurons,
            activation=activation,
            channels=channels,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            groups=groups,
            attention_channels=attention_channels,
            res2net_scale=res2net_scale,
            se_channels=se_channels,
            global_context=global_context

        )

        self.pre = TDNNBlock(
            input_size,
            channels[0],
            kernel_sizes[0],
            dilations[0],
            activation,
            groups[0],
        )
        
        self.pre1 = None
        self.pre2 = None
        self.pre3 = None

    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        """
        # Minimize transpose for efficiency
        identity = x.transpose(1, 2)
        x = self.pre(identity)
        x = self.blocks(x)
        x1 = self.blocks1(x)    
        x2 = self.blocks2(x1)
        x3 = self.blocks3(x2)

        # Multi-layer feature aggregation
        x = torch.cat([x, x1, x2, x3], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x

class ECAPA_TDNND_A3(ECAPA_TDNND):
    # group 1
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 512, 512, 512, 512, 512, 2048],
        kernel_sizes=[1, 3, 3, 3, 3, 3, 3, 3, 3, 1],
        dilations=[1, 1, 1, 1, 1, 2, 2, 3 ,3, 1],
        attention_channels=256,
        res2net_scale=8,
        se_channels=256,
        global_context=True,
        groups=[8, 8, 8, 4, 4, 2, 2, 1, 1, 1],
    ):
        
        super().__init__(
            input_size=input_size,
            lin_neurons=lin_neurons,
            activation=activation,
            channels=channels,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            groups=groups,
            attention_channels=attention_channels,
            res2net_scale=res2net_scale,
            se_channels=se_channels,
            global_context=global_context

        )

        self.pre = TDNNBlock(
            input_size,
            channels[0],
            kernel_sizes[0],
            dilations[0],
            activation,
            groups[0],
        )
        self.pre1 = TDNNBlock(
            input_size,
            channels[0],
            kernel_sizes[0],
            dilations[0],
            activation,
            math.ceil(groups[0] / 2),
        )
        self.pre2 = TDNNBlock(
            input_size,
            channels[0],
            kernel_sizes[0],
            dilations[0],
            activation,
            math.ceil(groups[0] / 4),
        )
        self.pre3 = TDNNBlock(
            input_size,
            channels[0],
            kernel_sizes[0],
            dilations[0],
            activation,
            math.ceil(groups[0] / 8),
        )

class ECAPA_TDNND_A4(ECAPA_TDNND):
    # group 1
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 512, 512, 512, 512, 512, 2048],
        kernel_sizes=[1, 3, 3, 3, 3, 3, 3, 3, 3, 1],
        dilations=[1, 1, 1, 1, 1, 2, 2, 3 ,3, 1],
        attention_channels=256,
        res2net_scale=8,
        se_channels=256,
        global_context=True,
        groups=[8, 8, 8, 4, 4, 2, 2, 1, 1, 1],
    ):
        
        super().__init__(
            input_size=input_size,
            lin_neurons=lin_neurons,
            activation=activation,
            channels=channels,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            groups=groups,
            attention_channels=attention_channels,
            res2net_scale=res2net_scale,
            se_channels=se_channels,
            global_context=global_context

        )

        self.pre = TDNNBlock(
            input_size,
            channels[0],
            kernel_sizes[0],
            dilations[0],
            activation,
            groups[0],
        )
        self.pre1 = TDNNBlock(
            input_size,
            channels[0],
            kernel_sizes[0],
            dilations[0],
            activation,
            math.ceil(groups[0] / 2),
        )
        self.pre2 = TDNNBlock(
            input_size,
            channels[0],
            kernel_sizes[0],
            dilations[0],
            activation,
            math.ceil(groups[0] / 4),
        )
        self.pre3 = TDNNBlock(
            input_size,
            channels[0],
            kernel_sizes[0],
            dilations[0],
            activation,
            math.ceil(groups[0] / 8),
        )

        
        blocks = []
        for i in range(1, 3):
            blocks.append(
                SERes2NetBlock(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
        self.blocks = nn.Sequential(*blocks)

        blocks1 = []
        for i in range(3, 5):
            blocks1.append(
                SERes2NetBlock(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
        self.blocks1 = nn.Sequential(*blocks1)

        blocks2 = []
        for i in range(5, 7):
            blocks2.append(
                SERes2NetBlock(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
        self.blocks2 = nn.Sequential(*blocks2)

        blocks3 = []
        for i in range(7, 9):
            blocks3.append(
                SERes2NetBlock(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
        self.blocks3 = nn.Sequential(*blocks3)

# add branch
class ECAPA_TDNNE(ECAPA_TDNN):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 1536],
        kernel_sizes=[5, 3, 3, 3, 1],
        dilations=[1, 2, 3, 4, 1],
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=[1, 1, 1, 1, 1],
    ):
        super().__init__(
            input_size=input_size,
            lin_neurons=lin_neurons,
            activation=activation,
            channels=channels,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            groups=groups,
            attention_channels=attention_channels,
            res2net_scale=res2net_scale,
            se_channels=se_channels,
            global_context=global_context)
        assert len(channels) == len(kernel_sizes)
        assert len(channels) == len(dilations)
        self.channels = channels
        self.blocks = nn.ModuleList()

        # The initial TDNN layer
        self.blocks.append(
            TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[0],
            )
        )

        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            self.blocks.append(
                SeRes2NetBlockB(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )

        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            channels[-1],
            channels[-1],
            kernel_sizes[-1],
            dilations[-1],
            activation,
            groups=groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            channels[-1],
            attention_channels=attention_channels,
            global_context=global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=channels[-1] * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=channels[-1] * 2,
            out_channels=lin_neurons,
            kernel_size=1,
        )

# add branch v2
class ECAPA_TDNNE_V1(ECAPA_TDNN):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 1536],
        kernel_sizes=[5, 3, 3, 3, 1],
        dilations=[1, 2, 3, 4, 1],
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=[1, 1, 1, 1, 1],
    ):
        super().__init__(
            input_size=input_size,
            lin_neurons=lin_neurons,
            activation=activation,
            channels=channels,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            groups=groups,
            attention_channels=attention_channels,
            res2net_scale=res2net_scale,
            se_channels=se_channels,
            global_context=global_context)
        assert len(channels) == len(kernel_sizes)
        assert len(channels) == len(dilations)
        self.channels = channels
        self.blocks = nn.ModuleList()

        # The initial TDNN layer
        self.blocks.append(
            TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[0],
            )
        )

        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            self.blocks.append(
                SeRes2NetBlockC(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )

        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            channels[-1],
            channels[-1],
            kernel_sizes[-1],
            dilations[-1],
            activation,
            groups=groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            channels[-1],
            attention_channels=attention_channels,
            global_context=global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=channels[-1] * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=channels[-1] * 2,
            out_channels=lin_neurons,
            kernel_size=1,
        )

# add layer
class ECAPA_TDNNF(nn.Module):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 512, 2048],
        kernel_sizes=[5, 3, 3, 3, 3, 1],
        dilations=[1, 1, 2, 3, 4, 1],
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=[1, 1, 1, 1, 1, 1],
    ):
        super().__init__()
        super().__init__()
        assert len(channels) == len(kernel_sizes)
        assert len(channels) == len(dilations)
        self.channels = channels
        self.blocks = nn.ModuleList()

        # The initial TDNN layer
        self.blocks.append(
            TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[0],
            )
        )

        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            tblocks = nn.Sequential(
                SERes2NetBlock(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                ),
                SERes2NetBlock(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
            self.blocks.append(tblocks)

        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            channels[-1],
            channels[-1],
            kernel_sizes[-1],
            dilations[-1],
            activation,
            groups=groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            channels[-1],
            attention_channels=attention_channels,
            global_context=global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=channels[-1] * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=channels[-1] * 2,
            out_channels=lin_neurons,
            kernel_size=1,
        )
    
    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        """
        # Minimize transpose for efficiency
        x = x.transpose(1, 2)

        xl = []
        for layer in self.blocks:
            try:
                x = layer(x, lengths=lengths)
            except TypeError:
                x = layer(x)
            xl.append(x)

        # Multi-layer feature aggregation
        x = torch.cat(xl[1:], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x
# add layer x3
class ECAPA_TDNNF_V1(nn.Module):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 512, 2048],
        kernel_sizes=[5, 3, 3, 3, 3, 1],
        dilations=[1, 1, 2, 3, 4, 1],
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=[1, 1, 1, 1, 1, 1],
    ):
        super().__init__()
        super().__init__()
        assert len(channels) == len(kernel_sizes)
        assert len(channels) == len(dilations)
        self.channels = channels
        self.blocks = nn.ModuleList()

        # The initial TDNN layer
        self.blocks.append(
            TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[0],
            )
        )

        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            tblocks = nn.Sequential(
                SERes2NetBlock(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                ),
                SERes2NetBlock(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                ),
                SERes2NetBlock(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
            self.blocks.append(tblocks)

        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            channels[-1],
            channels[-1],
            kernel_sizes[-1],
            dilations[-1],
            activation,
            groups=groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            channels[-1],
            attention_channels=attention_channels,
            global_context=global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=channels[-1] * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=channels[-1] * 2,
            out_channels=lin_neurons,
            kernel_size=1,
        )
    
    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        """
        # Minimize transpose for efficiency
        x = x.transpose(1, 2)

        xl = []
        for layer in self.blocks:
            try:
                x = layer(x, lengths=lengths)
            except TypeError:
                x = layer(x)
            xl.append(x)

        # Multi-layer feature aggregation
        x = torch.cat(xl[1:], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x

# add layer branch
class ECAPA_TDNNG(nn.Module):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 512, 2048],
        kernel_sizes=[5, 3, 3, 3, 3, 1],
        dilations=[1, 1, 2, 3, 4, 1],
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=[1, 1, 1, 1, 1, 1],
    ):
        super().__init__()
        super().__init__()
        assert len(channels) == len(kernel_sizes)
        assert len(channels) == len(dilations)
        self.channels = channels
        self.blocks = nn.ModuleList()

        # The initial TDNN layer
        self.blocks.append(
            TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[0],
            )
        )

        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            tblocks = nn.Sequential(
                SeRes2NetBlockB(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                ),
                SeRes2NetBlockB(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
            self.blocks.append(tblocks)

        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            channels[-1],
            channels[-1],
            kernel_sizes[-1],
            dilations[-1],
            activation,
            groups=groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            channels[-1],
            attention_channels=attention_channels,
            global_context=global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=channels[-1] * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=channels[-1] * 2,
            out_channels=lin_neurons,
            kernel_size=1,
        )
    
    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        """
        # Minimize transpose for efficiency
        x = x.transpose(1, 2)

        xl = []
        for layer in self.blocks:
            try:
                x = layer(x, lengths=lengths)
            except TypeError:
                x = layer(x)
            xl.append(x)

        # Multi-layer feature aggregation
        x = torch.cat(xl[1:], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x  

class ECAPA_TDNNG_V1(nn.Module):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 512, 2048],
        kernel_sizes=[5, 3, 3, 3, 3, 1],
        dilations=[1, 1, 2, 3, 4, 1],
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=[1, 1, 1, 1, 1, 1],
    ):
        super().__init__()
        super().__init__()
        assert len(channels) == len(kernel_sizes)
        assert len(channels) == len(dilations)
        self.channels = channels
        self.blocks = nn.ModuleList()

        # The initial TDNN layer
        self.blocks.append(
            TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[0],
            )
        )

        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            tblocks = nn.Sequential(
                SeRes2NetBlockC(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                ),
                SeRes2NetBlockC(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
            self.blocks.append(tblocks)

        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            channels[-1],
            channels[-1],
            kernel_sizes[-1],
            dilations[-1],
            activation,
            groups=groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            channels[-1],
            attention_channels=attention_channels,
            global_context=global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=channels[-1] * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=channels[-1] * 2,
            out_channels=lin_neurons,
            kernel_size=1,
        )
    
    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        """
        # Minimize transpose for efficiency
        x = x.transpose(1, 2)

        xl = []
        for layer in self.blocks:
            try:
                x = layer(x, lengths=lengths)
            except TypeError:
                x = layer(x)
            xl.append(x)

        # Multi-layer feature aggregation
        x = torch.cat(xl[1:], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x  

# add link
class ECAPA_TDNNH(nn.Module):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 2048],
        kernel_sizes=[5, 3, 3, 3, 1],
        dilations=[1, 2, 3, 4, 1],
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=[1, 1, 1, 1, 1],
    ):
        super().__init__()
        super().__init__()
        assert len(channels) == len(kernel_sizes)
        assert len(channels) == len(dilations)
        self.channels = channels
        self.links = nn.ModuleList()
        self.blocks = nn.ModuleList()

        for i in range(1, len(channels) - 1):
            self.links.append(TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[i])
            )

        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            self.blocks.append(SERes2NetBlock(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                ))

        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            channels[-1],
            channels[-1],
            kernel_sizes[-1],
            dilations[-1],
            activation,
            groups=groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            channels[-1],
            attention_channels=attention_channels,
            global_context=global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=channels[-1] * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=channels[-1] * 2,
            out_channels=lin_neurons,
            kernel_size=1,
        )
    
    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        """
        # Minimize transpose for efficiency
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links[0](identity))
        x1 = self.blocks[1](x + self.links[1](identity))
        x2 = self.blocks[2](x1 + self.links[2](identity))

        # Multi-layer feature aggregation
        x = torch.cat([x, x1, x2], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x  

# add layer branch link
class ECAPA_TDNNI(nn.Module):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 512, 2048],
        kernel_sizes=[5, 3, 3, 3, 3, 1],
        dilations=[1, 1, 2, 3, 4, 1],
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=[1, 1, 1, 1, 1, 1],
    ):
        super().__init__()
        super().__init__()
        assert len(channels) == len(kernel_sizes)
        assert len(channels) == len(dilations)
        self.channels = channels
        self.links = nn.ModuleList()
        self.blocks = nn.ModuleList()

        for i in range(1, len(channels) - 1):
            self.links.append(TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[i])
            )

        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            tblocks = nn.Sequential(
                SeRes2NetBlockB(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                ),
                SeRes2NetBlockB(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
            self.blocks.append(tblocks)

        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            channels[-1],
            channels[-1],
            kernel_sizes[-1],
            dilations[-1],
            activation,
            groups=groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            channels[-1],
            attention_channels=attention_channels,
            global_context=global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=channels[-1] * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=channels[-1] * 2,
            out_channels=lin_neurons,
            kernel_size=1,
        )
    
    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        """
        # Minimize transpose for efficiency
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links[0](identity))
        x1 = self.blocks[1](x + self.links[1](identity))
        x2 = self.blocks[2](x1 + self.links[2](identity))
        x3 = self.blocks[3](x2 + self.links[3](identity))

        # Multi-layer feature aggregation
        x = torch.cat([x, x1, x2, x3], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x  

class ECAPA_TDNNI_V1(nn.Module):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 512, 2048],
        kernel_sizes=[5, 3, 3, 3, 3, 1],
        dilations=[1, 1, 2, 3, 4, 1],
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=[1, 1, 1, 1, 1, 1],
    ):
        super().__init__()
        super().__init__()
        assert len(channels) == len(kernel_sizes)
        assert len(channels) == len(dilations)
        self.channels = channels
        self.links = nn.ModuleList()
        self.blocks = nn.ModuleList()

        for i in range(1, len(channels) - 1):
            self.links.append(TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[i])
            )

        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            tblocks = nn.Sequential(
                SeRes2NetBlockC(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                ),
                SeRes2NetBlockC(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
            self.blocks.append(tblocks)

        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            channels[-1],
            channels[-1],
            kernel_sizes[-1],
            dilations[-1],
            activation,
            groups=groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            channels[-1],
            attention_channels=attention_channels,
            global_context=global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=channels[-1] * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=channels[-1] * 2,
            out_channels=lin_neurons,
            kernel_size=1,
        )
    
    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        """
        # Minimize transpose for efficiency
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links[0](identity))
        x1 = self.blocks[1](x + self.links[1](identity))
        x2 = self.blocks[2](x1 + self.links[2](identity))
        x3 = self.blocks[3](x2 + self.links[3](identity))

        # Multi-layer feature aggregation
        x = torch.cat([x, x1, x2, x3], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x  

# add layer link
class ECAPA_TDNNJ(nn.Module):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 512, 2048],
        kernel_sizes=[5, 3, 3, 3, 3, 1],
        dilations=[1, 1, 2, 3, 4, 1],
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=[1, 1, 1, 1, 1, 1],
    ):
        super().__init__()
        super().__init__()
        assert len(channels) == len(kernel_sizes)
        assert len(channels) == len(dilations)
        self.channels = channels
        self.links = nn.ModuleList()
        self.blocks = nn.ModuleList()

        for i in range(1, len(channels) - 1):
            self.links.append(TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[i])
            )

        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            tblocks = nn.Sequential(
                SERes2NetBlock(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                ),
                SERes2NetBlock(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                )
            )
            self.blocks.append(tblocks)

        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            channels[-1],
            channels[-1],
            kernel_sizes[-1],
            dilations[-1],
            activation,
            groups=groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            channels[-1],
            attention_channels=attention_channels,
            global_context=global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=channels[-1] * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=channels[-1] * 2,
            out_channels=lin_neurons,
            kernel_size=1,
        )
    
    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        """
        # Minimize transpose for efficiency
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links[0](identity))
        x1 = self.blocks[1](x + self.links[1](identity))
        x2 = self.blocks[2](x1 + self.links[2](identity))
        x3 = self.blocks[3](x2 + self.links[3](identity))

        # Multi-layer feature aggregation
        x = torch.cat([x, x1, x2, x3], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x  

# add link branch
class ECAPA_TDNNK(nn.Module):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 2048],
        kernel_sizes=[5, 3, 3, 3, 1],
        dilations=[1, 2, 3, 4, 1],
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=[1, 1, 1, 1, 1],
    ):
        super().__init__()
        super().__init__()
        assert len(channels) == len(kernel_sizes)
        assert len(channels) == len(dilations)
        self.channels = channels
        self.links = nn.ModuleList()
        self.blocks = nn.ModuleList()

        for i in range(1, len(channels) - 1):
            self.links.append(TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[i])
            )

        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            self.blocks.append(SeRes2NetBlockB(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                ))

        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            channels[-1],
            channels[-1],
            kernel_sizes[-1],
            dilations[-1],
            activation,
            groups=groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            channels[-1],
            attention_channels=attention_channels,
            global_context=global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=channels[-1] * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=channels[-1] * 2,
            out_channels=lin_neurons,
            kernel_size=1,
        )
    
    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        """
        # Minimize transpose for efficiency
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links[0](identity))
        x1 = self.blocks[1](x + self.links[1](identity))
        x2 = self.blocks[2](x1 + self.links[2](identity))

        # Multi-layer feature aggregation
        x = torch.cat([x, x1, x2], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x  

class ECAPA_TDNNK_V1(nn.Module):
    def __init__(
        self,
        input_size,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=[512, 512, 512, 512, 2048],
        kernel_sizes=[5, 3, 3, 3, 1],
        dilations=[1, 2, 3, 4, 1],
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=[1, 1, 1, 1, 1],
    ):
        super().__init__()
        super().__init__()
        assert len(channels) == len(kernel_sizes)
        assert len(channels) == len(dilations)
        self.channels = channels
        self.links = nn.ModuleList()
        self.blocks = nn.ModuleList()

        for i in range(1, len(channels) - 1):
            self.links.append(TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[i])
            )

        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            self.blocks.append(SeRes2NetBlockC(
                    channels[i - 1], channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                ))

        # Multi-layer feature aggregation
        self.mfa = TDNNBlock(
            channels[-1],
            channels[-1],
            kernel_sizes[-1],
            dilations[-1],
            activation,
            groups=groups[-1],
        )

        # Attentive Statistical Pooling
        self.asp = AttentiveStatisticsPooling(
            channels[-1],
            attention_channels=attention_channels,
            global_context=global_context,
        )
        self.asp_bn = BatchNorm1d(input_size=channels[-1] * 2)

        # Final linear transformation
        self.fc = Conv1d(
            in_channels=channels[-1] * 2,
            out_channels=lin_neurons,
            kernel_size=1,
        )
    
    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        """
        # Minimize transpose for efficiency
        identity = x.transpose(1, 2)
        x = self.blocks[0](self.links[0](identity))
        x1 = self.blocks[1](x + self.links[1](identity))
        x2 = self.blocks[2](x1 + self.links[2](identity))

        # Multi-layer feature aggregation
        x = torch.cat([x, x1, x2], dim=1)
        x = self.mfa(x)

        # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        # Final linear transformation
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x  

class EcapaTdnnModule(nn.Module):
    def __init__(
        self,
        cfg: EcapaTdnnModuleConfig
    ):
        super().__init__()
        self.cfg = cfg
        ecapa_class = ECAPA_TDNN if cfg.ecapa_version == 1 \
            else ECAPA_TDNNB if cfg.ecapa_version == 2 \
            else ECAPA_TDNNC if cfg.ecapa_version == 3 \
            else ECAPA_TDNND if cfg.ecapa_version == 4 \
            else ECAPA_TDNND_A1 if cfg.ecapa_version == 4.1 \
            else ECAPA_TDNND_A2 if cfg.ecapa_version == 4.2 \
            else ECAPA_TDNND_A3 if cfg.ecapa_version == 4.3 \
            else ECAPA_TDNND_A4 if cfg.ecapa_version == 4.4 \
            else ECAPA_TDNNE if cfg.ecapa_version == 5 \
            else ECAPA_TDNNE_V1 if cfg.ecapa_version == 5.1 \
            else ECAPA_TDNNF if cfg.ecapa_version == 6 \
            else ECAPA_TDNNF_V1 if cfg.ecapa_version == 6.1 \
            else ECAPA_TDNNG if cfg.ecapa_version == 7 \
            else ECAPA_TDNNG_V1 if cfg.ecapa_version == 7.1 \
            else ECAPA_TDNNH if cfg.ecapa_version == 8 \
            else ECAPA_TDNNI if cfg.ecapa_version == 9 \
            else ECAPA_TDNNI_V1 if cfg.ecapa_version == 9.1 \
            else ECAPA_TDNNJ if cfg.ecapa_version == 10\
            else ECAPA_TDNNK if cfg.ecapa_version == 11 \
            else ECAPA_TDNNK_V1 if cfg.ecapa_version == 11.1 \
            else None
        assert ecapa_class
        self.backbone = ecapa_class(
            input_size=cfg.ecapa_feature_dim,
            lin_neurons=cfg.ecapa_embedding_dim,
            activation=ACT2FN[cfg.ecapa_activation],
            channels=cfg.ecapa_channels,
            kernel_sizes=cfg.ecapa_kernel_sizes,
            dilations=cfg.ecapa_dilations,
            groups=cfg.ecapa_groups,
            attention_channels=cfg.ecapa_attention_channels,
            res2net_scale=cfg.ecapa_res2net_scale,
            se_channels=cfg.ecapa_se_channels,
            global_context=cfg.ecapa_global_context
        )
        if cfg.ecapa_fix_mfa:
            self.backbone.mfa = TDNNBlock(
                cfg.ecapa_channels[-1],
                1536,
                cfg.ecapa_kernel_sizes[-1],
                cfg.ecapa_dilations[-1],
                ACT2FN[cfg.ecapa_activation],
                groups=cfg.ecapa_groups[-1],
            )
            self.backbone.asp = AttentiveStatisticsPooling(
                1536, 
                cfg.ecapa_attention_channels,
                cfg.ecapa_global_context
            )
            self.backbone.asp_bn = BatchNorm1d(input_size=3072)
            self.backbone.fc = Conv1d(
                in_channels=3072, 
                out_channels=cfg.ecapa_embedding_dim, 
                kernel_size=1
            )

    def forward(self, x: Tensor) -> Tensor:
        return self.backbone(x).squeeze(1)
    
    def forward_v1(self, x: Tensor):
        x = x.transpose(1, 2)

        xl = []
        for layer in self.backbone.blocks:
            try:
                x = layer(x)
            except TypeError:
                x = layer(x)
            xl.append(x)

        # Multi-layer feature aggregation
        x = torch.cat(xl[1:], dim=1)
        x = self.backbone.mfa(x)

        # Attentive Statistical Pooling
        x = self.backbone.asp(x)
        x = self.backbone.asp_bn(x)

        # Final linear transformation
        x = self.backbone.fc(x)

        x = x.transpose(1, 2).squeeze(1)
        return x, xl[1:]

    def forward_v2(self, x: Tensor):
        x = x.transpose(1, 2)

        xl = []
        for layer in self.backbone.blocks:
            try:
                x = layer(x)
            except TypeError:
                x = layer(x)
            xl.append(x)

        return xl

def compute_mask_indices(
    shape: Tuple[int, int],
    mask_prob: float,
    mask_length: int,
    mask_type: str = "static",
    mask_other: float = 0.0,
    min_masks: int = 0,
    no_overlap: bool = False,
    min_space: int = 0,
) -> np.ndarray:
    """
    Computes random mask spans for a given shape

    Args:
        shape: the the shape for which to compute masks.
            should be of size 2 where first element is batch size and 2nd is timesteps
        padding_mask: optional padding mask of the same size as shape, which will prevent masking padded elements
        mask_prob: probability for each token to be chosen as start of the span to be masked. this will be multiplied by
            number of timesteps divided by length of mask span to mask approximately this percentage of all elements.
            however due to overlaps, the actual number will be smaller (unless no_overlap is True)
        mask_type: how to compute mask lengths
            static = fixed size
            uniform = sample from uniform distribution [mask_other, mask_length*2]
            normal = sample from normal distribution with mean mask_length and stdev mask_other. mask is min 1 element
            poisson = sample from possion distribution with lambda = mask length
        min_masks: minimum number of masked spans
        no_overlap: if false, will switch to an alternative recursive algorithm that prevents spans from overlapping
        min_space: only used if no_overlap is True, this is how many elements to keep unmasked between spans
    """
    bsz, all_sz = shape
    mask = np.full((bsz, all_sz), False)

    all_num_mask = int(
        # add a random number for probabilistic rounding
        mask_prob * all_sz / float(mask_length)
        + np.random.rand()
    )

    all_num_mask = max(min_masks, all_num_mask)

    mask_idcs = []
    for i in range(bsz):
        sz = all_sz
        num_mask = all_num_mask

        if mask_type == "static":
            lengths = np.full(num_mask, mask_length)
        elif mask_type == "uniform":
            lengths = np.random.randint(mask_other, mask_length * 2 + 1, size=num_mask)
        elif mask_type == "normal":
            lengths = np.random.normal(mask_length, mask_other, size=num_mask)
            lengths = [max(1, int(round(x))) for x in lengths]
        elif mask_type == "poisson":
            lengths = np.random.poisson(mask_length, size=num_mask)
            lengths = [int(round(x)) for x in lengths]
        else:
            raise Exception("unknown mask selection " + mask_type)

        if sum(lengths) == 0:
            lengths[0] = min(mask_length, sz - 1)

        if no_overlap:
            mask_idc = []

            def arrange(s, e, length, keep_length):
                span_start = np.random.randint(s, e - length)
                mask_idc.extend(span_start + i for i in range(length))
                new_parts = []
                if span_start - s - min_space >= keep_length:
                    new_parts.append((s, span_start - min_space + 1))
                if e - span_start - keep_length - min_space > keep_length:
                    new_parts.append((span_start + length + min_space, e))
                return new_parts

            parts = [(0, sz)]
            min_length = min(lengths)
            for length in sorted(lengths, reverse=True):
                lens = np.fromiter(
                    (e - s if e - s >= length + min_space else 0 for s, e in parts),
                    np.int,
                )
                l_sum = np.sum(lens)
                if l_sum == 0:
                    break
                probs = lens / np.sum(lens)
                c = np.random.choice(len(parts), p=probs)
                s, e = parts.pop(c)
                parts.extend(arrange(s, e, length, min_length))
            mask_idc = np.asarray(mask_idc)
        else:
            min_len = min(lengths)
            if sz - min_len <= num_mask:
                min_len = sz - num_mask - 1

            mask_idc = np.random.choice(sz - min_len, num_mask, replace=False)

            mask_idc = np.asarray(
                [
                    mask_idc[j] + offset
                    for j in range(len(mask_idc))
                    for offset in range(lengths[j])
                ]
            )
        mask_idcs.append(np.unique(mask_idc[mask_idc < sz]))

    min_len = min([len(m) for m in mask_idcs])
    for i, mask_idc in enumerate(mask_idcs):
        if len(mask_idc) > min_len:
            mask_idc = np.random.choice(mask_idc, min_len, replace=False)
        mask[i, mask_idc] = True

    return mask

class Res2Conv1dReluBn(nn.Module):
    '''
    in_channels == out_channels == channels
    '''
    def __init__(self, channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=False, scale=4):
        super().__init__()
        assert channels % scale == 0, "{} % {} != 0".format(channels, scale)
        self.scale = scale
        self.width = channels // scale
        self.nums = scale if scale == 1 else scale - 1

        self.convs = []
        self.bns = []
        for i in range(self.nums):
            self.convs.append(nn.Conv1d(self.width, self.width, kernel_size, stride, padding, dilation, bias=bias))
            self.bns.append(nn.BatchNorm1d(self.width))
        self.convs = nn.ModuleList(self.convs)
        self.bns = nn.ModuleList(self.bns)

    def forward(self, x):
        out = []
        spx = torch.split(x, self.width, 1)
        for i in range(self.nums):
            if i == 0:
                sp = spx[i]
            else:
                sp = sp + spx[i]
            # Order: conv -> relu -> bn
            sp = self.convs[i](sp)
            sp = self.bns[i](F.relu(sp))
            out.append(sp)
        if self.scale != 1:
            out.append(spx[self.nums])
        out = torch.cat(out, dim=1)
        return out

class Conv1dReluBn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=False):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=bias)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        return self.bn(F.relu(self.conv(x)))

class SE_Connect(nn.Module):
    def __init__(self, channels, s=2):
        super().__init__()
        assert channels % s == 0, "{} % {} != 0".format(channels, s)
        self.linear1 = nn.Linear(channels, channels // s)
        self.linear2 = nn.Linear(channels // s, channels)

    def forward(self, x):
        out = x.mean(dim=2)
        out = F.relu(self.linear1(out))
        out = torch.sigmoid(self.linear2(out))
        out = x * out.unsqueeze(2)
        return out

def SE_Res2Block(channels, bottle_channels, kernel_size, stride, padding, dilation, scale):
    return nn.Sequential(
        Conv1dReluBn(channels, bottle_channels, kernel_size=1, stride=1, padding=0),
        Res2Conv1dReluBn(bottle_channels, kernel_size, stride, padding, dilation, scale=scale),
        Conv1dReluBn(bottle_channels, channels, kernel_size=1, stride=1, padding=0),
        SE_Connect(channels, s=8)
    )

class AttentiveStatsPool(nn.Module):
    def __init__(self, in_dim, bottleneck_dim):
        super().__init__()
        # Use Conv1d with stride == 1 rather than Linear, then we don't need to transpose inputs.
        self.linear1 = nn.Conv1d(in_dim, bottleneck_dim, kernel_size=1) # equals W and b in the paper
        self.linear2 = nn.Conv1d(bottleneck_dim, in_dim, kernel_size=1) # equals V and k in the paper

    def forward(self, x):
        # DON'T use ReLU here! In experiments, I find ReLU hard to converge.
        alpha = torch.tanh(self.linear1(x))
        alpha = torch.softmax(self.linear2(alpha), dim=2)
        mean = torch.sum(alpha * x, dim=2)
        residuals = torch.sum(alpha * x ** 2, dim=2) - mean ** 2
        std = torch.sqrt(residuals.clamp(min=1e-9))
        return torch.cat([mean, std], dim=1)

@dataclass
class EcapaTdnnV2ModuleConfig:
    ecapa_nOut: int = 192
    ecapa_n_mels: int = 80
    ecapa_log_input: bool = True
    ecapa_num_channels: int = 512
    ecapa_mask: bool = False

class EcapaTdnnV2Module(nn.Module):
    # from ysy
    def __init__(
        self, 
        cfg: EcapaTdnnV2ModuleConfig
    ):
        super().__init__()
        self.n_mels     = cfg.ecapa_n_mels
        self.log_input  = cfg.ecapa_log_input
        self.instancenorm   = nn.InstanceNorm1d(cfg.ecapa_n_mels)
        self.torchfb        = torch.nn.Sequential(
                PreEmphasis(),
                torchaudio.transforms.MelSpectrogram(
                    sample_rate=16000, n_fft=512, 
                    win_length=400, hop_length=160, 
                    window_fn=torch.hamming_window, 
                    n_mels=cfg.ecapa_n_mels)
                )
        # self.Melparams = {'win_length':400, 'hop_length':160, 'window_fn':torch.hamming_window}
        # self.torchfb        = torch.nn.Sequential(
        #         PreEmphasis(),
        #         torchaudio.transforms.MFCC(sample_rate=16000, n_mfcc=n_mels,melkwargs=self.Melparams)
        #         #torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=512, win_length=400, hop_length=160, window_fn=torch.hamming_window, n_mels=n_mels)
        #         )
        #self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=5,iid_masks=True)
        #self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=10,iid_masks=True)
        num_channel = cfg.ecapa_num_channels
        self.layer1 = Conv1dReluBn(cfg.ecapa_n_mels, num_channel, kernel_size=5, padding=2)
        self.layer2 = SE_Res2Block(num_channel, num_channel, kernel_size=3, stride=1, padding=2, dilation=2, scale=8)
        self.layer3 = SE_Res2Block(num_channel, num_channel, kernel_size=3, stride=1, padding=3, dilation=3, scale=8)
        self.layer4 = SE_Res2Block(num_channel, num_channel, kernel_size=3, stride=1, padding=4, dilation=4, scale=8)
        self.layer5 = SE_Res2Block(num_channel, num_channel, kernel_size=3, stride=1, padding=5, dilation=5, scale=8)

        cat_channels = num_channel * 4
        modify_channels = 1536
        self.conv = nn.Conv1d(cat_channels, modify_channels, kernel_size=1)
        self.pooling = AttentiveStatsPool(modify_channels, 128)
        self.bn1 = nn.BatchNorm1d(modify_channels * 2)
        self.linear = nn.Linear(modify_channels * 2, cfg.ecapa_nOut)

                # mask params
        self.mask = cfg.ecapa_mask
        self.mask_prob = 0.25
        self.mask_length = 10
        self.mask_selection = "static"
        self.mask_other = 0
        self.mask_emb = nn.Parameter(
                torch.FloatTensor(cfg.ecapa_n_mels).uniform_()
            )

    def apply_mask(self, x):
        B, T, F = x.shape
        if self.mask_prob > 0:
            mask_indices = compute_mask_indices(
                (B, T),
                self.mask_prob,
                self.mask_length,
                self.mask_selection,
                self.mask_other,
                min_masks=2,
                no_overlap=False,
                min_space=1.0
            )
            #print(mask_indices.shape)
            mask_indices = torch.from_numpy(mask_indices).to(x.device)
            x[mask_indices] = self.mask_emb
        else:
            mask_indices = None

        return x

    def forward(self, x):

        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=False):
                x = self.torchfb(x)+1e-6
                if self.log_input: x = x.log()
                x = self.instancenorm(x)

        if self.mask:
            x = rearrange(x, 'b f t -> b t f')
            x = self.apply_mask(x)
            x = rearrange(x, 'b t f -> b f t')

        out1 = self.layer1(x)
        out2 = self.layer2(out1) + out1
        out3 = self.layer3(out1 + out2) + out1 + out2
        out4 = self.layer4(out1 + out2 + out3) + out1 + out2 + out3
        out5 = self.layer5(out1 + out2 + out3 + out4) + out1 + out2 + out3 + out4

        out = torch.cat([out2, out3, out4, out5], dim=1)
        out = F.relu(self.conv(out))
        out = self.bn1(self.pooling(out))
        out = self.linear(out)
        return out


@dataclass
class EcapaTdnnV3ModuleConfig:
    ecapa_embedding_dim: int = 192
    ecapa_n_mels: int = 80

class SEModule(nn.Module):
    def __init__(self, channels, bottleneck=128):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, bottleneck, kernel_size=1, padding=0),
            nn.ReLU(),
            # nn.BatchNorm1d(bottleneck), # I remove this layer
            nn.Conv1d(bottleneck, channels, kernel_size=1, padding=0),
            nn.Sigmoid(),
            )

    def forward(self, input):
        x = self.se(input)
        return input * x

class Bottle2neck(nn.Module):

    def __init__(self, inplanes, planes, kernel_size=None, dilation=None, scale = 8):
        super().__init__()
        width       = int(math.floor(planes / scale))
        self.conv1  = nn.Conv1d(inplanes, width*scale, kernel_size=1)
        self.bn1    = nn.BatchNorm1d(width*scale)
        self.nums   = scale -1
        convs       = []
        bns         = []
        num_pad = math.floor(kernel_size/2)*dilation
        for i in range(self.nums):
            convs.append(nn.Conv1d(width, width, kernel_size=kernel_size, dilation=dilation, padding=num_pad))
            bns.append(nn.BatchNorm1d(width))
        self.convs  = nn.ModuleList(convs)
        self.bns    = nn.ModuleList(bns)
        self.conv3  = nn.Conv1d(width*scale, planes, kernel_size=1)
        self.bn3    = nn.BatchNorm1d(planes)
        self.relu   = nn.ReLU()
        self.width  = width
        self.se     = SEModule(planes)
    
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.bn1(out)

        spx = torch.split(out, self.width, 1)
        for i in range(self.nums):
          if i==0:
            sp = spx[i]
          else:
            sp = sp + spx[i]
          sp = self.convs[i](sp)
          sp = self.relu(sp)
          sp = self.bns[i](sp)
          if i==0:
            out = sp
          else:
            out = torch.cat((out, sp), 1)
        out = torch.cat((out, spx[self.nums]),1)

        out = self.conv3(out)
        out = self.relu(out)
        out = self.bn3(out)

        out = self.se(out)
        out += residual
        return out

class EcapaTdnnV3Module(nn.Module):
    # from wwc
    def __init__(
        self,
        cfg: EcapaTdnnV3ModuleConfig
    ):
        super().__init__()
        self.torchfbank = torch.nn.Sequential(
            PreEmphasis(),
            torchaudio.transforms.MelSpectrogram(
                sample_rate=16000, n_fft=512, win_length=400, hop_length=160,
                f_min = 20, f_max = 7600, window_fn=torch.hamming_window,
                n_mels=cfg.ecapa_n_mels),
            )

        C=1024

        self.conv1  = nn.Conv1d(80, C, kernel_size=5, stride=1, padding=2)
        self.relu   = nn.ReLU()
        self.bn1    = nn.BatchNorm1d(C)
        self.layer1 = Bottle2neck(C, C, kernel_size=3, dilation=2, scale=8)
        self.layer2 = Bottle2neck(C, C, kernel_size=3, dilation=3, scale=8)
        self.layer3 = Bottle2neck(C, C, kernel_size=3, dilation=4, scale=8)
        # I fixed the shape of the output from MFA layer, that is close to the setting from ECAPA paper.
        self.layer4 = nn.Conv1d(3*C, 1536, kernel_size=1)
        self.attention = nn.Sequential(
            nn.Conv1d(4608, 256, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Tanh(), # I add this layer
            nn.Conv1d(256, 1536, kernel_size=1),
            nn.Softmax(dim=2),
        )
    
        self.bn5 = nn.BatchNorm1d(3072)
        self.fc6 = nn.Linear(3072, cfg.ecapa_embedding_dim)

    def forward(self, x: Tensor):
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
            x = self.torchfbank(x) + 1e-6
            x = x.log()
            x = x - torch.mean(x, dim=-1, keepdim=True)
        
        x = self.conv1(x)
        x = self.relu(x)
        x = self.bn1(x)

        x1 = self.layer1(x)
        x2 = self.layer2(x+x1)
        x3 = self.layer3(x+x1+x2)

        x = self.layer4(torch.cat((x1,x2,x3),dim=1))
        x = self.relu(x)

        t = x.size()[-1]

        global_x = torch.cat(
            (  
                x, 
                torch.mean(x, dim=2, keepdim=True).repeat(1, 1, t), 
                torch.sqrt(
                    torch.var(x, dim=2, keepdim=True).clamp(min=1e-4)
                ).repeat(1, 1, t)
            ), 
            dim=1
        )

        w = self.attention(global_x)

        mu = torch.sum(x * w, dim=2)
        sg = torch.sqrt( 
            ( 
                torch.sum((x**2) * w, dim=2) - mu**2 
            ).clamp(min=1e-4) 
        )

        x = torch.cat((mu,sg),1)
        x = self.bn5(x)
        x = self.fc6(x)
        return x
