from math import ceil
from typing import Dict, Tuple, Optional, Union
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
from timm.models.layers.drop import DropPath
from src.module.layer import (AttentiveStatPool, ChannelWiseCorrelationPooling, FlattenLayer,
                              MultiQueryMultiHeadAttentionPooling)
from src.module.conformer import Transpose


def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)

def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class SeLayer(nn.Module):
    def __init__(self, channel, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
                nn.Linear(channel, channel // reduction),
                nn.ReLU(inplace=True),
                nn.Linear(channel // reduction, channel),
                nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        drop_path: float = 0.
    ):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample if downsample \
            else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 \
            else nn.Identity()
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.bn2(out)

        identity = self.downsample(x)
        out = self.drop_path(out) + identity
        out = self.act(out)
        return out

class BasicBlockV2(nn.Module):
    expansion = 1 
    
    def __init__(
        self, 
        inplanes, 
        planes, 
        stride = 1, 
        downsample = None,
        drop_path = 0.
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.act = nn.ReLU(inplace=True)

        self.downsample = downsample if downsample \
            else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 \
            else nn.Identity()
        self.stride = stride

    def forward(self, x):
        out = self.act(x)
        out = self.conv1(out)
        out = self.bn1(out)
        out = self.act(out)
        out = self.conv2(out)

        identity = self.downsample(x)
        out = self.drop_path(out) + identity
        return out

class BasicBlockSeV2(nn.Module):
    expansion = 1

    def __init__(
        self, 
        inplanes, 
        planes, 
        stride = 1, 
        downsample = None,
        drop_path = 0., 
        reduction=8
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)        
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.se = SeLayer(planes, reduction)
        self.downsample = downsample if downsample \
            else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 \
            else nn.Identity()
        self.stride = stride

    def forward(self, x):
        out = self.act(x)
        out = self.conv1(out)
        out = self.bn1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.se(out)

        identity = self.downsample(x)
        out = self.drop_path(out) + identity
        return out

class BasicBlockSe(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        drop_path: float = 0.,
        reduction: int = 8
    ):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.se = SeLayer(planes, reduction)
        self.downsample = downsample if downsample \
            else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 \
            else nn.Identity()
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)

        identity = self.downsample(x)
        out = self.drop_path(out) + identity
        out = self.act(out)
        return out

class Bottleneck(nn.Module):
    # Bottleneck in torchvision places the stride for downsampling at 3x3 convolution(self.conv2)
    # while original implementation places the stride at the first 1x1 convolution(self.conv1)
    # according to "Deep residual learning for image recognition"https://arxiv.org/abs/1512.03385.
    # This variant is also known as ResNet V1.5 and improves accuracy according to
    # https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch.

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        drop_path: float = 0.
    ):
        super().__init__()
        width = planes
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = conv3x3(width, width, stride)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.act = nn.ReLU(inplace=True)
        self.downsample = downsample if downsample else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 \
            else nn.Identity()
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act(out)

        out = self.conv3(out)
        out = self.bn3(out)
        identity = self.downsample(x)
        out = self.drop_path(out) + identity
        out = self.act(out)

        return out

class BottleneckSe(nn.Module):
    # Bottleneck in torchvision places the stride for downsampling at 3x3 convolution(self.conv2)
    # while original implementation places the stride at the first 1x1 convolution(self.conv1)
    # according to "Deep residual learning for image recognition"https://arxiv.org/abs/1512.03385.
    # This variant is also known as ResNet V1.5 and improves accuracy according to
    # https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch.

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        drop_path: float = 0.,
        reduction: int = 8
    ):
        super().__init__()
        width = planes
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = conv3x3(width, width, stride)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.se = SeLayer(planes * self.expansion, reduction)
        self.act = nn.ReLU(inplace=True)
        self.downsample = downsample if downsample else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 \
            else nn.Identity()
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act(out)

        out = self.conv3(out)
        out = self.bn3(out)
        out = self.se(out)
        identity = self.downsample(x)
        out = self.drop_path(out) + identity
        out = self.act(out)

        return out

class BottleneckG(nn.Module):
    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        drop_path: float = 0., 
        base_width: int = 4,
        cardinality: int = 32
    ):
        super().__init__()
        width = planes * base_width // 64 * cardinality
        assert isinstance(width, int)
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = conv3x3(width, width, stride, cardinality)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.act = nn.ReLU(inplace=True)
        self.downsample = downsample if downsample else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 \
            else nn.Identity()
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act(out)

        out = self.conv3(out)
        out = self.bn3(out)
        identity = self.downsample(x)
        out = self.drop_path(out) + identity
        out = self.act(out)

        return out

class Bottle2neck(nn.Module):
    expansion = 4

    def __init__(
        self, 
        inplanes, planes, stride = 1, downsample = None, 
        baseWidth = 26, scale = 4, stype = 'normal', 
        drop_path = 0.):
        """ Constructor
        Args:
            inplanes: input channel dimensionality
            planes: output channel dimensionality
            stride: conv stride. Replaces pooling layer.
            downsample: None when stride = 1
            baseWidth: basic width of conv3x3
            scale: number of scale.
            type: 'normal': normal set. 'stage': first block of a new stage.
        """
        super(Bottle2neck, self).__init__()

        width = int(planes * (baseWidth/64.0))
        self.conv1 = nn.Conv2d(inplanes, width*scale, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(width*scale)
        
        if scale == 1:
          self.nums = 1
        else:
          self.nums = scale -1
        if stype == 'stage':
            self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        convs = []
        bns = []
        for _ in range(self.nums):
          convs.append(nn.Conv2d(width, width, kernel_size=3, stride=1, padding=1, bias=False))
          bns.append(nn.BatchNorm2d(width))
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)

        self.conv3 = nn.Conv2d(width*scale, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.drop_path = DropPath(drop_path) if drop_path > 0 \
            else nn.Identity()
        self.downsample = downsample if downsample \
            else nn.Identity()
        self.stype = stype
        self.scale = scale
        self.width  = width

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        spx = torch.split(out, self.width, 1)
        for i in range(self.nums):
          if i==0 or self.stype=='stage':
            sp = spx[i]
          else:
            sp = sp + spx[i]
          sp = self.convs[i](sp)
          sp = self.relu(self.bns[i](sp))
          if i==0:
            out = sp
          else:
            out = torch.cat((out, sp), 1)
        if self.scale != 1 and self.stype=='normal':
          out = torch.cat((out, spx[self.nums]),1)
        elif self.scale != 1 and self.stype=='stage':
          out = torch.cat((out, self.pool(spx[self.nums])),1)

        out = self.conv3(out)
        out = self.bn3(out)

        identity = self.downsample(x)
        out = self.drop_path(out) + identity
        out = self.relu(out)

        return out

class Bottle2neckB(nn.Module):
    expansion = 4

    def __init__(
        self, 
        inplanes, planes, stride = 1, downsample = None, 
        baseWidth = 26, scale = 4, stype = 'normal', 
        drop_path = 0.):
        """ Constructor
        Args:
            inplanes: input channel dimensionality
            planes: output channel dimensionality
            stride: conv stride. Replaces pooling layer.
            downsample: None when stride = 1
            baseWidth: basic width of conv3x3
            scale: number of scale.
            type: 'normal': normal set. 'stage': first block of a new stage.
        """
        super(Bottle2neck, self).__init__()

        width = int(planes * (baseWidth/64.0))
        self.conv1 = nn.Conv2d(inplanes, width*scale, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(width*scale)
        
        if scale == 1:
          self.nums = 1
        else:
          self.nums = scale -1
        if stype == 'stage':
            self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        convs1 = []
        bns1 = []
        convs2 = []
        bns2 = []
        for _ in range(self.nums):
            convs1.append(nn.Conv2d(width, width, kernel_size=3, stride=1, padding=1, bias=False))
            bns1.append(nn.BatchNorm2d(width))
            convs2.append(nn.Conv2d(width, width, kernel_size=3, stride=1, padding=1, bias=False))
            bns2.append(nn.BatchNorm2d(width))
        self.convs1 = nn.ModuleList(convs1)
        self.bns1 = nn.ModuleList(bns1)
        self.convs2 = nn.ModuleList(convs2)
        self.bns2 = nn.ModuleList(bns2)

        self.conv3 = nn.Conv2d(width*scale, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.drop_path = DropPath(drop_path) if drop_path > 0 \
            else nn.Identity()
        self.downsample = downsample if downsample \
            else nn.Identity()
        self.stype = stype
        self.scale = scale
        self.width  = width

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        spx = torch.split(out, self.width, 1)
        for i in range(self.nums):
            if i==0 or self.stype=='stage':
                sp = spx[i]
            else:
                sp = sp + spx[i]
            sp1 = self.convs1[i](sp)
            sp1 = self.relu(self.bns1[i](sp1))
            sp2 = self.convs2[i](sp)
            sp2 = self.relu(self.bns2[i](sp2))
            sp = sp1 + sp2
            if i==0:
                out = sp
            else:
                out = torch.cat((out, sp), 1)
        if self.scale != 1 and self.stype=='normal':
            out = torch.cat((out, spx[self.nums]),1)
        elif self.scale != 1 and self.stype=='stage':
            out = torch.cat((out, self.pool(spx[self.nums])),1)

        out = self.conv3(out)
        out = self.bn3(out)

        identity = self.downsample(x)
        out = self.drop_path(out) + identity
        out = self.relu(out)

        return out

class Bottle2neckBSe(nn.Module):
    expansion = 4

    def __init__(
        self, 
        inplanes, planes, stride = 1, downsample = None, 
        baseWidth = 26, scale = 4, stype = 'normal', 
        drop_path = 0., reduction = 8):
        """ Constructor
        Args:
            inplanes: input channel dimensionality
            planes: output channel dimensionality
            stride: conv stride. Replaces pooling layer.
            downsample: None when stride = 1
            baseWidth: basic width of conv3x3
            scale: number of scale.
            type: 'normal': normal set. 'stage': first block of a new stage.
        """
        super(Bottle2neck, self).__init__()

        width = int(planes * (baseWidth/64.0))
        self.conv1 = nn.Conv2d(inplanes, width*scale, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(width*scale)
        
        if scale == 1:
          self.nums = 1
        else:
          self.nums = scale -1
        if stype == 'stage':
            self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        convs1 = []
        bns1 = []
        convs2 = []
        bns2 = []
        for _ in range(self.nums):
            convs1.append(nn.Conv2d(width, width, kernel_size=3, stride=1, padding=1, bias=False))
            bns1.append(nn.BatchNorm2d(width))
            convs2.append(nn.Conv2d(width, width, kernel_size=3, stride=1, padding=1, bias=False))
            bns2.append(nn.BatchNorm2d(width))
        self.convs1 = nn.ModuleList(convs1)
        self.bns1 = nn.ModuleList(bns1)
        self.convs2 = nn.ModuleList(convs2)
        self.bns2 = nn.ModuleList(bns2)

        self.conv3 = nn.Conv2d(width*scale, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.se = SeLayer(planes * self.expansion, reduction)
        self.relu = nn.ReLU(inplace=True)
        self.drop_path = DropPath(drop_path) if drop_path > 0 \
            else nn.Identity()
        self.downsample = downsample if downsample \
            else nn.Identity()
        self.stype = stype
        self.scale = scale
        self.width  = width

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        spx = torch.split(out, self.width, 1)
        for i in range(self.nums):
            if i==0 or self.stype=='stage':
                sp = spx[i]
            else:
                sp = sp + spx[i]
            sp1 = self.convs1[i](sp)
            sp1 = self.relu(self.bns1[i](sp1))
            sp2 = self.convs2[i](sp)
            sp2 = self.relu(self.bns2[i](sp2))
            sp = sp1 + sp2
            if i==0:
                out = sp
            else:
                out = torch.cat((out, sp), 1)
        if self.scale != 1 and self.stype=='normal':
            out = torch.cat((out, spx[self.nums]),1)
        elif self.scale != 1 and self.stype=='stage':
            out = torch.cat((out, self.pool(spx[self.nums])),1)

        out = self.conv3(out)
        out = self.bn3(out)
        out = self.se(out)

        identity = self.downsample(x)
        out = self.drop_path(out) + identity
        out = self.relu(out)

        return out

class BottleneckDf(nn.Module):
    # DF-ResNet: Boosting Speaker Verification Performance with Depth-First Design
    # interspeech 2022
    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        drop_path: float = 0.
    ):
        super().__init__()
        hidden = planes * 4
        self.conv1 = conv1x1(planes, hidden)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.conv2 = conv3x3(hidden, hidden, groups=hidden)
        self.bn2 = nn.BatchNorm2d(hidden)
        self.conv3 = conv1x1(hidden, planes)
        self.bn3 = nn.BatchNorm2d(planes)
        self.act = nn.ReLU(inplace=True)
        self.downsample = downsample if downsample else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 \
            else nn.Identity()
    
    def forward(self, x: Tensor) -> Tensor:
        x = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act(out)

        out = self.conv3(out)
        out = self.bn3(out)
        out = self.drop_path(out) + x
        out = self.act(out)

        return out

#CoordAttention Class
class H_Sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6

class H_Swish(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.sigmoid = H_Sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)

class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super().__init__()
        mip = max(8, inp // reduction) #32 64 128 256 // reduction = 8,8,8,8
        self.seq_h = nn.Sequential(*[
            nn.AdaptiveAvgPool2d((None, 1)),
            nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(mip),
            H_Swish(),
            nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        ])
        self.seq_w = nn.Sequential(*[
            nn.AdaptiveAvgPool2d((1, None)),
            nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(mip),
            H_Swish(),
            nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        ])

    def forward(self, x: Tensor):
        x_h = self.seq_h(x).sigmoid()        
        x_w = self.seq_w(x).sigmoid()
        return x_w * x_h

class BottleneckDfCa(BottleneckDf):
    def __init__(
        self, 
        inplanes: int, 
        planes: int, 
        stride: int = 1, 
        downsample: Optional[nn.Module] = None, 
        drop_path: float = 0,
        reduction: int = 32
    ):
        super().__init__(inplanes, planes, stride, downsample, drop_path)
        self.ca = CoordAtt(planes, planes, reduction)

    def forward(self, x: Tensor) -> Tensor:
        x = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act(out)

        out = self.conv3(out)
        out = self.bn3(out)
        out = self.drop_path(self.ca(out)) + x
        out = self.act(out)

        return out

@dataclass
class ResNetModuleConfig:
    resnet_input_channel: int = 1
    resnet_feature_dim: int = 80
    resnet_channel_num: Tuple[int] = (32, 64, 128, 256)
    resnet_layer_num: Tuple[int] = (3, 4, 6, 3)
    resnet_blocks: Union[str, Tuple[str]] = 'BasicBlock'
    resnet_block_drop_path: float = 0.
    resnet_block_kwargs: Optional[dict] = None
    resnet_manual_stride: Optional[Tuple[int]] = None
    resnet_pooling: str = 'ASP'
    resnet_embedding_dim: int = 512
    resnet_fc_num: int = 2
    resnet_dropout: float = 0.3
    resnet_out_bn: bool = False

    def __post_init__(self):
        if self.resnet_block_kwargs is None:
            self.resnet_block_kwargs = {}

BLOCK = Union[BasicBlock, BasicBlockV2, BasicBlockSe, 
    BasicBlockSeV2, Bottleneck, BottleneckSe, 
    BottleneckG, Bottle2neck, Bottle2neckB, Bottle2neckBSe,
    BottleneckDf, BottleneckDfCa
]

block_map: Dict[str, BLOCK] = {
    'BasicBlock': BasicBlock,
    'BasicBlockV2': BasicBlockV2,
    'BasicBlockSe': BasicBlockSe,
    'BasicBlockSeV2': BasicBlockSeV2,
    'Bottleneck': Bottleneck,
    'BottleneckSe': BottleneckSe,
    'BottleneckG': BottleneckG,
    'Bottle2neck': Bottle2neck,
    'Bottle2neckB': Bottle2neckB,
    'Bottle2neckBSe': Bottle2neckBSe,
    'BottleneckDf': BottleneckDf,
    'BottleneckDfCa': BottleneckDfCa
}

class ResNetModule(nn.Module):
    def __init__(
        self,
        cfg: ResNetModuleConfig
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.channel_num = cfg.resnet_channel_num
        self.layer_num = cfg.resnet_layer_num
        self.manual_strides = cfg.resnet_manual_stride
        assert len(self.channel_num) == len(self.layer_num)
        self.block_num = len(self.layer_num)
        self.inplanes = cfg.resnet_channel_num[0]
        self.block_types = cfg.resnet_blocks if type(cfg.resnet_blocks) != str \
            else [cfg.resnet_blocks] * self.block_num
        assert len(self.block_types) == self.block_num
        self.block_drop_path = cfg.resnet_block_drop_path

        self.conv1 = conv1x1(cfg.resnet_input_channel, self.channel_num[0])
        self.bn1 = nn.BatchNorm2d(self.channel_num[0])
        self.act = nn.ReLU(inplace=True)
        self.blocks = nn.ModuleList()
        for i in range(len(self.block_types)):
            stride = self.manual_strides[i] if self.manual_strides is not None \
                else 1 if i == 0 else 2
            self.blocks.append(
                self._make_layer(
                    block_map[self.block_types[i]], self.channel_num[i], 
                    self.layer_num[i], stride
                )
            )
        # self.layer1 = self._make_layer(block_map[self.blocks[0]], self.channel_num[0], self.layer_num[0])
        # self.layer2 = self._make_layer(block_map[self.blocks[1]], self.channel_num[1], self.layer_num[1], stride=2)
        # self.layer3 = self._make_layer(block_map[self.blocks[2]], self.channel_num[2], self.layer_num[2], stride=2)
        # self.layer4 = self._make_layer(block_map[self.blocks[3]], self.channel_num[3], self.layer_num[3], stride=2)
        self.pooling, out_dim = self._get_pooling()
        if cfg.resnet_fc_num == 1:
            self.fc1 = nn.Linear(out_dim, cfg.resnet_embedding_dim)
            self.bn2 = nn.BatchNorm1d(cfg.resnet_embedding_dim) if cfg.resnet_out_bn \
                else nn.Identity()
        elif cfg.resnet_fc_num == 2:
            self.fc1 = nn.Sequential(
                    nn.Linear(out_dim, self.cfg.resnet_embedding_dim),
                    nn.BatchNorm1d(self.cfg.resnet_embedding_dim)
                )
            self.fc2 = nn.Sequential(
                    nn.ReLU(inplace=True),
                    nn.Linear(self.cfg.resnet_embedding_dim, self.cfg.resnet_embedding_dim),
                    nn.BatchNorm1d(self.cfg.resnet_embedding_dim)
                )
        self.dropout = nn.Dropout(cfg.resnet_dropout)

        self.apply(self._init_weights)  

    def _get_pooling(self):
        block_out_dim = ceil(self.cfg.resnet_feature_dim/8) * self.channel_num[-1] * \
            block_map[self.block_types[-1]].expansion
        if self.cfg.resnet_pooling == 'ASP':
            pooling = AttentiveStatPool(block_out_dim)
            out_dim = block_out_dim * 2
        elif self.cfg.resnet_pooling == 'ASPSB':
            pooling = AttentiveStatPool(block_out_dim, sb_version=True)
            out_dim = block_out_dim * 2
        elif self.cfg.resnet_pooling == 'MQMHA':
            pooling = nn.Sequential(
                Transpose((1, 2)),
                MultiQueryMultiHeadAttentionPooling(block_out_dim, 16, 4))
            out_dim = block_out_dim * 2
        elif self.cfg.resnet_pooling == 'CWC':
            pooling = nn.Sequential(
                ChannelWiseCorrelationPooling(
                    self.cfg.resnet_channel_num[-1], 64, self.cfg.resnet_feature_dim/8)
            )
            out_dim = int(int(self.cfg.resnet_feature_dim/8/2) * 64 * (64-1)/2)
        else:
            raise ValueError(f'invalid pooling: {self.cfg.resnet_pooling}')
        return pooling, out_dim   

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def _make_layer(self, block: BLOCK, planes, blocks, stride: int = 1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, 
            downsample=downsample, 
            drop_path=self.block_drop_path,
            **self.cfg.resnet_block_kwargs))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, 
                drop_path=self.block_drop_path,
                **self.cfg.resnet_block_kwargs))
        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        for block in self.blocks:
            x = block(x)

        x = x.flatten(1, 2)
        x = self.pooling(x)
        if self.cfg.resnet_fc_num == 1:
            x = self.fc1(x)
            x = self.bn2(x)
            embedding = self.dropout(x)
            return embedding, None
        else:
            embedding1 = self.fc1(x)
            embedding2 = self.fc2(embedding1)
            embedding2 = self.dropout(embedding2)
            return embedding2, embedding1

class ResnetModuleV2(ResNetModule):
    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.act(x)
        x = self.bn1(x)
        for block in self.blocks:
            x = block(x)

        x = x.flatten(1, 2)
        x = self.pooling(x)
        if self.cfg.resnet_fc_num == 1:
            x = self.fc1(x)
            x = self.bn2(x)
            embedding = self.dropout(x)
            return embedding, None
        else:
            embedding1 = self.fc1(x)
            embedding2 = self.fc2(embedding1)
            embedding2 = self.dropout(embedding2)
            return embedding2, embedding1
   