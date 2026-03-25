from math import ceil
from typing import Dict, Tuple, Optional, Union
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils.fusion import fuse_conv_bn_eval
from timm.models.layers import DropPath
# form timm.layers import DropPath
# from src.module.layer import (AttentiveStatPool, ChannelWiseCorrelationPooling, FlattenLayer,
#                               MultiQueryMultiHeadAttentionPooling)
from src.module.conformer import Transpose
from src.module.decoder_transformer import TransformerDecoderLayer as TransformerLayer
import torch.nn.functional as F

def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)

def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

def global_avg_pool2d(x: Tensor) -> Tensor:
    return x.mean(dim=(2, 3), keepdim=True)

def global_max_pool2d(x: Tensor) -> Tensor:
    x = torch.max(x, dim=2, keepdim=True)[0]
    x = torch.max(x, dim=3, keepdim=True)[0]
    return x

def fuse_conv_bn_in_module(module: nn.Module, conv_name: str, bn_name: str) -> None:
    conv = getattr(module, conv_name, None)
    bn = getattr(module, bn_name, None)
    if not isinstance(conv, nn.Conv2d) or not isinstance(bn, nn.BatchNorm2d):
        return
    fused_conv = fuse_conv_bn_eval(conv, bn)
    setattr(module, conv_name, fused_conv)
    setattr(module, bn_name, nn.Identity())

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

    expansion: int = 1 # TODO: 这里需要调整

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

class initial_block(nn.Module):
    """初始化块,用于特征提取和维度扩展
    
    参数:
        inplanes (int): 输入通道数
        planes (int): 输出通道数 
        stride (int): 卷积步长,默认为1
        downsample (nn.Module): 下采样层,默认为None
        drop_path (float): drop path概率,默认为0.
        
    前向传播:
        1. 通过两个3x3卷积层提取特征
        2. 每个卷积后接BN和ReLU激活
        3. 将输入和输出特征在通道维度上拼接
    """
    def __init__(self, inplanes, planes, stride=1, downsample=None, drop_path=0.):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)

    def forward(self, x: Tensor) -> Tensor:

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        x = torch.cat([x, out], dim=1)
        return x

# vit block
from timm.models.vision_transformer import Block, ResPostBlock
from .decoder_transformer import PositionalEncoding

@dataclass
class VitModuleConfig:
    vit_block: str = 'ResPostBlock'
    vit_hidden_dim: int = 768
    vit_head_num: int = 12
    vit_qkv_bias: bool = False
    vit_mlp_ratio: int = 4
    vit_attn_drop: float = 0.
    vit_proj_drop: float = 0.
    vit_drop_path: float = 0.
    vit_layer_num: int = 6

class VitModule(nn.Module):
    def __init__(
        self,
        cfg: VitModuleConfig
    ):
        super().__init__()
        assert cfg.vit_block in ['Block', 'ResPostBlock'], \
            f'optional block: Block, ResPostBlock, but got {cfg.vit_block}'
        self.block_layer = Block if cfg.vit_block == 'Block' \
            else ResPostBlock if cfg.vit_block == 'ResPostBlock' \
            else None
        self.norm_layer = nn.LayerNorm if cfg.vit_block == 'Block' \
            else nn.Identity

        self.patch_norm = nn.LayerNorm(cfg.vit_hidden_dim)
        self.pos_embed = PositionalEncoding(cfg.vit_hidden_dim)

        self.blocks = nn.ModuleList([
            self.block_layer(
                cfg.vit_hidden_dim, cfg.vit_head_num, 
                cfg.vit_mlp_ratio, qkv_bias=cfg.vit_qkv_bias,
                attn_drop=cfg.vit_attn_drop,
                proj_drop=cfg.vit_proj_drop,
                drop_path=cfg.vit_drop_path)
            for _ in range(cfg.vit_layer_num)]
        )

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_block(self, x: Tensor):
        xs = []
        for blk in self.blocks:
            x = blk(x)
            xs.append(x)
        return xs

    def forward(self, x: Tensor):
        x = self.patch_norm(x)
        x = self.pos_embed(x)
        xs = self.forward_block(x)
        return xs[-1]
class AFFModule(nn.Module):
    def __init__(self, encoder_channels, decoder_channels):
        super(AFFModule, self).__init__()
        assert encoder_channels == decoder_channels, "encoder_channels must be equal to decoder_channels"   
        self.export_compat = False
        self.encoder_conv = conv1x1(encoder_channels, encoder_channels)
        self.decoder_conv = conv1x1(decoder_channels, decoder_channels)
        self.out_conv = conv1x1(2 * decoder_channels, decoder_channels) # TODO: 这里需要调整
        
        self.spatial_attention = nn.Sequential(
            nn.ReLU(inplace=True),
            conv1x1(decoder_channels, 1),
            nn.Sigmoid()
        )

        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.max_pool = nn.AdaptiveMaxPool2d(1)  # 全局最大池化
        self.channel_attention = nn.Sequential(
            conv1x1(2 * decoder_channels, decoder_channels),
            conv1x1(decoder_channels, decoder_channels),
            nn.Sigmoid()
        )

    def forward(self, encoder_features, decoder_features):
        # 特征融合
        e = self.encoder_conv(encoder_features)
        d = self.decoder_conv(decoder_features)
        I = e + d # elemeng-wise addtion
    
        As = self.spatial_attention(I) # 空间注意力 [B, 1, H, W]
        
        avg_pool = self.avg_pool(I)  # 全局平均池化 [B, C, 1, 1]
        max_pool = self.max_pool(I)  # 全局最大池化 [B, C, 1, 1]
        Ac = self.channel_attention(torch.cat([avg_pool, max_pool], dim=1)) # 通道注意力 B C 1 1
        # 注意力融合
        A = As * Ac # element-wise multiplication
        enhanced_features = A * encoder_features

        X = torch.cat([enhanced_features, decoder_features], dim=1)
        X = self.out_conv(X)
        return X

    def _forward_export_compat(self, encoder_features, decoder_features):
        e = self.encoder_conv(encoder_features)
        d = self.decoder_conv(decoder_features)
        I = e + d
        As = self.spatial_attention(I)
        avg_pool = global_avg_pool2d(I)
        max_pool = global_max_pool2d(I)
        Ac = self.channel_attention(torch.cat([avg_pool, max_pool], dim=1))
        enhanced_features = (As * Ac) * encoder_features
        X = torch.cat([enhanced_features, decoder_features], dim=1)
        X = self.out_conv(X)
        return X

    def prepare_for_onnx_export(self) -> None:
        self.export_compat = True
        self.forward = self._forward_export_compat

@dataclass
class FLDNetModuleConfig(VitModuleConfig):
    FLDNet_input_channel: int = 1
    FLDNet_encoder_channel_num: Tuple[int] = (16, 32, 64, 128) # 编码器通道数
    FLDNet_encoder_layer_num: Tuple[int] = (1, 4, 6, 8) # 编码器层数
    FLDNet_decoder_channel_num: Tuple[int] = (64, 32, 16) # 解码器通道数
    FLDNet_decoder_layer_num: Tuple[int] = (3, 2, 1) # 解码器层数

    FLDNet_blocks: Union[str, Tuple[str]] = 'Bottleneck' # 编码器和解码器块类型
    FLDNet_block_drop_path: float = 0.
    FLDNet_block_kwargs: Optional[dict] = None
    FLDNet_manual_stride: Optional[Tuple[int]] = None

    FLDNet_out_bn: bool = False # 输出层是否使用BN
    is_add_vit: bool = False # 是否添加vit模块

    def __post_init__(self):
        if self.FLDNet_block_kwargs is None:
            self.FLDNet_block_kwargs = {}

# FLDNet主网络 
class FLDNetModule(nn.Module):
    def __init__(self, cfg: FLDNetModuleConfig):
        super(FLDNetModule, self).__init__()
        self.cfg = cfg
        self.encoder_channel_num = cfg.FLDNet_encoder_channel_num
        self.encoder_layer_num = cfg.FLDNet_encoder_layer_num
        self.decoder_channel_num = cfg.FLDNet_decoder_channel_num
        self.decoder_layer_num = cfg.FLDNet_decoder_layer_num
        self.manual_strides = cfg.FLDNet_manual_stride

        assert len(self.encoder_channel_num) == len(self.encoder_layer_num)
        assert len(self.decoder_channel_num) == len(self.decoder_layer_num)

        self.encoder_block_num = len(self.encoder_layer_num)
        self.decoder_block_num = len(self.decoder_layer_num)
        self.inplanes = 16 # 初始输入通道数
        self.encoder_block_types = cfg.FLDNet_blocks if type(cfg.FLDNet_blocks) != str \
            else [cfg.FLDNet_blocks] * self.encoder_block_num
        assert len(self.encoder_block_types) == self.encoder_block_num

        self.decoder_block_types = cfg.FLDNet_blocks if type(cfg.FLDNet_blocks) != str \
            else [cfg.FLDNet_blocks] * self.decoder_block_num
        assert len(self.decoder_block_types) == self.decoder_block_num

        self.block_drop_path = cfg.FLDNet_block_drop_path
        self.initial_block = initial_block(1, 15) # 初始化块
        
        self.maxpool = nn.MaxPool2d(2)

        self.encoder1 = self._make_layer(block_map[self.encoder_block_types[0]], self.encoder_channel_num[0], self.encoder_layer_num[0])
        self.encoder2 = self._make_layer(block_map[self.encoder_block_types[1]], self.encoder_channel_num[1], self.encoder_layer_num[1])
        self.encoder3 = self._make_layer(block_map[self.encoder_block_types[2]], self.encoder_channel_num[2], self.encoder_layer_num[2])
        self.encoder4 = self._make_layer(block_map[self.encoder_block_types[3]], self.encoder_channel_num[3], self.encoder_layer_num[3])

        if self.cfg.is_add_vit:
            self.proj_before_vit = nn.Linear(self.encoder_channel_num[3], cfg.vit_hidden_dim)
            self.vitblock = VitModule(cfg)
            self.proj_after_vit = nn.Linear(cfg.vit_hidden_dim, self.encoder_channel_num[3])

        self.inplanes = self.decoder_channel_num[0] # 解码器输入维度不是encoder最后一层
        self.decoder1 = self._make_layer(block_map[self.decoder_block_types[0]], self.decoder_channel_num[0], self.decoder_layer_num[0])
        self.inplanes = self.decoder_channel_num[1]
        self.decoder2 = self._make_layer(block_map[self.decoder_block_types[1]], self.decoder_channel_num[1], self.decoder_layer_num[1])
        self.inplanes = self.decoder_channel_num[2]
        self.decoder3 = self._make_layer(block_map[self.decoder_block_types[2]], self.decoder_channel_num[2], self.decoder_layer_num[2])

        self.AFF1 = AFFModule(self.encoder_channel_num[-2], self.decoder_channel_num[0])
        self.AFF2 = AFFModule(self.encoder_channel_num[-3], self.decoder_channel_num[1])
        self.AFF3 = AFFModule(self.encoder_channel_num[-4], self.decoder_channel_num[2])

        self.up1 = nn.ConvTranspose2d(self.encoder_channel_num[-1], self.decoder_channel_num[0], kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(self.encoder_channel_num[-2], self.decoder_channel_num[1], kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose2d(self.encoder_channel_num[-3], self.decoder_channel_num[2], kernel_size=2, stride=2)

        self.out_conv = nn.Sequential(
            conv1x1(self.decoder_channel_num[-1], 1)
        )

    def _prepare_module_for_onnx_export(self, module: nn.Module) -> None:
        module.eval()
        if module is not self and hasattr(module, "prepare_for_onnx_export"):
            module.prepare_for_onnx_export()

        for child in module.children():
            self._prepare_module_for_onnx_export(child)

        fuse_conv_bn_in_module(module, "conv1", "bn1")
        fuse_conv_bn_in_module(module, "conv2", "bn2")
        fuse_conv_bn_in_module(module, "conv3", "bn3")

        if isinstance(module, nn.Sequential):
            for idx in range(len(module) - 1):
                if isinstance(module[idx], nn.Conv2d) and isinstance(module[idx + 1], nn.BatchNorm2d):
                    module[idx] = fuse_conv_bn_eval(module[idx], module[idx + 1])
                    module[idx + 1] = nn.Identity()

    def prepare_for_onnx_export(self) -> "FLDNetModule":
        self.eval()
        self._prepare_module_for_onnx_export(self)
        return self

    def _make_layer(self, block: BLOCK, planes, blocks, stride: int = 1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample=downsample, drop_path=self.block_drop_path))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, drop_path=self.block_drop_path))
        return nn.Sequential(*layers)

    def forward_vit(self, x):
        # ViT部分的前向传播
        B, C, H, W = x.shape
        x = x.flatten(2).permute(0, 2, 1)
        x = self.proj_before_vit(x)
        x = self.vitblock(x)
        x = self.proj_after_vit(x)
        x = x.permute(0, 2, 1).view(B, C, H, W)
        return x

    def _forward_impl(self, x: Tensor, return_features: bool = False):
        # 编码器部分
        out = self.initial_block(x) # 初始化块 B 16 256 256

        out = self.encoder1(out)
        enc_h1 = out.clone()
        out = self.maxpool(out)

        out = self.encoder2(out)
        enc_h2 = out.clone()
        out = self.maxpool(out)

        out = self.encoder3(out)
        enc_h4 = out.clone()
        out = self.maxpool(out)
   
        out = self.encoder4(out)
        enc_h8 = out.clone()
        
        if self.cfg.is_add_vit:
            out = self.forward_vit(out)
            
        out = self.up1(out)
        out = self.AFF1(enc_h4, out)
        dec_h4 = self.decoder1(out)

        out = self.up2(dec_h4)
        out = self.AFF2(enc_h2, out)
        dec_h2 = self.decoder2(out)

        out = self.up3(dec_h2)
        out = self.AFF3(enc_h1, out)
        dec_h1 = self.decoder3(out)

        out = self.out_conv(dec_h1)
        if return_features:
            features = {
                "enc_h1": enc_h1,
                "enc_h2": enc_h2,
                "enc_h4": enc_h4,
                "enc_h8": enc_h8,
                "dec_h4": dec_h4,
                "dec_h2": dec_h2,
                "dec_h1": dec_h1,
            }
            return out, features
        return out

    def forward(self, x: Tensor):
        return self._forward_impl(x, return_features=False)

    def forward_with_features(self, x: Tensor):
        return self._forward_impl(x, return_features=True)

# 复合损失函数
class CompositeLoss(nn.Module):
    def __init__(self, alpha=0.5):
        super(CompositeLoss, self).__init__()
        self.sigmoid = nn.Sigmoid()

    def forward(self, pred, target):
        return self.local_structure_loss(self.sigmoid(pred), target)

    def local_structure_loss(self, pred, target):

        assert pred.shape == target.shape # 确保输入维度相同
        # 根据target=1分离patch
        B, H, W = pred.shape
        patch_size = 5
        pad_size = patch_size // 2
        
        # 对张量进行padding
        pred_padded = F.pad(pred, (pad_size, pad_size, pad_size, pad_size), mode='constant', value=0)
        target_padded = F.pad(target, (pad_size, pad_size, pad_size, pad_size), mode='constant', value=0)
        
        LS_loss_list = [] # [B]
        # TODO 后期考虑怎么写整个batch 空间和时间的trade off
        for b in range(B):
            # 找到target中值为1的位置
            positions = torch.nonzero(target[b] == 1)  # [N, 2], N是值为1的点的数量
            
            if len(positions) == 0:
                continue
                
            # 为所有位置一次性提取patches
            y = positions[:, 0]  # [N]
            x = positions[:, 1]  # [N]
            N = y.shape[0]
            # 在padded张量中的位置
            y_pad = y + pad_size
            x_pad = x + pad_size
            
            # 创建用于提取patch的偏移量
            y_offsets = torch.arange(-pad_size, pad_size + 1, device=pred.device)
            x_offsets = torch.arange(-pad_size, pad_size + 1, device=pred.device)
        
            # 扩展维度以便广播
            y_indices = (y_pad[:, None, None] + y_offsets[None, :, None]).long()  # [N, patch_size, 1]
            x_indices = (x_pad[:, None, None] + x_offsets[None, None, :]).long()  # [N, 1, patch_size]
            
            # 提取所有patches [N, patch_size, patch_size]
            pred_patches = pred_padded[b, y_indices, x_indices]
            target_patches = target_padded[b, y_indices, x_indices]

            M_pos = torch.sum(target_patches == 1, dim=(1,2))
            center_values = pred_patches[:, pad_size, pad_size] # N 
            # continuity loss yji=1 参与计算 单个 batch 中 所有patch的操作一致 点乘 减中点值 平方 除1个数 求和
            continuity_loss = torch.sum(torch.pow((pred_patches - center_values[:, None, None]) * target_patches, 2), dim=(1,2)) / M_pos # N个patch的损失

            # edge loss: 只有yij=0的地方参与运算
            inverse_target_patches = 1 - target_patches
            edge_loss = torch.sum(1 - torch.pow((pred_patches - center_values[:, None, None]) * inverse_target_patches, 2), dim=(1,2)) / (patch_size * patch_size - M_pos) # N个patch的损失
            alpha = 0.5
            LS_loss_list.append(torch.mean(alpha * (continuity_loss + edge_loss)))
        
        # 统计batch的损失
        LS_loss = torch.mean(torch.stack(LS_loss_list))
        return LS_loss
