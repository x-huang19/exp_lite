import math
from typing import Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn


def conv1x1(in_planes, out_planes, stride=1):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride,
                     padding=0, bias=False)

def conv3x3(in_planes, out_planes, stride=1):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)

class Res2Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None, baseWidth=7, scale=8):
        super().__init__()
        width = int(math.floor(planes*(baseWidth/16.0)))
        self.conv1 = conv1x1(inplanes, width*scale, stride)
        self.bn1 = nn.BatchNorm2d(width*scale)
        
        self.nums = scale -1
        convs=[]
        bns=[]
        for i in range(self.nums):
            convs.append(conv3x3(width,width))
            bns.append(nn.BatchNorm2d(width))
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv3 = conv1x1(width*scale,planes*self.expansion)
        self.bn3 = nn.BatchNorm2d(planes*self.expansion)
        self.downsample = downsample
        self.stride = stride
        self.width = width
        self.scale = scale

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        spx = torch.split(out,self.width,1)
        for i in range(self.nums):
            if i==0:
                sp = spx[i]
            else:
                sp = sp + spx[i]
            sp = self.convs[i](sp)
            sp = self.relu(self.bns[i](sp))
            if i==0:
                out = sp
            else:
                out = torch.cat((out,sp),1)
        
        out = torch.cat((out,spx[self.nums]),1)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

@dataclass
class Res2NetModuleConfig:
    res2net_n_mels: int = 80
    res2net_layers: Tuple[int] = (3, 4, 6, 3)
    res2net_channels: int = 32
    res2net_width: int = 7
    res2net_scale: int = 8
    res2net_pooling: str = 'ASP'
    res2net_embedding_dim: int = 256


class Res2NetModule(nn.Module):
    def __init__(
        self, 
        cfg: Res2NetModuleConfig
    ):
        super().__init__()
        self.layers = cfg.res2net_layers
        self.inplanes = cfg.res2net_channels
        self.basic_width = cfg.res2net_width
        self.scale = cfg.res2net_scale
        self.embedding_size = cfg.res2net_embedding_dim
        self.c = cfg.res2net_channels    #resnet初始化通道
        self.pooling = cfg.res2net_pooling

        self.conv1 = nn.Conv2d(1, self.c, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.c)
        self.relu = nn.ReLU()
        self.layer1 = self._make_layer(Res2Bottleneck, self.c, self.layers[0], stride=1)
        self.layer2 = self._make_layer(Res2Bottleneck, self.c*2, self.layers[1], stride=2)
        self.layer3 = self._make_layer(Res2Bottleneck, self.c*4, self.layers[2], stride=2)
        self.layer4 = self._make_layer(Res2Bottleneck, self.c*8, self.layers[3], stride=2)

        outmap_size = int(cfg.res2net_n_mels/8)
        self.attention = nn.Sequential(
            nn.Conv1d(self.c*8 * outmap_size * 4, 128, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, self.c*8 * outmap_size * 4, kernel_size=1),
            nn.Softmax(dim=2),
            )

        if self.pooling == "SAP":
            out_dim = self.c*8 * outmap_size * 4
        elif self.pooling == "ASP":
            out_dim = self.c*8 * outmap_size * 2 * 4
        else:
            raise ValueError('Undefined encoder')
        self.fc = nn.Linear(out_dim, self.embedding_size)
        self.bn2 = nn.BatchNorm1d(cfg.res2net_embedding_dim)


        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                    
        
    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(
            block(self.inplanes, planes, stride, downsample, self.basic_width, self.scale)
        )
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        w = self.attention(x)

        if self.pooling == "SAP":
            x = torch.sum(x * w, dim=2)
        elif self.pooling == "ASP":
            mu = torch.sum(x * w, dim=2)
            sg = torch.sqrt(( torch.sum((x**2) * w, dim=2) - mu**2 ).clamp(min=1e-5))
            x = torch.cat((mu,sg),1)

        x = x.view(x.size()[0], -1)
        x = self.fc(x)
        embedding = self.bn2(x)
        return embedding
       