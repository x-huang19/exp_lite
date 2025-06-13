import math
from typing import Tuple
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from src.module.layer import AttentiveStatPool


def conv1x1(in_planes, out_planes, stride=1):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride,
                     padding=0, bias=False)

def conv3x3(in_planes, out_planes, stride=1):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)

class LayerNormalization(nn.Module):
    def __init__(self, d_hid, eps=1e-6):
        super(LayerNormalization, self).__init__()
        #self.gamma = nn.Parameter(torch.ones(d_hid))
        #self.beta = nn.Parameter(torch.zeros(d_hid))
        self.eps = eps

    def forward(self, z):
        mean = z.mean(dim=(-1,-2), keepdim=True,)
        std = z.std(dim=(-1,-2), keepdim=True,)
        ln_out = (z - mean) / (std + self.eps)

        return ln_out

class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k, dropout=.1):
        super(ScaledDotProductAttention, self).__init__()
        self.scale_factor = np.sqrt(d_k)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, attn_mask=None):
        # q: [b_size x n_heads x len_q x d_k]
        # k: [b_size x n_heads x len_k x d_k]
        # v: [b_size x n_heads x len_v x d_v] note: (len_k == len_v)

        # attn: [b_size x in_chan x len_q x len_k]
        scores = torch.matmul(q, k.transpose(-1, -2)) / self.scale_factor
        if attn_mask is not None:
            assert attn_mask.size() == scores.size()
            scores.masked_fill_(attn_mask, -1e9)
        attn = self.dropout(self.softmax(scores))

        # outputs: [b_size x in_chan x len_q x d_v]
        context = torch.matmul(attn, v)

        # print('684 attn.shape = ' + str(attn.shape))
        # print('684 context.shape = ' + str(context.shape))

        return context, attn

class _AttentionModule(nn.Module):
    def __init__(self, d_k, d_v, in_ch, feat_dim, dropout):
        super(_AttentionModule, self).__init__()
        self.d_k = d_k
        self.d_v = d_v
        self.in_ch = in_ch
        self.feat_dim = feat_dim
        
        self.w_q = nn.Conv2d(self.in_ch, self.in_ch*self.d_k, kernel_size=(1,self.feat_dim), groups = self.in_ch, padding=(0,0))
        self.w_k = nn.Conv2d(self.in_ch, self.in_ch*self.d_k, kernel_size=(1,self.feat_dim), groups = self.in_ch, padding=(0,0))
        self.w_v = nn.Conv2d(self.in_ch, self.in_ch*self.d_k, kernel_size=(1,self.feat_dim), groups = self.in_ch, padding=(0,0))

        self.attention = ScaledDotProductAttention(d_k, dropout)

    def forward(self, q, k, v, attn_mask):
        b_size = q.size(0)

        # q_s: [b_size x in_chan x len_q x d_k]
        q_s = self.w_q(q).view(b_size,self.in_ch, self.d_k, -1).transpose(-1,-2)
        k_s = self.w_k(k).view(b_size,self.in_ch, self.d_k, -1).transpose(-1,-2)
        v_s = self.w_v(v).view(b_size,self.in_ch, self.d_v, -1).transpose(-1,-2)

        context, attn = self.attention(q_s, k_s, v_s)

        return context, attn

class AttentionModule(nn.Module):
    def __init__(self, d_k, d_v, in_ch, feat_dim, dropout):
        super().__init__()

        self.multihead_attn = _AttentionModule(d_k, d_v, in_ch, feat_dim, dropout)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = LayerNormalization(feat_dim)

    def forward(self, q, k, v, attn_mask):
        residual = q
        context, attn = self.multihead_attn(q, k, v, attn_mask=attn_mask)
        output = self.dropout(context)

        out = self.layer_norm(residual + output)
        return out, attn

class BasicBlock_HSresnet(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None,baseWidth=7,scale=8):
        super(BasicBlock_HSresnet, self).__init__()
        # ini 版本直接将1.5换成1.0， s=8的情况设置1.5
        group_width = int(math.floor(planes//scale * 1.5))
        width = group_width * scale

        self.conv1 = conv1x1(inplanes, width, stride)
        self.bn1 = nn.BatchNorm2d(width)
        
        self.nums = scale -1
        convs=[]
        bns=[]
        in_ch = width
        self.s = scale
        s = self.s
        in_ch, in_ch_last = (in_ch // s, in_ch // s) if in_ch % s == 0 else (in_ch // s + 1, in_ch % s)
        
        for i in range(self.nums):
            if i == 0:
                i_in_ch = in_ch
                acc_ch = i_in_ch//2
            else:
                i_in_ch = in_ch + acc_ch
                acc_ch = i_in_ch//2
            convs.append(conv3x3(i_in_ch,i_in_ch))
            bns.append(nn.BatchNorm2d(i_in_ch))
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv3 = conv1x1(width,planes*self.expansion)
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
        #print("conv1.shape = " + str(out.shape) + '\n')

        spx = list(out.chunk(chunks=self.s, dim=1))
        # for ii in spx:
        #     print(ii.shape)
        # # print('spx len is :' + str(len(spx)) + '\n')
        out_y = spx[self.nums]
        for i in range(self.nums):
            y = self.convs[i](spx[i])
            y = self.relu(self.bns[i](y))
            if i == (self.nums-1):
                out_y = torch.cat((out_y,y),1)
            else:
                y1,y2 = y.chunk(chunks=2, dim=1)
                out_y = torch.cat((out_y,y1),1)
                spx[i+1]=torch.cat((spx[i+1],y2),1)
        
        #print("out_y.shape = " + str(out_y.shape) + '\n')
        out = self.conv3(out_y)
        out = self.bn3(out)
        #print("conv3.shape = " + str(out.shape) + '\n')

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

@dataclass
class HsResNetModuleConfig:
    hsresnet_feat_dim: int = 80
    hsresnet_embedding_size: int = 512
    hsresnet_channel_num: int = 32
    hsresnet_base_width: int = 7
    hsresnet_scale: int = 8
    hsresnet_layers: Tuple[int] = (3, 4, 6, 3)
    hsresnet_pooling: str = 'ASP'

class HsResNetModule(nn.Module):
    def __init__(
        self,
        cfg: HsResNetModuleConfig
    ):
        super().__init__()

        self.layers = cfg.hsresnet_layers
        self.inplanes = cfg.hsresnet_channel_num
        self.embedding_size = cfg.hsresnet_embedding_size
        self.c = cfg.hsresnet_channel_num    #resnet初始化通道
		
        self.baseWidth = cfg.hsresnet_base_width
        self.scale = cfg.hsresnet_scale

        self.conv1 = nn.Conv2d(1, self.c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.c)
        self.relu = nn.ReLU()
        self.layer1 = self._make_layer(BasicBlock_HSresnet, self.c, self.layers[0], stride=1)
        self.layer2 = self._make_layer(BasicBlock_HSresnet, self.c*2, self.layers[1], stride=2)
        self.layer3 = self._make_layer(BasicBlock_HSresnet, self.c*4, self.layers[2], stride=2)
        self.layer4 = self._make_layer(BasicBlock_HSresnet, self.c*8, self.layers
        [3], stride=2)

        outmap_size = int(cfg.hsresnet_feat_dim/8)
        self.pool = AttentiveStatPool(self.c*8*outmap_size*4, sb_version=True)
        self.fc = nn.Linear(self.c*8*outmap_size*2*4, self.embedding_size)
        self.bn2 = nn.BatchNorm1d(cfg.hsresnet_embedding_size)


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
        layers.append(block(self.inplanes, planes, stride, downsample,self.baseWidth,self.scale))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, 1, None,self.baseWidth,self.scale))

        return nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        x = self.pool(x)
        x = self.fc(x)
        embedding = self.bn2(x)
        return embedding

def conv1551(in_planes, out_planes, stride=1):
    return nn.ModuleList([nn.Conv2d(in_planes, out_planes, kernel_size=(1,5), stride=stride,
                            padding=(0,2), bias=False),
            nn.Conv2d(in_planes, out_planes, kernel_size=(5,1), stride=stride,
                            padding=(2,0), bias=False)])

class BasicBlock_HScross(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, scale=8):
        super().__init__()
        # ini 版本直接将1.5换成1.0， s=8的情况设置1.5
        group_width = int(math.floor(planes//scale * 2.0))
        width = group_width * scale

        self.conv1 = conv1x1(inplanes, width, stride)
        self.bn1 = nn.BatchNorm2d(width)

        self.nums = scale -1
        convs=[]
        bns=[]
        in_ch = width
        self.s = scale
        s = self.s
        in_ch, in_ch_last = (in_ch // s, in_ch // s) if in_ch % s == 0 else (in_ch // s + 1, in_ch % s)

        for i in range(self.nums):
            if i == 0:
                i_in_ch = in_ch
                acc_ch = i_in_ch//2
            else:
                i_in_ch = in_ch + acc_ch
                acc_ch = i_in_ch//2
            convs.append(conv1551(i_in_ch,i_in_ch))
            bns.append(nn.BatchNorm2d(i_in_ch))
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)
        self.relu = nn.ReLU(inplace=True)

        self.conv3 = conv1x1(width,planes*self.expansion)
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
        # print("conv1.shape = " + str(out.shape) + '\n')

        spx = list(out.chunk(chunks=self.s, dim=1))

        out_y = spx[self.nums]
        for i in range(self.nums):
            y = self.convs[i][0](spx[i]) + self.convs[i][1](spx[i])
            y = self.relu(self.bns[i](y))
            if i == (self.nums-1):
                out_y = torch.cat((out_y,y),1)
            else:
                y1,y2 = y.chunk(chunks=2, dim=1)
                out_y = torch.cat((out_y,y1),1)
                spx[i+1]=torch.cat((spx[i+1],y2),1)

        # print("out_y.shape = " + str(out_y.shape) + '\n')
        out = self.conv3(out_y)
        out = self.bn3(out)
        # print("conv3.shape = " + str(out.shape) + '\n')

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

@dataclass
class HsResNetDssaModuleConfig(HsResNetModuleConfig):
    pass

class HsResNetDssaModule(nn.Module):

    def __init__(
        self,
        cfg: HsResNetDssaModuleConfig
    ):
        self.layers = cfg.hsresnet_layers
        self.inplanes = cfg.hsresnet_channel_num
        self.embedding_size = cfg.hsresnet_embedding_size
        self.c = cfg.hsresnet_channel_num    #resnet初始化通道
        self.feat_dim = cfg.hsresnet_feat_dim
        super().__init__()

        self.conv1 = nn.Conv2d(1, self.c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.c)
        self.relu = nn.ReLU()
        self.f_d = self.feat_dim//4
        self.d_k = self.f_d
        self.d_v = self.f_d

        # self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(BasicBlock_HScross, self.c, self.layers[0], stride=1)
        self.layer2 = self._make_layer(BasicBlock_HScross, self.c*2, self.layers[1], stride=2)
        self.layer3 = self._make_layer(BasicBlock_HScross, self.c*4, self.layers[2], stride=2)
        self.dssa = AttentionModule(self.d_k, self.d_v, self.c*4*4, self.f_d, 0.3)
        self.layer4 = self._make_layer(BasicBlock_HScross, self.c*8, self.layers[3], stride=2)

        self.attention = AttentiveStatPool(10 * self.c*8 * 4)

        self.fc = nn.Linear(10*self.c*8*4 * 2, self.embedding_size)
        self.bn2 = nn.BatchNorm1d(cfg.hsresnet_embedding_size)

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
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x, _ = self.dssa(x, x, x, None)
        x = self.layer4(x)
        x = x.transpose(2, 3).flatten(1, 2)
        x = self.attention(x)
        x = self.fc(x)
        x = self.bn2(x)
        return x
 