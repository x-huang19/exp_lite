from typing import Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn

from einops import rearrange

from src.module.layer import AttentiveStatPool, MultiQueryMultiHeadAttentionPooling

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

class SeBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, reduction=8):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.se = SeLayer(planes, reduction)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.relu(out)
        out = self.bn1(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)
        return out

@dataclass
class ResNetSeModuleConfig:
    resnet_se_layers: Tuple[int] = (3, 4, 6, 3)
    resnet_se_num_filters: Tuple[int] = (32, 64, 128, 256)
    resnet_se_nOut: int = 256
    resnet_se_encoder_type: str = 'SAP'
    resnet_se_n_mels: int = 80

class ResNetSeV1Module(nn.Module):
    def __init__(self, 
        cfg: ResNetSeModuleConfig,
    ):
        super().__init__()

        print('Embedding size is %d, encoder %s.'%(cfg.resnet_se_nOut, cfg.resnet_se_encoder_type))
        
        self.inplanes   = cfg.resnet_se_num_filters[0]
        self.encoder_type = cfg.resnet_se_encoder_type
        self.n_mels     = cfg.resnet_se_n_mels

        self.conv1 = nn.Conv2d(1, cfg.resnet_se_num_filters[0] , kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(cfg.resnet_se_num_filters[0])

        self.layer1 = self._make_layer(SeBasicBlock, cfg.resnet_se_num_filters[0], cfg.resnet_se_layers[0])
        self.layer2 = self._make_layer(SeBasicBlock, cfg.resnet_se_num_filters[1], cfg.resnet_se_layers[1], stride=(2, 2))
        self.layer3 = self._make_layer(SeBasicBlock, cfg.resnet_se_num_filters[2], cfg.resnet_se_layers[2], stride=(2, 2))
        self.layer4 = self._make_layer(SeBasicBlock, cfg.resnet_se_num_filters[3], cfg.resnet_se_layers[3], stride=(2, 2))

        outmap_size = int(self.n_mels/8)

        self.attention = nn.Sequential(
            nn.Conv1d(cfg.resnet_se_num_filters[3] * outmap_size, 128, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, cfg.resnet_se_num_filters[3] * outmap_size, kernel_size=1),
            nn.Softmax(dim=2),
            )

        if self.encoder_type == "SAP":
            out_dim = cfg.resnet_se_num_filters[3] * outmap_size
        elif self.encoder_type == "ASP":
            out_dim = cfg.resnet_se_num_filters[3] * outmap_size * 2
        else:
            raise ValueError('Undefined encoder')

        self.fc = nn.Linear(out_dim, cfg.resnet_se_nOut)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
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
        x = self.relu(x)
        x = self.bn1(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = x.reshape(x.shape[0], -1, x.shape[-1])
        w = self.attention(x)

        if self.encoder_type == "SAP":
            x = torch.sum(x * w, dim=2)
        elif self.encoder_type == "ASP":
            mu = torch.sum(x * w, dim=2)
            sg = torch.sqrt(( torch.sum((x**2) * w, dim=2) - mu**2 ).clamp(min=1e-5))
            x = torch.cat((mu,sg),1)

        x = x.view(x.size()[0], -1)
        x = self.fc(x)

        return x

class BasicBlockV2(nn.Module):
    expansion = 1 
    
    def __init__(self, inplanes, planes, stride=1, downsample=None, reduction=8):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.relu(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        return out

class SeBasicBlockV2(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, reduction=8):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)        
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.se = SeLayer(planes, reduction)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.relu(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.se(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        return out

class ChannelWiseCorrelationPooling(nn.Module):
    def __init__(self, inplanes, planes=64, map_out=8, f_r=2):
        super().__init__()
        self.f_r = f_r
        self.planes = planes
        self.dropout = nn.Dropout2d(p=0.25)
        self.L = nn.Parameter(
            torch.randn(map_out // f_r, inplanes, planes).type(torch.FloatTensor)
        ) #f x c x c'
        nn.init.xavier_normal_(self.L)
        index_matrix = torch.triu(torch.ones(planes,planes),diagonal=1)
        self.index_matrix_flatten = torch.where(
            torch.flatten(index_matrix) == 1)[0].clone().detach().requires_grad_(False)
        
    def forward(self, x):
        b, c, f, t = x.size()
        x = self.dropout(x)
        x = rearrange(x, 'b c (f p) t -> b f (p t) c', p = self.f_r)
        x = torch.matmul(x, self.L) # b x f x t x c'
        x_mat = rearrange(x, 'b f t c -> b f c t')
        x_mean = torch.mean(x_mat, dim=-1, keepdim=True)
        x_std = torch.std(x_mat, dim=-1, keepdim=True).clamp(min=1e-5)
        x_mat = (x_mat - x_mean) / x_std
        x = rearrange(x_mat, 'b f t c -> b f c t')
        out = torch.triu(torch.matmul(x_mat,x)/(t*self.f_r),diagonal=1)
        out = torch.flatten(out, start_dim=2)[:,:,self.index_matrix_flatten]
        out = torch.flatten(out, start_dim=1)
        return out

class ResNetSeV2Module(nn.Module):
    def __init__(
        self,
        cfg: ResNetSeModuleConfig
    ): 
        super().__init__()
        print(f'Embedding size is {cfg.resnet_se_nOut}, encoder {cfg.resnet_se_encoder_type}.')
        
        self.inplanes   = cfg.resnet_se_num_filters[0]
        self.encoder_type = cfg.resnet_se_encoder_type
        self.n_mels     = cfg.resnet_se_n_mels

        self.conv1 = nn.Conv2d(1, cfg.resnet_se_num_filters[0] , kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(cfg.resnet_se_num_filters[0])
        
        self.layer1 = self._make_layer(SeBasicBlockV2, cfg.resnet_se_num_filters[0], cfg.resnet_se_layers[0])
        self.layer2 = self._make_layer(SeBasicBlockV2, cfg.resnet_se_num_filters[1], cfg.resnet_se_layers[1], stride=(2, 2))
        self.layer3 = self._make_layer(BasicBlockV2, cfg.resnet_se_num_filters[2], cfg.resnet_se_layers[2], stride=(2, 2))
        self.layer4 = self._make_layer(BasicBlockV2, cfg.resnet_se_num_filters[3], cfg.resnet_se_layers[3], stride=(2, 2))
        outmap_size = int(self.n_mels/8)
        if self.encoder_type == "CWC":
            self.channel_pooling = ChannelWiseCorrelationPooling(cfg.resnet_se_num_filters[3], 64, outmap_size, 2)
        else:
            raise ValueError(f'invalid encoder type {self.encoder_type}')
        out_dim = int(int(outmap_size/2) * 64 * (64-1)/2)
        self.fc = nn.Linear(out_dim, cfg.resnet_se_nOut)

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
        x = self.relu(x)
        x = self.bn1(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.channel_pooling(x)
        x = x.view(x.size()[0], -1)
        x = self.fc(x)

        return x

class BasicConv(nn.Module):
    def __init__(
        self,
        in_planes,
        out_planes,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        relu=True,
        bn=True,
        bias=False,
    ):
        super().__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.bn = (
            nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True)
            if bn
            else nn.Identity()
        )
        self.relu = nn.ReLU() if relu else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class ZPool(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.cat(
            (torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1
        )

class AttentionGate(nn.Module):
    def __init__(self):
        super(AttentionGate, self).__init__()
        kernel_size = 7
        self.compress = ZPool()
        self.conv = BasicConv(
            2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2, relu=False
        )

    def forward(self, x):
        x_compress = self.compress(x)
        x_out = self.conv(x_compress)
        scale = torch.sigmoid_(x_out)
        return x * scale

class TripletAttention(nn.Module):
    def __init__(self, no_spatial=False):
        super(TripletAttention, self).__init__()
        self.cw = AttentionGate()
        self.hc = AttentionGate()
        self.no_spatial = no_spatial
        if not no_spatial:
            self.hw = AttentionGate()

    def forward(self, x):
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()
        x_out1 = self.cw(x_perm1)
        x_out11 = x_out1.permute(0, 2, 1, 3).contiguous()
        x_perm2 = x.permute(0, 3, 2, 1).contiguous()
        x_out2 = self.hc(x_perm2)
        x_out21 = x_out2.permute(0, 3, 2, 1).contiguous()
        if not self.no_spatial:
            x_out = self.hw(x)
            x_out = 1 / 3 * (x_out + x_out11 + x_out21)
        else:
            x_out = 1 / 2 * (x_out11 + x_out21)
        return x_out

class TaBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.se = TripletAttention()
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.relu(out)
        out = self.bn1(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)
        return out

class ResNetSeV3Module(nn.Module):
    def __init__(
        self,
        cfg: ResNetSeModuleConfig
    ):
        super().__init__()
        print(f'Embedding size is {cfg.resnet_se_nOut}, encoder {cfg.resnet_se_encoder_type}.')
        
        self.inplanes   = cfg.resnet_se_num_filters[0]
        self.encoder_type = cfg.resnet_se_encoder_type
        self.n_mels     = cfg.resnet_se_n_mels

        self.conv1 = nn.Conv2d(1, cfg.resnet_se_num_filters[0] , kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(cfg.resnet_se_num_filters[0])
        self.layer1 = self._make_layer(TaBasicBlock, cfg.resnet_se_num_filters[0], cfg.resnet_se_layers[0])
        self.layer2 = self._make_layer(TaBasicBlock, cfg.resnet_se_num_filters[1], cfg.resnet_se_layers[1], stride=(2, 2))
        self.layer3 = self._make_layer(TaBasicBlock, cfg.resnet_se_num_filters[2], cfg.resnet_se_layers[2], stride=(2, 2))
        self.layer4 = self._make_layer(TaBasicBlock, cfg.resnet_se_num_filters[3], cfg.resnet_se_layers[3], stride=(2, 2))

        outmap_size = int(self.n_mels/8)

        self.attention = nn.Sequential(
            nn.Conv1d(cfg.resnet_se_num_filters[3] * outmap_size, 128, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, cfg.resnet_se_num_filters[3] * outmap_size, kernel_size=1),
            nn.Softmax(dim=2),
            )

        if self.encoder_type == "SAP":
            out_dim = cfg.resnet_se_num_filters[3] * outmap_size
        elif self.encoder_type == "ASP":
            out_dim = cfg.resnet_se_num_filters[3] * outmap_size * 2
        else:
            raise ValueError('Undefined encoder')

        self.fc = nn.Linear(out_dim, cfg.resnet_se_nOut)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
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
        x = self.relu(x)
        x = self.bn1(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = x.reshape(x.shape[0], -1, x.shape[-1])
        w = self.attention(x)

        if self.encoder_type == "SAP":
            x = torch.sum(x * w, dim=2)
        elif self.encoder_type == "ASP":
            mu = torch.sum(x * w, dim=2)
            sg = torch.sqrt(( torch.sum((x**2) * w, dim=2) - mu**2 ).clamp(min=1e-5))
            x = torch.cat((mu,sg),1)

        x = x.view(x.size()[0], -1)
        x = self.fc(x)

        return x

class ResNetSeV4Module(nn.Module):
    def __init__(
        self,
        cfg: ResNetSeModuleConfig
    ):
        super().__init__()
        print(f'Embedding size is {cfg.resnet_se_nOut}, encoder {cfg.resnet_se_encoder_type}.')
        
        self.inplanes   = cfg.resnet_se_num_filters[0]
        self.encoder_type = cfg.resnet_se_encoder_type
        self.n_mels     = cfg.resnet_se_n_mels

        self.conv1 = nn.Conv2d(1, cfg.resnet_se_num_filters[0] , kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(cfg.resnet_se_num_filters[0])
        self.layer1 = self._make_layer(SeBasicBlock, cfg.resnet_se_num_filters[0], cfg.resnet_se_layers[0])
        self.layer2 = self._make_layer(SeBasicBlock, cfg.resnet_se_num_filters[1], cfg.resnet_se_layers[1], stride=(2, 2))
        self.layer3 = self._make_layer(SeBasicBlock, cfg.resnet_se_num_filters[2], cfg.resnet_se_layers[2], stride=(2, 2))
        self.layer4 = self._make_layer(SeBasicBlock, cfg.resnet_se_num_filters[3], cfg.resnet_se_layers[3], stride=(2, 2))
        n_mels = cfg.resnet_se_n_mels // 8
        if cfg.resnet_se_encoder_type == 'MHMQA':
            self.pooling = MultiQueryMultiHeadAttentionPooling(
                cfg.resnet_se_num_filters[3] * n_mels, 8, 4
            )
            out_dim = cfg.resnet_se_num_filters[3] * n_mels * 8
        else:
            raise ValueError(f'invalid pooling type: {cfg.resnet_se_encoder_type}')
        
        self.fc = nn.Linear(out_dim, cfg.resnet_se_nOut)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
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
        x = self.relu(x)
        x = self.bn1(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        B, C, H, T = x.shape
        x = self.pooling(x.reshape(B, -1, T).permute(0, 2, 1))
        x = self.fc(x)

        return x

class ResNetSeV5Module(nn.Module):
    def __init__(
        self,
        cfg: ResNetSeModuleConfig
    ):
        super().__init__()
        print(f'Embedding size is {cfg.resnet_se_nOut}, encoder {cfg.resnet_se_encoder_type}.')
        from src.module.cot_layer import CotBasicBlock
    
        self.inplanes   = cfg.resnet_se_num_filters[0]
        self.encoder_type = cfg.resnet_se_encoder_type
        self.n_mels     = cfg.resnet_se_n_mels
        
        self.conv1 = nn.Conv2d(1, cfg.resnet_se_num_filters[0] , kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(cfg.resnet_se_num_filters[0])
        self.layer1 = self._make_layer(CotBasicBlock, cfg.resnet_se_num_filters[0], cfg.resnet_se_layers[0])
        self.layer2 = self._make_layer(CotBasicBlock, cfg.resnet_se_num_filters[1], cfg.resnet_se_layers[1], stride=(2, 2))
        self.layer3 = self._make_layer(CotBasicBlock, cfg.resnet_se_num_filters[2], cfg.resnet_se_layers[2], stride=(2, 2))
        self.layer4 = self._make_layer(CotBasicBlock, cfg.resnet_se_num_filters[3], cfg.resnet_se_layers[3], stride=(2, 2))
        n_mels = cfg.resnet_se_n_mels // 8
        if cfg.resnet_se_encoder_type == 'ASP':
            self.pooling = AttentiveStatPool(
                cfg.resnet_se_num_filters[3] * n_mels, 1
            )
            out_dim = cfg.resnet_se_num_filters[3] * n_mels * 2
        else:
            raise ValueError(f'invalid pooling type: {cfg.resnet_se_encoder_type}')
        
        self.fc = nn.Linear(out_dim, cfg.resnet_se_nOut)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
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
        x = self.relu(x)
        x = self.bn1(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = x.reshape(x.shape[0], -1, x.shape[-1])
        x = self.pooling(x)
        x = self.fc(x)
        return x

def get_resnet_se(cfg):
    if cfg.version == 1:
        return ResNetSeV1Module(cfg)
    elif cfg.version == 2:
        return ResNetSeV2Module(cfg)
    elif cfg.version == 3:
        return ResNetSeV3Module(cfg)
    elif cfg.version == 4:
        return ResNetSeV4Module(cfg)
    elif cfg.version == 5:
        return ResNetSeV5Module(cfg)
    else:
        raise ValueError(f'invalid version of rensetse: {cfg.version}')