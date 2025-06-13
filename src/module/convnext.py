from typing import Tuple
from dataclasses import dataclass
from einops import rearrange

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.module.layer import AttentiveStatPool, ChannelWiseCorrelationPooling
from timm.models.layers import DropPath, trunc_normal_


class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x

class Block(nn.Module):
    r""" ConvNeXt Block. There are two equivalent implementations:
    (1) DwConv -> LayerNorm (channels_first) -> 1x1 Conv -> GELU -> 1x1 Conv; all in (N, C, H, W)
    (2) DwConv -> Permute to (N, H, W, C); LayerNorm (channels_last) -> Linear -> GELU -> Linear; Permute back
    We use (2) as we find it slightly faster in PyTorch
    
    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
    """
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim) # depthwise conv
        # self.norm = LayerNorm(dim, eps=1e-6)
        self.norm = nn.BatchNorm2d(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim) # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), 
                                    requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = x.permute(0, 2, 3, 1) # (N, C, H, W) -> (N, H, W, C)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2) # (N, H, W, C) -> (N, C, H, W)

        x = input + self.drop_path(x)
        return x

@dataclass
class ConvNextModuleConfig:
    convnext_n_mels: int = 80
    convnext_depths: Tuple[int] = (3, 3, 9, 3)
    convnext_dims: Tuple[int] = (96, 192, 384, 768)
    convnext_drop_path_rate: float = 0.
    convnext_layer_scale_init_value: float = 1e-6
    convnext_pooling: str = 'CWC'
    convnext_embedding_dim: int = 512

class ConvNextModule(nn.Module):
    r""" ConvNeXt
        A PyTorch impl of : `A ConvNet for the 2020s`  -
          https://arxiv.org/pdf/2201.03545.pdf
    Args:
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
        head_init_scale (float): Init scaling value for classifier weights and biases. Default: 1.
    """
    def __init__(
        self,
        cfg: ConvNextModuleConfig
    ):
        super().__init__()

        self.downsample_layers = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
        stem = nn.Sequential(
            nn.Conv2d(1, cfg.convnext_dims[0], kernel_size=3, stride=1, padding=1),
            # LayerNorm(cfg.convnext_dims[0], eps=1e-6, data_format="channels_first")
            nn.BatchNorm2d(cfg.convnext_dims[0], eps=1e-6)
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                    # LayerNorm(cfg.convnext_dims[i], eps=1e-6, data_format="channels_first"),
                    nn.BatchNorm2d(cfg.convnext_dims[i], eps=1e-6),
                    nn.Conv2d(cfg.convnext_dims[i], cfg.convnext_dims[i+1], 
                        kernel_size=3, stride=2, padding=1),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList() # 4 feature resolution stages, each consisting of multiple residual blocks
        dp_rates=[x.item() for x in torch.linspace(0, cfg.convnext_drop_path_rate, sum(cfg.convnext_depths))] 
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[Block(dim=cfg.convnext_dims[i], drop_path=dp_rates[cur + j], 
                layer_scale_init_value=cfg.convnext_layer_scale_init_value) for j in range(cfg.convnext_depths[i])]
            )
            self.stages.append(stage)
            cur += cfg.convnext_depths[i]

        # self.norm = nn.LayerNorm(cfg.convnext_dims[-1], eps=1e-6) # final norm layer
        self.norm = nn.BatchNorm2d(cfg.convnext_dims[-1], eps=1e-6)
        self.pooling_type = cfg.convnext_pooling
        if cfg.convnext_pooling == 'CWC':
            outmap_size = int(cfg.convnext_n_mels/8)
            self.pooling = ChannelWiseCorrelationPooling(cfg.convnext_dims[-1], 64, outmap_size, 2)
            out_dim = int(int(outmap_size/2) * 64 * (64-1)/2)
        elif cfg.convnext_pooling == 'ASP':
            outmap_size = int(cfg.convnext_n_mels/8)
            self.pooling = AttentiveStatPool(
                cfg.convnext_dims[-1] * outmap_size
            )
            out_dim = cfg.convnext_dims[-1] * outmap_size * 2
        else:
            raise ValueError(f'invalid pooling type: {self.pooling_type}')
        self.fc = nn.Linear(out_dim, cfg.convnext_embedding_dim)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        x = self.norm(x)
        if self.pooling_type == 'CWC':
            x = self.fc(self.pooling(x))
        elif self.pooling_type == 'ASP':
            x = self.fc(self.pooling(rearrange(x, 'B C H W -> B (C H) W')))
        return x 

ConvNext_config_map = {
    'tiny': [[3, 3, 9, 3], [96, 192, 384, 768]],
    'small': [[3, 3, 27, 3], [96, 192, 384, 768]],
    'base': [[3, 3, 27, 3], [128, 256, 512, 1024]],
    'large': [[3, 3, 27, 3], [192, 384, 768, 1536]],
    'xlarge': [[3, 3, 27, 3], [256, 512, 1024, 2048]]
}

def get_convnext(cfg: ConvNextModuleConfig):
    cfg.convnext_depths = ConvNext_config_map[cfg.encoder_version][0]
    cfg.convnext_dims = ConvNext_config_map[cfg.encoder_version][1]
    return ConvNextModule(cfg)