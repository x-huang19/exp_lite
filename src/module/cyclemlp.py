from dataclasses import dataclass
from typing import Tuple
from einops import rearrange
import torch
import torch.nn as nn

from timm.models.layers import DropPath, trunc_normal_

import math
from torch import Tensor
from torch.nn import init
from torch.nn.modules.utils import _pair
from torchvision.ops.deform_conv import deform_conv2d as deform_conv2d_tv

from src.module.layer import AttentiveStatPool


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class CycleFC(nn.Module):
    """
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,  # re-defined kernel_size, represent the spatial area of staircase FC
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ):
        super(CycleFC, self).__init__()

        if in_channels % groups != 0:
            raise ValueError('in_channels must be divisible by groups')
        if out_channels % groups != 0:
            raise ValueError('out_channels must be divisible by groups')
        if stride != 1:
            raise ValueError('stride must be 1')
        if padding != 0:
            raise ValueError('padding must be 0')

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.groups = groups

        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, 1, 1))  # kernel size == 1

        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)
        self.register_buffer('offset', self.gen_offset())

        self.reset_parameters()

    def reset_parameters(self) -> None:
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            init.uniform_(self.bias, -bound, bound)

    def gen_offset(self):
        """
        offset (Tensor[batch_size, 2 * offset_groups * kernel_height * kernel_width,
            out_height, out_width]): offsets to be applied for each position in the
            convolution kernel.
        """
        offset = torch.empty(1, self.in_channels*2, 1, 1)
        start_idx = (self.kernel_size[0] * self.kernel_size[1]) // 2
        assert self.kernel_size[0] == 1 or self.kernel_size[1] == 1, self.kernel_size
        for i in range(self.in_channels):
            if self.kernel_size[0] == 1:
                offset[0, 2 * i + 0, 0, 0] = 0
                offset[0, 2 * i + 1, 0, 0] = (i + start_idx) % self.kernel_size[1] - (self.kernel_size[1] // 2)
            else:
                offset[0, 2 * i + 0, 0, 0] = (i + start_idx) % self.kernel_size[0] - (self.kernel_size[0] // 2)
                offset[0, 2 * i + 1, 0, 0] = 0
        return offset

    def forward(self, input: Tensor) -> Tensor:
        """
        Args:
            input (Tensor[batch_size, in_channels, in_height, in_width]): input tensor
        """
        B, C, H, W = input.size()
        return deform_conv2d_tv(input, self.offset.expand(B, -1, H, W), self.weight, self.bias, stride=self.stride,
                                padding=self.padding, dilation=self.dilation)

    def extra_repr(self) -> str:
        s = self.__class__.__name__ + '('
        s += '{in_channels}'
        s += ', {out_channels}'
        s += ', kernel_size={kernel_size}'
        s += ', stride={stride}'
        s += ', padding={padding}' if self.padding != (0, 0) else ''
        s += ', dilation={dilation}' if self.dilation != (1, 1) else ''
        s += ', groups={groups}' if self.groups != 1 else ''
        s += ', bias=False' if self.bias is None else ''
        s += ')'
        return s.format(**self.__dict__)


class CycleMLP(nn.Module):
    def __init__(self, dim, qkv_bias=False, proj_drop=0.):
        super().__init__()
        self.mlp_c = nn.Linear(dim, dim, bias=qkv_bias)

        self.sfc_h = CycleFC(dim, dim, (1, 3), 1, 0)
        self.sfc_w = CycleFC(dim, dim, (3, 1), 1, 0)

        self.reweight = Mlp(dim, dim // 4, dim * 3)

        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, H, W, C = x.shape
        h = self.sfc_h(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        w = self.sfc_w(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        c = self.mlp_c(x)

        a = (h + w + c).permute(0, 3, 1, 2).flatten(2).mean(2)
        a = self.reweight(a).reshape(B, C, 3).permute(2, 0, 1).softmax(dim=0).unsqueeze(2).unsqueeze(2)

        x = h * a[0] + w * a[1] + c * a[2]

        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class CycleBlock(nn.Module):

    def __init__(self, dim, mlp_ratio=4., qkv_bias=False,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, skip_lam=1.0, mlp_fn=CycleMLP):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = mlp_fn(dim, qkv_bias=qkv_bias)

        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer)
        self.skip_lam = skip_lam

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x))) / self.skip_lam
        x = x + self.drop_path(self.mlp(self.norm2(x))) / self.skip_lam
        return x

class Downsample(nn.Module):
    """ Downsample transition stage
    """
    def __init__(self, in_embed_dim, out_embed_dim):
        super().__init__()
        self.proj = nn.Conv2d(in_embed_dim, out_embed_dim, kernel_size=(3, 3), stride=(2, 2), padding=1)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        x = self.proj(x)  # B, C, H, W
        x = x.permute(0, 2, 3, 1)
        return x

@dataclass
class CycleMlpModuleConfig:
    cycle_mlp_version: str = 'b1'
    cycle_mlp_layers: Tuple[int] = (2, 2, 4, 2)
    cycle_mlp_embed_dims: Tuple[int] = (64, 128, 320, 512)
    cycle_mlp_mlp_ratios: Tuple[int] = (4, 4, 4, 4)
    cycle_mlp_skip_lam: float = 1.0
    cycle_mlp_qkv_bias: bool = False
    cycle_mlp_drop_path_rate: float = 0.1
    cycle_mlp_pooling: str = 'ASP'
    cycle_mlp_n_mels: int = 80
    cycle_mlp_embedding_dim: int = 512
    

class CycleMlpModule(nn.Module):
    """ CycleMLP Network """
    def __init__(
        self, 
        cfg: CycleMlpModuleConfig
    ):

        super().__init__()
        self.layers = cfg.cycle_mlp_layers
        self.embed_dims = cfg.cycle_mlp_embed_dims
        self.mlp_ratios = cfg.cycle_mlp_mlp_ratios
        self.qkv_bias = cfg.cycle_mlp_qkv_bias
        self.drop_path_rate = cfg.cycle_mlp_drop_path_rate
        self.skip_lam = cfg.cycle_mlp_skip_lam

        self.conv1 = nn.Conv2d(1, self.embed_dims[0], kernel_size=3, stride=1, padding=1)
        self.act = nn.GELU()
        self.bn1 = nn.BatchNorm2d(self.embed_dims[0])

        self.blocks = nn.ModuleList(
            self.make_layer(i) for i in range(len(self.layers))
        )

        # self.pooling_type = cfg.cycle_mlp_pooling
        # if self.pooling_type == 'ASP':
        #     self.pooling = AttentiveStatPool(self.embed_dims[-1])
        # else:
        #     raise ValueError(f'invalid pooling type: {self.pooling_type}')
        # self.fc = nn.Linear(self.embed_dims[-1] * 2, cfg.cycle_mlp_embedding_dim)

        self.apply(self.init_weights)

    def make_layer(self, index):
        blocks = []
        if index != 0:
            blocks.append(
                Downsample(self.embed_dims[index-1], self.embed_dims[index])
            )
        for block_idx in range(self.layers[index]):
            block_dpr = self.drop_path_rate * \
                (block_idx + sum(self.layers[:index])) \
                / (sum(self.layers) - 1)
            blocks.append(
                CycleBlock(
                    self.embed_dims[index], 
                    mlp_ratio=self.mlp_ratios[index],
                    qkv_bias=self.qkv_bias, 
                    drop_path=block_dpr,
                    skip_lam=self.skip_lam,
                    mlp_fn=CycleMLP)
            )

        return nn.Sequential(*blocks)

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, CycleFC):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: (B, 1, H, W)
        x = self.bn1(self.act(self.conv1(x)))
        x = rearrange(x, 'B C H W -> B H W C')
        for block in self.blocks:
            x = block(x)
        # if self.pooling_type == 'ASP':
        #     x = self.pooling(rearrange(x, 'B H W C -> B C (H W)'))
        # embedding = self.fc(x)
        embedding = torch.einsum('BHWC->BC', x)
        return embedding

cycle_mlp_config = {
    'b1': [[2, 2, 4, 2], [4, 4, 4, 4], [64, 128, 320, 512]],
    'b2': [[2, 3, 10, 3], [4, 4, 4, 4], [64, 128, 320, 512]],
    'b3': [[3, 4, 18, 3], [8, 8, 4, 4], [64, 128, 320, 512]],
    'b4': [[3, 8, 27, 3], [8, 8, 4, 4], [64, 128, 320, 512]],
    'b5': [[3, 4, 24, 3], [4, 4, 4, 4], [96, 192, 384, 768]],
}

def get_cycle_mlp(cfg: CycleMlpModuleConfig):
    if cfg.cycle_mlp_version in ['b1', 'b2', 'b3', 'b4', 'b5']:
        k1, k2, k3 = cycle_mlp_config[cfg.cycle_mlp_version]
        cfg.cycle_mlp_layers = k1
        cfg.cycle_mlp_mlp_ratios = k2
        cfg.cycle_mlp_embed_dims = k3
    return CycleMlpModule(cfg)

