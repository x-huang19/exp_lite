from math import ceil
from typing import Dict, Tuple, Optional, Union
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
# from src.module.layer import (AttentiveStatPool, ChannelWiseCorrelationPooling, FlattenLayer,
#                               MultiQueryMultiHeadAttentionPooling)
from src.module.conformer import Transpose
from src.module.swin_transformer import PatchMerging, SwinTransformerBlock, BasicLayer, PatchEmbed
import torch.nn.functional as F

def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)

def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

from functools import partial
from .FLDNet import (initial_block, BasicBlock, BasicBlockV2, BasicBlockSe,
    BasicBlockSeV2, Bottleneck, BottleneckSe, 
    BottleneckG, Bottle2neck, Bottle2neckB, Bottle2neckBSe,
    BottleneckDf, BottleneckDfCa)

BLOCK = Union[BasicBlock, BasicBlockV2, BasicBlockSe, 
    BasicBlockSeV2, Bottleneck, BottleneckSe, 
    BottleneckG, Bottle2neck, Bottle2neckB, Bottle2neckBSe,
    BottleneckDf, BottleneckDfCa
]

class CARAFE(nn.Module):
    """
    Pure PyTorch CARAFE upsampling module.
    Args:
        in_channels: input feature channels C
        scale: upsampling factor s (typically 2)
        up_kernel: reassembly kernel size k_up (typically 5)
        enc_kernel: kernel size for kernel prediction conv k_enc (typically 3)
        compressed_channels: C_m for channel compression; if None use C//4
    Input:
        x: (B, C, H, W)
    Output:
        y: (B, C, H*s, W*s)
    """

    def __init__(
        self,
        in_channels: int,
        scale: int = 2,
        up_kernel: int = 5,
        enc_kernel: int = 3,
        compressed_channels: Optional[int] = None,
    ):
        super().__init__()
        assert scale >= 1
        assert up_kernel % 2 == 1, "up_kernel should be odd for symmetric padding"
        assert enc_kernel % 2 == 1, "enc_kernel should be odd for symmetric padding"

        self.in_channels = in_channels
        self.scale = scale
        self.up_kernel = up_kernel
        self.enc_kernel = enc_kernel
        cm = max(1, in_channels // 4) ## TODO
        # Kernel prediction module
        self.comp = nn.Conv2d(in_channels, cm, kernel_size=1, stride=1, padding=0)
        # output channels: (k_up*k_up) * (s*s)
        self.enc = nn.Conv2d(
            cm,
            (up_kernel * up_kernel) * (scale * scale),
            kernel_size=enc_kernel,
            stride=1,
            padding=enc_kernel // 2,
        )

        # optional init: make kernels near-uniform at start
        nn.init.kaiming_normal_(self.comp.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.comp.bias)
        nn.init.kaiming_normal_(self.enc.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.enc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)
        """
        B, C, H, W = x.shape
        s = self.scale
        k = self.up_kernel

        # ---- 1) Kernel Prediction ----
        kernel_logits = self.enc(F.relu(self.comp(x), inplace=True))  # (B, k*k*s*s, H, W)

        # reshape to (B, s*s, k*k, H, W) then softmax over k*k
        kernel_logits = kernel_logits.view(B, s * s, k * k, H, W)
        kernel = F.softmax(kernel_logits, dim=2)  # normalize over k*k
        # (B, s*s, k*k, H, W)

        # ---- 2) Content-Aware Reassembly ----
        # extract kxk local patches from x
        # unfold -> (B, C*k*k, H*W) -> reshape -> (B, C, k*k, H, W)
        pad = k // 2
        patches = F.unfold(x, kernel_size=k, padding=pad, stride=1)  # (B, C*k*k, H*W)
        patches = patches.view(B, C, k * k, H, W)  # (B, C, k*k, H, W)

        # apply kernel weights:
        # want out: (B, C, s*s, H, W)
        # kernel:  (B, s*s, k*k, H, W)
        # patches: (B, C,   k*k, H, W)
        out = torch.einsum("bckhw,bnkhw->bcnhw", patches, kernel)  # (B, C, s*s, H, W)

        # pixel shuffle: (B, C, s*s, H, W) -> (B, C, H*s, W*s)
        out = out.view(B, C, s, s, H, W)            # (B, C, s, s, H, W)
        out = out.permute(0, 1, 4, 2, 5, 3).contiguous()  # (B, C, H, s, W, s)
        out = out.view(B, C, H * s, W * s)

        return out


class _BilinearUpsampleTo(nn.Module):
    def __init__(self, align_corners: bool = False):
        super().__init__()
        self.align_corners = align_corners

    def forward(self, x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        return F.interpolate(x, size=size, mode='bilinear', align_corners=self.align_corners)


class _CarafeUpsampleTo(nn.Module):
    def __init__(
        self,
        in_channels: int,
        scales: Tuple[int, ...] = (2,),
        up_kernel: int = 5,
        enc_kernel: int = 3,
        compressed_channels: Optional[int] = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.scales = tuple(scales)
        self.ops = nn.ModuleDict(
            {
                str(scale): CARAFE(
                    in_channels=in_channels,
                    scale=scale,
                    up_kernel=up_kernel,
                    enc_kernel=enc_kernel,
                    compressed_channels=compressed_channels,
                )
                for scale in self.scales
            }
        )

    def forward(self, x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        target_h, target_w = int(size[0]), int(size[1])
        in_h, in_w = int(x.shape[-2]), int(x.shape[-1])

        if (target_h, target_w) == (in_h, in_w):
            return x

        if target_h % in_h != 0 or target_w % in_w != 0:
            raise ValueError(
                f"CARAFE upsample expects integer scale factor, got input {(in_h, in_w)} -> target {(target_h, target_w)}"
            )
        scale_h = target_h // in_h
        scale_w = target_w // in_w
        if scale_h != scale_w:
            raise ValueError(
                f"CARAFE upsample expects same scale on H/W, got input {(in_h, in_w)} -> target {(target_h, target_w)}"
            )

        key = str(scale_h)
        if key not in self.ops:
            raise ValueError(
                f"Unsupported CARAFE scale={scale_h} for in_channels={self.in_channels}; supported scales={self.scales}"
            )
        out = self.ops[key](x)
        if out.shape[-2:] != (target_h, target_w):
            raise RuntimeError(
                f"CARAFE produced unexpected size {tuple(out.shape[-2:])}, expected {(target_h, target_w)}"
            )
        return out


def _normalize_upsample_type(upsample_type: str) -> str:
    t = (upsample_type or "").strip().lower()
    if t in {"bilinear", "interp", "interpolate"}:
        return "bilinear"
    if t in {"carafe", "caraf"}:
        return "carafe"
    raise ValueError(f"Unknown upsampletype={upsample_type!r}; expected 'bilinear' or 'carafe'")


def _build_upsample_to(
    upsample_type: str,
    *,
    in_channels: int,
    scales: Tuple[int, ...],
    align_corners: bool = False,
    carafe_up_kernel: int = 5,
    carafe_enc_kernel: int = 3,
    carafe_compressed_channels: Optional[int] = None,
) -> nn.Module:
    upsample_type = _normalize_upsample_type(upsample_type)
    if upsample_type == "bilinear":
        return _BilinearUpsampleTo(align_corners=align_corners)
    return _CarafeUpsampleTo(
        in_channels=in_channels,
        scales=scales,
        up_kernel=carafe_up_kernel,
        enc_kernel=carafe_enc_kernel,
        compressed_channels=carafe_compressed_channels,
    )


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

class CnnEncoderBranch(nn.Module):
    def __init__(self, 
                 cfg):
        super().__init__()

        self.encoder_channel_num = cfg.cnn_encoder_channel_num
        self.encoder_layer_num = cfg.cnn_encoder_layer_num
        self.encoder_block_types = cfg.cnn_blocks if type(cfg.cnn_blocks) != str \
            else [cfg.cnn_blocks] * len(self.encoder_layer_num)
        assert len(self.encoder_block_types) == len(self.encoder_layer_num)
        self.block_drop_path = cfg.cnn_block_drop_path
        self.encoder_block_num = len(self.encoder_layer_num)

        self.inplanes = 16 # 初始输入通道数
        self.initial_block = initial_block(cfg.cnn_input_channel, 15) # 初始化块
        self.maxpool = nn.MaxPool2d(2)
        self.encoder1 = self._make_layer(block_map[self.encoder_block_types[0]], self.encoder_channel_num[0], self.encoder_layer_num[0])
        self.encoder2 = self._make_layer(block_map[self.encoder_block_types[1]], self.encoder_channel_num[1], self.encoder_layer_num[1])
        self.encoder3 = self._make_layer(block_map[self.encoder_block_types[2]], self.encoder_channel_num[2], self.encoder_layer_num[2])
        self.encoder4 = self._make_layer(block_map[self.encoder_block_types[3]], self.encoder_channel_num[3], self.encoder_layer_num[3])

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

class SwinEncoderBranch(nn.Module):
    """
    使用官方 Swin 组件，提取 1/2、1/4、1/8 与 1/16 分辨率特征。
    """
    def __init__(self, 
                 in_chans=1, 
                 embed_dim=96, 
                 window_size=7, 
                 depths=(2, 2, 2), 
                 num_heads=(3, 6, 12),
                 patch_size=2,
                 img_size: Union[int, Tuple[int, int]] = (256, 256)):
        super().__init__()
        self.embed_dim = embed_dim
        self.img_size = img_size
        self.patch_size = patch_size

        # Patch embedding -> (B, H/4*W/4, C)
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=nn.LayerNorm
        )
        patches_resolution = self.patch_embed.patches_resolution
        self.res_h2 = (patches_resolution[0], patches_resolution[1])
        self.res_h4 = (self.res_h2[0] // 2, self.res_h2[1] // 2)
        self.res_h8 = (self.res_h4[0] // 2, self.res_h4[1] // 2)
        self.res_h16 = (self.res_h8[0] // 2, self.res_h8[1] // 2)
        # 确保 window_size 可以整除当前 stage 的分辨率，否则选取不大于给定值的最大公约窗口
        self.window_size = self._compatible_window_size(window_size, self.res_h2)

        # Stage 1: 输出分辨率 H/4, 通道 2*embed_dim
        self.layer1 = BasicLayer(
            dim=embed_dim,
            input_resolution=self.res_h2,
            depth=depths[0],
            num_heads=num_heads[0],
            window_size=self.window_size,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop=0.,
            attn_drop=0.,
            drop_path=0.,
            norm_layer=nn.LayerNorm,
            downsample=PatchMerging
        )

        # Stage 2: 输出分辨率 H/8, 通道 4*embed_dim
        self.layer2 = BasicLayer(
            dim=embed_dim * 2,
            input_resolution=self.res_h4,
            depth=depths[1],
            num_heads=num_heads[1],
            window_size=self.window_size,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop=0.,
            attn_drop=0.,
            drop_path=0.,
            norm_layer=nn.LayerNorm,
            downsample=PatchMerging
        )

        # Stage 3: 输出分辨率 H/16, 通道 8*embed_dim
        self.layer3 = BasicLayer(
            dim=embed_dim * 4,
            input_resolution=self.res_h8,
            depth=depths[2],
            num_heads=num_heads[2],
            window_size=self.window_size,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop=0.,
            attn_drop=0.,
            drop_path=0.,
            norm_layer=nn.LayerNorm,
            downsample=PatchMerging
        )

    def forward(self, x):
        # x: (B, C, H, W) 且 H,W 需要与 cfg.swin_img_size 匹配
        H, W = x.shape[-2:]
        expected = self.patch_embed.img_size
        if (H, W) != expected:
            raise ValueError(
                f"SwinEncoderBranch expects input size {expected}, got {(H, W)}. "
                "Please set cfg.swin_img_size to match your data."
            )
        tokens_h2 = self.patch_embed(x)  # (B, H/2*W/2, embed_dim)
        # Stage1 -> 输出1/4, 2*embed_dim
        tokens_h4 = self.layer1(tokens_h2)  # (B, H/4*W/4, 2*embed_dim)
        # Stage2 -> 输出1/8, 4*embed_dim
        tokens_h8 = self.layer2(tokens_h4)  # (B, H/8*W/8, 4*embed_dim)
        # Stage3 -> 输出1/16, 8*embed_dim
        tokens_h16 = self.layer3(tokens_h8)  # (B, H/16*W/16, 8*embed_dim)

        B = tokens_h8.shape[0]
        feat_h2 = tokens_h2.view(B, self.res_h2[0], self.res_h2[1], -1).permute(0, 3, 1, 2).contiguous()
        feat_h4 = tokens_h4.view(B, self.res_h4[0], self.res_h4[1], -1).permute(0, 3, 1, 2).contiguous()
        feat_h8 = tokens_h8.view(B, self.res_h8[0], self.res_h8[1], -1).permute(0, 3, 1, 2).contiguous()
        feat_h16 = tokens_h16.view(B, self.res_h16[0], self.res_h16[1], -1).permute(0, 3, 1, 2).contiguous()
        return feat_h2, feat_h4, feat_h8, feat_h16

    @staticmethod
    def _compatible_window_size(target_ws: int, resolution: Tuple[int, int]) -> int:
        """选择不大于target_ws且能整除分辨率的window_size."""
        H, W = resolution
        ws = min(target_ws, min(H, W))
        while ws > 1:
            if H % ws == 0 and W % ws == 0:
                return ws
            ws -= 1
        return 1

class ChannelAttention(nn.Module):
    """
    SE-Block (Squeeze-and-Excitation)
    对应公式: t_hat = ChannelAttn(t)
    """
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 两个全连接层（用1x1卷积实现），中间包含降维
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        # 激励操作：原始特征 * 权重
        return x * avg_out

class SpatialAttention(nn.Module):
    """
    CBAM Spatial Attention Module
    对应公式: g_hat = SpatialAttn(g)
    """
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 通道维度的平均池化和最大池化
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        # 拼接
        x_cat = torch.cat([avg_out, max_out], dim=1)
        # 卷积 + Sigmoid
        scale = self.sigmoid(self.conv1(x_cat))
        return x * scale

class ResidualFusionBlock(nn.Module):
    """
    处理拼接后特征的残差块
    对应公式: f = Residual([b_hat, t_hat, g_hat])
    """
    def __init__(self, in_channels, out_channels):
        super(ResidualFusionBlock, self).__init__()
        # 先通过1x1卷积将拼接后的厚通道数降维到目标通道数
        self.down_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 标准的残差结构 (BasicBlock style)
        self.conv1 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # 先降维
        out = self.down_conv(x)
        residual = out 
        
        # 残差路径
        out = self.conv1(out)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += residual
        out = self.relu(out)
        return out

class BiFusionModule(nn.Module):
    def __init__(self, dim_t, dim_g, out_channels):
        """
        Args:
            dim_t: Transformer分支输入的通道数
            dim_g: CNN分支输入的通道数
            out_channels: 融合后输出的通道数
        """
        super(BiFusionModule, self).__init__()
        
        # 1. Attention Modules
        self.channel_attn = ChannelAttention(dim_t) # SE-Block for Transformer feature
        self.spatial_attn = SpatialAttention()      # Spatial Attn for CNN feature
        
        # 2. Projection Layers for Interaction (W_1, W_2)
        # 将 t 和 g 映射到相同的维度以便进行 Hadamard Product
        self.W_1 = nn.Conv2d(dim_t, out_channels, kernel_size=1, bias=False)
        self.W_2 = nn.Conv2d(dim_g, out_channels, kernel_size=1, bias=False)
        
        # 3. Interaction Conv (b_hat calculation)
        self.conv_b = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 4. Final Residual Fusion
        # 输入通道数 = b_hat(out_channels) + t_hat(dim_t) + g_hat(dim_g)
        self.res_block = ResidualFusionBlock(out_channels + dim_t + dim_g, out_channels)

    def forward(self, t, g):
        """
        Args:
            t: Transformer branch feature map (B, dim_t, H_t, W_t)
            g: CNN branch feature map (B, dim_g, H_g, W_g)
        """
        # --- 空间对齐 ---
        # 通常 Transformer 特征尺寸较小或与 CNN 不一致，以 CNN 分支尺寸为基准进行上采样对齐
            
        # --- 公式 (2) 第一行: Attention ---
        # t_hat = ChannelAttn(t)
        t_hat = self.channel_attn(t)
        # g_hat = SpatialAttn(g)
        g_hat = self.spatial_attn(g)
        
        # --- 公式 (2) 第二行左侧: Interaction (b_hat) ---
        # b_hat = Conv(tW1 * gW2)
        t_proj = self.W_1(t) # 投影
        g_proj = self.W_2(g) # 投影
        
        # Hadamard product (逐元素相乘)
        interaction = t_proj * g_proj 
        
        b_hat = self.conv_b(interaction)
        
        # --- 公式 (2) 第二行右侧: Residual Fusion (f) ---
        # f = Residual([b_hat, t_hat, g_hat])
        # 拼接
        concat_feat = torch.cat([b_hat, t_hat, g_hat], dim=1)
        
        # 通过残差块融合
        f = self.res_block(concat_feat)
        
        return f

class AttentionGate(nn.Module):
    """
    Attention Gate用于skip connection
    输入: skip feature (x) 与 gating信号 (g)
    """
    def __init__(self, skip_channels, gate_channels, inter_channels=None):
        super().__init__()
        if inter_channels is None:
            inter_channels = max(skip_channels // 2, 8)
        self.W_g = nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False)
        self.W_x = nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.psi = nn.Conv2d(inter_channels, 1, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, g):
        g_proj = self.W_g(g)
        x_proj = self.W_x(x)
        att = self.relu(g_proj + x_proj)
        att = self.sigmoid(self.psi(att))
        return x * att

class AGDecoderBlock(nn.Module):
    """
    Decoder block with Attention-Gated skip connection:
    hat_f = Conv( concat(Up(gate), AG(skip, Up(gate))) )
    """
    def __init__(
        self,
        skip_channels,
        gate_channels,
        out_channels,
        upsampletype: str = "bilinear",
        *,
        carafe_up_kernel: int = 5,
        carafe_enc_kernel: int = 3,
        carafe_compressed_channels: Optional[int] = None,
    ):
        super().__init__()
        self.ag = AttentionGate(skip_channels, gate_channels)
        self.upsample_to = _build_upsample_to(
            upsampletype,
            in_channels=gate_channels,
            scales=(2,),
            align_corners=False,
            carafe_up_kernel=carafe_up_kernel,
            carafe_enc_kernel=carafe_enc_kernel,
            carafe_compressed_channels=carafe_compressed_channels,
        )
        self.conv = nn.Sequential(
            nn.Conv2d(skip_channels + gate_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, skip, gate):
        gate_up = self.upsample_to(gate, size=skip.shape[2:])
        gated_skip = self.ag(skip, gate_up)
        fused = torch.cat([gate_up, gated_skip], dim=1)
        return self.conv(fused)

@dataclass
class DualBranchFLDNetModuleConfig(  
):
    cnn_input_channel: int = 1
    cnn_encoder_channel_num: Tuple[int] = (16, 32, 64, 128) # 编码器通道数
    cnn_encoder_layer_num: Tuple[int] = (1, 4, 6, 8) # 编码器层数
    cnn_blocks: Union[str, Tuple[str]] = 'Bottleneck' # 编码器和解码器块类型
    cnn_block_drop_path: float = 0.
    cnn_block_kwargs: Optional[dict] = None
    cnn_manual_stride: Optional[Tuple[int]] = None

    swin_embed_dim: int = 96
    swin_stage_num: int = 3
    swin_depth_num: int = 2
    swin_patch_size: int = 2
    # Swin 输入图像尺寸；支持 int(正方形) 或 (H, W) 元组.
    # 需与实际输入 x.shape[-2:] 一致。
    swin_img_size: Union[int, Tuple[int, int]] = (256, 256)
    swin_window_size: int = 7
    swin_num_heads: Tuple[int, int, int] = (3, 6, 12)

    fusion1_dim: int = 256
    fusion2_dim: int = 128
    fusion0_dim: int = 64
    fusion3_dim: int = 32
    out_channels: int = 1

    upsampletype: str = "bilinear"  # "bilinear" | "carafe"
    carafe_up_kernel: int = 5
    carafe_enc_kernel: int = 3
    carafe_compressed_channels: Optional[int] = None

class DualBranchFLDNet(nn.Module):
    def __init__(self, cfg:DualBranchFLDNetModuleConfig):
        super(DualBranchFLDNet, self).__init__()
        
        self.cfg = cfg
        self.cnn_block_types = cfg.cnn_blocks if type(cfg.cnn_blocks) != str \
            else [cfg.cnn_blocks] * len(cfg.cnn_encoder_layer_num)
        self.cnn_stage_channels = [
            cfg.cnn_encoder_channel_num[i] * block_map[self.cnn_block_types[i]].expansion
            for i in range(len(cfg.cnn_encoder_channel_num))
        ]
        # 1. CNN Branch (初始化原有的FLDNet)
        self.cnn_branch = CnnEncoderBranch(cfg)
        
        # 2. Swin Branch
        self.swin_branch = SwinEncoderBranch(
            in_chans=cfg.cnn_input_channel,
            embed_dim=cfg.swin_embed_dim,
            patch_size=cfg.swin_patch_size,
            window_size=cfg.swin_window_size,
            depths=(cfg.swin_depth_num, cfg.swin_depth_num, cfg.swin_depth_num),
            num_heads=cfg.swin_num_heads,
            img_size=cfg.swin_img_size
        )
        
        # 3. 融合模块 (Fusion Module)
        cnn_h2_dim = self.cnn_stage_channels[0]  # encoder1 输出
        cnn_h4_dim = self.cnn_stage_channels[1]  # encoder2 输出
        cnn_h8_dim = self.cnn_stage_channels[2]  # encoder3 输出
        cnn_h16_dim = self.cnn_stage_channels[3] # encoder4 输出
        swin_h2_dim = cfg.swin_embed_dim
        swin_h4_dim = cfg.swin_embed_dim * 2
        swin_h8_dim = cfg.swin_embed_dim * 4
        swin_h16_dim = cfg.swin_embed_dim * 8
        
        # 融合后的目标通道数，设为与CNN Encoder输出一致，以便接入Decoder
        # fusion_dim = cnn_out_dim 
        self.bf0 = BiFusionModule(swin_h16_dim, cnn_h16_dim, cfg.fusion1_dim)
        self.bf1 = BiFusionModule(swin_h8_dim, cnn_h8_dim, cfg.fusion2_dim)
        self.bf2 = BiFusionModule(swin_h4_dim, cnn_h4_dim, cfg.fusion0_dim)
        self.bf3 = BiFusionModule(swin_h2_dim, cnn_h2_dim, cfg.fusion3_dim)

        # 4. decoder module
        self.dec1 = AGDecoderBlock(
            cfg.fusion2_dim,
            cfg.fusion1_dim,
            cfg.fusion2_dim,
            upsampletype=cfg.upsampletype,
            carafe_up_kernel=cfg.carafe_up_kernel,
            carafe_enc_kernel=cfg.carafe_enc_kernel,
            carafe_compressed_channels=cfg.carafe_compressed_channels,
        )  # 1/16 -> 1/8
        self.dec2 = AGDecoderBlock(
            cfg.fusion0_dim,
            cfg.fusion2_dim,
            cfg.fusion0_dim,
            upsampletype=cfg.upsampletype,
            carafe_up_kernel=cfg.carafe_up_kernel,
            carafe_enc_kernel=cfg.carafe_enc_kernel,
            carafe_compressed_channels=cfg.carafe_compressed_channels,
        )  # 1/8 -> 1/4
        self.dec3 = AGDecoderBlock(
            cfg.fusion3_dim,
            cfg.fusion0_dim,
            cfg.fusion3_dim,
            upsampletype=cfg.upsampletype,
            carafe_up_kernel=cfg.carafe_up_kernel,
            carafe_enc_kernel=cfg.carafe_enc_kernel,
            carafe_compressed_channels=cfg.carafe_compressed_channels,
        )  # 1/4 -> 1/2

        self.upsample_hatf3_to_out = _build_upsample_to(
            cfg.upsampletype,
            in_channels=cfg.fusion3_dim,
            scales=(2,),
            align_corners=False,
            carafe_up_kernel=cfg.carafe_up_kernel,
            carafe_enc_kernel=cfg.carafe_enc_kernel,
            carafe_compressed_channels=cfg.carafe_compressed_channels,
        )

        self.pred_head = nn.Conv2d(cfg.fusion3_dim, cfg.out_channels, kernel_size=1)


    def _forward_impl(self, x: torch.Tensor, return_features: bool = False): 

        # ===========================
        # Branch 1: CNN Encoding
        # ===========================
        out = self.cnn_branch.initial_block(x) 
        
        out = self.cnn_branch.encoder1(out)
        out = self.cnn_branch.maxpool(out)
        cnn_feat_h2 = out.clone()

        out = self.cnn_branch.encoder2(out)
        out = self.cnn_branch.maxpool(out)
        cnn_feat_h4 = out.clone()

        out = self.cnn_branch.encoder3(out)
        out = self.cnn_branch.maxpool(out)
   
        cnn_feat_h8 = out.clone()
        out = self.cnn_branch.encoder4(out) # (H/8, W/8) -> 深层特征
        out = self.cnn_branch.maxpool(out)
        cnn_feat_h16 = out.clone()

        # ===========================
        # Branch 2: Swin Encoding
        # ===========================
        swin_feat_h2, swin_feat_h4, swin_feat_h8, swin_feat_h16 = self.swin_branch(x)
        
        # ===========================
        # BiFusion & multi-scale fused features
        # ===========================
        f0 = self.bf0(swin_feat_h16, cnn_feat_h16) # 1/16
        f1 = self.bf1(swin_feat_h8, cnn_feat_h8)   # 1/8
        f2 = self.bf2(swin_feat_h4, cnn_feat_h4)   # 1/4
        f3 = self.bf3(swin_feat_h2, cnn_feat_h2)   # 1/2

        # ===========================
        # Decoder with Attention-Gated skip connections
        # ===========================
        hat_f0 = f0
        hat_f1 = self.dec1(f1, hat_f0)   # \hat f1 = Conv(concat(Up(\hat f0), AG(f1, Up(\hat f0))))
        hat_f2 = self.dec2(f2, hat_f1)   # \hat f2 = Conv(concat(Up(\hat f1), AG(f2, Up(\hat f1))))
        hat_f3 = self.dec3(f3, hat_f2)   # \hat f3 = Conv(concat(Up(\hat f2), AG(f3, Up(\hat f2))))

        pre_head = self.upsample_hatf3_to_out(hat_f3, size=x.shape[2:])
        out = self.pred_head(pre_head)
        if return_features:
            features = {
                "swin_h2": swin_feat_h2,
                "swin_h4": swin_feat_h4,
                "swin_h8": swin_feat_h8,
                "swin_h16": swin_feat_h16,
                "cnn_h2": cnn_feat_h2,
                "cnn_h4": cnn_feat_h4,
                "cnn_h8": cnn_feat_h8,
                "cnn_h16": cnn_feat_h16,
                "fusion_f0": f0,
                "fusion_f1": f1,
                "fusion_f2": f2,
                "fusion_f3": f3,
            }
            return out, features
        return out

    def forward(self, x: torch.Tensor):
        return self._forward_impl(x, return_features=False)

    def forward_with_features(self, x: torch.Tensor):
        return self._forward_impl(x, return_features=True)

    def test_forward(self, x):
        # ===========================
        # Branch 1: CNN Encoding
        # ===========================
        out = self.cnn_branch.initial_block(x) 
        
        out = self.cnn_branch.encoder1(out)
        out = self.cnn_branch.maxpool(out)
        cnn_feat_h2 = out.clone() # (H/2, W/2) -> 用于浅层 skip

        out = self.cnn_branch.encoder2(out)
        out = self.cnn_branch.maxpool(out)
        cnn_feat_h4 = out.clone()

        out = self.cnn_branch.encoder3(out)
        out = self.cnn_branch.maxpool(out)
   
        cnn_feat_h8 = out.clone()
        out = self.cnn_branch.encoder4(out) # (H/8, W/8) -> 深层特征
        out = self.cnn_branch.maxpool(out)
        cnn_feat_h16 = out.clone()

        print('CNN feat', cnn_feat_h16.shape, cnn_feat_h8.shape)

        # ===========================
        # Branch 2: Swin Encoding
        # ===========================
        swin_feat_h2, swin_feat_h4, swin_feat_h8, swin_feat_h16 = self.swin_branch(x)

        print('Swin feat', swin_feat_h16.shape, swin_feat_h8.shape, swin_feat_h4.shape, swin_feat_h2.shape)

        # ===========================
        # BiFusion & multi-scale fused features
        # ===========================
        f0 = self.bf0(swin_feat_h16, cnn_feat_h16) # 1/16
        f1 = self.bf1(swin_feat_h8, cnn_feat_h8)   # 1/8
        f2 = self.bf2(swin_feat_h4, cnn_feat_h4)   # 1/4
        f3 = self.bf3(swin_feat_h2, cnn_feat_h2)   # 1/2
        
        print('Fusion feat', f0.shape, f1.shape, f2.shape, f3.shape)
        
        # ===========================
        # Decoder with Attention-Gated skip connections
        # ===========================
        hat_f0 = f0
        hat_f1 = self.dec1(f1, hat_f0)   # \hat f1 = Conv(concat(Up(\hat f0), AG(f1, Up(\hat f0))))
        hat_f2 = self.dec2(f2, hat_f1)   # \hat f2 = Conv(concat(Up(\hat f1), AG(f2, Up(\hat f1))))
        hat_f3 = self.dec3(f3, hat_f2)   # \hat f3 = Conv(concat(Up(\hat f2), AG(f3, Up(\hat f2))))

        print(hat_f1.shape, hat_f2.shape, hat_f3.shape)

        out = self.upsample_hatf3_to_out(hat_f3, size=x.shape[2:])
        out = self.pred_head(out)
        return out
