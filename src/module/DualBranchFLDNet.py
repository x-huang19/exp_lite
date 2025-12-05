from math import ceil
from typing import Dict, Tuple, Optional, Union
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
from timm.layers import DropPath
# from src.module.layer import (AttentiveStatPool, ChannelWiseCorrelationPooling, FlattenLayer,
#                               MultiQueryMultiHeadAttentionPooling)
from src.module.conformer import Transpose
from src.module.swin_transformer import PatchMerging, SwinTransformerBlock 
import torch.nn.functional as F

def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)

def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

from functools import partial
from FLDNet import (initial_block, BasicBlock, BasicBlockV2, BasicBlockSe,
    BasicBlockSeV2, Bottleneck, BottleneckSe, 
    BottleneckG, Bottle2neck, Bottle2neckB, Bottle2neckBSe,
    BottleneckDf, BottleneckDfCa)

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

class CnnEncoderBranch(nn.Module):
    def __init__(self, 
                 cfg):
        super().__init__()

        
        self.encoder_channel_num = cfg.cnn_encoder_channel_num
        self.encoder_layer_num = cfg.cnn_encoder_layer_num
        self.encoder_block_types = cfg.cnn_blocks if type(cfg.cnn_blocks) != str \
            else [cfg.cnn_blocks] * self.encoder_block_num
        assert len(self.encoder_block_types) == self.encoder_block_num

        self.inplanes = 16 # 初始输入通道数
        self.initial_block = initial_block(1, 15) # 初始化块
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
    流程: PatchEmbed -> Stage1(Blocks) -> Merge -> Stage2(Blocks) -> Merge -> Stage3(Blocks)
    """
    def __init__(self, 
                 in_chans=1, 
                 embed_dim=96, 
                 window_size=7, 
                 depths=(2, 2), 
                 num_heads=(3, 6),
                 patch_size=4):
        super().__init__()
        self.embed_dim = embed_dim
        
        # 维度变化: (B, 1, H, W) -> (B, H/4 * W/4, embed_dim) -> Reshape to (B, H/4, W/4, embed_dim)
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size),
            nn.LayerNorm(embed_dim, eps=1e-6) # Conv后通常接LN需permute，这里简化处理，稍后在forward中permute
        )
        
        # 2. Stage 1 (Resolution: H/4, W/4)
        self.stage1_blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=embed_dim,
                num_heads=num_heads[0],
                window_size=[window_size, window_size],
                shift_size=[0, 0] if i % 2 == 0 else [window_size // 2, window_size // 2], # 修正shift_size格式
                mlp_ratio=4.0
            ) for i in range(depths[0])
        ])
        
        # 3. Patch Merging 1 (H/4 -> H/8)

        self.merge1 = PatchMerging(embed_dim)
        
        # 4. Stage 2 (Resolution: H/8, W/8)
        self.stage2_blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=embed_dim * 2,
                num_heads=num_heads[1],
                window_size=[window_size, window_size],
                shift_size=[0, 0] if i % 2 == 0 else [window_size // 2, window_size // 2],
                mlp_ratio=4.0
            ) for i in range(depths[1])
        ])
        
        # 5. Patch Merging 2 (H/8 -> H/16)
        # 输入 2*dim, 输出 4*dim
        self.merge2 = PatchMerging(embed_dim * 2)

    def forward_features(self, x, blocks):
        # Swin Block 需要 (B, H, W, C) 输入
        for blk in blocks:
            x = blk(x)
        return x

    def forward(self, x):
        # x: (B, 1, H, W)
        
        # --- Patch Embedding ---
        x = self.patch_embed[0](x) # Conv2d -> (B, C, H/4, W/4)
        x = x.permute(0, 2, 3, 1)  # (B, H/4, W/4, C)
        x = self.patch_embed[1](x) # LayerNorm
        
        x = self.forward_features(x, self.stage1_blocks)
        x_down1 = self.merge1(x) # (B, H/8, W/8, 2*C)
    
        feat_h8 = self.forward_features(x_down1, self.stage2_blocks) # 输出 (B, H/8, W/8, 2*C)
        x_down2 = self.merge2(feat_h8) # (B, H/16, W/16, 4*C)

        feat_h16 = x_down2 
        
        return feat_h8, feat_h16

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

class ConvDecoderModule(nn.Module):
    '''
    卷积层结合attention gate的解码层 from TransFuse
    input: 浅层特征 和 深层特征(经过上采样后)
    '''
    def __init__(self):
        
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
    swin_stage_num: int = 2
    swin_depth_num: int = 2
    swin_patch_size: int = 4

    fusion1_dim: int = 256
    fusion2_dim: int = 128

class DualBranchFLDNet(nn.Module):
    def __init__(self, cfg:DualBranchFLDNetModuleConfig):
        super(DualBranchFLDNet, self).__init__()
        
        self.cfg = cfg
        # 1. CNN Branch (初始化原有的FLDNet)
        self.cnn_branch = CnnEncoderBranch(cfg)
        
        # 2. Swin Branch
        self.swin_branch = SwinEncoderBranch(
            in_chans=cfg.FLDNet_input_channel,
            embed_dim=cfg.swin_embed_dim,
            patch_size=cfg.swin_patch_size
        )
        
        # 3. 融合模块 (Fusion Module)
        cnn_h8_dim = cfg.cnn_encoder_channel_num[-1]
        cnn_h16_dim = cfg.cnn_encoder_channel_num[-2]
        swin_h8_dim = cfg.swin_embed_dim * 2
        swin_h16_dim = cfg.swin_embed_dim * 4
        
        # 融合后的目标通道数，设为与CNN Encoder输出一致，以便接入Decoder
        # fusion_dim = cnn_out_dim 
        self.bf2 = BiFusionModule(swin_h8_dim, cnn_h8_dim, cfg.fusion2_dim)
        self.bf1 = BiFusionModule(swin_h16_dim, cnn_h16_dim, cfg.fusion1_dim)

        # 4. decoder module


    def forward(self, x):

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

        # ===========================
        # Branch 2: Swin Encoding
        # ===========================
        swin_feat_h8, swin_feat_h16 = self.swin_branch(x)
        
        # # 调整 Swin 特征格式 (B, H, W, C) -> (B, C, H, W)
        swin_feat_h8 = swin_feat_h8.permute(0, 3, 1, 2)
        swin_feat_h16 = swin_feat_h16.permute(0, 3, 1, 2)
        


        # # ===========================
        # # Deep Fusion
        # # ===========================
        # # 1. 投影对齐通道
        # s_h8 = self.proj_swin_h8(swin_feat_h8)
        # s_h16 = self.proj_swin_h16(swin_feat_h16)
        
        # # 2. 上采样 H/16 -> H/8
        # s_h16_up = F.interpolate(s_h16, size=cnn_feat_h8.shape[2:], mode='bilinear', align_corners=True)
        
        # # 3. 融合 (Concatenation)
        # # 此时 cnn_feat_h8, s_h8, s_h16_up 尺寸均为 (B, C, H/8, W/8)
        # fused_deep_feat = torch.cat([cnn_feat_h8, s_h8, s_h16_up], dim=1)
        # fused_deep_feat = self.fusion_conv(fused_deep_feat)
        
        # # ===========================
        # # Decoder (使用 FLDNet 的 decoder 部分)
        # # ===========================
        # # 将融合后的特征作为 Decoder 的输入 (替代原本的 encoder4 输出)
        # out = fused_deep_feat
        
        # # 如果配置了 is_add_vit，这里可能需要处理，但我们已经用 Swin 替代了原来的 ViT 逻辑
        # # 所以直接进入 Decoder 流程
        
        # # Decoder Stage 1 (H/8 -> H/4)
        # out = self.cnn_branch.up1(out)
        # # Skip Connection 1 (H/4): 使用 CNN 的 temp_featrue1
        # out = self.cnn_branch.AFF1(temp_featrue1, out)
        # out = self.cnn_branch.decoder1(out)

        # # Decoder Stage 2 (H/4 -> H/2)
        # out = self.cnn_branch.up2(out)
        # # Skip Connection 2 (H/2): 使用 CNN 的 temp_featrue2
        # out = self.cnn_branch.AFF2(temp_featrue2, out)
        # out = self.cnn_branch.decoder2(out)

        # # Decoder Stage 3 (H/2 -> H)
        # out = self.cnn_branch.up3(out)
        # # Skip Connection 3 (H): FLDNet源码中 forward 逻辑 AFF3 使用的是 temp_featrue3
        # # 但 temp_featrue3 在源码里是 encoder1 的输出 (H, W)
        # out = self.cnn_branch.AFF3(temp_featrue3, out)
        # out = self.cnn_branch.decoder3(out) 

        # out = self.cnn_branch.out_conv(out)
        return out
