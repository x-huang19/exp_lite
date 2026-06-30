from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Block
from torch import Tensor


def conv3x3(
    in_planes: int,
    out_planes: int,
    stride: int = 1,
    groups: int = 1,
    dilation: int = 1,
) -> nn.Conv2d:
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
        act_layer: Type[nn.Module] = nn.ReLU,
    ):
        if padding is None:
            padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            act_layer(inplace=True),
        )


class ResidualConvBlock(nn.Module):
    expansion: int = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvBNAct(in_channels, out_channels, kernel_size=3, stride=stride)
        self.conv2 = nn.Sequential(
            conv3x3(out_channels, out_channels),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                conv1x1(in_channels, out_channels, stride=stride),
                nn.BatchNorm2d(out_channels),
            )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(x)
        out = self.conv2(out)
        return self.act(out + self.shortcut(x))


class CNNBranch(nn.Module):
    def __init__(self, in_channels: int, channels: Tuple[int, int, int, int]):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.stem = nn.Sequential(
            ConvBNAct(in_channels, c1, kernel_size=7, stride=2, padding=3),
            ConvBNAct(c1, c1, kernel_size=3, stride=1),
        )
        self.stage2 = nn.Sequential(
            ResidualConvBlock(c1, c2, stride=2),
            ResidualConvBlock(c2, c2, stride=1),
        )
        self.stage3 = nn.Sequential(
            ResidualConvBlock(c2, c3, stride=2),
            ResidualConvBlock(c3, c3, stride=1),
        )
        self.stage4 = nn.Sequential(
            ResidualConvBlock(c3, c4, stride=2),
            ResidualConvBlock(c4, c4, stride=1),
        )

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        h2 = self.stem(x)
        h4 = self.stage2(h2)
        h8 = self.stage3(h4)
        h16 = self.stage4(h8)
        return {"h2": h2, "h4": h4, "h8": h8, "h16": h16}


class PatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 16):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tuple[int, int]]:
        x = self.proj(x)
        h, w = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, (h, w)


class TransformerPyramidBranch(nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(in_channels, embed_dim, patch_size=patch_size)
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    drop=drop_rate,
                    attn_drop=drop_rate,
                    drop_path=0.0,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.out16 = ConvBNAct(embed_dim, embed_dim, kernel_size=3, stride=1)
        self.up16_to_8 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim // 2, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(embed_dim // 2),
            nn.ReLU(inplace=True),
        )
        self.up8_to_4 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim // 2, embed_dim // 4, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(embed_dim // 4),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        tokens, (h, w) = self.patch_embed(x)
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        feat16 = tokens.transpose(1, 2).reshape(x.size(0), -1, h, w)
        feat16 = self.out16(feat16)
        feat8 = self.up16_to_8(feat16)
        feat4 = self.up8_to_4(feat8)
        return {"h16": feat16, "h8": feat8, "h4": feat4}


class ChannelAttention(nn.Module):
    def __init__(self, in_planes: int, ratio: int = 16):
        super().__init__()
        hidden = max(in_planes // ratio, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_planes, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.fc(self.avg_pool(x))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        scale = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * scale


class ResidualFusionBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.down_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv1 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        out = self.down_conv(x)
        residual = out
        out = self.relu(self.bn1(self.conv1(out)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class BiFusionModule(nn.Module):
    def __init__(self, dim_t: int, dim_g: int, out_channels: int):
        super().__init__()
        self.channel_attn = ChannelAttention(dim_t)
        self.spatial_attn = SpatialAttention()
        self.w_t = nn.Conv2d(dim_t, out_channels, kernel_size=1, bias=False)
        self.w_g = nn.Conv2d(dim_g, out_channels, kernel_size=1, bias=False)
        self.conv_b = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.res_block = ResidualFusionBlock(out_channels + dim_t + dim_g, out_channels)

    def forward(self, t: Tensor, g: Tensor) -> Tensor:
        if t.shape[-2:] != g.shape[-2:]:
            t = F.interpolate(t, size=g.shape[-2:], mode="bilinear", align_corners=False)
        t_hat = self.channel_attn(t)
        g_hat = self.spatial_attn(g)
        interaction = self.w_t(t) * self.w_g(g)
        b_hat = self.conv_b(interaction)
        return self.res_block(torch.cat([b_hat, t_hat, g_hat], dim=1))


class AttentionGate(nn.Module):
    def __init__(self, skip_channels: int, gate_channels: int, inter_channels: Optional[int] = None):
        super().__init__()
        if inter_channels is None:
            inter_channels = max(skip_channels // 2, 8)
        self.w_g = nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False)
        self.w_x = nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.psi = nn.Conv2d(inter_channels, 1, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor, g: Tensor) -> Tensor:
        att = self.relu(self.w_g(g) + self.w_x(x))
        att = self.sigmoid(self.psi(att))
        return x * att


class AGDecoderBlock(nn.Module):
    def __init__(self, skip_channels: int, gate_channels: int, out_channels: int):
        super().__init__()
        self.ag = AttentionGate(skip_channels, gate_channels)
        self.conv = nn.Sequential(
            nn.Conv2d(skip_channels + gate_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, skip: Tensor, gate: Tensor) -> Tensor:
        gate_up = F.interpolate(gate, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        gated_skip = self.ag(skip, gate_up)
        return self.conv(torch.cat([gate_up, gated_skip], dim=1))


@dataclass
class TransFuseModuleConfig:
    # FLDNet-style benchmark config rather than paper-exact training defaults.
    TransFuse_input_channel: int = 1
    TransFuse_num_classes: int = 1
    TransFuse_cnn_channels: Tuple[int, int, int, int] = (64, 128, 256, 512)
    TransFuse_transformer_embed_dim: int = 256
    TransFuse_transformer_patch_size: int = 16
    TransFuse_transformer_depth: int = 8
    TransFuse_transformer_num_heads: int = 8
    TransFuse_transformer_mlp_ratio: float = 4.0
    TransFuse_transformer_drop_rate: float = 0.0
    TransFuse_fusion_channels: Tuple[int, int, int] = (256, 128, 64)
    TransFuse_decoder_channels: Tuple[int, int, int] = (128, 64, 64)
    TransFuse_head_dropout: float = 0.1

    @property
    def input_channel(self) -> int:
        return self.TransFuse_input_channel

    @property
    def num_classes(self) -> int:
        return self.TransFuse_num_classes

    @property
    def cnn_channels(self) -> Tuple[int, int, int, int]:
        return self.TransFuse_cnn_channels

    @property
    def transformer_embed_dim(self) -> int:
        return self.TransFuse_transformer_embed_dim

    @property
    def transformer_patch_size(self) -> int:
        return self.TransFuse_transformer_patch_size

    @property
    def transformer_depth(self) -> int:
        return self.TransFuse_transformer_depth

    @property
    def transformer_num_heads(self) -> int:
        return self.TransFuse_transformer_num_heads

    @property
    def transformer_mlp_ratio(self) -> float:
        return self.TransFuse_transformer_mlp_ratio

    @property
    def transformer_drop_rate(self) -> float:
        return self.TransFuse_transformer_drop_rate

    @property
    def fusion_channels(self) -> Tuple[int, int, int]:
        return self.TransFuse_fusion_channels

    @property
    def decoder_channels(self) -> Tuple[int, int, int]:
        return self.TransFuse_decoder_channels

    @property
    def head_dropout(self) -> float:
        return self.TransFuse_head_dropout


class TransFuseModule(nn.Module):
    def __init__(self, cfg: TransFuseModuleConfig):
        super().__init__()
        self.cfg = cfg
        self.cnn_branch = CNNBranch(cfg.input_channel, cfg.cnn_channels)
        self.transformer_branch = TransformerPyramidBranch(
            in_channels=cfg.input_channel,
            embed_dim=cfg.transformer_embed_dim,
            patch_size=cfg.transformer_patch_size,
            depth=cfg.transformer_depth,
            num_heads=cfg.transformer_num_heads,
            mlp_ratio=cfg.transformer_mlp_ratio,
            drop_rate=cfg.transformer_drop_rate,
        )

        trans_dims = (
            cfg.transformer_embed_dim,
            cfg.transformer_embed_dim // 2,
            cfg.transformer_embed_dim // 4,
        )
        self.fuse16 = BiFusionModule(trans_dims[0], cfg.cnn_channels[3], cfg.fusion_channels[0])
        self.fuse8 = BiFusionModule(trans_dims[1], cfg.cnn_channels[2], cfg.fusion_channels[1])
        self.fuse4 = BiFusionModule(trans_dims[2], cfg.cnn_channels[1], cfg.fusion_channels[2])

        self.dec8 = AGDecoderBlock(cfg.fusion_channels[1], cfg.fusion_channels[0], cfg.decoder_channels[0])
        self.dec4 = AGDecoderBlock(cfg.fusion_channels[2], cfg.decoder_channels[0], cfg.decoder_channels[1])
        self.dec2 = AGDecoderBlock(cfg.cnn_channels[0], cfg.decoder_channels[1], cfg.decoder_channels[2])

        self.head = nn.Sequential(
            ConvBNAct(cfg.decoder_channels[2], cfg.decoder_channels[2], kernel_size=3, stride=1),
            nn.Dropout2d(cfg.head_dropout),
            nn.Conv2d(cfg.decoder_channels[2], cfg.num_classes, kernel_size=1),
        )

    def _forward_impl(self, x: Tensor, return_features: bool = False):
        cnn_feats = self.cnn_branch(x)
        trans_feats = self.transformer_branch(x)

        f16 = self.fuse16(trans_feats["h16"], cnn_feats["h16"])
        f8 = self.fuse8(trans_feats["h8"], cnn_feats["h8"])
        f4 = self.fuse4(trans_feats["h4"], cnn_feats["h4"])

        d8 = self.dec8(f8, f16)
        d4 = self.dec4(f4, d8)
        d2 = self.dec2(cnn_feats["h2"], d4)

        logits = self.head(F.interpolate(d2, size=x.shape[-2:], mode="bilinear", align_corners=False))
        if not return_features:
            return logits

        features: Dict[str, Tensor] = {
            "cnn_h2": cnn_feats["h2"],
            "cnn_h4": cnn_feats["h4"],
            "cnn_h8": cnn_feats["h8"],
            "cnn_h16": cnn_feats["h16"],
            "trans_h4": trans_feats["h4"],
            "trans_h8": trans_feats["h8"],
            "trans_h16": trans_feats["h16"],
            "fusion_h16": f16,
            "fusion_h8": f8,
            "fusion_h4": f4,
            "decoder_h8": d8,
            "decoder_h4": d4,
            "decoder_h2": d2,
            # FLDNet-style aliases for unified experiment logging.
            "enc_h2": f4,
            "enc_h4": f8,
            "enc_h8": f16,
            "dec_h4": d8,
            "dec_h2": d4,
            "dec_h1": d2,
        }
        return logits, features

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x, return_features=False)

    def forward_with_features(self, x: Tensor):
        return self._forward_impl(x, return_features=True)
