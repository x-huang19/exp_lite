from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F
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


class StemBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv_in = ConvBNAct(in_channels, out_channels, kernel_size=3, stride=2)
        self.left = nn.Sequential(
            ConvBNAct(out_channels, out_channels // 2, kernel_size=1, stride=1, padding=0),
            ConvBNAct(out_channels // 2, out_channels, kernel_size=3, stride=2),
        )
        self.right = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.fuse = ConvBNAct(out_channels * 2, out_channels, kernel_size=3, stride=1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_in(x)
        x_left = self.left(x)
        x_right = self.right(x)
        return self.fuse(torch.cat([x_left, x_right], dim=1))


class GELayerS1(nn.Module):
    def __init__(self, channels: int, exp_ratio: int = 6):
        super().__init__()
        mid_channels = channels * exp_ratio
        self.conv1 = ConvBNAct(channels, channels, kernel_size=3, stride=1)
        self.dwconv = ConvBNAct(
            channels,
            mid_channels,
            kernel_size=3,
            stride=1,
            groups=channels,
        )
        self.project = nn.Sequential(
            conv1x1(mid_channels, channels),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(x)
        out = self.dwconv(out)
        out = self.project(out)
        return self.act(out + x)


class GELayerS2(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, exp_ratio: int = 6):
        super().__init__()
        mid_channels = in_channels * exp_ratio
        self.conv1 = ConvBNAct(in_channels, in_channels, kernel_size=3, stride=1)
        self.dwconv1 = ConvBNAct(
            in_channels,
            mid_channels,
            kernel_size=3,
            stride=2,
            groups=in_channels,
        )
        self.dwconv2 = ConvBNAct(
            mid_channels,
            mid_channels,
            kernel_size=3,
            stride=1,
            groups=mid_channels,
        )
        self.project = nn.Sequential(
            conv1x1(mid_channels, out_channels),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential(
            ConvBNAct(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=2,
                groups=in_channels,
            ),
            nn.Sequential(
                conv1x1(in_channels, out_channels),
                nn.BatchNorm2d(out_channels),
            ),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(x)
        out = self.dwconv1(out)
        out = self.dwconv2(out)
        out = self.project(out)
        shortcut = self.shortcut(x)
        return self.act(out + shortcut)


class CEBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.context_embed = nn.Sequential(
            nn.BatchNorm2d(channels),
            conv1x1(channels, channels),
        )
        self.fuse = ConvBNAct(channels, channels, kernel_size=3, stride=1)

    def forward(self, x: Tensor) -> Tensor:
        context = x.mean(dim=(2, 3), keepdim=True)
        context = self.context_embed(context)
        return self.fuse(x + context)


class DetailBranch(nn.Module):
    def __init__(self, in_channels: int, channels: Tuple[int, int, int]):
        super().__init__()
        c1, c2, c3 = channels
        self.s1 = nn.Sequential(
            ConvBNAct(in_channels, c1, kernel_size=3, stride=2),
            ConvBNAct(c1, c1, kernel_size=3, stride=1),
        )
        self.s2 = nn.Sequential(
            ConvBNAct(c1, c2, kernel_size=3, stride=2),
            ConvBNAct(c2, c2, kernel_size=3, stride=1),
            ConvBNAct(c2, c2, kernel_size=3, stride=1),
        )
        self.s3 = nn.Sequential(
            ConvBNAct(c2, c3, kernel_size=3, stride=2),
            ConvBNAct(c3, c3, kernel_size=3, stride=1),
            ConvBNAct(c3, c3, kernel_size=3, stride=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.s1(x)
        x = self.s2(x)
        x = self.s3(x)
        return x


class SemanticBranch(nn.Module):
    def __init__(
        self,
        in_channels: int,
        channels: Tuple[int, int, int, int],
        stage_blocks: Tuple[int, int, int],
    ):
        super().__init__()
        c1, c2, c3, c4 = channels
        b3, b4, b5 = stage_blocks

        self.stem = StemBlock(in_channels, c1)
        self.stage3 = self._make_stage(c1, c2, b3)
        self.stage4 = self._make_stage(c2, c3, b4)
        self.stage5 = self._make_stage(c3, c4, b5)
        self.ce = CEBlock(c4)

    def _make_stage(self, in_channels: int, out_channels: int, num_blocks: int) -> nn.Sequential:
        blocks = [GELayerS2(in_channels, out_channels)]
        for _ in range(num_blocks - 1):
            blocks.append(GELayerS1(out_channels))
        return nn.Sequential(*blocks)

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        s1 = self.stem(x)
        s3 = self.stage3(s1)
        s4 = self.stage4(s3)
        s5 = self.stage5(s4)
        s5_ce = self.ce(s5)
        return {"s1": s1, "s3": s3, "s4": s4, "s5": s5, "s5_ce": s5_ce}


class BGALayer(nn.Module):
    def __init__(self, detail_channels: int, semantic_channels: int, out_channels: int):
        super().__init__()
        self.detail_dwconv = nn.Sequential(
            ConvBNAct(
                detail_channels,
                detail_channels,
                kernel_size=3,
                stride=1,
                groups=detail_channels,
            ),
            conv1x1(detail_channels, out_channels),
            nn.BatchNorm2d(out_channels),
        )
        self.detail_down = nn.Sequential(
            ConvBNAct(detail_channels, out_channels, kernel_size=3, stride=2),
            nn.AvgPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.semantic_gate = nn.Sequential(
            conv1x1(semantic_channels, out_channels),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )
        self.semantic_dw_gate = nn.Sequential(
            ConvBNAct(
                semantic_channels,
                semantic_channels,
                kernel_size=3,
                stride=1,
                groups=semantic_channels,
            ),
            conv1x1(semantic_channels, out_channels),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )
        self.fuse = ConvBNAct(out_channels, out_channels, kernel_size=3, stride=1)

    def forward(self, detail: Tensor, semantic: Tensor) -> Tensor:
        semantic_up = F.interpolate(semantic, size=detail.shape[2:], mode="bilinear", align_corners=False)
        left = self.detail_dwconv(detail) * self.semantic_gate(semantic_up)

        right = self.detail_down(detail) * self.semantic_dw_gate(semantic)
        right = F.interpolate(right, size=detail.shape[2:], mode="bilinear", align_corners=False)
        return self.fuse(left + right)


class SegHead(nn.Module):
    def __init__(self, in_channels: int, mid_channels: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(in_channels, mid_channels, kernel_size=3, stride=1),
            nn.Dropout2d(dropout),
            nn.Conv2d(mid_channels, num_classes, kernel_size=1),
        )

    def forward(self, x: Tensor, out_size: Tuple[int, int]) -> Tensor:
        x = self.block(x)
        return F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)


@dataclass
class BiSeNetV2ModuleConfig:
    # FLDNet-style task interface: single-channel input and single-channel logits.
    BiSeNetV2_input_channel: int = 1
    BiSeNetV2_num_classes: int = 1
    BiSeNetV2_detail_channels: Tuple[int, int, int] = (64, 64, 128)
    BiSeNetV2_semantic_channels: Tuple[int, int, int, int] = (16, 32, 64, 128)
    BiSeNetV2_semantic_stage_blocks: Tuple[int, int, int] = (2, 2, 4)
    BiSeNetV2_head_mid_channels: int = 1024
    BiSeNetV2_aux_head_mid_channels: int = 128
    BiSeNetV2_head_dropout: float = 0.1
    # Disabled by default for fair comparison with FLDNet's single main output.
    BiSeNetV2_use_aux_heads: bool = False

    @property
    def input_channel(self) -> int:
        return self.BiSeNetV2_input_channel

    @property
    def num_classes(self) -> int:
        return self.BiSeNetV2_num_classes

    @property
    def detail_channels(self) -> Tuple[int, int, int]:
        return self.BiSeNetV2_detail_channels

    @property
    def semantic_channels(self) -> Tuple[int, int, int, int]:
        return self.BiSeNetV2_semantic_channels

    @property
    def semantic_stage_blocks(self) -> Tuple[int, int, int]:
        return self.BiSeNetV2_semantic_stage_blocks

    @property
    def head_mid_channels(self) -> int:
        return self.BiSeNetV2_head_mid_channels

    @property
    def aux_head_mid_channels(self) -> int:
        return self.BiSeNetV2_aux_head_mid_channels

    @property
    def head_dropout(self) -> float:
        return self.BiSeNetV2_head_dropout

    @property
    def use_aux_heads(self) -> bool:
        return self.BiSeNetV2_use_aux_heads


class BiSeNetV2Module(nn.Module):
    def __init__(self, cfg: BiSeNetV2ModuleConfig):
        super().__init__()
        self.cfg = cfg
        self.detail = DetailBranch(cfg.input_channel, cfg.detail_channels)
        self.semantic = SemanticBranch(
            cfg.input_channel,
            cfg.semantic_channels,
            cfg.semantic_stage_blocks,
        )
        self.bga = BGALayer(
            detail_channels=cfg.detail_channels[-1],
            semantic_channels=cfg.semantic_channels[-1],
            out_channels=cfg.detail_channels[-1],
        )
        self.head = SegHead(
            in_channels=cfg.detail_channels[-1],
            mid_channels=cfg.head_mid_channels,
            num_classes=cfg.num_classes,
            dropout=cfg.head_dropout,
        )
        self.use_aux_heads = cfg.use_aux_heads
        if self.use_aux_heads:
            self.aux3 = SegHead(
                in_channels=cfg.semantic_channels[1],
                mid_channels=cfg.aux_head_mid_channels,
                num_classes=cfg.num_classes,
                dropout=cfg.head_dropout,
            )
            self.aux4 = SegHead(
                in_channels=cfg.semantic_channels[2],
                mid_channels=cfg.aux_head_mid_channels,
                num_classes=cfg.num_classes,
                dropout=cfg.head_dropout,
            )
            self.aux5 = SegHead(
                in_channels=cfg.semantic_channels[3],
                mid_channels=cfg.aux_head_mid_channels,
                num_classes=cfg.num_classes,
                dropout=cfg.head_dropout,
            )

    def _forward_impl(self, x: Tensor, return_features: bool = False):
        input_size = x.shape[2:]
        detail = self.detail(x)
        semantic_feats = self.semantic(x)
        fused = self.bga(detail, semantic_feats["s5_ce"])
        logits = self.head(fused, input_size)

        if not return_features:
            return logits

        features: Dict[str, Tensor] = {
            "detail": detail,
            "semantic_s1": semantic_feats["s1"],
            "semantic_s3": semantic_feats["s3"],
            "semantic_s4": semantic_feats["s4"],
            "semantic_s5": semantic_feats["s5"],
            "semantic_s5_ce": semantic_feats["s5_ce"],
            "bga": fused,
            # FLDNet-style aliases for downstream experiment code.
            "enc_h2": semantic_feats["s1"],
            "enc_h4": semantic_feats["s3"],
            "enc_h8": semantic_feats["s4"],
            "enc_h16": semantic_feats["s5_ce"],
            "dec_h8": detail,
            "dec_h2": fused,
        }
        if self.use_aux_heads:
            features["aux3"] = self.aux3(semantic_feats["s3"], input_size)
            features["aux4"] = self.aux4(semantic_feats["s4"], input_size)
            features["aux5"] = self.aux5(semantic_feats["s5_ce"], input_size)
        return logits, features

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x, return_features=False)

    def forward_with_features(self, x: Tensor):
        return self._forward_impl(x, return_features=True)
