from dataclasses import dataclass
from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from src.module.swin_transformer import BasicLayer, PatchEmbed, PatchMerging


def _to_2tuple(value: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    if isinstance(value, int):
        return (value, value)
    return (int(value[0]), int(value[1]))


def _compatible_window_size(target_ws: int, resolution: Tuple[int, int]) -> int:
    height, width = resolution
    ws = min(int(target_ws), height, width)
    while ws > 1:
        if height % ws == 0 and width % ws == 0:
            return ws
        ws -= 1
    return 1


class SwinStage(nn.Module):
    def __init__(
        self,
        dim: int,
        input_resolution: Tuple[int, int],
        depth: int,
        num_heads: int,
        window_size: int,
        downsample: bool,
    ):
        super().__init__()
        self.blocks = BasicLayer(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=_compatible_window_size(window_size, input_resolution),
            mlp_ratio=4.0,
            qkv_bias=True,
            drop=0.0,
            attn_drop=0.0,
            drop_path=0.0,
            norm_layer=nn.LayerNorm,
            downsample=None,
        )
        self.downsample = PatchMerging(input_resolution, dim=dim, norm_layer=nn.LayerNorm) if downsample else None

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        skip = self.blocks(x)
        if self.downsample is None:
            return skip, skip
        return skip, self.downsample(skip)


class PatchExpand(nn.Module):
    def __init__(self, input_resolution: Tuple[int, int], dim: int, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.expand = nn.Linear(dim, 2 * dim, bias=False)
        self.norm = norm_layer(dim // 2)

    def forward(self, x: Tensor) -> Tensor:
        height, width = self.input_resolution
        batch_size, length, _ = x.shape
        if length != height * width:
            raise ValueError(f"PatchExpand expected L={height * width}, got {length}.")

        x = self.expand(x)
        channels = x.shape[-1]
        if channels % 4 != 0:
            raise ValueError(f"Expanded channels must be divisible by 4, got {channels}.")
        x = x.view(batch_size, height, width, channels)
        x = x.view(batch_size, height, width, 2, 2, channels // 4)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(batch_size, height * 2, width * 2, channels // 4)
        x = x.view(batch_size, -1, channels // 4)
        return self.norm(x)


class FinalPatchExpandX2(nn.Module):
    def __init__(self, input_resolution: Tuple[int, int], dim: int, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.expand = nn.Linear(dim, 4 * dim, bias=False)
        self.norm = norm_layer(dim)

    def forward(self, x: Tensor) -> Tensor:
        height, width = self.input_resolution
        batch_size, length, _ = x.shape
        if length != height * width:
            raise ValueError(f"FinalPatchExpandX2 expected L={height * width}, got {length}.")

        x = self.expand(x)
        channels = x.shape[-1]
        x = x.view(batch_size, height, width, 2, 2, channels // 4)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(batch_size, height * 2, width * 2, channels // 4)
        x = x.view(batch_size, -1, channels // 4)
        return self.norm(x)


class SwinDecoderBlock(nn.Module):
    def __init__(
        self,
        input_resolution: Tuple[int, int],
        dim: int,
        skip_dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
    ):
        super().__init__()
        self.input_resolution = input_resolution
        self.up = PatchExpand(input_resolution, dim)
        out_dim = dim // 2
        out_resolution = (input_resolution[0] * 2, input_resolution[1] * 2)
        self.concat_reduce = nn.Linear(out_dim + skip_dim, out_dim)
        self.blocks = BasicLayer(
            dim=out_dim,
            input_resolution=out_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=_compatible_window_size(window_size, out_resolution),
            mlp_ratio=4.0,
            qkv_bias=True,
            drop=0.0,
            attn_drop=0.0,
            drop_path=0.0,
            norm_layer=nn.LayerNorm,
            downsample=None,
        )

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = self.up(x)
        if x.shape[1] != skip.shape[1]:
            raise ValueError(f"Decoder skip length mismatch: up={x.shape[1]}, skip={skip.shape[1]}.")
        x = torch.cat([x, skip], dim=-1)
        x = self.concat_reduce(x)
        return self.blocks(x)


@dataclass
class SwinUNetModuleConfig:
    swin_unet_input_channel: int = 1
    swin_unet_out_channels: int = 1
    swin_unet_img_size: Union[int, Tuple[int, int]] = (256, 256)
    swin_unet_patch_size: int = 2
    swin_unet_embed_dim: int = 96
    swin_unet_depths: Tuple[int, int, int] = (2, 2, 2)
    swin_unet_decoder_depths: Tuple[int, int, int] = (2, 2, 2)
    swin_unet_num_heads: Tuple[int, int, int] = (3, 6, 12)
    swin_unet_bottleneck_depth: int = 2
    swin_unet_bottleneck_num_heads: int = 24
    swin_unet_window_size: int = 7


class SwinUNetModule(nn.Module):
    def __init__(self, cfg: SwinUNetModuleConfig):
        super().__init__()
        self.cfg = cfg
        self.img_size = _to_2tuple(cfg.swin_unet_img_size)
        self.patch_size = int(cfg.swin_unet_patch_size)
        self.embed_dim = int(cfg.swin_unet_embed_dim)
        self.depths = tuple(int(v) for v in cfg.swin_unet_depths)
        self.decoder_depths = tuple(int(v) for v in cfg.swin_unet_decoder_depths)
        self.num_heads = tuple(int(v) for v in cfg.swin_unet_num_heads)
        self.window_size = int(cfg.swin_unet_window_size)

        if len(self.depths) != 3 or len(self.decoder_depths) != 3 or len(self.num_heads) != 3:
            raise ValueError("SwinUNet uses exactly 3 encoder and 3 decoder stages in this exp_lite variant.")
        if self.img_size[0] % (self.patch_size * 8) != 0 or self.img_size[1] % (self.patch_size * 8) != 0:
            raise ValueError(
                "swin_unet_img_size must be divisible by swin_unet_patch_size * 8 "
                f"for 3 PatchMerging stages, got img_size={self.img_size}, patch_size={self.patch_size}."
            )

        self.patch_embed = PatchEmbed(
            img_size=self.img_size,
            patch_size=self.patch_size,
            in_chans=cfg.swin_unet_input_channel,
            embed_dim=self.embed_dim,
            norm_layer=nn.LayerNorm,
        )
        patch_resolution = tuple(self.patch_embed.patches_resolution)
        self.resolutions = [
            patch_resolution,
            (patch_resolution[0] // 2, patch_resolution[1] // 2),
            (patch_resolution[0] // 4, patch_resolution[1] // 4),
            (patch_resolution[0] // 8, patch_resolution[1] // 8),
        ]
        dims = [self.embed_dim, self.embed_dim * 2, self.embed_dim * 4, self.embed_dim * 8]
        self.dims = dims
        self.pos_drop = nn.Dropout(p=0.0)

        self.encoder0 = SwinStage(
            dim=dims[0],
            input_resolution=self.resolutions[0],
            depth=self.depths[0],
            num_heads=self.num_heads[0],
            window_size=self.window_size,
            downsample=True,
        )
        self.encoder1 = SwinStage(
            dim=dims[1],
            input_resolution=self.resolutions[1],
            depth=self.depths[1],
            num_heads=self.num_heads[1],
            window_size=self.window_size,
            downsample=True,
        )
        self.encoder2 = SwinStage(
            dim=dims[2],
            input_resolution=self.resolutions[2],
            depth=self.depths[2],
            num_heads=self.num_heads[2],
            window_size=self.window_size,
            downsample=True,
        )
        self.bottleneck = BasicLayer(
            dim=dims[3],
            input_resolution=self.resolutions[3],
            depth=int(cfg.swin_unet_bottleneck_depth),
            num_heads=int(cfg.swin_unet_bottleneck_num_heads),
            window_size=_compatible_window_size(self.window_size, self.resolutions[3]),
            mlp_ratio=4.0,
            qkv_bias=True,
            drop=0.0,
            attn_drop=0.0,
            drop_path=0.0,
            norm_layer=nn.LayerNorm,
            downsample=None,
        )

        self.decoder2 = SwinDecoderBlock(
            input_resolution=self.resolutions[3],
            dim=dims[3],
            skip_dim=dims[2],
            depth=self.decoder_depths[2],
            num_heads=self.num_heads[2],
            window_size=self.window_size,
        )
        self.decoder1 = SwinDecoderBlock(
            input_resolution=self.resolutions[2],
            dim=dims[2],
            skip_dim=dims[1],
            depth=self.decoder_depths[1],
            num_heads=self.num_heads[1],
            window_size=self.window_size,
        )
        self.decoder0 = SwinDecoderBlock(
            input_resolution=self.resolutions[1],
            dim=dims[1],
            skip_dim=dims[0],
            depth=self.decoder_depths[0],
            num_heads=self.num_heads[0],
            window_size=self.window_size,
        )
        self.final_expand = FinalPatchExpandX2(self.resolutions[0], dims[0])
        self.output = nn.Conv2d(dims[0], cfg.swin_unet_out_channels, kernel_size=1)

    def _tokens_to_map(self, x: Tensor, resolution: Tuple[int, int]) -> Tensor:
        batch_size, length, channels = x.shape
        height, width = resolution
        if length != height * width:
            raise ValueError(f"Cannot reshape tokens length {length} to resolution {resolution}.")
        return x.view(batch_size, height, width, channels).permute(0, 3, 1, 2).contiguous()

    def _forward_impl(self, x: Tensor, return_features: bool = False):
        input_size = tuple(x.shape[-2:])
        if input_size != self.img_size:
            raise ValueError(f"SwinUNet expects input size {self.img_size}, got {input_size}.")

        x0 = self.pos_drop(self.patch_embed(x))
        skip0, x1 = self.encoder0(x0)
        skip1, x2 = self.encoder1(x1)
        skip2, x3 = self.encoder2(x2)
        bottleneck = self.bottleneck(x3)

        dec2 = self.decoder2(bottleneck, skip2)
        dec1 = self.decoder1(dec2, skip1)
        dec0 = self.decoder0(dec1, skip0)
        out_tokens = self.final_expand(dec0)
        out_map = self._tokens_to_map(out_tokens, self.img_size)
        out = self.output(out_map)

        if return_features:
            features: Dict[str, Tensor] = {
                "enc_h2": self._tokens_to_map(skip0, self.resolutions[0]),
                "enc_h4": self._tokens_to_map(skip1, self.resolutions[1]),
                "enc_h8": self._tokens_to_map(skip2, self.resolutions[2]),
                "bottleneck_h16": self._tokens_to_map(bottleneck, self.resolutions[3]),
                "dec_h8": self._tokens_to_map(dec2, self.resolutions[2]),
                "dec_h4": self._tokens_to_map(dec1, self.resolutions[1]),
                "dec_h2": self._tokens_to_map(dec0, self.resolutions[0]),
            }
            return out, features
        return out

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x, return_features=False)

    def forward_with_features(self, x: Tensor):
        return self._forward_impl(x, return_features=True)
