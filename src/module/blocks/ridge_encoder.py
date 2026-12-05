from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cfg_get(cfg, name, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _as_tuple(value, length=None):
    if value is None:
        return None
    if isinstance(value, tuple):
        out = value
    elif isinstance(value, list):
        out = tuple(value)
    else:
        out = (value,)
    if length is not None and len(out) != length:
        raise ValueError(f"Expected tuple length {length}, got {out}")
    return out


def build_norm(norm: str, channels: int) -> nn.Module:
    norm = (norm or "batch").lower()
    if norm == "batch":
        return nn.BatchNorm2d(channels)
    if norm == "group":
        groups = min(8, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    if norm == "layer":
        return nn.GroupNorm(1, channels)
    if norm in {"none", "identity"}:
        return nn.Identity()
    raise ValueError(f"Unknown norm: {norm}")


def build_activation(name: str) -> nn.Module:
    name = (name or "gelu").lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU(inplace=True)
    if name in {"none", "identity"}:
        return nn.Identity()
    raise ValueError(f"Unknown activation: {name}")


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size,
        stride=(1, 1),
        padding=None,
        dilation=(1, 1),
        groups: int = 1,
        norm: str = "batch",
        activation: str = "gelu",
    ):
        super().__init__()
        if padding is None:
            if isinstance(kernel_size, int):
                k_t, k_f = kernel_size, kernel_size
            else:
                k_t, k_f = kernel_size
            if isinstance(dilation, int):
                d_t, d_f = dilation, dilation
            else:
                d_t, d_f = dilation
            padding = ((k_t - 1) * d_t // 2, (k_f - 1) * d_f // 2)
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            build_norm(norm, out_ch),
            build_activation(activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LocalContrastGate(nn.Module):
    def __init__(self, channels: int, norm: str = "batch", activation: str = "gelu"):
        super().__init__()
        hidden = max(channels // 4, 8)
        self.net = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=False),
            build_norm(norm, hidden),
            build_activation(activation),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        maxv = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        contrast = torch.cat([x - avg, x - maxv], dim=1)
        return self.net(contrast)


class RidgeBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: Tuple[int, int] = (1, 1),
        use_frequency_narrow_branch: bool = True,
        use_temporal_ridge_branch: bool = True,
        use_dilated_strip_branch: bool = True,
        use_local_contrast_gate: bool = True,
        kernel_frequency: int = 7,
        kernel_temporal: int = 7,
        dilations: Sequence[int] = (1, 2, 3),
        norm: str = "batch",
        activation: str = "gelu",
        use_residual: bool = True,
    ):
        super().__init__()
        self.use_residual = use_residual
        branch_flags = [
            use_frequency_narrow_branch,
            use_temporal_ridge_branch,
            use_dilated_strip_branch,
        ]
        n_branches = max(sum(1 for flag in branch_flags if flag), 1)
        branch_ch = max(out_ch // n_branches, 1)
        branches: List[nn.Module] = []

        if use_frequency_narrow_branch:
            branches.append(
                ConvNormAct(
                    in_ch,
                    branch_ch,
                    kernel_size=(1, kernel_frequency),
                    stride=stride,
                    norm=norm,
                    activation=activation,
                )
            )
        if use_temporal_ridge_branch:
            branches.append(
                ConvNormAct(
                    in_ch,
                    branch_ch,
                    kernel_size=(kernel_temporal, 1),
                    stride=stride,
                    norm=norm,
                    activation=activation,
                )
            )
        if use_dilated_strip_branch:
            dilated_layers = []
            for dilation in dilations:
                dilated_layers.append(
                    nn.Sequential(
                        nn.Conv2d(
                            in_ch,
                            in_ch,
                            kernel_size=(3, 3),
                            stride=stride,
                            padding=(dilation, dilation),
                            dilation=(dilation, dilation),
                            groups=in_ch,
                            bias=False,
                        ),
                        nn.Conv2d(in_ch, branch_ch, kernel_size=1, bias=False),
                        build_norm(norm, branch_ch),
                        build_activation(activation),
                    )
                )
            branches.append(_MeanBranch(dilated_layers))

        if not branches:
            branches.append(
                ConvNormAct(
                    in_ch,
                    branch_ch,
                    kernel_size=3,
                    stride=stride,
                    norm=norm,
                    activation=activation,
                )
            )

        self.branches = nn.ModuleList(branches)
        self.fuse = nn.Sequential(
            nn.Conv2d(branch_ch * len(branches), out_ch, kernel_size=1, bias=False),
            build_norm(norm, out_ch),
            build_activation(activation),
        )
        self.gate = (
            LocalContrastGate(out_ch, norm=norm, activation=activation)
            if use_local_contrast_gate
            else None
        )
        self.shortcut = (
            nn.Identity()
            if stride == (1, 1) and in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                build_norm(norm, out_ch),
            )
        )
        self.out_act = build_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([branch(x) for branch in self.branches], dim=1)
        out = self.fuse(out)
        if self.gate is not None:
            out = out * self.gate(out)
        if self.use_residual:
            out = out + self.shortcut(x)
        return self.out_act(out)


class _MeanBranch(nn.Module):
    def __init__(self, branches: Sequence[nn.Module]):
        super().__init__()
        self.branches = nn.ModuleList(branches)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ys = [branch(x) for branch in self.branches]
        return torch.stack(ys, dim=0).mean(dim=0)


class NarrowbandRidgeEncoder(nn.Module):
    def __init__(self, cfg, in_channels: int):
        super().__init__()
        self.cfg = cfg
        channels = list(_cfg_get(cfg, "channels", [32, 64, 128, 256, 512]))
        depths = list(_cfg_get(cfg, "depths", [1, 1, 2, 2, 2]))
        if len(channels) != len(depths):
            raise ValueError("nre.channels and nre.depths must have the same length")
        strides = _cfg_get(cfg, "downsample_strides", None)
        if strides is None:
            preserve = bool(_cfg_get(cfg, "preserve_frequency_downsample", True))
            strides = [(1, 1), (2, 1), (2, 2), (2, 2), (2, 2)] if preserve else [(1, 1)] + [(2, 2)] * (len(channels) - 1)
        strides = [tuple(s) for s in strides]
        if len(strides) != len(channels):
            raise ValueError("nre.downsample_strides must match nre.channels")

        norm = _cfg_get(cfg, "norm", "batch")
        activation = _cfg_get(cfg, "activation", "gelu")
        blocks = []
        prev_ch = in_channels
        for stage_idx, (out_ch, depth, stride) in enumerate(zip(channels, depths, strides)):
            stage_blocks = []
            for block_idx in range(depth):
                block_stride = stride if block_idx == 0 else (1, 1)
                stage_blocks.append(
                    RidgeBlock(
                        prev_ch,
                        out_ch,
                        stride=block_stride,
                        use_frequency_narrow_branch=bool(_cfg_get(cfg, "use_frequency_narrow_branch", True)),
                        use_temporal_ridge_branch=bool(_cfg_get(cfg, "use_temporal_ridge_branch", True)),
                        use_dilated_strip_branch=bool(_cfg_get(cfg, "use_dilated_strip_branch", True)),
                        use_local_contrast_gate=bool(_cfg_get(cfg, "use_local_contrast_gate", True)),
                        kernel_frequency=int(_cfg_get(cfg, "kernel_frequency", 7)),
                        kernel_temporal=int(_cfg_get(cfg, "kernel_temporal", 7)),
                        dilations=_cfg_get(cfg, "dilations", [1, 2, 3]),
                        norm=norm,
                        activation=activation,
                        use_residual=bool(_cfg_get(cfg, "use_residual", True)),
                    )
                )
                prev_ch = out_ch
            blocks.append(nn.Sequential(*stage_blocks))
        self.stages = nn.ModuleList(blocks)
        self.channels = channels
        self.ridge_head = (
            nn.Conv2d(channels[0], 1, kernel_size=1)
            if bool(_cfg_get(cfg, "ridge_head", True))
            else None
        )

    def forward(self, x: torch.Tensor, *, return_ridge: bool = True):
        features = []
        out = x
        for stage in self.stages:
            out = stage(out)
            features.append(out)
        ridge_logits: Optional[torch.Tensor] = None
        if return_ridge and self.ridge_head is not None:
            ridge_logits = self.ridge_head(features[0])
            if ridge_logits.shape[-2:] != x.shape[-2:]:
                ridge_logits = F.interpolate(
                    ridge_logits,
                    size=x.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
        return features, ridge_logits
