"""FreqLineNetV3: a compact continuously interacting local/global network."""

from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _value(cfg: Any, name: str, default: Any) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _groups(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


def _norm(channels: int, kind: str) -> nn.Module:
    if kind == "batch":
        return nn.BatchNorm2d(channels)
    if kind != "group":
        raise ValueError(f"Unsupported norm: {kind}")
    return nn.GroupNorm(_groups(channels), channels)


def _activation(kind: str) -> nn.Module:
    if kind == "relu":
        return nn.ReLU(inplace=False)
    if kind != "gelu":
        raise ValueError(f"Unsupported activation: {kind}")
    return nn.GELU()


class ConvNormAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int] = (3, 3),
        stride: Tuple[int, int] = (1, 1),
        norm: str = "group",
        activation: str = "gelu",
    ):
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            _norm(out_channels, norm),
            _activation(activation),
        )


class AnisotropicLocalBlock(nn.Module):
    """Local ridge extraction with anisotropic and dilated depthwise branches."""

    def __init__(
        self,
        channels: int,
        kernel_frequency: int = 5,
        kernel_temporal: int = 7,
        dilations: Sequence[int] = (1, 2, 3),
        norm: str = "group",
        activation: str = "gelu",
        use_local_contrast: bool = True,
    ):
        super().__init__()
        if kernel_frequency % 2 == 0 or kernel_temporal % 2 == 0:
            raise ValueError("Anisotropic kernels must be odd.")
        self.frequency_branch = nn.Conv2d(
            channels, channels, (1, kernel_frequency),
            padding=(0, kernel_frequency // 2), groups=channels, bias=False,
        )
        self.temporal_branch = nn.Conv2d(
            channels, channels, (kernel_temporal, 1),
            padding=(kernel_temporal // 2, 0), groups=channels, bias=False,
        )
        self.dilated_branches = nn.ModuleList(
            nn.Conv2d(
                channels, channels, 3, padding=int(dilation), dilation=int(dilation),
                groups=channels, bias=False,
            )
            for dilation in dilations
        )
        branch_count = 2 + len(self.dilated_branches)
        self.fuse = nn.Sequential(
            nn.Conv2d(branch_count * channels, channels, 1, bias=False),
            _norm(channels, norm),
            _activation(activation),
        )
        self.use_local_contrast = use_local_contrast
        if use_local_contrast:
            self.contrast_gate = nn.Conv2d(4 * channels, channels, 1)
            nn.init.zeros_(self.contrast_gate.weight)
            nn.init.constant_(self.contrast_gate.bias, -2.0)

    def forward(self, x: Tensor) -> Tensor:
        branches = [self.frequency_branch(x), self.temporal_branch(x)]
        branches.extend(branch(x) for branch in self.dilated_branches)
        update = self.fuse(torch.cat(branches, dim=1))
        if self.use_local_contrast:
            local_average = F.avg_pool2d(x, 3, stride=1, padding=1)
            local_maximum = F.max_pool2d(x, 3, stride=1, padding=1)
            contrast = x - local_average
            gate = torch.sigmoid(
                self.contrast_gate(torch.cat((x, local_average, local_maximum, contrast), dim=1))
            )
            update = update * gate
        return x + update


class TemporalTransformerLayer(nn.Module):
    """Pre-norm temporal self-attention and MLP."""

    def __init__(self, channels: int, num_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        self.norm1 = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(channels)
        hidden = max(channels, int(channels * mlp_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        normalized = self.norm1(x)
        attended = self.attention(normalized, normalized, normalized, need_weights=False)[0]
        x = x + attended
        return x + self.mlp(self.norm2(x))


class TemporalGlobalBlock(nn.Module):
    """Finite frequency mixing followed by attention over time for each frequency bin."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        depth: int = 1,
        mlp_ratio: float = 2.0,
        frequency_kernel: int = 5,
        dropout: float = 0.0,
        sequence_chunk_size: int = 1024,
    ):
        super().__init__()
        if frequency_kernel % 2 == 0:
            raise ValueError("frequency_kernel must be odd.")
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        self.frequency_mixing = nn.Conv2d(
            channels, channels, (1, frequency_kernel),
            padding=(0, frequency_kernel // 2), groups=channels, bias=False,
        )
        self.temporal_position = nn.Conv2d(
            channels, channels, (3, 1), padding=(1, 0), groups=channels, bias=False
        )
        self.layers = nn.ModuleList(
            TemporalTransformerLayer(channels, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        )
        self.sequence_chunk_size = int(sequence_chunk_size)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.frequency_mixing(x)
        x = x + self.temporal_position(x)
        batch, channels, frames, frequencies = x.shape
        sequence = x.permute(0, 3, 2, 1).reshape(batch * frequencies, frames, channels)
        for layer in self.layers:
            if self.sequence_chunk_size > 0 and sequence.shape[0] > self.sequence_chunk_size:
                sequence = torch.cat(
                    [layer(chunk) for chunk in sequence.split(self.sequence_chunk_size, dim=0)], dim=0
                )
            else:
                sequence = layer(sequence)
        return sequence.reshape(batch, frequencies, frames, channels).permute(0, 3, 2, 1)


class CLGIBlock(nn.Module):
    """Continuous bidirectional residual interaction between local and global streams."""

    def __init__(
        self,
        channels: int,
        use_ridge_guidance: bool = True,
        use_difference_feature: bool = True,
        identity_init: bool = True,
        gate_mode: str = "amplify_only",
        use_layerscale: bool = False,
        gate_beta: float = 0.25,
        layer_scale_mode: str = "direct",
        layer_scale_max: float = 0.1,
    ):
        super().__init__()
        self.use_ridge_guidance = use_ridge_guidance
        self.use_difference_feature = use_difference_feature
        if gate_mode not in ("amplify_only", "centered_sigmoid", "bounded_tanh"):
            raise ValueError(f"Unsupported CLGI gate_mode: {gate_mode}")
        self.gate_mode = gate_mode
        self.use_layerscale = bool(use_layerscale)
        if gate_beta <= 0.0 or gate_beta > 1.0:
            raise ValueError(f"gate_beta must be in (0, 1], got {gate_beta}")
        if layer_scale_mode not in ("direct", "bounded_tanh"):
            raise ValueError(f"Unsupported layer_scale_mode: {layer_scale_mode}")
        if layer_scale_max <= 0.0:
            raise ValueError(f"layer_scale_max must be positive, got {layer_scale_max}")
        self.gate_beta = float(gate_beta)
        self.layer_scale_mode = layer_scale_mode
        self.layer_scale_max = float(layer_scale_max)
        self.last_gate_reg = None
        self.ridge_gate = nn.Conv2d(channels, channels, 1)
        projection_channels = channels * (2 if use_difference_feature else 1)
        self.local_to_global = nn.Conv2d(projection_channels, channels, 1)
        self.global_to_local = nn.Conv2d(projection_channels, channels, 1)
        initial_gamma = 1e-3
        if self.layer_scale_mode == "bounded_tanh":
            initial_theta = torch.full(
                (1, channels, 1, 1),
                float(torch.atanh(torch.tensor(initial_gamma / self.layer_scale_max))),
            )
            self.gamma_l2g = nn.Parameter(initial_theta)
            self.gamma_g2l = nn.Parameter(initial_theta.clone())
        else:
            self.gamma_l2g = nn.Parameter(torch.full((1, channels, 1, 1), initial_gamma))
            self.gamma_g2l = nn.Parameter(torch.full((1, channels, 1, 1), initial_gamma))
        if identity_init:
            nn.init.zeros_(self.local_to_global.weight)
            nn.init.zeros_(self.local_to_global.bias)
            nn.init.zeros_(self.global_to_local.weight)
            nn.init.constant_(
                self.global_to_local.bias,
                0.0 if self.gate_mode in ("centered_sigmoid", "bounded_tanh") else -6.0,
            )
            nn.init.zeros_(self.ridge_gate.weight)
            nn.init.zeros_(self.ridge_gate.bias)

    def _with_difference(self, primary: Tensor, other: Tensor) -> Tensor:
        if not self.use_difference_feature:
            return primary
        return torch.cat((primary, torch.abs(primary - other)), dim=1)

    def _layer_scale(self, parameter: Tensor) -> Tensor:
        if self.layer_scale_mode == "bounded_tanh":
            return self.layer_scale_max * torch.tanh(parameter)
        return parameter

    def forward(self, local: Tensor, global_: Tensor) -> Tuple[Tensor, Tensor]:
        if local.shape != global_.shape:
            raise ValueError(f"CLGI stream shape mismatch: {local.shape} != {global_.shape}")
        ridge = torch.sigmoid(self.ridge_gate(local)) if self.use_ridge_guidance else 1.0
        global_update = self.local_to_global(self._with_difference(local * ridge, global_))
        gamma_l2g = self._layer_scale(self.gamma_l2g)
        gamma_g2l = self._layer_scale(self.gamma_g2l)
        if self.use_layerscale:
            global_update = gamma_l2g * global_update
        updated_global = global_ + global_update
        gate_logits = self.global_to_local(self._with_difference(updated_global, local))
        gate_probability = torch.sigmoid(gate_logits)
        if self.gate_mode == "centered_sigmoid":
            scale = 2.0 * gate_probability
        elif self.gate_mode == "bounded_tanh":
            scale = 1.0 + self.gate_beta * torch.tanh(gate_logits)
        else:
            scale = 1.0 + gate_probability
        local_update = local * (scale - 1.0)
        updated_local = local + gamma_g2l * local_update if self.use_layerscale else local * scale
        self.last_gate_reg = ((scale - 1.0) ** 2).mean()
        self.last_stats = {
            "gate_mean": scale.detach().mean(),
            "gate_min": scale.detach().amin(),
            "gate_max": scale.detach().amax(),
            "gate_reg": self.last_gate_reg.detach(),
            "gamma_l2g": gamma_l2g.detach().mean(),
            "gamma_g2l": gamma_g2l.detach().mean(),
        }
        return updated_local, updated_global


class StreamTransition(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: Sequence[int], norm: str, activation: str):
        super().__init__()
        stride_pair = (int(stride[0]), int(stride[1]))
        self.projection = ConvNormAct(
            in_channels, out_channels, (3, 3), stride_pair, norm, activation
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.projection(x)


class DecoderFusionBlock(nn.Module):
    def __init__(
        self,
        decoder_in: int,
        skip_channels: int,
        out_channels: int,
        use_difference_feature: bool,
        norm: str,
        activation: str,
        difference_mode: str = "raw",
        difference_gate_identity_init: bool = True,
        use_global_supported_local_gate: bool = False,
        local_gate_beta: float = 0.25,
        local_gate_identity_init: bool = True,
    ):
        super().__init__()
        self.use_difference_feature = use_difference_feature
        if difference_mode not in ("raw", "gated", "none"):
            raise ValueError(f"Unsupported decoder difference_mode: {difference_mode}")
        self.difference_mode = difference_mode if use_difference_feature else "none"
        self.use_global_supported_local_gate = bool(use_global_supported_local_gate)
        self.local_gate_beta = float(local_gate_beta)
        self.align = nn.Conv2d(decoder_in, out_channels, 1, bias=False)
        concat_channels = out_channels + 2 * skip_channels
        if self.difference_mode != "none":
            concat_channels += skip_channels
        self.local_skip_gate = nn.Conv2d(2 * skip_channels, skip_channels, 1)
        self.difference_gate = nn.Conv2d(2 * skip_channels, skip_channels, 1)
        if local_gate_identity_init:
            nn.init.zeros_(self.local_skip_gate.weight)
            nn.init.zeros_(self.local_skip_gate.bias)
        if difference_gate_identity_init:
            nn.init.zeros_(self.difference_gate.weight)
            nn.init.constant_(self.difference_gate.bias, 2.1972246)
        self.last_stats: Dict[str, Tensor] = {}
        self.fusion = nn.Sequential(
            ConvNormAct(concat_channels, out_channels, norm=norm, activation=activation),
            ConvNormAct(out_channels, out_channels, norm=norm, activation=activation),
        )

    def forward(self, decoder: Tensor, local: Tensor, global_: Tensor) -> Tensor:
        decoder = F.interpolate(decoder, size=local.shape[-2:], mode="bilinear", align_corners=False)
        residual = self.align(decoder)
        difference = torch.abs(local - global_)
        if self.use_global_supported_local_gate:
            support_logits = self.local_skip_gate(torch.cat((global_, difference), dim=1))
            local_scale = 1.0 + self.local_gate_beta * torch.tanh(support_logits)
            filtered_local = local * local_scale
        else:
            local_scale = local.new_ones((1, 1, 1, 1))
            filtered_local = local
        if self.difference_mode == "gated":
            difference_weight = torch.sigmoid(self.difference_gate(torch.cat((local, global_), dim=1)))
            filtered_difference = difference * difference_weight
        else:
            difference_weight = local.new_ones((1, 1, 1, 1))
            filtered_difference = difference
        parts = [residual, filtered_local, global_]
        if self.difference_mode != "none":
            parts.append(filtered_difference)
        self.last_stats = {
            "local_gate_mean": local_scale.detach().mean(),
            "local_gate_min": local_scale.detach().amin(),
            "local_gate_max": local_scale.detach().amax(),
            "difference_gate_mean": difference_weight.detach().mean(),
        }
        return residual + self.fusion(torch.cat(parts, dim=1))


class LocalGlobalDecoder(nn.Module):
    def __init__(
        self,
        encoder_channels: Sequence[int],
        decoder_channels: Sequence[int],
        use_difference_feature: bool = True,
        norm: str = "group",
        activation: str = "gelu",
        difference_mode: str = "raw",
        difference_gate_identity_init: bool = True,
        use_global_supported_local_gate: bool = False,
        local_gate_beta: float = 0.25,
        local_gate_identity_init: bool = True,
    ):
        super().__init__()
        if len(encoder_channels) != 4 or len(decoder_channels) != 4:
            raise ValueError("FreqLineNetV3 decoder expects four stages.")
        deepest = encoder_channels[-1]
        self.difference_mode = difference_mode if use_difference_feature else "none"
        self.use_global_supported_local_gate = bool(use_global_supported_local_gate)
        self.local_gate_beta = float(local_gate_beta)
        initial_inputs = deepest * (3 if self.difference_mode != "none" else 2)
        self.initial = ConvNormAct(
            initial_inputs, decoder_channels[0], norm=norm, activation=activation
        )
        self.deepest_local_skip_gate = nn.Conv2d(2 * deepest, deepest, 1)
        self.deepest_difference_gate = nn.Conv2d(2 * deepest, deepest, 1)
        if local_gate_identity_init:
            nn.init.zeros_(self.deepest_local_skip_gate.weight)
            nn.init.zeros_(self.deepest_local_skip_gate.bias)
        if difference_gate_identity_init:
            nn.init.zeros_(self.deepest_difference_gate.weight)
            nn.init.constant_(self.deepest_difference_gate.bias, 2.1972246)
        self.last_stats: Dict[str, Tensor] = {}
        self.blocks = nn.ModuleList(
            DecoderFusionBlock(
                decoder_channels[index], encoder_channels[2 - index], decoder_channels[index + 1],
                use_difference_feature, norm, activation, difference_mode,
                difference_gate_identity_init, use_global_supported_local_gate,
                local_gate_beta, local_gate_identity_init,
            )
            for index in range(3)
        )

    def forward(self, local_skips: Sequence[Tensor], global_skips: Sequence[Tensor]) -> Tuple[Tensor, List[Tensor]]:
        deepest_local = local_skips[-1]
        deepest_global = global_skips[-1]
        deepest_difference = torch.abs(deepest_local - deepest_global)
        if self.use_global_supported_local_gate:
            deepest_support = self.deepest_local_skip_gate(torch.cat((deepest_global, deepest_difference), dim=1))
            deepest_scale = 1.0 + self.local_gate_beta * torch.tanh(deepest_support)
            deepest_local = deepest_local * deepest_scale
        else:
            deepest_scale = deepest_local.new_ones((1, 1, 1, 1))
        if self.difference_mode == "gated":
            deepest_weight = torch.sigmoid(self.deepest_difference_gate(torch.cat((local_skips[-1], global_skips[-1]), dim=1)))
            deepest_difference = deepest_difference * deepest_weight
        else:
            deepest_weight = deepest_local.new_ones((1, 1, 1, 1))
        deepest_parts = [deepest_local, deepest_global]
        if self.difference_mode != "none":
            deepest_parts.append(deepest_difference)
        decoder = self.initial(torch.cat(deepest_parts, dim=1))
        features = [decoder]
        for index, block in enumerate(self.blocks):
            skip_index = 2 - index
            decoder = block(decoder, local_skips[skip_index], global_skips[skip_index])
            features.append(decoder)
        self.last_stats = {
            "local_gate_mean": deepest_scale.detach().mean(),
            "local_gate_min": deepest_scale.detach().amin(),
            "local_gate_max": deepest_scale.detach().amax(),
            "difference_gate_mean": deepest_weight.detach().mean(),
        }
        for index, block in enumerate(self.blocks):
            for name, value in block.last_stats.items():
                self.last_stats[f"block{index + 1}_{name}"] = value
        return decoder, features


class FreqLineNetV3(nn.Module):
    """Four-stage local/global line segmentation network returning logits."""

    def __init__(
        self,
        in_channels: int,
        channels: Sequence[int],
        depths: Sequence[int],
        downsample_strides: Sequence[Sequence[int]],
        local_cfg: Any,
        global_cfg: Any,
        interaction_cfg: Any,
        decoder_cfg: Any,
    ):
        super().__init__()
        if not (len(channels) == len(depths) == len(downsample_strides) == 4):
            raise ValueError("channels, depths and downsample_strides must each have four entries.")
        if list(downsample_strides[0]) != [1, 1]:
            raise ValueError("Stage 1 must preserve both time and frequency resolution.")
        if _value(global_cfg, "type", "temporal_transformer") != "temporal_transformer":
            raise ValueError("FreqLineNetV3 supports only temporal_transformer global blocks.")
        if not _value(interaction_cfg, "enable", True):
            raise ValueError("CLGI interaction is required at every FreqLineNetV3 stage.")
        if _value(decoder_cfg, "upsample", "bilinear") != "bilinear":
            raise ValueError("FreqLineNetV3 decoder supports only bilinear upsampling.")
        norm = _value(local_cfg, "norm", "group")
        activation = _value(local_cfg, "activation", "gelu")
        self.stem = nn.Sequential(
            ConvNormAct(in_channels, channels[0], (3, 7), norm=norm, activation=activation),
            ConvNormAct(channels[0], channels[0], (3, 3), norm=norm, activation=activation),
        )
        self.global_stem = nn.Conv2d(channels[0], channels[0], 1)
        heads = list(_value(global_cfg, "num_heads", [2, 4, 4, 8]))
        global_depths = list(_value(global_cfg, "depths", [1, 1, 1, 2]))
        self.local_stages = nn.ModuleList()
        self.global_stages = nn.ModuleList()
        self.interactions = nn.ModuleList()
        for index, channel_count in enumerate(channels):
            self.local_stages.append(nn.Sequential(*[
                AnisotropicLocalBlock(
                    channel_count,
                    _value(local_cfg, "kernel_frequency", 5),
                    _value(local_cfg, "kernel_temporal", 7),
                    _value(local_cfg, "dilations", [1, 2, 3]),
                    norm,
                    activation,
                    _value(local_cfg, "use_local_contrast", True),
                )
                for _ in range(int(depths[index]))
            ]))
            self.global_stages.append(TemporalGlobalBlock(
                channel_count,
                int(heads[index]),
                int(global_depths[index]),
                float(_value(global_cfg, "mlp_ratio", 2.0)),
                int(_value(global_cfg, "frequency_kernel", 5)),
                float(_value(global_cfg, "dropout", 0.0)),
                int(_value(global_cfg, "sequence_chunk_size", 1024)),
            ))
            self.interactions.append(CLGIBlock(
                channel_count,
                _value(interaction_cfg, "use_ridge_guidance", True),
                _value(interaction_cfg, "use_difference_feature", True),
                _value(interaction_cfg, "identity_init", True),
                _value(interaction_cfg, "gate_mode", "amplify_only"),
                _value(interaction_cfg, "use_layerscale", False),
                _value(interaction_cfg, "gate_beta", 0.25),
                _value(interaction_cfg, "layer_scale_mode", "direct"),
                _value(interaction_cfg, "layer_scale_max", 0.1),
            ))
        # A stage's interaction happens before the transition described by the next stage's stride.
        self.local_transitions = nn.ModuleList()
        self.global_transitions = nn.ModuleList()
        for index in range(3):
            stride = downsample_strides[index + 1]
            self.local_transitions.append(StreamTransition(channels[index], channels[index + 1], stride, norm, activation))
            self.global_transitions.append(StreamTransition(channels[index], channels[index + 1], stride, norm, activation))
        decoder_channels = list(_value(decoder_cfg, "channels", [256, 128, 64, 32]))
        self.decoder = LocalGlobalDecoder(
            channels,
            decoder_channels,
            _value(decoder_cfg, "use_difference_feature", True),
            norm,
            activation,
            _value(decoder_cfg, "difference_mode", "raw"),
            _value(decoder_cfg, "difference_gate_identity_init", True),
            _value(decoder_cfg, "use_global_supported_local_gate", False),
            _value(decoder_cfg, "local_gate_beta", 0.25),
            _value(decoder_cfg, "local_gate_identity_init", True),
        )
        self.segmentation_head = nn.Conv2d(decoder_channels[-1], 1, 1)

    def forward_with_features(self, x: Tensor) -> Tuple[Tensor, Dict[str, List[Tensor]]]:
        input_size = x.shape[-2:]
        local = self.stem(x)
        global_ = self.global_stem(local)
        local_skips: List[Tensor] = []
        global_skips: List[Tensor] = []
        for index in range(4):
            local = self.local_stages[index](local)
            global_ = self.global_stages[index](global_)
            local, global_ = self.interactions[index](local, global_)
            local_skips.append(local)
            global_skips.append(global_)
            if index < 3:
                local = self.local_transitions[index](local)
                global_ = self.global_transitions[index](global_)
        decoder, decoder_features = self.decoder(local_skips, global_skips)
        logits = self.segmentation_head(decoder)
        if logits.shape[-2:] != input_size:
            logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
        return logits, {
            "local": local_skips,
            "global": global_skips,
            "decoder": decoder_features,
            "decoder_stats": dict(self.decoder.last_stats),
        }

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_with_features(x)[0]
