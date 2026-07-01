from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.module.blocks.ridge_encoder import build_activation, build_norm


def _cfg_get(cfg, name, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


class DriftAwareFrequencyMixing(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_sizes: Sequence[int] = (5, 7),
        dilations: Sequence[int] = (1, 2),
        enable: bool = True,
        norm: str = "batch",
        activation: str = "gelu",
    ):
        super().__init__()
        self.enable = enable
        if not enable:
            self.net = nn.Identity()
            return
        branches = []
        for kernel_size in kernel_sizes:
            for dilation in dilations:
                pad_f = (kernel_size - 1) * dilation // 2
                branches.append(
                    nn.Sequential(
                        nn.Conv2d(
                            channels,
                            channels,
                            kernel_size=(1, kernel_size),
                            padding=(0, pad_f),
                            dilation=(1, dilation),
                            groups=channels,
                            bias=False,
                        ),
                        nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                        build_norm(norm, channels),
                        build_activation(activation),
                    )
                )
        self.branches = nn.ModuleList(branches)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * len(branches), channels, kernel_size=1, bias=False),
            build_norm(norm, channels),
            build_activation(activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enable:
            return x
        return x + self.fuse(torch.cat([branch(x) for branch in self.branches], dim=1))


class TemporalTransformerBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        depth: int = 1,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        heads = max(1, min(num_heads, channels))
        while channels % heads != 0 and heads > 1:
            heads -= 1
        layer = nn.TransformerEncoderLayer(
            d_model=channels,
            nhead=heads,
            dim_feedforward=int(channels * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, f = x.shape
        seq = x.permute(0, 3, 2, 1).reshape(b * f, t, c)
        seq = self.encoder(seq)
        return seq.reshape(b, f, t, c).permute(0, 3, 2, 1).contiguous()


class TemporalConvSSMBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 9,
        groups: int = 4,
        depth: int = 2,
        norm: str = "batch",
        activation: str = "gelu",
    ):
        super().__init__()
        pad = kernel_size // 2
        groups = max(1, min(groups, channels))
        while channels % groups != 0 and groups > 1:
            groups -= 1
        layers = []
        for _ in range(depth):
            layers.extend(
                [
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size=kernel_size,
                        padding=pad,
                        groups=groups,
                        bias=False,
                    ),
                    nn.GroupNorm(1, channels) if norm == "layer" else nn.BatchNorm1d(channels),
                    nn.GELU() if activation == "gelu" else nn.ReLU(inplace=True),
                    nn.Conv1d(channels, channels, kernel_size=1, bias=False),
                ]
            )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, f = x.shape
        seq = x.permute(0, 3, 1, 2).reshape(b * f, c, t)
        seq = seq + self.net(seq)
        return seq.reshape(b, f, c, t).permute(0, 2, 3, 1).contiguous()


class StageReasoner(nn.Module):
    def __init__(self, cfg, channels: int):
        super().__init__()
        reasoner_type = str(_cfg_get(cfg, "type", "temporal_transformer")).lower()
        norm = _cfg_get(cfg, "norm", "batch")
        activation = _cfg_get(cfg, "activation", "gelu")
        self.drift = DriftAwareFrequencyMixing(
            channels,
            kernel_sizes=_cfg_get(cfg, "drift_kernel_sizes", [5, 7]),
            dilations=_cfg_get(cfg, "drift_dilations", [1, 2]),
            enable=bool(_cfg_get(cfg, "use_drift_frequency_mixing", True)),
            norm=norm,
            activation=activation,
        )
        if reasoner_type == "conv_ssm":
            conv_cfg = _cfg_get(cfg, "conv_ssm", {})
            self.temporal = TemporalConvSSMBlock(
                channels,
                kernel_size=int(_cfg_get(conv_cfg, "kernel_size", 9)),
                groups=int(_cfg_get(conv_cfg, "groups", 4)),
                depth=int(_cfg_get(_cfg_get(cfg, "transformer", {}), "depth_per_stage", 1)),
                norm=norm,
                activation=activation,
            )
        else:
            if reasoner_type == "mamba":
                mamba_cfg = _cfg_get(cfg, "mamba", {})
                if not bool(_cfg_get(mamba_cfg, "fallback_to_transformer_if_missing", True)):
                    raise ImportError("mamba_ssm is not available in this implementation")
            trans_cfg = _cfg_get(cfg, "transformer", {})
            self.temporal = TemporalTransformerBlock(
                channels,
                num_heads=int(_cfg_get(trans_cfg, "num_heads", 4)),
                depth=int(_cfg_get(trans_cfg, "depth_per_stage", 1)),
                mlp_ratio=float(_cfg_get(trans_cfg, "mlp_ratio", 2.0)),
                dropout=float(_cfg_get(cfg, "dropout", 0.0)),
            )
        self.out_norm = build_norm(norm, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.drift(x)
        y = self.temporal(y)
        return self.out_norm(y + x)


class LineTokenPooler(nn.Module):
    def __init__(self, channels: int, token_dim: int, num_tokens: int, num_heads: int = 4, use_self_attn: bool = True):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(1, num_tokens, token_dim) * 0.02)
        self.to_token_dim = nn.Linear(channels, token_dim)
        heads = max(1, min(num_heads, token_dim))
        while token_dim % heads != 0 and heads > 1:
            heads -= 1
        self.cross_attn = nn.MultiheadAttention(token_dim, heads, batch_first=True)
        self.self_attn = (
            nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=token_dim,
                    nhead=heads,
                    dim_feedforward=token_dim * 2,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                ),
                num_layers=1,
            )
            if use_self_attn
            else nn.Identity()
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        b, c, t, f = feature.shape
        kv = feature.flatten(2).transpose(1, 2)
        kv = self.to_token_dim(kv)
        q = self.tokens.expand(b, -1, -1)
        tokens, _ = self.cross_attn(q, kv, kv, need_weights=False)
        return self.self_attn(tokens)


class LineIdentityReasoner(nn.Module):
    def __init__(self, cfg, channels_by_stage):
        super().__init__()
        self.cfg = cfg
        self.stages = [int(s) for s in _cfg_get(cfg, "stages", [2, 3, 4])]
        self.reasoners = nn.ModuleDict(
            {str(stage): StageReasoner(cfg, int(channels_by_stage[stage])) for stage in self.stages}
        )
        self.use_line_tokens = bool(_cfg_get(cfg, "use_line_tokens", True))
        self.use_token_feedback = bool(_cfg_get(cfg, "use_token_feedback", True))
        self.token_feedback_mode = str(_cfg_get(cfg, "token_feedback_mode", "cross_attn")).lower()
        self.token_dim = int(_cfg_get(cfg, "token_dim", 256))
        num_heads = int(_cfg_get(_cfg_get(cfg, "transformer", {}), "num_heads", 4))

        deepest_stage = self.stages[-1]
        self.token_pooler: Optional[LineTokenPooler] = None
        if self.use_line_tokens:
            self.token_pooler = LineTokenPooler(
                int(channels_by_stage[deepest_stage]),
                self.token_dim,
                int(_cfg_get(cfg, "num_line_tokens", 16)),
                num_heads=num_heads,
                use_self_attn=bool(_cfg_get(cfg, "use_token_self_attn", True)),
            )
        self.feedback = nn.ModuleDict()
        if self.use_line_tokens and self.use_token_feedback and self.token_feedback_mode != "none":
            # The deepest stage is used to pool line tokens; decoder feedback is applied
            # to skip stages only, so avoid creating unused feedback parameters there.
            for stage in self.stages[:-1]:
                ch = int(channels_by_stage[stage])
                self.feedback[str(stage)] = nn.Sequential(
                    nn.Linear(self.token_dim, ch),
                    nn.Sigmoid() if self.token_feedback_mode == "additive_gate" else nn.Identity(),
                )

    def forward(self, features, ridge_logits=None):
        global_features: Dict[int, torch.Tensor] = {}
        for stage in self.stages:
            global_features[stage] = self.reasoners[str(stage)](features[stage])

        line_tokens = None
        if self.token_pooler is not None:
            line_tokens = self.token_pooler(global_features[self.stages[-1]])

        if line_tokens is not None and self.feedback:
            token_summary = line_tokens.mean(dim=1)
            for stage in self.stages:
                if str(stage) not in self.feedback:
                    continue
                feedback = self.feedback[str(stage)](token_summary).unsqueeze(-1).unsqueeze(-1)
                if self.token_feedback_mode == "additive_gate":
                    global_features[stage] = global_features[stage] * (1.0 + feedback)
                else:
                    global_features[stage] = global_features[stage] + feedback

        return global_features, line_tokens
