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


class HeadBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: str = "batch", activation: str = "gelu"):
        super().__init__()
        hidden = max(in_ch // 2, out_ch)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1, bias=False),
            build_norm(norm, hidden),
            build_activation(activation),
            nn.Conv2d(hidden, out_ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PGLGHeads(nn.Module):
    def __init__(self, cfg, in_ch: int, num_classes: int = 1):
        super().__init__()
        norm = _cfg_get(cfg, "norm", "batch")
        activation = _cfg_get(cfg, "activation", "gelu")
        self.seg_head_enabled = bool(_cfg_get(cfg, "seg_head", True))
        self.centerline_head_enabled = bool(_cfg_get(cfg, "centerline_head", True))
        self.affinity_head_enabled = bool(_cfg_get(cfg, "affinity_head", False))
        self.ridge_aux_head_enabled = bool(_cfg_get(cfg, "ridge_aux_head", True))
        self.deep_supervision_enabled = bool(_cfg_get(cfg, "deep_supervision", False))
        self.affinity_directions = int(_cfg_get(cfg, "affinity_directions", 2))

        if not self.seg_head_enabled:
            raise ValueError("PGLGHeads requires seg_head=true because seg is the primary output")
        self.seg_head = HeadBlock(in_ch, num_classes, norm=norm, activation=activation)
        self.center_head = (
            HeadBlock(in_ch, 1, norm=norm, activation=activation)
            if self.centerline_head_enabled
            else None
        )
        self.affinity_head = (
            HeadBlock(in_ch, self.affinity_directions, norm=norm, activation=activation)
            if self.affinity_head_enabled
            else None
        )
        self.aux_head = (
            HeadBlock(in_ch, 1, norm=norm, activation=activation)
            if self.deep_supervision_enabled
            else None
        )

    def forward(self, decoder_feature, ridge_logits=None, aux_features=None, output_size=None):
        outputs = {"seg": self.seg_head(decoder_feature)}
        if self.center_head is not None:
            outputs["center"] = self.center_head(decoder_feature)
        if self.affinity_head is not None:
            outputs["affinity"] = self.affinity_head(decoder_feature)
        if self.ridge_aux_head_enabled and ridge_logits is not None:
            outputs["ridge"] = ridge_logits
        if self.deep_supervision_enabled and aux_features:
            aux = []
            for feat in aux_features:
                if self.aux_head is None:
                    continue
                aux_logit = self.aux_head(feat)
                if output_size is not None and aux_logit.shape[-2:] != output_size:
                    aux_logit = F.interpolate(aux_logit, size=output_size, mode="bilinear", align_corners=False)
                aux.append(aux_logit)
            outputs["aux"] = aux
        if output_size is not None:
            for key in ("seg", "center", "affinity", "ridge"):
                if key in outputs and outputs[key].shape[-2:] != output_size:
                    outputs[key] = F.interpolate(outputs[key], size=output_size, mode="bilinear", align_corners=False)
        return outputs
