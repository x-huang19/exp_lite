from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.loss.pglg_loss import PGLGLoss
from src.model.FLDNet import extract_compensated_spectrum
from src.module.blocks.line_heads import PGLGHeads
from src.module.blocks.line_interaction_decoder import LineAwareCrossInteractionDecoder, UNetFallbackDecoder
from src.module.blocks.line_reasoner import LineIdentityReasoner
from src.module.blocks.ridge_encoder import NarrowbandRidgeEncoder


def _cfg_get(cfg, name, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _default_pglg_cfg() -> Dict[str, Any]:
    return {
        "input": {
            "enable_ota_preprocess": True,
            "input_mode": "equalized",
            "equalized_detach": True,
        },
        "nre": {
            "enable": True,
            "channels": [32, 64, 128, 256, 512],
            "depths": [1, 1, 2, 2, 2],
            "preserve_frequency_downsample": True,
            "downsample_strides": [[1, 1], [2, 1], [2, 2], [2, 2], [2, 2]],
            "use_frequency_narrow_branch": True,
            "use_temporal_ridge_branch": True,
            "use_dilated_strip_branch": True,
            "use_local_contrast_gate": True,
            "use_residual": True,
            "kernel_frequency": 3,
            "kernel_temporal": 5,
            "dilations": [1, 2, 3],
            "norm": "batch",
            "activation": "gelu",
            "ridge_head": True,
        },
        "lisr": {
            "enable": True,
            "stages": [2, 3, 4],
            "type": "temporal_transformer",
            "use_drift_frequency_mixing": True,
            "drift_kernel_sizes": [5, 7],
            "drift_dilations": [1, 2],
            "use_line_tokens": True,
            "num_line_tokens": 16,
            "token_dim": 256,
            "use_token_self_attn": True,
            "use_token_feedback": True,
            "token_feedback_mode": "cross_attn",
            "dropout": 0.0,
            "transformer": {"num_heads": 4, "depth_per_stage": 1, "mlp_ratio": 2.0},
            "conv_ssm": {"kernel_size": 9, "groups": 4},
            "mamba": {"fallback_to_transformer_if_missing": True},
        },
        "lcid": {
            "enable": True,
            "use_global_to_local_gate": True,
            "use_local_to_global_gate": True,
            "use_difference_feature": True,
            "use_token_to_map": True,
            "token_to_map_mode": "broadcast_attn",
            "upsample": "bilinear",
            "decoder_channels": [512, 256, 128, 64, 32],
            "use_residual": True,
            "norm": "batch",
            "activation": "gelu",
        },
        "heads": {
            "seg_head": True,
            "centerline_head": True,
            "affinity_head": False,
            "ridge_aux_head": True,
            "deep_supervision": False,
            "affinity_directions": 2,
            "norm": "batch",
            "activation": "gelu",
        },
    }


def _default_loss_cfg() -> Dict[str, Any]:
    return {
        "seg": {
            "enable": True,
            "type": "bce_dice",
            "bce_weight": 1.0,
            "dice_weight": 0.2,
            "pos_weight": "auto",
            "pos_weight_min": 1.0,
            "pos_weight_max": 10.0,
        },
        "centerline": {
            "enable": True,
            "weight": 0.1,
            "target_mode": "from_mask",
            "type": "bce_dice",
            "bce_weight": 1.0,
            "dice_weight": 0.1,
            "pos_weight": "auto",
            "pos_weight_min": 1.0,
            "pos_weight_max": 10.0,
        },
        "distance": {"enable": True, "weight": 0.25, "target_mode": "distance_transform", "detach_distance": True},
        "false_positive": {"enable": True, "weight": 0.1},
        "ridge_aux": {"enable": True, "weight": 0.02, "pos_weight": "auto", "pos_weight_min": 1.0, "pos_weight_max": 10.0},
        "deep_supervision": {"enable": False, "weights": [0.1, 0.2, 0.3, 0.4]},
        "affinity": {"enable": False, "weight": 0.1, "max_delta_t": 3},
    }


@dataclass
class PGLGNetConfig:
    in_channels: int = 1
    num_classes: int = 1
    input_size: Tuple[int, int] = (256, 256)
    return_dict: bool = True
    is_random_length_train: bool = False
    frame_num_max: int = 256
    freq_num: int = 256
    use_pair_consistency: bool = False
    pair_consistency_weight: float = 0.1
    pglg: Any = field(default_factory=_default_pglg_cfg)
    loss: Any = field(default_factory=_default_loss_cfg)


class PhysicsInputAdapter(nn.Module):
    def __init__(self, enable_ota_preprocess: bool = False, input_mode: str = "raw", equalized_detach: bool = True, raw_minmax: bool = False):
        super().__init__()
        self.enable_ota_preprocess = enable_ota_preprocess
        self.input_mode = (input_mode or "raw").lower()
        self.equalized_detach = equalized_detach
        self.raw_minmax = raw_minmax

    @property
    def out_multiplier(self) -> int:
        return 2 if self.input_mode == "raw_plus_equalized" else 1

    def _ota_smooth(self, p: Tensor) -> Tensor:
        p_t = p.permute(0, 2, 1)
        b, nt, nf = p_t.shape
        padded = F.pad(p_t, (1, 1), mode="replicate")
        windows = torch.stack([padded[:, :, i : i + nf] for i in range(3)], dim=-1)
        sorted_windows = torch.sort(windows, dim=-1).values
        mean = sorted_windows.float().mean(dim=-1, keepdim=True)
        keep = sorted_windows < 1.2 * mean
        denom = keep.sum(dim=-1).clamp_min(1).to(p.dtype)
        smooth = (sorted_windows * keep.to(p.dtype)).sum(dim=-1) / denom
        return smooth.permute(0, 2, 1)

    def _equalize(self, x: Tensor) -> Tensor:
        x_2d = x[:, 0]
        _, equalized = extract_compensated_spectrum(x_2d.transpose(1, 2))
        equalized = equalized.transpose(1, 2).unsqueeze(1)
        return equalized.detach() if self.equalized_detach else equalized

    def forward(self, x: Tensor) -> Tensor:
        if self.input_mode == "raw":
            return x
        equalized = self._equalize(x) if self.enable_ota_preprocess else x[:, :1]
        if self.input_mode == "equalized":
            return equalized
        if self.input_mode == "raw_plus_equalized":
            raw = x[:, :1]
            if self.raw_minmax:
                raw = raw.float()
                minimum = raw.amin(dim=-1, keepdim=True)
                raw = (raw - minimum) / (raw.amax(dim=-1, keepdim=True) - minimum).clamp_min(1e-8)
            return torch.cat([raw, equalized], dim=1)
        raise ValueError(f"Unknown input_mode: {self.input_mode}")


class PGLGNet(nn.Module):
    def __init__(self, cfg: PGLGNetConfig):
        super().__init__()
        self.cfg = cfg
        pglg_cfg = _cfg_get(cfg, "pglg", _default_pglg_cfg())
        input_cfg = _cfg_get(pglg_cfg, "input", {})
        self.input_adapter = PhysicsInputAdapter(
            enable_ota_preprocess=bool(_cfg_get(input_cfg, "enable_ota_preprocess", False)),
            input_mode=_cfg_get(input_cfg, "input_mode", "raw"),
            equalized_detach=bool(_cfg_get(input_cfg, "equalized_detach", True)),
        )
        adapter_in_channels = int(_cfg_get(cfg, "in_channels", 1))
        encoder_in_channels = adapter_in_channels * self.input_adapter.out_multiplier

        nre_cfg = _cfg_get(pglg_cfg, "nre", {})
        if not bool(_cfg_get(nre_cfg, "enable", True)):
            raise ValueError("PGLGNet currently requires nre.enable=true as the local encoder")
        self.nre = NarrowbandRidgeEncoder(nre_cfg, encoder_in_channels)
        local_channels = self.nre.channels

        lisr_cfg = _cfg_get(pglg_cfg, "lisr", {})
        self.lisr = (
            LineIdentityReasoner(lisr_cfg, local_channels)
            if bool(_cfg_get(lisr_cfg, "enable", True))
            else None
        )
        token_dim = int(_cfg_get(lisr_cfg, "token_dim", 256))

        lcid_cfg = _cfg_get(pglg_cfg, "lcid", {})
        if bool(_cfg_get(lcid_cfg, "enable", True)):
            self.decoder = LineAwareCrossInteractionDecoder(lcid_cfg, local_channels, token_dim=token_dim)
        else:
            self.decoder = UNetFallbackDecoder(lcid_cfg, local_channels, token_dim=token_dim)

        heads_cfg = _cfg_get(pglg_cfg, "heads", {})
        self.heads = PGLGHeads(heads_cfg, self.decoder.out_channels, num_classes=int(_cfg_get(cfg, "num_classes", 1)))
        self.loss = PGLGLoss(_cfg_get(cfg, "loss", _default_loss_cfg()))
        self.sigmoid = nn.Sigmoid()
        self.return_dict = bool(_cfg_get(cfg, "return_dict", True))
        self.frame_num_max = int(_cfg_get(cfg, "frame_num_max", 256))
        self.freq_num = int(_cfg_get(cfg, "freq_num", 256))
        self.is_random_length_train = bool(_cfg_get(cfg, "is_random_length_train", False))
        self.pair_consistency_weight = float(_cfg_get(cfg, "pair_consistency_weight", 0.1))
        self.last_loss_logs: Dict[str, Tensor] = {}

    def _ensure_bctf(self, x: Tensor) -> Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.dim() != 4:
            raise ValueError(f"PGLGNet expects [B,T,F] or [B,C,T,F], got {tuple(x.shape)}")
        return x.float()

    def _ensure_label(self, label: Tensor) -> Tensor:
        if label.dim() == 3:
            label = label.unsqueeze(1)
        if label.dim() != 4:
            raise ValueError(f"PGLGNet label expects [B,T,F] or [B,1,T,F], got {tuple(label.shape)}")
        return label[:, :1].float()

    def _crop_for_train(self, x: Tensor, label: Tensor, frame_start: Optional[int] = None):
        x = self._ensure_bctf(x)
        label = self._ensure_label(label)
        _, _, t, _ = x.shape
        if not self.is_random_length_train:
            target_t = min(self.frame_num_max, t)
            if frame_start is None:
                if t == target_t:
                    frame_start = 0
                else:
                    frame_start = torch.randint(0, t - target_t + 1, (1,), device=x.device).item()
            x = x[:, :, frame_start : frame_start + target_t, : self.freq_num]
            label = label[:, :, frame_start : frame_start + target_t, : self.freq_num]
        else:
            x = x[:, :, :, : self.freq_num]
            label = label[:, :, :, : self.freq_num]
            frame_start = None
        return x, label, frame_start

    def forward(self, x: Tensor):
        x = self._ensure_bctf(x)
        output_size = x.shape[-2:]
        x = self.input_adapter(x)
        local_features, ridge_logits = self.nre(x)
        if self.lisr is not None:
            global_features, line_tokens = self.lisr(local_features, ridge_logits)
        else:
            global_features, line_tokens = None, None
        decoder_feature, aux = self.decoder(local_features, global_features, line_tokens)
        outputs = self.heads(decoder_feature, ridge_logits=ridge_logits, aux_features=aux, output_size=output_size)
        if line_tokens is not None:
            outputs["tokens"] = line_tokens
        return outputs if self.return_dict else outputs["seg"]

    def _seg_logits(self, outputs) -> Tensor:
        return outputs["seg"] if isinstance(outputs, dict) else outputs

    def _loss_from_outputs(self, outputs, label: Tensor):
        loss, logs = self.loss(outputs, label)
        self.last_loss_logs = logs
        aux_loss = logs.get("loss_center", loss.new_tensor(0.0))
        return aux_loss, loss

    def forward_train(self, x: Tensor, label: Tensor):
        x, label, _ = self._crop_for_train(x, label)
        outputs = self.forward(x)
        return self._loss_from_outputs(outputs, label)

    def forward_val(self, x: Tensor, label: Tensor):
        x, label, _ = self._crop_for_train(x, label)
        outputs = self.forward(x)
        aux_loss, loss = self._loss_from_outputs(outputs, label)
        pred = self.sigmoid(self._seg_logits(outputs)).squeeze(1)
        return aux_loss, loss, pred, label.squeeze(1)

    def forward_pair(self, pos_x: Tensor, pos_label: Tensor, neg_x: Tensor, neg_label: Tensor):
        pos_x, pos_label, frame_start = self._crop_for_train(pos_x, pos_label)
        neg_x, neg_label, _ = self._crop_for_train(neg_x, neg_label, frame_start)
        pos_outputs = self.forward(pos_x)
        neg_outputs = self.forward(neg_x)
        _, pos_loss = self._loss_from_outputs(pos_outputs, pos_label)
        _, neg_loss = self._loss_from_outputs(neg_outputs, neg_label)
        consistency = F.mse_loss(self._seg_logits(pos_outputs), self._seg_logits(neg_outputs))
        return consistency, pos_loss + neg_loss + consistency * self.pair_consistency_weight

    def forward_inference(self, x: Tensor, label: Tensor, return_features: bool = False):
        x = self._ensure_bctf(x)[:, :, :, : self.freq_num]
        label = self._ensure_label(label)[:, :, :, : self.freq_num]
        outputs = self.forward(x)
        pred = self.sigmoid(self._seg_logits(outputs)).squeeze(1)
        if return_features:
            return x.squeeze(1), pred, label.squeeze(1), outputs
        return x.squeeze(1), pred, label.squeeze(1)

    def forward_inference_x(self, x: Tensor):
        x = self._ensure_bctf(x)[:, :, :, : self.freq_num]
        outputs = self.forward(x)
        return x.squeeze(1), self.sigmoid(self._seg_logits(outputs)).squeeze(1)

    @staticmethod
    def build(cfg: PGLGNetConfig, checkpoint: str = None, **kwargs):
        model = PGLGNet(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location="cpu")
            state_dict = ckpt.get("state_dict", ckpt)
            clean_state = OrderedDict()
            for key, value in state_dict.items():
                clean_key = key[6:] if key.startswith("model.") else key
                clean_state[clean_key] = value
            keys = model.load_state_dict(clean_state, strict=False)
            print(f"PGLGNet load checkpoint {checkpoint} with {keys}")
        return model
