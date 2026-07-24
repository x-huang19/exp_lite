"""Evidence-guided deep temporal, local-first line detector."""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.loss.bi_eg_pglg_loss import BiEGPGLGLoss
from src.module.PGLGNet import PhysicsInputAdapter, _cfg_get
from src.module.blocks.evidence_bounded_residual import EvidenceBoundedResidual
from src.module.blocks.evidence_temporal_mixer import ShortLongTemporalMixer
from src.module.blocks.plain_unet_decoder import PlainUNetDecoder
from src.module.blocks.ridge_encoder import NarrowbandRidgeEncoder


def _default_cfg():
    return {
        "input": {"enable_ota_preprocess": True, "input_mode": "raw_plus_equalized", "equalized_detach": True},
        "nre": {"enable": True, "channels": [32, 64, 128, 256, 512], "depths": [1, 1, 2, 2, 2],
                "downsample_strides": [[1, 1], [2, 1], [2, 2], [2, 2], [2, 2]],
                "kernel_frequency": 3, "kernel_temporal": 5, "dilations": [1, 2, 3],
                "use_local_contrast_gate": True, "norm": "group", "activation": "gelu", "ridge_head": True},
        "temporal_mixer": {"enable": True, "short_kernel": 7, "type": "shared_bi_conv_ssm", "long_kernel": 9, "groups": 4, "norm": "layer"},
        "evidence_fusion": {"evidence_floor": .1, "gamma_max": .2, "pool_kernel": [5, 3], "detach_evidence": True},
        "decoder": {"channels": [512, 256, 128, 64, 32], "norm": "group", "activation": "gelu"},
    }


@dataclass
class BiEGPGLGNetLiteConfig:
    in_channels: int = 1
    num_classes: int = 1
    input_size: Tuple[int, int] = (256, 256)
    return_dict: bool = True
    is_random_length_train: bool = False
    frame_num_max: int = 256
    freq_num: int = 256
    pglg: Any = field(default_factory=_default_cfg)
    loss: Any = field(default_factory=lambda: {"seg": {"type": "asymmetric_focal"}, "local": {"weight": .2, "type": "bce"}})


class BiEGPGLGNetLite(nn.Module):
    is_bi_eg_pglg_lite = True

    def __init__(self, cfg: BiEGPGLGNetLiteConfig):
        super().__init__()
        self.cfg = cfg
        pglg = _cfg_get(cfg, "pglg", _default_cfg())
        input_cfg = _cfg_get(pglg, "input", {})
        self.input_adapter = PhysicsInputAdapter(
            bool(_cfg_get(input_cfg, "enable_ota_preprocess", True)),
            _cfg_get(input_cfg, "input_mode", "raw_plus_equalized"),
            bool(_cfg_get(input_cfg, "equalized_detach", True)),
        )
        in_channels = int(_cfg_get(cfg, "in_channels", 1)) * self.input_adapter.out_multiplier
        nre_cfg = _cfg_get(pglg, "nre", {})
        self.nre = NarrowbandRidgeEncoder(nre_cfg, in_channels)
        temporal_cfg = _cfg_get(pglg, "temporal_mixer", {})
        self.temporal_mixer = (
            ShortLongTemporalMixer(
                self.nre.channels[-1],
                temporal_kernel=int(_cfg_get(temporal_cfg, "short_kernel", 7)),
                reasoner_type=_cfg_get(temporal_cfg, "type", "shared_bi_conv_ssm"),
                long_kernel=int(_cfg_get(temporal_cfg, "long_kernel", 9)),
                groups=int(_cfg_get(temporal_cfg, "groups", 4)),
                norm=_cfg_get(temporal_cfg, "norm", "layer"),
            )
            if bool(_cfg_get(temporal_cfg, "enable", True)) else nn.Identity()
        )
        fusion_cfg = _cfg_get(pglg, "evidence_fusion", {})
        self.evidence_fusion = EvidenceBoundedResidual(
            self.nre.channels[-1], float(_cfg_get(fusion_cfg, "evidence_floor", .1)),
            float(_cfg_get(fusion_cfg, "gamma_max", .2)), tuple(_cfg_get(fusion_cfg, "pool_kernel", [5, 3])),
            bool(_cfg_get(fusion_cfg, "detach_evidence", True)),
        )
        decoder_cfg = _cfg_get(pglg, "decoder", {})
        self.decoder = PlainUNetDecoder(
            self.nre.channels, _cfg_get(decoder_cfg, "channels", [512, 256, 128, 64, 32]),
            _cfg_get(decoder_cfg, "norm", "group"), _cfg_get(decoder_cfg, "activation", "gelu"),
        )
        self.seg_head = nn.Conv2d(self.decoder.out_channels, int(_cfg_get(cfg, "num_classes", 1)), 1)
        self.loss = BiEGPGLGLoss(_cfg_get(cfg, "loss", {}))
        self.frame_num_max = int(_cfg_get(cfg, "frame_num_max", 256))
        self.freq_num = int(_cfg_get(cfg, "freq_num", 256))
        self.is_random_length_train = bool(_cfg_get(cfg, "is_random_length_train", False))
        self.return_dict = bool(_cfg_get(cfg, "return_dict", True))
        self.last_loss_logs: Dict[str, torch.Tensor] = {}
        self.last_batch_diagnostics: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _as_4d(x):
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.ndim != 4:
            raise ValueError(f"expected [B,T,F] or [B,C,T,F], got {tuple(x.shape)}")
        return x.float()

    def _crop(self, x, target, valid_mask=None, frame_start=None):
        x, target = self._as_4d(x), self._as_4d(target)[:, :1]
        valid = torch.ones_like(target) if valid_mask is None else self._as_4d(valid_mask)[:, :1].to(target)
        _, _, frames, _ = x.shape
        if not self.is_random_length_train:
            target_frames = min(self.frame_num_max, frames)
            if frame_start is None:
                frame_start = 0 if frames == target_frames else int(torch.randint(0, frames - target_frames + 1, ()).item())
            end = frame_start + target_frames
            x = x[:, :, frame_start:end, :self.freq_num]
            target = target[:, :, frame_start:end, :self.freq_num]
            valid = valid[:, :, frame_start:end, :self.freq_num]
        else:
            x, target, valid = x[:, :, :, :self.freq_num], target[:, :, :, :self.freq_num], valid[:, :, :, :self.freq_num]
        return x, target, valid, frame_start

    def _prepare_eval_input(self, x, label=None, valid_mask=None):
        x = self._as_4d(x)[:, :, :, :self.freq_num]
        if label is not None:
            label = self._as_4d(label)[:, :1, :, :self.freq_num]
        if valid_mask is not None:
            valid_mask = self._as_4d(valid_mask)[:, :1, :, :self.freq_num]
        return x, label, valid_mask

    def forward(self, x):
        x = self._as_4d(x)
        output_size = x.shape[-2:]
        x_in = self.input_adapter(x)
        local_features, local_logits = self.nre(x_in)
        if local_logits is None:
            local_logits = torch.zeros(x.shape[0], 1, *output_size, device=x.device, dtype=x.dtype)
        global_feature = self.temporal_mixer(local_features[-1])
        bottleneck, fusion_logs = self.evidence_fusion(local_features[-1], global_feature, local_logits)
        decoder_feature = self.decoder(bottleneck, [local_features[3], local_features[2], local_features[1], local_features[0]])
        final_logits = self.seg_head(decoder_feature)
        if final_logits.shape[-2:] != output_size:
            final_logits = F.interpolate(final_logits, size=output_size, mode="bilinear", align_corners=False)
        outputs = {"seg": final_logits, "local": local_logits, "global_feature": global_feature, **fusion_logs}
        return outputs if self.return_dict else outputs["seg"]

    def _loss(self, outputs, target, valid):
        loss, logs = self.loss(outputs, target, valid)
        self.last_loss_logs = logs
        self.last_batch_diagnostics = {key: value for key, value in logs.items() if key.startswith("fusion_")}
        return loss

    def forward_train(self, x, label, valid_mask=None, is_noise_only=None, **kwargs):
        x, label, valid, _ = self._crop(x, label, valid_mask)
        outputs = self.forward(x)
        loss = self._loss(outputs, label, valid)
        local_loss = self.last_loss_logs.get("loss_local", loss.new_zeros(()))
        return local_loss, loss

    def forward_val(self, x, label, valid_mask=None, **kwargs):
        x, label, valid = self._prepare_eval_input(x, label, valid_mask)
        outputs = self.forward(x)
        loss = self._loss(outputs, label, valid)
        pred = torch.sigmoid(outputs["seg"]).squeeze(1)
        return loss.new_zeros(()), loss, pred, label.squeeze(1), outputs["seg"]

    def forward_inference(self, x, label=None, return_features=False):
        x, label, _ = self._prepare_eval_input(x, label)
        outputs = self.forward(x)
        pred = torch.sigmoid(outputs["seg"]).squeeze(1)
        if return_features:
            return x.squeeze(1), pred, None if label is None else label.squeeze(1), outputs
        return x.squeeze(1), pred, None if label is None else label.squeeze(1)

    def forward_inference_x(self, x):
        x, _, _ = self._prepare_eval_input(x)
        outputs = self.forward(x)
        return x.squeeze(1), torch.sigmoid(outputs["seg"]).squeeze(1)

    @staticmethod
    def build(cfg, checkpoint=None, **kwargs):
        model = BiEGPGLGNetLite(cfg)
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu")
            state = state.get("state_dict", state)
            state = OrderedDict((key[6:] if key.startswith("model.") else key, value) for key, value in state.items())
            print(model.load_state_dict(state, strict=False))
        return model
