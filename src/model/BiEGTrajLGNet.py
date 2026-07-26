"""BiEGTrajLGNet: trajectory-aware local-global line detector."""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.loss.bi_eg_pglg_loss import BiEGPGLGLoss
from src.module.PGLGNet import PhysicsInputAdapter, _cfg_get
from src.module.blocks.plain_unet_decoder import PlainUNetDecoder
from src.module.blocks.ridge_encoder import NarrowbandRidgeEncoder
from src.module.blocks.relation_gated_restore import RelationGatedRestore
from src.module.blocks.thin_line_decoder import ThinLineDecoder, ThinLineHead
from src.module.blocks.trajectory_aligned_mixer import TrajectoryAlignedMixer
from src.module.blocks.trajectory_correlation import TrajectoryCorrelation
from src.module.blocks.trajectory_memory import TrajectoryMemory


def _default_cfg() -> Dict[str, Any]:
    return {
        "input": {"enable_ota_preprocess": True, "input_mode": "raw_plus_equalized", "equalized_detach": True},
        "local_encoder": {
            "channels": [32, 64, 128, 256, 512],
            "depths": [1, 1, 2, 2, 2],
            "downsample_strides": [[1, 1], [2, 1], [2, 2], [2, 2], [2, 2]],
            "kernel_frequency": 3,
            "kernel_temporal": 5,
            "dilations": [1, 2, 3],
            "use_local_contrast_gate": True,
            "ridge_head": True,
            "norm": "group",
            "activation": "gelu",
        },
        "trajectory_correlation": {
            "enable": True,
            "stage": 2,
            "embed_dim": 32,
            "temporal_lags": [1, 2, 4, 8],
            "frequency_offsets": [-3, -2, -1, 0, 1, 2, 3],
            "normalize_qk": True,
            "temperature": 0.2,
            "correlation_conv_kernel": [3, 3],
        },
        "trajectory_mixer": {
            "enable": True,
            "short_kernel": 5,
            "long_kernel": 9,
            "groups": 4,
            "use_bidirectional": True,
            "long_mixer_type": "conv_ssm",
            "residual_scale_init": 0.05,
            "residual_scale_max": 0.30,
        },
        "trajectory_memory": {
            "enable": True,
            "num_tokens": 16,
            "memory_dim": 192,
            "depth": 2,
            "heads": 4,
            "mlp_ratio": 2.0,
            "use_local_evidence": True,
            "use_local_uncertainty": True,
            "use_coordinate_moments": True,
        },
        "relation_restore": {
            "enable": True,
            "stages": [2, 1],
            "memory_dim": 192,
            "heads": 4,
            "alpha_init": 0.05,
            "alpha_max": 0.30,
            "use_local_evidence": True,
            "use_local_uncertainty": True,
            "use_agreement": True,
            "use_neighborhood_support": True,
        },
        "decoder": {
            "channels": [512, 256, 128, 64, 32],
            "use_frequency_refine": True,
            "use_temporal_refine": True,
            "norm": "group",
            "activation": "gelu",
        },
        "inference_ablation": {
            "disable_trajectory_alignment": False,
            "disable_memory": False,
            "disable_restore_l3": False,
            "disable_restore_l2": False,
            "disable_frequency_refine": False,
        },
    }


@dataclass
class BiEGTrajLGNetConfig:
    in_channels: int = 1
    num_classes: int = 1
    input_size: Tuple[int, int] = (256, 256)
    return_dict: bool = True
    is_random_length_train: bool = False
    frame_num_max: int = 256
    freq_num: int = 256
    pglg: Any = field(default_factory=_default_cfg)
    loss: Any = field(default_factory=lambda: {"seg": {"type": "asymmetric_focal", "weight": 1.0}, "local": {"type": "bce", "weight": 0.05}})


class BiEGTrajLGNet(nn.Module):
    is_bi_eg_pglg_lite = True  # Reuse BiEG task / build wiring.

    def __init__(self, cfg: BiEGTrajLGNetConfig):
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

        nre_cfg = _cfg_get(pglg, "local_encoder", {})
        self.nre = NarrowbandRidgeEncoder(nre_cfg, in_channels)
        self.local_channels = self.nre.channels

        corr_cfg = _cfg_get(pglg, "trajectory_correlation", {})
        self.corr_stage = int(_cfg_get(corr_cfg, "stage", 2))
        self.trajectory_correlation = TrajectoryCorrelation(
            in_channels=self.local_channels[self.corr_stage],
            embed_dim=int(_cfg_get(corr_cfg, "embed_dim", 32)),
            temporal_lags=_cfg_get(corr_cfg, "temporal_lags", [1, 2, 4, 8]),
            frequency_offsets=_cfg_get(corr_cfg, "frequency_offsets", [-3, -2, -1, 0, 1, 2, 3]),
            normalize_qk=bool(_cfg_get(corr_cfg, "normalize_qk", True)),
            temperature=float(_cfg_get(corr_cfg, "temperature", 0.2)),
            correlation_conv_kernel=_cfg_get(corr_cfg, "correlation_conv_kernel", [3, 3]),
            norm=_cfg_get(nre_cfg, "norm", "group"),
            activation=_cfg_get(nre_cfg, "activation", "gelu"),
            enable=bool(_cfg_get(corr_cfg, "enable", True)),
        )

        mixer_cfg = _cfg_get(pglg, "trajectory_mixer", {})
        self.trajectory_mixer = TrajectoryAlignedMixer(
            channels=self.local_channels[self.corr_stage],
            temporal_lags=_cfg_get(corr_cfg, "temporal_lags", [1, 2, 4, 8]),
            frequency_offsets=_cfg_get(corr_cfg, "frequency_offsets", [-3, -2, -1, 0, 1, 2, 3]),
            short_kernel=int(_cfg_get(mixer_cfg, "short_kernel", 5)),
            long_kernel=int(_cfg_get(mixer_cfg, "long_kernel", 9)),
            groups=int(_cfg_get(mixer_cfg, "groups", 4)),
            use_bidirectional=bool(_cfg_get(mixer_cfg, "use_bidirectional", True)),
            long_mixer_type=_cfg_get(mixer_cfg, "long_mixer_type", "conv_ssm"),
            norm=_cfg_get(nre_cfg, "norm", "group"),
            activation=_cfg_get(nre_cfg, "activation", "gelu"),
            residual_scale_init=float(_cfg_get(mixer_cfg, "residual_scale_init", 0.05)),
            residual_scale_max=float(_cfg_get(mixer_cfg, "residual_scale_max", 0.30)),
            enable=bool(_cfg_get(mixer_cfg, "enable", True)),
        )

        memory_cfg = _cfg_get(pglg, "trajectory_memory", {})
        self.trajectory_memory = TrajectoryMemory(
            input_channels=self.local_channels[self.corr_stage],
            num_tokens=int(_cfg_get(memory_cfg, "num_tokens", 16)),
            memory_dim=int(_cfg_get(memory_cfg, "memory_dim", 192)),
            depth=int(_cfg_get(memory_cfg, "depth", 2)),
            heads=int(_cfg_get(memory_cfg, "heads", 4)),
            mlp_ratio=float(_cfg_get(memory_cfg, "mlp_ratio", 2.0)),
            use_local_evidence=bool(_cfg_get(memory_cfg, "use_local_evidence", True)),
            use_local_uncertainty=bool(_cfg_get(memory_cfg, "use_local_uncertainty", True)),
            use_coordinate_moments=bool(_cfg_get(memory_cfg, "use_coordinate_moments", True)),
            norm=_cfg_get(nre_cfg, "norm", "group"),
            enable=bool(_cfg_get(memory_cfg, "enable", True)),
        )

        restore_cfg = _cfg_get(pglg, "relation_restore", {})
        self.restore_stages = [int(s) for s in _cfg_get(restore_cfg, "stages", [2, 1])]
        memory_dim = int(_cfg_get(memory_cfg, "memory_dim", 192))
        self.restore_modules = nn.ModuleDict()
        for stage in self.restore_stages:
            self.restore_modules[str(stage)] = RelationGatedRestore(
                local_channels=self.local_channels[stage],
                memory_dim=memory_dim,
                heads=int(_cfg_get(restore_cfg, "heads", 4)),
                alpha_init=float(_cfg_get(restore_cfg, "alpha_init", 0.05)),
                alpha_max=float(_cfg_get(restore_cfg, "alpha_max", 0.30)),
                use_local_evidence=bool(_cfg_get(restore_cfg, "use_local_evidence", True)),
                use_local_uncertainty=bool(_cfg_get(restore_cfg, "use_local_uncertainty", True)),
                use_agreement=bool(_cfg_get(restore_cfg, "use_agreement", True)),
                use_neighborhood_support=bool(_cfg_get(restore_cfg, "use_neighborhood_support", True)),
                enable=bool(_cfg_get(restore_cfg, "enable", True)),
            )

        decoder_cfg = _cfg_get(pglg, "decoder", {})
        self.use_frequency_refine = bool(_cfg_get(decoder_cfg, "use_frequency_refine", True))
        self.use_temporal_refine = bool(_cfg_get(decoder_cfg, "use_temporal_refine", True))
        self.decoder = ThinLineDecoder(
            local_channels=self.local_channels,
            decoder_channels=_cfg_get(decoder_cfg, "channels", [512, 256, 128, 64, 32]),
            use_frequency_refine=self.use_frequency_refine and not bool(
                _cfg_get(pglg, "inference_ablation", {}).get("disable_frequency_refine", False)
            ),
            use_temporal_refine=self.use_temporal_refine,
            norm=_cfg_get(decoder_cfg, "norm", "group"),
            activation=_cfg_get(decoder_cfg, "activation", "gelu"),
        )
        self.seg_head = ThinLineHead(
            self.decoder.out_channels,
            int(_cfg_get(cfg, "num_classes", 1)),
            norm=_cfg_get(decoder_cfg, "norm", "group"),
            activation=_cfg_get(decoder_cfg, "activation", "gelu"),
        )

        ablation_cfg = _cfg_get(pglg, "inference_ablation", {})
        self.ablation = {
            "disable_trajectory_alignment": bool(ablation_cfg.get("disable_trajectory_alignment", False)),
            "disable_memory": bool(ablation_cfg.get("disable_memory", False)),
            "disable_restore_l3": bool(ablation_cfg.get("disable_restore_l3", False)),
            "disable_restore_l2": bool(ablation_cfg.get("disable_restore_l2", False)),
            "disable_frequency_refine": bool(ablation_cfg.get("disable_frequency_refine", False)),
        }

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
            frame_start = None
        return x, target, valid, frame_start

    def _prepare_eval_input(self, x, label=None, valid_mask=None):
        x = self._as_4d(x)[:, :, :, :self.freq_num]
        if label is not None:
            label = self._as_4d(label)[:, :1, :, :self.freq_num]
        if valid_mask is not None:
            valid_mask = self._as_4d(valid_mask)[:, :1, :, :self.freq_num]
        return x, label, valid_mask

    def _run_ablation(self, ablation_key: str) -> bool:
        return bool(self.ablation.get(ablation_key, False))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self._as_4d(x)
        output_size = x.shape[-2:]
        x_in = self.input_adapter(x)
        local_features, local_logits = self.nre(x_in)
        if local_logits is None:
            local_logits = torch.zeros(x.shape[0], 1, *output_size, device=x.device, dtype=x.dtype)

        l3 = local_features[self.corr_stage]

        # Trajectory correlation.
        if self._run_ablation("disable_trajectory_alignment"):
            corr_out = self.trajectory_correlation(l3)
            mixer_out = self.trajectory_mixer(l3, correlation=None, valid_mask=None)
        else:
            corr_out = self.trajectory_correlation(l3)
            mixer_out = self.trajectory_mixer(
                l3,
                correlation=corr_out["trajectory_correlation"],
                valid_mask=corr_out["correlation_valid_mask"],
                confidence=corr_out["trajectory_confidence"],
            )
        l3_aligned = mixer_out["output"]

        # Compact trajectory memory.
        if self._run_ablation("disable_memory"):
            memory_out = {
                "trajectory_memory": l3_aligned.new_zeros(
                    l3_aligned.shape[0],
                    self.trajectory_memory.num_tokens,
                    self.trajectory_memory.memory_dim,
                )
            }
        else:
            memory_out = self.trajectory_memory(l3_aligned, local_logits)
        memory = memory_out["trajectory_memory"]

        # Relation-gated restore.
        restored_features: Dict[int, torch.Tensor] = {}
        restore_logs: Dict[str, torch.Tensor] = {}
        for stage in self.restore_stages:
            key = f"disable_restore_l{stage}"
            if self._run_ablation(key):
                restored_features[stage] = local_features[stage]
            else:
                out = self.restore_modules[str(stage)](local_features[stage], memory, local_logits)
                restored_features[stage] = out["restored"]
                for k, v in out.items():
                    if k != "restored":
                        restore_logs[f"restore/stage{stage}_{k.replace('restore/', '')}"] = v

        # Deep context from L5 (still computed, no longer sole global reasoner).
        bottleneck = local_features[-1]

        # Decoder: use restored L3 and L2 when available, otherwise raw local features.
        skip_l4 = local_features[3]
        skip_l3 = restored_features.get(2, local_features[2])
        skip_l2 = restored_features.get(1, local_features[1])
        skip_l1 = local_features[0]

        decoder_feature = self.decoder(
            bottleneck,
            [skip_l4, skip_l3, skip_l2, skip_l1],
            disable_frequency_refine=self._run_ablation("disable_frequency_refine"),
        )
        final_logits = self.seg_head(decoder_feature)
        if final_logits.shape[-2:] != output_size:
            final_logits = F.interpolate(final_logits, size=output_size, mode="bilinear", align_corners=False)

        outputs = {
            "seg": final_logits,
            "local": local_logits,
            "trajectory_correlation": corr_out.get("trajectory_correlation"),
            "trajectory_memory": memory,
        }
        # Merge diagnostic logs.
        for source in (corr_out, mixer_out, memory_out, restore_logs):
            if source is None:
                continue
            for k, v in source.items():
                if k.startswith("traj/") or k.startswith("memory/") or k.startswith("restore/"):
                    outputs[k] = v

        return outputs if self.return_dict else outputs["seg"]

    def _loss(self, outputs, target, valid):
        loss, logs = self.loss(outputs, target, valid)
        self.last_loss_logs = logs
        self.last_batch_diagnostics = {k: v for k, v in outputs.items() if k.startswith(("traj/", "memory/", "restore/"))}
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
        model = BiEGTrajLGNet(cfg)
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu")
            state = state.get("state_dict", state)
            state = OrderedDict((key[6:] if key.startswith("model.") else key, value) for key, value in state.items())
            print(model.load_state_dict(state, strict=False))
        return model
