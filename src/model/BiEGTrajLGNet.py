"""BiEGTrajLGNet: trajectory-aware local-global line detector."""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.loss.bi_eg_pglg_loss import BiEGPGLGLoss
from src.loss.trajectory_correlation_loss import TrajectoryCorrelationLoss
from src.loss.offset_positive_loss import OffsetPositiveLoss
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
            "null_enabled": False,
            "structure_channels": None,
            "stage": 2,
            "embed_dim": 32,
            "temporal_lags": [1, 2, 4, 8],
            "frequency_offsets": [-3, -2, -1, 0, 1, 2, 3],
            "normalize_qk": True,
            "temperature": 0.2,
            "correlation_conv_kernel": [3, 3],
        },
        "corr_supervision": {"enable": False, "stride": [4, 2]},
        "trajectory_mixer": {
            "enable": True,
            "align_channels": 32,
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
    loss: Any = field(default_factory=lambda: {"seg": {"type": "asymmetric_focal", "weight": 1.0}, "local": {"type": "bce", "weight": 0.05, "line_balanced": {"enable": False, "support_radius_hz": 1., "location_weight": .1}}})


# Construction-time experiment rungs (semantics-fixes S1). Each plan lists the
# modules that are ACTIVE for that rung; inactive modules are constructed as
# parameter-free shells (or omitted entirely) so every trainable parameter
# participates in the loss graph and DDP sees no unused parameters.
# Inference-time `inference_ablation` switches remain a separate mechanism.
_TRAJLG_VARIANT_PLANS: Dict[str, Dict[str, Any]] = {
    # A0: the same encoder/decoder scaffold without the L3 temporal mixer.
    "A0": {"correlation": False, "mixer": False, "memory": False, "restore_stages": [], "thin_decoder": False, "thin_head": False},
    # A1: matched scaffold, direct non-aligned L3 temporal readout.
    "A1": {"correlation": False, "mixer": True, "memory": False, "restore_stages": [], "thin_decoder": False, "thin_head": False},
    # A2: A1 + legacy correlation volume and soft trajectory alignment.
    "A2": {"correlation": True, "mixer": True, "memory": False, "restore_stages": [], "thin_decoder": False, "thin_head": False},
    # A2S keeps the A2 scaffold and opts into signed, null-aware correspondence.
    "A2S": {"correlation": True, "mixer": True, "memory": False, "restore_stages": [], "thin_decoder": False, "thin_head": False},
    # A3: A2 + compact memory with the minimal Restore-L3 readout.
    "A3": {"correlation": True, "mixer": True, "memory": True, "restore_stages": [2], "thin_decoder": False, "thin_head": False, "restore_mode": "additive"},
    # A3LP: A3 with local-modulation restore (multiplicative agreement calibration without additive drift).
    "A3LP": {"correlation": True, "mixer": True, "memory": True, "restore_stages": [2], "thin_decoder": False, "thin_head": False, "restore_mode": "local_modulation"},
    # A4: A3 + Restore-L2 fine-scale readout.
    "A4": {"correlation": True, "mixer": True, "memory": True, "restore_stages": [2, 1], "thin_decoder": False, "thin_head": False, "restore_mode": "additive"},
    # A5a: A4 + directional thin-line decoder refinement.
    "A5a": {"correlation": True, "mixer": True, "memory": True, "restore_stages": [2, 1], "thin_decoder": True, "thin_head": False, "restore_mode": "additive"},
    # A5b: A5a + ThinLineHead.
    "A5b": {"correlation": True, "mixer": True, "memory": True, "restore_stages": [2, 1], "thin_decoder": True, "thin_head": True, "restore_mode": "additive"},
}
_TRAJLG_VARIANT_PREDECESSOR: Dict[str, Optional[str]] = {
    "A0": None, "A1": None, "A2": "A1", "A3": "A2", "A3LP": "A3", "A4": "A3", "A5a": "A4", "A5b": "A5a",
}


def _resolve_variant_plan(name: Any) -> Optional[Dict[str, Any]]:
    """Resolve `pglg.experiment_variant`; None means legacy full construction."""
    variant = str(name or "full").strip()
    if variant in ("", "full"):
        return None
    if variant == "B0":
        raise ValueError("B0 resolves to BiEGPGLGNetLite via the harness, not BiEGTrajLGNet")
    if variant not in _TRAJLG_VARIANT_PLANS:
        raise ValueError(f"unknown experiment_variant {variant!r}; expected one of {sorted(_TRAJLG_VARIANT_PLANS)} or 'full'")
    return _TRAJLG_VARIANT_PLANS[variant]



class BiEGTrajLGNet(nn.Module):
    is_bi_eg_pglg_lite = True  # Reuse BiEG task / build wiring.

    def __init__(self, cfg: BiEGTrajLGNetConfig):
        super().__init__()
        self.cfg = cfg
        pglg = _cfg_get(cfg, "pglg", _default_cfg())
        self.experiment_variant = str(_cfg_get(pglg, "experiment_variant", "full") or "full").strip() or "full"
        plan = _resolve_variant_plan(self.experiment_variant)
        self._variant_plan = plan

        input_cfg = _cfg_get(pglg, "input", {})
        self.input_adapter = PhysicsInputAdapter(
            bool(_cfg_get(input_cfg, "enable_ota_preprocess", True)),
            _cfg_get(input_cfg, "input_mode", "raw_plus_equalized"),
            bool(_cfg_get(input_cfg, "equalized_detach", True)),
            bool(_cfg_get(input_cfg, "raw_minmax", False)),
        )
        in_channels = int(_cfg_get(cfg, "in_channels", 1)) * self.input_adapter.out_multiplier

        nre_cfg = _cfg_get(pglg, "local_encoder", {})
        self.nre = NarrowbandRidgeEncoder(nre_cfg, in_channels)
        self.local_channels = self.nre.channels

        corr_cfg = _cfg_get(pglg, "trajectory_correlation", {})
        self.corr_stage = int(_cfg_get(corr_cfg, "stage", 2))
        self.null_correspondence_enabled = (
            self.experiment_variant == "A2S" or bool(_cfg_get(corr_cfg, "null_enabled", False))
        )
        trajectory_lags = tuple(int(v) for v in _cfg_get(corr_cfg, "temporal_lags", [1, 2, 4, 8]))
        if self.null_correspondence_enabled and not any(v < 0 for v in trajectory_lags):
            trajectory_lags = tuple(-v for v in reversed(trajectory_lags)) + trajectory_lags
        self.trajectory_lags = trajectory_lags
        corr_supervision_cfg = _cfg_get(pglg, "corr_supervision", {})
        self.corr_supervision_enabled = self.null_correspondence_enabled and bool(_cfg_get(corr_supervision_cfg, "enable", False))
        positive_cfg = _cfg_get(corr_supervision_cfg, 'offset_positive', {})
        self.offset_supervision_enabled = bool(_cfg_get(positive_cfg, 'enable', False))
        self.offset_supervision_weight = float(_cfg_get(positive_cfg, 'weight', 0.002))
        if self.offset_supervision_enabled and (self.null_correspondence_enabled or self.experiment_variant != 'A2'):
            raise ValueError('positive offset supervision requires A2 without null')
        if self.offset_supervision_enabled and not self.offset_supervision_weight > 0:
            raise ValueError('positive offset supervision weight must be positive')
        corr_loss_cfg = _cfg_get(_cfg_get(cfg, "loss", {}), "corr", {})
        self.corr_loss_weight = float(_cfg_get(corr_loss_cfg, "weight", 0.0))
        corr_stride = _cfg_get(corr_supervision_cfg, "stride", [4, 2])
        self.corr_supervision = (
            TrajectoryCorrelationLoss(
                self.trajectory_lags,
                _cfg_get(corr_cfg, "frequency_offsets", [-3, -2, -1, 0, 1, 2, 3]),
                stride=corr_stride,
            )
            if self.corr_supervision_enabled else None
        )
        self.offset_supervision = (OffsetPositiveLoss(self.trajectory_lags,
            _cfg_get(corr_cfg, 'frequency_offsets', [-3,-2,-1,0,1,2,3]), stride=corr_stride)
            if self.offset_supervision_enabled else None)
        corr_enable = bool(plan["correlation"]) if plan is not None else bool(_cfg_get(corr_cfg, "enable", True))
        if self.offset_supervision_enabled and (not corr_enable or _cfg_get(corr_cfg, 'candidate_score', 'category') != 'shared_correlation'):
            raise ValueError('positive offset supervision requires the shared correlation reader')
        self.trajectory_correlation = TrajectoryCorrelation(
            in_channels=self.local_channels[self.corr_stage],
            embed_dim=int(_cfg_get(corr_cfg, "embed_dim", 32)),
            temporal_lags=self.trajectory_lags,
            frequency_offsets=_cfg_get(corr_cfg, "frequency_offsets", [-3, -2, -1, 0, 1, 2, 3]),
            normalize_qk=bool(_cfg_get(corr_cfg, "normalize_qk", True)),
            temperature=float(_cfg_get(corr_cfg, "temperature", 0.2)),
            correlation_conv_kernel=_cfg_get(corr_cfg, "correlation_conv_kernel", [3, 3]),
            norm=_cfg_get(nre_cfg, "norm", "group"),
            activation=_cfg_get(nre_cfg, "activation", "gelu"),
            enable=corr_enable,
            null_enabled=self.null_correspondence_enabled,
            candidate_score=_cfg_get(corr_cfg, "candidate_score", "category"),
            structure_channels=(
                28 if self.experiment_variant == "A2S"
                else _cfg_get(corr_cfg, "structure_channels", 28 if self.null_correspondence_enabled else None)
            ),
        )

        mixer_cfg = _cfg_get(pglg, "trajectory_mixer", {})
        mixer_enable = bool(plan["mixer"]) if plan is not None else bool(_cfg_get(mixer_cfg, "enable", True))
        if self.offset_supervision_enabled and not mixer_enable:
            raise ValueError('positive offset supervision requires the active mixer')
        self.trajectory_mixer = TrajectoryAlignedMixer(
            channels=self.local_channels[self.corr_stage],
            temporal_lags=self.trajectory_lags,
            frequency_offsets=_cfg_get(corr_cfg, "frequency_offsets", [-3, -2, -1, 0, 1, 2, 3]),
            short_kernel=int(_cfg_get(mixer_cfg, "short_kernel", 5)),
            long_kernel=int(_cfg_get(mixer_cfg, "long_kernel", 9)),
            groups=int(_cfg_get(mixer_cfg, "groups", 4)),
            use_bidirectional=bool(_cfg_get(mixer_cfg, "use_bidirectional", True)),
            long_mixer_type=_cfg_get(mixer_cfg, "long_mixer_type", "conv_ssm"),
            align_channels=int(_cfg_get(mixer_cfg, "align_channels", 32)),
            norm=_cfg_get(nre_cfg, "norm", "group"),
            activation=_cfg_get(nre_cfg, "activation", "gelu"),
            residual_scale_init=float(_cfg_get(mixer_cfg, "residual_scale_init", 0.05)),
            residual_scale_max=float(_cfg_get(mixer_cfg, "residual_scale_max", 0.30)),
            enable=mixer_enable,
            enable_alignment=corr_enable,
            null_enabled=self.null_correspondence_enabled,
        )

        memory_cfg = _cfg_get(pglg, "trajectory_memory", {})
        memory_enable = bool(plan["memory"]) if plan is not None else bool(_cfg_get(memory_cfg, "enable", True))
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
            enable=memory_enable,
        )

        restore_cfg = _cfg_get(pglg, "relation_restore", {})
        if plan is not None:
            self.restore_stages = [int(s) for s in plan["restore_stages"]]
        else:
            self.restore_stages = [int(s) for s in _cfg_get(restore_cfg, "stages", [2, 1])]
        memory_dim = int(_cfg_get(memory_cfg, "memory_dim", 192))
        # Restore modules for inactive rungs are omitted entirely (S1): no
        # shell parameters, no optimizer entries, no DDP unused-parameter risk.
        self.restore_modules = nn.ModuleDict()
        restore_mode = str(plan.get("restore_mode", "additive") if plan is not None else "additive")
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
                restore_mode=restore_mode,
                enable=bool(_cfg_get(restore_cfg, "enable", True)),
            )

        decoder_cfg = _cfg_get(pglg, "decoder", {})
        thin_decoder = bool(plan["thin_decoder"]) if plan is not None else True
        thin_head = bool(plan["thin_head"]) if plan is not None else True
        self.thin_decoder_active = thin_decoder
        self.thin_head_active = thin_head
        self.use_frequency_refine = bool(_cfg_get(decoder_cfg, "use_frequency_refine", True))
        self.use_temporal_refine = bool(_cfg_get(decoder_cfg, "use_temporal_refine", True))
        if thin_decoder:
            # Matched scaffold note: A1-A4 use PlainUNetDecoder; the thin-line
            # decoder is itself the A5a treatment (directional refinement).
            self.decoder = ThinLineDecoder(
                local_channels=self.local_channels,
                decoder_channels=_cfg_get(decoder_cfg, "channels", [512, 256, 128, 64, 32]),
                use_frequency_refine=self.use_frequency_refine,
                use_temporal_refine=self.use_temporal_refine,
                norm=_cfg_get(decoder_cfg, "norm", "group"),
                activation=_cfg_get(decoder_cfg, "activation", "gelu"),
            )
        else:
            self.decoder = PlainUNetDecoder(
                local_channels=self.local_channels,
                decoder_channels=_cfg_get(decoder_cfg, "channels", [512, 256, 128, 64, 32]),
                norm=_cfg_get(decoder_cfg, "norm", "group"),
                activation=_cfg_get(decoder_cfg, "activation", "gelu"),
            )
        if thin_head:
            self.seg_head = ThinLineHead(
                self.decoder.out_channels,
                int(_cfg_get(cfg, "num_classes", 1)),
                norm=_cfg_get(decoder_cfg, "norm", "group"),
                activation=_cfg_get(decoder_cfg, "activation", "gelu"),
            )
        else:
            self.seg_head = nn.Conv2d(self.decoder.out_channels, int(_cfg_get(cfg, "num_classes", 1)), kernel_size=1)

        ablation_cfg = _cfg_get(pglg, "inference_ablation", {})
        self.ablation = {
            "disable_trajectory_alignment": bool(ablation_cfg.get("disable_trajectory_alignment", False)),
            "disable_memory": bool(ablation_cfg.get("disable_memory", False)),
            "disable_restore_l3": bool(ablation_cfg.get("disable_restore_l3", False)),
            "disable_restore_l2": bool(ablation_cfg.get("disable_restore_l2", False)),
            "disable_frequency_refine": bool(ablation_cfg.get("disable_frequency_refine", False)),
        }

        self.loss = BiEGPGLGLoss(_cfg_get(cfg, "loss", {}))
        self.line_balanced_supervision_enabled = self.loss.line_balanced_enabled
        self.position_supervision_enabled = self.loss.position_enabled
        self.dual_candidate_supervision_enabled = self.loss.dual_candidate_enabled
        if self.line_balanced_supervision_enabled:
            first_stride = (_cfg_get(nre_cfg, 'downsample_strides', None) or [[1, 1]])[0]
            if tuple(first_stride) != (1, 1) or self.nre.ridge_head is None:
                raise ValueError('line-balanced local supervision requires native L1 stride (1,1)')
        self.frame_num_max = int(_cfg_get(cfg, "frame_num_max", 256))
        self.freq_num = int(_cfg_get(cfg, "freq_num", 256))
        self.is_random_length_train = bool(_cfg_get(cfg, "is_random_length_train", False))
        self.return_dict = bool(_cfg_get(cfg, "return_dict", True))
        self.last_loss_logs: Dict[str, torch.Tensor] = {}
        self.last_batch_diagnostics: Dict[str, torch.Tensor] = {}
        print(
            f"[BiEGTrajLGNet] experiment_variant={self.experiment_variant} "
            f"trainable_params={sum(p.numel() for p in self.parameters() if p.requires_grad)}"
        )

    def variant_manifest(self) -> Dict[str, Any]:
        """Construction-time variant manifest (semantics-fixes S1/S2).

        Static identity plus the live trainable-parameter inventory so an
        accidental scaffold difference fails loudly in the harness audit.
        """
        param_names = sorted(name for name, p in self.named_parameters() if p.requires_grad)
        return {
            "variant": self.experiment_variant,
            "predecessor": _TRAJLG_VARIANT_PREDECESSOR.get(self.experiment_variant),
            "modules": {
                "correlation": bool(self.trajectory_correlation.enable),
                "mixer": bool(self.trajectory_mixer.enable),
                "memory": bool(self.trajectory_memory.enable),
                "restore_stages": list(self.restore_stages),
                "thin_decoder": self.thin_decoder_active,
                "thin_head": self.thin_head_active,
            },
            "decoder": "ThinLineDecoder" if self.thin_decoder_active else "PlainUNetDecoder",
            "head": "ThinLineHead" if self.thin_head_active else "Conv2d1x1",
            "loss": type(self.loss).__name__,
            "trainable_param_count": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "trainable_param_names": param_names,
        }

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

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_decoder_features: bool = False,
        return_input_bands: bool = False,
        skip_auxiliary: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if return_input_bands and not self.return_dict:
            raise ValueError("return_input_bands requires return_dict")
        if skip_auxiliary and (
            not self.return_dict
            or not return_decoder_features
            or self.experiment_variant != "A2"
            or self.trajectory_memory.enable
            or self.restore_stages
        ):
            raise ValueError("skip_auxiliary requires the A2 query feature path")
        x = self._as_4d(x)
        output_size = x.shape[-2:]
        x_in = self.input_adapter(x)
        local_features, local_logits = self.nre(x_in, return_ridge=not skip_auxiliary)
        if local_logits is None and not skip_auxiliary:
            local_logits = torch.zeros(x.shape[0], 1, *output_size, device=x.device, dtype=x.dtype)

        l3 = local_features[self.corr_stage]

        # Trajectory correlation. When the correlation stage is not part of
        # the rung (A1) or is ablated, the mixer runs in plain temporal mode
        # (alignment_logits=None) instead of receiving fabricated logits.
        if self._run_ablation("disable_trajectory_alignment") or not self.trajectory_correlation.enable:
            if self.offset_supervision_enabled and self.training:
                raise ValueError('cannot supervise an ablated offset reader')
            corr_out: Dict[str, Any] = {}
            mixer_out = self.trajectory_mixer(
                l3, alignment_logits=None, valid_mask=None
            )
        else:
            corr_out = self.trajectory_correlation(l3)
            mixer_kwargs = {}
            if self.offset_supervision_enabled and self.training:
                mixer_kwargs['capture_alignment_weights'] = True
            mixer_out = self.trajectory_mixer(
                l3,
                alignment_logits=corr_out["offset_logits"],
                valid_mask=corr_out["correlation_valid_mask"],
                confidence=corr_out.get("trajectory_confidence"),
                correspondence_probs=corr_out.get("correspondence_probs"),
                **mixer_kwargs,
            )
        l3_aligned = mixer_out["output"]

        # Compact trajectory memory.
        # `memory_available` separates construction-time absence (A1/A2 rungs,
        # where the module carries no parameters) from the inference-time
        # `inference_ablation.disable_memory` probe.
        memory_constructed = bool(self.trajectory_memory.enable)
        memory_available = memory_constructed and not self._run_ablation("disable_memory")
        if not memory_available:
            memory_out: Dict[str, Any] = {}
            memory = None
        else:
            memory_out = self.trajectory_memory(l3_aligned, local_logits)
            memory = memory_out["trajectory_memory"]

        # Relation-gated restore.
        restored_features: Dict[int, torch.Tensor] = {}
        restore_logs: Dict[str, torch.Tensor] = {}
        for stage in self.restore_stages:
            level = stage + 1
            key = f"disable_restore_l{level}"
            if (not memory_available) or self._run_ablation(key):
                restored_features[stage] = local_features[stage]
            else:
                assert memory is not None
                out = self.restore_modules[str(stage)](local_features[stage], memory, local_logits)
                restored_features[stage] = out["restored"]
                for k, v in out.items():
                    if k != "restored":
                        restore_logs[f"restore/stage{stage}_{k.replace('restore/', '')}"] = v

        # Deep context from L5 (still computed, no longer sole global reasoner).
        bottleneck = local_features[-1]

        # Decoder: use restored L3 and L2 when available. Without a restore
        # readout at a stage, an active mixer feeds its aligned temporal
        # feature straight into the decoder (semantics-fixes S1: this is the
        # A1/A2 segmentation readout; without it those rungs would be
        # causally meaningless). With no mixer at all, fall back to raw local.
        l3_readout_default = l3_aligned if self.trajectory_mixer.enable else local_features[2]
        skip_l4 = local_features[3]
        skip_l3 = restored_features.get(2, l3_readout_default)
        skip_l2 = restored_features.get(1, local_features[1])
        skip_l1 = local_features[0]

        if self.thin_decoder_active:
            decoder_feature = self.decoder(
                bottleneck,
                [skip_l4, skip_l3, skip_l2, skip_l1],
                disable_frequency_refine=self._run_ablation("disable_frequency_refine"),
            )
        else:
            decoder_feature = self.decoder(bottleneck, [skip_l4, skip_l3, skip_l2, skip_l1])
        outputs = {}
        if not skip_auxiliary:
            final_logits = self.seg_head(decoder_feature)
            if final_logits.shape[-2:] != output_size:
                final_logits = F.interpolate(final_logits, size=output_size, mode="bilinear", align_corners=False)
            outputs.update({"seg": final_logits, "local": local_logits})
        outputs.update({
            "trajectory_correlation": corr_out.get("trajectory_correlation"),
            "trajectory_memory": memory,
        })
        if return_decoder_features:
            outputs["decoder_features"] = decoder_feature
        if return_input_bands:
            outputs["input_bands"] = x_in
        if self.offset_supervision_enabled and self.training:
            outputs['offset_probabilities'] = mixer_out['offset_probabilities']
        if self.null_correspondence_enabled and corr_out:
            outputs["correspondence_probs"] = corr_out["correspondence_probs"]
            outputs["non_null_mass"] = mixer_out["non_null_mass"]
        # Merge diagnostic logs.
        for source in (corr_out, mixer_out, memory_out, restore_logs):
            if source is None:
                continue
            for k, v in source.items():
                if k.startswith("traj/") or k.startswith("memory/") or k.startswith("restore/"):
                    outputs[k] = v

        return outputs if self.return_dict else outputs["seg"]

    def _loss(self, outputs, target, valid, line_metadata=None):
        if self.line_balanced_supervision_enabled or self.position_supervision_enabled or self.dual_candidate_supervision_enabled:
            loss, logs = self.loss(outputs, target, valid, line_metadata=line_metadata)
        else:
            loss, logs = self.loss(outputs, target, valid)
        if self.corr_supervision is not None:
            loss_corr, corr_logs = self.corr_supervision(
                outputs["correspondence_probs"], line_metadata, target, valid
            )
            loss = loss + self.corr_loss_weight * loss_corr
            logs.update(corr_logs)
            logs["config_corr_weight"] = loss.new_tensor(self.corr_loss_weight)
            logs["loss_total"] = loss.detach()
        if self.offset_supervision_enabled and self.training:
            loss_offset, offset_logs = self.offset_supervision(outputs['offset_probabilities'], line_metadata)
            loss = loss + self.offset_supervision_weight * loss_offset
            logs.update(offset_logs)
            logs['config_offset_weight'] = loss.new_tensor(self.offset_supervision_weight)
            logs['loss_total'] = loss.detach()
        self.last_loss_logs = logs
        self.last_batch_diagnostics = {
            k: v for k, v in outputs.items()
            if k.startswith(("traj/", "memory/", "restore/")) and isinstance(v, torch.Tensor) and v.ndim == 0
        }
        return loss

    @staticmethod
    def _crop_line_metadata(line_metadata, frame_start, frames, freq_num):
        if line_metadata is None:
            return None
        start = int(frame_start or 0)
        end = start + int(frames)
        result = []
        for item in line_metadata:
            row = dict(item)
            for name in ("weak_mask", "unknown_mask", "boundary_mask", "valid_mask"):
                value = row.get(name)
                if value is not None:
                    row[name] = value[start:end, :freq_num]
            tracks = []
            for track in row.get("line_tracks", []):
                track_row = dict(track)
                for name in ("f_emit_hz", "amplitude", "base_amplitude", "fade_gain", "active", "weak", "fade", "true_off", "unknown", "boundary", "weak_snr_db"):
                    value = track_row.get(name)
                    if value is not None:
                        track_row[name] = value[start:end]
                tracks.append(track_row)
            if "line_tracks" in row:
                row["line_tracks"] = tracks
            result.append(row)
        return result

    def forward_train(self, x, label, valid_mask=None, is_noise_only=None, line_metadata=None, **kwargs):
        x, label, valid, frame_start = self._crop(x, label, valid_mask)
        line_metadata = self._crop_line_metadata(
            line_metadata, frame_start, x.shape[-2], x.shape[-1]
        )
        outputs = self.forward(x)
        loss = self._loss(outputs, label, valid, line_metadata=line_metadata)
        local_loss = self.last_loss_logs.get("loss_local", loss.new_zeros(()))
        return local_loss, loss

    def forward_val(self, x, label, valid_mask=None, line_metadata=None, **kwargs):
        x, label, valid = self._prepare_eval_input(x, label, valid_mask)
        outputs = self.forward(x)
        line_metadata = self._crop_line_metadata(line_metadata, 0, x.shape[-2], x.shape[-1])
        loss = self._loss(outputs, label, valid, line_metadata=line_metadata)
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
