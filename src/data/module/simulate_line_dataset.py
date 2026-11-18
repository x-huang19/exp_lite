import copy
import json
import random
import math
from typing import List, Tuple, Optional
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import torch
import soundfile
import torchaudio.functional as F_ta
from src.utils import print
from src.data.common import SpeakerDataLoaderConfig
from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule
from src.data.training_batch import SpecLineDataBatch as SLDB
from src.data.training_batch import SpecLineDataSample as SLDS
from src.data.preprocess.base import Preprocessor
from src.utils import pad_wav
from omegaconf import OmegaConf
from src.data.preprocess.line_scene import make_seed, make_scene_seed, make_render_seed
from src.data.preprocess.spec_augment import (
    generate_noise_only_spec,
    generate_structured_noise_only_spec,
    generate_spec,
    generate_spec_v4_mainline,
    generate_base_spec,
    render_spec_from_base,
)
import scipy.io
import scipy


def make_sample_seed(base_seed: int, idx: int, epoch: int = 0, worker_id: int = 0, role: str = "train") -> int:
    # Backward-compatible adapter. Worker identity is deliberately ignored:
    # the same logical sample must not change when num_workers changes.
    stream = "robust" if role == "robust" else "render"
    return make_seed(base_seed, idx, epoch, stream)


def _is_h0_index(index: int, length: int, ratio: float) -> bool:
    """Select exactly ``round(length * ratio)`` indices, evenly spaced."""
    length = max(0, int(length))
    if length == 0:
        return False
    ratio = min(1.0, max(0.0, float(ratio)))
    count = int(round(length * ratio))
    if count <= 0:
        return False
    if count >= length:
        return True
    # The bucket transition is a deterministic Bresenham-style sampler.  It
    # gives exactly ``count`` selections over [0, length), independent of
    # worker order and without the period/epoch-length rounding bias.
    index = int(index)
    return ((index + 1) * count) // length != (index * count) // length


class V4ExternalDataset:
    """Frozen injected samples using the existing batch/evaluation contract.

    NPZ samples are colocated with their manifest; no source recording is copied.
    """
    def __init__(self, manifest, split):
        self.manifest = Path(manifest).resolve()
        payload = json.loads(self.manifest.read_text())
        self.rows = [row for row in payload['samples'] if row['split'] == split]
        if not self.rows:
            raise ValueError(f'no external samples for {split}')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = Path(row['path'])
        if not path.is_absolute():
            path = self.manifest.parent/path.name
        with np.load(path,allow_pickle=False) as data:
            metadata = json.loads(str(data['metadata_json']))
            for name in ('weak_mask','unknown_mask','boundary_mask','valid_mask','mask_obs','mask_latent'):
                metadata[name] = data[name].copy()
            return SLDS(key=metadata['sample_id'],network_input=torch.from_numpy(data['network_input'].copy())[None],
                        ground_truth=torch.from_numpy(data['ground_truth'].copy())[None],
                        valid_mask=torch.from_numpy(data['valid_mask'].copy())[None],
                        mask_latent=torch.from_numpy(data['mask_latent'].copy())[None],
                        is_noise_only=metadata['is_noise_only'],metadata=metadata)


class Dataset:
    def __init__(
        self, 
        names: List[str], 
        ground_truths: List[str], # 每个dB一个数据集txt文件
        pipeline: List[Preprocessor] = None,
        h0_ground_truths: Optional[List[str]] = None,
    ):
        self.datalist = []
        self.pipeline = pipeline
        for name, ground_truth in zip(names, ground_truths): # TODO 体现不同dB量级下的数据
            lines = self.load_one_dataset(ground_truth)
            print(f'{ground_truth}: {len(lines)} samples')
            for line in lines:
                data = line.split()
                wav, label = data[0], data[1]
                explicit_h0 = None if len(data) < 3 else bool(int(data[2]))
                valid_path = data[3] if len(data) >= 4 else None
                latent_path = data[4] if len(data) >= 5 else None
                tracks_path = data[5] if len(data) >= 6 else None
                self.datalist.append([wav, label, explicit_h0, valid_path, latent_path, tracks_path])
        for ground_truth in h0_ground_truths or []:
            lines = self.load_one_dataset(ground_truth)
            print(f'{ground_truth}: {len(lines)} H0 samples')
            for line in lines:
                data = line.split()
                wav, label = data[0], data[1]
                valid_path = data[3] if len(data) >= 4 else None
                latent_path = data[4] if len(data) >= 5 else None
                tracks_path = data[5] if len(data) >= 6 else None
                self.datalist.append([wav, label, True, valid_path, latent_path, tracks_path])
        self.normal_sample_count = sum(item[2] is not True for item in self.datalist)
        self.h0_sample_count = sum(item[2] is True for item in self.datalist)

    @staticmethod
    def load_one_dataset(spk2wav):
        lines = [line.strip() for line in open(spk2wav)]
        return lines
    
    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):

        spec_path, label_path, explicit_h0, valid_path, latent_path, tracks_path = self.datalist[idx]
        
        # 加载wav和label的npy文件
        spec = np.load(spec_path) # [150, 300]
        label = np.load(label_path) # [150, 300]
        spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze_(0) 
        label_tensor = torch.tensor(label, dtype=torch.float32).unsqueeze_(0)
        valid_mask = (
            torch.tensor(np.load(valid_path), dtype=torch.float32).unsqueeze_(0)
            if valid_path is not None
            else torch.ones_like(label_tensor)
        )
        mask_latent = (
            torch.tensor(np.load(latent_path), dtype=torch.float32).unsqueeze_(0)
            if latent_path is not None
            else label_tensor.clone()
        )
        is_noise_only = (
            bool(explicit_h0)
            if explicit_h0 is not None
            else bool(label_tensor.max().item() <= 0.0)
        )
        
        # p = self.pipeline[0]
        # spec_tensor, label_tensor = p.process_spec_flip_only(spec_tensor, label_tensor)
        
        sample = SLDS(
            key=f'{Path(spec_path).stem}_{idx}',  # 使用文件名+索引作为唯一标识
            ground_truth=label_tensor,  # 使用label作为ground_truth
            network_input=spec_tensor,    # 使用wav作为network_input
            is_noise_only=is_noise_only,
            valid_mask=valid_mask,
            mask_latent=mask_latent,
            metadata={"is_noise_only": is_noise_only, "background_type": "offline", "tracks_path": tracks_path},
        )

        return sample

    @property
    def sample_num(self):
        return len(self)    

class DatasetOnline:
    """
    simulate dataset
    input: 3d spectrum each channel for each line spec, noise
    """
    def __init__(
        self, 
        names: List[str], 
        ground_truths: List[str],
        pipeline: List[Preprocessor] = None
    ):
        self.pipeline = pipeline
        self.datalist = []
        for name, ground_truth in zip(names, ground_truths):
            lines = self.load_one_dataset(ground_truth)
            print(f'{ground_truth}: {len(lines)} samples')
            for line in lines:      
                data = line.split()
                spec, noise = data[0], data[1]
                self.datalist.append([spec, noise])

    @staticmethod
    def load_one_dataset(spk2wav):
        lines = [line.strip() for line in open(spk2wav)]
        return lines
    
    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):

        spec_path, noise_path = self.datalist[idx]
        
        # 加载wav和label的npy文件
        spec = np.load(spec_path) # [N, 150, 300]
        noise = np.load(noise_path) # [1, 150, 300]
        spec_tensor = torch.tensor(spec, dtype=torch.float32)
        noise_tensor = torch.tensor(noise, dtype=torch.float32)
        # 经过pipeline处理后得到扰动后的2维spec和label
        p = self.pipeline[0]
        origin_spec_tensor, label_tensor = p.process_spec(spec_tensor)
        
        network_input = origin_spec_tensor + noise_tensor.squeeze(0) 

        sample = SLDS(
            key=f'{Path(spec_path).stem}_{idx}',  # 使用文件名+索引作为唯一标识
            ground_truth=label_tensor.squeeze(0),  # 使用label作为ground_truth
            network_input=network_input.unsqueeze_(0),    # 使用wav作为network_input
            is_noise_only=False,
            valid_mask=torch.ones_like(label_tensor.squeeze(0)),
            mask_latent=label_tensor.squeeze(0).clone(),
            metadata={"is_noise_only": False, "background_type": "offline_online"},
        )

        return sample

    @property
    def sample_num(self):
        return len(self)

class DatasetOnlineGenerate:
    '''
    在线生成仿真数据
    '''
    def __init__(self, cfg, pipeline, dataset_role: str = "train") -> None:
        self.cfg = cfg
        self.pipeline = pipeline
        self.dataset_role = str(dataset_role)
        if self.dataset_role not in ("train", "robust", "validation", "test"):
            raise ValueError(f"unsupported dataset_role={self.dataset_role!r}")
        raw_simulation = getattr(cfg, "simulation", {})
        if OmegaConf.is_config(raw_simulation):
            raw_simulation = OmegaConf.to_container(raw_simulation, resolve=True)
        self.simulation = dict(raw_simulation or {})
        self.is_v4_mainline = self.simulation.get("version") == "line_sim_v4_mainline"
        print(f'len_each_epoch: {cfg.len_each_epoch}\nnoise_type: {cfg.noise_type}\ncfg.len_each_epoch: {cfg.len_each_epoch}\n')
        self.datalist = [i for i in range(cfg.len_each_epoch)] # 用于传递给dotaloader
        self.current_epoch = 0
        self.h0_sample_count = (
            sum(idx % 10 in (8, 9) for idx in range(len(self.datalist)))
            if self.is_v4_mainline and self.dataset_role in ("train", "robust") else
            sum(idx % 5 == 4 for idx in range(len(self.datalist)))
            if self.is_v4_mainline else
            int(round(len(self.datalist) * float(getattr(cfg, "h0_ratio", 0.0))))
            if bool(getattr(cfg, "allow_noise_only", False)) else 0
        )

        if self.cfg.jtc_noise_matpath and self.cfg.noise_type == 'jtc_noise':
            info = scipy.io.loadmat(cfg.jtc_noise_matpath)
            self.jtc_noise = info['noise_spec']            
        else:
            self.jtc_noise = None

        self.noise_type_list = ['white', 'jtc_noise']

    def set_epoch(self, epoch: int):
        if self.dataset_role == "train":
            self.current_epoch = int(epoch)

    def __len__(self):
        return len(self.datalist)                       

    def _is_noise_only(self, idx: int) -> bool:
        """Choose H0 deterministically so every epoch has the requested ratio."""
        if self.is_v4_mainline:
            if self.dataset_role in ("train", "robust"):
                return int(idx) % 10 in (8, 9)
            return int(idx) % 5 == 4
        if not bool(getattr(self.cfg, "allow_noise_only", False)):
            return False
        return _is_h0_index(
            idx,
            len(self.datalist),
            float(getattr(self.cfg, "h0_ratio", 0.0)),
        )

    def v4_sample_descriptor(self, idx: int, epoch=None):
        """Return the deterministic v4 scene assignment without rendering it.

        This is the single source of truth for variant pairing, split seeds,
        epoch identity, and matched SNR. Manifests can enumerate full runs by
        calling this method instead of synthesizing every spectrogram.
        """
        if not self.is_v4_mainline:
            raise RuntimeError("v4_sample_descriptor is only available for v4-mainline")
        idx = int(idx)
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)

        training_layout = self.dataset_role in ("train", "robust")
        roles = ("A", "A", "A", "B", "B", "C", "C", "D", "H0", "H0") if training_layout else ("A", "B", "C", "D", "H0")
        block_index, slot = divmod(idx, len(roles))
        variant = roles[slot]
        if training_layout:
            # One complete A/B/C/D quartet per ten samples; the other slots
            # contribute distinct A/B/C scenes and the fixed H0 fraction.
            train_pair_groups = (0, 1, 2, 0, 3, 0, 4, 0, 5, 6)
            pair_index = block_index * 7 + train_pair_groups[slot]
        else:
            pair_index = block_index

        split = str(self.simulation.get("split", "train")) if self.dataset_role == "train" else {
            "validation": "val", "test": "test", "robust": "robust"
        }[self.dataset_role]
        if self.dataset_role == "train":
            base_seed = int(self.simulation.get("seed", getattr(self.cfg, "seed", 7777)))
            sample_epoch = self.current_epoch if epoch is None else int(epoch)
        elif self.dataset_role == "robust":
            base_seed = int(self.simulation.get(
                "robust_seed", getattr(self.cfg, "robust_val_seed", self.simulation.get("seed", getattr(self.cfg, "seed", 7777)))
            ))
            sample_epoch = 0
        else:
            seed_name = f"{self.dataset_role}_seed"
            base_seed = int(self.simulation.get(seed_name, getattr(self.cfg, "seed", 7777)))
            sample_epoch = 0

        scene_seed = make_seed(base_seed, pair_index, sample_epoch, "scene")
        snr_seed = make_seed(base_seed, pair_index, sample_epoch, "render")
        if bool(getattr(self.cfg, "random_snr", False)):
            snr_low, snr_high = [int(value) for value in self.cfg.snr_range]
            snr = int(np.random.default_rng(snr_seed).integers(
                min(snr_low, snr_high), max(snr_low, snr_high) + 1
            ))
        else:
            snr = int(getattr(self.cfg, "snr", -20))

        weak_snr_range = self.simulation.get("weak_line_snr_1hz_db")
        weak_snr = None
        if weak_snr_range is not None:
            lo, hi = map(float, weak_snr_range)
            if not np.isfinite([lo, hi]).all() or lo > hi:
                raise ValueError("invalid weak-line 1 Hz SNR range")
            weak_snr = float(np.random.default_rng(snr_seed).uniform(lo, hi)) if lo < hi else lo

        scene_id = f"{split}:{base_seed}:e{sample_epoch}:p{pair_index}"
        noise_seed = int(scene_seed + 503)
        return {
            "dataset_index": idx,
            "dataset_role": self.dataset_role,
            "base_seed": int(base_seed),
            "scene_id": scene_id,
            "pair_id": scene_id,
            "sample_id": f"{scene_id}:{variant}",
            "variant": variant,
            "split": split,
            "seed": int(scene_seed),
            "scene_seed": int(scene_seed),
            "snr_seed": int(snr_seed),
            "noise_seed": noise_seed,
            "background_recording_id": f"white:{split}:{noise_seed}",
            "requested_snr_db": float(snr),
            **({"weak_line_snr_1hz_db": weak_snr} if weak_snr is not None else {}),
            "epoch": int(sample_epoch),
            "is_noise_only": variant == "H0",
        }

    def __getitem__(self, idx):
        if self.is_v4_mainline:
            return self._getitem_v4_mainline(idx)
        is_robust = self.dataset_role == "robust"
        base_seed = int(getattr(self.cfg, "robust_val_seed", getattr(self.cfg, "seed", 7777))) if is_robust else int(getattr(self.cfg, "seed", 7777))
        mode = str(getattr(self.cfg, "data_mode", "dynamic_online"))
        if is_robust:
            scene_epoch, render_epoch, render_stream = 0, 0, "robust"
        elif mode == "dynamic_online":
            scene_epoch, render_epoch, render_stream = self.current_epoch, self.current_epoch, "render"
        elif mode == "fixed_scene_online_render":
            scene_epoch, render_epoch, render_stream = 0, self.current_epoch, "render"
        else:
            raise ValueError(f"DatasetOnlineGenerate does not support data_mode={mode!r}")
        scene_seed = make_scene_seed(base_seed, idx) if (is_robust or mode == "fixed_scene_online_render") else make_seed(base_seed, idx, scene_epoch, "scene")
        scene_rng = np.random.default_rng(scene_seed)
        snr_rng = np.random.default_rng(make_seed(base_seed, idx, render_epoch, render_stream))
        if self.cfg.random_snr:
            snr = int(snr_rng.integers(self.cfg.snr_range[0], self.cfg.snr_range[1] + 1))
        else:
            snr = int(self.cfg.snr)
        render_seed = make_seed(base_seed, idx, render_epoch, render_stream) if is_robust else make_render_seed(base_seed, idx, snr, render_epoch, render_stream)
        render_rng = np.random.default_rng(render_seed)
        sample_rng = render_rng

        scene_cfg = dict(self.simulation.get("scene", {}))
        render_cfg = dict(self.simulation.get("render", {}))
        noise_cfg = dict(render_cfg.get("noise", {}))
        visibility_cfg = dict(render_cfg.get("visibility", getattr(self.cfg, "visibility", {})))
        jitter_cfg = dict(render_cfg.get("jitter", {}))
        time_mask_cfg = dict(render_cfg.get("time_masking", {}))
        amplitude_cfg = dict(scene_cfg.get("amplitude", getattr(self.cfg, "amplitude", {})))
        cluster_cfg = dict(scene_cfg.get("cluster", getattr(self.cfg, "cluster", {})))
        track_cfg = scene_cfg.get("track_type_probabilities")
        variation_cfg = scene_cfg.get("variation_ranges_hz")
        if variation_cfg:
            variation_cfg = {
                "constant": variation_cfg.get("constant", [0.0, 0.0]),
                **{name: variation_cfg.get("nonconstant", [2.0, 5.0]) for name in ("linear", "smooth_random_walk", "piecewise_linear", "low_rate_modulation")},
            }
        n_freq = int(self.simulation.get("n_freq", getattr(self.cfg, "n_freq", 256)))
        n_frames = int(self.simulation.get("n_frames", getattr(self.cfg, "n_frames", 256)))
        sample_rate = int(self.simulation.get("sample_rate", getattr(self.cfg, "sample_rate", 2000)))
        frame_length_ms = int(self.simulation.get("frame_length_ms", getattr(self.cfg, "frame_length_ms", 1000)))
        frame_shift_ms = int(self.simulation.get("frame_shift_ms", getattr(self.cfg, "frame_shift_ms", 1000)))
        choose_noise_type = str(sample_rng.choice(self.noise_type_list)) if self.cfg.mix_noise else str(noise_cfg.get("type", self.cfg.noise_type))

        is_noise_only = self._is_noise_only(idx)
        if is_noise_only:
            spec, label, metadata = generate_structured_noise_only_spec(
                n_freq=n_freq,
                n_frames=n_frames,
                res=self.cfg.res,
                noise_type=choose_noise_type,
                jtc_noise=self.jtc_noise,
                structured_ratio=float(getattr(self.cfg, "structured_h0_ratio", 0.5)),
                sample_rate=sample_rate,
                return_metadata=True,
                rng=sample_rng,
            )
        else:
            # A dense scene can be geometrically impossible without changing
            # its requested excursion or minimum gap.  Retry from the same
            # semantic scene stream; each failed attempt advances that local
            # generator, while worker identity and epoch semantics remain
            # unchanged.
            base = None
            last_error = None
            max_attempts = max(1, int(scene_cfg.get("max_scene_attempts", getattr(self.cfg, "max_scene_attempts", 100))))
            for scene_attempt in range(max_attempts):
                try:
                    base = generate_base_spec(
                        num_lines_type=scene_cfg.get("num_lines_type", self.cfg.num_lines_type),
                        group=bool(cluster_cfg.get("enabled", self.cfg.group)),
                        strong_weak=self.cfg.strong_weak,
                        n_freq=n_freq,
                        n_frames=n_frames,
                        res=self.cfg.res,
                        sample_rate=sample_rate,
                        frame_length_ms=frame_length_ms,
                        frame_shift_ms=frame_shift_ms,
                        track_types=track_cfg,
                        variation_ranges=variation_cfg or getattr(self.cfg, "track_variation_ranges", None),
                        prevent_crossing=bool(scene_cfg.get("prevent_crossing", getattr(self.cfg, "prevent_crossing", True))),
                        min_track_gap=float(scene_cfg.get("min_track_gap_hz", getattr(self.cfg, "min_track_gap", 1.0))),
                        cluster_config=cluster_cfg,
                        amplitude_config=amplitude_cfg,
                        rng=scene_rng,
                    )
                    break
                except ValueError as exc:
                    last_error = exc
            if base is None:
                raise RuntimeError(
                    f"failed to generate a valid scene for idx={idx} after "
                    f"{max_attempts} attempts: {last_error}"
                ) from last_error
            render_error = None
            for render_attempt in range(max_attempts):
                try:
                    spec, label, metadata = render_spec_from_base(
                        base, snr=snr, intermittency=bool(getattr(self.cfg, "intermittency", True)),
                        freq_shift=bool(jitter_cfg.get("enabled", getattr(self.cfg, "freq_shift", True))), block_size=self.cfg.block_size,
                        intermittency_on_prob=float(render_cfg.get("on_probability", getattr(self.cfg, "intermittency_on_prob", 0.7))),
                        intermittency_on_variation=render_cfg.get("on_variation", getattr(self.cfg, "intermittency_on_variation", [0.7, 1.3])),
                        intermittency_offscale=self.cfg.intermittency_offscale,
                        jitter_prob=float(jitter_cfg.get("probability", getattr(self.cfg, "jitter_prob", 0.05))), jitter_range=float(jitter_cfg.get("range_hz", getattr(self.cfg, "jitter_range", 2))),
                        noise_type=choose_noise_type, jtc_noise=self.jtc_noise,
                        return_metadata=True, rng=render_rng,
                        visibility_mode=visibility_cfg.get("mode", getattr(self.cfg, "visibility_mode", "markov")),
                        visibility_config=visibility_cfg,
                    )
                    break
                except ValueError as exc:
                    render_error = exc
            else:
                raise RuntimeError(
                    f"failed to render a valid non-crossing sample for idx={idx} "
                    f"after {max_attempts} attempts: {render_error}"
                ) from render_error
            metadata["scene_attempts"] = scene_attempt + 1
            metadata["render_attempts"] = render_attempt + 1

        spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze_(0)
        label_tensor = torch.tensor(label, dtype=torch.float32).unsqueeze_(0)
        p = self.pipeline[0]
        mask_latent_tensor = torch.tensor(metadata.get("mask_latent", label), dtype=torch.float32).unsqueeze_(0)
        base_valid = torch.tensor(metadata.get("valid_mask", np.ones_like(label)), dtype=torch.float32).unsqueeze_(0)
        time_mask_enabled = bool(time_mask_cfg.get("enabled", getattr(self.cfg, "time_masking", False)))
        if time_mask_enabled and not is_noise_only:
            spec_tensor, time_valid = p.process_spec_time_masking(
                spec_tensor, return_valid_mask=True, rng=sample_rng
            )
            valid_mask = base_valid * time_valid
            label_tensor = label_tensor * time_valid
        else:
            valid_mask = base_valid
        metadata["mask_obs"] = label_tensor.squeeze(0).detach().cpu().numpy()
        metadata["valid_mask"] = valid_mask.squeeze(0).detach().cpu().numpy()

        sample = SLDS(
            key=f'random_generate_{idx}',  # 使用文件名+索引作为唯一标识
            ground_truth=label_tensor,  # 使用label作为ground_truth
            network_input=spec_tensor,    # 使用wav作为network_input
            is_noise_only=is_noise_only,
            valid_mask=valid_mask,
            mask_latent=mask_latent_tensor,
            metadata=metadata,
        )

        return sample

    def render_v4_scene(self, descriptor, **render_overrides):
        """Render a scene using the dataset's resolved v4 settings."""
        scene_cfg = dict(self.simulation.get("scene", {}))
        fade_cfg = dict(self.simulation.get("fade", {}))
        neighbor_cfg = dict(self.simulation.get("neighbor", {}))
        background_cfg = dict(self.simulation.get("background", {}))
        n_freq = int(self.simulation.get("n_freq", getattr(self.cfg, "n_freq", 256)))
        n_frames = int(self.simulation.get("n_frames", getattr(self.cfg, "n_frames", 256)))
        options = dict(
            snr=descriptor["requested_snr_db"], variant=descriptor["variant"], seed=descriptor["scene_seed"],
            split=descriptor["split"], scene_id=descriptor["scene_id"],
            n_freq=n_freq, n_frames=n_frames,
            sample_rate=int(self.simulation.get("sample_rate", 2000)),
            frame_length_ms=int(self.simulation.get("frame_length_ms", 1000)),
            frame_shift_ms=int(self.simulation.get("frame_shift_ms", 1000)),
            num_lines_type=str(scene_cfg.get("num_lines_type", "L")),
            track_types=scene_cfg.get("track_type_probabilities"),
            variation_ranges=scene_cfg.get("variation_ranges", None),
            cluster_config=scene_cfg.get("cluster"),
            amplitude_config=scene_cfg.get("amplitude"),
            fade_frames=fade_cfg.get("duration_frames", [1, 2, 4]),
            fade_db=fade_cfg.get("attenuation_db", [6, 12, 18]),
            neighbor_spacing_hz=neighbor_cfg.get("spacing_hz", [1, 2, 4]),
            neighbor_delta_db=float(neighbor_cfg.get("delta_db", 12.0)),
            background_boost_db=float(background_cfg.get("burst_db", 6.0)),
            dynamics_version=self.simulation.get("dynamics_version", "legacy_v4"),
            motion_fade_fraction=float(fade_cfg.get("motion_fraction", 0.5)),
            motion_evidence=self.simulation.get('motion_evidence'),
            weak_line_snr_1hz_db=descriptor.get('weak_line_snr_1hz_db'),
        )
        options.update(render_overrides)
        return generate_spec_v4_mainline(**options)

    def _getitem_v4_mainline(self, idx):
        """Render one deterministic member of a split-isolated paired scene."""
        descriptor = self.v4_sample_descriptor(idx)
        variant = descriptor["variant"]
        scene_seed = descriptor["scene_seed"]
        n_frames = int(self.simulation.get("n_frames", getattr(self.cfg, "n_frames", 256)))
        n_freq = int(self.simulation.get("n_freq", getattr(self.cfg, "n_freq", 256)))
        if n_frames != 256 or n_freq != 256 or int(getattr(self.cfg, "res", 1)) != 1:
            raise ValueError("v4-mainline currently requires 256x256 at res=1")
        spec, label, metadata = self.render_v4_scene(descriptor)
        metadata.update(descriptor)
        if 'motion_evidence' in metadata:
            kind=metadata['motion_evidence']['background_type']
            metadata['background_recording_id']=f"{kind}:{split}:{scene_seed+503}"
        # Training duplication implements the frozen 30/20/20/10/20 mixture;
        # evaluation uses one each of A/B/C/D/H0 for every pair_id.
        sample_rng = np.random.default_rng(make_seed(descriptor["base_seed"], int(idx), descriptor["epoch"], "time_mask"))
        spec_tensor = torch.as_tensor(spec, dtype=torch.float32).unsqueeze(0)
        label_tensor = torch.as_tensor(label, dtype=torch.float32).unsqueeze(0)
        valid_mask = torch.as_tensor(metadata["valid_mask"], dtype=torch.float32).unsqueeze(0)
        if bool(getattr(self.cfg, "time_masking", False)) and variant != "H0":
            spec_tensor, time_valid = self.pipeline[0].process_spec_time_masking(
                spec_tensor, return_valid_mask=True, rng=sample_rng
            )
            valid_mask = valid_mask * time_valid
            label_tensor = label_tensor * time_valid
        metadata["mask_obs"] = label_tensor.squeeze(0).cpu().numpy()
        metadata["valid_mask"] = valid_mask.squeeze(0).cpu().numpy()
        return SLDS(
            key=descriptor["sample_id"],
            ground_truth=label_tensor,
            network_input=spec_tensor,
            is_noise_only=variant == "H0",
            valid_mask=valid_mask,
            mask_latent=torch.as_tensor(metadata["mask_latent"], dtype=torch.float32).unsqueeze(0),
            metadata=metadata,
        )
    
    @property
    def sample_num(self):
        return len(self)

class DatasetOnlineGenerateRandomLength:
    '''
    在线生成仿真数据, 并且实现每个batch的帧长和断续blocksize参数不一致, 实现变长序列的训练
    '''
    def __init__(self, cfg, pipeline=None) -> None:
        self.cfg = cfg
        self.pipeline = pipeline
        print(cfg.len_each_epoch)
        self.datalist = [i for i in range(cfg.len_each_epoch)] # 用于传递给dotaloader
        self.h0_sample_count = (
            int(round(len(self.datalist) * float(getattr(cfg, "h0_ratio", 0.0))))
            if bool(getattr(cfg, "allow_noise_only", False)) else 0
        )

    def __len__(self):
        return len(self.datalist)                       

    def __getitem__(self, idx):
        return idx

    def _is_noise_only(self, idx: int) -> bool:
        if not bool(getattr(self.cfg, "allow_noise_only", False)):
            return False
        return _is_h0_index(
            idx,
            len(self.datalist),
            float(getattr(self.cfg, "h0_ratio", 0.0)),
        )
    
    @property
    def sample_num(self):
        return len(self)

class TestDataset:
    def __init__(
        self, 
        names: List[str], 
        ground_truths: List[str] # 每个dB一个数据集txt文件
    ):
        self.datalist = []
        for name, ground_truth in zip(names, ground_truths): # TODO 体现不同dB量级下的数据
            lines = self.load_one_dataset(ground_truth)
            print(f'{ground_truth}: {len(lines)} samples')
            for line in lines:
                data = line.split() 
                wav, label = data[0], data[1]
                explicit_h0 = None if len(data) < 3 else bool(int(data[2]))
                valid_path = data[3] if len(data) >= 4 else None
                latent_path = data[4] if len(data) >= 5 else None
                tracks_path = data[5] if len(data) >= 6 else None
                self.datalist.append([name, wav, label, explicit_h0, valid_path, latent_path, tracks_path])

    @staticmethod
    def load_one_dataset(spk2wav):
        lines = [line.strip() for line in open(spk2wav)]
        return lines
    
    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):

        name, spec_path, label_path, explicit_h0, valid_path, latent_path, tracks_path = self.datalist[idx]
        
        # 加载wav和label的npy文件
        spec = np.load(spec_path) # [150, 300]
        label = np.load(label_path) # [150, 300]
        spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze_(0)
        label_tensor = torch.tensor(label, dtype=torch.float32).unsqueeze_(0)
        valid_mask = (
            torch.tensor(np.load(valid_path), dtype=torch.float32).unsqueeze_(0)
            if valid_path is not None
            else torch.ones_like(label_tensor)
        )
        mask_latent = (
            torch.tensor(np.load(latent_path), dtype=torch.float32).unsqueeze_(0)
            if latent_path is not None
            else label_tensor.clone()
        )
        is_noise_only = (
            bool(explicit_h0)
            if explicit_h0 is not None
            else bool(label_tensor.max().item() <= 0.0)
        )
        
        sample = SLDS(
            key=f'{name}_{Path(spec_path).stem}_{idx}',  # preserve validation source/SNR metadata
            ground_truth=label_tensor,  # 使用label作为ground_truth
            network_input=spec_tensor,    # 使用wav作为network_input
            is_noise_only=is_noise_only,
            valid_mask=valid_mask,
            mask_latent=mask_latent,
            metadata={"tracks_path": tracks_path},
        )

        return sample

    @property
    def sample_num(self):
        return len(self)

@dataclass
class SimulateConfig:
    seed: int = 7777
    simulation: dict = field(default_factory=dict)
    data_mode: str = "dynamic_online"
    len_each_epoch: int = 2000
    snr: int = -10
    snr_range: list = field(default_factory=lambda: [-18, -26])
    random_snr: bool = False
    num_lines_type: str = 'S'
    intermittency: bool = True
    freq_shift: bool = True
    group: bool = True
    time_masking: bool = False
    strong_weak: bool = True
    block_size: list = field(default_factory=lambda: [2, 5])
    intermittency_on_prob: float = 0.7
    intermittency_on_variation: list = field(default_factory=lambda: [0.7, 1.3])
    # Legacy block-mode compatibility.  The v3 default is Markov visibility,
    # where this value is intentionally unused (occlusion is explicit).
    intermittency_offscale: float = 0.0
    jitter_prob: float = 0.05
    jitter_range: int = 2
    n_freq: int = 256
    n_frames: int = 150
    res :int = 1
    noise_type: str = 'white'
    jtc_noise_matpath: str = './test.mat'
    mix_noise: bool = False
    frame_num: int = 64 ## train frame
    allow_noise_only: bool = False
    h0_ratio: float = 0.5
    target_h0_ratio: float = 0.10
    robust_validation: bool = False
    robust_val_samples: int = 600
    robust_snr_range: list = field(default_factory=lambda: [-28, -18])
    robust_val_seed: int = 1729
    # Robust validation augmentation is explicit rather than inherited from
    # the training branch through deepcopy.
    robust_time_masking: bool = False
    robust_intermittency: bool = True
    robust_freq_shift: bool = True
    sample_rate: int = 2000
    frame_length_ms: int = 1000
    frame_shift_ms: int = 1000
    structured_h0_ratio: float = 0.5
    track_variation_ranges: dict = field(default_factory=lambda: {
        "constant": [0.0, 0.0],
        "linear": [2.0, 5.0],
        "smooth_random_walk": [2.0, 5.0],
        "piecewise_linear": [2.0, 5.0],
        "low_rate_modulation": [2.0, 5.0],
    })
    prevent_crossing: bool = True
    min_track_gap: float = 1.0
    max_scene_attempts: int = 100
    visibility_mode: str = "markov"
    visibility: dict = field(default_factory=lambda: {
        "visible_range": [0.7, 1.3], "weak_range": [0.1, 0.3], "occluded_scale": 0.0,
        "initial_probabilities": {"visible": 0.72, "weak": 0.18, "occluded": 0.10},
        "transition": [[0.94, 0.05, 0.01], [0.15, 0.75, 0.10], [0.08, 0.17, 0.75]],
    })
    cluster: dict = field(default_factory=lambda: {
        "enabled": True, "sample_probability": 0.5, "size_range": [2, 4],
        "spacing_hz_range": [2.0, 4.0], "shared_motion": True, "independent_drift_scale": 0.15,
    })
    amplitude: dict = field(default_factory=lambda: {
        "weak_probability": 0.20, "normal_probability": 0.65, "strong_probability": 0.15,
        "weak_range": [0.20, 0.35], "normal_range": [0.50, 0.90], "strong_range": [0.90, 1.00],
    })

class RandomLengthCollate:
    '''
    支持随机帧长和相适应参数的仿真数据在线生成
    '''
    def __init__(self, Config, pipeline):
        
        self.cfg = Config
        self.pipeline = pipeline

    def __call__(self, batch_indices: list):

        batch_size = len(batch_indices)
        batch_rng = np.random.default_rng(make_sample_seed(int(getattr(self.cfg, "seed", 7777)), int(batch_indices[0]), 0, 0, "train"))
        if self.cfg.random_snr == True:
            snr = int(batch_rng.integers(self.cfg.snr_range[0], self.cfg.snr_range[1] + 1))
        else:
            snr = self.cfg.snr
        length2blocksize = {
            64:[6, 12],
            96:[6, 18],
            128:[6, 24],
            160:[6, 24],
            192:[6, 32],
            224:[6, 48],
            256:[6, 48],
        }
        length = int(batch_rng.choice(list(length2blocksize.keys())))
        block_size = length2blocksize[length]

        spec_list = []
        label_list = []
        keys = []
        is_noise_only_list = []
        valid_mask_list = []
        mask_latent_list = []
        metadata_list = []
        for idx in batch_indices:
            sample_rng = np.random.default_rng(make_sample_seed(int(getattr(self.cfg, "seed", 7777)), int(idx), 0, 0, "train"))
            is_noise_only = _is_h0_index(
                idx,
                int(getattr(self.cfg, "len_each_epoch", len(batch_indices))),
                float(getattr(self.cfg, "h0_ratio", 0.0)),
            ) and bool(getattr(self.cfg, "allow_noise_only", False))
            if is_noise_only:
                spec, label, metadata = generate_structured_noise_only_spec(
                    n_freq=self.cfg.n_freq,
                    n_frames=length,
                    res=self.cfg.res,
                    noise_type=self.cfg.noise_type,
                    sample_rate=int(getattr(self.cfg, "sample_rate", 2000)),
                    structured_ratio=float(getattr(self.cfg, "structured_h0_ratio", 0.5)),
                    return_metadata=True,
                    rng=sample_rng,
                )
            else:
                spec, label, metadata = generate_spec(
                        snr, 
                        self.cfg.num_lines_type, 
                        self.cfg.intermittency, 
                        self.cfg.freq_shift,
                        self.cfg.group,
                        self.cfg.strong_weak,
                        block_size,        
                        self.cfg.intermittency_on_prob,
                        self.cfg.intermittency_on_variation,
                        self.cfg.intermittency_offscale,
                        self.cfg.jitter_prob,
                        self.cfg.jitter_range,
                        self.cfg.n_freq,
                        length,
                        return_metadata=True,
                        sample_rate=int(getattr(self.cfg, "sample_rate", 2000)),
                        frame_length_ms=int(getattr(self.cfg, "frame_length_ms", 1000)),
                        frame_shift_ms=int(getattr(self.cfg, "frame_shift_ms", 1000)),
                        variation_ranges=getattr(self.cfg, "track_variation_ranges", None),
                        prevent_crossing=bool(getattr(self.cfg, "prevent_crossing", True)),
                        min_track_gap=float(getattr(self.cfg, "min_track_gap", 1.0)),
                        rng=sample_rng,
                )
            spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze_(0)
            label_tensor = torch.tensor(label, dtype=torch.float32).unsqueeze_(0)
            p = self.pipeline[0]
            base_valid = torch.tensor(
                metadata.get("valid_mask", np.ones_like(label)),
                dtype=torch.float32,
            ).unsqueeze(0)
            if self.cfg.time_masking and not is_noise_only:
                spec_tensor, time_valid = p.process_spec_time_masking(
                    spec_tensor, return_valid_mask=True, rng=sample_rng
                )
                valid_mask = base_valid * time_valid
                label_tensor = label_tensor * time_valid
            else:
                valid_mask = base_valid
            metadata["mask_obs"] = label_tensor.squeeze(0).detach().cpu().numpy()
            metadata["valid_mask"] = valid_mask.squeeze(0).detach().cpu().numpy()

            spec_list.append(spec_tensor)
            label_list.append(label_tensor)
            keys.append(f'random_generate_{idx}_frame_{length}')
            is_noise_only_list.append(is_noise_only)
            valid_mask_list.append(valid_mask)
            mask_latent_list.append(torch.tensor(metadata.get("mask_latent", label), dtype=torch.float32).unsqueeze(0))
            metadata_list.append(metadata)

        network_input = torch.stack(spec_list, dim=0)
        ground_truth = torch.stack(label_list, dim=0)

        return SLDB(
            batch_size=batch_size,
            keys=keys,
            network_input=network_input,
            ground_truth=ground_truth,
            is_noise_only=torch.tensor(is_noise_only_list, dtype=torch.bool),
            valid_mask=torch.stack(valid_mask_list, dim=0),
            mask_latent=torch.stack(mask_latent_list, dim=0),
            metadata=metadata_list,
        )

@dataclass
class WavDataModuleConfig(
    SimulateConfig
):
    name: List[str] = field(default_factory=list)
    ground_truths: List[str] = field(default_factory=list)
    name_val: List[str] = field(default_factory=list)
    ground_truths_val: List[str] = field(default_factory=list)
    ground_truths_h0_val: List[str] = field(default_factory=list)
    has_valid: bool = False
    has_h0_valid: bool = False
    sample_rate: int = 2000
    Online: bool = False
    Generate: bool = False
    RandomLenth: bool = False
    offline_h0_enabled: bool = False
    offline_h0_ground_truths: List[str] = field(default_factory=list)
    offline_h0_ratio: float = 0.0

class WavDataModule(LightningDataModule):
    def __init__(
        self,
        cfg: WavDataModuleConfig,
        dl_cfg: SpeakerDataLoaderConfig,
        pipeline
    ):
        super().__init__()
        self.cfg = cfg
        self.dl_cfg = dl_cfg
        self.pipeline = pipeline
        self.dataset = None
        self.valid_set = None
        self.h0_valid_set = None
        self.robust_set = None
        self.robust_cfg = None
    
    def setup(self, *args, **kwargs):

        simulation_cfg = getattr(self.cfg, "simulation", {})
        if OmegaConf.is_config(simulation_cfg):
            simulation_cfg = OmegaConf.to_container(simulation_cfg, resolve=True)
        if isinstance(simulation_cfg, dict) and simulation_cfg.get("continuity_master_root"):
            from src.data.module.continuity_master_dataset import ContinuityMasterDataset
            root = simulation_cfg["continuity_master_root"]
            online_root = simulation_cfg.get("continuity_online_root")
            if online_root:
                from src.data.module.continuity_online_dataset import ContinuityOnlineDataset
                self.dataset = ContinuityOnlineDataset(online_root, root, simulation_cfg.get("continuity_producer_workers", 12))
            else:
                self.dataset = ContinuityMasterDataset(root, "train")
            self.valid_set = ContinuityMasterDataset(root, "validation") if self.cfg.has_valid else None
            return
        if isinstance(simulation_cfg, dict) and simulation_cfg.get("version") == "line_sim_v4_mainline":
            if not (self.cfg.Online and self.cfg.Generate) or self.cfg.RandomLenth:
                raise ValueError("line_sim_v4_mainline requires Online=true, Generate=true, RandomLenth=false")
            self.dataset = DatasetOnlineGenerate(self.cfg, self.pipeline, dataset_role="train")
            self.valid_set = None
            if self.cfg.has_valid:
                val_cfg = copy.deepcopy(self.cfg)
                val_cfg.len_each_epoch = int(simulation_cfg.get("eval_samples", 600))
                val_cfg.seed = int(simulation_cfg.get("validation_seed", int(getattr(self.cfg, "seed", 7777)) + 101))
                val_cfg.random_snr = True
                val_cfg.snr_range = [-28, -19]
                val_cfg.simulation = copy.deepcopy(simulation_cfg)
                val_cfg.simulation["split"] = "val"
                self.valid_set = DatasetOnlineGenerate(val_cfg, self.pipeline, dataset_role="validation")
            self.h0_valid_set = None
            self.robust_set = None
            return

        if self.cfg.Online:
            if self.cfg.Generate:
                if not self.cfg.RandomLenth:
                    if str(getattr(self.cfg, "data_mode", "dynamic_online")) == "fixed_scene_online_render":
                        from src.data.module.fixed_scene_online_dataset import FixedSceneOnlineRenderDataset
                        self.dataset = FixedSceneOnlineRenderDataset(self.cfg, self.pipeline)
                    else:
                        self.dataset = DatasetOnlineGenerate(self.cfg, self.pipeline, dataset_role="train")
                else:
                    self.dataset = DatasetOnlineGenerateRandomLength(self.cfg, self.pipeline)
            else:
                self.dataset = DatasetOnline(
                    self.cfg.name,
                    self.cfg.ground_truths,
                    self.pipeline
            )
        else:
            offline_h0_paths = list(getattr(self.cfg, "offline_h0_ground_truths", []))
            if bool(getattr(self.cfg, "offline_h0_enabled", False)):
                missing = [path for path in offline_h0_paths if not Path(str(path)).is_file()]
                if not offline_h0_paths or missing:
                    raise FileNotFoundError(
                        "offline_h0_enabled=true requires generated H0 manifests; "
                        f"missing={missing or ['<empty manifest list>']}"
                    )
            from src.data.module.offline_line_dataset import OfflinePreaugmentedDataset
            self.dataset = OfflinePreaugmentedDataset(
                self.cfg.name,
                self.cfg.ground_truths,
                self.pipeline,
                offline_h0_paths if bool(getattr(self.cfg, "offline_h0_enabled", False)) else [],
            )

        self.valid_set = TestDataset(
            self.cfg.name_val,
            self.cfg.ground_truths_val
        ) if self.cfg.has_valid else None
        self.h0_valid_set = TestDataset(
            ["h0" for _ in self.cfg.ground_truths_h0_val],
            self.cfg.ground_truths_h0_val,
        ) if bool(getattr(self.cfg, "has_h0_valid", False)) and self.cfg.ground_truths_h0_val else None
        if bool(getattr(self.cfg, "robust_validation", False)):
            self.robust_cfg = copy.deepcopy(self.cfg)
            self.robust_cfg.Online = True
            self.robust_cfg.Generate = True
            self.robust_cfg.RandomLenth = False
            self.robust_cfg.data_mode = "dynamic_online"
            self.robust_cfg.has_valid = False
            self.robust_cfg.has_h0_valid = False
            self.robust_cfg.random_snr = True
            self.robust_cfg.num_lines_type = "L"
            # Robust validation is deliberately independent of the selected
            # training branch (including online-noaugment).  Each runtime
            # augmentation is explicitly configured; no value is inherited
            # accidentally from the training dataset.
            self.robust_cfg.time_masking = bool(getattr(self.cfg, "robust_time_masking", False))
            self.robust_cfg.intermittency = bool(getattr(self.cfg, "robust_intermittency", True))
            self.robust_cfg.freq_shift = bool(getattr(self.cfg, "robust_freq_shift", True))
            self.robust_cfg.intermittency_on_prob = 0.7
            self.robust_cfg.jitter_prob = 0.2
            self.robust_cfg.snr_range = list(getattr(self.cfg, "robust_snr_range", [-28, -18]))
            self.robust_cfg.len_each_epoch = int(getattr(self.cfg, "robust_val_samples", 600))
            self.robust_cfg.seed = int(getattr(self.cfg, "robust_val_seed", 1729))
            self.robust_cfg.allow_noise_only = False
            self.robust_cfg.h0_ratio = 0.0
            self.robust_set = DatasetOnlineGenerate(self.robust_cfg, self.pipeline, dataset_role="robust")
    
    def summary(self):
        print(f"### {'-'.join(self.cfg.name)} statistics ###")
        print(f"training samples: {self.dataset.sample_num}")
        if hasattr(self.dataset, "h0_sample_count"):
            actual_h0 = self.dataset.h0_sample_count / max(1, self.dataset.sample_num)
            print(
                "FreqLine dataset distribution: "
                f"branch_dataset={'online' if self.cfg.Online else 'offline'} "
                f"requested_h0_ratio={float(getattr(self.cfg, 'h0_ratio', 0.0) if self.cfg.Online else getattr(self.cfg, 'target_h0_ratio', getattr(self.cfg, 'offline_h0_ratio', 0.0))):.6f} "
                f"actual_h0_count={self.dataset.h0_sample_count} "
                f"actual_h0_ratio={actual_h0:.6f} "
                f"positive_sample_count={self.dataset.sample_num - self.dataset.h0_sample_count}"
            )
        elif self.cfg.Online and bool(getattr(self.cfg, "allow_noise_only", False)):
            requested = float(getattr(self.cfg, "h0_ratio", 0.0))
            estimated = int(getattr(self.dataset, "h0_sample_count", round(self.dataset.sample_num * requested)))
            print(
                "FreqLine dataset distribution: "
                f"branch_dataset=online requested_h0_ratio={requested:.6f} "
                f"actual_h0_count~{estimated}/1000 actual_h0_ratio~{requested:.6f} "
                f"positive_sample_count~{1000 - estimated}"
            )
        if self.cfg.has_valid:
            print(f"valid samples: {self.valid_set.sample_num}")
            val_batch_size = max(1, int(self.dl_cfg.val_batch_size))
            print(f"validation batch_size: {val_batch_size}")
            print(f"validation batch count (single process): {math.ceil(self.valid_set.sample_num / val_batch_size)}")
            print(f"ground_truths_val: {list(self.cfg.ground_truths_val)}")
        if self.robust_set is not None:
            print(f"robust validation samples: {self.robust_set.sample_num}")
        if self.h0_valid_set is not None:
            print(f"H0 validation samples: {self.h0_valid_set.sample_num}")

    def train_dataloader(self):

        if not self.cfg.RandomLenth:
            from src.data.module.continuity_online_dataset import ContinuityEpochSampler, ContinuityOnlineDataset
            collate_fn = SLDB.default_collate_fn
            assert collate_fn is not None, f'invalid collate_type {self.cfg.collate_type}'
            sampler = ContinuityEpochSampler(self.dataset) if isinstance(self.dataset, ContinuityOnlineDataset) else None
            return DataLoader(
                self.dataset,
                batch_size=self.dl_cfg.batch_size,
                num_workers=self.dl_cfg.num_workers,
                collate_fn=collate_fn,
                pin_memory=True,
                shuffle=sampler is None,
                sampler=sampler,
                drop_last=True
            )
        else:

            collate_fn = RandomLengthCollate(self.cfg, self.pipeline)
            return DataLoader(
                self.dataset,
                batch_size=self.dl_cfg.batch_size,
                num_workers=self.dl_cfg.num_workers,
                collate_fn=collate_fn,
                pin_memory=True,
                shuffle=True,
                drop_last=True
            )
        
    def val_dataloader(self):
        if self.valid_set is not None:
            anchor_loader = DataLoader(
                self.valid_set,
                batch_size=self.dl_cfg.val_batch_size,
                shuffle=False,
                num_workers=1,
                collate_fn=SLDB.default_collate_fn
            )
            if self.robust_set is not None:
                robust_loader = DataLoader(
                    self.robust_set,
                    batch_size=self.dl_cfg.val_batch_size,
                    shuffle=False,
                    num_workers=1,
                    collate_fn=SLDB.default_collate_fn,
                    # Keep robust validation's random-SNR stream independent
                    # from the training/anchor workers and reproducible.
                    generator=torch.Generator().manual_seed(int(getattr(self.cfg, "robust_val_seed", 1729))),
                )
                loaders = [anchor_loader, robust_loader]
                if self.h0_valid_set is not None:
                    loaders.append(DataLoader(self.h0_valid_set, batch_size=self.dl_cfg.val_batch_size, shuffle=False, num_workers=1, collate_fn=SLDB.default_collate_fn))
                return loaders
            if self.h0_valid_set is not None:
                return [anchor_loader, DataLoader(self.h0_valid_set, batch_size=self.dl_cfg.val_batch_size, shuffle=False, num_workers=1, collate_fn=SLDB.default_collate_fn)]
            return anchor_loader
        else:
            return None
