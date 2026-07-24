from typing import List, Optional
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import torch
import scipy.io
from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule

from src.utils import print
from src.data.common import SpeakerDataLoaderConfig
from src.data.preprocess.base import Preprocessor
from src.data.preprocess.spec_augment import generate_base_spec, render_spec_from_base
from src.data.training_batch import SpecLinePairDataSample as SLPDS
from src.data.training_batch import SpecLinePairDataBatch as SLPDB
from src.data.training_batch import SpecLineDataSample as SLDS
from src.data.training_batch import SpecLineDataBatch as SLDB
from src.data.module.simulate_line_dataset import make_sample_seed


class DatasetOnlineGenerateConsistency:
    """
    在线生成仿真一致性数据：每个样本包含正负一对
    正负样本共享相同线谱位置，差异仅来自干扰/噪声等增强
    """
    def __init__(self, cfg, pipeline) -> None:
        self.cfg = cfg
        self.pipeline = pipeline
        print(
            f'len_each_epoch: {cfg.len_each_epoch}\n'
            f'pos/neg noise: {cfg.pos_noise_type}/{cfg.neg_noise_type}\n'
            f'cfg.len_each_epoch: {cfg.len_each_epoch}\n'
        )
        self.datalist = [i for i in range(cfg.len_each_epoch)]

        self.jtc_noise = None
        base_noise_type = cfg.noise_type
        pos_noise_type = cfg.pos_noise_type if cfg.pos_noise_type is not None else base_noise_type
        neg_noise_type = cfg.neg_noise_type if cfg.neg_noise_type is not None else base_noise_type
        pos_mix_noise = cfg.pos_mix_noise if cfg.pos_mix_noise is not None else cfg.mix_noise
        neg_mix_noise = cfg.neg_mix_noise if cfg.neg_mix_noise is not None else cfg.mix_noise
        need_jtc = (
            pos_noise_type == 'jtc_noise'
            or neg_noise_type == 'jtc_noise'
            or pos_mix_noise
            or neg_mix_noise
        )
        if cfg.jtc_noise_matpath and need_jtc:
            info = scipy.io.loadmat(cfg.jtc_noise_matpath)
            self.jtc_noise = info.get('noise_spec', None)

        self.noise_type_list = ['white', 'jtc_noise']

    def __len__(self):
        return len(self.datalist)

    def _pick(self, value, fallback):
        return fallback if value is None else value

    def _choose_noise_type(self, mix_noise: bool, noise_type: str):
        if mix_noise:
            return str(self._sample_rng.choice(self.noise_type_list))
        return noise_type

    def __getitem__(self, idx):
        self._sample_rng = np.random.default_rng(make_sample_seed(int(getattr(self.cfg, "seed", 7777)), idx))
        # snr
        if self.cfg.random_snr:
            base_snr = int(self._sample_rng.integers(self.cfg.snr_range[0], self.cfg.snr_range[1] + 1))
            pos_snr = base_snr
            neg_snr = max(base_snr - 2, -28)
        else:
            base_snr = self.cfg.snr
            pos_snr = self._pick(self.cfg.pos_snr, base_snr)
            neg_snr = self._pick(self.cfg.neg_snr, base_snr)

        # noise type
        pos_noise_type = self._pick(self.cfg.pos_noise_type, self.cfg.noise_type)
        neg_noise_type = self._pick(self.cfg.neg_noise_type, self.cfg.noise_type)
        pos_mix_noise = self._pick(self.cfg.pos_mix_noise, self.cfg.mix_noise)
        neg_mix_noise = self._pick(self.cfg.neg_mix_noise, self.cfg.mix_noise)
        choose_pos_noise = self._choose_noise_type(pos_mix_noise, pos_noise_type)
        choose_neg_noise = self._choose_noise_type(neg_mix_noise, neg_noise_type)

        # shared base spec (line positions)
        base = generate_base_spec(
            num_lines_type=self.cfg.num_lines_type,
            group=self.cfg.group,
            strong_weak=self.cfg.strong_weak,
            n_freq=self.cfg.n_freq,
            n_frames=self.cfg.n_frames,
            res=self.cfg.res,
            sample_rate=self.cfg.sample_rate,
            frame_length_ms=self.cfg.frame_length_ms,
            frame_shift_ms=self.cfg.frame_shift_ms,
            variation_ranges=getattr(self.cfg, "track_variation_ranges", None),
            prevent_crossing=bool(getattr(self.cfg, "prevent_crossing", True)),
            min_track_gap=float(getattr(self.cfg, "min_track_gap", 1.0)),
            rng=self._sample_rng,
        )

        # force pos/neg intermittency modes
        pos_intermittency = True
        neg_intermittency = True

        pos_spec, pos_label = render_spec_from_base(
            base,
            snr=pos_snr,
            intermittency=pos_intermittency,
            freq_shift=self._pick(self.cfg.pos_freq_shift, self.cfg.freq_shift),
            block_size=self._pick(self.cfg.pos_block_size, self.cfg.block_size),
            intermittency_on_prob=self._pick(self.cfg.pos_intermittency_on_prob, self.cfg.intermittency_on_prob),
            intermittency_on_variation=self._pick(
                self.cfg.pos_intermittency_on_variation, self.cfg.intermittency_on_variation
            ),
            jitter_prob=self._pick(self.cfg.pos_jitter_prob, self.cfg.jitter_prob),
            jitter_range=self._pick(self.cfg.pos_jitter_range, self.cfg.jitter_range),
            noise_type=choose_pos_noise,
            jtc_noise=self.jtc_noise,
            label_from_base=True,
            offscale_as_on=True,
            rng=self._sample_rng,
        )

        neg_spec, neg_label = render_spec_from_base(
            base,
            snr=neg_snr,
            intermittency=neg_intermittency,
            freq_shift=self._pick(self.cfg.neg_freq_shift, self.cfg.freq_shift),
            block_size=self._pick(self.cfg.neg_block_size, self.cfg.block_size),
            intermittency_on_prob=self._pick(self.cfg.neg_intermittency_on_prob, self.cfg.intermittency_on_prob),
            intermittency_on_variation=self._pick(
                self.cfg.neg_intermittency_on_variation, self.cfg.intermittency_on_variation
            ),
            intermittency_offscale=self._pick(self.cfg.neg_intermittency_offscale, self.cfg.intermittency_offscale),
            jitter_prob=self._pick(self.cfg.neg_jitter_prob, self.cfg.jitter_prob),
            jitter_range=self._pick(self.cfg.neg_jitter_range, self.cfg.jitter_range),
            noise_type=choose_neg_noise,
            jtc_noise=self.jtc_noise,
            label_from_base=True,
            rng=self._sample_rng,
        )

        pos_tensor = torch.tensor(pos_spec, dtype=torch.float32).unsqueeze_(0)
        neg_tensor = torch.tensor(neg_spec, dtype=torch.float32).unsqueeze_(0)
        pos_label_tensor = torch.tensor(pos_label, dtype=torch.float32).unsqueeze_(0)
        neg_label_tensor = torch.tensor(neg_label, dtype=torch.float32).unsqueeze_(0)

        p = self.pipeline[0]
        pos_valid_mask = torch.ones_like(pos_label_tensor)
        neg_valid_mask = torch.ones_like(neg_label_tensor)
        if self._pick(self.cfg.pos_time_masking, self.cfg.time_masking):
            pos_tensor, pos_valid_mask = p.process_spec_time_masking(
                pos_tensor, return_valid_mask=True, rng=self._sample_rng
            )
        if self._pick(self.cfg.neg_time_masking, self.cfg.time_masking):
            neg_tensor, neg_valid_mask = p.process_spec_time_masking(
                neg_tensor, return_valid_mask=True, rng=self._sample_rng
            )

        sample = SLPDS(
            key=f'pair_random_generate_{idx}',
            pos_input=pos_tensor,
            pos_label=pos_label_tensor,
            neg_input=neg_tensor,
            neg_label=neg_label_tensor,
            pos_valid_mask=pos_valid_mask,
            neg_valid_mask=neg_valid_mask,
        )
        return sample

    @property
    def sample_num(self):
        return len(self)


class TestDataset:
    def __init__(
        self,
        names: List[str],
        ground_truths: List[str]
    ):
        self.datalist = []
        for name, ground_truth in zip(names, ground_truths):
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

    @staticmethod
    def load_one_dataset(spk2wav):
        lines = [line.strip() for line in open(spk2wav)]
        return lines

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        spec_path, label_path, explicit_h0, valid_path, latent_path, tracks_path = self.datalist[idx]
        spec = np.load(spec_path)
        label = np.load(label_path)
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
            key=f'{Path(spec_path).stem}_{idx}',
            ground_truth=label_tensor,
            network_input=spec_tensor,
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
class WavDataModuleConsistencyConfig:
    len_each_epoch: int = 2000
    snr: int = -10
    snr_range: list = field(default_factory=lambda: [-26, -18])
    random_snr: bool = False
    num_lines_type: str = 'S'
    freq_shift: bool = True
    group: bool = True
    strong_weak: bool = False
    time_masking: bool = True
    block_size: list = field(default_factory=lambda: [6, 12])
    intermittency_on_prob: float = 0.7
    intermittency_on_variation: list = field(default_factory=lambda: [0.7, 1.3])
    intermittency_offscale: float = 0.2
    jitter_prob: float = 0.01
    jitter_range: int = 2
    n_freq: int = 256
    n_frames: int = 64
    res: int = 1
    noise_type: str = 'white'
    jtc_noise_matpath: str = './test.mat'
    mix_noise: bool = False
    frame_num: int = 64

    # pos config (optional override)
    pos_snr: Optional[int] = None
    pos_noise_type: Optional[str] = None
    pos_mix_noise: Optional[bool] = None
    pos_freq_shift: Optional[bool] = None
    pos_time_masking: Optional[bool] = None
    pos_block_size: Optional[list] = None
    pos_intermittency_on_prob: Optional[float] = None
    pos_intermittency_on_variation: Optional[list] = None
    pos_intermittency_offscale: Optional[float] = None
    pos_jitter_prob: Optional[float] = None
    pos_jitter_range: Optional[int] = None

    # neg config (optional override)
    neg_snr: Optional[int] = None
    neg_noise_type: Optional[str] = None
    neg_mix_noise: Optional[bool] = None
    neg_freq_shift: Optional[bool] = None
    neg_time_masking: Optional[bool] = None
    neg_block_size: Optional[list] = None
    neg_intermittency_on_prob: Optional[float] = None
    neg_intermittency_on_variation: Optional[list] = None
    neg_intermittency_offscale: Optional[float] = None
    neg_jitter_prob: Optional[float] = None
    neg_jitter_range: Optional[int] = None

    name: List[str] = field(default_factory=list)
    ground_truths: List[str] = field(default_factory=list)
    name_val: List[str] = field(default_factory=list)
    ground_truths_val: List[str] = field(default_factory=list)
    has_valid: bool = False
    seed: int = 7777
    sample_rate: int = 2000
    frame_length_ms: int = 1000
    frame_shift_ms: int = 1000
    track_variation_ranges: dict = field(default_factory=lambda: {
        "constant": [0.0, 0.0],
        "linear": [2.0, 5.0],
        "smooth_random_walk": [2.0, 5.0],
        "piecewise_linear": [2.0, 5.0],
        "low_rate_modulation": [2.0, 5.0],
    })
    prevent_crossing: bool = True
    min_track_gap: float = 1.0
    Online: bool = False
    Generate: bool = False
    RandomLenth: bool = False


class WavDataModuleConsistency(LightningDataModule):
    def __init__(
        self,
        cfg: WavDataModuleConsistencyConfig,
        dl_cfg: SpeakerDataLoaderConfig,
        pipeline
    ):
        super().__init__()
        self.cfg = cfg
        self.dl_cfg = dl_cfg
        self.pipeline = pipeline
        self.dataset = None
        self.valid_set = None

    def setup(self, *args, **kwargs):
        self.dataset = DatasetOnlineGenerateConsistency(
            self.cfg,
            self.pipeline
        )

        self.valid_set = TestDataset(
            self.cfg.name_val,
            self.cfg.ground_truths_val
        ) if self.cfg.has_valid else None

    def summary(self):
        print("### consistency online statistics ###")
        print(f"training samples: {self.dataset.sample_num}")
        if self.cfg.has_valid:
            print(f"valid samples: {self.valid_set.sample_num}")

    def train_dataloader(self):
        collate_fn = SLPDB.default_collate_fn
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
            return DataLoader(
                self.valid_set,
                batch_size=1,
                shuffle=False,
                num_workers=1,
                collate_fn=SLDB.default_collate_fn
            )
        else:
            return None
