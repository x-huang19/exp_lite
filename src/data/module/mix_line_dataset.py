from typing import List, Tuple, Optional
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import torch
import soundfile
import torchaudio.functional as F_ta
from src.utils import print
from src.data.common import SpeakerDataLoaderConfig
from torch.utils.data import DataLoader, ConcatDataset
from pytorch_lightning import LightningDataModule
from src.data.training_batch import SpecLineDataBatch as SLDB
from src.data.training_batch import SpecLineDataSample as SLDS
from src.data.preprocess.base import Preprocessor
from src.utils import pad_wav
from src.data.preprocess.spec_augment import generate_structured_noise_only_spec, generate_spec
from src.data.module.simulate_line_dataset import make_sample_seed

class Dataset:
    def __init__(
        self, 
        names: List[str], 
        ground_truths: List[str], # 每个dB一个数据集txt文件
        pipeline: List[Preprocessor] = None
    ):
        self.datalist = []
        self.pipeline = pipeline
        for name, ground_truth in zip(names, ground_truths): # TODO 体现不同dB量级下的数据
            lines = self.load_one_dataset(ground_truth)
            print(f'{ground_truth}: {len(lines)} samples')
            for line in lines:
                data = line.split() # weight TODO
                wav, label = data[0], data[1]
                self.datalist.append([wav, label])

    @staticmethod
    def load_one_dataset(spk2wav):
        lines = [line.strip() for line in open(spk2wav)]
        return lines
    
    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        wav_path, label_path = self.datalist[idx]
        
        # 加载wav和label的npy文件
        spec = np.load(wav_path)
        spec = spec
        label = np.load(label_path)
        label = label
        spec_tensor = torch.tensor(spec, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.float32)
        
        p = self.pipeline[0]
        # spec_tensor, label_tensor = p.process_spec_clip_only(spec_tensor, label_tensor)
        spec_tensor, label_tensor = p.process_spec_flip_only(spec_tensor, label_tensor)

        sample = SLDS(
            key=f'{Path(wav_path).stem}_{idx}',  # 使用文件名+索引作为唯一标识
            ground_truth=label_tensor.unsqueeze_(0),  # 使用label作为ground_truth
            network_input=spec_tensor.unsqueeze_(0),    # 使用wav作为network_input
        )
        return sample

    @property
    def sample_num(self):
        return len(self) 

class DatasetOnlineGenerate:
    '''
    在线生成仿真数据
    '''
    def __init__(self, cfg, pipeline) -> None:
        self.cfg = cfg
        self.pipeline = pipeline
        print(cfg.len_each_epoch)
        self.datalist = [i for i in range(cfg.len_each_epoch)] # 用于传递给dotaloader

    def __len__(self):
        return len(self.datalist)                       

    def __getitem__(self, idx):

        sample_rng = np.random.default_rng(
            make_sample_seed(int(getattr(self.cfg, "seed", 7777)), idx)
        )
        # All simulator and augmentation draws use this per-sample stream.
        if self.cfg.random_snr == True:
            snr = int(sample_rng.integers(self.cfg.snr_range[0], self.cfg.snr_range[1] + 1))
        else:
            snr = self.cfg.snr

        is_noise_only = self.cfg.allow_noise_only and bool(
            ((idx + 1) * int(round(self.cfg.len_each_epoch * self.cfg.h0_ratio))) // max(1, self.cfg.len_each_epoch)
            != (idx * int(round(self.cfg.len_each_epoch * self.cfg.h0_ratio))) // max(1, self.cfg.len_each_epoch)
        )
        if is_noise_only:
            spec, label, metadata = generate_structured_noise_only_spec(
                n_freq=self.cfg.n_freq,
                n_frames=self.cfg.n_frames,
                sample_rate=self.cfg.sample_rate,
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
                    self.cfg.block_size,        
                    self.cfg.intermittency_on_prob,
                    self.cfg.intermittency_on_variation,
                    self.cfg.intermittency_offscale,
                    self.cfg.jitter_prob,
                    self.cfg.jitter_range,
                    self.cfg.n_freq,
                    self.cfg.n_frames,
                    return_metadata=True,
                    sample_rate=self.cfg.sample_rate,
                    frame_length_ms=self.cfg.frame_length_ms,
                    frame_shift_ms=self.cfg.frame_shift_ms,
                    variation_ranges=getattr(self.cfg, "track_variation_ranges", None),
                    prevent_crossing=bool(getattr(self.cfg, "prevent_crossing", True)),
                    min_track_gap=float(getattr(self.cfg, "min_track_gap", 1.0)),
                    rng=sample_rng,
            )

        spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze_(0)
        label_tensor = torch.tensor(label, dtype=torch.float32).unsqueeze_(0)
        p = self.pipeline[0]
        valid_mask = torch.tensor(metadata.get("valid_mask", np.ones_like(label)), dtype=torch.float32).unsqueeze(0)
        if self.cfg.time_masking and not is_noise_only:
            spec_tensor, time_valid = p.process_spec_time_masking(
                spec_tensor, return_valid_mask=True, rng=sample_rng
            )
            valid_mask = valid_mask * time_valid
            label_tensor = label_tensor * time_valid

        sample = SLDS(
            key=f'random_generate_{idx}',  # 使用文件名+索引作为唯一标识
            ground_truth=label_tensor,  # 使用label作为ground_truth
            network_input=spec_tensor,    # 使用wav作为network_input
            valid_mask=valid_mask,
            is_noise_only=is_noise_only,
            mask_latent=torch.tensor(metadata.get("mask_latent", label), dtype=torch.float32).unsqueeze_(0),
            metadata=metadata,
        )

        return sample
    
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
                self.datalist.append([wav, label])

    @staticmethod
    def load_one_dataset(spk2wav):
        lines = [line.strip() for line in open(spk2wav)]
        return lines
    
    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):

        spec_path, label_path = self.datalist[idx]
        
        # 加载wav和label的npy文件
        spec = np.load(spec_path) # [150, 300]
        label = np.load(label_path) # [150, 300]
        spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze_(0)
        label_tensor = torch.tensor(label, dtype=torch.float32).unsqueeze_(0)
        
        sample = SLDS(
            key=f'{Path(spec_path).stem}_{idx}',  # 使用文件名+索引作为唯一标识
            ground_truth=label_tensor,  # 使用label作为ground_truth
            network_input=spec_tensor,    # 使用wav作为network_input
        )

        return sample

    @property
    def sample_num(self):
        return len(self)

@dataclass
class SimulateConfig:
    seed: int = 7777
    len_each_epoch: int = 2000
    snr: int = -10, 
    snr_range: list = [-18,-26],
    random_snr: bool = False,
    num_lines_type: str = 'S', 
    intermittency: bool = True, 
    freq_shift: bool = True, 
    group: bool = True, 
    time_masking: bool = True, 
    strong_weak: bool = False
    block_size: list = [2, 5],   
    intermittency_on_prob: float = 0.7,
    intermittency_on_variation: list = [0.7, 1.3],
    intermittency_offscale: float = 0.2,
    jitter_prob: float = 0.05,
    jitter_range: int = 2,
    n_freq: int = 256,
    n_frames: int = 64
    allow_noise_only: bool = False
    h0_ratio: float = 0.5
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

@dataclass
class WavDataModuleConfig(
    SimulateConfig
):
    name: List[str] = field(default_factory=list)
    ground_truths: List[str] = field(default_factory=list)
    name_val: List[str] = field(default_factory=list)
    ground_truths_val: List[str] = field(default_factory=list)
    has_valid: bool = False
    sample_rate: int = 2000
    Online: bool = False
    Generate: bool = False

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
    
    def setup(self, *args, **kwargs):

        ## mix training
        self.dataset_onlineger = DatasetOnlineGenerate(self.cfg, self.pipeline)
        self.dataset_real = Dataset(self.cfg.name,
                                    self.cfg.ground_truths,
                                    self.pipeline)
        self.dataset = ConcatDataset([self.dataset_real, self.dataset_onlineger])
        self.valid_set = TestDataset(
            self.cfg.name_val,
            self.cfg.ground_truths_val
        ) if self.cfg.has_valid else None
    
    def summary(self):
        print(f"### mixtraining statistics ###")
        print(f"read data training samples: {self.dataset_real.sample_num}")
        print(f"simulate data training samples: {self.cfg.len_each_epoch}")
        if self.cfg.has_valid:
            print(f"valid samples: {self.valid_set.sample_num}")

    def train_dataloader(self):
        collate_fn = SLDB.default_collate_fn
        assert collate_fn is not None, f'invalid collate_type {self.cfg.collate_type}'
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
