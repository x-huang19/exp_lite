import random
from typing import List, Tuple, Optional
from pathlib import Path
from dataclasses import dataclass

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

class TestDataset:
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
        
        sample = SLDS(
            key=f'{Path(wav_path).stem}_{idx}',  # 使用文件名+索引作为唯一标识
            ground_truth=label_tensor.unsqueeze_(0),  # 使用label作为ground_truth
            network_input=spec_tensor.unsqueeze_(0),    # 使用wav作为network_input
        )
        return sample

    @property
    def sample_num(self):
        return len(self)

@dataclass
class WavDataModuleConfig:
    name: List[str]
    ground_truths: List[str]
    name_val: List[str]
    ground_truths_val: List[str]
    has_valid: bool = False
    sample_rate: int = 16000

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
        self.dataset: Dataset = None
        self.valid_set: Dataset = None
    
    def setup(self, *args, **kwargs):
        self.dataset = Dataset(
            self.cfg.name,
            self.cfg.ground_truths,
            self.pipeline
        )

        self.valid_set = TestDataset(
            self.cfg.name_val,
            self.cfg.ground_truths_val
        ) if self.cfg.has_valid else None
    
    def summary(self):
        print(f"### {'-'.join(self.cfg.name)} statistics ###")
        print(f"training samples: {self.dataset.sample_num}")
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
