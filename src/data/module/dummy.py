import random
from typing import List
from dataclasses import dataclass

import torch
from src.utils import print
from src.data.common import WebDataSetShardConfig, SpeakerDataLoaderConfig
from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule
from src.data.training_batch import SpeakerClassificationDataBatch
from src.data.preprocess.base import Preprocessor


@dataclass
class DummyDataModuleConfig:
    name: str = 'dummy'
    speaker_num: str = 5994
    sample_len: float = 6
    sample_num: int = 1000
    sample_rate: int = 16000
    batch_size: int = 32

    speaker_num: int = 5994 # same as vox2 dev

class DummyGenerator:
    # generator random 10s samples
    def __init__(
        self,
        sample_len,
        sample_rate,
        sample_num, 
        speaker_num,
        batch_size
    ):
        self.sample_len = sample_len
        self.sample_rate = sample_rate
        self.sample_num = sample_num
        self.speaker_num = speaker_num
        self.batch_size = batch_size
    
    def __len__(self):
        return self.sample_num

    def __getitem__(self, i):
        return SpeakerClassificationDataBatch(
                batch_size=self.batch_size,
                keys=[str(
                    random.randint(0, self.speaker_num)
                ) for _ in range(self.batch_size)],
                network_input=torch.randn(
                    self.batch_size, 1, self.sample_len * self.sample_rate
                ),
                ground_truth=torch.randint(0, self.speaker_num, [self.batch_size])
            )

class DummyDataModule(LightningDataModule):
    def __init__(
        self, 
        cfg: DummyDataModuleConfig,
        dl_cfg: SpeakerDataLoaderConfig,
        train_pipeline: List[Preprocessor]
    ):
        super().__init__()
        self.cfg = cfg
        self.dl_cfg = dl_cfg

        self.name = cfg.name

        self._num_speakers: int = cfg.speaker_num
        self.train_ds = DummyGenerator(
            cfg.sample_len, 
            cfg.sample_rate, 
            cfg.sample_num, 
            cfg.speaker_num,
            cfg.batch_size
        )
    
    @property
    def num_speakers(self) -> int:
        return self._num_speakers

    def _is_prepared(self):
        return True

    def setup(self, *args, **kwargs):
        pass

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.train_ds,
            batch_size=None,
            num_workers=self.dl_cfg.num_workers,
            pin_memory=self.dl_cfg.pin_memory,
        )

    def summary(self):
        print('Dummy Dataset')
