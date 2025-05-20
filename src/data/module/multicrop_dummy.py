import random
from typing import List
from dataclasses import dataclass

import torch
from src.utils import print
from src.data.common import WebDataSetShardConfig, SpeakerDataLoaderConfig
from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule
from src.data.training_batch import SpeakerClassificationDataSample
from src.data.preprocess.base import Preprocessor
from src.data.module.multicrop_wav_dataset import multi_crop_collate_fn


@dataclass
class MultiCropDummyDataModuleConfig:
    name: str = 'dummy'
    speaker_num: int = 5994
    wav_dur_global: float = 3
    wav_dur_local: float = 1.5
    global_crops: int = 2
    local_crops: int = 8
    sample_num: int = 1000
    sample_rate: int = 16000
    batch_size: int = 32

    speaker_num: int = 5994 # same as vox2 dev

class MultiCropDummyGenerator:
    # generator random 10s samples
    def __init__(
        self,
        wav_dur_global: float = 3,
        wav_dur_local: float = 1.5,
        global_crops: int = 2,
        local_crops: int = 8,
        sample_rate: int = 16000,
        sample_num: int = 1000, 
        speaker_num: int = 5994,
        batch_size: int = 32
    ):
        self.wav_dur_global = wav_dur_global
        self.wav_dur_local = wav_dur_local
        self.global_crops = global_crops
        self.local_crops = local_crops
        self.sample_rate = sample_rate
        self.sample_num = sample_num
        self.speaker_num = speaker_num
        self.batch_size = batch_size

        self.global_frames = int(self.sample_rate * self.wav_dur_global)
        self.local_frames = int(self.sample_rate * self.wav_dur_local)
    
    def __len__(self):
        return self.sample_num

    def __getitem__(self, idx):
        samples = []
        for _ in range(self.batch_size):
            spk = random.randint(0, self.speaker_num)
            global_crops = [self.get_global(spk) for _ in range(self.global_crops)]
            local_crops = [self.get_local(spk) for _ in range(self.local_crops)]
            samples.append(global_crops+local_crops)
        return multi_crop_collate_fn(samples, self.global_crops)

    def get_global(self, spk):
        return SpeakerClassificationDataSample(
            key = str(spk),
            ground_truth=spk,
            network_input=torch.randn(1, self.global_frames),
            domain='dummy'
        )
    
    def get_local(self, spk):
        return SpeakerClassificationDataSample(
            key = str(spk),
            ground_truth=spk,
            network_input=torch.randn(1, self.local_frames),
            domain='dummy'
        )

class MultiCropDummyDataModule(LightningDataModule):
    def __init__(
        self, 
        cfg: MultiCropDummyDataModuleConfig,
        dl_cfg: SpeakerDataLoaderConfig,
        train_pipeline: List[Preprocessor]
    ):
        super().__init__()
        self.cfg = cfg
        self.dl_cfg = dl_cfg

        self.name = cfg.name

        self._num_speakers: int = cfg.speaker_num
        self.train_ds = MultiCropDummyGenerator(
            cfg.wav_dur_global,
            cfg.wav_dur_local,
            cfg.global_crops,
            cfg.local_crops,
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
        print('Multi Crop Dummy Dataset')
