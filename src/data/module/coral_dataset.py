from typing import List
from dataclasses import dataclass

from src.utils import print
from src.data.common import WebDataSetShardConfig, SpeakerDataLoaderConfig
from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule
from src.data.training_batch import SpeakerClassificationDataBatch
from src.data.preprocess.base import Preprocessor
from src.data.module.wav_dataset import Dataset


@dataclass
class CoralDataModuleConfig:
    src_spk2wav: str
    src_speaker_num: int
    dst_spk2wav: str
    dst_speaker_num: int
    min_dur: float = 3
    sample_rate: int = 16000

class CombinedDataLoader:
    def __init__(
        self,
        src: DataLoader,
        dst: DataLoader
    ):
        self.src = iter(src)
        self.dst = iter(dst)
    
    def __len__(self):
        return min(len(self.src), len(self.dst))
    
    def __getitem__(self, idx):
        return [next(self.src), next(self.dst)]

class CoralDataModule(LightningDataModule):
    def __init__(
        self,
        cfg: CoralDataModuleConfig,
        dl_cfg: SpeakerDataLoaderConfig,
        train_pipeline: List[Preprocessor] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.dl_cfg = dl_cfg
        self.train_pipeline = train_pipeline
        self.src_dataset: Dataset = None
        self.dst_dataset: Dataset = None
        self._src_speaker_num: int = None
        self._dst_speaker_num: int = None
    
    def setup(self, stage = None):
        self.src_dataset = Dataset(
            self.cfg.src_spk2wav,
            self.cfg.min_dur,
            self.cfg.sample_rate,
            self.train_pipeline
        )
        self.dst_dataset = Dataset(
            self.cfg.dst_spk2wav,
            self.cfg.min_dur,
            self.cfg.sample_rate,
            self.train_pipeline
        )
    
    def train_dataloader(self):
        src_loader = DataLoader(
            self.src_dataset,
            batch_size=self.dl_cfg.batch_size,
            shuffle=True,
            num_workers=self.dl_cfg.num_workers,
            collate_fn=SpeakerClassificationDataBatch.pad_right_collate_fn,
            pin_memory=self.dl_cfg.pin_memory
        )
        dst_loader = DataLoader(
            self.dst_dataset,
            batch_size=self.dl_cfg.batch_size,
            shuffle=True,
            num_workers=self.dl_cfg.num_workers,
            collate_fn=SpeakerClassificationDataBatch.pad_right_collate_fn,
            pin_memory=self.dl_cfg.pin_memory
        )
        train_loader = DataLoader(
            CombinedDataLoader(src_loader, dst_loader),
            batch_size=None,
            collate_fn=None
        )
        print(len(train_loader), len(src_loader), len(dst_loader))
        return train_loader