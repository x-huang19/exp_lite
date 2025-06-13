import random
from typing import List
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch
import kaldiio
from src.utils import print
from src.data.common import SpeakerDataLoaderConfig
from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule
from src.data.training_batch import SpeakerClassificationDataBatch as SCDB
from src.data.training_batch import SpeakerClassificationDataSample as SCDS


class OfflineDataset:
    def __init__(
        self,
        name: str,
        spk_num: int, 
        spk2utt: str,
        utt2feat: str,
        chunk_size: int = 200,
        mode: str = 'utt'
    ):
        self.spk2utt = {}
        self.utt2spk = {}
        self.uttlist = []
        for line in open(spk2utt):
            spk, *utts = line.strip().split()
            self.spk2utt[spk] = utts
            for utt in utts:
                self.utt2spk[utt] = spk
            self.uttlist += utts
        self.spklist = sorted(list(set(self.spk2utt)))
        assert spk_num == len(self.spklist)
        self.spk2idx = {spk: idx for idx, spk in enumerate(self.spklist)}
        self.idx2spk = {idx: spk for idx, spk in enumerate(self.spklist)}
        self.reader = kaldiio.load_scp(utt2feat)
        assert len(self.reader) == len(self.uttlist), \
            f'utt_num({len(self.uttlist)}) in spk2utt != len(self.reader)({len(self.reader)})'

        self.name = name
        self.chunk_size = chunk_size
        self.mode = mode
    
    def __len__(self):
        return len(self.reader)

    @property
    def speaker_num(self):
        return len(self.spklist)

    @property
    def sample_num(self):
        return len(self)

    def __getitem__(self, idx):
        if self.mode == 'utt':
            utt = self.uttlist[idx]
            spk = self.utt2spk[utt]
        elif self.mode == 'spk':
            spk = self.spklist[idx % self.speaker_num]
            utt = random.choice(self.spk2utt[spk])
        else:
            raise ValueError(f'invalid sample mode: {self.mode}')
        label = self.spk2idx[spk]
        feats = self.reader[utt]
        total_frames = feats.shape[0]
        if self.chunk_size == -1:
            pass
        else:
            if self.chunk_size >= self.chunk_size:
                start = random.randint(0, total_frames - self.chunk_size)
                feats = feats[start:start+self.chunk_size, :]
            else:
                feats = np.pad(feats, [0, self.chunk_size - feats.shape[0]], mode='wrap')
        
        sample = SCDS(
            key=spk,
            ground_truth=label,
            network_input=torch.tensor(feats, dtype=torch.float32),
            domain=self.name
        )
        return sample

@dataclass
class OfflineDataModuleConfig:
    name: str
    speaker_num: List[int]
    spk2utt: str
    utt2feat: str
    chunk_size: int
    sample_mode: str
    
    has_valid: bool = False
    valid_name: str = ''
    valid_spk_num: int = 0
    valid_spk2utt: str = ''
    valid_utt2feat: str = ''

class OfflineDataModule(LightningDataModule):
    def __init__(
        self,
        cfg: OfflineDataModuleConfig,
        dl_cfg: SpeakerDataLoaderConfig,
        train_pipeline = None,
        **kwargs,
    ):
        super().__init__()
        self.cfg = cfg
        self.dl_cfg = dl_cfg
        self.dataset: OfflineDataset = None
        self._speaker_num: int = None

    @property
    def num_speakers(self) -> int:
        return self._speaker_num

    def setup(self, *args, **kwargs):
        self.dataset = OfflineDataset(
            self.cfg.name,
            sum(self.cfg.speaker_num),
            self.cfg.spk2utt, 
            self.cfg.utt2feat, 
            self.cfg.chunk_size,
            self.cfg.sample_mode
        )
        assert sum(self.cfg.speaker_num) == self.dataset.speaker_num
        self._speaker_num = sum(self.cfg.speaker_num)

        self.valid_set = OfflineDataset(
            self.cfg.valid_name,
            self.cfg.valid_spk_num,
            self.cfg.valid_spk2utt,
            self.cfg.valid_utt2feat,
            -1,
        ) if self.cfg.has_valid else None
        if self.cfg.has_valid:
            assert self.dataset.speaker_num == self.valid_set.speaker_num
    
    def summary(self):
        print(f"### {'-'.join(self.cfg.name)} statistics ###")
        print(f"training samples: {self.dataset.sample_num}")
        print(f"training speakers: {self.dataset.speaker_num}")
        if self.cfg.has_valid:
            print(f"valid samples: {self.valid_set.sample_num}")
            print(f"valid speakers: {self.valid_set.speaker_num}")

    def train_dataloader(self):
        return DataLoader(
            self.dataset,
            batch_size=self.dl_cfg.batch_size,
            num_workers=self.dl_cfg.num_workers,
            collate_fn=SCDB.default_collate_fn,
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
                num_workers=self.dl_cfg.num_workers,
                collate_fn=SCDB.pad_right_collate_fn
            )
