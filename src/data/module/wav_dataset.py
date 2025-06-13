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
from src.data.training_batch import SpeakerClassificationDataBatch as SCDB
from src.data.training_batch import SpeakerClassificationDataSample as SCDS
from src.data.preprocess.base import Preprocessor
from src.utils import pad_wav


class Dataset:
    def __init__(
        self, 
        names: List[str], 
        spk2wavs: List[str],
        spknums: List[int], 
        wav_len: float = 3.0,
        sample_rate: int = 16000,
        pipeline: List[Preprocessor] = None,
        mode: str = 'utt'
    ):
        self.spklist = []
        self.spk2idx = {}
        self.spk2utt = {}
        self.idx2spk = {}
        self.datalist = []
        offset = 0
        print(f'sample mode {mode}')
        for name, spk2wav, spknum in zip(names, spk2wavs, spknums):
            lines, spklist, spk2idx, idx2spk = self.load_one_dataset(spk2wav, offset)
            assert len(spklist) == spknum, \
                f'speaker num from file {len(spklist)} != config specified {spknum}'
            print(f'{spk2wav}: {len(lines)} samples, {len(spklist)} speakers')
            self.spklist += spklist
            self.spk2idx.update(spk2idx)
            self.idx2spk.update(idx2spk)
            for line in lines:
                spk, wav = line.split()
                if spk not in self.spk2utt:
                    self.spk2utt[spk] = []
                self.spk2utt[spk].append([self.spk2idx[spk], name, wav])
                self.datalist.append([spk, self.spk2idx[spk], name, wav])

            offset += len(spklist)
            
        self.wav_len = wav_len
        self.sample_rate = sample_rate
        self.chunk_frames = int(self.wav_len * self.sample_rate)
        self.pipeline = pipeline
        self.mode = mode
    
    @staticmethod
    def load_one_dataset(spk2wav, offset):
        lines = [line.strip() for line in open(spk2wav)]
        spklist = sorted(list(set([line.split()[0] for line in lines])))
        spk2idx = {spk: offset+idx for idx, spk in enumerate(spklist)}
        idx2spk = {offset+idx: spk for idx, spk in enumerate(spklist)}
        return lines, spklist, spk2idx, idx2spk
    
    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        if self.mode == 'utt':
            spk, label, domain, wav = self.datalist[idx]
        elif self.mode == 'spk':
            spk = self.spklist[idx % self.speaker_num]
            label, domain, wav = random.choice(self.spk2utt[spk])
        else:
            raise ValueError(f'invalid sample mode: {self.mode}')
        
        wav_info = soundfile.info(wav)
        assert wav_info.samplerate == self.sample_rate
        
        if self.wav_len == -1:
            wav, sr = soundfile.read(wav)
        else:
            total_frames = int(wav_info.duration*self.sample_rate)
            if total_frames >= self.chunk_frames:
                start = random.randint(0, total_frames - self.chunk_frames)
                wav, sr = soundfile.read(wav, start=start, stop=start+self.chunk_frames)
            else:
                wav, sr = soundfile.read(wav)
                wav = np.pad(wav, [0, self.chunk_frames - wav.shape[0]], mode='wrap')
        
        sample = SCDS(
            key=spk,
            ground_truth=label,
            network_input=torch.tensor(wav, dtype=torch.float32).unsqueeze_(0),
            ori_input=torch.tensor(wav, dtype=torch.float32).unsqueeze_(0),
            domain=domain
        )
        # if self.pipeline:
        #     for proc in self.pipeline:
        #         sample = proc.process(sample)
        return sample

    @property
    def speaker_num(self):
        return len(self.spklist)

    @property
    def sample_num(self):
        return len(self)

class TestDataset:
    def __init__(
        self,
        name: str,
        datafolder: str,
        wavlist: str,
        sample_rate: int,
        wav_len: int
    ):
        self.name = name
        self.datafolder = Path(datafolder)
        assert self.datafolder.exists(), f'{self.datafolder} does not exists'
        self.wavlist = [line.strip() for line in open(wavlist)]
        self.sample_rate = sample_rate
        self.wav_len = int(wav_len * sample_rate)
    
    def __len__(self):
        return len(self.wavlist)
        
    @property
    def sample_num(self):
        return len(self)

    def __getitem__(self, idx):
        utt = self.wavlist[idx]
        data, sr = soundfile.read(self.datafolder / utt, start=0, stop=self.wav_len)
        assert sr == self.sample_rate
        data = pad_wav(data, self.wav_len)
        return SCDS(
            key = utt,
            ground_truth=0,
            network_input=torch.tensor(data, dtype=torch.float32).unsqueeze_(0),
            ori_input=torch.tensor(data, dtype=torch.float32).unsqueeze_(0),
            domain = self.name
        )

@dataclass
class WavDataModuleConfig:
    name: List[str]
    spk2wav: List[str]
    min_dur: float
    sample_rate: int
    speaker_num: Tuple[int]
    sample_mode: str
    collate_type: str

    has_valid: bool = False
    valid_name: Optional[str] = None
    valid_datafolder: Optional[str] = None
    valid_wavlist: Optional[int] = None
    valid_wav_len: int = 4

class WavDataModule(LightningDataModule):
    def __init__(
        self,
        cfg: WavDataModuleConfig,
        dl_cfg: SpeakerDataLoaderConfig,
        train_pipeline: List[Preprocessor] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.dl_cfg = dl_cfg
        self.train_pipeline = train_pipeline
        self.dataset: Dataset = None
        self._speaker_num: int = None
    
    @property
    def num_speakers(self) -> int:
        return self._speaker_num

    def setup(self, *args, **kwargs):
        self.dataset = Dataset(
            self.cfg.name,
            self.cfg.spk2wav, 
            self.cfg.speaker_num, 
            self.cfg.min_dur, 
            self.cfg.sample_rate,
            self.train_pipeline,
            self.cfg.sample_mode
        )
        assert sum(self.cfg.speaker_num) == self.dataset.speaker_num
        self._speaker_num = sum(self.cfg.speaker_num)
        self.valid_set = TestDataset(
            self.cfg.valid_name,
            self.cfg.valid_datafolder,
            self.cfg.valid_wavlist,
            self.cfg.sample_rate,
            self.cfg.valid_wav_len
        ) if self.cfg.has_valid else None
    
    def summary(self):
        print(f"### {'-'.join(self.cfg.name)} statistics ###")
        print(f"training samples: {self.dataset.sample_num}")
        print(f"training speakers: {self.dataset.speaker_num}")
        if self.cfg.has_valid:
            print(f"valid samples: {self.valid_set.sample_num}")

    def train_dataloader(self):
        collate_fn = SCDB.pad_right_collate_fn if self.cfg.collate_type == 'pad_right' \
            else SCDB.multiaug_collate_fn if self.cfg.collate_type == 'multiaug' \
            else None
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
                collate_fn=SCDB.pad_right_collate_fn
            )
        else:
            return None
