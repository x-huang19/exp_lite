import random
from typing import List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import soundfile
from src.utils import print
from src.data.common import SpeakerDataLoaderConfig
from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule
from src.data.training_batch import (SpeakerClassificationDataBatch,
                                     SpeakerClassificationDataSample)
from src.data.preprocess.base import Preprocessor
from src.utils import pad_wav


class MultiCropDataset:
    def __init__(
        self, 
        names: List[str],
        spk2wavs: List[str],
        spknums: List[int],
        wav_len_global: float = 3.0,
        wav_len_local: float = 1.5,
        global_crops: int = 2,
        local_crops: int = 8,
        sample_rate: int = 16000,
        pipeline: List[Preprocessor] = None
    ):
        self.spklist = []
        self.spk2idx = {}
        self.idx2spk = {}
        self.datalist = []
        offset = 0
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
                self.datalist.append([spk, self.spk2idx[spk], name, wav])
            
            offset += len(spklist)
            
        self.wav_len_global = wav_len_global
        self.global_crops = global_crops
        self.wav_len_local = wav_len_local
        self.local_crops = local_crops
        self.sample_rate = sample_rate
        self.chunk_frames_global = int(self.wav_len_global * self.sample_rate)
        self.chunk_frames_local = int(self.wav_len_local * self.sample_rate)
        self.pipeline = pipeline
        assert self.pipeline is not None, 'dino cannot work without augmentation'
    
    def load_one_dataset(self, spk2wav, offset):
        lines = [line.strip() for line in open(spk2wav)]
        spklist = sorted(list(set([line.split()[0] for line in lines])))
        if 'unlabel' in spklist:
            spklist.pop(spklist.index('unlabel'))
        spk2idx = {spk: offset+idx for idx, spk in enumerate(spklist)}
        idx2spk = {offset+idx: spk for idx, spk in enumerate(spklist)}
        spk2idx['unlabel'] = -1
        idx2spk['-1'] = 'unlabel'
        return lines, spklist, spk2idx, idx2spk

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        spk, label, domain, wav = self.datalist[idx]
        wav_info = soundfile.info(wav)
        assert wav_info.samplerate == self.sample_rate
        total_frames = int(wav_info.duration*self.sample_rate)
        #assert total_frames > self.wav_len_global*self.sample_rate, f'dino requires wav duration longer than {self.wav_len_global}'
        
        wav, sr = soundfile.read(wav)
        if total_frames < self.chunk_frames_global:
            wav = np.pad(wav, [0, self.chunk_frames_global-total_frames+100], mode='wrap')
        global_crops = [self.get_global_crop(wav, spk, label, domain) for _ in range(self.global_crops)]
        local_crops = [self.get_local_crop(wav, spk, label, domain) for _ in range(self.local_crops)]
        return global_crops + local_crops
        
    def get_global_crop(self, wav: np.ndarray, spk, label, domain):
        start = random.randint(0, wav.shape[-1] - self.chunk_frames_global)
        wav = wav[start:start+self.chunk_frames_global]
        sample = SpeakerClassificationDataSample(
            key=spk,
            ground_truth=label,
            network_input=torch.tensor(wav, dtype=torch.float32).unsqueeze_(0),
            ori_input=torch.tensor(wav, dtype=torch.float32).unsqueeze_(0),
            domain=domain
        )
        if self.pipeline:
            for proc in self.pipeline:
                sample = proc.process(sample)
        return sample
    
    def get_local_crop(self, wav: np.ndarray, spk, label, domain):
        start = random.randint(0, wav.shape[-1] - self.chunk_frames_local)
        wav = wav[start:start+self.chunk_frames_local]
        sample = SpeakerClassificationDataSample(
            key=spk,
            ground_truth=label,
            network_input=torch.tensor(wav, dtype=torch.float32).unsqueeze_(0),
            ori_input=torch.tensor(wav, dtype=torch.float32).unsqueeze_(0),
            domain=domain
        )
        if self.pipeline:
            for proc in self.pipeline:
                sample = proc.process(sample)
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
        return SpeakerClassificationDataSample(
            key = utt,
            ground_truth=0,
            network_input=torch.tensor(data, dtype=torch.float32).unsqueeze_(0),
            ori_input=torch.tensor(data, dtype=torch.float32).unsqueeze_(0),
            domain = self.name
        )

@dataclass
class MultiCropWavDataModuleConfig:
    name: List[str]
    spk2wav: List[str]
    wav_len_global: float = 3.0 
    wav_len_local: float = 1.5
    global_crops: int = 2
    local_crops: int = 8
    sample_rate: int = 16000
    speaker_num: Tuple[int] = (5994, )

    has_valid: bool = False
    valid_name: Optional[str] = None
    valid_datafolder: Optional[str] = None
    valid_wavlist: Optional[int] = None
    valid_wav_len: int = 4

class MultiCropWavDataModule(LightningDataModule):
    def __init__(
        self,
        cfg: MultiCropWavDataModuleConfig,
        dl_cfg: SpeakerDataLoaderConfig,
        train_pipeline: List[Preprocessor] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.dl_cfg = dl_cfg
        self.train_pipeline = train_pipeline
        self.dataset: MultiCropDataset = None
        self._speaker_num: int = None
    
    @property
    def num_speakers(self) -> int:
        return self._speaker_num

    def setup(self, *args, **kwargs):
        self.dataset = MultiCropDataset(
            self.cfg.name,
            self.cfg.spk2wav,
            self.cfg.speaker_num,
            self.cfg.wav_len_global,
            self.cfg.wav_len_local,
            self.cfg.global_crops,
            self.cfg.local_crops,
            self.cfg.sample_rate,
            self.train_pipeline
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
        collate_fn = get_collate_fn(self.cfg.global_crops)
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
                collate_fn=SpeakerClassificationDataBatch.pad_right_collate_fn
            )
        else:
            return None

def multi_crop_collate_fn(
    samples: List[List[SpeakerClassificationDataSample]],
    global_num: int = 2
) -> List[SpeakerClassificationDataBatch]:
    assert all(len(sample) == len(samples[0]) for sample in samples)
    # combine global samples
    global_list = []
    for i in range(global_num):
        global_list += [x[i] for x in samples]
    global_crops = SpeakerClassificationDataBatch.pad_right_collate_fn(global_list)
    # combine local crops
    if global_num == len(samples[0]):
        # set to none for compatibility
        local_crops = SpeakerClassificationDataBatch(None, None, None, None, None, None, False)
    else:
        local_list = []
        for i in range(global_num, len(samples[0])):
            local_list += [x[i] for x in samples]
        local_crops = SpeakerClassificationDataBatch.pad_right_collate_fn(local_list)
    return [global_crops, local_crops]

def get_collate_fn(global_num):
    def collate_fn(samples):
        return multi_crop_collate_fn(samples, global_num)
    return collate_fn
