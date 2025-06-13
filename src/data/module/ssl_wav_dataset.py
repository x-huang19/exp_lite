import random
from typing import List, Tuple, Optional
from dataclasses import dataclass

import numpy as np
import torch
import soundfile
import torchaudio
from src.utils import print
from src.data.common import SpeakerDataLoaderConfig
from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule
from src.data.training_batch import (SpeakerClassificationDataBatch,
                                     SpeakerClassificationDataSample)
from src.data.preprocess.base import Preprocessor
from speechbrain.processing.speech_augmentation import SpeedPerturb


def pad(x: torch.Tensor, target_len: int):
        B, T = x.shape
        pad_len = target_len - T
        x = torch.cat([x, x[:, :pad_len]], dim=1)
        return x

def cut(x: torch.Tensor, target_len: int):
    return x[:, :target_len]

class SslDataset:
    def __init__(
        self, 
        names: List[str],
        spk2wavs: List[str],
        spknums: List[int],
        wav_len: float = 3.0,
        sample_rate: int = 16000,
        do_sp: bool = False,
        sp_replacement: Optional[dict] = None, 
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
            
        self.wav_len = wav_len
        self.sample_rate = sample_rate
        self.chunk_frames = int(self.wav_len * self.sample_rate)
        self.do_sp = do_sp
        if do_sp:
            if sp_replacement is None:
                self.sp_fast = SpeedPerturb(16000, speeds=[90])
                self.sp_slow = SpeedPerturb(16000, speeds=[110])
                self.sp_replacement = None
            else:
                self.sp_replacement = sp_replacement
        self.pipeline = pipeline
        assert self.pipeline is not None, 'dino cannot work without augmentation'
    
    def load_one_dataset(self, spk2wav, offset):
        lines = [line.strip() for line in open(spk2wav)]
        spklist = sorted(list(set([line.split()[0] for line in lines])))
        spk2idx = {spk: offset+idx for idx, spk in enumerate(spklist)}
        idx2spk = {offset+idx: spk for idx, spk in enumerate(spklist)}
        return lines, spklist, spk2idx, idx2spk

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        spk, label, domain, wav_path = self.datalist[idx]
        wav_info = soundfile.info(wav_path)
        assert wav_info.samplerate == self.sample_rate
        total_frames = int(wav_info.duration*self.sample_rate)
        assert total_frames > self.wav_len, f'dino requires wav duration longer than {self.wav_len}'
        
        wav, sr = torchaudio.load(wav_path)
        if self.do_sp:
            if self.sp_replacement is None:
                wav_fast = pad(self.sp_fast(wav), wav.shape[1])
                wav_slow = cut(self.sp_slow(wav), wav.shape[1])
                
            else:
                wav_fast, sr = torchaudio.load(
                    wav_path.replace(*self.sp_replacement['fast']))
                wav_slow, sr = torchaudio.load(
                    wav_path.replace(*self.sp_replacement['slow']))
            wavs = [wav, wav_fast, wav_slow]
        else:
            wavs = [wav]
        global_crops = []
        for wav in wavs:
            global_crops += [self.get_global_crop(wav, spk, label, domain) for _ in range(2)]
        return global_crops
        
    def get_global_crop(self, wav: np.ndarray, spk, label, domain):
        start = random.randint(0, wav.shape[-1] - self.chunk_frames)
        wav = wav[:, start:start+self.chunk_frames]
        sample = SpeakerClassificationDataSample(
            key=spk,
            ground_truth=label,
            network_input=wav,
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

@dataclass
class SslWavDataModuleConfig:
    name: List[str]
    spk2wav: List[str]
    wav_len: float = 3.0
    sample_rate: int = 16000
    speaker_num: Tuple[int] = (5994, )
    do_sp: bool = False
    sp_replacement: Optional[dict] = None

class SslWavDataModule(LightningDataModule):
    def __init__(
        self,
        cfg: SslWavDataModuleConfig,
        dl_cfg: SpeakerDataLoaderConfig,
        train_pipeline: List[Preprocessor] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.dl_cfg = dl_cfg
        self.train_pipeline = train_pipeline
        self.dataset: SslDataset = None
        self._speaker_num: int = None
    
    @property
    def num_speakers(self) -> int:
        return self._speaker_num

    def setup(self, *args, **kwargs):
        self.dataset = SslDataset(
            self.cfg.name,
            self.cfg.spk2wav,
            self.cfg.speaker_num,
            self.cfg.wav_len,
            self.cfg.sample_rate,
            self.cfg.do_sp,
            self.cfg.sp_replacement,
            self.train_pipeline
        )
        assert sum(self.cfg.speaker_num) == self.dataset.speaker_num
        self._speaker_num = sum(self.cfg.speaker_num)
    
    def summary(self):
        print(f"### {'-'.join(self.cfg.name)} statistics ###")
        print(f"training samples: {self.dataset.sample_num}")
        print(f"training speakers: {self.dataset.speaker_num}")

    def train_dataloader(self):
        return DataLoader(
            self.dataset,
            batch_size=self.dl_cfg.batch_size,
            num_workers=self.dl_cfg.num_workers,
            collate_fn=multi_crop_collate_fn,
            pin_memory=True,
            shuffle=True,
            drop_last=True
        )

def multi_crop_collate_fn(
    samples: List[List[SpeakerClassificationDataSample]]
) -> List[SpeakerClassificationDataBatch]:
    assert all(len(sample) == len(samples[0]) for sample in samples)
    # combine global samples
    global_list = []
    for i in range(len(samples[0])):
        global_list += [x[i] for x in samples]
    global_crops = SpeakerClassificationDataBatch.pad_right_collate_fn(global_list)
    return global_crops
