import random
from re import A
from typing import List
from functools import reduce
from dataclasses import dataclass

import numpy as np
import torch
import pandas
import torchaudio
import torch.nn.functional as F
from src.utils import print
from src.data.common import SpeakerDataLoaderConfig
from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule
from src.data.training_batch import SpeakerClassificationDataBatch as SCDB
from src.data.training_batch import SpeakerClassificationDataSample as SCDS
from torchaudio.backend.common import AudioMetaData
from src.data.preprocess.augment import AddReverb


class Dataset:
    def __init__(
        self,
        name: str, spk2wav: str, spk_num: int, wav2age: str, 
        wav_len: float, mode: str, batch_size: int,
        noise_csv: str, noise_prob: float, noise_snr: List[int],
        music_csv: str, music_prob: float, music_snr: List[int],
        speech_csv: str, speech_prob: float, speech_snr: List[int],
        rirs_csv: str, rirs_prob: float, sample_rate: int = 16000
    ):
        self.name = name
        self.speaker_num = spk_num
        lines = [line.strip().split() for line in open(spk2wav)]
        spk2wav = {}
        for spk, wav in lines:
            if spk not in spk2wav:
                spk2wav[spk] = []
            spk2wav[spk].append(wav)
        self.spklist = sorted(list(spk2wav))
        assert self.speaker_num == len(self.spklist), f'self.spk_num{self.speaker_num} != len(self.spklist){len(self.spklist)}'
        self.spk2idx = {spk: idx for idx, spk in enumerate(self.spklist)}
        self.wav_num = 0
        for wavs in spk2wav.values():
            self.wav_num += len(wavs)
        wav2age = {
            wav: float(age) for wav, age in 
            [line.strip().split() for line in open(wav2age)]
        }
        assert self.wav_num == len(wav2age)
        self.spk2age2wav = {}
        for spk, wavs in spk2wav.items():
            if spk not in self.spk2age2wav:
                self.spk2age2wav[spk] = {}
            for wav in wavs:
                age = wav2age[wav]
                if int(age) not in self.spk2age2wav[spk]:
                    self.spk2age2wav[spk][age] = []
                self.spk2age2wav[spk][age].append(wav)

        self.wav_len = wav_len
        self.sample_rate = sample_rate
        self.frame_len = int(self.wav_len * self.sample_rate)
        self.mode = mode
        self.batch_size = batch_size
        self.batch_num = self.wav_num // self.batch_size
        self.sample_num = self.batch_size // 2
        
        self.noise_csv = pandas.read_csv(noise_csv)
        self.noise_csv['frame'] = (self.noise_csv['duration']*self.sample_rate).astype(int)
        self.noise_prob = noise_prob
        self.noise_snr = noise_snr
        self.music_csv = pandas.read_csv(music_csv)
        self.music_csv['frame'] = (self.music_csv['duration']*self.sample_rate).astype(int)
        self.music_prob = music_prob
        self.music_snr = music_snr
        self.speech_csv = pandas.read_csv(speech_csv)
        self.speech_csv['frame'] = (self.speech_csv['duration']*self.sample_rate).astype(int)
        self.speech_prob = speech_prob
        self.speech_snr = speech_snr
        self.rirs_aug = AddReverb(rirs_csv)
        self.rirs_prob = rirs_prob
    
    def __len__(self):
        return self.batch_num
    
    def __getitem__(self, idx):
        spks = random.sample(self.spklist, self.sample_num)
        samples = []
        for spk in spks:
            label = self.spk2idx[spk]
            age1, age2 = random.sample(self.spk2age2wav[spk].keys(), 2)
            wav1 = random.choice(self.spk2age2wav[spk][age1])
            wav2 = random.choice(self.spk2age2wav[spk][age2])            
            samples += [[spk, label, wav1], [spk, label, wav2]]
        batch = []
        for i in range(self.sample_num):
            batch += self.serial_aug(samples[2*i], samples[(2*i+3)%self.sample_num])
        return SCDB.default_collate_fn(batch)

    def load_wav(self, wav):
        wav_info: AudioMetaData = torchaudio.info(wav)
        assert wav_info.sample_rate == self.sample_rate
        if wav_info.num_frames >= self.frame_len:
            offset = random.randint(0, wav_info.num_frames - self.frame_len)
            wav, _ = torchaudio.load(wav, offset, self.frame_len)
        else:
            wav, _ = torchaudio.load(wav)
            wav = torch.tensor(np.pad(
                wav, ((0, 0), (0, self.frame_len - wav_info.num_frames)),
                'wrap'
            ))
        return wav

    def serial_aug(self, sample1, sample2):
        spk1, label1, wav1 = sample1
        spk2, label2, wav2 = sample2
        wav1 = self.load_wav(wav1)
        wav2 = self.load_wav(wav2)
        
        for prob, csv, (snr_l, snr_h) in zip(
            [self.noise_prob, self.music_prob, self.speech_prob],
            [self.noise_csv, self.music_csv, self.speech_csv],
            [self.noise_snr, self.music_snr, self.speech_snr]
        ):
            if random.random() < prob:
                noise = csv.sample()
                noise_wav = noise['wav'].item()
                noise_frame = noise['frame'].item()
                if noise_frame < self.frame_len:
                    noise_wav, _ = torchaudio.load(noise_wav)
                    noise_wav = torch.tensor(np.pad(
                        noise_wav, ((0,0), (0, self.frame_len-noise_frame)), 'wrap'))
                else:
                    offset = random.randint(0, noise_frame - self.frame_len)
                    noise_wav, _ = torchaudio.load(noise_wav, offset, self.frame_len)
                noise_wav = noise_wav[:, :self.frame_len]
                snr = random.uniform(snr_l, snr_h)
                wav1 = self.add_noise(wav1, noise_wav, snr)
                wav2 = self.add_noise(wav2, noise_wav, snr)
        if random.random() < self.rirs_prob:
            wav1 = self.rirs_aug(wav1, torch.ones(1))
            wav2 = self.rirs_aug(wav2, torch.ones(1))
        sample1 = SCDS(spk1, label1, wav1, self.name)
        sample2 = SCDS(spk2, label2, wav2, self.name)
        return sample1, sample2

    def add_noise(self, wav, noise, snr_db):
        snr = 10 ** (snr_db / 20)
        wav_rms = wav.norm(p=2)
        noise_rms = noise.norm(p=2)
        scale = snr * noise_rms / wav_rms
        return (scale*wav  + noise) / 2

@dataclass
class Vox22DataModuleConfig:
    name: str
    spk2wav: str
    speaker_num: List[int]
    wav2age: str
    wav_len: float
    mode: str
    noise_csv: str
    noise_prob: float
    noise_snr: List[int]
    music_csv: str
    music_prob: float
    music_snr: List[int]
    speech_csv: str
    speech_prob: float
    speech_snr: List[int]
    rirs_csv: str
    rirs_prob: float
    sample_rate: int = 16000

class Vox22DataModule(LightningDataModule):
    def __init__(
        self,
        cfg: Vox22DataModuleConfig,
        dl_cfg: SpeakerDataLoaderConfig,
        train_pipeline = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.dl_cfg = dl_cfg
        self.dataset: Dataset = None
        self._speaker_num: int = None
    
    @property
    def num_speakers(self) -> int:
        return self._speaker_num

    def setup(self, **kwargs) -> None:
        self.dataset = Dataset(
            name=self.cfg.name,
            spk2wav=self.cfg.spk2wav,
            spk_num=sum(self.cfg.speaker_num),
            wav2age=self.cfg.wav2age,
            wav_len=self.cfg.wav_len,
            mode=self.cfg.mode,
            batch_size=self.dl_cfg.batch_size,
            noise_csv=self.cfg.noise_csv,
            noise_prob=self.cfg.noise_prob,
            noise_snr=self.cfg.noise_snr,
            music_csv=self.cfg.music_csv,
            music_prob=self.cfg.music_prob,
            music_snr=self.cfg.music_snr,
            speech_csv=self.cfg.speech_csv,
            speech_prob=self.cfg.speech_prob,
            speech_snr=self.cfg.speech_snr,
            rirs_csv=self.cfg.rirs_csv,
            rirs_prob=self.cfg.rirs_prob,
            sample_rate=self.cfg.sample_rate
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
            batch_size=1,
            num_workers=self.dl_cfg.num_workers,
            collate_fn=lambda x: x[0],
            pin_memory=True,
            shuffle=True
        )
