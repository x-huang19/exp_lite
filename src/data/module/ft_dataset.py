import random
from copy import deepcopy
from math import floor
from typing import List, Tuple
from dataclasses import dataclass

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


def priority_choices(x, num):
    if num <= len(x):
        return random.sample(x, k=num)
    else:
        return x*floor(num/len(x)) + random.sample(x, k=num%len(x))


class FtDataset:
    def __init__(
        self, 
        names: List[str], 
        spk2wavs: List[str],
        wav2cats: List[str],
        spknums: List[int],
        wav_len: float = 3.0,
        sample_rate: int = 16000,
        pipeline: List[Preprocessor] = None,
        mode: str = 'utt',
        same_spk_num: int = 2,
        total_steps: int = 1000
    ):
        self.spklist = []
        self.spk2idx = {}
        self.spk2utt = {}
        self.idx2spk = {}
        self.spk2cat2utt = {}
        self.datalist = []
        offset = 0
        print(f'sample mode {mode}')
        for name, spk2wav, spknum, wav2cat in zip(names, spk2wavs, spknums, wav2cats):
            lines, spklist, spk2idx, idx2spk, wav2cat = self.load_one_dataset(spk2wav, offset, wav2cat)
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
                
                cat = wav2cat[wav]
                if spk not in self.spk2cat2utt:
                    self.spk2cat2utt[spk] = {}
                if cat not in self.spk2cat2utt[spk]:
                    self.spk2cat2utt[spk][cat] = []
                self.spk2cat2utt[spk][cat].append([self.spk2idx[spk], name, wav])
            offset += len(spklist)
            
        self.wav_len = wav_len
        self.sample_rate = sample_rate
        self.chunk_frames = int(self.wav_len * self.sample_rate)
        self.pipeline = pipeline
        self.mode = mode
        self.same_spk_num = same_spk_num
        self.total_steps = total_steps * torch.cuda.device_count()
        self.make_load_list()
    
    @staticmethod
    def load_one_dataset(spk2wav, offset, wav2cat):
        lines = [line.strip() for line in open(spk2wav)]
        spklist = sorted(list(set([line.split()[0] for line in lines])))
        spk2idx = {spk: offset+idx for idx, spk in enumerate(spklist)}
        idx2spk = {offset+idx: spk for idx, spk in enumerate(spklist)}
        t = [line.strip().split() for line in open(wav2cat)]
        wav2cat = {wav: cat for wav, cat in t}
        return lines, spklist, spk2idx, idx2spk, wav2cat
    
    def make_load_list(self):
        print(f'make load list, mode {self.mode}')
        self.load_list = []
        while len(self.load_list) < self.total_steps:
            t_load_list = []
            if self.mode == 'utt':
                t_load_list = deepcopy(self.datalist)
                random.shuffle(t_load_list)
            elif self.mode == 'spk':
                spklist = deepcopy(self.spklist)
                spk2utt = deepcopy(self.spk2utt)
                while len(spklist):
                    spk = random.choice(spklist)
                    utt_num = len(spk2utt[spk])
                    utt_id = random.choice(range(utt_num))
                    label, domain, wav = spk2utt[spk].pop(utt_id)
                    t_load_list.append([spk, label, domain, wav])
                    if len(spk2utt[spk]) == 0:
                        spklist.pop(spklist.index(spk))
                assert len(t_load_list) == len(self.datalist)
            elif self.mode == 'spkcat':
                spklist = deepcopy(self.spklist)
                spk2cat2utt = deepcopy(self.spk2cat2utt)
                while len(spklist):
                    spk = random.choice(spklist)
                    cat_list = priority_choices(list(spk2cat2utt[spk]), self.same_spk_num)
                    for cat in cat_list:
                        if cat in spk2cat2utt[spk]:
                            uttlist = spk2cat2utt[spk][cat]
                            utt_num = len(uttlist)
                            utt_id = random.choice(range(utt_num))
                            label, domain, wav = uttlist.pop(utt_id)
                            t_load_list.append([spk, label, domain, wav])
                            if len(uttlist) == 0:
                                spk2cat2utt[spk].pop(cat)
                            if len(spk2cat2utt[spk]) == 0:
                                spklist.pop(spklist.index(spk))
                assert len(t_load_list) == len(self.datalist), f'{len(t_load_list)}, {len(self.datalist)}'
            elif self.mode == 'spkcat2':
                spklist = deepcopy(self.spklist)
                spk2cat2utt = deepcopy(self.spk2cat2utt)
                while len(t_load_list) < self.total_steps:
                    spk = random.choice(spklist)
                    cat_list = priority_choices(list(spk2cat2utt[spk]), self.same_spk_num)
                    for cat in cat_list:
                        if cat in spk2cat2utt[spk]:
                            uttlist = spk2cat2utt[spk][cat]
                            label, domain, wav = random.choice(uttlist)
                            t_load_list.append([spk, label, domain, wav])
            else:
                raise ValueError(f'invalid sample mode {self.mode}')
            self.load_list += t_load_list

    def __len__(self):
        return self.total_steps

    def __getitem__(self, idx):
        # if idx == 0:
        #     self.make_load_list()
        spk, label, domain, wav = self.load_list[idx]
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
        
        sample = SpeakerClassificationDataSample(
            key=spk,
            ground_truth=label,
            network_input=torch.tensor(wav, dtype=torch.float32).unsqueeze_(0),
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
class FtDataModuleConfig:
    name: List[str]
    spk2wav: List[str]
    wav2cat: List[str]
    min_dur: float = 3
    sample_rate: int = 16000
    speaker_num: Tuple[int] = (5994, )
    sample_mode: str = 'utt'
    same_spk_num: int = 3
    total_steps: int = 40000

class FtDataModule(LightningDataModule):
    def __init__(
        self,
        cfg: FtDataModuleConfig,
        dl_cfg: SpeakerDataLoaderConfig,
        train_pipeline: List[Preprocessor] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.dl_cfg = dl_cfg
        self.train_pipeline = train_pipeline
        self.dataset: FtDataset = None
        self._speaker_num: int = None
    
    @property
    def num_speakers(self) -> int:
        return self._speaker_num

    def setup(self, *args, **kwargs):
        self.dataset = FtDataset(
            self.cfg.name,
            self.cfg.spk2wav, 
            self.cfg.wav2cat,
            self.cfg.speaker_num, 
            self.cfg.min_dur, 
            self.cfg.sample_rate,
            self.train_pipeline,
            self.cfg.sample_mode,
            self.cfg.same_spk_num,
            self.cfg.total_steps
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
            collate_fn=SpeakerClassificationDataBatch.pad_right_collate_fn,
            pin_memory=True,
            # shuffle=True,
            drop_last=True
        )
