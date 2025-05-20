from typing import List, Tuple
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch
import soundfile
from src.utils import print


@dataclass
class EvalDataModuleConfig:
    name: str
    data_folder: str
    wavlist: str
    wav2dur: str
    max_batch_size: Tuple[int] = (128, 64, 32, 16, 8, 4, 2, 1)
    chunk_range: Tuple[float] = (1, 2, 4, 8, 16, 32, 64, 128)
    batch_size_scale: int = 1
    sample_rate: int = 16000
    speaker_num: int = 100
    gpu_num: int = 1
    gpu_id: int = 0
    mode: str = 'full' # full or 4sx10

class EvalDataModule:
    def __init__(
        self,
        cfg: EvalDataModuleConfig
    ):
        self.cfg = cfg
        self.name = cfg.name
        self.data_folder = Path(cfg.data_folder)
        self.max_batch_size = (
            np.array(cfg.max_batch_size)*cfg.batch_size_scale
        ).tolist()
        self.chunk_range = cfg.chunk_range
        self.sample_rate = cfg.sample_rate
        self.wavlist = tuple(line.strip() for line in open(cfg.wavlist))
        self.wav2dur = tuple([
            [wav, float(dur)] for wav, dur in 
            [line.strip().split() for line in open(cfg.wav2dur)]
        ])
        self.wavlist = self.wavlist[cfg.gpu_id::cfg.gpu_num]
        self.wav2dur = self.wav2dur[cfg.gpu_id::cfg.gpu_num]
        assert set(self.wavlist) == set([i[0] for i in self.wav2dur]), \
            f'wavs in {cfg.wavlist} not equal to wavs in {cfg.wav2dur}'
        self.wav2dur = tuple(sorted(self.wav2dur, key=lambda x: x[1]))
        
        self.batches = self.make_batch()
        self.check_batches()
        print(f'{len(self)} batches in {cfg.data_folder}')
    
    def make_batch(self):
        batches = []
        wav2dur = list(self.wav2dur)
        for batch_size, chunk_range in zip(self.max_batch_size, self.chunk_range):
            cur_batch = []
            while len(wav2dur) > 0:
                wav, dur = wav2dur[0]
                if dur < chunk_range:
                    if len(cur_batch) < batch_size:
                        cur_batch.append(wav)
                        wav2dur.pop(0)
                    else:
                        batches.append([chunk_range, cur_batch])
                        cur_batch = []
                else:
                    if len(cur_batch) > 0:
                        batches.append([chunk_range, cur_batch])
                    break
        cur_batch = []
        while len(wav2dur) > 0:
            wav, dur = wav2dur[0]
            assert dur >= chunk_range
            if len(cur_batch) < batch_size:
                cur_batch.append(wav)
                wav2dur.pop(0)
            else:
                batches.append([chunk_range, cur_batch])
                cur_batch = []
        if len(cur_batch) > 0:
            batches.append([chunk_range, cur_batch])
        return batches

    def check_batches(self):
        wavs = []
        for _, b in self.batches:
            wavs += b
        assert len(wavs) == len(self.wavlist), f'{len(wavs)} != {len(self.wavlist)}'
        assert set(wavs) == set(self.wavlist), f'{set(self.wavlist).difference(set(wavs))}'

    def __len__(self):
        return len(self.batches)
    
    def __str__(self):
        return self.name
        
    def __getitem__(self, i):
        dur, batch = self.batches[i]
        chunk_frames = int(dur * self.sample_rate)
        wavs = []
        fwavs = []
        for fwav in batch:
            wav, sr = soundfile.read(self.data_folder/fwav)
            assert sr == self.sample_rate
            pad_len = chunk_frames - wav.shape[0]
            if pad_len >= 0:
                wav = np.pad(wav, [0, pad_len], mode='wrap')
            else:
                wav = wav[:chunk_frames]
            wavs.append(wav)
            fwavs.append(fwav)
        # return torch.FloatTensor(np.stack(wavs)).unsqueeze_(1), fwavs
        return torch.tensor(np.stack(wavs), dtype=torch.float32).unsqueeze_(1), fwavs
    
