import copy
import random
import math
from typing import List, Tuple, Optional
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import torch
import soundfile
import torchaudio.functional as F_ta
from src.utils import print
from src.data.common import SpeakerDataLoaderConfig
from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule
from src.data.training_batch import SpecLineDataBatch as SLDB
from src.data.training_batch import SpecLineDataSample as SLDS
from src.data.preprocess.base import Preprocessor
from src.utils import pad_wav
from src.data.preprocess.spec_augment import generate_noise_only_spec, generate_spec
import scipy.io
import scipy

class Dataset:
    def __init__(
        self, 
        names: List[str], 
        ground_truths: List[str], # 每个dB一个数据集txt文件
        pipeline: List[Preprocessor] = None
    ):
        self.datalist = []
        self.pipeline = pipeline
        for name, ground_truth in zip(names, ground_truths): # TODO 体现不同dB量级下的数据
            lines = self.load_one_dataset(ground_truth)
            print(f'{ground_truth}: {len(lines)} samples')
            for line in lines:
                data = line.split() 
                wav, label = data[0], data[1]
                self.datalist.append([wav, label])

    @staticmethod
    def load_one_dataset(spk2wav):
        lines = [line.strip() for line in open(spk2wav)]
        return lines
    
    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):

        spec_path, label_path = self.datalist[idx]
        
        # 加载wav和label的npy文件
        spec = np.load(spec_path) # [150, 300]
        label = np.load(label_path) # [150, 300]
        spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze_(0) 
        label_tensor = torch.tensor(label, dtype=torch.float32).unsqueeze_(0)
        
        # p = self.pipeline[0]
        # spec_tensor, label_tensor = p.process_spec_flip_only(spec_tensor, label_tensor)
        
        sample = SLDS(
            key=f'{Path(spec_path).stem}_{idx}',  # 使用文件名+索引作为唯一标识
            ground_truth=label_tensor,  # 使用label作为ground_truth
            network_input=spec_tensor,    # 使用wav作为network_input
        )

        return sample

    @property
    def sample_num(self):
        return len(self)    

class DatasetOnline:
    """
    simulate dataset
    input: 3d spectrum each channel for each line spec, noise
    """
    def __init__(
        self, 
        names: List[str], 
        ground_truths: List[str],
        pipeline: List[Preprocessor] = None
    ):
        self.pipeline = pipeline
        self.datalist = []
        for name, ground_truth in zip(names, ground_truths):
            lines = self.load_one_dataset(ground_truth)
            print(f'{ground_truth}: {len(lines)} samples')
            for line in lines:      
                data = line.split()
                spec, noise = data[0], data[1]
                self.datalist.append([spec, noise])

    @staticmethod
    def load_one_dataset(spk2wav):
        lines = [line.strip() for line in open(spk2wav)]
        return lines
    
    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):

        spec_path, noise_path = self.datalist[idx]
        
        # 加载wav和label的npy文件
        spec = np.load(spec_path) # [N, 150, 300]
        noise = np.load(noise_path) # [1, 150, 300]
        spec_tensor = torch.tensor(spec, dtype=torch.float32)
        noise_tensor = torch.tensor(noise, dtype=torch.float32)
        # 经过pipeline处理后得到扰动后的2维spec和label
        p = self.pipeline[0]
        origin_spec_tensor, label_tensor = p.process_spec(spec_tensor)
        
        network_input = origin_spec_tensor + noise_tensor.squeeze(0) 

        sample = SLDS(
            key=f'{Path(spec_path).stem}_{idx}',  # 使用文件名+索引作为唯一标识
            ground_truth=label_tensor.squeeze(0),  # 使用label作为ground_truth
            network_input=network_input.unsqueeze_(0),    # 使用wav作为network_input
        )

        return sample

    @property
    def sample_num(self):
        return len(self)

class DatasetOnlineGenerate:
    '''
    在线生成仿真数据
    '''
    def __init__(self, cfg, pipeline) -> None:
        self.cfg = cfg
        self.pipeline = pipeline
        print(f'len_each_epoch: {cfg.len_each_epoch}\nnoise_type: {cfg.noise_type}\ncfg.len_each_epoch: {cfg.len_each_epoch}\n')
        self.datalist = [i for i in range(cfg.len_each_epoch)] # 用于传递给dotaloader

        if self.cfg.jtc_noise_matpath and self.cfg.noise_type == 'jtc_noise':
            info = scipy.io.loadmat(cfg.jtc_noise_matpath)
            self.jtc_noise = info['noise_spec']            
        else:
            self.jtc_noise = None

        self.noise_type_list = ['white', 'jtc_noise']

    def __len__(self):
        return len(self.datalist)                       

    def __getitem__(self, idx):

        # seed everything 限制随机数种子
        if self.cfg.random_snr == True:
            snr = int(torch.randint(self.cfg.snr_range[0], self.cfg.snr_range[1], (1,)).item())
        else:
            snr = self.cfg.snr

        if self.cfg.mix_noise:
            choose_noise_type = random.choice(self.noise_type_list)
        else:
            choose_noise_type = self.cfg.noise_type

        is_noise_only = self.cfg.allow_noise_only and random.random() < self.cfg.h0_ratio
        if is_noise_only:
            spec, label = generate_noise_only_spec(
                n_freq=self.cfg.n_freq,
                n_frames=self.cfg.n_frames,
                res=self.cfg.res,
                noise_type=choose_noise_type,
                jtc_noise=self.jtc_noise,
            )
        else:
            spec, label = generate_spec(
                    snr, 
                    self.cfg.num_lines_type, 
                    self.cfg.intermittency, 
                    self.cfg.freq_shift,
                    self.cfg.group,
                    self.cfg.strong_weak,
                    self.cfg.block_size,        
                    self.cfg.intermittency_on_prob,
                    self.cfg.intermittency_on_variation,
                    self.cfg.intermittency_offscale,
                    self.cfg.jitter_prob,
                    self.cfg.jitter_range,
                    self.cfg.n_freq,
                    self.cfg.n_frames,
                    self.cfg.res,
                    choose_noise_type,
                    self.jtc_noise
            )

        spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze_(0)
        label_tensor = torch.tensor(label, dtype=torch.float32).unsqueeze_(0)
        p = self.pipeline[0]
        if self.cfg.time_masking:
            spec_tensor = p.process_spec_TimeMasking_only(spec_tensor)

        sample = SLDS(
            key=f'random_generate_{idx}',  # 使用文件名+索引作为唯一标识
            ground_truth=label_tensor,  # 使用label作为ground_truth
            network_input=spec_tensor,    # 使用wav作为network_input
        )

        return sample
    
    @property
    def sample_num(self):
        return len(self)

class DatasetOnlineGenerateRandomLength:
    '''
    在线生成仿真数据, 并且实现每个batch的帧长和断续blocksize参数不一致, 实现变长序列的训练
    '''
    def __init__(self, cfg) -> None:
        print(cfg.len_each_epoch)
        self.datalist = [i for i in range(cfg.len_each_epoch)] # 用于传递给dotaloader

    def __len__(self):
        return len(self.datalist)                       

    def __getitem__(self, idx):
        return idx
    
    @property
    def sample_num(self):
        return len(self)

class TestDataset:
    def __init__(
        self, 
        names: List[str], 
        ground_truths: List[str] # 每个dB一个数据集txt文件
    ):
        self.datalist = []
        for name, ground_truth in zip(names, ground_truths): # TODO 体现不同dB量级下的数据
            lines = self.load_one_dataset(ground_truth)
            print(f'{ground_truth}: {len(lines)} samples')
            for line in lines:
                data = line.split() 
                wav, label = data[0], data[1]
                self.datalist.append([name, wav, label])

    @staticmethod
    def load_one_dataset(spk2wav):
        lines = [line.strip() for line in open(spk2wav)]
        return lines
    
    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):

        name, spec_path, label_path = self.datalist[idx]
        
        # 加载wav和label的npy文件
        spec = np.load(spec_path) # [150, 300]
        label = np.load(label_path) # [150, 300]
        spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze_(0)
        label_tensor = torch.tensor(label, dtype=torch.float32).unsqueeze_(0)
        
        sample = SLDS(
            key=f'{name}_{Path(spec_path).stem}_{idx}',  # preserve validation source/SNR metadata
            ground_truth=label_tensor,  # 使用label作为ground_truth
            network_input=spec_tensor,    # 使用wav作为network_input
        )

        return sample

    @property
    def sample_num(self):
        return len(self)

@dataclass
class SimulateConfig:
    len_each_epoch: int = 2000
    snr: int = -10, 
    snr_range: list = [-18,-26],
    random_snr: bool = False,
    num_lines_type: str = 'S', 
    intermittency: bool = True, 
    freq_shift: bool = True, 
    group: bool = True, 
    time_masking: bool = True, 
    strong_weak: bool = False
    block_size: list = [2, 5],   
    intermittency_on_prob: float = 0.7,
    intermittency_on_variation: list = [0.7, 1.3],
    intermittency_offscale: float = 0.2,
    jitter_prob: float = 0.05,
    jitter_range: int = 2,
    n_freq: int = 256,
    n_frames: int = 150,
    res :int = 1
    noise_type: str = 'white',
    jtc_noise_matpath: str = './test.mat',
    mix_noise: bool = False,
    frame_num: int = 64 ## train frame
    allow_noise_only: bool = False
    h0_ratio: float = 0.5
    robust_validation: bool = False
    robust_val_samples: int = 600
    robust_snr_range: list = field(default_factory=lambda: [-28, -18])
    robust_val_seed: int = 1729

class RandomLengthCollate:
    '''
    支持随机帧长和相适应参数的仿真数据在线生成
    '''
    def __init__(self, Config, pipeline):
        
        self.cfg = Config
        self.pipeline = pipeline

    def __call__(self, batch_indices: list):

        batch_size = len(batch_indices)
        if self.cfg.random_snr == True:
            snr = int(torch.randint(self.cfg.snr_range[0], self.cfg.snr_range[1], (1,)).item())
        else:
            snr = self.cfg.snr
        length2blocksize = {
            64:[6, 12],
            96:[6, 18],
            128:[6, 24],
            160:[6, 24],
            192:[6, 32],
            224:[6, 48],
            256:[6, 48],
        }
        length = random.choice(list(length2blocksize.keys()))
        block_size = length2blocksize[length]

        spec_list = []
        label_list = []
        keys = []
        for idx in batch_indices:
            is_noise_only = self.cfg.allow_noise_only and random.random() < self.cfg.h0_ratio
            if is_noise_only:
                spec, label = generate_noise_only_spec(
                    n_freq=self.cfg.n_freq,
                    n_frames=length,
                    res=self.cfg.res,
                    noise_type=self.cfg.noise_type,
                )
            else:
                spec, label = generate_spec(
                        snr, 
                        self.cfg.num_lines_type, 
                        self.cfg.intermittency, 
                        self.cfg.freq_shift,
                        self.cfg.group,
                        self.cfg.strong_weak,
                        block_size,        
                        self.cfg.intermittency_on_prob,
                        self.cfg.intermittency_on_variation,
                        self.cfg.intermittency_offscale,
                        self.cfg.jitter_prob,
                        self.cfg.jitter_range,
                        self.cfg.n_freq,
                        length
                )
            spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze_(0)
            label_tensor = torch.tensor(label, dtype=torch.float32).unsqueeze_(0)
            p = self.pipeline[0]
            if self.cfg.time_masking:
                spec_tensor = p.process_spec_TimeMasking_only(spec_tensor)

            spec_list.append(spec_tensor)
            label_list.append(label_tensor)
            keys.append(f'random_generate_{idx}_frame_{length}')

        network_input = torch.stack(spec_list, dim=0)
        ground_truth = torch.stack(label_list, dim=0)

        return SLDB(
            batch_size=batch_size,
            keys=keys,
            network_input=network_input,
            ground_truth=ground_truth
        )

@dataclass
class WavDataModuleConfig(
    SimulateConfig
):
    name: List[str] = field(default_factory=list)
    ground_truths: List[str] = field(default_factory=list)
    name_val: List[str] = field(default_factory=list)
    ground_truths_val: List[str] = field(default_factory=list)
    has_valid: bool = False
    sample_rate: int = 16000
    Online: bool = False
    Generate: bool = False
    RandomLenth: bool = False

class WavDataModule(LightningDataModule):
    def __init__(
        self,
        cfg: WavDataModuleConfig,
        dl_cfg: SpeakerDataLoaderConfig,
        pipeline
    ):
        super().__init__()
        self.cfg = cfg
        self.dl_cfg = dl_cfg
        self.pipeline = pipeline
        self.dataset = None
        self.valid_set = None
        self.robust_set = None
        self.robust_cfg = None
    
    def setup(self, *args, **kwargs):

        if self.cfg.Online:
            if self.cfg.Generate:
                if not self.cfg.RandomLenth:
                    self.dataset = DatasetOnlineGenerate(
                        self.cfg,
                        self.pipeline
                    )
                else:
                    self.dataset = DatasetOnlineGenerateRandomLength(self.cfg)
            else:
                self.dataset = DatasetOnline(
                    self.cfg.name,
                    self.cfg.ground_truths,
                    self.pipeline
            )
        else:
            self.dataset = Dataset(
                self.cfg.name,
                self.cfg.ground_truths,
                self.pipeline
            )

        self.valid_set = TestDataset(
            self.cfg.name_val,
            self.cfg.ground_truths_val
        ) if self.cfg.has_valid else None
        if bool(getattr(self.cfg, "robust_validation", False)):
            self.robust_cfg = copy.deepcopy(self.cfg)
            self.robust_cfg.Online = True
            self.robust_cfg.Generate = True
            self.robust_cfg.RandomLenth = False
            self.robust_cfg.has_valid = False
            self.robust_cfg.random_snr = True
            self.robust_cfg.num_lines_type = "L"
            # Robust validation is deliberately independent of the selected
            # training branch (including online-noaugment): retain the full
            # intermittency/frequency-shift nuisance population while using
            # its own random-SNR worker seed.
            self.robust_cfg.intermittency = True
            self.robust_cfg.freq_shift = True
            self.robust_cfg.intermittency_on_prob = 0.7
            self.robust_cfg.jitter_prob = 0.2
            self.robust_cfg.snr_range = list(getattr(self.cfg, "robust_snr_range", [-28, -18]))
            self.robust_cfg.len_each_epoch = int(getattr(self.cfg, "robust_val_samples", 600))
            self.robust_set = DatasetOnlineGenerate(self.robust_cfg, self.pipeline)
    
    def summary(self):
        print(f"### {'-'.join(self.cfg.name)} statistics ###")
        print(f"training samples: {self.dataset.sample_num}")
        if self.cfg.has_valid:
            print(f"valid samples: {self.valid_set.sample_num}")
            val_batch_size = max(1, int(self.dl_cfg.val_batch_size))
            print(f"validation batch_size: {val_batch_size}")
            print(f"validation batch count (single process): {math.ceil(self.valid_set.sample_num / val_batch_size)}")
            print(f"ground_truths_val: {list(self.cfg.ground_truths_val)}")
        if self.robust_set is not None:
            print(f"robust validation samples: {self.robust_set.sample_num}")

    def train_dataloader(self):

        if not self.cfg.RandomLenth:
            collate_fn = SLDB.default_collate_fn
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
        else:

            collate_fn = RandomLengthCollate(self.cfg, self.pipeline)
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
            anchor_loader = DataLoader(
                self.valid_set,
                batch_size=self.dl_cfg.val_batch_size,
                shuffle=False,
                num_workers=1,
                collate_fn=SLDB.default_collate_fn
            )
            if self.robust_set is not None:
                robust_loader = DataLoader(
                    self.robust_set,
                    batch_size=self.dl_cfg.val_batch_size,
                    shuffle=False,
                    num_workers=1,
                    collate_fn=SLDB.default_collate_fn,
                    # Keep robust validation's random-SNR stream independent
                    # from the training/anchor workers and reproducible.
                    generator=torch.Generator().manual_seed(int(getattr(self.cfg, "robust_val_seed", 1729))),
                )
                return [anchor_loader, robust_loader]
            return anchor_loader
        else:
            return None
