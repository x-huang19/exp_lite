from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
from src.module.layer import LogLayer, PreEmphasis, SqueezeLayer, FeatDiffLayer
from src.module.spectrogram import MyMelSpectrogram
from torchaudio.transforms import MelSpectrogram, SlidingWindowCmn, FrequencyMasking, TimeMasking, Spectrogram


@dataclass
class MelSpecModuleConfig:
    mel_add_pre_emphasis: bool = True
    mel_pre_emphasis_version: int = 1

    mel_sample_rate: int = 16000
    mel_frame_length: int = 25 # ms
    mel_frame_shift: int = 10 # ms
    mel_num_bins: int = 80
    mel_n_fft: int = 512
    mel_low_cut: int = 0
    mel_high_cut: int = 8000
    mel_log_input: bool = True
    mel_conv_stft: bool = False

    mel_use_instance_norm: bool = False
    mel_cmn_window: int = 300
    mel_cmn_min_window: int = 100
    mel_cmn_center: bool = False
    mel_cmn_norm_var: bool = False

    mel_fdif: bool = False
    mel_fdif_offsets: Tuple[int] = (1, )

class CepstrumNormalization(nn.Module):
    def __init__(self, cfg: MelSpecModuleConfig):
        super().__init__()
        self.cmn = SlidingWindowCmn(
            cfg.mel_cmn_window, cfg.mel_cmn_min_window,
            cfg.mel_cmn_center, cfg.mel_cmn_norm_var
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cmn(x.transpose_(1, 2))
        return x.transpose_(1, 2)

class MelSpecModule(nn.Module):
    def __init__(
        self, 
        cfg: MelSpecModuleConfig
    ):
        super().__init__()
        win_length = int(cfg.mel_sample_rate*cfg.mel_frame_length/1000)
        win_shift = int(cfg.mel_sample_rate*cfg.mel_frame_shift/1000)

        spec = MelSpectrogram(
            sample_rate=cfg.mel_sample_rate, n_fft=cfg.mel_n_fft, 
            win_length=win_length, hop_length=win_shift, 
            window_fn=torch.hamming_window, 
            n_mels=cfg.mel_num_bins,
            f_min=cfg.mel_low_cut, 
            f_max=cfg.mel_high_cut
        ) if not cfg.mel_conv_stft else MyMelSpectrogram(
            sample_rate=cfg.mel_sample_rate, n_fft=cfg.mel_n_fft, 
            win_length=win_length, hop_length=win_shift, 
            window='hamming', 
            n_mels=cfg.mel_num_bins,
            f_min=cfg.mel_low_cut, 
            f_max=cfg.mel_high_cut
        )
        
        self.feature = nn.Sequential(
            PreEmphasis(version=cfg.mel_pre_emphasis_version) if cfg.mel_add_pre_emphasis 
                else SqueezeLayer(dim=1),
            spec,
            LogLayer() if cfg.mel_log_input 
                else nn.Identity(), 
            CepstrumNormalization(cfg) if not cfg.mel_use_instance_norm
                else nn.InstanceNorm1d(cfg.mel_num_bins),
            FeatDiffLayer(cfg.mel_fdif_offsets) if cfg.mel_fdif
                else nn.Identity()
        )

        # self.tfdf = FeatDiffLayer(cfg.mel_tfdf_offset) if cfg.mel_tfdf else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # input: (B, 1, T)
        # output: (B, F, T)
        # return self.tfdf(self.feature(x))
        return self.feature(x)


@dataclass
class MelSpecAugModuleConfig(MelSpecModuleConfig):
    specaug: bool = False
    specaug_freq: bool = True
    specaug_freq_mask_len: int = 10
    specaug_freq_iid_mask: bool = False
    specaug_time: bool = True
    specaug_time_mask_len: int = 100
    specaug_time_iid_mask: bool = False
    specaug_time_mask_p: float = 0.5

class MelSpecAugModule(MelSpecModule):
    def __init__(
        self, 
        cfg: MelSpecAugModuleConfig
    ):
        super().__init__(cfg)
        self.freq_aug = FrequencyMasking(
            cfg.specaug_freq_mask_len, 
            cfg.specaug_freq_iid_mask
        ) if cfg.specaug_freq else nn.Identity()
        self.time_aug = TimeMasking(
            cfg.specaug_time_mask_len, 
            cfg.specaug_time_iid_mask, 
            cfg.specaug_time_mask_p
        ) if cfg.specaug_time else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # input: (B, 1, T)
        # output: (B, F, T)
        return self.time_aug(
            self.freq_aug(
                self.feature(x)
            )
        )


@dataclass
class SpecModuleConfig:
    spec_pre_emphasis: bool = False
    spec_sample_rate: int = 16000
    spec_frame_length: int = 25 # ms
    spec_frame_shift: int = 10 # ms
    spec_n_fft: int = 510
    spec_norm: str = 'minmax'
    spec_low_cut: int = 0
    spec_high_cut: int = 256

class SpecModule(nn.Module):
    def __init__(
        self, 
        cfg: SpecModuleConfig
    ):
        super().__init__()
        win_length = int(cfg.spec_sample_rate*cfg.spec_frame_length/1000)
        win_shift = int(cfg.spec_sample_rate*cfg.spec_frame_shift/1000)
        self.low_cut = cfg.spec_low_cut
        self.high_cut = cfg.spec_high_cut
        self.norm = cfg.spec_norm
        self.feature = nn.Sequential(
            PreEmphasis() if cfg.spec_pre_emphasis 
                else SqueezeLayer(dim=1),
            Spectrogram(
                n_fft=cfg.spec_n_fft, win_length=win_length, 
                hop_length=win_shift, window_fn=torch.hamming_window, normalized=False),
        )

    def normalize_spectrogram_per_frame(self, x: torch.Tensor) -> torch.Tensor:
        """
        取出感兴趣频谱， 逐时间点进行能量归一化
        input B,F,T
        output B,F,T    
        """
        x = x[:, self.low_cut:self.high_cut, :]
        e = torch.sum(x, dim=1, keepdim=True) + 1e-10
        x = x / e
        return x

    def normalize_symmetric(self, x: torch.Tensor) -> torch.Tensor:
        """
        将频谱图归一化到[-1,1]范围
        input B,F,T
        output B,F,T
        """
        # 首先截取感兴趣的频带
        x = x[:, self.low_cut:self.high_cut, :]
        
        # 计算每个时间帧的最小值和最大值
        min_vals = torch.min(x, dim=1, keepdim=True)[0]  # [B, 1, T]
        max_vals = torch.max(x, dim=1, keepdim=True)[0]  # [B, 1, T]
        
        # 避免除以零
        eps = 1e-10
        denominator = max_vals - min_vals + eps
        
        # 归一化到[0,1]
        x_0_1 = (x - min_vals) / denominator
        
        # 映射到[-1,1]
        x_minus1_1 = 2.0 * x_0_1 - 1.0
        
        return x_minus1_1

    def normalize_minmax(self, x: torch.Tensor) -> torch.Tensor:
        """
        将频谱图归一化到[0,1]范围
        input B,F,T
        output B,F,T
        """
        # 首先截取感兴趣的频带
        x = x[:, self.low_cut:self.high_cut, :]
        
        # 计算每个时间帧的最小值和最大值
        min_vals = torch.min(x, dim=1, keepdim=True)[0]  # [B, 1, T]
        max_vals = torch.max(x, dim=1, keepdim=True)[0]  # [B, 1, T]
        
        # 避免除以零
        eps = 1e-10
        denominator = max_vals - min_vals + eps
        
        # 归一化到[0,1]
        x_0_1 = (x - min_vals) / denominator
        
        return x_0_1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # input: (B, 1, T)
        # output: (B, F, T)
        x = self.feature(x)
        if self.norm == 'energy':
            x = self.normalize_spectrogram_per_frame(x)
        elif self.norm == 'symmetric':
            x = self.normalize_symmetric(x)
        elif self.norm == 'minmax':
            x = self.normalize_minmax(x)
        return x