import argparse
import random
from pathlib import Path
import sys
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import torch
import numpy as np
from torch import Tensor
import torchaudio
import soundfile as sf
if __package__ is None or __package__ == "":
    project_root = Path(__file__).resolve().parents[3]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
from src.data.preprocess.line_scene import (
    SimLine,
    InvalidSceneError,
    DEFAULT_TRACK_TYPES,
    choose_track_type,
    generate_markov_visibility,
    generate_smooth_log_ar,
    generate_stateful_track,
    enforce_non_crossing_tracks,
    validate_non_crossing_tracks,
    make_relation_config,
    DEFAULT_VARIATION_RANGES,
)
from src.data.preprocess.line_targets import build_line_targets, build_valid_mask, build_observability_valid_mask

try:
    from src.data.preprocess.base import Preprocessor
    from src.data.preprocess.augment import AugmentWrapper
    from src.data.training_batch import SpecLineDataSample, SpecLineDataBatch
except ModuleNotFoundError:
    # Allow running this file directly: python src/data/preprocess/spec_augment.py
    project_root = Path(__file__).resolve().parents[3]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.data.preprocess.base import Preprocessor
    from src.data.preprocess.augment import AugmentWrapper
    from src.data.training_batch import SpecLineDataSample, SpecLineDataBatch

@dataclass(frozen=True)
class SimulationConfig:
    sample_rate: int = 2000
    frame_length_ms: int = 1000
    frame_shift_ms: int = 1000
    n_freq: int = 256
    n_frames: int = 256


DEFAULT_SIMULATION_CONFIG = SimulationConfig()


def ensure_rng(rng: Optional[np.random.Generator] = None, seed: Optional[int] = None) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng(seed)


def sample_background_power(
    rng: np.random.Generator,
    snr_range=(-28.0, -18.0),
    signal_power_log_range=(-2.0, 0.5),
):
    reference_snr = float(rng.uniform(*snr_range))
    reference_signal_power = float(10.0 ** rng.uniform(*signal_power_log_range))
    noise_power = reference_signal_power / 10.0 ** (reference_snr / 10.0)
    return noise_power, {
        "reference_snr_db": reference_snr,
        "reference_signal_power": reference_signal_power,
    }


def generate_background_noise(size, power: float = 1.0, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Shared white-background sampler used by H0 and H1."""
    rng = ensure_rng(rng)
    return rng.normal(0.0, np.sqrt(max(float(power), 1e-12)), size=size)


def extract_spectrogram(
    y,
    sr: int,
    frame_length_ms: int = 1000,
    frame_shift_ms: int = 1000,
    n_freq: Optional[int] = None,
):

    y = torch.from_numpy(y).view(1,-1)
    stft_power_log = torchaudio.compliance.kaldi.spectrogram(y,
                                                   sample_frequency=sr,
                                                   frame_length=frame_length_ms,
                                                   frame_shift=frame_shift_ms,
                                                   round_to_power_of_two=False, # 避免基2-fft，直接使用dft
                                                   preemphasis_coefficient=0.0, # 移除预加重操作
                                                   remove_dc_offset=False, # 移除去直流操作
                                                   dither=0.0, # 移除加噪操作
                                                   raw_energy=True,
                                                   energy_floor=0.0,
                                                   window_type="hanning")
    stft_power = torch.exp(stft_power_log)
    stft = torch.sqrt(stft_power).numpy()
    return stft[:, :n_freq] if n_freq is not None else stft

def generate_amp_weights(
    total_lines: int,
    rng: Optional[np.random.Generator] = None,
    weak_probability: float = 0.20,
    strong_probability: float = 0.15,
    weak_range: Tuple[float, float] = (0.20, 0.35),
    normal_range: Tuple[float, float] = (0.50, 0.90),
    strong_range: Tuple[float, float] = (0.90, 1.00),
) -> list[float]:
    """Sample probabilistic weak/normal/strong line amplitudes.

    Categories are sampled independently with the configured probabilities;
    no sample is forced to contain an extreme line.  The same sampler is
    used by online rendering and offline generation.
    """
    rng = ensure_rng(rng)
    probabilities = np.asarray(
        [max(0.0, weak_probability), max(0.0, 1.0 - weak_probability - strong_probability),
         max(0.0, strong_probability)], dtype=np.float64,
    )
    probabilities /= probabilities.sum() if probabilities.sum() else 1.0
    categories = rng.choice(["weak", "normal", "strong"], size=max(0, int(total_lines)), p=probabilities)
    ranges = {"weak": weak_range, "normal": normal_range, "strong": strong_range}
    return [round(float(rng.uniform(*ranges[str(category)])), 3) for category in categories]

def add_noise_jtc(Sxx, snr, n_frames, jtc_noise):

    noise_spec = jtc_noise
    T_noise, F_noise = noise_spec.shape
    frame_start = random.randint(0, T_noise - n_frames)

    sel_noise = noise_spec[frame_start:frame_start + n_frames, :]
    # sel_noise = (sel_noise - sel_noise.min(axis=1, keepdims=True)) / (sel_noise.max(axis=1, keepdims=True) - sel_noise.min(axis=1, keepdims=True))

    power_noise = np.sum(np.square(sel_noise))
    power_signal = np.sum(np.square(Sxx))
    target_power_signal = power_noise * 10**(snr/10.0)
    scaling_factor = np.sqrt(target_power_signal / power_signal)

    debug = 0
    if debug:
        a = Sxx * scaling_factor + sel_noise
        b = sel_noise
        print('targetsnr', snr)
        print('snr', 10 * np.log10(np.sum(np.square(a))/np.sum(np.square(b))))

    return Sxx * scaling_factor + sel_noise, sel_noise

def generate_base_spec(
    num_lines_type: str = 'S',
    group: bool = True,
    strong_weak: bool = True,
    n_freq: int = 256,
    n_frames: int = 150,
    res: int = 1,
):
    M = n_frames
    fs = DEFAULT_SIMULATION_CONFIG.sample_rate
    T = fs * res

    if num_lines_type == 'S':
        num_lines_conf = {1: random.randint(1, 2), 2: random.randint(1, 2), 5: 0}
    else:
        num_lines_conf = {1: random.randint(4, 6), 2: random.randint(1, 3), 5: 0}

    # 获取每条线谱存在的区间 保证线谱无交叉
    freq_intervals_conf = {}
    total_freq_intervals = []
    freq_list = {}
    for line_type in num_lines_conf.keys():
        freq_intervals = []
        freq_lists = []
        while len(freq_intervals) < num_lines_conf[line_type]:
            start_freq = random.randint(10, n_freq - 5)
            end_freq = start_freq + 5
            overlap = False
            for s, e in total_freq_intervals:
                if not (end_freq < s or start_freq > e):
                    overlap = True
                    break
            if not overlap:
                total_freq_intervals.append((start_freq, end_freq))
                freq_intervals.append((start_freq, end_freq))
                if line_type == 1 or line_type == 5:
                    freq_lists.append(round(random.uniform(start_freq, end_freq), 1))

        freq_intervals_conf[line_type] = freq_intervals
        freq_list[line_type] = freq_lists

    # 成簇 (50% 概率跳过)
    if group and random.random() < 0.5:
        nums_group = random.randint(2, 4)
        while True:
            start_freq = random.randint(10, n_freq - 5)
            end_freq = start_freq + nums_group * 3
            overlap = False
            for s, e in total_freq_intervals:
                if not (end_freq < s or start_freq > e):
                    overlap = True
                    break
            if not overlap:
                total_freq_intervals.append((start_freq, end_freq))
                temp_freq_list = random.sample(list(range(start_freq, end_freq + 1, 3)), nums_group)
                for cell in temp_freq_list:
                    freq_list[1].append(cell)
                break

    freqs = {t: [] for t in [1, 2]}
    freq_list_type1 = freq_list[1]
    for k in range(len(freq_list_type1)):
        f = freq_list_type1[k]
        freqs[1].append((np.full(M, f), np.full(M, f)))  # 生成恒定频率序列

    # 类型2：生成线性变化频率信号
    k2 = num_lines_conf.get(2)
    for k in range(k2):
        freq_start, freq_end = freq_intervals_conf[2][k]
        f_start = np.random.uniform(freq_start, freq_end)  # 随机起始频率
        f_end = np.random.uniform(freq_start, min(freq_end, freq_start + 4))  # 随机结束频率
        freqs[2].append((np.linspace(f_start, f_end, M), np.linspace(f_start, f_end, M)))

    freq_dict = freqs
    line_seqs = []
    for type_key in sorted(freq_dict.keys()):
        line_seqs.extend(freq_dict[type_key])

    # aug1 强弱线谱
    total_lines = sum([len(v) for v in freq_list.values()]) + num_lines_conf[2]
    if strong_weak:  # 强制强弱线谱
        base_amps = generate_amp_weights(total_lines)
    else:
        base_amps = [round(random.uniform(0.5, 1), 2) for _ in range(total_lines)]

    # 生成基础 label 模板（不受中断影响）
    label_template = np.zeros((M, n_freq))
    for k in range(len(line_seqs)):
        _, label_total = line_seqs[k]
        for m in range(M):
            tempf = int(np.floor(label_total[m])) if np.floor(label_total[m]) < n_freq else n_freq - 1
            label_template[m, tempf] = 1

    return {
        "M": M,
        "T": T,
        "fs": fs,
        "n_freq": n_freq,
        "n_frames": n_frames,
        "freq_dict": freq_dict,
        "line_seqs": line_seqs,
        "base_amps": base_amps,
        "label_template": label_template,
    }

def render_spec_from_base(
    base,
    snr: int = -10,
    intermittency: bool = True,
    freq_shift: bool = True,
    block_size: list = [2, 5],
    intermittency_on_prob: float = 0.7,
    intermittency_on_variation: list = [0.7, 1.3],
    intermittency_offscale: float = 0.2,
    jitter_prob: float = 0.05,
    jitter_range: int = 2,
    noise_type: str = 'white',
    jtc_noise=None,
    label_from_base: bool = False,
    offscale_as_on: bool = False,
    return_wav: bool = False,
):
    M = base["M"]
    T = base["T"]
    fs = base["fs"]
    n_freq = base["n_freq"]
    line_seqs = base["line_seqs"]
    K = len(line_seqs)

    # aug1 强弱线谱
    an = np.tile(base["base_amps"], (M, 1))

    # aug2 幅度中断和幅度扰动
    if intermittency:
        for k in range(K):
            frame_idx = 0
            while frame_idx < M:
                is_on = np.random.random() < intermittency_on_prob
                block_length = random.randint(block_size[0], block_size[1] + 1)
                end_idx = min(frame_idx + block_length, M)

                segment_variation = np.random.uniform(
                    intermittency_on_variation[0], intermittency_on_variation[1]
                )
                if is_on or offscale_as_on:
                    an[frame_idx:end_idx, k] *= segment_variation
                else:
                    an[frame_idx:end_idx, k] *= intermittency_offscale
                frame_idx = end_idx

    a = np.maximum(an, 0.0)
    phi = np.random.uniform(0, 2 * np.pi, size=(M, K))  # 随机生成初始相位
    t = np.arange(T)

    # 生成信号
    S = np.zeros((M, T))  # 初始化信号矩阵 帧
    if label_from_base:
        label = base["label_template"].copy()
    else:
        label = np.zeros((M, n_freq))  # 初始化标签矩阵 帧

    for m in range(M):  # 对每一帧
        for k in range(K):  # 对每个频率分量
            f_total, label_total = line_seqs[k]
            f = f_total[m]
            if freq_shift:
                if random.random() < jitter_prob:
                    f += np.random.uniform(-jitter_range, jitter_range)

            if not label_from_base:
                label_m = label_total[m]
                tempf = int(np.floor(label_m)) if np.floor(label_m) < n_freq else n_freq - 1
                label[m, tempf] = 1 if a[m, k] else 0

            # 使用余弦函数合成信号
            S[m] += a[m, k] * np.cos(2 * np.pi * f * t / fs + phi[m, k])

    raw_wav = S.reshape(-1).astype(np.float32)

    if noise_type != 'white':

        # 添加实际噪声
        Sxx = extract_spectrogram(raw_wav, fs)
        Sxx = Sxx[: base["n_frames"], :n_freq]
        Sxx_cropped, _ = add_noise_jtc(Sxx, snr, base["n_frames"], jtc_noise)

    else:

        # 添加高斯白噪声
        signal_power = np.mean(a**2 / 2)  # 计算信号功率
        snr_linear = 10 ** (snr / 10)  # 将dB转换为线性比例
        noise_var = signal_power / snr_linear  # 计算噪声方差
        noise = np.random.normal(0, np.sqrt(noise_var), S.shape)  # 生成高斯白噪声
        S += noise
        Sxx = extract_spectrogram(S.reshape(-1), fs)

        Sxx_cropped = Sxx[: base["n_frames"], :n_freq]

    if return_wav:
        return Sxx_cropped, label, raw_wav, fs

    return Sxx_cropped, label

def generate_spec(snr: int = -10, 
                  num_lines_type: str = 'S', 
                  intermittency: bool = True, 
                  freq_shift: bool = True,
                  group: bool = True,
                  strong_weak: bool = True,
                  block_size: list = [2, 5],        
                  intermittency_on_prob: float = 0.7,
                  intermittency_on_variation: list = [0.7, 1.3],
                  intermittency_offscale: float = 0.2,
                  jitter_prob: float = 0.05,
                  jitter_range: int = 2,
                  n_freq: int = 256,
                  n_frames: int = 150,
                  res: int = 1,
                  noise_type: str = 'white',
                  jtc_noise = None,
                  return_wav: bool = False,
                  ):
    
    base = generate_base_spec(
        num_lines_type=num_lines_type,
        group=group,
        strong_weak=strong_weak,
        n_freq=n_freq,
        n_frames=n_frames,
        res=res,
    )

    return render_spec_from_base(
        base,
        snr=snr,
        intermittency=intermittency,
        freq_shift=freq_shift,
        block_size=block_size,
        intermittency_on_prob=intermittency_on_prob,
        intermittency_on_variation=intermittency_on_variation,
        intermittency_offscale=intermittency_offscale,
        jitter_prob=jitter_prob,
        jitter_range=jitter_range,
        noise_type=noise_type,
        jtc_noise=jtc_noise,
        label_from_base=False,
        return_wav=return_wav,
    )


def generate_noise_only_spec(
    n_freq: int = 256,
    n_frames: int = 150,
    res: int = 1,
    noise_type: str = 'white',
    jtc_noise=None,
    return_wav: bool = False,
):
    fs = DEFAULT_SIMULATION_CONFIG.sample_rate
    T = fs * res
    label = np.zeros((n_frames, n_freq), dtype=np.float32)

    if noise_type != 'white':
        if jtc_noise is None:
            raise ValueError("jtc_noise is required when noise_type is not white")
        noise_spec = jtc_noise
        total_frames, total_freq = noise_spec.shape
        if total_frames < n_frames or total_freq < n_freq:
            raise ValueError(
                f"jtc_noise shape {noise_spec.shape} is smaller than requested {(n_frames, n_freq)}"
            )
        frame_start = random.randint(0, total_frames - n_frames)
        freq_start = random.randint(0, total_freq - n_freq)
        spec = noise_spec[frame_start:frame_start + n_frames, freq_start:freq_start + n_freq].astype(np.float32)
        if return_wav:
            return spec, label, None, fs
        return spec, label

    wav = np.random.normal(0.0, 1.0, size=(n_frames * T,)).astype(np.float32)
    spec = extract_spectrogram(wav, fs)[:n_frames, :n_freq].astype(np.float32)
    if return_wav:
        return spec, label, wav, fs
    return spec, label

class SpectralIntermittencyAugment(AugmentWrapper):
    """对频谱图应用幅度中断效果"""
    
    def __init__(
        self,
        name: str,
        block_size: List[int] = [5, 10],    # 时间块大小范围
        on_prob: float = 0.7,               # 打开状态的概率
        on_variation: List[float] = [0.7, 1.3],  # 打开状态的幅度变化范围
        off_scale: float = 0.1              # 关闭状态的幅度缩放因子
    ):
        super().__init__(name)
        self.block_size = block_size
        self.on_prob = on_prob
        self.on_variation = on_variation
        self.off_scale = off_scale
    
    def process(self, x: Tensor) -> Tensor:
        """
        对输入频谱图应用幅度中断效果
        x: 输入频谱图 [batch, freq, time] 或 [freq, time]
        """
        # 保存原始形状，调整为 [freq, time] 格式处理
        orig_shape = x.shape
        is_3d = len(orig_shape) == 3
        
        if is_3d:
            # 对每个批次单独处理
            for b in range(orig_shape[0]):
                x[b] = self._apply_intermittency(x[b].squeeze(0))
            return x
        else:
            return self._apply_intermittency(x)
    
    def _apply_intermittency(self, spec: Tensor) -> Tensor:
        """对单个频谱图应用中断效果"""
        # 频谱图形状 [freq, time]
        time_dim, freq_dim = spec.shape
        
        # 复制输入以避免修改原始数据
        result = spec.clone()
        
        # 按时间帧应用中断效果
        frame_idx = 0
        while frame_idx < time_dim:
            # 决定块的状态和大小
            is_on = random.random() < self.on_prob
            block_length = random.randint(self.block_size[0], self.block_size[1])
            end_idx = min(frame_idx + block_length, time_dim)
            
            if is_on:
                # 对打开状态应用随机变化
                segment_variation = random.uniform(self.on_variation[0], self.on_variation[1])
                result[frame_idx:end_idx, :] *= segment_variation
            else:
                # 对关闭状态应用低缩放因子
                result[frame_idx:end_idx, :] *= self.off_scale
            
            frame_idx = end_idx
        
        return result

class SpectralFrequencyShiftAugment(AugmentWrapper):
    """对频谱图应用频率移位效果"""
    
    def __init__(
        self,
        name: str,
        max_shift: int = 5,        # 最大频移量
        shift_prob: float = 0.7,   # 应用频移的概率
        segment_size: List[int] = [40, 80]  # 频移段的大小范围
    ):
        super().__init__(name)
        self.max_shift = max_shift
        self.shift_prob = shift_prob
        self.segment_size = segment_size
    
    def process(self, x: Tensor) -> Tensor:
        """
        对输入频谱图应用频率移位效果
        x: 输入频谱图 [batch, freq, time] 或 [freq, time]
        """
        # 保存原始形状，调整为 [freq, time] 格式处理
        orig_shape = x.shape
        is_3d = len(orig_shape) == 3
        
        if is_3d:
            # 对每个批次单独处理
            for b in range(orig_shape[0]):
                x[b] = self._apply_frequency_shift(x[b].squeeze(0))
            return x
        else:
            return self._apply_frequency_shift(x)
    
    def _apply_frequency_shift(self, spec: Tensor) -> Tensor:
        """对单个频谱图应用频率移位"""
        # 频谱图形状 [freq, time]
        time_dim, freq_dim = spec.shape
        
        # 复制输入以避免修改原始数据
        result = spec.clone()
        
        # 按时间帧应用频率移位
        frame_idx = 0
        while frame_idx < time_dim:
            if random.random() < self.shift_prob:
                # 决定段的大小
                seg_length = random.randint(self.segment_size[0], self.segment_size[1])
                end_idx = min(frame_idx + seg_length, time_dim)
                
                # 决定频移量
                shift = random.randint(-self.max_shift, self.max_shift)
                
                # 应用频移
                if shift > 0:  # 右移
                    result[frame_idx:end_idx, shift:] = spec[frame_idx:end_idx, :-shift]
                    result[frame_idx:end_idx, :shift] = 0
                elif shift < 0:  # 左移
                    shift = abs(shift)
                    result[frame_idx:end_idx, :-shift] = spec[frame_idx:end_idx, shift:]
                    result[frame_idx:end_idx, -shift:] = 0
            
            # 移动到下一段
            frame_idx += random.randint(self.segment_size[0], self.segment_size[1])
        
        return result

class SpectralFlipAugment(AugmentWrapper):
    """对频谱图应用翻转效果"""
    def __init__(
        self,
        name: str,
        flip_prob: float = 0.5,
    ):
        super().__init__(name)
        self.flip_prob = flip_prob
    
    def process(self, x: Tensor, label: Tensor = None) -> Tuple[Tensor, Tensor]:
        """
        对输入频谱图应用翻转效果
        """
        orig_shape = x.shape
        is_3d = len(orig_shape) == 3
        
        if is_3d:
            # 对每个批次单独处理
            for b in range(orig_shape[0]):
                x[b], label[b] = self._apply_timefrequency_flip(x[b].squeeze(0), label[b].squeeze(0))
            return x, label
        else:
            return self._apply_timefrequency_flip(x, label)    

    def _apply_timefrequency_flip(self, spec: Tensor, label: Tensor) -> Tuple[Tensor, Tensor]:
        """对单个频谱图应用时间频率翻转"""
        # 频谱图形状 [freq, time]
        time_dim, freq_dim = spec.shape
        if torch.rand(1) < self.flip_prob:
            spec = torch.flip(spec, dims=[1])  # 水平翻转图像
            label = torch.flip(label, dims=[1])  # 水平翻转标签
        if torch.rand(1) < self.flip_prob:
            spec = torch.flip(spec, dims=[0])  # 垂直翻转图像 
            label = torch.flip(label, dims=[0])  # 垂直翻转标签
        return spec, label

class SpectralTimeMaskingAugment(AugmentWrapper):
    """对频谱图应用掩码效果 模拟实际情况下的低频强干扰导致值很低"""
    def __init__(
        self,
        name: str,
        masking_length: int = 5,
        masking_value: float = 0.001
    ):
        super().__init__(name)
        self.masking_length = masking_length
        self.masking_value = masking_value
    
    def process(self, x: Tensor) -> Tensor:
        return self.process_with_valid_mask(x)[0]

    def process_with_valid_mask(self, x: Tensor, rng: Optional[np.random.Generator] = None) -> Tuple[Tensor, Tensor]:
        """Mask time rows and return ``(masked_spec, observed_pixel_mask)``.

        The returned mask has the same shape as ``x`` and is one exactly where
        the original input remains observable.  A clone is used so callers can
        safely retain the mask while the augmenter mutates the input tensor.
        """
        if x.ndim == 2:
            masked = x.clone()
            valid = torch.ones_like(masked, dtype=torch.float32)
            self._apply_timemasking(masked, valid, rng)
            return masked, valid
        if x.ndim == 3:
            masked = x.clone()
            valid = torch.ones_like(masked, dtype=torch.float32)
            for b in range(masked.shape[0]):
                self._apply_timemasking(masked[b].squeeze(0), valid[b].squeeze(0), rng)
            return masked, valid
        if x.ndim == 4:
            masked = x.clone()
            valid = torch.ones_like(masked, dtype=torch.float32)
            for b in range(masked.shape[0]):
                for c in range(masked.shape[1]):
                    self._apply_timemasking(masked[b, c], valid[b, c], rng)
            return masked, valid
        raise ValueError(f"Time masking expects [T,F], [B,T,F], or [B,C,T,F], got {tuple(x.shape)}")

    def _apply_timemasking(
        self,
        spec: Tensor,
        valid: Optional[Tensor] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Tensor:

        time_dim, freq_dim = spec.shape
        mask_length = min(max(0, int(self.masking_length)), time_dim)
        if mask_length == 0:
            return spec
        max_start_frame = time_dim - mask_length
        if rng is None:
            start_frame = random.randint(0, max_start_frame)
        else:
            start_frame = int(rng.integers(0, max_start_frame + 1))
        end_frame = start_frame + mask_length
        spec[start_frame:end_frame, :] = self.masking_value
        if valid is not None:
            valid[start_frame:end_frame, :] = 0.0

        return spec

class SpectralAugmenter(Preprocessor):
    """
    针对频谱图的增强器，结合幅度扰动和频率移位
    """
    def __init__(
        self,
        augmenters: List[AugmentWrapper],
        weights: List[int],
        aug_type: str = 'serial'  # 默认使用串行模式，依次应用多种增强
    ):
        self.augmenters = augmenters
        self.weights = weights
        assert len(self.augmenters) == len(self.weights), 'len(self.augmenters) != len(self.weights)'
        self.aug_type = aug_type
        self.aug_id = 0
    
    def process_spec(self, spec: Tensor) -> Tensor:
        """
        spec: 输入频谱图 [N, freq, time]
        """
        # 幅度扰动
        intermittent_spec = self.augmenters[0].process(spec) # [N, 150, 300]
        label = (torch.sum(spec, dim=0) > 0.09).float() # [150, 300]
        # 频率扰动
        frequency_shift_spec = self.augmenters[1].process(intermittent_spec) # [N, 150, 300]
        aumented_spec = torch.sum(frequency_shift_spec, dim = 0)
        # 翻转

        # aumented_spec, label = self.augmenters[2].process(aumented_spec, label)
        return aumented_spec, label
    
    def process_spec_time_masking(
        self,
        spec: Tensor,
        return_valid_mask: bool = False,
        rng: Optional[np.random.Generator] = None,
    ):
        masked, valid_mask = self.augmenters[3].process_with_valid_mask(spec, rng=rng)
        return (masked, valid_mask) if return_valid_mask else masked

    def process_spec_TimeMasking_only(self, spec: Tensor) -> Tensor:
        """Backward-compatible wrapper; new code should request the mask."""
        return self.process_spec_time_masking(spec, return_valid_mask=False)

    def process_spec_flip_only(self, spec: Tensor, label: Tensor):

        aumented_spec, label = self.augmenters[2].process(spec, label)
        return aumented_spec, label
    
    def process_spec_clip_only(self, spec: Tensor, label: Tensor):
        """
        对输入频谱图应用裁剪效果 [T, F]
        """
        aumented_spec, label = self.augmenters[4].process(spec, label)
        return aumented_spec, label        
    
class SpectralClip(AugmentWrapper):

    """对频谱图随机裁剪"""
    def __init__(
        self,
        name: str,
        clip_frame: 64,
        clip_freq: 256
    ):
        super().__init__(name)
        self.clip_frame = clip_frame
        self.clip_freq = clip_freq
    
    def process(self, x: Tensor, label: Tensor = None) -> Tuple[Tensor, Tensor]:
        """
        对输入频谱图应用裁剪效果 [T, F]
        """
        orig_shape = x.shape
        is_3d = len(orig_shape) == 3
        return_x, return_b = torch.zeros_like(x), torch.zeros_like(label)

        if is_3d:
            # 对每个批次单独处理
            for b in range(orig_shape[0]):
                return_x[b], return_b[b] = self._apply_clip(x[b].squeeze(0), label[b].squeeze(0))
            return return_x, return_b
        else:
            return self._apply_clip(x, label)    

    def _apply_clip(self, spec: Tensor, label: Tensor) -> Tuple[Tensor, Tensor]:

        """对单个频谱图应用时间频率翻转 [T, F]"""
        time_dim, freq_dim = spec.shape
        time_start_index = torch.randint(10, time_dim - self.clip_frame - 10, (1,)).item()
        freq_start_index = torch.randint(2, 400 - self.clip_freq + 1, (1,)).item()

        clip_spec = spec[time_start_index:time_start_index + self.clip_frame, freq_start_index:freq_start_index + self.clip_freq]
        clip_label = label[time_start_index:time_start_index + self.clip_frame, freq_start_index:freq_start_index + self.clip_freq]

        return clip_spec, clip_label


def _count_roots_from_label(label: np.ndarray) -> int:
    """统计标签在频率维上的有效根数（任意时间帧激活即计入）。"""
    return len(_extract_freq_positions_from_label(label))


def _extract_freq_positions_from_label(label: np.ndarray) -> List[int]:
    active_bins = np.where(np.sum(label, axis=0) > 0)[0]
    return [int(i) for i in active_bins.tolist()]


def _save_spec_png(spec: np.ndarray, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4), dpi=120)
    plt.imshow(spec, cmap="viridis", aspect="auto", origin="lower")
    plt.colorbar()
    plt.title("Simulated Spectrogram")
    plt.tight_layout()
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Time (s)")
    plt.xticks([])
    plt.yticks([])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _parse_generate_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate simulated spectrograms using generate_spec and save raw wav to target directory."
    )
    parser.add_argument("--spec-dir", type=str, required=True, help="Directory to save simulated spectrogram pngs.")
    parser.add_argument("--wav-dir", type=str, required=True, help="Directory to save raw wav files.")
    parser.add_argument(
        "--freq-log",
        type=str,
        default=None,
        help="Path to output frequency log. Default: <wav-dir>/freq_positions.log",
    )
    parser.add_argument("--num-samples", type=int, default=100, help="Requested number of generated samples.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Upper limit of generated sample count. Effective count is min(num-samples, max-samples).",
    )
    parser.add_argument(
        "--max-roots",
        type=int,
        default=None,
        help="Upper limit of root count inferred from label; samples above this limit are skipped.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Upper limit of generation attempts (including skipped samples).",
    )
    parser.add_argument("--start-index", type=int, default=0, help="Start index for output filenames.")
    parser.add_argument("--prefix", type=str, default="sim", help="Filename prefix for saved outputs.")
    parser.add_argument("--seed", type=int, default=None, help="Base random seed.")

    parser.add_argument("--snr", type=int, default=-20)
    parser.add_argument("--num-lines-type", type=str, default="S", choices=["S", "L"])
    parser.add_argument("--intermittency", action="store_true")
    parser.add_argument("--no-intermittency", dest="intermittency", action="store_false")
    parser.set_defaults(intermittency=True)
    parser.add_argument("--freq-shift", action="store_true")
    parser.add_argument("--no-freq-shift", dest="freq_shift", action="store_false")
    parser.set_defaults(freq_shift=True)
    parser.add_argument("--group", action="store_true")
    parser.add_argument("--no-group", dest="group", action="store_false")
    parser.set_defaults(group=True)
    parser.add_argument("--strong-weak", action="store_true")
    parser.add_argument("--no-strong-weak", dest="strong_weak", action="store_false")
    parser.set_defaults(strong_weak=False)
    parser.add_argument("--block-size", type=int, nargs=2, default=[12, 48])
    parser.add_argument("--intermittency-on-prob", type=float, default=0.8)
    parser.add_argument("--intermittency-on-variation", type=float, nargs=2, default=[0.7, 1.3])
    parser.add_argument("--intermittency-offscale", type=float, default=0.2)
    parser.add_argument("--jitter-prob", type=float, default=0.05)
    parser.add_argument("--jitter-range", type=int, default=2)
    parser.add_argument("--n-freq", type=int, default=256)
    parser.add_argument("--n-frames", type=int, default=256)
    parser.add_argument("--res", type=int, default=1)
    parser.add_argument("--noise-type", type=str, default="white", choices=["white", "jtc"])
    parser.add_argument("--jtc-noise", type=str, default=None, help="Path to jtc noise npy/npz file.")

    return parser.parse_args()


def _load_jtc_noise(noise_path: Optional[str]) -> Optional[np.ndarray]:
    if noise_path is None:
        return None

    loaded = np.load(noise_path)
    if isinstance(loaded, np.ndarray):
        return loaded
    if "noise" not in loaded:
        raise ValueError("jtc noise npz must contain key 'noise'.")
    return loaded["noise"]


def _generate_base_spec_v2(
    num_lines_type='S', group=True, strong_weak=True, n_freq=256, n_frames=150,
    res=1, sample_rate=DEFAULT_SIMULATION_CONFIG.sample_rate,
    frame_length_ms=DEFAULT_SIMULATION_CONFIG.frame_length_ms,
    frame_shift_ms=DEFAULT_SIMULATION_CONFIG.frame_shift_ms,
    track_types=None, line_relation=None, variation_ranges=None,
    prevent_crossing=True, min_track_gap=1.0, rng=None, cluster_config=None,
    amplitude_config=None, local_bump_version="compact_v1",
):
    """Create a scene with explicit latent/observed track semantics."""
    M, fs = int(n_frames), int(sample_rate)
    T = int(round(fs * frame_length_ms / 1000.0)) * int(res)
    rng = ensure_rng(rng)
    config = ({1: int(rng.integers(1, 3)), 2: int(rng.integers(1, 3))} if num_lines_type == 'S'
              else {1: int(rng.integers(4, 7)), 2: int(rng.integers(1, 4))})
    point_entries, intervals = [], []
    for kind, count in config.items():
        for _ in range(count):
            start = int(rng.integers(10, max(11, n_freq - 4)))
            end = min(n_freq - 1, start + 5)
            intervals.append((start, end))
            if kind == 1:
                point_entries.append((float(rng.uniform(start, end)), -1))
    cluster_cfg = cluster_config or {}
    cluster_enabled = bool(cluster_cfg.get("enabled", group))
    cluster_probability = float(cluster_cfg.get("sample_probability", 0.5))
    if cluster_enabled and float(rng.random()) < cluster_probability:
        size_low, size_high = [int(v) for v in cluster_cfg.get("size_range", [2, 4])]
        size = int(rng.integers(size_low, size_high + 1))
        spacing_low, spacing_high = [float(v) for v in cluster_cfg.get("spacing_hz_range", [2.0, 4.0])]
        start = float(rng.uniform(10, max(11, n_freq - size * spacing_high - 4)))
        spacing = float(rng.uniform(spacing_low, spacing_high))
        cluster_id = 0
        for line_index in range(size):
            point_entries.append((start + line_index * spacing, cluster_id))
    # The first simulator version is deliberately non-crossing.  Older
    # configs may still mention ``crossing``; discard it rather than silently
    # creating a different training distribution.
    requested_relations = line_relation or {'separated': 1.0}
    requested_relations = {key: value for key, value in requested_relations.items() if key != 'crossing'} or {'separated': 1.0}
    relation_probs = make_relation_config(requested_relations)
    relation = str(rng.choice(list(relation_probs), p=list(relation_probs.values())))
    track_cfg = track_types or DEFAULT_TRACK_TYPES
    variation_cfg = variation_ranges or DEFAULT_VARIATION_RANGES
    line_seqs = []
    track_type_names = []
    cluster_ids = []
    cluster_groups = {}
    for point, cluster_id in point_entries:
        cluster_groups.setdefault(cluster_id, []).append(float(point))
    shared_tracks = {}
    track_cfg = track_types or DEFAULT_TRACK_TYPES
    for point, cluster_id in point_entries:
        if cluster_id >= 0 and bool(cluster_cfg.get("shared_motion", True)):
            if cluster_id not in shared_tracks:
                center = float(np.mean(cluster_groups[cluster_id]))
                shared_type = choose_track_type(rng, track_cfg)
                shared_tracks[cluster_id] = (
                    generate_stateful_track(M, center, (2., n_freq - 2.), rng, shared_type,
                                            variation_range=variation_cfg.get(shared_type),
                                            local_bump_version=local_bump_version),
                    shared_type,
                    center,
                )
            shared, shared_type, center = shared_tracks[cluster_id]
            independent = np.zeros(M, dtype=np.float64)
            independent_scale = float(cluster_cfg.get("independent_drift_scale", 0.15))
            # A constant latent track must remain constant for the excursion
            # audit.  Cluster micro-drift is only meaningful for a moving
            # shared trend; otherwise it would silently relabel a constant
            # line as non-constant.
            if independent_scale > 0 and shared_type != "constant":
                independent[1:] = np.cumsum(rng.normal(0.0, 1.0, M - 1))
                raw_span = float(np.ptp(independent))
                if raw_span > 1e-8:
                    independent = (independent - independent.mean()) * (independent_scale / raw_span)
            latent = np.clip(shared + (float(point) - center) + independent, 2., n_freq - 2.)
            track_type_names.append(shared_type)
            cluster_ids.append(cluster_id)
            line_seqs.append((latent, latent.copy()))
            continue
        track_type = choose_track_type(rng, track_cfg)
        latent = generate_stateful_track(M, point, (2., n_freq - 2.), rng, track_type,
                                         variation_range=variation_cfg.get(track_type),
                                         local_bump_version=local_bump_version)
        line_seqs.append((latent, latent.copy()))
        track_type_names.append(track_type)
        cluster_ids.append(-1)
    for _ in range(config.get(2, 0)):
        low, high = intervals[int(rng.integers(0, len(intervals)))] if intervals else (10, n_freq - 5)
        track_type = choose_track_type(rng, track_cfg)
        latent = generate_stateful_track(M, rng.uniform(low, high), (2., n_freq - 2.), rng, track_type,
                                         variation_range=variation_cfg.get(track_type),
                                         local_bump_version=local_bump_version)
        line_seqs.append((latent, latent.copy()))
        track_type_names.append(track_type)
        cluster_ids.append(-1)
    if prevent_crossing and line_seqs:
        order = np.argsort([pair[0][0] for pair in line_seqs]).tolist()
        track_type_names = [track_type_names[index] for index in order]
        cluster_ids = [cluster_ids[index] for index in order]
        ordered = enforce_non_crossing_tracks(
            [line_seqs[index][0] for index in order], (2., n_freq - 2.), min_track_gap
        )
        line_seqs = [(latent, latent.copy()) for latent in ordered]
    # Validate the actual post-placement excursion.  Boundary clipping or a
    # dense cluster must never silently compress a requested 2--5 Hz track;
    # callers retry the scene from the same semantic RNG stream instead.
    for (latent, _), track_type in zip(line_seqs, track_type_names):
        excursion = float(np.ptp(latent))
        if track_type == "constant" and excursion > 1e-4:
            raise InvalidSceneError(f"constant track excursion changed to {excursion:.6f} Hz")
        expected_range = variation_cfg.get(track_type, (2.0, 5.0))
        expected_low, expected_high = map(float, expected_range)
        if track_type != "constant" and not (expected_low - 1e-3 <= excursion <= expected_high + 1e-3):
            raise InvalidSceneError(
                f"{track_type} track excursion {excursion:.6f} Hz is outside "
                f"[{expected_low:g}, {expected_high:g}]"
            )
    amp_cfg = amplitude_config or {}
    amps = generate_amp_weights(
        len(line_seqs), rng,
        weak_probability=float(amp_cfg.get("weak_probability", 0.20)),
        strong_probability=float(amp_cfg.get("strong_probability", 0.15)),
        weak_range=tuple(amp_cfg.get("weak_range", [0.20, 0.35])),
        normal_range=tuple(amp_cfg.get("normal_range", [0.50, 0.90])),
        strong_range=tuple(amp_cfg.get("strong_range", [0.90, 1.00])),
    ) if strong_weak else [float(rng.uniform(.5, 1.)) for _ in line_seqs]
    latent_mask = np.zeros((M, n_freq), dtype=np.float32)
    for latent, _ in line_seqs:
        for frame, frequency in enumerate(latent):
            latent_mask[frame, min(max(int(np.floor(frequency)), 0), n_freq - 1)] = 1.
    unique_cluster_ids = sorted({int(value) for value in cluster_ids if int(value) >= 0})
    cluster_sizes = [int(np.sum(np.asarray(cluster_ids) == cluster_id)) for cluster_id in unique_cluster_ids]
    return {'M': M, 'T': T, 'fs': fs, 'n_freq': n_freq, 'n_frames': M,
            'frame_length_ms': frame_length_ms, 'frame_shift_ms': frame_shift_ms,
            'line_seqs': line_seqs, 'base_amps': amps, 'label_template': latent_mask,
            'sampled_relation': relation, 'track_types': track_cfg,
            'track_type_names': track_type_names, 'cluster_ids': np.asarray(cluster_ids, dtype=np.int64),
            'num_lines': len(line_seqs), 'num_clusters': len(unique_cluster_ids),
            'cluster_sizes': np.asarray(cluster_sizes, dtype=np.int64),
            'num_clustered_lines': int(sum(cluster_sizes)),
            'variation_ranges': variation_cfg, 'prevent_crossing': bool(prevent_crossing),
            'min_track_gap': float(min_track_gap)}


def _render_spec_from_base_v2(
    base, snr=-10, intermittency=True, freq_shift=True, block_size=[2, 5],
    intermittency_on_prob=.7, intermittency_on_variation=[.7, 1.3], intermittency_offscale=.2,
    jitter_prob=.05, jitter_range=2, noise_type='white', jtc_noise=None,
    label_from_base=False, offscale_as_on=False, return_wav=False, return_metadata=False, rng=None,
    visibility_mode="markov", visibility_config=None,
):
    M, T, fs, n_freq = base['M'], base['T'], base['fs'], base['n_freq']
    line_seqs, count = base['line_seqs'], len(base['line_seqs'])
    rng = ensure_rng(rng)
    visibility = np.ones((M, count), dtype=np.float32)
    visibility_cfg = visibility_config or {}
    if intermittency and str(visibility_mode).lower() == "markov":
        initial = visibility_cfg.get("initial_probabilities", {})
        transition = visibility_cfg.get("transition")
        visible_prob = float(initial.get("visible", 0.72))
        weak_prob = float(initial.get("weak", 0.18))
        visibility = np.stack([
            generate_markov_visibility(
                M, rng,
                visible_prob=visible_prob,
                weak_prob=weak_prob,
                transition=np.asarray(transition) if transition is not None else None,
                visible_range=tuple(visibility_cfg.get("visible_range", [0.7, 1.3])),
                weak_range=tuple(visibility_cfg.get("weak_range", [0.1, 0.3])),
                occluded_scale=float(visibility_cfg.get("occluded_scale", 0.0)),
            ) for _ in range(count)
        ], axis=1) if count else np.zeros((M, 0), dtype=np.float32)
    elif intermittency:
        visibility.fill(0.)
        for k in range(count):
            frame = 0
            while frame < M:
                end = min(M, frame + int(rng.integers(block_size[0], block_size[1] + 2)))
                if rng.random() < intermittency_on_prob:
                    visibility[frame:end, k] = rng.uniform(*intermittency_on_variation)
                elif offscale_as_on:
                    visibility[frame:end, k] = intermittency_offscale
                frame = end
    if intermittency and str(visibility_mode).lower() == "block_markov":
        for k in range(count):
            visibility[:, k] *= generate_markov_visibility(M, rng)
    target_env = generate_smooth_log_ar(M, rng)
    line_env = np.stack([generate_smooth_log_ar(M, rng) for _ in range(count)], axis=1) if count else np.zeros((M, 0))
    amplitude = np.asarray(base['base_amps'], dtype=np.float64)[None, :] * target_env[:, None] * line_env * visibility
    latent = [np.asarray(pair[0], dtype=np.float64) for pair in line_seqs]
    base_observed = [np.asarray(pair[1], dtype=np.float64) for pair in line_seqs]
    observed = []
    for track in base_observed:
        current = track.copy()
        if freq_shift and jitter_prob:
            current += rng.uniform(-jitter_range, jitter_range, M) * (rng.random(M) < jitter_prob)
        observed.append(np.clip(current, 0., n_freq - 1.))
    if base.get('prevent_crossing', True) and observed:
        observed = enforce_non_crossing_tracks(observed, (0., n_freq - 1.), base.get('min_track_gap', 1.0))
    clean = np.zeros(M * T, dtype=np.float64)
    for k, track in enumerate(observed):
        inst = np.repeat(track, T)
        phase = np.empty_like(inst)
        phase[0] = rng.uniform(0., 2. * np.pi)
        phase[1:] = phase[0] + 2. * np.pi * np.cumsum(inst[:-1] / fs)
        clean += np.repeat(amplitude[:, k], T) * np.cos(phase)
    lines = [SimLine(k, k, latent[k], observed[k], amplitude[:, k], amplitude[:, k], visibility[:, k]) for k in range(count)]
    mask_obs, mask_latent = build_line_targets(lines, M, n_freq)
    valid_mask = build_observability_valid_mask(mask_obs, mask_latent)
    signal_power = noise_power = measured_snr_db = None
    raw_wav = clean.astype(np.float32)
    if noise_type == 'white':
        signal_power = float(np.mean(clean.astype(np.float64) ** 2))
        noise_power = signal_power / max(10. ** (float(snr) / 10.), 1e-12)
        noise = generate_background_noise(clean.shape, noise_power, rng)
        spec = extract_spectrogram((clean + noise).astype(np.float32), fs, base['frame_length_ms'], base['frame_shift_ms'], n_freq)[:M, :n_freq]
        measured_snr_db = float(10. * np.log10(max(signal_power, 1e-12) / max(float(np.mean(noise ** 2)), 1e-12)))
    else:
        clean_spec = extract_spectrogram(raw_wav, fs, base['frame_length_ms'], base['frame_shift_ms'], n_freq)[:M, :n_freq]
        spec, _ = add_noise_jtc(clean_spec, snr, M, jtc_noise)
    output_label = mask_latent if label_from_base else mask_obs
    latent_tracks = np.stack([np.asarray(pair[0], dtype=np.float32) for pair in line_seqs], axis=0) if line_seqs else np.empty((0, M), dtype=np.float32)
    observed_tracks = np.stack([np.asarray(line.observed_frequency, dtype=np.float32) for line in lines], axis=0) if lines else np.empty((0, M), dtype=np.float32)
    latent_excursion = np.ptp(latent_tracks, axis=1) if latent_tracks.size else np.empty(0, dtype=np.float32)
    observed_excursion = np.ptp(observed_tracks, axis=1) if observed_tracks.size else np.empty(0, dtype=np.float32)
    def _min_gap(tracks):
        if len(tracks) < 2:
            return float("inf")
        ordered = sorted(tracks, key=lambda track: track[0])
        return float(min(np.min(second - first) for first, second in zip(ordered, ordered[1:])))
    unique_cluster_ids = sorted({int(value) for value in base.get('cluster_ids', []) if int(value) >= 0})
    cluster_sizes = [int(np.sum(np.asarray(base.get('cluster_ids', [])) == cluster_id)) for cluster_id in unique_cluster_ids]
    metadata = {'requested_snr_db': float(snr), 'measured_snr_db': measured_snr_db,
                'signal_power': signal_power, 'noise_power': noise_power, 'num_lines': count,
                'sample_rate': fs, 'frame_length_ms': base['frame_length_ms'], 'frame_shift_ms': base['frame_shift_ms'],
                'mask_obs': mask_obs, 'mask_latent': mask_latent, 'valid_mask': valid_mask,
                'is_noise_only': False, 'background_type': 'shared_white' if noise_type == 'white' else str(noise_type),
                'relation': base.get('sampled_relation', 'separated'), 'visibility_mean': float(visibility.mean()) if count else 0.,
                'latent_tracks': latent_tracks, 'observed_tracks': observed_tracks,
                'track_types': np.asarray(base.get('track_type_names', [])),
                'cluster_ids': np.asarray(base.get('cluster_ids', []), dtype=np.int64),
                'num_clusters': len(unique_cluster_ids),
                'cluster_sizes': np.asarray(cluster_sizes, dtype=np.int64),
                'num_clustered_lines': int(sum(cluster_sizes)),
                'latent_excursion': latent_excursion, 'observed_excursion': observed_excursion,
                'latent_min_gap': _min_gap(latent_tracks), 'observed_min_gap': _min_gap(observed_tracks),
                'crossing_detected_latent': not validate_non_crossing_tracks(latent_tracks, (0., n_freq - 1.), base.get('min_track_gap', 1.0)),
                'crossing_detected_observed': not validate_non_crossing_tracks(observed_tracks, (0., n_freq - 1.), base.get('min_track_gap', 1.0))}
    if return_wav:
        return (spec, output_label, raw_wav, fs, metadata) if return_metadata else (spec, output_label, raw_wav, fs)
    return (spec, output_label, metadata) if return_metadata else (spec, output_label)


def _generate_spec_v2(snr=-10, num_lines_type='S', intermittency=True, freq_shift=True, group=True,
                      strong_weak=True, block_size=[2, 5], intermittency_on_prob=.7,
                      intermittency_on_variation=[.7, 1.3], intermittency_offscale=.2, jitter_prob=.05,
                      jitter_range=2, n_freq=256, n_frames=150, res=1, noise_type='white', jtc_noise=None,
                      return_wav=False, return_metadata=False, sample_rate=DEFAULT_SIMULATION_CONFIG.sample_rate, frame_length_ms=1000,
                      frame_shift_ms=1000, variation_ranges=None, prevent_crossing=True,
                      min_track_gap=1.0, rng=None, scene_rng=None, render_rng=None,
                      track_types=None, cluster_config=None, amplitude_config=None, visibility_mode="markov",
                      visibility_config=None, max_scene_attempts=100, **kwargs):
    scene_rng = ensure_rng(scene_rng if scene_rng is not None else rng)
    render_rng = ensure_rng(render_rng if render_rng is not None else rng)
    last_error = None
    for scene_attempt in range(max(1, int(max_scene_attempts))):
        try:
            base = _generate_base_spec_v2(
                num_lines_type, group, strong_weak, n_freq, n_frames, res,
                sample_rate, frame_length_ms, frame_shift_ms,
                variation_ranges=variation_ranges,
                prevent_crossing=prevent_crossing,
                min_track_gap=min_track_gap, rng=scene_rng,
                track_types=track_types,
                cluster_config=cluster_config, amplitude_config=amplitude_config,
            )
            result = _render_spec_from_base_v2(
                base, snr, intermittency, freq_shift, block_size,
                intermittency_on_prob, intermittency_on_variation, intermittency_offscale,
                jitter_prob, jitter_range, noise_type, jtc_noise,
                return_wav=return_wav, return_metadata=return_metadata, rng=render_rng,
                visibility_mode=visibility_mode, visibility_config=visibility_config,
            )
            if return_metadata:
                result[-1]["scene_attempts"] = scene_attempt + 1
            return result
        except ValueError as exc:
            last_error = exc
    raise RuntimeError(
        f"failed to generate a valid scene/render after {max_scene_attempts} attempts: {last_error}"
    ) from last_error


# Public names now point at the P0-correct implementation.  Keeping the old
# definitions above allows old checkpoints/scripts to import the module while
# giving new callers a single, explicit simulation path.
generate_base_spec = _generate_base_spec_v2
render_spec_from_base = _render_spec_from_base_v2
generate_spec = _generate_spec_v2


def hann_noise_power_1hz(noise_frames, center_hz, sample_rate):
    """Integrate one-sided Hann periodograms over center ± 0.5 Hz."""
    frames = np.asarray(noise_frames, dtype=np.float64)
    centers = np.asarray(center_hz, dtype=np.float64)
    window = np.hanning(frames.shape[-1])
    fft_length = 16 * frames.shape[-1]
    hz = np.fft.rfftfreq(fft_length, 1 / sample_rate)
    bin_width = sample_rate / fft_length
    density = 2 * abs(np.fft.rfft(frames * window, n=fft_length))**2 / (sample_rate * np.sum(window**2))
    density[:, [0, -1]] *= .5
    widths = np.maximum(0, np.minimum(hz + bin_width / 2, centers[:, None] + .5)
                        - np.maximum(hz - bin_width / 2, centers[:, None] - .5))
    return (density * widths).sum(axis=1)


def generate_spec_v4_mainline(
    snr=-20,
    variant="A",
    seed=7777,
    split="train",
    scene_id=None,
    n_freq=256,
    n_frames=256,
    sample_rate=2000,
    frame_length_ms=1000,
    frame_shift_ms=1000,
    num_lines_type="L",
    track_types=None,
    variation_ranges=None,
    cluster_config=None,
    amplitude_config=None,
    fade_frames=(1, 2, 4),
    fade_db=(6.0, 12.0, 18.0),
    neighbor_spacing_hz=(1.0, 2.0, 4.0),
    neighbor_delta_db=12.0,
    background_boost_db=6.0,
    unknown_frame_range=None,
    max_scene_attempts=100,
    external_background=None,
    injected_tracks=None,
    frequency_origin_hz=0,
    dynamics_version="legacy_v4",
    motion_fade_fraction=0.5,
    motion_evidence=None,
    weak_line_snr_1hz_db=None,
    *,
    continuous_profile=None,
    component_output=None,
    controlled_tracks=None,
):
    """Generate one paired v4 scene variant with fixed additive background.

    A/B/C/D differ only in the target fade/off and optional close strong line.
    The white-noise waveform and scale are seeded by the scene, so A/B/C/D
    share the exact same background. H0 contains white noise only.
    controlled_tracks supplies absolute frame-center frequencies for deliberate
    interventions with a synthetic or external background. component_output
    carries the initial phases needed to vary frequency at fixed amplitude.
    """
    variant = str(variant).upper()
    if dynamics_version not in {"legacy_v4", "compact_motion_v1"}:
        raise ValueError(f"unknown dynamics version: {dynamics_version}")
    if not 0 <= motion_fade_fraction <= 1:
        raise ValueError("motion_fade_fraction must be in [0,1]")
    motion_evidence = dict(motion_evidence or {})
    transition_probability = float(motion_evidence.get('transition_probability', 0.0))
    independent_probability = float(motion_evidence.get('neighbor_independent_probability', 0.0))
    if not 0 <= transition_probability <= 1 or not 0 <= independent_probability <= 1:
        raise ValueError('motion-evidence probabilities must lie in [0,1]')
    side_policy = str(motion_evidence.get('neighbor_side', 'legacy'))
    background_type = str(motion_evidence.get('background_type', 'white'))
    if side_policy not in {'legacy', 'balanced'} or background_type not in {'white', 'colored', 'nonstationary', 'mixed'}:
        raise ValueError('unknown motion-evidence side or background')
    if variant not in {"A", "B", "C", "D", "H0"}:
        raise ValueError(f"unsupported v4 variant: {variant!r}")
    if frame_length_ms != 1000 or frame_shift_ms != 1000:
        raise ValueError("v4-mainline fixes the STFT at 1 s window and 1 s shift")
    if int(sample_rate) != 2000:
        raise ValueError("v4-mainline currently fixes sample_rate=2000 Hz")
    local_reference = continuous_profile is not None and continuous_profile.get("local_snr", False)
    if weak_line_snr_1hz_db is not None:
        if not np.isfinite(weak_line_snr_1hz_db) or background_boost_db != 0:
            raise ValueError("1 Hz weak-line calibration requires finite SNR and no background burst")
        if not local_reference and background_type != "white":
            raise ValueError("the wideband-to-1 Hz reference requires white noise")
    if continuous_profile is not None:
        ramp_frames = int(continuous_profile["ramp_frames"])
        event_bounds = continuous_profile["event_bounds"]
        if (ramp_frames < 1 or not 0 <= event_bounds[0] < event_bounds[1] <= n_frames
                or weak_line_snr_1hz_db is None):
            raise ValueError("continuous rendering requires interior event bounds, ramps and calibrated SNR")
        centers = (np.arange(n_frames) + .5) * sample_rate
        sample_positions = np.arange(n_frames * sample_rate) + .5

    def expand_frame_values(values):
        if continuous_profile is None:
            return np.repeat(values, frame_samples)
        return np.interp(sample_positions, centers, values)
    origin = int(frequency_origin_hz)
    if origin != frequency_origin_hz or origin < 0:
        raise ValueError('frequency origin must be a nonnegative integer on the 1Hz grid')
    if controlled_tracks is not None and injected_tracks is not None:
        raise ValueError("choose either controlled tracks or external injected tracks")
    if controlled_tracks is not None and origin + n_freq > int(sample_rate) // 2 + 1:
        raise ValueError("controlled frequency grid exceeds Nyquist")
    if origin and controlled_tracks is None and (external_background is None or injected_tracks is None):
        raise ValueError('a nonzero frequency origin requires explicit controlled or external injected tracks')

    seed = int(seed)
    if background_type == 'mixed':
        background_type = ('white', 'colored', 'nonstationary')[int(np.random.default_rng(seed + 919).integers(0, 3))]
    scene_rng = np.random.default_rng(seed + 101)
    amp_rng = np.random.default_rng(seed + 211)
    state_rng = np.random.default_rng(seed + 307)
    phase_rng = np.random.default_rng(seed + 401)
    noise_rng = np.random.default_rng(seed + 503)
    variation_ranges = variation_ranges or {
        "constant": (0.0, 0.0), "linear": (1.0, 3.0),
        "smooth_random_walk": (2.0, 5.0), "piecewise_linear": (2.0, 5.0),
        "low_rate_modulation": (2.0, 5.0),
    }
    cluster_config = cluster_config or {"enabled": True, "sample_probability": 0.5,
                                        "size_range": [2, 4], "spacing_hz_range": [2.0, 4.0],
                                        "shared_motion": True, "independent_drift_scale": 0.0}
    attempt_limit = max(1, int(max_scene_attempts))
    base = None
    last_scene_error = None
    for scene_attempt in range(attempt_limit):
        if injected_tracks is not None or controlled_tracks is not None:
            if injected_tracks is not None and external_background is None:
                raise ValueError('explicit injected tracks are reserved for measured-background external validation')
            values = injected_tracks if controlled_tracks is None else controlled_tracks
            supplied = [np.asarray(track, dtype=np.float64) for track in values]
            if not supplied or any(track.shape != (int(n_frames),) or not np.isfinite(track).all()
                                   or track.min() < origin+3 or track.max() >= origin+int(n_freq)-3 for track in supplied):
                raise ValueError('explicit tracks must be finite frame-wise frequencies inside the physical grid')
            base = {'line_seqs': [(None, track) for track in supplied],
                    'base_amps': np.full(len(supplied), .3),
                    'track_type_names': ['external_dynamic' if controlled_tracks is None else 'controlled'] * len(supplied)}
            break
        try:
            base = _generate_base_spec_v2(
                num_lines_type=num_lines_type, group=bool(cluster_config.get("enabled", True)),
                strong_weak=True, n_freq=int(n_freq), n_frames=int(n_frames), res=1,
                sample_rate=int(sample_rate), frame_length_ms=int(frame_length_ms),
                frame_shift_ms=int(frame_shift_ms), track_types=track_types,
                variation_ranges=variation_ranges, prevent_crossing=True, min_track_gap=1.0,
                rng=scene_rng, cluster_config=cluster_config, amplitude_config=amplitude_config,
                local_bump_version="legacy_v4" if dynamics_version == "legacy_v4" else "compact_v1",
            )
            break
        except InvalidSceneError as exc:
            last_scene_error = exc
    if base is None:
        raise RuntimeError(
            f"failed to generate a valid v4 scene after {attempt_limit} attempts: {last_scene_error}"
        ) from last_scene_error

    frame_samples = int(sample_rate * frame_length_ms / 1000)
    total_samples = int(n_frames) * frame_samples
    tracks = [np.asarray(pair[1], dtype=np.float64) for pair in base["line_seqs"]]
    n_lines = len(tracks)
    amplitudes = np.asarray(base["base_amps"], dtype=np.float64)[:, None] * np.stack(
        [generate_smooth_log_ar(int(n_frames), amp_rng, rho=0.995, sigma=0.035)
         for _ in range(n_lines)], axis=0
    ) if n_lines else np.empty((0, int(n_frames)), dtype=np.float64)
    target_idx = int(np.argmin(np.mean(amplitudes, axis=1))) if n_lines else -1
    transition_requested = transition_applied = False
    transition_attempts = 0
    if target_idx >= 0 and transition_probability:
        transition_rng = np.random.default_rng(seed + 701)
        transition_requested = bool(transition_rng.random() < transition_probability)
        if transition_requested:
            original = tracks[target_idx]
            for transition_attempts in range(1, 9):
                width = int(transition_rng.integers(32, 97))
                start = int(transition_rng.integers(0, max(1, int(n_frames)-width)))
                amplitude = float(transition_rng.uniform(2., 4.)) * (-1 if transition_rng.random() < .5 else 1)
                phase = np.clip((np.arange(int(n_frames))-start)/width, 0., 1.)
                proposed = original + amplitude * phase**2 * (3.-2.*phase)
                if proposed.min() < origin+3 or proposed.max() >= origin+int(n_freq)-3:
                    continue
                if any(np.any(np.abs(proposed-other) < 1.) or np.any(np.diff(np.sign(proposed-other)) != 0)
                       for j,other in enumerate(tracks) if j != target_idx):
                    continue
                tracks[target_idx] = proposed
                transition_applied = True
                break
    weak_start = weak_end = -1
    motion_fade_selected = False
    attenuation_db = 0.0
    if target_idx >= 0:
        length = int(state_rng.choice(np.asarray(fade_frames, dtype=np.int64)))
        length = min(max(1, length), max(1, int(n_frames) - 2))
        weak_start = int(state_rng.integers(1, max(2, int(n_frames) - length)))
        if dynamics_version == "compact_motion_v1":
            # A separate semantic stream keeps duration, attenuation and
            # neighbor/background pairing unchanged. Constant tracks remain.
            motion_rng = np.random.default_rng(seed + 607)
            if motion_rng.random() < motion_fade_fraction:
                moving = np.abs(np.diff(tracks[target_idx], prepend=tracks[target_idx][0])) > 1e-4
                candidates = [t for t in range(1, int(n_frames) - length)
                              if moving[t:t+length].any()]
                if candidates:
                    weak_start = int(motion_rng.choice(candidates))
                    motion_fade_selected = True
        weak_end = weak_start + length
        attenuation_db = float(state_rng.choice(np.asarray(fade_db, dtype=np.float64)))
        if continuous_profile is not None:
            lo, hi = event_bounds
            if hi - lo < length + 2 * ramp_frames:
                raise ValueError("weak plateau and ramps do not fit the event bounds")
            weak_start = int(state_rng.integers(lo + ramp_frames, hi - length - ramp_frames + 1))
            weak_end = weak_start + length
            motion_fade_selected = False

    source_waves = []
    initial_phases = []
    per_frame_power = []
    amplitude_envelopes = []
    reference_signal_power = 0.0
    weak_reference_power = None
    for line_idx, track in enumerate(tracks):
        inst_freq = expand_frame_values(track)
        phase = phase_rng.uniform(0.0, 2.0 * np.pi) + 2.0 * np.pi * np.cumsum(
            np.concatenate(([0.0], inst_freq[:-1])) / float(sample_rate)
        )
        amp = expand_frame_values(amplitudes[line_idx])
        reference_signal_power += float(np.mean((amp * np.cos(phase)) ** 2))
        if line_idx == target_idx:
            event = slice(weak_start * frame_samples, weak_end * frame_samples)
            weak_reference_power = float(np.mean((amp[event] * np.cos(phase[event])) ** 2)) * 10.0 ** (-attenuation_db / 10.0)
        if line_idx == target_idx and variant in {"B", "C", "D"} and continuous_profile is not None:
            start_sample, end_sample = weak_start * frame_samples, weak_end * frame_samples
            ramp = ramp_frames * frame_samples
            ramp_x = (np.arange(ramp) + .5) / ramp
            smooth = ramp_x**2 * (3 - 2 * ramp_x)
            gain = 0.0 if variant == "D" else 10.0 ** (-attenuation_db / 20.0)
            abrupt = bool(continuous_profile.get("abrupt", False))
            if not abrupt:
                amp[start_sample-ramp:start_sample] *= 1 - (1 - gain) * smooth
                amp[end_sample:end_sample+ramp] *= gain + (1 - gain) * smooth
            amp[start_sample:end_sample] *= gain
        elif line_idx == target_idx and variant in {"B", "C"}:
            start_sample, end_sample = weak_start * frame_samples, weak_end * frame_samples
            ramp = min(int(0.1 * sample_rate), frame_samples // 2)
            weak_gain = 10.0 ** (-attenuation_db / 20.0)
            gain = np.ones(total_samples, dtype=np.float64)
            gain[start_sample:end_sample] = weak_gain
            if ramp:
                gain[start_sample-ramp:start_sample] = np.linspace(1.0, weak_gain, ramp, endpoint=False)
                gain[end_sample:end_sample+ramp] = np.linspace(weak_gain, 1.0, ramp, endpoint=False)
            amp *= gain
        elif line_idx == target_idx and variant == "D":
            start_sample, end_sample = weak_start * frame_samples, weak_end * frame_samples
            ramp = min(int(0.1 * sample_rate), frame_samples // 2)
            amp[start_sample:end_sample] = 0.0
            if ramp:
                amp[start_sample-ramp:start_sample] *= np.linspace(1.0, 0.0, ramp, endpoint=False)
                amp[end_sample:end_sample+ramp] *= np.linspace(0.0, 1.0, ramp, endpoint=False)
        wave = amp * np.cos(phase)
        initial_phases.append(float(phase[0]))
        source_waves.append(wave)
        amplitude_envelopes.append(amp)
        per_frame_power.append(np.mean(wave.reshape(int(n_frames), frame_samples) ** 2, axis=1))

    neighbor_idx = -1
    neighbor_offset = 0.0
    neighbor_ratio = 0.0
    neighbor_independent_requested = neighbor_independent_applied = False
    neighbor_side_requested = None
    if variant == "C" and target_idx >= 0:
        target_track = tracks[target_idx]
        spacing = float(state_rng.choice(np.asarray(neighbor_spacing_hz, dtype=np.float64)))
        direction = 1.0 if float(np.max(target_track)) + spacing < origin+n_freq - 1 else -1.0
        if side_policy == 'balanced':
            neighbor_rng = np.random.default_rng(seed + 809)
            neighbor_side_requested = 1 if neighbor_rng.random() < .5 else -1
            allowed = lambda d: float(np.min(target_track+d*spacing)) >= origin and float(np.max(target_track+d*spacing)) < origin+n_freq-1
            direction = float(neighbor_side_requested if allowed(neighbor_side_requested) else -neighbor_side_requested)
            if not allowed(direction):raise ValueError('no legal side for close neighbor')
        neighbor_offset = direction * spacing
        neighbor_track = target_track + neighbor_offset
        if continuous_profile is not None and continuous_profile.get("crossing", False):
            middle = (weak_start + weak_end - 1) / 2
            progress = np.clip((np.arange(n_frames) - middle) / ((weak_end - weak_start) / 2), -1, 1)
            relative_offset = spacing * (1.5 * progress - .5 * progress**3)
            neighbor_track = target_track + direction * relative_offset
            if neighbor_track.min() < origin or neighbor_track.max() >= origin+n_freq-1:
                raise InvalidSceneError("crossing neighbor would leave the physical grid")
        elif independent_probability:
            neighbor_rng = np.random.default_rng(seed + 811)
            neighbor_independent_requested = bool(neighbor_rng.random() < independent_probability)
            if neighbor_independent_requested:
                relative_change = float(neighbor_rng.uniform(-1.5, 1.5))
                proposed = neighbor_track + np.linspace(0., relative_change, int(n_frames))
                if proposed.min() >= origin and proposed.max() < origin+n_freq-1:
                    neighbor_track = proposed
                    neighbor_independent_applied = True
        inst_freq = expand_frame_values(neighbor_track)
        phase = phase_rng.uniform(0.0, 2.0 * np.pi) + 2.0 * np.pi * np.cumsum(
            np.concatenate(([0.0], inst_freq[:-1])) / float(sample_rate)
        )
        neighbor_amp = amplitudes[target_idx] * 10.0 ** (float(neighbor_delta_db) / 20.0)
        if continuous_profile is not None:
            plateau = slice(weak_start * frame_samples, weak_end * frame_samples)
            unit_wave = expand_frame_values(amplitudes[target_idx]) * np.cos(phase)
            ratio = np.mean(source_waves[target_idx][plateau] ** 2) / np.mean(unit_wave[plateau] ** 2)
            neighbor_amp = amplitudes[target_idx] * np.sqrt(ratio) * 10 ** (float(neighbor_delta_db) / 20)
        neighbor_envelope = expand_frame_values(neighbor_amp)
        neighbor_wave = neighbor_envelope * np.cos(phase)
        initial_phases.append(float(phase[0]))
        neighbor_idx = len(source_waves)
        source_waves.append(neighbor_wave)
        amplitude_envelopes.append(neighbor_envelope)
        per_frame_power.append(np.mean(neighbor_wave.reshape(int(n_frames), frame_samples) ** 2, axis=1))
        tracks.append(neighbor_track)
        amplitudes = np.concatenate([amplitudes, neighbor_amp[None, :]], axis=0)

    base_power = reference_signal_power
    if base_power <= 1e-12:
        base_power = float(np.sum(np.mean(amplitudes[:n_lines] ** 2, axis=1)) / 2.0) if n_lines else 1.0
    noise_power = base_power / max(10.0 ** (float(snr) / 10.0), 1e-12)
    if external_background is None:
        noise = generate_background_noise(total_samples, noise_power, noise_rng).astype(np.float64)
        if background_type != 'white':
            from scipy.signal import lfilter
            noise = lfilter([1.], [1., -.85], noise)
            if background_type == 'nonstationary':
                background_rng = np.random.default_rng(seed + 907)
                phase = float(background_rng.uniform(0., 2.*np.pi))
                envelope = 10. ** ((3. * np.sin(np.linspace(0., 2.*np.pi, total_samples, endpoint=False) + phase)) / 20.)
                noise *= envelope
            noise *= np.sqrt(noise_power / np.mean(noise**2))
    else:
        noise = np.asarray(external_background, dtype=np.float64)
        if noise.shape != (total_samples,) or not np.isfinite(noise).all() or np.mean(noise**2) <= 0:
            raise ValueError('measured background must be a decoded finite 2000 Hz waveform of the exact scene duration')
        noise = noise * np.sqrt(noise_power / np.mean(noise**2))
    if weak_line_snr_1hz_db is not None:
        if weak_reference_power is None or weak_reference_power <= 0:
            raise ValueError('1 Hz weak-line calibration requires a nonzero target')
        event = slice(weak_start * frame_samples, weak_end * frame_samples)
        if local_reference:
            event_noise_power = float(np.mean(hann_noise_power_1hz(
                noise[event].reshape(-1, frame_samples), tracks[target_idx][weak_start:weak_end], sample_rate)))
        else:
            event_noise_power = float(np.mean(noise[event] ** 2)) / (sample_rate / 2.0)
        if event_noise_power <= 0:
            raise ValueError('1 Hz weak-line calibration requires event noise power')
        target_ratio = 10.0 ** (float(weak_line_snr_1hz_db) / 10.0)
        if local_reference:
            noise *= np.sqrt(weak_reference_power / target_ratio / event_noise_power)
        else:
            # Keep the original operation order for exact legacy replay.
            noise *= np.sqrt((weak_reference_power * (sample_rate / 2.0) / target_ratio)
                             / float(np.mean(noise[event] ** 2)))
        noise_power = float(np.mean(noise ** 2))
    background_gain = np.ones(total_samples, dtype=np.float64)
    if target_idx >= 0 and float(background_boost_db) > 0.0:
        start_sample, end_sample = weak_start * frame_samples, weak_end * frame_samples
        gain = 10.0 ** (float(background_boost_db) / 20.0)
        ramp = min(int(0.1 * sample_rate), frame_samples // 2)
        background_gain[start_sample:end_sample] = gain
        if ramp:
            background_gain[start_sample-ramp:start_sample] = np.linspace(1.0, gain, ramp, endpoint=False)
            background_gain[end_sample:end_sample+ramp] = np.linspace(gain, 1.0, ramp, endpoint=False)
    noise *= background_gain
    if variant == "H0":
        clean = np.zeros(total_samples, dtype=np.float64)
    else:
        clean = np.sum(np.stack(source_waves, axis=0), axis=0) if source_waves else np.zeros(total_samples)
    spec = extract_spectrogram((clean + noise).astype(np.float32), int(sample_rate),
                               int(frame_length_ms), int(frame_shift_ms), origin+int(n_freq))[:int(n_frames), origin:origin+int(n_freq)]

    label = np.zeros((int(n_frames), int(n_freq)), dtype=np.float32)
    mask_latent = np.zeros_like(label)
    weak_mask = np.zeros_like(label, dtype=bool)
    unknown_mask = np.zeros_like(label, dtype=bool)
    boundary_mask = np.zeros_like(label, dtype=bool)
    line_tracks = []
    for line_idx, track in enumerate(tracks):
        bins = np.floor(track-origin).astype(np.int64)
        bins = np.clip(bins, 0, int(n_freq) - 1)
        mask_latent[np.arange(int(n_frames)), bins] = 1.0
        active = np.ones(int(n_frames), dtype=bool)
        weak = np.zeros(int(n_frames), dtype=bool)
        true_off = np.zeros(int(n_frames), dtype=bool)
        boundary = np.zeros(int(n_frames), dtype=bool)
        if line_idx == target_idx and variant in {"B", "C"}:
            weak[weak_start:weak_end] = True
            weak_mask[weak, bins[weak]] = True
        if line_idx == target_idx and variant == "D":
            active[weak_start:weak_end] = False
            true_off[weak_start:weak_end] = True
            boundary_width = ramp_frames if continuous_profile is not None else 1
            boundary[max(0, weak_start-boundary_width):weak_start] = True
            boundary[weak_end:min(n_frames, weak_end+boundary_width)] = True
            boundary_mask[np.flatnonzero(boundary), bins[np.flatnonzero(boundary)]] = True
        unknown = np.zeros(int(n_frames), dtype=bool)
        if line_idx == target_idx and unknown_frame_range is not None:
            start, end = map(int, unknown_frame_range)
            unknown[max(0, start):min(int(n_frames), end)] = True
            unknown_mask[np.flatnonzero(unknown), bins[np.flatnonzero(unknown)]] = True
        label_active = active & ~unknown
        if line_idx == target_idx and variant == "D":
            label_active &= ~boundary
        label[label_active, bins[label_active]] = 1.0
        power = np.asarray(per_frame_power[line_idx]) if line_idx < len(per_frame_power) else np.zeros(int(n_frames))
        sample_amp = amplitude_envelopes[line_idx].reshape(int(n_frames), frame_samples)
        frame_amp = np.sqrt(np.mean(sample_amp ** 2, axis=1))
        base_amp = np.asarray(amplitudes[line_idx], dtype=np.float64)
        if continuous_profile is not None:
            unattenuated = expand_frame_values(base_amp).reshape(n_frames, frame_samples)
            base_amp = np.sqrt(np.mean(unattenuated**2, axis=1))
        fade_gain = frame_amp / np.maximum(base_amp, 1e-12)
        frame_noise = np.mean(noise.reshape(int(n_frames), frame_samples) ** 2, axis=1)
        local_snr = 10.0 * np.log10(np.maximum(power, 1e-12) / np.maximum(frame_noise, 1e-12))
        line_tracks.append({
            "component_id": int(line_idx),
            "role": "target" if line_idx == target_idx else ("background_neighbor" if line_idx == neighbor_idx else "line"),
            "f_emit_hz": np.asarray(track, dtype=np.float32),
            "amplitude": np.asarray(frame_amp, dtype=np.float32),
            "base_amplitude": np.asarray(base_amp, dtype=np.float32),
            "fade_gain": np.asarray(fade_gain, dtype=np.float32),
            "active": active,
            "weak": weak,
            "fade": weak.copy(),
            "true_off": true_off,
            "unknown": unknown,
            "boundary": boundary,
            "weak_snr_db": np.asarray(local_snr, dtype=np.float32),
            "activity_coverage": active.astype(np.float32),
            "active_fraction": float(active.mean()),
            "neighbor_group_id": int(target_idx if variant == "C" and line_idx in (target_idx, neighbor_idx) else -1),
            "near_strong": bool(variant == "C" and line_idx in (target_idx, neighbor_idx)),
            "neighbor_strength_ratio": float(10.0 ** ((float(neighbor_delta_db) + attenuation_db) / 20.0)) if variant == "C" and line_idx in (target_idx, neighbor_idx) else 0.0,
        })
    valid_mask = np.ones_like(label, dtype=np.float32)
    valid_mask[boundary_mask | unknown_mask] = 0.0
    # Any known positive from another component keeps positive supervision.
    valid_mask[label > 0.5] = 1.0
    if variant == "H0":
        label.fill(0.0)
        mask_latent.fill(0.0)
        valid_mask.fill(1.0)
        line_tracks = []

    target_power = float(np.mean(source_waves[target_idx] ** 2)) if target_idx >= 0 and variant != "H0" else 0.0
    neighbor_power = float(np.mean(source_waves[neighbor_idx] ** 2)) if neighbor_idx >= 0 and variant != "H0" else 0.0
    metadata = {
        "scene_id": str(scene_id if scene_id is not None else f"{split}:{seed}"),
        "pair_id": str(scene_id if scene_id is not None else f"{split}:{seed}"),
        "sample_id": f"{scene_id if scene_id is not None else f'{split}:{seed}'}:{variant}",
        "split": str(split), "variant": variant,
        "dynamics_version": dynamics_version,
        "motion_fade_selected": motion_fade_selected,
        "background_recording_id": f"{background_type}:{split}:{seed + 503}" if external_background is None else 'external:specified_by_caller',
        "noise_seed": int(seed + 503) if external_background is None else None, "seed": int(seed),
        "sample_rate": int(sample_rate), "frame_length_ms": int(frame_length_ms),
        "frame_shift_ms": int(frame_shift_ms), "frequency_bin_rule": "floor_hz" if origin==0 else "floor_hz_minus_origin",
        "frequency_origin_hz": origin, "frequency_resolution_hz": 1.0,
        "requested_snr_db": float(snr), "snr": float(snr),
        "measured_snr_db": float(10.0 * np.log10(max(base_power, 1e-12) / max(float(np.mean(noise ** 2)), 1e-12))),
        "track_types": list(base["track_type_names"]), "track_type": list(base["track_type_names"]),
        "line_tracks": line_tracks, "weak_mask": weak_mask,
        "unknown_mask": unknown_mask, "boundary_mask": boundary_mask,
        "mask_obs": label.copy(), "mask_latent": mask_latent,
        "valid_mask": valid_mask, "target_component_id": None if variant == "H0" else int(target_idx),
        "target_power": target_power, "neighbor_power": neighbor_power,
        "background_power": float(np.mean(noise ** 2)), "noise_power": float(noise_power),
        "background_boost_db": float(background_boost_db) if target_idx >= 0 else 0.0,
        "background_boost_mask": np.isclose(background_gain.reshape(int(n_frames), frame_samples).mean(axis=1), 1.0, atol=1e-6) == 0,
        "target_neighbor_delta_db": float(10.0 * np.log10(max(neighbor_power, 1e-12) / max(target_power, 1e-12))) if neighbor_power else None,
        "num_lines": len(line_tracks), "is_noise_only": variant == "H0",
        "fade_start_frame": int(weak_start), "fade_end_frame": int(weak_end),
        "fade_frames": int(weak_end - weak_start) if weak_start >= 0 else 0,
        "fade_db": float(attenuation_db) if variant in {"B", "C"} else 0.0,
        "neighbor_spacing_hz": float(abs(neighbor_offset)),
        "sample_envelope": {"amplitude_mode": "piecewise_frame_constant", "frequency_mode": "piecewise_frame_constant", "transition_ramp_ms": 100},
        "base_signal_power": base_power,
        "scene_attempts": scene_attempt + 1,
    }
    if motion_evidence:
        metadata['motion_evidence'] = {'transition_requested':transition_requested, 'transition_applied':transition_applied,
            'transition_attempts':transition_attempts, 'neighbor_side_requested':neighbor_side_requested,
            'neighbor_independent_requested':neighbor_independent_requested, 'neighbor_independent_applied':neighbor_independent_applied,
            'background_type':background_type}
    if weak_line_snr_1hz_db is not None:
        metadata['weak_reference_snr_1hz_db'] = float(weak_line_snr_1hz_db)
        metadata['weak_reference_power'] = weak_reference_power
        if local_reference:
            metadata['weak_snr_reference'] = 'hann_psd_centered_1hz'
    if continuous_profile is not None:
        metadata["sample_envelope"] = {
            "amplitude_mode": "linear_frame_center_interpolation",
            "frequency_mode": "linear_frame_center_interpolation",
            "transition_ramp_ms": 0 if continuous_profile.get("abrupt", False) else ramp_frames * 1000,
            "abrupt_stress": bool(continuous_profile.get("abrupt", False)),
            "neighbor_delta_reference": "weak_plateau",
            "crossing": bool(continuous_profile.get("crossing", False)),
        }
        if neighbor_idx >= 0:
            metadata["line_tracks"][target_idx]["neighbor_strength_ratio"] = 10 ** (float(neighbor_delta_db) / 20)
            metadata["line_tracks"][neighbor_idx]["neighbor_strength_ratio"] = 10 ** (float(neighbor_delta_db) / 20)
    if component_output is not None:
        component_output.update(waves=source_waves if variant != "H0" else [],
                                initial_phases=initial_phases if variant != "H0" else [],
                                envelopes=amplitude_envelopes if variant != "H0" else [],
                                background=noise, mixture=(clean + noise).astype(np.float32))
    return spec.astype(np.float32), label, metadata


def generate_structured_noise_only_spec(
    n_freq=256, n_frames=150, res=1, noise_type='white', jtc_noise=None,
    structured_ratio=.5, sample_rate=DEFAULT_SIMULATION_CONFIG.sample_rate,
    frame_length_ms=DEFAULT_SIMULATION_CONFIG.frame_length_ms, frame_shift_ms=DEFAULT_SIMULATION_CONFIG.frame_shift_ms,
    rng=None, return_wav=False, return_metadata=False,
):
    """Generate H0 with the same background path as H1 plus structured artifacts."""
    rng = ensure_rng(rng)
    fs = int(sample_rate)
    samples = int(n_frames * fs * frame_length_ms / 1000. * res)
    noise_power, background_meta = sample_background_power(rng)
    wav = generate_background_noise(samples, noise_power, rng).astype(np.float32)
    background_type = 'white'
    if rng.random() < float(structured_ratio):
        background_type = str(rng.choice(['structured_tonal', 'structured_drift', 'structured_transient']))
        t = np.arange(samples, dtype=np.float64) / fs
        if background_type == 'structured_tonal':
            wav += .35 * np.sin(2. * np.pi * float(rng.uniform(20., n_freq - 2.)) * t).astype(np.float32)
        elif background_type == 'structured_drift':
            drift = np.linspace(20., n_freq - 2., samples)
            wav += .25 * np.sin(2. * np.pi * np.cumsum(drift / fs)).astype(np.float32)
        else:
            start = int(rng.integers(0, max(1, samples - fs)))
            wav[start:start + min(fs, samples - start)] += rng.normal(0., 2., min(fs, samples - start)).astype(np.float32)
    if noise_type != 'white' and jtc_noise is not None:
        total_frames, total_freq = jtc_noise.shape
        start_t = int(rng.integers(0, max(1, total_frames - n_frames + 1)))
        start_f = int(rng.integers(0, max(1, total_freq - n_freq + 1)))
        spec = jtc_noise[start_t:start_t + n_frames, start_f:start_f + n_freq].astype(np.float32)
        background_type = 'jtc_noise'
    else:
        spec = extract_spectrogram(wav, fs, frame_length_ms, frame_shift_ms, n_freq)[:n_frames, :n_freq].astype(np.float32)
    label = np.zeros_like(spec, dtype=np.float32)
    metadata = {'requested_snr_db': None, 'measured_snr_db': None, 'signal_power': None,
                'noise_power': float(np.mean(wav.astype(np.float64) ** 2)), 'num_lines': 0,
                'num_clusters': 0, 'cluster_sizes': np.empty(0, dtype=np.int64),
                'num_clustered_lines': 0,
                'sample_rate': fs, 'frame_length_ms': frame_length_ms, 'frame_shift_ms': frame_shift_ms,
                'mask_obs': label.copy(), 'mask_latent': label.copy(), 'valid_mask': np.ones_like(label),
                'is_noise_only': True, 'background_type': background_type,
                'background_power': float(noise_power), 'background_rms': float(np.sqrt(noise_power)),
                'background_scale_source': 'matched_h1_prior', **background_meta}
    if return_wav:
        return (spec, label, wav, fs, metadata) if return_metadata else (spec, label, wav, fs)
    return (spec, label, metadata) if return_metadata else (spec, label)


def main() -> None:
    args = _parse_generate_cli_args()
    spec_dir = Path(args.spec_dir)
    wav_dir = Path(args.wav_dir)
    freq_log = Path(args.freq_log) if args.freq_log else wav_dir / "freq_positions.log"
    spec_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)
    freq_log.parent.mkdir(parents=True, exist_ok=True)

    jtc_noise = _load_jtc_noise(args.jtc_noise)
    if args.noise_type == "jtc" and jtc_noise is None:
        raise ValueError("noise_type=jtc requires --jtc-noise to be set.")

    target_samples = args.num_samples if args.max_samples is None else min(args.num_samples, args.max_samples)
    if target_samples <= 0:
        raise ValueError("target sample count must be > 0.")
    max_attempts = args.max_attempts if args.max_attempts is not None else max(target_samples * 20, target_samples)

    seed_rng = np.random.default_rng(args.seed)
    generated = 0
    attempts = 0
    with open(freq_log, "w", encoding="utf-8") as f_log:
        while generated < target_samples and attempts < max_attempts:
            attempts += 1
            if args.seed is not None:
                sample_seed = int(seed_rng.integers(0, 2**31 - 1))
                random.seed(sample_seed)
                np.random.seed(sample_seed)
                torch.manual_seed(sample_seed)

            spec, label, raw_wav, sample_rate = generate_spec(
                snr=args.snr,
                num_lines_type=args.num_lines_type,
                intermittency=args.intermittency,
                freq_shift=args.freq_shift,
                group=args.group,
                strong_weak=args.strong_weak,
                block_size=list(args.block_size),
                intermittency_on_prob=args.intermittency_on_prob,
                intermittency_on_variation=list(args.intermittency_on_variation),
                intermittency_offscale=args.intermittency_offscale,
                jitter_prob=args.jitter_prob,
                jitter_range=args.jitter_range,
                n_freq=args.n_freq,
                n_frames=args.n_frames,
                res=args.res,
                noise_type=args.noise_type,
                jtc_noise=jtc_noise,
                return_wav=True,
            )

            freq_positions = _extract_freq_positions_from_label(label)
            if args.max_roots is not None and len(freq_positions) > args.max_roots:
                continue

            out_idx = args.start_index + generated
            spec_path = spec_dir / f"{args.prefix}_spec_{out_idx:06d}.png"
            wav_path = wav_dir / f"{args.prefix}_raw_{out_idx:06d}.wav"
            _save_spec_png(spec, spec_path)
            sf.write(str(wav_path), raw_wav.astype(np.float32), samplerate=sample_rate, subtype="FLOAT")
            log_line = f"{wav_path.name}"
            if freq_positions:
                log_line += " " + " ".join(str(v) for v in freq_positions)
            f_log.write(log_line + "\n")
            generated += 1

    print(
        f"Generated {generated}/{target_samples} samples. "
        f"spec_dir={spec_dir} wav_dir={wav_dir} freq_log={freq_log} attempts={attempts}/{max_attempts}"
    )


if __name__ == "__main__":
    main()
