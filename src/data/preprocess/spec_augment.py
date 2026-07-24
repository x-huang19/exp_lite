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
    DEFAULT_TRACK_TYPES,
    choose_track_type,
    generate_markov_visibility,
    generate_smooth_log_ar,
    generate_stateful_track,
    enforce_non_crossing_tracks,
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

def generate_amp_weights(total_lines: int, rng: Optional[np.random.Generator] = None) -> list[float]:
    """
    根据特定逻辑生成线谱的幅值权重列表。
    1. 如果 total_lines <= 3，所有线谱的幅值在 [0.5, 1.0] 之间随机。
    2. 如果 total_lines > 3:
       - 随机选择 1 或 2 条线谱作为“极端弱线谱”，幅值设为 0.1。
       - 从剩余线谱中随机选择 1 条作为“强线谱”，幅值设为 1.0。
       - 其他所有线谱的幅值仍在 [0.5, 1.0] 之间随机。

    Args:
        total_lines (int): 总的线谱数量。

    Returns:
        list[float]: 生成的幅值权重列表。
    """
    rng = ensure_rng(rng)
    # 当线谱数量不足以应用复杂逻辑时，使用原始逻辑
    if total_lines <= 2:
        return [round(float(rng.uniform(0.5, 1)), 2) for _ in range(total_lines)]

    # --- 主要逻辑：total_lines > 3 ---
    # 1. 初始化所有线谱的索引
    all_indices = list(range(total_lines))
    
    # 2. 随机选出 1-2 条作为“极端弱线谱”
    num_weak_lines = 1
    weak_indices = rng.choice(all_indices, size=num_weak_lines, replace=False).tolist()
    
    # 3. 从剩余的索引中，选出1条作为“强线谱”
    available_for_strong = [i for i in all_indices if i not in weak_indices]
    strong_index = int(rng.choice(available_for_strong))
    
    # 4. 生成最终的幅值列表
    amp_weights = []
    for i in range(total_lines):
        if i in weak_indices:
            # 这是极端弱线谱
            amp_weights.append(0.25)
        elif i == strong_index:
            # 这是强线谱
            amp_weights.append(1.0)
        else:
            # 这是普通线谱，使用现有逻辑
            weight = round(float(rng.uniform(0.6, 1)), 2)
            amp_weights.append(weight)

    return amp_weights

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
    prevent_crossing=True, min_track_gap=1.0, rng=None,
):
    """Create a scene with explicit latent/observed track semantics."""
    M, fs = int(n_frames), int(sample_rate)
    T = int(round(fs * frame_length_ms / 1000.0)) * int(res)
    rng = ensure_rng(rng)
    config = ({1: int(rng.integers(1, 3)), 2: int(rng.integers(1, 3))} if num_lines_type == 'S'
              else {1: int(rng.integers(4, 7)), 2: int(rng.integers(1, 4))})
    points, intervals = [], []
    for kind, count in config.items():
        for _ in range(count):
            start = int(rng.integers(10, max(11, n_freq - 4)))
            end = min(n_freq - 1, start + 5)
            intervals.append((start, end))
            if kind == 1:
                points.append(float(rng.uniform(start, end)))
    if group and float(rng.random()) < .5:
        size = int(rng.integers(2, 5))
        start = int(rng.integers(10, max(11, n_freq - size * 3)))
        points.extend(rng.choice(list(range(start, start + size * 3 + 1, 3)), size, replace=False).tolist())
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
    for point in points:
        track_type = choose_track_type(rng, track_cfg)
        latent = generate_stateful_track(M, point, (2., n_freq - 2.), rng, track_type,
                                         variation_range=variation_cfg.get(track_type))
        line_seqs.append((latent, latent.copy()))
    for _ in range(config.get(2, 0)):
        low, high = intervals[int(rng.integers(0, len(intervals)))] if intervals else (10, n_freq - 5)
        track_type = choose_track_type(rng, track_cfg)
        latent = generate_stateful_track(M, rng.uniform(low, high), (2., n_freq - 2.), rng, track_type,
                                         variation_range=variation_cfg.get(track_type))
        line_seqs.append((latent, latent.copy()))
    if prevent_crossing and line_seqs:
        ordered = enforce_non_crossing_tracks([pair[0] for pair in line_seqs], (2., n_freq - 2.), min_track_gap)
        line_seqs = [(latent, latent.copy()) for latent in ordered]
    amps = generate_amp_weights(len(line_seqs), rng) if strong_weak else [float(rng.uniform(.5, 1.)) for _ in line_seqs]
    latent_mask = np.zeros((M, n_freq), dtype=np.float32)
    for latent, _ in line_seqs:
        for frame, frequency in enumerate(latent):
            latent_mask[frame, min(max(int(np.floor(frequency)), 0), n_freq - 1)] = 1.
    return {'M': M, 'T': T, 'fs': fs, 'n_freq': n_freq, 'n_frames': M,
            'frame_length_ms': frame_length_ms, 'frame_shift_ms': frame_shift_ms,
            'line_seqs': line_seqs, 'base_amps': amps, 'label_template': latent_mask,
            'sampled_relation': relation, 'track_types': track_cfg,
            'variation_ranges': variation_cfg, 'prevent_crossing': bool(prevent_crossing),
            'min_track_gap': float(min_track_gap)}


def _render_spec_from_base_v2(
    base, snr=-10, intermittency=True, freq_shift=True, block_size=[2, 5],
    intermittency_on_prob=.7, intermittency_on_variation=[.7, 1.3], intermittency_offscale=.2,
    jitter_prob=.05, jitter_range=2, noise_type='white', jtc_noise=None,
    label_from_base=False, offscale_as_on=False, return_wav=False, return_metadata=False, rng=None,
):
    M, T, fs, n_freq = base['M'], base['T'], base['fs'], base['n_freq']
    line_seqs, count = base['line_seqs'], len(base['line_seqs'])
    rng = ensure_rng(rng)
    visibility = np.ones((M, count), dtype=np.float32)
    if intermittency:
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
    if intermittency:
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
    metadata = {'requested_snr_db': float(snr), 'measured_snr_db': measured_snr_db,
                'signal_power': signal_power, 'noise_power': noise_power, 'num_lines': count,
                'sample_rate': fs, 'frame_length_ms': base['frame_length_ms'], 'frame_shift_ms': base['frame_shift_ms'],
                'mask_obs': mask_obs, 'mask_latent': mask_latent, 'valid_mask': valid_mask,
                'is_noise_only': False, 'background_type': 'shared_white' if noise_type == 'white' else str(noise_type),
                'relation': base.get('sampled_relation', 'separated'), 'visibility_mean': float(visibility.mean()) if count else 0.}
    if return_wav:
        return (spec, output_label, raw_wav, fs, metadata) if return_metadata else (spec, output_label, raw_wav, fs)
    return (spec, output_label, metadata) if return_metadata else (spec, output_label)


def _generate_spec_v2(snr=-10, num_lines_type='S', intermittency=True, freq_shift=True, group=True,
                      strong_weak=True, block_size=[2, 5], intermittency_on_prob=.7,
                      intermittency_on_variation=[.7, 1.3], intermittency_offscale=.2, jitter_prob=.05,
                      jitter_range=2, n_freq=256, n_frames=150, res=1, noise_type='white', jtc_noise=None,
                      return_wav=False, return_metadata=False, sample_rate=DEFAULT_SIMULATION_CONFIG.sample_rate, frame_length_ms=1000,
                      frame_shift_ms=1000, variation_ranges=None, prevent_crossing=True,
                      min_track_gap=1.0, rng=None, **kwargs):
    base = _generate_base_spec_v2(num_lines_type, group, strong_weak, n_freq, n_frames, res,
                                  sample_rate, frame_length_ms, frame_shift_ms,
                                  variation_ranges=variation_ranges,
                                  prevent_crossing=prevent_crossing,
                                  min_track_gap=min_track_gap, rng=rng)
    return _render_spec_from_base_v2(base, snr, intermittency, freq_shift, block_size,
                                     intermittency_on_prob, intermittency_on_variation, intermittency_offscale,
                                     jitter_prob, jitter_range, noise_type, jtc_noise,
                                     return_wav=return_wav, return_metadata=return_metadata, rng=rng)


# Public names now point at the P0-correct implementation.  Keeping the old
# definitions above allows old checkpoints/scripts to import the module while
# giving new callers a single, explicit simulation path.
generate_base_spec = _generate_base_spec_v2
render_spec_from_base = _render_spec_from_base_v2
generate_spec = _generate_spec_v2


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
