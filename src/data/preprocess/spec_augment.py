import random
from typing import List, Tuple, Optional
import scipy
import torch
import numpy as np
from torch import Tensor
from src.data.preprocess.base import Preprocessor
from src.data.preprocess.augment import AugmentWrapper, Augmenter
from src.data.training_batch import SpecLineDataSample, SpecLineDataBatch
import torchaudio

def extract_spectrogram(y, sr):

    y = torch.from_numpy(y).view(1,-1)
    stft_power_log = torchaudio.compliance.kaldi.spectrogram(y,
                                                   sample_frequency=sr,
                                                   frame_length=1000, # 帧长为时间计数，单位毫秒
                                                   frame_shift=1000, # 帧移动为时间计数，单位毫秒
                                                   round_to_power_of_two=False, # 避免基2-fft，直接使用dft
                                                   preemphasis_coefficient=0.0, # 移除预加重操作
                                                   remove_dc_offset=False, # 移除去直流操作
                                                   dither=0.0, # 移除加噪操作
                                                   raw_energy=True,
                                                   energy_floor=0.0,
                                                   window_type="hanning")
    stft_power = torch.exp(stft_power_log)
    stft = torch.sqrt(stft_power).numpy()
    return stft

def generate_amp_weights(total_lines: int) -> list[float]:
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
    # 当线谱数量不足以应用复杂逻辑时，使用原始逻辑
    if total_lines <= 2:
        return [round(random.uniform(0.5, 1), 2) for _ in range(total_lines)]

    # --- 主要逻辑：total_lines > 3 ---
    # 1. 初始化所有线谱的索引
    all_indices = list(range(total_lines))
    
    # 2. 随机选出 1-2 条作为“极端弱线谱”
    num_weak_lines = 1
    weak_indices = random.sample(all_indices, num_weak_lines)
    
    # 3. 从剩余的索引中，选出1条作为“强线谱”
    available_for_strong = [i for i in all_indices if i not in weak_indices]
    strong_index = random.choice(available_for_strong)
    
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
            weight = round(random.uniform(0.6, 1), 2)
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
                  noise_type : str = 'white',
                  jtc_noise = None
                  ):
    
    M = n_frames
    fs = 2000
    T = fs * res
    
    if num_lines_type == 'S':
        num_lines_conf = {1: random.randint(1, 4), 2: random.randint(1, 2), 5: 0}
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
                    # freq_lists.append(random.randint(start_freq, end_freq))
                    freq_lists.append(round(random.uniform(start_freq, end_freq), 1))

        freq_intervals_conf[line_type] = freq_intervals
        freq_list[line_type] = freq_lists 

    # 成簇      
    if group:
        nums_group = random.randint(2, 4)
        create = False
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

    freqs = {t: [] for t in [1,2]}
    freq_list_type1 = freq_list[1]
    for k in range(len(freq_list_type1)):
        f = freq_list_type1[k]
        freqs[1].append((np.full(M, f), np.full(M, f))) # 生成恒定频率序列
        # print("k1: %s"%(f))
    
    # # 类型2：生成线性变化频率信号
    k2 = num_lines_conf.get(2)
    for k in range(k2):
        freq_start, freq_end = freq_intervals_conf[2][k]
        f_start = np.random.uniform(freq_start, freq_end)  # 随机起始频率
        f_end= np.random.uniform(freq_start, min(freq_end, freq_start + 4))  # 随机结束频率(大于起始频率)
        freqs[2].append((np.linspace(f_start, f_end, M), np.linspace(f_start, f_end, M)))  # 生成线性变化频率序列

    freq_dict = freqs
    all_freqs = []
    for type_key in sorted(freq_dict.keys()):
        all_freqs.extend(freq_dict[type_key])
    K = len(all_freqs)  # 总频率线数量

    # aug1 强弱线谱
    total_lines = sum([len(v) for v in freq_list.values()]) + num_lines_conf[2]
    if strong_weak: # 强制强弱线谱
        base_amps = generate_amp_weights(total_lines)
    else:
        base_amps = [round(random.uniform(0.5, 1), 2) for _ in range(total_lines)]

    t = np.arange(T)  # 时间序列
    an = np.tile(base_amps, (M, 1))

    # aug2 幅度中断和幅度扰动
    if intermittency:

        for k in range(K):
            frame_idx = 0
            while frame_idx < M:
                # 决定块的状态和大小
                is_on = np.random.random() < intermittency_on_prob
                block_length = random.randint(block_size[0], block_size[1]+1)
                end_idx = min(frame_idx + block_length, M)
                
                if is_on:
                    segment_variation = np.random.uniform(intermittency_on_variation[0], intermittency_on_variation[1])
                    an[frame_idx:end_idx, k] *= segment_variation
                else:
                    an[frame_idx:end_idx, k] *= intermittency_offscale  # 减弱但不完全消失
                frame_idx = end_idx        

    # aug3 频率扰动并生成时域信号
    a = an
    a = np.maximum(a, 0.0)
    phi = np.random.uniform(0, 2*np.pi, size=(M, K))  # 随机生成初始相位

    # 生成信号
    S = np.zeros((M, T))  # 初始化信号矩阵 帧
    label = np.zeros((M, n_freq))  # 初始化标签矩阵 帧
    for m in range(M):  # 对每一帧
        for k in range(K):  # 对每个频率分量
            # 根据频率线的类型获取当前频率值
            total_length = 0
            for freq_type in range(1,6):
                if k < total_length + len(freq_dict[freq_type]):
                    idx = k - total_length
                    f_total, label_total = freq_dict[freq_type][idx]
                    f = f_total[m]
                    if freq_shift:
                        if random.random() < jitter_prob:
                            f += np.random.uniform(-jitter_range, jitter_range)
                    label_m = label_total[m]
                    break
                total_length += len(freq_dict[freq_type])
            tempf = int(np.floor(label_m)) if np.floor(label_m) < n_freq else n_freq - 1
            label[m, tempf] = 1 if a[m,k] else 0  # 标记频率 标签不考虑频率漂移

            # 使用余弦函数合成信号
            S[m] += a[m,k] * np.cos(2*np.pi * f * t/fs + phi[m,k])


    if noise_type != 'white':

        # 添加实际噪声
        S = S.reshape(-1)
        Sxx = extract_spectrogram(S, fs)
        Sxx = Sxx[:n_frames, :n_freq]
        Sxx_cropped, _ = add_noise_jtc(Sxx, snr, n_frames, jtc_noise)

    else:

        # 添加高斯白噪声
        signal_power = np.mean(a**2/2)  # 计算信号功率
        snr_linear = 10**(snr/10)  # 将dB转换为线性比例
        noise_var = signal_power / snr_linear  # 计算噪声方差
        noise = np.random.normal(0, np.sqrt(noise_var), S.shape)  # 生成高斯白噪声
        S += noise
        S = S.reshape(-1)
        Sxx = extract_spectrogram(S, fs)
        # _, _, Sxx = scipy.signal.spectrogram(S, fs, nperseg=T, noverlap=0)

        Sxx_cropped = Sxx[:n_frames, :n_freq]

    return Sxx_cropped, label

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

        orig_shape = x.shape
        is_3d = len(orig_shape) == 3
        
        if is_3d:
            # 对每个批次单独处理
            for b in range(orig_shape[0]):
                x[b] = self._apply_timemasking(x[b].squeeze(0))
            return x
        else:
            return self._apply_timemasking(x)    

    def _apply_timemasking(self, spec: Tensor) -> Tensor:

        time_dim, freq_dim = spec.shape
        max_start_frame = time_dim - self.masking_length
        start_frame = random.randint(0, max_start_frame - 1)
        end_frame = start_frame + self.masking_length
        spec[start_frame:end_frame, :] = self.masking_value     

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
    
    def process_spec_TimeMasking_only(self, spec: Tensor) -> Tensor:

        aumented_spec = self.augmenters[3].process(spec)
        return aumented_spec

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