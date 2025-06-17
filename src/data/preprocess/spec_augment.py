import torch
from typing import List, Tuple, Optional
import scipy
import numpy as np
from torch import Tensor
from src.data.preprocess.base import Preprocessor
from src.data.preprocess.augment import AugmentWrapper, Augmenter
from src.data.training_batch import SpecLineDataSample, SpecLineDataBatch

def generate_spec(snr: int = -10, 
                  num_lines_type: str = 'S', 
                  intermittency: bool = True, 
                  freq_shift: bool = True,
                  group: bool = True,
                  block_size: list = [2, 5],        
                  intermittency_on_prob: float = 0.7,
                  intermittency_on_variation: list = [0.7, 1.3],
                  intermittency_offscale: float = 0.2,
                  jitter_prob: float = 0.05,
                  jitter_range: int = 2,
                  n_freq: int = 256,
                  n_frames: int = 150
                  ):
    
    M = n_frames
    T = 2000
    fs = 2000
    if num_lines_type == 'S':
        num_lines_conf = {1: int(torch.randint(1, 5, (1,)).item()), 2: int(torch.randint(1, 3, (1,)).item()), 5: 0}
    else:
        num_lines_conf = {1: int(torch.randint(4, 7, (1,)).item()), 2: int(torch.randint(1, 4, (1,)).item()), 5: 0}

    freq_intervals_conf = {}
    total_freq_intervals = []
    freq_list = {}
    for line_type in num_lines_conf.keys():
        freq_intervals = []
        freq_lists = []
        while len(freq_intervals) < num_lines_conf[line_type]:
            start_freq = int(torch.randint(10, n_freq - 5, (1,)).item())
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
                    freq_lists.append(int(torch.randint(start_freq, end_freq + 1, (1,)).item()))

        freq_intervals_conf[line_type] = freq_intervals
        freq_list[line_type] = freq_lists 

    # 成簇      
    if group:
        nums_group = int(torch.randint(2, 4, (1,)).item())
        create = False
        while True:
            start_freq = int(torch.randint(10, n_freq - 5, (1,)).item())
            end_freq = start_freq + nums_group * 3
            overlap = False
            for s, e in total_freq_intervals:
                if not (end_freq < s or start_freq > e):
                    overlap = True
                    break
                
            if not overlap:
                total_freq_intervals.append((start_freq, end_freq))
                temp_freq_list = torch.randperm((end_freq - start_freq) // 3 + 1)[:nums_group] * 3 + start_freq
                for cell in temp_freq_list.tolist():
                    freq_list[1].append(int(cell))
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
        f_start = float(torch.empty(1).uniform_(freq_start, freq_end).item())
        f_end = float(torch.empty(1).uniform_(freq_start, min(freq_end, freq_start + 4)).item())
        freqs[2].append((np.linspace(f_start, f_end, M), np.linspace(f_start, f_end, M)))  # 生成线性变化频率序列

    freq_dict = freqs
    all_freqs = []
    for type_key in sorted(freq_dict.keys()):
        all_freqs.extend(freq_dict[type_key])
    K = len(all_freqs)  # 总频率线数量

    total_lines = sum([len(v) for v in freq_list.values()]) + num_lines_conf[2]
    base_amps = [round(float(torch.empty(1).uniform_(0.5, 1).item()), 2) for _ in range(total_lines)] # aug1 强弱线谱
    t = np.arange(T)  # 时间序列
    an = np.tile(base_amps, (M, 1))

    # aug2 幅度中断和幅度扰动
    if intermittency:

        for k in range(K):
            frame_idx = 0
            while frame_idx < M:
                # 决定块的状态和大小
                is_on = torch.rand(1).item() < intermittency_on_prob
                block_length = int(torch.randint(block_size[0], block_size[1] + 1, (1,)).item())
                end_idx = min(frame_idx + block_length, M)
                
                if is_on:
                    segment_variation = float(torch.empty(1).uniform_(intermittency_on_variation[0], intermittency_on_variation[1]).item())
                    an[frame_idx:end_idx, k] *= segment_variation
                else:
                    an[frame_idx:end_idx, k] *= intermittency_offscale  # 减弱但不完全消失
                frame_idx = end_idx        

    # aug3 频率扰动并生成时域信号
    a = an
    a = np.maximum(a, 0.0)
    phi = torch.empty((M, K)).uniform_(0, 2 * np.pi).numpy()  # 随机生成初始相位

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
                        if torch.rand(1).item() < jitter_prob:
                            f += float(torch.empty(1).uniform_(-jitter_range, jitter_range).item())
                    label_m = label_total[m]
                    break
                total_length += len(freq_dict[freq_type])
            tempf = int(np.floor(label_m)) if np.floor(label_m) < n_freq else n_freq - 1
            label[m, tempf] = 1 if a[m,k] else 0  # 标记频率 标签不考虑频率漂移

            # 使用余弦函数合成信号
            S[m] += a[m,k] * np.cos(2*np.pi * f * t/fs + phi[m,k])

    # 添加高斯白噪声
    signal_power = np.mean(a**2/2)  # 计算信号功率
    snr_linear = 10**(snr/10)  # 将dB转换为线性比例
    noise_var = signal_power / snr_linear  # 计算噪声方差
    noise = torch.normal(0, np.sqrt(noise_var), S.shape).numpy()

    # 将噪声加入信号
    S += noise
    S = S.reshape(-1)
    _, _, Sxx = scipy.signal.spectrogram(S, fs, nperseg=T, noverlap=0)

    Sxx_cropped = Sxx[:n_freq, :n_frames].T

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
            is_on = torch.rand(1).item() < self.on_prob
            block_length = int(torch.randint(self.block_size[0], self.block_size[1], (1,)).item())
            end_idx = min(frame_idx + block_length, time_dim)
            
            if is_on:
                # 对打开状态应用随机变化
                segment_variation = float(torch.empty(1).uniform_(self.on_variation[0], self.on_variation[1]).item())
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
            if torch.rand(1).item() < self.shift_prob:
                # 决定段的大小
                seg_length = int(torch.randint(self.segment_size[0], self.segment_size[1], (1,)).item())
                end_idx = min(frame_idx + seg_length, time_dim)
                
                # 决定频移量
                shift = int(torch.randint(-self.max_shift, self.max_shift, (1,)).item())
                
                # 应用频移
                if shift > 0:  # 右移
                    result[frame_idx:end_idx, shift:] = spec[frame_idx:end_idx, :-shift]
                    result[frame_idx:end_idx, :shift] = 0
                elif shift < 0:  # 左移
                    shift = abs(shift)
                    result[frame_idx:end_idx, :-shift] = spec[frame_idx:end_idx, shift:]
                    result[frame_idx:end_idx, -shift:] = 0
            
            # 移动到下一段
            frame_idx += int(torch.randint(self.segment_size[0], self.segment_size[1], (1,)).item())
        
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
        if torch.rand(1).item() < self.flip_prob:
            spec = torch.flip(spec, dims=[1])  # 水平翻转图像
            label = torch.flip(label, dims=[1])  # 水平翻转标签
        if torch.rand(1).item() < self.flip_prob:
            spec = torch.flip(spec, dims=[0])  # 垂直翻转图像 
            label = torch.flip(label, dims=[0])  # 垂直翻转标签
        return spec, label
        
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
    
    def process_spec_flip_only(self, spec: Tensor, label: Tensor) -> Tensor:

        aumented_spec, label = self.augmenters[2].process(spec, label)
        return aumented_spec, label