import random
from typing import List, Tuple, Optional

import torch
import numpy as np
from torch import Tensor

from src.data.preprocess.augment import AugmentWrapper, Augmenter
from src.data.training_batch import SpecLineDataSample, SpecLineDataBatch

class SpectralIntermittencyAugment(AugmentWrapper):
    """对频谱图应用幅度中断效果"""
    
    def __init__(
        self,
        name: str,
        block_size: List[int] = [5, 10],    # 时间块大小范围
        on_prob: float = 0.7,               # 打开状态的概率
        on_variation: List[float] = [0.7, 1.3],  # 打开状态的幅度变化范围
        off_scale: float = 0.2              # 关闭状态的幅度缩放因子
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
                x[b] = self._apply_intermittency(x[b])
            return x
        else:
            return self._apply_intermittency(x)
    
    def _apply_intermittency(self, spec: Tensor) -> Tensor:
        """对单个频谱图应用中断效果"""
        # 频谱图形状 [freq, time]
        freq_dim, time_dim = spec.shape
        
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
                result[:, frame_idx:end_idx] *= segment_variation
            else:
                # 对关闭状态应用低缩放因子
                result[:, frame_idx:end_idx] *= self.off_scale
            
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
                x[b] = self._apply_frequency_shift(x[b])
            return x
        else:
            return self._apply_frequency_shift(x)
    
    def _apply_frequency_shift(self, spec: Tensor) -> Tensor:
        """对单个频谱图应用频率移位"""
        # 频谱图形状 [freq, time]
        freq_dim, time_dim = spec.shape
        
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
                    result[shift:, frame_idx:end_idx] = result[:-shift, frame_idx:end_idx]
                    result[:shift, frame_idx:end_idx] = 0
                elif shift < 0:  # 左移
                    shift = abs(shift)
                    result[:-shift, frame_idx:end_idx] = result[shift:, frame_idx:end_idx]
                    result[-shift:, frame_idx:end_idx] = 0
            
            # 移动到下一段
            frame_idx += random.randint(self.segment_size[0], self.segment_size[1])
        
        return result

# 组合两种增强的增强器
class SpectralAugmenter(Augmenter):
    """
    针对频谱图的增强器，结合幅度扰动和频率移位
    """
    def __init__(
        self,
        augmenters: List[AugmentWrapper],
        weights: List[int],
        aug_type: str = 'serial'  # 默认使用串行模式，依次应用多种增强
    ):
        super().__init__(augmenters, weights, aug_type)
    
    def process(
        self, sample: SpecLineDataSample
    ) -> SpecLineDataSample:
        """
        处理输入样本，应用频谱增强
        """
        return super().process(sample)
    
    def process_spectrogram(self, spec: Tensor) -> Tensor:
        """
        直接处理频谱图
        spec: 输入频谱图 [batch, freq, time] 或 [freq, time]
        """
        return super().process_wav(spec)  # 复用原有的处理逻辑