import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import scipy.signal
from scipy.sparse import diags
from functools import lru_cache

class HMMSpecLineDetector:
    """
    统一的隐马尔可夫模型HMM线谱检测器
    支持1D和2D两种模型类型
    """
    def __init__(self, M, J, g, zeta, sigma, max_freq_change=3, hmm_type='1d'):
        """
        初始化HMM线谱检测器
        
        参数:
        M: 频点数量
        J: 速度范围参数
        g: 过程噪声参数
        zeta: 状态转移矩阵参数
        sigma: 频率变化标准差
        max_freq_change: 最大频率变化范围
        hmm_type: HMM类型，'1d'或'2d'
        """
        self.M = M
        self.J = J
        self.g = g
        self.zeta = zeta
        self.sigma = sigma
        self.max_freq_change = max_freq_change
        self.hmm_type = hmm_type.lower()
        
        # 初始化HMM链
        self.init_chain()
        
        # 根据类型生成转移矩阵
        if self.hmm_type == '1d':
            self.A = self.generate_1d_transition_matrix()
        else:
            self.A = self.generate_2d_transition_matrix()
    
    def init_chain(self):
        """初始化隐马尔可夫链"""
        self.H = np.array([[1, self.zeta], [0, 1]])
        self.R = self.g * np.array([[1/3, 1/(2*self.zeta)], [1/(2*self.zeta), 1/(self.zeta**2)]])
        self.R_inv = np.linalg.inv(self.R)
        
        # 根据HMM类型设置状态空间大小
        if self.hmm_type == '1d':
            self.S = self.M
        else:
            self.S = (2*self.J+1)*self.M
        
        self.O = self.M  # 观测空间大小
    
    def generate_observation_matrix_per_frame(self, spectrum_frame):
        """
        为单个时间帧生成观测概率矩阵B
        
        参数:
        spectrum_frame: 形状为(M,)的单帧频谱数据
        
        返回:
        B: 观测概率向量，形状为(M,)
        """
        normalized_spectrum = spectrum_frame / np.sum(spectrum_frame) if np.sum(spectrum_frame) > 0 else spectrum_frame
        
        # 创建观测概率向量
        B = np.zeros(self.O)
        for i in range(self.O):
            B[i] = normalized_spectrum[i]
        
        return B
    
    @lru_cache(maxsize=1024)
    def state_to_index(self, x_1, x_2):
        """
        将二维状态(x_1, x_2)映射到一维索引
        仅在2D HMM中使用
        """
        return x_1 + (x_2 + self.J) * self.M
    
    @lru_cache(maxsize=1024)
    def index_to_state(self, idx):
        """
        将一维索引映射回二维状态(x_1, x_2)
        仅在2D HMM中使用
        """
        x_1 = idx % self.M
        x_2 = (idx // self.M) - self.J
        return x_1, x_2
    
    def generate_1d_transition_matrix(self):
        """
        生成1D HMM的转移矩阵
        
        返回:
        A: 转移概率矩阵，形状为(M, M)
        """
        A = np.zeros((self.M, self.M))
        
        # 遍历所有可能的前一个状态
        for idx_prev in range(self.M):
            for idx_curr in range(max(0, idx_prev - self.max_freq_change), 
                                min(self.M, idx_prev + self.max_freq_change + 1)):
                A[idx_prev, idx_curr] = np.exp(-0.5 * (idx_curr - idx_prev)**2 / (2 * self.sigma**2)) / (np.sqrt(2 * np.pi) * self.sigma)
        
        # 归一化每一行，确保概率和为1
        for i in range(self.M):
            row_sum = np.sum(A[i, :])
            if row_sum > 0:
                A[i, :] /= row_sum
        
        return A
    
    def generate_2d_transition_matrix(self):
        """
        生成2D HMM的转移矩阵
        
        返回:
        A: 转移概率矩阵，形状为(S, S)
        """
        A = np.zeros((self.S, self.S))
        
        # 遍历所有可能的前一个状态
        for idx_prev in range(self.S):
            x_1_prev, x_2_prev = self.index_to_state(idx_prev)
            
            # 预测下一个状态
            x_1_pred = x_1_prev + x_2_prev
            if x_1_pred < 0 or x_1_pred >= self.M:
                continue
            
            # 遍历所有可能的当前状态
            for x_2_curr in range(-self.J, self.J+1):
                # 确保频率变化在允许范围内
                if abs(x_2_curr - x_2_prev) > self.max_freq_change:
                    continue
                
                # 计算当前状态的索引
                idx_curr = self.state_to_index(x_1_pred, x_2_curr)
                
                # 计算转移概率
                delta_x_2 = x_2_curr - x_2_prev
                A[idx_prev, idx_curr] = np.exp(-0.5 * delta_x_2**2 / (2 * self.sigma**2)) / (np.sqrt(2 * np.pi) * self.sigma)
        
        # 归一化每一行，确保概率和为1
        for i in range(self.S):
            row_sum = np.sum(A[i, :])
            if row_sum > 0:
                A[i, :] /= row_sum
        
        return A
    
    def viterbi_algorithm_with_spectrum(self, spectrum_data):
        """
        基于频谱数据的维特比算法实现
        
        参数:
        spectrum_data: 形状为(T, M)的频谱图数据
        
        返回:
        path: 最可能的状态序列
        """
        if self.hmm_type == '1d':
            return self._viterbi_1d(spectrum_data)
        else:
            return self._viterbi_2d(spectrum_data)
    
    def _viterbi_1d(self, spectrum_data):
        """1D HMM的维特比算法实现"""
        T = spectrum_data.shape[0]
        
        # 初始化
        delta = np.zeros((T, self.S))
        psi = np.zeros((T, self.S), dtype=int)
        
        # 初始状态概率分布，假设均匀分布
        pi = np.ones(self.S) / self.S
        
        # 第一帧的观测矩阵
        B_0 = self.generate_observation_matrix_per_frame(spectrum_data[0])
        
        # 初始化第一步 (t=0)
        for s in range(self.S):
            delta[0, s] = pi[s] * B_0[s]
        
        # 标度化
        delta[0] = delta[0] / np.sum(delta[0]) if np.sum(delta[0]) > 0 else delta[0]
        
        # 递推
        for t in range(1, T):
            # 当前帧的观测矩阵
            B_t = self.generate_observation_matrix_per_frame(spectrum_data[t])
            
            for j in range(self.S):
                # 计算最大概率及其索引
                max_prob = -1
                max_idx = 0
                
                for i in np.nonzero(self.A[:, j])[0]:
                    prob = delta[t-1, i] * self.A[i, j] * B_t[j]
                    if prob > max_prob:
                        max_prob = prob
                        max_idx = i
                
                delta[t, j] = max_prob
                psi[t, j] = max_idx
            
            # 标度化
            delta_sum = np.sum(delta[t])
            if delta_sum > 0:
                delta[t] = delta[t] / delta_sum
        
        # 回溯
        path = np.zeros(T, dtype=int)
        path[T-1] = np.argmax(delta[T-1])
        for t in range(T-2, -1, -1):
            path[t] = psi[t+1, path[t+1]]
        
        return path
    
    def _viterbi_2d(self, spectrum_data):
        """2D HMM的维特比算法实现"""
        T = spectrum_data.shape[0]
        
        # 初始化
        delta = np.zeros((T, self.S))
        psi = np.zeros((T, self.S), dtype=int)
        
        # 初始状态概率分布，假设均匀分布
        pi = np.ones(self.S) / self.S
        
        # 第一帧的观测矩阵
        B_0 = self.generate_observation_matrix_per_frame(spectrum_data[0])
        
        # 初始化第一步 (t=0)
        for s in range(self.S):
            x_1, _ = self.index_to_state(s)
            delta[0, s] = pi[s] * B_0[x_1]
        
        # 标度化
        delta[0] = delta[0] / np.sum(delta[0]) if np.sum(delta[0]) > 0 else delta[0]
        
        # 递推
        for t in range(1, T):
            # 当前帧的观测矩阵
            B_t = self.generate_observation_matrix_per_frame(spectrum_data[t])
            
            for j in range(self.S):
                # 当前状态对应的频率索引
                x_1, _ = self.index_to_state(j)
                
                # 计算最大概率及其索引
                max_prob = -1
                max_idx = 0
                
                for i in np.nonzero(self.A[:, j])[0]:
                    prob = delta[t-1, i] * self.A[i, j] * B_t[x_1]
                    if prob > max_prob:
                        max_prob = prob
                        max_idx = i
                
                delta[t, j] = max_prob
                psi[t, j] = max_idx
            
            # 标度化
            delta_sum = np.sum(delta[t])
            if delta_sum > 0:
                delta[t] = delta[t] / delta_sum
        
        # 回溯
        path_indices = np.zeros(T, dtype=int)
        path_indices[T-1] = np.argmax(delta[T-1])
        for t in range(T-2, -1, -1):
            path_indices[t] = psi[t+1, path_indices[t+1]]
        
        # 转换为频率和速度
        path = []
        for t, idx in enumerate(path_indices):
            x_1, x_2 = self.index_to_state(idx)
            path.append((t, x_1, x_2))
        
        return path
    
    def spectral_line_detection_with_real_spectrum(self, spectrum_data):
        """
        基于实际频谱数据的线谱检测算法
        
        参数:
        spectrum_data: 形状为(T, M)的频谱图数据
        
        返回:
        spectral_lines: 检测到的线谱信息
        """
        # 应用维特比算法找到最可能的状态序列
        state_sequence = self.viterbi_algorithm_with_spectrum(spectrum_data)
        
        # 提取线谱信息
        if self.hmm_type == '1d':
            # 1D HMM返回的是频率索引序列
            spectral_lines = []
            for t, freq in enumerate(state_sequence):
                spectral_lines.append((t, freq))
        else:
            # 2D HMM已经返回了(t, freq, velocity)元组列表
            spectral_lines = state_sequence
        
        return spectral_lines
    
    def evaluate_spectral_line(self, spectrum_data, spectral_line):
        """
        评估线谱的有效性
        
        参数:
        spectrum_data: 频谱数据
        spectral_line: 线谱信息
        
        返回:
        energy: 线谱能量
        """
        total_energy = 0
        count = 0
        
        # 根据HMM类型处理线谱信息
        if self.hmm_type == '1d':
            for t, freq in spectral_line:
                if 0 <= t < spectrum_data.shape[0] and 0 <= freq < spectrum_data.shape[1]:
                    total_energy += spectrum_data[t, freq]
                    count += 1
        else:
            for t, freq, _ in spectral_line:
                if 0 <= t < spectrum_data.shape[0] and 0 <= freq < spectrum_data.shape[1]:
                    total_energy += spectrum_data[t, freq]
                    count += 1
        
        # 计算平均能量
        avg_energy = total_energy / count if count > 0 else 0
        
        return avg_energy
    
    def suppress_spectral_line(self, spectrum_data, spectral_line, window_size=3):
        """
        抑制已提取的线谱频点
        
        参数:
        spectrum_data: 频谱数据
        spectral_line: 线谱信息
        window_size: 抑制窗口大小
        
        返回:
        suppressed_spectrum: 抑制后的频谱数据
        """
        suppressed_spectrum = spectrum_data.copy()
        T, M = spectrum_data.shape
        
        # 根据HMM类型处理线谱信息
        if self.hmm_type == '1d':
            for t, freq in spectral_line:
                if 0 <= t < T:
                    # 确定抑制窗口范围
                    start_freq = max(0, freq - window_size // 2)
                    end_freq = min(M, freq + window_size // 2 + 1)
                    
                    # 将窗口内的频点设为0
                    suppressed_spectrum[t, start_freq:end_freq] = 0
        else:
            for t, freq, _ in spectral_line:
                if 0 <= t < T:
                    # 确定抑制窗口范围
                    start_freq = max(0, freq - window_size // 2)
                    end_freq = min(M, freq + window_size // 2 + 1)
                    
                    # 将窗口内的频点设为0
                    suppressed_spectrum[t, start_freq:end_freq] = 0
        
        return suppressed_spectrum
    
    def iterative_spectral_line_detection(self, spectrum_data, max_lines=10, energy_threshold=0.5):
        """
        迭代提取多条线谱
        
        参数:
        spectrum_data: 形状为(T, M)的频谱图数据
        max_lines: 最大提取线谱数量
        energy_threshold: 有效线谱的能量阈值
        
        返回:
        all_spectral_lines: 所有提取的线谱列表
        """
        # 创建频谱数据副本，避免修改原始数据
        working_spectrum = spectrum_data.copy()
        
        # 存储所有提取的线谱
        all_spectral_lines = []
        
        # 记录每条线谱的平均能量，用于有效性判断
        line_energies = []
        
        # 迭代提取线谱
        for iteration in range(max_lines):
            # 1. 提取当前最显著的线谱
            spectral_line = self.spectral_line_detection_with_real_spectrum(working_spectrum)
            
            # 2. 评估线谱有效性
            line_energy = self.evaluate_spectral_line(working_spectrum, spectral_line)
            
            # 打印当前迭代信息
            print(f"迭代 {iteration+1}: 线谱能量 = {line_energy:.6f}")
            
            # 3. 判断线谱是否有效
            if line_energy < energy_threshold:
                print(f"线谱能量低于阈值 ({energy_threshold})，停止迭代")
                break
            
            # 4. 记录有效线谱
            all_spectral_lines.append(spectral_line)
            line_energies.append(line_energy)
            
            # 5. 抑制已提取的线谱频点
            working_spectrum = self.suppress_spectral_line(working_spectrum, spectral_line)
        
        # 按能量排序线谱
        sorted_indices = np.argsort(line_energies)[::-1]
        sorted_spectral_lines = [all_spectral_lines[i] for i in sorted_indices]
        
        return sorted_spectral_lines
    
    def visualize_multiple_spectral_lines(self, spectrum_data, all_spectral_lines, title="tracking result"):
        """
        可视化多条线谱检测结果
        
        参数:
        spectrum_data: 原始频谱数据
        all_spectral_lines: 所有提取的线谱列表
        title: 图表标题
        """
        T, M = spectrum_data.shape
        
        plt.figure(figsize=(12, 8))
        
        # 显示原始频谱图
        plt.imshow(spectrum_data, aspect='auto', origin='lower', 
                extent=[0, M, 0, T], cmap='viridis')
        plt.colorbar()
        
        # 使用不同颜色绘制每条线谱
        colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']
        for i, spectral_line in enumerate(all_spectral_lines):
            color = colors[i % len(colors)]
            
            # 根据HMM类型处理线谱信息
            if self.hmm_type == '1d':
                times = [t for t, _ in spectral_line]
                freqs = [f for _, f in spectral_line]
            else:
                times = [t for t, _, _ in spectral_line]
                freqs = [f for _, f, _ in spectral_line]
            
            plt.plot(freqs, times, color=color, linewidth=2, label=f' {i+1}')
        
        plt.xlabel('frequency / bin')
        plt.ylabel('time / frame')
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'{title}.png')
        plt.show()
    
    def generate_binary_matrix(self, spectrum_data, all_spectral_lines):
        """
        根据检测到的线谱生成二值矩阵
        
        参数:
        spectrum_data: 原始频谱数据，用于获取形状
        all_spectral_lines: 所有提取的线谱列表
        
        返回:
        binary_matrix: 二值矩阵，线谱位置为1，其他位置为0
        """
        T, M = spectrum_data.shape
        binary_matrix = np.zeros((T, M), dtype=np.int8)
        
        # 将线谱位置标记为1
        for spectral_line in all_spectral_lines:
            # 根据HMM类型处理线谱信息
            if self.hmm_type == '1d':
                for t, freq in spectral_line:
                    if 0 <= t < T and 0 <= freq < M:
                        binary_matrix[t, freq] = 1
            else:
                for t, freq, _ in spectral_line:
                    if 0 <= t < T and 0 <= freq < M:
                        binary_matrix[t, freq] = 1
        
        return binary_matrix

    def visualize_detection_results(self, spectrum_data, all_spectral_lines, truth_data=None, title="Detection Results"):
        """
        可视化线谱检测结果，包括原始频谱、二值检测结果和真值（如果提供）
        
        参数:
        spectrum_data: 原始频谱数据
        all_spectral_lines: 所有提取的线谱列表
        truth_data: 真值数据（可选），形状应与spectrum_data相同
        title: 图表标题
        """
        T, M = spectrum_data.shape
        
        # 生成二值检测矩阵
        binary_matrix = self.generate_binary_matrix(spectrum_data, all_spectral_lines)
    
        
        # 绘制原始频谱 plt.pcolormesh(10 * np.log10(spectrum_data), shading='gouraud', cmap='winter', rasterized=True)
        
        plt.figure(figsize=(24, 8), dpi=100)  # 设置图形大小
        plt.subplot(1, 3, 1)
        plt.pcolormesh(10 * np.log10(spectrum_data), shading='gouraud', cmap='winter', rasterized=True)
        plt.title('STFT')
        plt.xlabel('frequency / Hz')
        plt.ylabel('time / frame')
        plt.colorbar()
        
        # 绘制检测结果（二值矩阵）
        plt.subplot(1, 3, 2)
        plt.pcolormesh(binary_matrix, shading='gouraud', cmap='binary', rasterized=True)
        plt.title('Tracking Result')
        plt.xlabel('frequency / Hz')
        plt.ylabel('time / frame')

        # 如果提供了真值数据，绘制真值
        if truth_data is not None:
            plt.subplot(1, 3, 3)
            plt.pcolormesh(truth_data, shading='gouraud', cmap='binary', rasterized=True)
            plt.title('Truth')
            plt.xlabel('frequency / Hz')
            plt.ylabel('time / frame')
        
        plt.tight_layout()
        plt.savefig(f'{title}.png', bbox_inches='tight')
        plt.close()

def LLA_metric(pred, label, threshold_pred, lambd):
    """
    计算LLA (Line-Level Accuracy) 指标
    
    参数:
    pred: 预测的二值矩阵
    label: 真实标签二值矩阵
    threshold_pred: 预测阈值
    lambd: 距离权重参数
    
    返回:
    lla: LLA指标值
    """
    import torch
    
    # 转换为torch张量
    if not isinstance(pred, torch.Tensor):
        pred = torch.tensor(pred, dtype=torch.float32)
    if not isinstance(label, torch.Tensor):
        label = torch.tensor(label, dtype=torch.float32)
    
    # 获取预测点集：矩阵中大于阈值的点的坐标
    pred_indices = torch.nonzero(pred > threshold_pred)
    P = pred_indices.flip(1)  # 转换为 (x, y) 坐标
    
    # 获取标签点集：矩阵中等于 1 的点的坐标
    label_indices = torch.nonzero(label > threshold_pred)
    F = label_indices.flip(1)  # 转换为 (x, y) 坐标
    
    # 如果预测或真实点集为空，返回0
    if P.size(0) == 0 or F.size(0) == 0:
        return torch.tensor(0.0)
    
    max_points = max(P.size(0), F.size(0))
    
    # 计算所有点对之间的欧几里得距离平方
    distances_squared = torch.sum((P.unsqueeze(1) - F.unsqueeze(0)) ** 2, dim=2)
    
    # 找到每个预测点到真实点集的最小距离平方
    min_distances_squared = torch.min(distances_squared, dim=1).values
    
    # 计算每个预测点的分数
    scores = 1.0 / (1.0 + lambd * min_distances_squared)
    
    # 计算 LLA
    lla = torch.sum(scores) / max_points
    
    return lla

def calculate_metrics(pred_binary, label_binary):
    """
    计算召回率和虚警率
    
    参数:
    pred_binary: 预测的二值矩阵
    label_binary: 真实标签二值矩阵
    
    返回:
    recall: 召回率
    far: 虚警率
    """
    # 计算混淆矩阵元素
    tp = np.sum((pred_binary == 1) & (label_binary == 1))
    fp = np.sum((pred_binary == 1) & (label_binary == 0))
    tn = np.sum((pred_binary == 0) & (label_binary == 0))
    fn = np.sum((pred_binary == 0) & (label_binary == 1))
    
    # 计算召回率和虚警率
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    return recall, far

def process_dataset(dataset_file, detector, threshold=0.5, lambd=1.0):
    """
    处理数据集并计算评估指标
    
    参数:
    dataset_file: 包含信号和标签路径的txt文件
    detector: HMM2D_SpecLineDetector实例
    threshold: 二值化阈值
    lambd: LLA指标的距离权重参数
    
    返回:
    avg_metrics: 平均评估指标字典
    """
    # 读取数据集文件
    with open(dataset_file, 'r') as f:
        lines = [line.strip() for line in f]
    
    total_samples = len(lines)
    total_recall = 0.0
    total_far = 0.0
    total_lla = 0.0
    
    results = []
    
    for i, line in enumerate(tqdm(lines, desc="处理数据集")):
        signal_path, label_path = line.split()
        
        # 加载信号和标签
        signal = np.load(signal_path)
        label = np.load(label_path)
        
        # 计算STFT频谱图
        f, t, Sxx = scipy.signal.spectrogram(signal, fs=2000, nperseg=2000, noverlap=0)
        spectrum_data = Sxx[:256, :256].T
        label_data = label[:256, :256]
        
        # 检测线谱
        spectral_lines = detector.iterative_spectral_line_detection(spectrum_data)
        
        # 生成二值预测矩阵
        pred_binary = detector.generate_binary_matrix(spectrum_data, spectral_lines)
        
        # 计算LLA指标
        lla = LLA_metric(pred_binary, label_data, threshold, lambd).item()
        
        # 计算召回率和虚警率
        recall, far = calculate_metrics(pred_binary, label_data)
        
        # 累加指标
        total_recall += recall
        total_far += far
        total_lla += lla
        
        # 保存结果
        results.append({
            'file': Path(signal_path).stem,
            'recall': recall,
            'far': far,
            'lla': lla
        })
        
        # 可视化结果（每10个样本保存一次）
        if i % 10 == 0:
            detector.visualize_detection_results(
                spectrum_data, 
                spectral_lines, 
                label_data, 
                title=f"sample_{i}_{Path(signal_path).stem}"
            )
    
    # 计算平均指标
    avg_metrics = {
        'avg_recall': total_recall / total_samples,
        'avg_far': total_far / total_samples,
        'avg_lla': total_lla / total_samples
    }
    
    return avg_metrics, results

if __name__ == "__main__":

    import argparse
    from tqdm import tqdm
    from pathlib import Path
    # python test.py --dataset /path/to/dataset.txt --output_dir results
    parser = argparse.ArgumentParser(description='HMM线谱检测评估')
    parser.add_argument('--dataset', type=str, required=False, help='数据集txt文件路径')
    parser.add_argument('--output_dir', type=str, default='results', help='输出目录')
    parser.add_argument('--output_name', type=str, default='results', help='输出文件名')
    parser.add_argument('--M', type=int, default=256, help='频率bin数量')
    parser.add_argument('--J', type=int, default=1, help='速度范围参数')
    parser.add_argument('--g', type=float, default=1000, help='噪声协方差矩阵缩放因子')
    parser.add_argument('--sigma', type=float, default=1, help='高斯方差')
    parser.add_argument('--zeta', type=float, default=1, help='斜率参数')
    parser.add_argument('--threshold', type=float, default=0.5, help='二值化阈值')
    parser.add_argument('--lambd', type=float, default=1.0, help='LLA指标距离权重')
    args = parser.parse_args()
    
    # # 创建输出目录
    # output_dir = Path(args.output_dir)
    # output_dir.mkdir(parents=True, exist_ok=True)
    
    # # 初始化检测器
    # print("初始化HMM线谱检测器...")
    # Detector = HMM2D_SpecLineDetector(args.M, args.J, args.g, args.zeta)

    # # 处理数据集并计算指标
    # print(f"处理数据集: {args.dataset}")
    # avg_metrics, results = process_dataset(
    #     args.dataset, 
    #     Detector, 
    #     threshold=args.threshold, 
    #     lambd=args.lambd
    # )
    
    # # 打印平均指标
    # print("\n评估结果:")
    # print(f"平均召回率: {avg_metrics['avg_recall']:.4f}")
    # print(f"平均虚警率: {avg_metrics['avg_far']:.4f}")
    # print(f"平均LLA指标: {avg_metrics['avg_lla']:.4f}")
    
    # # 保存结果到文件
    # with open(output_dir / f'{args.output_name}.txt', 'w') as f:
    #     f.write(f"平均召回率: {avg_metrics['avg_recall']:.4f}\n")
    #     f.write(f"平均虚警率: {avg_metrics['avg_far']:.4f}\n")
    #     f.write(f"平均LLA指标: {avg_metrics['avg_lla']:.4f}\n")
        
    #     f.write("\n详细结果:\n")
    #     for result in results:
    #         f.write(f"文件: {result['file']}, 召回率: {result['recall']:.4f}, 虚警率: {result['far']:.4f}, LLA: {result['lla']:.4f}\n")
    
    # print(f"结果已保存到: {output_dir / f'{args.output_name}.txt'}")

    # 单个示例测试
    if True:  # 设置为True以运行单个示例测试

        Detector = HMMSpecLineDetector(args.M, args.J, args.g, args.sigma, args.zeta)
        data = np.load('/home/data/linedata/snr_-22dB_noTVS/1--22-2-2-1-0_signal.npy')
        label = np.load('/home/data/linedata/snr_-22dB_noTVS/1--22-2-2-1-0_label.npy')
        # 计算STFT频谱图
        f, t, Sxx = scipy.signal.spectrogram(data, fs=2000, nperseg=2000, noverlap=0)
        # 显示频谱图
        spectrum_data = Sxx[:256, :256].T
        label_data = label[:256, :256]

        # 检测线谱
        all_spectral_lines = Detector.iterative_spectral_line_detection(spectrum_data)
        
        # 可视化结果
        Detector.visualize_detection_results(spectrum_data, all_spectral_lines, label_data, title="1dHmm Detection Results")

    