import os.path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import scipy.signal
from scipy.sparse import diags
from functools import lru_cache
import sys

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
    
    # parameter
    segment_length = 64
    time_block_size = segment_length    # 每个时间块的帧数
    time_overlap = 0   # 时间块之间的重叠帧数
    fs = 5000
    energy_threshold = 0.1
    mean_energy_bin = 1.05
    validation_threshold = 2
    overlap_ratio_threshold = 0.5
    max_lines_per_band = 3
    freq_length = 10
    freq_shift = 5
    freq_num = 256
    freq_bands = [
            (i, i + freq_length - 1) for i in range(10, freq_num - 20, freq_shift)
            ]
    overlapping_lines_th = 2

    results = []
    
    for i, line in enumerate(tqdm(lines, desc="处理数据集")):

        # spec input
        data = line.split()
        spec_path = data[0]
        label_path = data[1]
        spec = np.load(spec_path)
        label = np.load(label_path)
        filename = os.path.basename(spec_path)[:-4]
        T, F = label.shape
        num_segments = T // segment_length
        spectrum_data = spec

        # wav input
        # data = line.split()
        # signal_path = data[0]
        # label_path = data[1]
        # filename = os.path.basename(signal_path)[:-4]

        # signal = np.load(signal_path)
        # label = np.load(label_path)

        # T, F = label.shape
        # _, _, Sxx = scipy.signal.spectrogram(signal, fs=fs, nperseg=fs, noverlap=0)
        # spectrum_data = Sxx[:256, :T].T
        # num_segments = T // segment_length

        seg_recall = 0
        seg_far = 0
        seg_lla = 0
        
        for seg_idx in range(num_segments):

            segment_data = spectrum_data[seg_idx * segment_length:(seg_idx + 1) * segment_length, :]
            segment_label = label[seg_idx * segment_length:(seg_idx + 1) * segment_length, :]
            # 检测线谱
            final_tracked_lines, final_binary_matrix = detector.detect_over_time_and_frequency(
                spectrum_data=segment_data,  # (T, M)
                freq_bands=freq_bands,
                time_block_size=time_block_size,
                time_overlap=time_overlap,
                max_lines_per_band=max_lines_per_band,
                energy_threshold=energy_threshold,
                mean_energy_bin=mean_energy_bin,
                validation_threshold=validation_threshold,  # 重叠区至少被2个块检测到才算有效支持
                overlap_ratio_threshold=overlap_ratio_threshold,  # 重叠区有效支持点占比
                overlapping_lines_th=overlapping_lines_th,
                flag_submax=0.3
            )

            # 计算LLA指标
            lla = LLA_metric(final_binary_matrix, segment_label, threshold, lambd).item()

            # 计算召回率和虚警率
            recall, far = calculate_metrics(final_binary_matrix, segment_label)

            # 累加指标
            seg_recall += recall
            seg_far += far
            seg_lla += lla

            if i % 100 == 0:
                detector.visualize_detection_results(
                    segment_data,  # 原始（补偿后）频谱 (T, M)
                    final_tracked_lines,  # 合并后的线谱列表
                    final_binary_matrix,  # 最终的二值矩阵 (T, M)
                    segment_label,  # Sxx 真值 (T, M)
                    title=f"{output_dir}/result_{filename}_{seg_idx}",
                    freq_num=freq_num,
                    interval=20
                )

        total_recall += seg_recall / num_segments
        total_far += seg_far / num_segments
        total_lla += seg_lla / num_segments

        # 保存结果
        results.append({
            'file': Path(spec_path).stem,
            'recall': recall,
            'far': far,
            'lla': lla
        })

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
    
    sys.path.append('../hmm_line_spec')
    from hmm_main_SAMVv1 import HMMSpecLineDetector

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    freq_num = 256

    print("初始化HMM线谱检测器...")
    Detector = HMMSpecLineDetector(
                    M=freq_num,           # 频点数量
                    J=1,             # 速度范围参数
                    g=0.1,          # 过程噪声参数
                    zeta=1.0,        # 状态转移矩阵参数
                    sigma=1.0,       # 频率变化标准差
                    max_freq_change=2,  # 最大频率变化范围 (也用于合并)
                    hmm_type='2d'    # 使用2D HMM
                    )

    # 处理数据集并计算指标
    print(f"处理数据集: {args.dataset}")
    avg_metrics, results = process_dataset(
        args.dataset, 
        Detector, 
        threshold=args.threshold, 
        lambd=args.lambd
    )
    
    # 打印平均指标
    print("\n评估结果:")
    print(f"平均召回率: {avg_metrics['avg_recall']:.4f}")
    print(f"平均虚警率: {avg_metrics['avg_far']:.4f}")
    print(f"平均LLA指标: {avg_metrics['avg_lla']:.4f}")
    
    # 保存结果到文件
    with open(output_dir / f'{args.output_name}.txt', 'w') as f:
        f.write(f"平均召回率: {avg_metrics['avg_recall']:.4f}\n")
        f.write(f"平均虚警率: {avg_metrics['avg_far']:.4f}\n")
        f.write(f"平均LLA指标: {avg_metrics['avg_lla']:.4f}\n")
        
        f.write("\n详细结果:\n")
        for result in results:
            f.write(f"文件: {result['file']}, 召回率: {result['recall']:.4f}, 虚警率: {result['far']:.4f}, LLA: {result['lla']:.4f}\n")
    
    print(f"结果已保存到: {output_dir / f'{args.output_name}.txt'}")

    # 单个示例测试
    if False:  # 设置为True以运行单个示例测试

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

    