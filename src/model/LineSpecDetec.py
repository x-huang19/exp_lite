from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch import Tensor
from omegaconf import DictConfig
from src.utils import print
from hydra.utils import instantiate
from pytorch_lightning import LightningModule
import torch.nn.functional as F
from src.module.feature import MelSpecModule, MelSpecModuleConfig, SpecModuleConfig, SpecModule
from src.module.conv1d_encoder_decoder import Conv1dEncoderDecoderModule, Conv1dEncoderDecoderModuleConfig
from src.module.decoder_transformer import TransformerDecoderModule, TransformerDecoderModuleConfig
from src.module.conv1d_encoder import Conv1dEncoderModule, Conv1dEncoderModuleConfig

from torch import nn

def LLA_metric(pred, label, threshold_pred, lambd):
    
    pred_indices = torch.nonzero(pred > threshold_pred)
    P = pred_indices.flip(1)  # 转换为 (x, y) 坐标
    # 获取标签点集：矩阵中等于 1 的点的坐标
    label_indices = torch.nonzero(label > threshold_pred)
    F = label_indices.flip(1)  # 转换为 (x, y) 坐标   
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

def add_weight_decay(model, weight_decay=1e-5, skip_list=()):
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {'params': no_decay, 'weight_decay': 0.},
        {'params': decay, 'weight_decay': weight_decay}]

def OTA_smooth(p: torch.Tensor):
    # 对数据进行OTA平滑
    """
    频谱平滑算法，用于水下被动声纳信号处理中去除连续谱的干扰
    
    参数:
        p: 输入频谱矩阵 (torch.Tensor)，形状为 [B, nf, nt]
           其中 B 为批次大小 nf 为频率点数 nt 为时间点数
        
    返回:
        out: 平滑后的频谱矩阵 (torch.Tensor)，与输入 p 形状相同 [B, nf, nt]
    """
    # p 的原始形状是 [B, nf, nt]
    # 将 nf 和 nt 维度交换，得到 [B, nt, nf] 以便按列（原始频率）处理
    p_t = p.permute(0, 2, 1)
    B, nt, nf = p_t.shape

    M = 1  # 窗口大小
    alpha = 1.2  # 阈值系数

    # 边缘填充
    # p_t[:, :, 0:1] 形状为 [B, nt, 1]。将其扩展为 [B, nt, M]
    pad_val_start = p_t[:, :, 0:1].expand(-1, -1, M)
    # p_t[:, :, -1:] 形状为 [B, nt, 1]。将其扩展为 [B, nt, M]
    pad_val_end = p_t[:, :, -1:].expand(-1, -1, M)
    
    # 沿维度2（nf 维度）拼接
    padded_p = torch.cat((pad_val_start, p_t, pad_val_end), dim=2)  # 形状为 [B, nt, M + nf + M]

    out = torch.zeros_like(p_t, device=p.device, dtype=p.dtype) # 形状为 [B, nt, nf]

    for k_col_padded in range(M, M + nf):  # k_col_padded 遍历 padded_p 中的中心列的原始索引范围 (对应 nf 维度)
        
        window = padded_p[:, :, k_col_padded - M : k_col_padded + M + 1]  # 获取窗口数据; 形状 [B, nt, 2*M+1]
        tmp_sorted, _ = torch.sort(window, dim=2)  # 对窗口内的值进行排序 (沿维度2, 即窗口维度)
        
        # 确保 tmp_sorted 是浮点型以便计算均值
        tmp_mean = torch.mean(tmp_sorted.float(), dim=2, keepdim=True)  # 计算窗口内的平均值; 形状 [B, nt, 1]
        tmp_flag = tmp_sorted < (alpha * tmp_mean)  # 标记小于阈值(alpha*平均值)的点; BoolTensor, 形状 [B, nt, 2*M+1]
        
        # 只对标记点进行加权平均
        denominator = torch.sum(tmp_flag, dim=2, dtype=p.dtype) # 分母; 形状 [B, nt]
        numerator = torch.sum(tmp_sorted * tmp_flag, dim=2)  # 分子; 形状 [B, nt]
        
        # 处理可能的除零情况
        final_mean = torch.zeros(B, nt, device=p.device, dtype=p.dtype) # 形状 [B, nt]
        
        nonzero_idx = torch.abs(denominator) > 1e-9 # 选择分母不为零的索引, 形状 [B, nt]
        
        final_mean[nonzero_idx] = numerator[nonzero_idx] / denominator[nonzero_idx]
        
        # out 的列索引对应于 p_t 的列索引
        out[:, :, k_col_padded - M] = final_mean

    return out.permute(0, 2, 1) # 转置回原始形状 [B, nf, nt]

def extract_compensated_spectrum(P: torch.Tensor, eps=1e-9):
    """
    提取补偿后的频谱图，包含连续谱估计、减去连续谱并进行补偿和归一化
    
    参数:
        P: 输入频谱矩阵 (torch.Tensor)，形状为 [B, nf, nt]，
           其中 B 为批次大小，nf 为频率点数，nt 为时间点数
        
    返回:
        compensated_spectrum: 补偿后的频谱矩阵 (torch.Tensor)，形状为 [B, nf, nt]
    """ 
    # P 的形状为 [B, nf, nt]
    
    continuous_spectrum = OTA_smooth(P)  # P 是张量, 返回张量, 形状 [B, nf, nt]
    sf = P
    sf_smooth = continuous_spectrum  # 形状 [B, nf, nt]
    
    # 频谱补偿
    y_before_compensate = sf - sf_smooth  # 形状 [B, nf, nt]
    
    # 计算 sf_smooth 每列的最小值和最大值 (沿维度1，即频率轴 nf)
    # .values 用于获取值张量，丢弃索引张量
    sf_smooth_min_vals = torch.min(sf_smooth, dim=1, keepdim=True).values  # 形状 [B, 1, nt]
    sf_smooth_max_vals = torch.max(sf_smooth, dim=1, keepdim=True).values  # 形状 [B, 1, nt]

    sf_smooth_range = sf_smooth_max_vals - sf_smooth_min_vals  # 形状 [B, 1, nt]
    
    # 归一化 sf_smooth 用于计算补偿因子
    # (sf_smooth - 其对应频率轴的最小值) / (其对应频率轴的范围 + eps)
    # PyTorch 会自动进行广播
    sf_compensate = (sf_smooth - sf_smooth_min_vals) / (sf_smooth_range + eps)  # 形状 [B, nf, nt]
    
    y = y_before_compensate / (1 + sf_compensate + eps)  # 形状 [B, nf, nt], 为分母也添加eps
    
    # 归一化 y
    # 计算 y 每列的最小值和最大值 (沿维度1，即频率轴 nf)
    y_min_vals = torch.min(y, dim=1, keepdim=True).values  # 形状 [B, 1, nt]
    y_max_vals = torch.max(y, dim=1, keepdim=True).values  # 形状 [B, 1, nt]

    y_range = y_max_vals - y_min_vals  # 形状 [B, 1, nt]
    
    # (y - 其对应频率轴的最小值) / (其对应频率轴的范围 + eps)
    y_normalized = (y - y_min_vals) / (y_range + eps)  # 形状 [B, nf, nt]
    
    # 存储结果
    compensated_spectrum = y_normalized
    
    return y, compensated_spectrum

class TemporalConsistencyLoss(nn.Module):
    """
    帧间时序一致性损失，通过计算相邻帧之间的余弦相似度来约束模型
    """
    def __init__(self, window_size=1, weight=0.1):
        super().__init__()
        self.window_size = window_size
        self.weight = weight

    def forward(self, features):
        
        # features: [B, T, D]
        batch_size, seq_len, feature_dim = features.size()
        effective_window = int(min(self.window_size, seq_len - 1))
        if effective_window <= 0:
            return torch.tensor(0.0, device=features.device)
        
        normalized_features = F.normalize(features, p=2, dim=-1)  # [B, T, D]
        
        differences = torch.zeros(batch_size, seq_len - effective_window, effective_window, device=features.device)
        val_len = seq_len - effective_window

        for i in range(effective_window):

            offset = i + 1
            # 偏移i帧后与原来的作内积
            current_frame = normalized_features[:, offset:val_len + offset, :]  # [B, T-i-W, D]
            previous_frames = normalized_features[:, :val_len, :]  # [B, T-i-W, D]
            similarities = torch.sum(current_frame * previous_frames, dim=-1)  # [B, T-i-W]
            
            # Differences from similarity
            differences[:, :, i] = 1.0 - similarities
        
        # Weight by the frame distance and sum over all previous frames for each current frame
        weights = torch.arange(effective_window, 0, -1, device=features.device) / effective_window  # [W]

        weighted_differences = differences * weights.unsqueeze(0).unsqueeze(0)  # Broadcast to [B, T-i-W, W]
        # Mean over the batch and sequence length
        loss = weighted_differences.mean()
        return self.weight * loss

class Local_loss(nn.Module):
    def __init__(self):
        super(Local_loss, self).__init__()

    def temporal_continuity_loss(self, pred, target, window_size=1):
        """
        只比较当前帧中标签为1的点与前几帧中同样位置也标签为1的点之间的预测值差异         每个窗口位置先计算平均损失
        Args:
            pred: 预测值，形状为 [B, T, F]
            target: 目标值，形状为 [B, T, F]
            window_size: 向前考虑的时间窗口大小
            epsilon: 数值稳定性的小常数

        Returns:
            时间维度上的连续性损失
        """
        # 确保输入维度正确
        assert pred.dim() == 3 and target.dim() == 3, "输入应为3维张量 [B, T, F]"
        assert pred.shape == target.shape, "预测和目标形状必须相同"

        B, T, F = pred.shape
        device = pred.device
        if T <= window_size:
            return torch.tensor(0.0, device=device)

        # 找到目标中值为1的点
        target_ones = (target == 1).float()  # [B, T, F]

        # 从第window_size个时间帧开始计算，确保有足够的前导帧
        current_ones = target_ones[:, window_size:, :]  # [B, T-window_size, F]
        current_pred = pred[:, window_size:, :]  # [B, T-window_size, F]

        # 创建存储所有窗口位置平均损失的列表
        window_avg_losses = []
        for w in range(1, window_size + 1):

            previous_ones = target_ones[:, window_size - w:T - w, :]  # [B, T-window_size, F]
            previous_pred = pred[:, window_size - w:T - w, :]  # [B, T-window_size, F

            both_one_mask = current_ones * previous_ones  # [B, T-window_size, F] 创建掩码，找出当前帧和前w帧都是标签为1的位置
            valid_count = both_one_mask.sum().item()

            # 如果没有有效点，跳过当前窗口
            if valid_count == 0:
                continue

            # 计算当前帧与前w帧预测值的差异平方，仅在两帧都为1的位置
            diff_squared = (current_pred - previous_pred).pow(2)  # [B, T-window_size, F]
            masked_diff = diff_squared * both_one_mask  # [B, T-window_size, F]

            # 计算平均损失
            window_avg_loss = masked_diff.sum() / valid_count
            window_avg_losses.append(window_avg_loss)

        # 如果没有有效窗口，返回零损失
        if not window_avg_losses:
            return torch.tensor(0.0, device=device)

        # 计算所有窗口平均损失的平均值
        avg_loss = torch.stack(window_avg_losses).mean()

        return avg_loss

    def frequency_edge_loss(self, pred, target, window_size=2, epsilon=1e-8):
        """
        Args:
            pred: 预测值，形状为 [B, T, F]
            target: 目标值，形状为 [B, T, F]
            window_size: 上下考虑的频率窗口大小
            epsilon: 数值稳定性的小常数
        Returns:
            频率维度上的边缘损失
        """
        B, T, F = pred.shape
        device = pred.device

        # 如果频率维度太小，则返回零损失
        if F <= window_size:
            return torch.tensor(0.0, device=device)
        ones = (target == 1)
        zeros = (target == 0)
        center_indices = torch.nonzero(ones, as_tuple=True)    # 查找标签为1的位置
        if len(center_indices[0]) == 0:
            return torch.tensor(0.0, device=device)

        b_idx, t_idx, f_idx = center_indices    # 提取中心点的批次、时间和频率索引
        center_values = pred[b_idx, t_idx, f_idx]  # [N]

        all_diffs = []
        all_valid_counts = []

        for offset in range(-window_size, window_size + 1):
            if offset == 0:
                continue

            offset_f = f_idx + offset   # 计算偏移后的频率索引
            valid = (offset_f >= 0) & (offset_f < F)    # 过滤有效的索引（在范围内）
            if not valid.any():
                continue

            # 提取有效索引
            valid_b = b_idx[valid]
            valid_t = t_idx[valid]
            valid_f = offset_f[valid]
            valid_centers = center_values[valid]

            is_zero = zeros[valid_b, valid_t, valid_f]  # 检查偏移量中是否是标签为0
            if not is_zero.any():
                continue

            # 最终有效的位置
            final_b = valid_b[is_zero]  # is_zero里的是valid_b中标签为0的位置，bool索引
            final_t = valid_t[is_zero]
            final_f = valid_f[is_zero]
            final_centers = valid_centers[is_zero]

            offset_preds = pred[final_b, final_t, final_f]

            # 计算损失：我们希望预测值差异大（差异的平方接近1）
            # 使用1-差异平方，这样差异大时损失小
            diffs = 1.0 - (offset_preds - final_centers).pow(2)

            # 收集此偏移的损失
            all_diffs.append(diffs.sum())
            all_valid_counts.append(len(diffs))

        # 计算总损失
        if not all_diffs:  # 如果没有有效点
            return torch.tensor(0.0, device=device)

        total_diff = sum(all_diffs)
        total_count = sum(all_valid_counts) + epsilon

        return total_diff / total_count

    def forward(self, pred, target, temporal_window=2, freq_window=2, alpha=0.5):
        """
        结合时间连续性损失和频率边缘损失
        Args:
            pred: 预测值，形状为 [B, T, F]
            target: 目标值，形状为 [B, T, F]
            temporal_window: 时间窗口大小
            freq_window: 频率窗口大小
            alpha: 平衡两种损失的权重
        Returns:
            组合的局部结构损失
        """
        cont_loss = self.temporal_continuity_loss(pred, target, temporal_window)
        # edge_loss = self.frequency_edge_loss(pred, target, freq_window) # TODO 在当前标签标准下边缘损失无效
        total_loss = cont_loss
        return total_loss

@dataclass
class LineSpecDetecModelConfig(
    SpecModuleConfig,
    Conv1dEncoderModuleConfig,
    TransformerDecoderModuleConfig
):
    freq_num: int = 300
    frame_num: int = 150
    frame_num_val: int = 150
    subspace_num: int = 10
    batch_size: int = 1
    Conv1d_output_channel: int = 32
    Transformer_input_dim: int = 256

    ConsistencyLoss_windows_size: int = 1
    ConsistencyLoss_weight: float = 0.1
    local_loss_weight: float = 0.5
    use_ConsistencyLoss: bool = False
    use_local_loss: bool = False
    use_random_length: bool = True
    flip: bool = True
    local_norm: bool = True

    pass

class LineSpecDetecModel(LightningModule):
    def __init__(
        self,
        cfg: LineSpecDetecModelConfig
    ):
        super().__init__()
        self.feature = SpecModule(cfg)
        self.encoder = Conv1dEncoderModule(cfg)
        self.decoder = TransformerDecoderModule(cfg)
        self.BCELoss = nn.BCEWithLogitsLoss()
        self.ConsistencyLoss = TemporalConsistencyLoss(cfg.ConsistencyLoss_windows_size, cfg.ConsistencyLoss_weight)
        self.pool1d = nn.AdaptiveAvgPool1d(1)
        self.use_ConsistencyLoss = cfg.use_ConsistencyLoss
        self.use_local_loss = cfg.use_local_loss
        self.local_loss_weight = cfg.local_loss_weight
        self.local_loss = Local_loss()
        self.use_random_length = cfg.use_random_length
        self.sigmoid = nn.Sigmoid()

        self.freq_num = cfg.freq_num
        self.batch_size = cfg.batch_size
        self.frame_num_max = cfg.frame_num # 设置最大帧长
        self.frame_num_val = cfg.frame_num_val # 验证集的帧长 首先以固定帧长进行
        self.frame_num = cfg.frame_num // 2 # 初始化帧长
        self.subspace_num = cfg.subspace_num
        num = (self.freq_num - self.subspace_num) // (self.subspace_num // 2) + 1
        self.proj = nn.Linear(cfg.Conv1d_output_channel * num, cfg.Transformer_input_dim)
        self.output_proj = nn.Linear(cfg.Transformer_input_dim, cfg.freq_num)
        self.local_norm = cfg.local_norm

        self.flip = cfg.flip
        self.p_flip = 0.5
        self.step = 0

    def on_after_backward(self) -> None:
        self.step += 1

    def preprocess(self, x, label=None):
        """
        x: B F T
        add OTA filter
        add data augmetation
        """
        x, _ = extract_compensated_spectrum(x) # 背景均衡

        frame_start = torch.randint(0, 6, (1,), device=x.device).item()
        x = x[:, 0:self.freq_num, frame_start:frame_start + self.frame_num]
        x = x.transpose(1,2) # B T F 每一列是频率
        print(x.shape)

        if label is not None:
            label = label.squeeze(1)
            label = label[:, frame_start:frame_start + self.frame_num, :]
            # 随机进行水平或垂直翻转
        if self.flip:
            if torch.rand(1) < self.p_flip:
                x = torch.flip(x, dims=[2])  # 水平翻转图像
                if label is not None:
                    label = torch.flip(label, dims=[2])  # 水平翻转标签
            if torch.rand(1) < self.p_flip:
                x = torch.flip(x, dims=[1])  # 垂直翻转图像
                if label is not None:   
                    label = torch.flip(label, dims=[1])  # 垂直翻转标签

        x_feat = x.clone()

        x_unfold = x.unfold(dimension=2, size=self.subspace_num, step=self.subspace_num//2)
        print(x_unfold.shape)
        x_unfold = x_unfold.reshape(-1, 1, self.subspace_num)
        print(x_unfold.shape)

        x_norm = x_unfold.clone()
        min_vals = torch.min(x_norm, dim=2, keepdim=True).values
        max_vals = torch.max(x_norm, dim=2, keepdim=True).values
        x_norm = (x_norm - min_vals) / (max_vals - min_vals + 1e-9)

        if label is not None:
            label_unfold = label.unfold(dimension=2, size=self.subspace_num, step=self.subspace_num//2)
            label_unfold = label_unfold.reshape(-1, 1, self.subspace_num)
            return x_feat, x_norm, label_unfold
        else:
            # 如果没有提供标签，则根据能量分布生成伪标签
            x_left = torch.roll(x_norm, shifts=1, dims=2)
            x_right = torch.roll(x_norm, shifts=-1, dims=2)
            
            # 找出局部峰值点（中间点比两边高）
            peak_mask_local = (x_norm > x_left) & (x_norm > x_right)
            peak_mask_local[:, :, 0] = False  # 排除第一个点
            peak_mask_local[:, :, -1] = False  # 排除最后一个点

            mean_values = torch.mean(x_norm, dim=2, keepdim=True)
            mean_mask = (x_norm > mean_values)

            # 合并两个条件：局部峰值且大于均值
            peak_mask = peak_mask_local & mean_mask # shape B 1 L
            label_unfold = x_norm * peak_mask.to(x_norm.device)
            return x_feat, x_norm, label_unfold

        # Strategy1 one-hot hard label
        # Strategy2 one-hot with weights soft label

    def preprocess_input_only(self, x, label):
        """
        x: B F T
        add OTA filter
        add data augmetation
        只对x进行拆分 之后解码器进行还原
        """
        x, _ = extract_compensated_spectrum(x) # 背景均衡
        frame_start = torch.randint(0, 80, (1,), device=x.device).item()
        x = x[:, 0:self.freq_num, frame_start:frame_start + self.frame_num_max]
        x = x.transpose(1, 2) # B T F 每一列是频率
        label = label.squeeze(1)
        label = label[:, frame_start:frame_start + self.frame_num_max, :]

        if self.use_random_length: # 每个batch随机长度进行训练
            self.frame_num = torch.randint(self.frame_num_max // 2, self.frame_num_max, (1,), device=x.device).item()
            x = x[:, :self.frame_num, :]
            label = label[:, :self.frame_num]
        else:
            self.frame_num = self.frame_num_max

        x_feat = x.clone()

        x_unfold = x.unfold(dimension=2, size=self.subspace_num, step=self.subspace_num//2)
        x_unfold = x_unfold.reshape(-1, 1, self.subspace_num)

        x_norm = x_unfold.clone()
        min_vals = torch.min(x_norm, dim=2, keepdim=True).values
        max_vals = torch.max(x_norm, dim=2, keepdim=True).values
        x_norm = (x_norm - min_vals) / (max_vals - min_vals + 1e-9)

        return x_feat, x_norm, label       

    def preprocess_spec_inference(self, x, label):
        """
        x: B T F
        add OTA filter
        add data augmetation
        只对x进行拆分 之后解码器进行还原
        """
        x, x_norm_global = extract_compensated_spectrum(x.transpose(1, 2)) # 背景均衡
        x = x.transpose(1, 2)
        x_norm_global = x_norm_global.transpose(1, 2)
        x_feat = x.clone()

        # 测试时推理帧长由外部确定
        x = x[:, :, :self.freq_num]
        x_norm_global = x_norm_global[:, :, :self.freq_num]
        label = label[:, :, :self.freq_num]

        if self.local_norm:

            x_unfold = x.unfold(dimension=2, size=self.subspace_num, step=self.subspace_num//2)
            x_unfold = x_unfold.reshape(-1, 1, self.subspace_num)

            x_norm = x_unfold.clone()
            min_vals = torch.min(x_norm, dim=2, keepdim=True).values
            max_vals = torch.max(x_norm, dim=2, keepdim=True).values
            x_norm = (x_norm - min_vals) / (max_vals - min_vals + 1e-9)

        else:

            x_unfold = x_norm_global.unfold(dimension=2, size=self.subspace_num, step=self.subspace_num//2)
            x_unfold = x_unfold.reshape(-1, 1, self.subspace_num)
            x_norm = x_unfold 

        return x_feat, x_norm, label

    def preprocess_spec_train(self, x, label):
        """
        x: B T F
        add OTA filter
        add data augmetation
        只对x进行拆分 之后解码器进行还原
        """
        B, T, F = x.shape
        x, x_norm_global = extract_compensated_spectrum(x.transpose(1, 2)) # 背景均衡
        x = x.transpose(1, 2) # B T F
        x_norm_global = x_norm_global.transpose(1, 2)
        x_feat = x.clone()
            
        # 每个batch随机长度进行训练 长度范围为设定的长度上下两个区间内
        if self.use_random_length:

            half_frame_num_max = self.frame_num_max // 2
            frame_start = torch.randint(0, T - self.frame_num_max - 1 - half_frame_num_max, (1,), device=x.device).item()
            x = x[:, frame_start:frame_start + self.frame_num_max + half_frame_num_max, :self.freq_num]
            x_norm_global = x_norm_global[:, frame_start:frame_start + self.frame_num_max + half_frame_num_max, :self.freq_num]
            label = label[:, frame_start:frame_start + self.frame_num_max + half_frame_num_max, :self.freq_num]

            self.frame_num = torch.randint(half_frame_num_max, min(self.frame_num_max + half_frame_num_max, T), (1,), device=x.device).item() # 随机帧长
            x = x[:, :self.frame_num, :]
            x_norm_global = x_norm_global[:, :self.frame_num, :]
            label = label[:, :self.frame_num, :]

        else:
            # 随机裁剪时间 限定频率范围
            frame_start = torch.randint(0, T - self.frame_num_max - 1, (1,), device=x.device).item()
            x = x[:, frame_start:frame_start + self.frame_num_max, :self.freq_num]
            x_norm_global = x_norm_global[:, frame_start:frame_start + self.frame_num_max, :self.freq_num]
            label = label[:, frame_start:frame_start + self.frame_num_max, :self.freq_num]
            self.frame_num = self.frame_num_max

        if self.local_norm:

            x_unfold = x.unfold(dimension=2, size=self.subspace_num, step=self.subspace_num//2)
            x_unfold = x_unfold.reshape(-1, 1, self.subspace_num)

            x_norm = x_unfold.clone()
            min_vals = torch.min(x_norm, dim=2, keepdim=True).values
            max_vals = torch.max(x_norm, dim=2, keepdim=True).values
            x_norm = (x_norm - min_vals) / (max_vals - min_vals + 1e-9)

        else:

            x_unfold = x_norm_global.unfold(dimension=2, size=self.subspace_num, step=self.subspace_num//2)
            x_unfold = x_unfold.reshape(-1, 1, self.subspace_num)
            x_norm = x_unfold    

        return x_feat, x_norm, label

    def forward(self, x: Tensor, label: Tensor = None):

        # with torch.cuda.amp.autocast(False):
        #     x = self.feature(x)
        #     _, x, label = self.preprocess_input_only(x, label)
        
        # 直接对仿真的频谱图处理

        x = x.squeeze_(1)
        label = label.squeeze_(1)
        with torch.cuda.amp.autocast(False):
            _, x, label = self.preprocess_spec_train(x, label)

        encoded = self.encoder(x.unsqueeze_(1))
        encoded = self.pool1d(encoded)
        encoded = encoded.reshape(self.batch_size, self.frame_num, -1)
        encoded = self.proj(encoded)

        pred = self.decoder(encoded)
        pred = self.output_proj(pred)
        pred_sigmoid = self.sigmoid(pred)

        if self.use_ConsistencyLoss:
            loss = self.BCELoss(pred, label) + self.ConsistencyLoss(encoded)
        else:
            loss = self.BCELoss(pred, label)

        if self.use_local_loss:
            local_loss = self.local_loss(pred_sigmoid, label)
            loss = loss + local_loss * self.local_loss_weight
        else:
            local_loss = torch.tensor(0.0, device=pred.device)

        return local_loss, loss

    def debug(self, x: Tensor, label = None):
        
        b, t, f = x.shape
        x = x.squeeze_(1)
        label = label.squeeze_(1)
        with torch.cuda.amp.autocast(False):
            _, x, label = self.preprocess_spec_train(x, label)

        print(f'x shape: {x.shape}')
        encoded = self.encoder(x.unsqueeze_(1))
        print(f'Encoded shape after encoder: {encoded.shape}')
        encoded = self.pool1d(encoded)
        print(f'Encoded shape after pool1d: {encoded.shape}')
        encoded = encoded.reshape(b, t, -1)
        print(f'Encoded shape after reshaping: {encoded.shape}')
        encoded = self.proj(encoded)
        print(f'Encoded shape after projection: {encoded.shape}')
        pred = self.decoder(encoded)        
        print(f'Pred shape after decoding: {pred.shape}')

    def forward_val(self, x: Tensor, label: Tensor = None):

        # 针对仿真的频谱图处理
        x = x.squeeze_(1)
        b, t = x.shape[0], x.shape[1]
        label = label.squeeze_(1)
        with torch.cuda.amp.autocast(False):
            x_feat, x, label = self.preprocess_spec_inference(x, label)
        
        encoded = self.encoder(x.unsqueeze_(1))
        encoded = self.pool1d(encoded)
        encoded = encoded.reshape(b, self.frame_num_val, -1)

        encoded = self.proj(encoded)

        pred = self.decoder(encoded)
        pred = self.output_proj(pred)
        pred_sigmoid = self.sigmoid(pred)

        if self.use_ConsistencyLoss:
            loss = self.BCELoss(pred, label) + self.ConsistencyLoss(encoded)
        else:
            loss = self.BCELoss(pred, label)

        if self.use_local_loss:
            local_loss = self.local_loss(pred_sigmoid, label)
            loss = loss + local_loss * self.local_loss_weight
        else:
            local_loss = torch.tensor(0.0, device=pred.device)

        return local_loss, loss, pred_sigmoid, label

    def forward_inference(self, x: Tensor, label: Tensor = None):

        # 针对仿真的频谱图处理
        x = x.squeeze_(1)
        b, t = x.shape[0], x.shape[1]
        label = label.squeeze_(1)
        with torch.cuda.amp.autocast(False):
            x_feat, x, label = self.preprocess_spec_inference(x, label)

        encoded = self.encoder(x.unsqueeze_(1))
        encoded = self.pool1d(encoded)
        encoded = encoded.reshape(b, t, -1)
        encoded = self.proj(encoded)

        pred = self.decoder(encoded)
        pred = self.output_proj(pred)
        pred_sigmoid = self.sigmoid(pred)

        if self.use_ConsistencyLoss:
            loss = self.BCELoss(pred, label) + self.ConsistencyLoss(encoded)
        else:
            loss = self.BCELoss(pred, label)

        if self.use_local_loss:
            local_loss = self.local_loss(pred_sigmoid, label)
            loss = loss + local_loss * self.local_loss_weight
        else:
            local_loss = torch.tensor(0.0, device=pred.device)

        return x_feat, pred_sigmoid, label    
        
    @staticmethod
    def build(
        cfg: LineSpecDetecModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = LineSpecDetecModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            keys = model.load_state_dict(sd, strict=True)
            print(f'LineSpecDetecModel load checkpoint {checkpoint} with {keys}')
        return model
