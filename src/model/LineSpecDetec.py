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

@dataclass
class LineSpecDetecModelConfig(
    SpecModuleConfig,
    Conv1dEncoderModuleConfig,
    TransformerDecoderModuleConfig
):
    freq_num: int = 300
    frame_num: int = 150
    subspace_num: int = 10
    batch_size: int = 1
    Conv1d_output_channel: int = 32
    Transformer_input_dim: int = 256

    ConsistencyLoss_windows_size: int = 1
    ConsistencyLoss_weight: float = 0.1
    use_ConsistencyLoss: bool = False
    flip: bool = True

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

        self.freq_num = cfg.freq_num
        self.batch_size = cfg.batch_size
        self.frame_num = cfg.frame_num
        self.subspace_num = cfg.subspace_num
        num = (self.freq_num - self.subspace_num) // (self.subspace_num // 2) + 1
        self.proj = nn.Linear(cfg.Conv1d_output_channel * num, cfg.Transformer_input_dim)
        self.output_proj = nn.Linear(cfg.Transformer_input_dim, cfg.freq_num)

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

        frame_start = torch.randint(0, 150, (1,), device=x.device).item()
        x = x[:, 0:self.freq_num, frame_start:frame_start + self.frame_num]
        x = x.transpose(1, 2) # B T F 每一列是频率
        label = label.squeeze(1)
        label = label[:, frame_start:frame_start + self.frame_num, :]

        # 随机进行水平或垂直翻转
        if self.flip:
            if torch.rand(1) < self.p_flip:
                x = torch.flip(x, dims=[2])  # 水平翻转图像
                label = torch.flip(label, dims=[2])  # 水平翻转标签
            if torch.rand(1) < self.p_flip:
                x = torch.flip(x, dims=[1])  # 垂直翻转图像
                label = torch.flip(label, dims=[1])  # 垂直翻转标签

        x_feat = x.clone()

        x_unfold = x.unfold(dimension=2, size=self.subspace_num, step=self.subspace_num//2)
        x_unfold = x_unfold.reshape(-1, 1, self.subspace_num)

        x_norm = x_unfold.clone()
        min_vals = torch.min(x_norm, dim=2, keepdim=True).values
        max_vals = torch.max(x_norm, dim=2, keepdim=True).values
        x_norm = (x_norm - min_vals) / (max_vals - min_vals + 1e-9)

        return x_feat, x_norm, label       

    def preprocess_inference(self, x, label):
        """
        x: B F T
        add OTA filter
        add data augmetation
        只对x进行拆分 之后解码器进行还原
        """
        x, _ = extract_compensated_spectrum(x) # 背景均衡
        x = x.transpose(1, 2) # B T F 每一列是频率
        label = label.squeeze(1)

        # 随机进行水平或垂直翻转
        if self.flip:
            if torch.rand(1) < self.p_flip:
                x = torch.flip(x, dims=[2])  # 水平翻转图像
                label = torch.flip(label, dims=[2])  # 水平翻转标签
            if torch.rand(1) < self.p_flip:
                x = torch.flip(x, dims=[1])  # 垂直翻转图像
                label = torch.flip(label, dims=[1])  # 垂直翻转标签

        x_feat = x.clone()

        x_unfold = x.unfold(dimension=2, size=self.subspace_num, step=self.subspace_num//2)
        x_unfold = x_unfold.reshape(-1, 1, self.subspace_num)

        x_norm = x_unfold.clone()
        min_vals = torch.min(x_norm, dim=2, keepdim=True).values
        max_vals = torch.max(x_norm, dim=2, keepdim=True).values
        x_norm = (x_norm - min_vals) / (max_vals - min_vals + 1e-9)

        return x_feat, x_norm, label

    def forward(self, x: Tensor, label: Tensor = None):

        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
            _, x, label = self.preprocess_input_only(x, label)

        encoded = self.encoder(x.unsqueeze_(1))
        encoded = self.pool1d(encoded)
        encoded = encoded.reshape(self.batch_size, self.frame_num, -1)
        encoded = self.proj(encoded)

        loss_Consistency = self.ConsistencyLoss(encoded)
        
        pred = self.decoder(encoded)
        pred = self.output_proj(pred)

        if self.use_ConsistencyLoss:
            loss = self.BCELoss(pred, label) + loss_Consistency
        else:
            loss = self.BCELoss(pred, label)
            
        return loss_Consistency, loss

    def debug(self, x: Tensor, label = None):

        _, x, label = self.preprocess(x, label)
        encoded = self.encoder(x.unsqueeze_(1))
        encoded = self.pool1d(encoded)

        encoded = encoded.reshape(self.batzh_size, self.frame_num, -1)
        print(f'Encoded shape after reshaping: {encoded.shape}')
        encoded = self.proj(encoded)
        print(f'Encoded shape after projection: {encoded.shape}')
        pred = self.decoder(encoded)        
        print(f'Pred shape after decoding: {pred.shape}')

    def inference(self, x: Tensor, label: Tensor = None):

        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
            x_feat, x, label = self.preprocess_input_only(x, label)

        encoded = self.encoder(x.unsqueeze_(1))
        encoded = self.pool1d(encoded)
        encoded = encoded.reshape(self.batch_size, self.frame_num, -1)
        encoded = self.proj(encoded)

        pred = self.decoder(encoded)
        pred = self.output_proj(pred)
        
        return x_feat, pred, label
    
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
