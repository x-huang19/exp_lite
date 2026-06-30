from collections import OrderedDict
from dataclasses import dataclass
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.FLDNet import FLDNetModule, FLDNetModuleConfig, CompositeLoss
from src.module.DualBranchFLDNet import DualBranchFLDNet, DualBranchFLDNetModuleConfig
from src.module.DualBranchFLDNet_v2 import DualBranchFLDNet as DualBranchFLDNet_v2
from src.module.BiSeNetV2 import BiSeNetV2Module, BiSeNetV2ModuleConfig
from src.module.TransFuse import TransFuseModule, TransFuseModuleConfig
from src.module.SwinUNet import SwinUNetModule, SwinUNetModuleConfig
# from src.module.feature import MelSpecModule, MelSpecModuleConfig, SpecModuleConfig, SpecModule

# from src.module.feature import MelSpecModuleConfig, SpecModuleConfig
from src.optim.loss.focal_loss import FocalLossConfig, FocalLoss
from src.optim.loss.mask_balanced_bce import MaskedBalancedBCELossConfig, MaskedBalancedBCELoss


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

@dataclass
class FLDNetModelConfig(
    FLDNetModuleConfig,
    DualBranchFLDNetModuleConfig,
    BiSeNetV2ModuleConfig,
    TransFuseModuleConfig,
    SwinUNetModuleConfig,
    # SpecModuleConfig,
    FocalLossConfig,
    MaskedBalancedBCELossConfig
):
    # model_type: "FLDNet" | "DualBranchFLDNet" | "DualBranchFLDNet_v2" | "BiSeNetV2" | "TransFuse" | "SwinUNet"
    model_type: str = "FLDNet"
    is_random_length_train: bool = False
    frame_num_max: int = 64
    freq_num: int = 256
    use_ls_loss: bool = False
    use_focal_loss: bool = False
    use_mask_balance_loss: bool = False
    ls_loss_weight: float = 0
    use_pair_consistency: bool = False
    pair_consistency_weight: float = 0.1
    
class FLDNetModel(LightningModule):
    def __init__(
        self,
        cfg: FLDNetModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        # self.feature = SpecModule(cfg)
        if cfg.model_type == 'FLDNet':
            self.encoder = FLDNetModule(cfg)
        elif cfg.model_type == 'DualBranchFLDNet':
            if cfg.cnn_input_channel != 1:
                raise ValueError(f"DualBranchFLDNet expects cnn_input_channel=1, got {cfg.cnn_input_channel}")
            if cfg.out_channels != 1:
                raise ValueError(f"DualBranchFLDNet expects out_channels=1, got {cfg.out_channels}")
            self.encoder = DualBranchFLDNet(cfg)
        elif cfg.model_type == 'DualBranchFLDNet_v2':
            if cfg.cnn_input_channel != 1:
                raise ValueError(f"DualBranchFLDNet_v2 expects cnn_input_channel=1, got {cfg.cnn_input_channel}")
            if cfg.out_channels != 1:
                raise ValueError(f"DualBranchFLDNet_v2 expects out_channels=1, got {cfg.out_channels}")
            self.encoder = DualBranchFLDNet_v2(cfg)
        elif cfg.model_type == 'BiSeNetV2':
            if cfg.BiSeNetV2_input_channel != 1:
                raise ValueError(
                    f"BiSeNetV2 expects BiSeNetV2_input_channel=1, got {cfg.BiSeNetV2_input_channel}"
                )
            if cfg.BiSeNetV2_num_classes != 1:
                raise ValueError(
                    f"BiSeNetV2 expects BiSeNetV2_num_classes=1, got {cfg.BiSeNetV2_num_classes}"
                )
            self.encoder = BiSeNetV2Module(cfg)
        elif cfg.model_type == 'TransFuse':
            if cfg.TransFuse_input_channel != 1:
                raise ValueError(
                    f"TransFuse expects TransFuse_input_channel=1, got {cfg.TransFuse_input_channel}"
                )
            if cfg.TransFuse_num_classes != 1:
                raise ValueError(
                    f"TransFuse expects TransFuse_num_classes=1, got {cfg.TransFuse_num_classes}"
                )
            self.encoder = TransFuseModule(cfg)
        elif cfg.model_type == 'SwinUNet':
            if cfg.swin_unet_input_channel != 1:
                raise ValueError(
                    f"SwinUNet expects swin_unet_input_channel=1, got {cfg.swin_unet_input_channel}"
                )
            if cfg.swin_unet_out_channels != 1:
                raise ValueError(
                    f"SwinUNet expects swin_unet_out_channels=1, got {cfg.swin_unet_out_channels}"
                )
            self.encoder = SwinUNetModule(cfg)
        else:
            raise ValueError(f"invalid model_type: {cfg.model_type}")
        
        if cfg.use_mask_balance_loss:
            self.loss = MaskedBalancedBCELoss(cfg)
        elif cfg.use_focal_loss:
            self.loss = FocalLoss(cfg)
        else:
            self.loss = nn.BCEWithLogitsLoss()

        self.ls_loss = CompositeLoss()
        self.use_ls_loss = cfg.use_ls_loss
        self.ls_loss_weight = cfg.ls_loss_weight

        self.sigmoid = nn.Sigmoid()
        self.frame_num_max = cfg.frame_num_max
        self.freq_num = cfg.freq_num
        self.is_random_length_train = cfg.is_random_length_train
        self.use_pair_consistency = cfg.use_pair_consistency
        self.pair_consistency_weight = cfg.pair_consistency_weight

    def preprocess_feat(self, x: Tensor, label: Tensor):
        """
        x: B T F
        add OTA filter
        """
        B, T, F = x.shape
        x, x_norm_global = extract_compensated_spectrum(x.transpose(1, 2)) # 背景均衡
        x = x.transpose(1, 2) # B T F
        x_norm_global = x_norm_global.transpose(1, 2)
        x_feat = x_norm_global.clone()
            
        # 如果是固定长度训练，则随机裁剪时间 限定频率范围
        if not self.is_random_length_train:
            if T == self.frame_num_max:
                frame_start = 0
            else:
                frame_start = torch.randint(0, T - self.frame_num_max, (1,), device=x.device).item()
            x = x[:, frame_start:frame_start + self.frame_num_max, :self.freq_num]
            x_norm_global = x_norm_global[:, frame_start:frame_start + self.frame_num_max, :self.freq_num]
            label = label[:, frame_start:frame_start + self.frame_num_max, :self.freq_num]
        else:
        # 随机长度训练由输入长度直接决定 只进行频率维度裁剪
            x = x[:, :, :self.freq_num]
            x_norm_global = x_norm_global[:, :, :self.freq_num]
            label = label[:, :, :self.freq_num]            
        
        return x_feat, x_norm_global, label

    def preprocess_feat_with_frame_start(self, x: Tensor, label: Tensor, frame_start: int = None):
        """
        x: B T F
        add OTA filter, with optional fixed frame_start for paired samples
        """
        B, T, F = x.shape
        x, x_norm_global = extract_compensated_spectrum(x.transpose(1, 2))
        x = x.transpose(1, 2)
        x_norm_global = x_norm_global.transpose(1, 2)
        x_feat = x_norm_global.clone()

        if not self.is_random_length_train:
            if frame_start is None:
                if T == self.frame_num_max:
                    frame_start = 0
                else:
                    frame_start = torch.randint(0, T - self.frame_num_max, (1,), device=x.device).item()
            x = x[:, frame_start:frame_start + self.frame_num_max, :self.freq_num]
            x_norm_global = x_norm_global[:, frame_start:frame_start + self.frame_num_max, :self.freq_num]
            label = label[:, frame_start:frame_start + self.frame_num_max, :self.freq_num]
        else:
            x = x[:, :, :self.freq_num]
            x_norm_global = x_norm_global[:, :, :self.freq_num]
            label = label[:, :, :self.freq_num]
            frame_start = None

        return x_feat, x_norm_global, label, frame_start

    def _forward_logits_and_loss(self, x: Tensor, label: Tensor, frame_start: int = None):
        x = x.squeeze_(1)
        label = label.squeeze_(1)
        _, x, label, frame_start = self.preprocess_feat_with_frame_start(x, label, frame_start)
        x = self.encoder(x.unsqueeze_(1))
        pred = torch.squeeze(x, dim=1)

        loss = self.loss(pred, label)
        if self.use_ls_loss:
            ls_loss = self.ls_loss(pred, label)
            loss = loss + ls_loss * self.ls_loss_weight
        else:
            ls_loss = torch.tensor(0.0, device=pred.device)

        return pred, loss, ls_loss, frame_start

    def preprocess_inference(self, x: Tensor, label: Tensor):
        """
        x: B T F
        add OTA filter
        """
        B, T, F = x.shape
        x, x_norm_global = extract_compensated_spectrum(x.transpose(1, 2)) # 背景均衡
        x = x.transpose(1, 2) # B T F
        x_norm_global = x_norm_global.transpose(1, 2)
        x_feat = x_norm_global.clone()
            
        x_norm_global = x_norm_global[:, :, :self.freq_num]
        label = label[:, :, :self.freq_num]

        return x_feat, x_norm_global, label

    def preprocess_x(self, x:Tensor):

        x, x_norm_global = extract_compensated_spectrum(x.transpose(1, 2)) # 背景均衡
        x = x.transpose(1, 2) # B T F
        x_norm_global = x_norm_global.transpose(1, 2)
        x_feat = x_norm_global.clone()
        x_norm_global = x_norm_global[:, :, :self.freq_num]

        return x_feat, x_norm_global

    def forward_train(self, x: Tensor, label: Tensor):
        """
            x : spec B 1 T F
            label: label_matrix B, T, F
        """
        # with torch.cuda.amp.autocast(False):
        #     x = self.feature(x) # B F T 256*500
        x = x.squeeze_(1)
        label = label.squeeze_(1)
        _, x, label = self.preprocess_feat(x, label)
        
        x = self.encoder(x.unsqueeze_(1)) # B 1 64 256
        pred = torch.squeeze(x, dim=1) # logits 

        loss = self.loss(pred, label)
        if self.use_ls_loss:
            ls_loss = self.ls_loss(pred, label)
            loss = loss + ls_loss * self.ls_loss_weight
        else:
            ls_loss = torch.tensor(0.0, device=pred.device)

        return ls_loss, loss

    def forward(self, x: Tensor):
        pred = self.encoder(x)
        return self.sigmoid(pred)
    
    def forward_val(self, x: Tensor, label:Tensor):

        x = x.squeeze_(1)
        label = label.squeeze_(1)
        _, x, label = self.preprocess_feat(x, label)
        
        x = self.encoder(x.unsqueeze_(1)) # B 1 64 256
        pred = torch.squeeze(x, dim=1)

        loss = self.loss(pred, label)
        if self.use_ls_loss:
            ls_loss = self.ls_loss(pred, label)
            loss = loss + ls_loss * self.ls_loss_weight
        else:
            ls_loss = torch.tensor(0.0, device=pred.device)

        return ls_loss, loss, self.sigmoid(pred), label

    def forward_inference(self, x: Tensor, label: Tensor, return_features: bool = False):

        x = x.squeeze_(1)
        label = label.squeeze_(1)
        x_feat, x, label = self.preprocess_inference(x, label)

        features = None
        if return_features and hasattr(self.encoder, "forward_with_features"):
            x, features = self.encoder.forward_with_features(x.unsqueeze_(1))
        else:
            x = self.encoder(x.unsqueeze_(1)) # B 1 64 256
        pred = torch.squeeze(x, dim=1)

        if return_features:
            return x_feat, self.sigmoid(pred), label, features
        return x_feat, self.sigmoid(pred), label    

    def forward_inference_x(self, x:Tensor):

        x = x.squeeze_(1)
        x_feat, x = self.preprocess_x(x)

        x = self.encoder(x.unsqueeze_(1)) # B 1 64 256
        pred = torch.squeeze(x, dim=1)

        return x_feat, self.sigmoid(pred)

    def forward_pair(self, pos_x: Tensor, pos_label: Tensor, neg_x: Tensor, neg_label: Tensor):
        pos_pred, pos_loss, _, frame_start = self._forward_logits_and_loss(pos_x, pos_label, None)
        neg_pred, neg_loss, _, _ = self._forward_logits_and_loss(neg_x, neg_label, frame_start)

        consistency = F.mse_loss(pos_pred, neg_pred)
        total_loss = pos_loss + neg_loss + consistency * self.pair_consistency_weight

        return consistency, total_loss

    def forward_inference_pair(self, pos_x: Tensor, pos_label: Tensor, neg_x: Tensor, neg_label: Tensor):
        pos_x = pos_x.squeeze_(1)
        pos_label = pos_label.squeeze_(1)
        neg_x = neg_x.squeeze_(1)
        neg_label = neg_label.squeeze_(1)

        _, pos_x_proc, _ = self.preprocess_inference(pos_x, pos_label)
        _, neg_x_proc, _ = self.preprocess_inference(neg_x, neg_label)

        pos_pred = self.encoder(pos_x_proc.unsqueeze_(1))
        pos_pred = torch.squeeze(pos_pred, dim=1)
        neg_pred = self.encoder(neg_x_proc.unsqueeze_(1))
        neg_pred = torch.squeeze(neg_pred, dim=1)

        consistency = F.mse_loss(self.sigmoid(pos_pred), self.sigmoid(neg_pred))
        return self.sigmoid(pos_pred), self.sigmoid(neg_pred), consistency
     
    @staticmethod
    def build(
        cfg: FLDNetModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = FLDNetModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                key = k[6:]
                if key.endswith("attn_mask"):
                    continue
                sd[key] = v
            keys = model.load_state_dict(sd, strict=False)
            print(f'FLDNetModel load checkpoint {checkpoint} with {keys}')
            
        return model
