from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.optim.loss.base_classification_loss import (
    BaseClassificationLoss, BaseClassificationLossConfig)

@dataclass
class MaskedBalancedBCELossConfig(BaseClassificationLossConfig):
    th_high: float = 0.5
    th_low: float = 1e-5
    th_exist: float = 0.5

class MaskedBalancedBCELoss(BaseClassificationLoss):
    def __init__(self, cfg: MaskedBalancedBCELossConfig):
        """
        结合了置信度掩码和基础类别平衡的BCE损失。

        Args:
            confidence_thresh_high (float): 高置信度阈值。
            confidence_thresh_low (float): 低置信度阈值。
        """
        super(MaskedBalancedBCELoss, self).__init__()
        self.thresh_high = cfg.th_high
        self.thresh_low = cfg.th_low
        self.thresh_exist = cfg.th_exist

    def forward(self, logits, y_pseudo):
        """
        Args:
            logits (torch.Tensor): 模型的原始输出 (未经sigmoid)，shape: [N, C, H, W]
            y_pseudo (torch.Tensor): 模型生成的伪标签，shape: [N, C, H, W]
        
        Returns:
            torch.Tensor: 一个标量损失值
        """
        # 1. 生成掩码 (mask)
        # 这部分操作不应影响梯度计算
        y_pseudo_cal = y_pseudo.clone()
        y_pseudo_cal[y_pseudo_cal >= self.thresh_exist] = 1.
        y_pseudo_cal[y_pseudo_cal <= self.thresh_low] = 0.
        y_pseudo_cal = y_pseudo_cal.float()

        with torch.no_grad():
            mask = (y_pseudo > self.thresh_high) | (y_pseudo < self.thresh_low)
            mask = mask.float()
            
            num_valid_pixels = torch.sum(mask)

            # 如果没有任何像素满足要求，则损失为0
            if num_valid_pixels == 0:
                return torch.tensor(0.0, device=logits.device)

            # 2. 在有效区域内计算正负样本数量
            # 我们将伪标签二值化（ > 0.5为正）来统计数量
            y_pseudo_binary_masked = (y_pseudo > self.thresh_exist).float() * mask
            
            num_positives = torch.sum(y_pseudo_binary_masked)
            num_negatives = num_valid_pixels - num_positives
            
            # 3. 计算 pos_weight
            # 防止除以零
            if num_positives == 0:
                # 如果没有正样本，pos_weight设为1即可，因为它不会被用到
                pos_weight = torch.tensor(1.0, device=logits.device)
            else:
                pos_weight = num_negatives / num_positives
        
        # 4. 计算加权BCE损失
        # 使用 weight 参数传入掩码，确保只计算有效区域的损失
        # 使用 pos_weight 参数来平衡正负样本
        loss_fn = nn.BCEWithLogitsLoss(weight=mask, reduction='sum')
        total_loss = loss_fn(logits, y_pseudo_cal)
        mean_loss = total_loss / num_valid_pixels
            
        return mean_loss