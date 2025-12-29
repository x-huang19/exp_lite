from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.optim.loss.base_classification_loss import (
    BaseClassificationLoss, BaseClassificationLossConfig)


@dataclass
class FocalLossConfig(BaseClassificationLossConfig):
    alpha: float = 0.25
    gamma: float = 2.0
    eps: float = 1e-9

class FocalLoss(BaseClassificationLoss):
    def __init__(
        self,
        cfg: FocalLossConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.ahpha = cfg.alpha
        self.gamma = cfg.gamma
        self.eps = cfg.eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor):

        pt = pred * target + (1 - pred) * (1 - target)
        ce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none') # 逐个元素之间的ce
        focal_weight = torch.pow((1 - pt), self.gamma)
        alpha_weight = self.ahpha * target + (1 - self.ahpha) * (1 - target)
        loss = alpha_weight * focal_weight * ce_loss
        loss = torch.mean(loss)

        return loss

