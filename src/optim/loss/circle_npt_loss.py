import math
from typing import Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.optim.loss.npt_loss import NptLoss, NptLossConfig
from src.optim.loss.base_classification_loss import (
    BaseClassificationLoss, BaseClassificationLossConfig)


@dataclass
class CircleNptLossConfig(
    BaseClassificationLossConfig, 
    NptLossConfig
):
    circle_embedding_dim: int = 512
    circle_classes_num: Tuple[int] = (5994, )
    circle_margin: float = 0.2
    circle_scale: int = 30
    circle_subcenter_k: int = 3
    circle_intertop_k: int = 5
    circle_intertop_margin: float = 0.2

class CircleNptLoss(BaseClassificationLoss):
    def __init__(
        self,
        cfg: CircleNptLossConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.margin = cfg.circle_margin
        self.scale = cfg.circle_scale
        self.embedding_dim = cfg.circle_embedding_dim
        self.classes_num = sum(cfg.circle_classes_num)
        self.subcenter_k = cfg.circle_subcenter_k
        self.intertop_k = cfg.circle_intertop_k
        self.intertop_m = cfg.circle_intertop_margin
        self.fc_weights = torch.nn.Parameter(
            torch.FloatTensor(
                self.classes_num*cfg.circle_subcenter_k, 
                cfg.circle_embedding_dim
            ), 
            requires_grad=True
        )
        self.m2 = self.margin ** 2
        self.m_itk2 = (self.margin - self.intertop_m) ** 2

        self.ce = nn.CrossEntropyLoss()
        nn.init.xavier_normal_(self.fc_weights, gain=1)

        self.npt = NptLoss(cfg)
    
    def _compute_logits(
        self, 
        embedding: torch.Tensor,
        label: torch.Tensor
    ) -> torch.Tensor:
        # cos(theta)
        logits = F.linear(F.normalize(embedding), F.normalize(self.fc_weights))
        if self.subcenter_k > 1:
            logits = logits.reshape(-1, self.classes_num, self.subcenter_k).max(2)[0]

        target_logits = self.m2 - (1 - logits) * (1 - logits)
        nontarget_logits = logits * logits - self.m2

        one_hot = torch.zeros_like(logits, device=self.fc_weights.device)
        one_hot.scatter_(1, label.view(-1, 1), 1)

        if self.intertop_k > 1:
            _, top_k = torch.topk(logits, self.intertop_k)
            itk_logits = logits * logits - self.m_itk2
            k_hot = torch.zeros_like(logits, device=self.fc_weights.device)
            k_hot.scatter_(1, top_k, 1)
            logits = (one_hot * target_logits) + \
                (k_hot - one_hot).clamp(0, 1) * itk_logits + \
                (1.0 - one_hot - k_hot).clamp(0, 1) * nontarget_logits
        else:
            logits = nontarget_logits * (1 - one_hot) + target_logits * one_hot
        logits = logits * self.scale
        return logits
    
    def _compute_loss(
        self, 
        logits: torch.Tensor, 
        label: torch.Tensor
    ) -> torch.Tensor:
        loss = self.ce(logits, label)
        prediction = F.softmax(logits, dim=1)
        return loss, prediction

    def forward(self, embedding, label=None):
        assert embedding.shape[0] == label.shape[0]
        assert embedding.shape[1] == self.embedding_dim

        logits = self._compute_logits(embedding, label)
        loss, prediction = self._compute_loss(logits, label)
        npt = self.npt(logits.clone(), label)
        loss = loss + npt
        return loss, prediction
