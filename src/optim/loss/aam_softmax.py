import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.optim.loss.base_classification_loss import (
    BaseClassificationLoss, BaseClassificationLossConfig)


@dataclass
class AAMSoftMaxLossConfig(BaseClassificationLossConfig):
    aam_embedding_dim: int = 512
    aam_classes_num: Tuple[int] = (5994, )
    aam_margin: float = 0.2
    aam_scale: int = 30
    aam_subcenter_k: int = 3
    aam_intertop_k: int = 5
    aam_intertop_margin: float = 0.2

class AAMSoftMaxLoss(BaseClassificationLoss):
    def __init__(
        self,
        cfg: AAMSoftMaxLossConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.margin = cfg.aam_margin
        self.scale = cfg.aam_scale
        self.embedding_dim = cfg.aam_embedding_dim
        self.classes_num = sum(cfg.aam_classes_num)
        self.subcenter_k = cfg.aam_subcenter_k
        self.intertop_k = cfg.aam_intertop_k
        self.intertop_m = cfg.aam_intertop_margin
        self.fc_weights = torch.nn.Parameter(
            torch.FloatTensor(
                self.classes_num*cfg.aam_subcenter_k, 
                cfg.aam_embedding_dim,
            ), 
            requires_grad=True,
        )
        self.ce = nn.CrossEntropyLoss()
        nn.init.xavier_normal_(self.fc_weights, gain=1)

        self.cos_m = math.cos(self.margin)
        self.sin_m = math.sin(self.margin)

        # make the function cos(theta+m) monotonic decreasing while theta in [0°,180°]
        self.th = math.cos(math.pi - self.margin)
        self.mm = math.sin(math.pi - self.margin) * self.margin

        self.cos_m_itk = math.cos(self.intertop_m)
        self.sin_m_itk = math.sin(self.intertop_m)
        self.th_itk = math.cos(math.pi - self.intertop_m)
        self.mm_itk = math.sin(math.pi - self.intertop_m) * self.intertop_m

    def _compute_logits(
        self, 
        embedding: torch.Tensor,
        label: torch.Tensor
    ) -> torch.Tensor:
        cosine = F.linear(F.normalize(embedding), F.normalize(self.fc_weights)) # cos(theta)
        if self.subcenter_k > 1:
            cosine = cosine.reshape(-1, self.classes_num, self.subcenter_k).max(2)[0]
        sine = torch.sqrt((1.0 - torch.mul(cosine, cosine)).clamp(0, 1)) # sin(theta)

        phi = cosine * self.cos_m - sine * self.sin_m # cos(theta + m)
        phi = torch.where((cosine - self.th) > 0, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine, device=self.fc_weights.device)
        one_hot.scatter_(1, label.view(-1, 1), 1)
        
        if self.intertop_k > 1:
            _, top_k = torch.topk(cosine, self.intertop_k)
            phi_itk = cosine * self.cos_m_itk + sine * self.sin_m_itk # cos(theta - m)
            phi_itk = torch.where((cosine + self.th_itk) < 0, phi_itk, cosine + self.mm_itk)
            k_hot = torch.zeros_like(cosine, device=self.fc_weights.device)
            k_hot.scatter_(1, top_k, 1)
            logits = (one_hot * phi) + \
                (k_hot - one_hot).clamp(0, 1) * phi_itk + \
                (1.0 - one_hot - k_hot).clamp(0, 1) * cosine
        else:
            logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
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
        
        return loss, prediction

    def set_margin(self, margin):
        self.margin = margin
        self.cos_m = math.cos(self.margin)
        self.sin_m = math.sin(self.margin)

        self.th = math.cos(math.pi - self.margin)
        self.mm = math.sin(math.pi - self.margin) * self.margin