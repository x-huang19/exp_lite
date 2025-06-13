from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.optim.loss.base_classification_loss import (
    BaseClassificationLoss, BaseClassificationLossConfig)


@dataclass
class CrossEntropyLossConfig(BaseClassificationLossConfig):
    ce_embedding_dim: int = 512
    ce_classes_num: Tuple[int] = (5994, )

class CrossEntropyLoss(BaseClassificationLoss):
    def __init__(
        self,
        cfg: CrossEntropyLossConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.classes_num = sum(cfg.ce_classes_num)
        self.fc = nn.Linear(cfg.ce_embedding_dim, self.classes_num)

    def _compute_logits(self, embedding: torch.Tensor) -> torch.Tensor:
        logits = self.fc(embedding)
        return logits
    
    def _compute_loss(self, logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        loss = F.cross_entropy(logits, label)
        prediction = F.softmax(logits, dim=1).detach()
        return loss, prediction

    def forward(self, embedding: torch.Tensor, label: torch.Tensor):
        logits = self._compute_logits(embedding)
        loss, prediction = self._compute_loss(logits, label)
        return loss, prediction

