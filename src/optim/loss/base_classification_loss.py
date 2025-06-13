from abc import abstractmethod
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class BaseClassificationLossConfig:
    pass

class BaseClassificationLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    @abstractmethod
    def _compute_logits(
        self, 
        embedding: torch.Tensor
    ) -> torch.Tensor:
        pass

    @abstractmethod
    def _compute_loss(
        self,
        logits: torch.Tensor,
        label: torch.Tensor
    ) -> torch.Tensor:
        pass

    def forward(
        self,
        embedding: torch.Tensor,
        label: torch.Tensor
    ) -> torch.Tensor:
        assert embedding.shape[0] == label.shape[0]
        
        logits = self._compute_logits(embedding)
        loss, prediction = self._compute_loss(logits, label)
        return loss, prediction
