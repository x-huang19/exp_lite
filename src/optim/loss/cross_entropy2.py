from dataclasses import dataclass

import torch.nn as nn
from torch import Tensor
from src.optim.loss.base_classification_loss import (
    BaseClassificationLoss, BaseClassificationLossConfig)


@dataclass
class CrossEntropyLossConfig(BaseClassificationLossConfig):
    pass

class CrossEntropyLoss(BaseClassificationLoss):
    def __init__(
        self,
        cfg: CrossEntropyLossConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.ce = nn.CrossEntropyLoss()

    def forward(
        self, 
        cosine: Tensor, 
        label: Tensor
    ):
        assert cosine.shape[0] == label.shape[0]
        loss = self.ce(cosine, label)
        pred = cosine.softmax(-1)
        return loss, pred

