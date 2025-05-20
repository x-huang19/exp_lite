from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class CoralLossConfig:
    coral_embedding_dim: int = 512

class CoralLoss(nn.Module):
    def __init__(self, cfg: CoralLossConfig):
        super().__init__()
        self.embedding_dim = cfg.coral_embedding_dim
        self.fact = 4*self.embedding_dim*self.embedding_dim

    @staticmethod
    def compute_covariance(x: torch.Tensor):
        fact = 1.0 / (x.shape[1]  - 1)
        x = x - x.mean(dim=1, keepdim=True)
        return fact * (x @ x.T)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        assert len(x.shape) == 2
        assert x.shape[1] == self.embedding_dim
        assert x.shape == y.shape
        cov_x = self.compute_covariance(x)
        cov_y = self.compute_covariance(y)

        loss = ((cov_x - cov_y)*(cov_x - cov_y)).mean().norm()
        return loss / self.fact
