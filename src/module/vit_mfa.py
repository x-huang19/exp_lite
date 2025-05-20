from dataclasses import dataclass
from turtle import forward

import torch
import torch.nn as nn
import torch.nn.functional as F
from .layer import AttentiveStatPool
from src.module.vit import VitModule, VitModuleConfig



@dataclass
class VitMfaModuleConfig(VitModuleConfig):
    mfa_aggregate_type: str = 'cat'
    mfa_pooling: str = 'ASP'
    mfa_drop: float = 0.3
    mfa_embedding_dim: int = 512


class VitMfaModule(nn.Module):
    def __init__(
        self,
        cfg: VitMfaModuleConfig
    ):
        super().__init__()
        self.vit = VitModule(cfg)

        self.aggregate_type = cfg.mfa_aggregate_type
        if cfg.mfa_aggregate_type == 'cat':
            pass
        elif cfg.mfa_aggregate_type == 'weighted_sum':
            self.layer_weight = nn.Parameter(torch.zeros(cfg.vit_layer_num))
        else:
            raise ValueError(f'invalid mfa_aggregate_type: {cfg.mfa_aggregate_type}')

        self.layer_norm = nn.LayerNorm(cfg.vit_hidden_dim)
        if cfg.mfa_pooling == 'ASP':
            self.pooling = AttentiveStatPool(cfg.vit_hidden_dim)
        else:
            raise ValueError
        
        self.batch_norm = nn.BatchNorm1d(cfg.vit_hidden_dim * 2)
        self.fc = nn.Linear(cfg.vit_hidden_dim * 2, cfg.mfa_embedding_dim)
        self.dropout = nn.Dropout(cfg.mfa_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, x = self.vit(x)
        if self.aggregate_type == 'cat':
            x = torch.cat(x, dim=1)
        elif self.aggregate_type == 'weighted_sum':
            norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
            x = torch.stack(x, dim=0)
            x = (norm_weights * x).sum(dim=0)
        else:
            raise ValueError(f'invalid mfa_aggregate_type: {self.aggregate_type}')
        x = self.pooling(self.layer_norm(x).transpose_(1, 2))
        x = self.dropout(self.fc(self.batch_norm(x)))

        return x


