from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.module.vit import VitDecModule, VitDecModuleConfig

from .layer import AttentiveStatPool


@dataclass
class VitMfaMaeModuleConfig(VitDecModuleConfig):
    mfa_pooling: str = 'ASP'
    mfa_drop: float = 0.3
    mfa_embedding_dim: int = 512

class VitMfaMaeModule(nn.Module):
    def __init__(
        self,
        cfg: VitMfaMaeModuleConfig
    ):
        super().__init__()
        self.vit = VitDecModule(cfg)

        self.layer_weight = nn.Parameter(torch.zeros(cfg.vit_layer_num))
        self.layer_norm = nn.LayerNorm(cfg.vit_hidden_dim)
        if cfg.mfa_pooling == 'ASP':
            self.pooling = AttentiveStatPool(cfg.vit_hidden_dim)
        else:
            raise ValueError
        
        self.batch_norm = nn.BatchNorm1d(cfg.vit_hidden_dim * 2)
        self.fc = nn.Linear(cfg.vit_hidden_dim * 2, cfg.mfa_embedding_dim)
        self.dropout = nn.Dropout(cfg.mfa_drop)

    def forward_embedding(self, x: torch.Tensor):
        xs, _, _ = self.vit.forward_encoder(x, 1.0)
        norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
        x = torch.stack(xs, dim=0)
        x = (norm_weights * x).sum(dim=0)
        x = self.pooling(self.layer_norm(x).transpose_(1, 2))
        x = self.dropout(self.fc(self.batch_norm(x)))
        return x

    def forward(self, x: torch.Tensor, mask_factor: float = 1.0) -> torch.Tensor:
        xs, x_recon, mask = self.vit(x, mask_factor=mask_factor)

        norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
        x = torch.stack(xs, dim=0)
        x = (norm_weights * x).sum(dim=0)
        x = self.pooling(self.layer_norm(x).transpose_(1, 2))
        x = self.dropout(self.fc(self.batch_norm(x)))
        return x, x_recon, mask