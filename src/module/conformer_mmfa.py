from dataclasses import dataclass
from turtle import forward
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.module.conformer import ConformerModule, ConformerModuleConfig
from speechbrain.lobes.models.ECAPA_TDNN import AttentiveStatisticsPooling


@dataclass
class ConformerMmfaModuleConfig(ConformerModuleConfig):
    mmfa_aggregate_type: str = 'cat'
    mmfa_branch_layer: int = 5
    mmfa_pooling: str = 'ASP'
    mmfa_asp_channel: int = 256
    mmfa_asp_attention_channel: int = 128
    mmfa_asp_global_context: bool = True
    mmfa_embedding_dim: int = 512


class ConformerMmfaModule(nn.Module):
    def __init__(
        self,
        cfg: ConformerMmfaModuleConfig
    ):
        super().__init__()
        self.conformer = ConformerModule(cfg)
        self.branch_layer = cfg.mmfa_branch_layer
        self.aggregate_type = cfg.mmfa_aggregate_type
        if cfg.mmfa_aggregate_type == 'cat':
            pass
        elif cfg.mmfa_aggregate_type == 'weighted_sum':
            self.layer_weight_1 = nn.Parameter(torch.zeros(cfg.mmfa_branch_layer))
            self.layer_weight_2 = nn.Parameter(torch.zeros(cfg.conformer_num_encoder_layers - cfg.mmfa_branch_layer))

        else:
            raise ValueError(f'invalid mmfa_aggregate_type: {cfg.mmfa_aggregate_type}')

        # branch1
        self.layer_norm_1 = nn.LayerNorm(cfg.conformer_encoder_dim)
        if cfg.mmfa_pooling == 'ASP':
            self.pooling_1 = AttentiveStatisticsPooling(
                cfg.mmfa_asp_channel,
                cfg.mmfa_asp_attention_channel,
                cfg.mmfa_asp_global_context
            )
        else:
            raise ValueError
        self.batch_norm_1 = nn.BatchNorm1d(cfg.mmfa_asp_channel * 2)
        self.fc_1 = nn.Linear(cfg.mmfa_asp_channel * 2, cfg.mmfa_embedding_dim)
        # branch2
        self.layer_norm_2 = nn.LayerNorm(cfg.conformer_encoder_dim)
        if cfg.mmfa_pooling == 'ASP':
            self.pooling_2 = AttentiveStatisticsPooling(
                cfg.mmfa_asp_channel,
                cfg.mmfa_asp_attention_channel,
                cfg.mmfa_asp_global_context
            )
        else:
            raise ValueError
        self.batch_norm_2 = nn.BatchNorm1d(cfg.mmfa_asp_channel * 2)
        self.fc_2 = nn.Linear(cfg.mmfa_asp_channel * 2, cfg.mmfa_embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conformer(x)
        x_1, x_2 = x[:self.branch_layer], x[self.branch_layer:]

        if self.aggregate_type == 'cat':
            x_1 = torch.cat(x_1, dim=1)
            x_2 = torch.cat(x_2, dim=1)
        elif self.aggregate_type == 'weighted_sum':
            norm_weights_1 = F.softmax(self.layer_weight_1, dim=-1).reshape(-1, 1, 1, 1)
            x_1 = torch.stack(x_1, dim=0)
            x_1 = (norm_weights_1 * x_1).sum(dim=0)

            norm_weights_2 = F.softmax(self.layer_weight_2, dim=-1).reshape(-1, 1, 1, 1)
            x_2 = torch.stack(x_2, dim=0)
            x_2 = (norm_weights_2 * x_2).sum(dim=0)
        else:
            raise ValueError(f'invalid mmfa_aggregate_type: {self.aggregate_type}')
        
        x_1 = self.pooling_1(self.layer_norm_1(x_1).transpose(1, 2))
        x_1 = self.fc_1(self.batch_norm_1(x_1.squeeze_()))

        x_2 = self.pooling_2(self.layer_norm_2(x_2).transpose(1, 2))
        x_2 = self.fc_2(self.batch_norm_2(x_2.squeeze_()))

        return x_1, x_2


