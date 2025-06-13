from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.module.conformer import (ConformerModule, ConformerMaeModule,
                                  ConformerMaeModuleV2,
                                  ConformerModuleConfig,
                                  ConformerMaeModuleConfig)
from speechbrain.lobes.models.ECAPA_TDNN import AttentiveStatisticsPooling


@dataclass
class ConformerMfaModuleConfig(ConformerModuleConfig):
    mfa_aggregate_type: str = 'cat'
    mfa_pooling: str = 'ASP'
    mfa_asp_channel: int = 256
    mfa_asp_attention_channel: int = 128
    mfa_asp_global_context: bool = True
    mfa_embedding_dim: int = 512

class ConformerMfaModule(nn.Module):
    def __init__(
        self,
        cfg: ConformerMfaModuleConfig
    ):
        super().__init__()
        self.conformer = ConformerModule(cfg)

        self.aggregate_type = cfg.mfa_aggregate_type
        if cfg.mfa_aggregate_type == 'cat':
            pass
        elif cfg.mfa_aggregate_type == 'weighted_sum':
            self.layer_weight = nn.Parameter(torch.zeros(cfg.conformer_num_encoder_layers))
        else:
            raise ValueError(f'invalid mfa_aggregate_type: {cfg.mfa_aggregate_type}')

        self.layer_norm = nn.LayerNorm(cfg.conformer_encoder_dim)
        
        if cfg.mfa_pooling == 'ASP':
            self.pooling = AttentiveStatisticsPooling(
                cfg.mfa_asp_channel,
                cfg.mfa_asp_attention_channel,
                cfg.mfa_asp_global_context
            )
        else:
            raise ValueError
        
        self.batch_norm = nn.BatchNorm1d(cfg.mfa_asp_channel * 2)
        self.fc = nn.Linear(cfg.mfa_asp_channel * 2, cfg.mfa_embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conformer(x)
        if self.aggregate_type == 'cat':
            x = torch.cat(x, dim=1)
        elif self.aggregate_type == 'weighted_sum':
            norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
            x = torch.stack(x, dim=0)
            x = (norm_weights * x).sum(dim=0)
        else:
            raise ValueError(f'invalid mfa_aggregate_type: {self.aggregate_type}')
        x = self.pooling(self.layer_norm(x).transpose(1, 2))
        x = self.fc(self.batch_norm(x.squeeze_(2)))

        return x

@dataclass
class ConformerMaeMfaModuleConfig(ConformerMaeModuleConfig):
    conformer_mae_version: int = 1
    mfa_aggregate_type: str = 'cat'
    mfa_pooling: str = 'ASP'
    mfa_asp_channel: int = 256
    mfa_asp_attention_channel: int = 128
    mfa_asp_global_context: bool = True
    mfa_embedding_dim: int = 512

class ConformerMaeMfaModule(nn.Module):
    def __init__(
        self,
        cfg: ConformerMaeMfaModuleConfig
    ):
        super().__init__()
        self.conformer = ConformerMaeModule(cfg) if cfg.conformer_mae_version == 1 \
            else ConformerMaeModuleV2(cfg) if cfg.conformer_mae_version == 2 \
            else None
        assert self.conformer is not None, f"conformer_mae_version should be [1,2], but got {cfg.conformer_mae_version}"

        self.aggregate_type = cfg.mfa_aggregate_type
        if cfg.mfa_aggregate_type == 'cat':
            pass
        elif cfg.mfa_aggregate_type == 'weighted_sum':
            self.layer_weight = nn.Parameter(torch.zeros(cfg.conformer_num_encoder_layers))
        else:
            raise ValueError(f'invalid mfa_aggregate_type: {cfg.mfa_aggregate_type}')

        self.layer_norm = nn.LayerNorm(cfg.conformer_encoder_dim)
        
        if cfg.mfa_pooling == 'ASP':
            self.pooling = AttentiveStatisticsPooling(
                cfg.mfa_asp_channel,
                cfg.mfa_asp_attention_channel,
                cfg.mfa_asp_global_context
            )
        else:
            raise ValueError

        self.batch_norm = nn.BatchNorm1d(cfg.mfa_asp_channel * 2)
        self.fc = nn.Linear(cfg.mfa_asp_channel * 2, cfg.mfa_embedding_dim)

    def forward_mfa(self, x: torch.Tensor):
        if self.aggregate_type == 'cat':
            x = torch.cat(x, dim=1)
        elif self.aggregate_type == 'weighted_sum':
            norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
            x = torch.stack(x, dim=0)
            x = (norm_weights * x).sum(dim=0)
        else:
            raise ValueError(f'invalid mfa_aggregate_type: {self.aggregate_type}')
        x = self.pooling(self.layer_norm(x).transpose(1, 2))
        x = self.fc(self.batch_norm(x.squeeze_(2)))
        return x

    def forward(self, target: torch.Tensor, mask_ratio: float) -> torch.Tensor:
        # latents = self.conformer.forward_encoder(target)
        # pred, mask = self.conformer.forward_decoder(latents[-1], self.conformer.mask_ratio)
        # loss_mae = self.conformer.forward_loss(target, pred, mask)
        loss_mae, pred, mask, encoder_out = self.conformer(target, mask_ratio)
        embedding_mfa = self.forward_mfa(encoder_out)
        return loss_mae, embedding_mfa

    def forward_embedding(self, target: torch.Tensor):
        latents, _, _ = self.conformer.forward_encoder(target, 1.0)
        embedding_mfa = self.forward_mfa(latents)
        return embedding_mfa