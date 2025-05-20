from dataclasses import dataclass

import torch
from torch import Tensor, nn
from timm.models.vision_transformer import Block

from src.module.layer import AttentiveStatPool


@dataclass
class MaskedTransformerModuleConfig:
    mt_window_lengh: int = 400
    mt_feature_dim: int = 80
    mt_mask_ratio: float = 0.5
    mt_hidden_dim: int = 512
    mt_head_num: int = 8
    mt_mlp_ratio: int = 4
    mt_norm_layer: str = 'layer'
    mt_layer_num: int = 8
    mt_pooling: str = 'ASP'
    mt_embedding_dim: int = 512

class MaskedTransformerModule(nn.Module):
    def __init__(
        self,
        cfg: MaskedTransformerModuleConfig
    ):
        super().__init__()
        self.projection = nn.Linear(cfg.mt_feature_dim, cfg.mt_hidden_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, cfg.mt_window_lengh, cfg.mt_hidden_dim))
        self.mask_token = nn.Parameter(torch.zeros(cfg.mt_hidden_dim))
        self.mask_ratio = cfg.mt_mask_ratio
        norm_layer = nn.LayerNorm if cfg.mt_norm_layer == 'layer' else None
        assert norm_layer is not None
        self.blocks = nn.ModuleList([
            Block(cfg.mt_hidden_dim, cfg.mt_head_num, cfg.mt_mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for _ in range(cfg.mt_layer_num)])
        self.norm = norm_layer(cfg.mt_hidden_dim)
        
        self.pool = AttentiveStatPool(cfg.mt_hidden_dim, dim=2)
        self.fc = nn.Linear(cfg.mt_hidden_dim*2, cfg.mt_embedding_dim)
    
    @staticmethod
    def create_mask(x: Tensor, mask_ratio: float):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))
        mask = torch.rand(N, L, device=x.device).argsort(dim=1)>=len_keep

        return mask

    def forward(self, x: Tensor):
        
        x = self.projection(x)
        if self.training:
            mask = self.create_mask(x, self.mask_ratio)
            x[mask] = self.mask_token
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        B, T, C = x.shape
        if self.training:
            x_mask = x[mask].reshape(B, -1, C)
            x_mask = self.pool(x_mask)
            embedding_mask = self.fc(x_mask) 
            x_ori = x[~mask].reshape(B, -1, C)
            x_ori = self.pool(x_ori)
            embedding_ori = self.fc(x_ori)
        else:
            embedding_mask = None
            x_ori = self.pool(x)
            embedding_ori = self.fc(x_ori)
       
        return embedding_mask, embedding_ori