from typing import List, Tuple
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from timm.models.vision_transformer import Block, ResPostBlock

from .conformer import PositionalEncoding


@dataclass
class VitModuleConfig:
    vit_patch_size: Tuple[int] = (80, 1)
    vit_block: str = 'ResPostBlock'
    vit_hidden_dim: int = 768
    vit_head_num: int = 12
    vit_qkv_bias: bool = False
    vit_mlp_ratio: int = 4
    vit_attn_drop: float = 0.
    vit_proj_drop: float = 0.
    vit_drop_path: float = 0.
    vit_layer_num: int = 12


class VitModule(nn.Module):
    def __init__(
        self,
        cfg: VitModuleConfig
    ):
        super().__init__()
        assert cfg.vit_block in ['Block', 'ResPostBlock'], \
            f'optional block: Block, ResPostBlock, but got {cfg.vit_block}'
        self.block_layer = Block if cfg.vit_block == 'Block' \
            else ResPostBlock if cfg.vit_block == 'ResPostBlock' \
            else None
        self.norm_layer = nn.LayerNorm if cfg.vit_block == 'Block' \
            else nn.Identity

        self.patch = nn.Conv2d(
            1, cfg.vit_hidden_dim, 
            kernel_size=cfg.vit_patch_size, 
            stride=cfg.vit_patch_size
        )
        self.patch_norm = nn.LayerNorm(cfg.vit_hidden_dim)
        self.pos_embed = PositionalEncoding(cfg.vit_hidden_dim)

        self.blocks = nn.ModuleList([
            self.block_layer(
                cfg.vit_hidden_dim, cfg.vit_head_num, 
                cfg.vit_mlp_ratio, qkv_bias=cfg.vit_qkv_bias,
                attn_drop=cfg.vit_attn_drop,
                drop=cfg.vit_proj_drop,
                drop_path=cfg.vit_drop_path)
            for _ in range(cfg.vit_layer_num)]
        )

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_patch(self, x: Tensor) -> Tensor:
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = self.patch_norm(x)
        return x

    def forward_pos(self, x: Tensor) -> Tensor:
        B, T, F = x.shape
        pos_embedding = self.pos_embed(T)
        pos_embedding = pos_embedding.repeat(B, 1, 1)
        x = x + pos_embedding
        return x
    
    def forward_block(self, x: Tensor) -> List[Tensor]:
        xs = []
        for blk in self.blocks:
            x = blk(x)
            xs.append(x)
        return xs

    def forward(self, x: Tensor):
        x = self.forward_patch(x)
        x = self.forward_pos(x)
        xs = self.forward_block(x)
        return xs

@dataclass
class VitDecModuleConfig(VitModuleConfig):
    vit_decoder_hidden_dim: int = 768
    vit_decoder_head_num: int = 12
    vit_decoder_qkv_bias: bool = False
    vit_decoder_mlp_ratio: int = 4
    vit_decoder_attn_drop: float = 0.
    vit_decoder_proj_drop: float = 0.
    vit_decoder_drop_path: float = 0.
    vit_decoder_layer_num: int = 12
    vit_mae_mask_ratio: float = 0.5

class VitDecModule(VitModule):
    def __init__(
        self,
        cfg: VitDecModuleConfig
    ):
        super().__init__(cfg)

        self.decoder_proj = nn.Linear(cfg.vit_hidden_dim, cfg.vit_decoder_hidden_dim)
        self.mask_ratio = cfg.vit_mae_mask_ratio
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.vit_decoder_hidden_dim))
        self.decoder_pos_embed = PositionalEncoding(cfg.vit_decoder_hidden_dim)
        self.decoder_blocks = nn.ModuleList([
            self.block_layer(
                cfg.vit_decoder_hidden_dim, cfg.vit_decoder_head_num,
                cfg.vit_decoder_mlp_ratio, qkv_bias=cfg.vit_decoder_qkv_bias,
                attn_drop=cfg.vit_decoder_attn_drop,
                drop=cfg.vit_decoder_proj_drop,
                drop_path=cfg.vit_decoder_drop_path)
            for _ in range(cfg.vit_decoder_layer_num)]
        )
        self.height, self.width = cfg.vit_patch_size
        self.decoder_pred = nn.Linear(cfg.vit_decoder_hidden_dim, self.height * self.width)

    def mask(self, x: Tensor, mask_ratio):
        
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim

        if isinstance(mask_ratio, (Tensor, np.ndarray, list, tuple)):
            # Prefixed mask
            mask = mask_ratio.clone().detach()
            #ids_shuffle = torch.where(mask.reshape(N, -1) == 0)[1].reshape(N, -1)
            ids_shuffle = torch.argsort(mask.reshape(N, -1), dim=1)
            ids_restore = torch.argsort(ids_shuffle, dim=1)
            len_keep = (mask[0] == 0).sum()
        elif mask_ratio == 0:
            # No mask
            mask = torch.zeros([N, L], device=x.device)
            ids_restore = Tensor(list(range(L))).to(torch.int)
            return x, mask, ids_restore
        else:
            # Random mask
            len_keep = int(L * (1 - mask_ratio))
            noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]
            # sort noise for each sample
            ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
            ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def forward_encoder(self, x, mask_factor):
        x = self.forward_patch(x)
        x = self.forward_pos(x)
        x_masked, mask, ids_restore = self.mask(x, mask_factor * self.mask_ratio)
        xs = self.forward_block(x_masked)
        return xs, mask, ids_restore

    def forward_decoder_pos(self, x):
        B, T, F = x.shape
        pos_embedding = self.decoder_pos_embed(T)
        pos_embedding = pos_embedding.repeat(B, 1, 1)
        x = x + pos_embedding
        return x

    def forward_decoder_block(self, x: Tensor) -> List[Tensor]:
        xs = []
        for blk in self.decoder_blocks:
            x = blk(x)
            xs.append(x)
        return xs

    def forward_decoder(self, x: Tensor, ids_restore: Tensor):
        x = self.decoder_proj(x)

        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # no cls token
        x = torch.gather(x, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # unshuffle
        
        x = self.forward_decoder_pos(x)
        xs = self.forward_decoder_block(x)
        x = self.decoder_pred(xs[-1])
        return x

    def forward(self, x, mask_factor=1.0):
        xs, mask, ids_restore = self.forward_encoder(x, mask_factor)
        x_recon = self.forward_decoder(xs[-1], ids_restore)
        return xs, x_recon, mask
