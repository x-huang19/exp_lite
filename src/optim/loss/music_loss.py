from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class MusicLossConfig:
    music_ti_weight: float = 1.0
    music_seg_dim: int = 80
    music_seg_num: int = 25

class MusicLoss(nn.Module):
    def __init__(
        self, 
        cfg: MusicLossConfig
    ):
        super().__init__()
        self.ti_weight = cfg.music_ti_weight
        self.seg_dim = cfg.music_seg_dim
        self.seg_num = cfg.music_seg_num
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        assert x1.shape == x2.shape
        B, E = x1.shape

        p1 = x1.reshape(B, -1, self.seg_dim).softmax()
        p2 = x2.reshape(B, -1, self.seg_dim).softmax()

        loss_ti = -(p1 * p2).sum(dim=2).log().mean()

        p = torch.einsum('np,nq->pq', [p1.reshape(B, -1), p2.reshape(B, -1)]) / B
        ps = self.select(p)
        loss_ent = (ps * ps.log()).sum() / (self.seg_num ** 2)

        loss = loss_ent + self.ti_weight * loss_ti
        return loss

    def select(self, matrix: torch.Tensor):
        for i in range(self.seg_num):
            matrix[:,:(i+1)*self.seg_dim,:(i+1)*self.seg_dim] *= torch.eye(self.seg_dim)
        mask = matrix.ne(0)
        print(mask)
        out = torch.masked_select(matrix, mask)
        return out