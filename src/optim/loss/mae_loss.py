from dataclasses import dataclass

import torch.nn as nn
from torch import Tensor


@dataclass
class MaeLossConfig:
    mae_norm_ori: bool = False
    mae_norm_eps: float = 1e-6

class MaeLoss(nn.Module):
    def __init__(self, cfg: MaeLossConfig):
        super().__init__()
        self.norm_ori = cfg.mae_norm_ori
        self.norm_eps = cfg.mae_norm_eps
    
    def forward(self, ori: Tensor, rec: Tensor, 
                mask: Tensor = None):
        if self.norm_ori:
            mean = ori.mean(dim=-1, keepdim=True)
            var = ori.var(dim=-1, keepdim=True)
            ori = (ori - mean) / (var + self.norm_eps)**.5
        
        loss = (rec - ori) ** 2
        loss = loss.mean(dim=-1)  # [N, L], mean loss per patch

        loss = (loss * mask).sum() / mask.sum() if mask is not None \
            else loss  # mean loss on removed patches
        return loss