from dataclasses import dataclass
import torch
import torch.nn as nn

@dataclass
class NptLossConfig:
    npt_r: float = 1.0
    npt_delta: float = 0.5
    npt_top_k: int = 2

class NptLoss(nn.Module):
    def __init__(
        self, 
        cfg: NptLossConfig
    ):
        super().__init__()
        self.delta = cfg.npt_delta
        self.r = cfg.npt_r
        self.top_k = int(cfg.npt_top_k)

    def forward(self, dot_p, target):
        true_class_dist = dot_p[torch.arange(0, dot_p.shape[0]), target]
        dot_p[torch.arange(0, dot_p.shape[0]), target] = 0
        negative_max_sort, _ = torch.sort(dot_p, 1, descending=True)
        negative_max_top_k = negative_max_sort[:, :self.top_k]
        Temp = negative_max_top_k - true_class_dist[:,None] + self.delta
        Temp[Temp < 0] = 0
        Temp = Temp * 2 * self.r
        Temp = torch.sum(Temp, 1)
        return torch.mean(Temp)