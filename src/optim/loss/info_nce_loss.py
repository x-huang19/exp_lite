from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class InfoNceLossConfig:
    info_nce_batch_size: int = 32
    info_nce_n_crops: int = 10
    info_nce_temp: float = 0.07

class InfoNceLoss(nn.Module):
    def __init__(
        self,
        cfg: InfoNceLossConfig
    ):
        super().__init__()
        self.batch_size = cfg.info_nce_batch_size
        self.n_crops = cfg.info_nce_n_crops
        self.temp = cfg.info_nce_temp
        self.ce = nn.CrossEntropyLoss()
    
    def forward(self, x: torch.Tensor):
        assert x.shape[0] == self.batch_size * self.n_crops, \
            f"x.shape:{x.shape}, self.batch_size:{self.batch_size}, self.n_crops:{self.n_crops}"
        labels = torch.cat(
            [torch.arange(self.batch_size) for _ in range(self.n_crops)], 
            dim=0
        )
        labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float().to(x.device)
        mask = torch.eye(labels.shape[0], dtype=torch.bool, device=x.device)
        labels = labels[~mask].view(labels.shape[0], -1)

        x = F.normalize(x, dim=1)
        sim = x @ x.T
        sim = sim[~mask].view(sim.shape[0], -1)
        positives = sim[labels.bool()].view(labels.shape[0], -1)
        negatives = sim[~labels.bool()].view(sim.shape[0], -1)
        logits = torch.cat([positives, negatives], dim=1)

        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        logits /= self.temp
        return self.ce(logits, labels)