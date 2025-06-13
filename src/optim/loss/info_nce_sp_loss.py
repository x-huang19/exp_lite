from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_off_diag_mat(x: torch.Tensor):
    assert len(x.shape) == 2
    assert x.shape[0] == x.shape[1]
    N = x.shape[0]
    return x.masked_select(
        ~torch.eye(N, dtype=torch.bool, device=x.device)
    ).view(N, N-1)

@dataclass
class InfoNceSpLossConfig:
    info_nce_sp_batch_size: int = 32
    info_nce_sp_n_crops: int = 2
    info_nce_sp_temp: float = 0.07

class InfoNceSpLoss(nn.Module):
    def __init__(
        self,
        cfg: InfoNceSpLossConfig
    ):
        super().__init__()
        self.batch_size = cfg.info_nce_sp_batch_size
        self.n_crops = cfg.info_nce_sp_n_crops
        self.sublen = self.batch_size*self.n_crops
        self.temp = cfg.info_nce_sp_temp
        self.ce = nn.CrossEntropyLoss()
    
    def forward(self, x: torch.Tensor, y: torch.Tensor == None):
        # x: [BxC(norm-1), BxC(norm-2), 
        #     BxC(slow-1), BxC(slow-2), 
        #     BxC(fast-1), BxC(fast-2)] 6B * C
        assert x.shape[0] == self.batch_size * self.n_crops * 3
        mask = self.create_mask_sp().to(x.device)

        x = F.normalize(x, dim=1)
        if y is not None:
            y = F.normalize(y, dim=1)
            sim = get_off_diag_mat(x @ y.T)
        else:
            sim = get_off_diag_mat(x @ x.T)
        positives = sim[mask==1].view(self.sublen*3, -1)
        negatives = sim[mask==-1].view(self.sublen*3, -1)
        logits = torch.cat([positives, negatives], dim=1)

        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        logits /= self.temp
        return self.ce(logits, labels)

    def create_mask_sp(self):
        labels= torch.cat(
            [torch.arange(self.batch_size)]*self.n_crops
        ) % self.batch_size
        labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).int()
        labels = get_off_diag_mat(labels) # remove self similarity
        neg_mask = torch.zeros(self.sublen, self.sublen) - 1
        mask = torch.cat([
            torch.cat([labels, neg_mask, neg_mask], dim=1),
            torch.cat([neg_mask, labels, neg_mask], dim=1),
            torch.cat([neg_mask, neg_mask, labels], dim=1)
        ])
        return mask


        