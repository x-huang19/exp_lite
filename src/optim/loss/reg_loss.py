from dataclasses import dataclass

import math
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from src.utils import get_world_size

def off_diagonal(x: torch.Tensor):
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

@dataclass
class RegLossConfig:
    reg_std_coeff: float = 10.0
    reg_cov_coeff: float = 1.0
    reg_dim: int = 8192
    reg_batch: int = 64 # per gpu
    reg_global_ncrops: int = 2

class RegLoss(nn.Module):
    def __init__(self, cfg: RegLossConfig):
        super().__init__()
        self.cfg = cfg
        self.std_coeff = cfg.reg_std_coeff
        self.cov_coeff = cfg.reg_cov_coeff
        self.num_features = cfg.reg_dim
        self.batch_size = cfg.reg_batch * get_world_size()
        self.global_ncrops = cfg.reg_global_ncrops


    def forward(self, tea_reg_out: torch.Tensor, stu_reg_out: torch.tensor):

        emb_dim = tea_reg_out.shape[1]
        teacher_global_output = tea_reg_out.reshape(self.global_ncrops, -1, emb_dim)
        student_global_output = stu_reg_out.reshape(self.global_ncrops, -1, emb_dim)

        x = torch.mean(student_global_output, dim=0)
        y = torch.mean(teacher_global_output, dim=0)

        x = torch.cat(FullGatherLayer.apply(x), dim=0)
        y = torch.cat(FullGatherLayer.apply(y), dim=0)
        x = x - x.mean(dim=0)
        y = y - y.mean(dim=0)

        std_x = torch.sqrt(x.var(dim=0) + 0.0001)
        std_y = torch.sqrt(y.var(dim=0) + 0.0001)
        std_loss = torch.mean(F.relu(1 - std_x)) / 2 + torch.mean(F.relu(1 - std_y)) / 2


        cov_x = (x.T @ x) / (self.batch_size - 1)
        cov_y = (y.T @ y) / (self.batch_size - 1)
        cov_loss = off_diagonal(cov_x).pow_(2).sum().div(self.num_features) + \
            off_diagonal(cov_y).pow_(2).sum().div(self.num_features)

        reg_loss = self.std_coeff * std_loss + self.cov_coeff * cov_loss

        return reg_loss

class FullGatherLayer(torch.autograd.Function):
    """
    Gather tensors from all process and support backward propagation
    for the gradients across processes.
    """

    @staticmethod
    def forward(ctx, x):
        output = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(output, x)
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        all_gradients = torch.stack(grads)
        dist.all_reduce(all_gradients)
        return all_gradients[dist.get_rank()]