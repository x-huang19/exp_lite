from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from torch import  Tensor


@dataclass
class DinoSubspaceLossConfig:
    dino_out_dim: int = 2048
    dino_subspace_num: int = 2
    dino_warmup_teacher_temp: float = 0.04
    dino_teacher_temp: float = 0.04
    dino_warmup_teacher_temp_steps: int = 0
    dino_nsteps: int = 10000
    dino_n_crops: int = 8
    dino_student_temp: float = 0.1
    dino_center_momentum: float = 0.9

class DinoSubspaceLoss(nn.Module):
    def __init__(self, cfg: DinoSubspaceLossConfig):
        super().__init__()
        self.cfg = cfg
        self.warmup_teacher_temp = cfg.dino_warmup_teacher_temp
        self.teacher_temp = cfg.dino_teacher_temp
        self.warmup_teacher_temp_steps = cfg.dino_warmup_teacher_temp_steps
        self.nsteps = cfg.dino_nsteps + 1
        self.n_crops = cfg.dino_n_crops
        self.student_temp = cfg.dino_student_temp
        self.center_momentum = cfg.dino_center_momentum
        self.subspace_dim = cfg.dino_out_dim // cfg.dino_subspace_num
        self.subspace_num = cfg.dino_subspace_num
        self.register_buffer(
            "center", 
            torch.zeros(1, cfg.dino_out_dim)
        )
        self.teacher_temp_schedule = np.concatenate((
                np.linspace(cfg.dino_warmup_teacher_temp, cfg.dino_teacher_temp, 
                            cfg.dino_warmup_teacher_temp_steps),
                np.ones(cfg.dino_nsteps - cfg.dino_warmup_teacher_temp_steps) * cfg.dino_teacher_temp
        ))
        
        self.mask = self.init_mask(
            self.cfg.dino_out_dim, 
            self.subspace_num, 
            self.subspace_dim
        )
    
    def init_mask(self, dim, ss_num, ss_dim):
        mask = torch.ones(dim, dim, dtype=bool)
        for i in range(ss_num):
            mask[i*ss_dim:(i+1)*ss_dim,i*ss_dim:(i+1)*ss_dim] = torch.eye(ss_dim, dtype=bool)
        return mask

    def forward(self, student_output: torch.Tensor, teacher_output: torch.Tensor, step):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        student_output: N * D
        teacher_output: M * D
        """
        
        student_out = (student_output / self.student_temp
            ).reshape(-1, self.subspace_num, self.subspace_dim
            ).softmax(-1).reshape(-1, self.cfg.dino_out_dim)
        # student_out = (student_output / self.student_temp)
        student_out = student_out.chunk(self.n_crops + 2)
        
        # teacher centering and sharpening
        temp: float = self.teacher_temp_schedule[step]
        teacher_out = ((teacher_output-self.center) / temp
            ).reshape(-1, self.subspace_num, self.subspace_dim
            ).softmax(-1).reshape(-1, self.cfg.dino_out_dim)
        teacher_out = teacher_out.detach().chunk(2)
        BS: int = teacher_out[0].shape[0]

        dino_loss = 0
        ent_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            # q1, q2 = q.chunk(2, dim=-1)
            for iv, v in enumerate(student_out):
                if iv == iq:
                    # we skip cases where student and teacher operate on the same view
                    continue
                loss_d = (-q * v.log()).sum(-1) / self.subspace_num
                p = torch.einsum('np,nq->pq', [q, v]) / BS
                p = p.masked_select(self.mask.to(p.device))
                loss_e = (p * p.log()).sum() / (self.subspace_num*self.subspace_num)
                dino_loss += loss_d.mean()
                ent_loss += loss_e
                n_loss_terms += 1
        dino_loss /= n_loss_terms
        ent_loss /= n_loss_terms
        # print(dino_loss.item(), ent_loss.item())
        total_loss = dino_loss + ent_loss
        self.update_center(teacher_output)
        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_output):
        """
        Update center used for teacher output.
        """
        batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
        if dist.is_initialized():
            dist.all_reduce(batch_center)
            batch_center = batch_center / (len(teacher_output) * dist.get_world_size())
        else:
            batch_center = batch_center / len(teacher_output)

        # ema update
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)

@dataclass
class DinoSubspaceLossV2Config:
    dino_out_dim: int = 2048
    dino_subspace_num: int = 2
    dino_warmup_teacher_temp: float = 0.04
    dino_teacher_temp: float = 0.04
    dino_warmup_teacher_temp_steps: int = 0
    dino_nsteps: int = 10000
    dino_n_crops: int = 8
    dino_student_temp: float = 0.1
    dino_center_momentum: float = 0.9

class DinoSubspaceLossV2(nn.Module):
    def __init__(
        self,
        cfg: DinoSubspaceLossV2Config
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.warmup_teacher_temp = cfg.dino_warmup_teacher_temp
        self.teacher_temp = cfg.dino_teacher_temp
        self.warmup_teacher_temp_steps = cfg.dino_warmup_teacher_temp_steps
        self.nsteps = cfg.dino_nsteps + 1
        self.n_crops = cfg.dino_n_crops
        self.student_temp = cfg.dino_student_temp
        self.center_momentum = cfg.dino_center_momentum
        self.register_buffer(
            "center", 
            torch.zeros(1, cfg.dino_out_dim * cfg.dino_subspace_num)
        )
        self.teacher_temp_schedule = np.concatenate((
                np.linspace(cfg.dino_warmup_teacher_temp, cfg.dino_teacher_temp, 
                            cfg.dino_warmup_teacher_temp_steps),
                np.ones(cfg.dino_nsteps - cfg.dino_warmup_teacher_temp_steps) * cfg.dino_teacher_temp
        ))

        self.subspace_num = cfg.dino_subspace_num
        self.subspace_dim = cfg.dino_out_dim
        self.total_dim = self.subspace_num * self.subspace_dim
        self.register_buffer(
            'mask', 
            self.init_mask(
                self.subspace_num * cfg.dino_out_dim, 
                self.subspace_num, 
                self.subspace_dim
            )
        )
    
    def init_mask(self, dim, ss_num, ss_dim, diag=True):
        mask = torch.ones(dim, dim, dtype=bool)
        for i in range(ss_num):
            if diag:
                mask[i*ss_dim:(i+1)*ss_dim,i*ss_dim:(i+1)*ss_dim] = torch.eye(ss_dim, dtype=bool)
            else:
                mask[i*ss_dim:(i+1)*ss_dim,i*ss_dim:(i+1)*ss_dim] = 0
        return mask

    def forward(self, student_output: torch.Tensor, teacher_output: torch.Tensor, step):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        student_output: N * D
        teacher_output: M * D
        """
        
        student_out = (student_output / self.student_temp
            ).reshape(-1, self.subspace_num, self.subspace_dim
            ).softmax(-1).reshape(-1, self.total_dim)
        # student_out = (student_output / self.student_temp)
        student_out = student_out.chunk(self.n_crops + 2)
        
        # teacher centering and sharpening
        temp: float = self.teacher_temp_schedule[step]
        teacher_out = ((teacher_output-self.center) / temp
            ).reshape(-1, self.subspace_num, self.subspace_dim
            ).softmax(-1).reshape(-1, self.total_dim)
        teacher_out = teacher_out.detach().chunk(2)
        BS: int = teacher_out[0].shape[0]

        dino_loss = 0
        ent_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            # q1, q2 = q.chunk(2, dim=-1)
            for iv, v in enumerate(student_out):
                if iv == iq:
                    # we skip cases where student and teacher operate on the same view
                    continue
                loss_d = (-q * v.log()).sum(-1) / self.subspace_num
                p: Tensor = torch.einsum('np,nq->pq', [q, v]) / BS
                p = p.masked_select(self.mask)
                loss_e = (p * p.log()).sum() / (self.subspace_num*self.subspace_num)
                dino_loss += loss_d.mean()
                ent_loss += loss_e
                n_loss_terms += 1
        dino_loss /= n_loss_terms
        ent_loss /= n_loss_terms
        # print(dino_loss.item(), ent_loss.item())
        total_loss = dino_loss + ent_loss
        # print(dino_loss, ent_loss)
        self.update_center(teacher_output)
        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_output):
        """
        Update center used for teacher output.
        """
        batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
        if dist.is_initialized():
            dist.all_reduce(batch_center)
            batch_center = batch_center / (len(teacher_output) * dist.get_world_size())
        else:
            batch_center = batch_center / len(teacher_output)

        # ema update
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)