from dataclasses import dataclass

import math
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture

from src.utils import get_rank, rank_print


@dataclass
class DinoLossConfig:
    dino_out_dim: int = 65536
    dino_warmup_teacher_temp: float = 0.04
    dino_teacher_temp: float = 0.04
    dino_warmup_teacher_temp_steps: int = 0
    dino_nsteps: int = 10000
    dino_n_crops: int = 8
    dino_const_student_temp_steps: int = 10000
    dino_student_temp: float = 0.1
    dino_student_temp_final: float = 0.5
    dino_center_momentum: float = 0.9
    dino_subspace_num: int = 2
    dino_version: int = 1
    dino_reg: float = 0.3

class DinoLoss(nn.Module):
    def __init__(self, cfg: DinoLossConfig):
        super().__init__()
        self.cfg = cfg
        self.warmup_teacher_temp = cfg.dino_warmup_teacher_temp
        self.teacher_temp = cfg.dino_teacher_temp
        self.warmup_teacher_temp_steps = cfg.dino_warmup_teacher_temp_steps
        self.nsteps = cfg.dino_nsteps + 1
        self.n_crops = cfg.dino_n_crops
        self.student_temp = cfg.dino_student_temp
        if cfg.dino_version in [5,]:
            self.student_temp_scheduler = np.concatenate((
                    np.ones(cfg.dino_const_student_temp_steps) * cfg.dino_student_temp,
                    np.linspace(cfg.dino_student_temp, cfg.dino_student_temp_final, 
                                cfg.dino_nsteps - cfg.dino_const_student_temp_steps)
            ))
        else:
            self.student_temp_scheduler = None
        self.center_momentum = cfg.dino_center_momentum
        self.register_buffer("center", torch.zeros(1, cfg.dino_out_dim))
        self.teacher_temp_schedule = np.concatenate((
                np.linspace(cfg.dino_warmup_teacher_temp, cfg.dino_teacher_temp, 
                            cfg.dino_warmup_teacher_temp_steps),
                np.ones(cfg.dino_nsteps - cfg.dino_warmup_teacher_temp_steps) * cfg.dino_teacher_temp
        ))
        self.subspace_num = cfg.dino_subspace_num
        self.subspace_dim = cfg.dino_out_dim // cfg.dino_subspace_num
        if cfg.dino_version == 1:
            self.forward_function = self.forward_v1
        elif cfg.dino_version == 2:
            self.forward_function = self.forward_v2
        elif cfg.dino_version == 3:
            self.forward_function = self.forward_v3
        elif cfg.dino_version == 4:
            self.forward_function = self.forward_v4
        elif cfg.dino_version == 5:
            self.forward_function = self.forward_v5
        else:
            raise ValueError(f'invalid dino version: {cfg.dino_version}')

    def load_valid(self, path):
        idx = list(set([int(line.strip().split()[-1]) for line in open(path)]))
        n = len(idx)
        self.center = self.center[[0], idx].unsqueeze(0)

    def forward(self, student_output: torch.Tensor, teacher_output: torch.Tensor, step):
        return self.forward_function(student_output, teacher_output, step)

    def forward_v1(self, student_output: torch.Tensor, teacher_output: torch.Tensor, step):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        """
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(self.n_crops + 2)
        
        # teacher centering and sharpening
        temp = self.teacher_temp_schedule[step]
        teacher_out = F.softmax((teacher_output - self.center) / temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2)

        total_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v == iq:
                    # we skip cases where student and teacher operate on the same view
                    continue
                loss = torch.sum(-q * F.log_softmax(student_out[v], dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1
        total_loss /= n_loss_terms
        self.update_center(teacher_output)
        return total_loss

    def forward_v2(self, student_output: torch.Tensor, teacher_output: torch.Tensor, step):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        """
        student_out = (student_output / self.student_temp
            ).reshape(-1, self.subspace_num, self.subspace_dim
            ).softmax(-1).flatten(1)
        student_out = student_out.chunk(self.n_crops + 2)
        
        # teacher centering and sharpening
        temp: float = self.teacher_temp_schedule[step]
        teacher_out = ((teacher_output-self.center) / temp
            ).reshape(-1, self.subspace_num, self.subspace_dim
            ).softmax(-1).flatten(1)
        teacher_out = teacher_out.detach().chunk(2)

        total_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            for iv, v in enumerate(student_out):
                if iv == iq:
                    # we skip cases where student and teacher operate on the same view
                    continue
                loss = torch.sum(-q * v.log(), dim=-1).mean()
                total_loss += loss
                n_loss_terms += 1
        total_loss /= n_loss_terms
        self.update_center(teacher_output)
        return total_loss

    def forward_v3(self, student_output: torch.Tensor, teacher_output: torch.Tensor, step):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        """
        N, D = student_output.size()
        diag = torch.eye(D, dtype=torch.bool, device=student_output.device)
        student_out = student_output / self.student_temp
        Z_a_std = torch.sqrt(student_out.var(dim=0) + 1e-04)
        var_loss = torch.mean(F.relu(1 - Z_a_std))
        # Z_a = student_out - student_out.mean(dim=0)
        # Z_a_cov = (Z_a.T @ Z_a) / (N - 1)
        # cov_loss = Z_a_cov[~diag].pow_(2).sum() / D
        
        # teacher centering and sharpening
        temp = self.teacher_temp_schedule[step]
        teacher_out = F.softmax((teacher_output - self.center) / temp, dim=-1)
        Z_b_std = torch.sqrt(teacher_out.var(dim=0) + 1e-04)
        var_loss += torch.mean(F.relu(1 - Z_b_std))
        # Z_b = teacher_out - teacher_out.mean(dim=0)
        # Z_b_cov = (Z_b.T @ Z_b) / (N - 1)
        # cov_loss += Z_b_cov[~diag].pow_(2).sum() / D

        student_out = student_out.chunk(self.n_crops + 2)
        teacher_out = teacher_out.detach().chunk(2)

        def compute_cov(z_t: torch.Tensor, z_s: torch.Tensor):
            z = z_t.T @ z_s
            t = z_t.pow(2).sum(0, keepdim=True).sqrt().T @ z_s.pow(2).sum(0, keepdim=True).sqrt()
            z /= t
            return z[~diag].sum()


        dino_loss = 0
        cov_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v == iq:
                    # we skip cases where student and teacher operate on the same view
                    cov_loss += compute_cov(q, student_out[v])
                    continue
                loss = torch.sum(-q * F.log_softmax(student_out[v], dim=-1), dim=-1)
                dino_loss += loss.mean()
                cov_loss += compute_cov(q, student_out[v])
                n_loss_terms += 1
        dino_loss /= n_loss_terms
        cov_loss /= n_loss_terms + 2
        total_loss = dino_loss + self.cfg.dino_reg * (var_loss + cov_loss)

        self.update_center(teacher_output)
        return total_loss

    def forward_v4(self, student_output: torch.Tensor, teacher_output: torch.Tensor, step):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        """

        cos_m = math.cos(0.2)
        sin_m = math.sin(0.2)

        # make the function cos(theta+m) monotonic decreasing while theta in [0°,180°]
        th = math.cos(math.pi - 0.2)
        mm = math.sin(math.pi - 0.2) * 0.2

        def aam(cosine: torch.Tensor, label: torch.Tensor):
            sine = torch.sqrt((1.0 - torch.mul(cosine, cosine)).clamp(0, 1)) # sin(theta)
            phi = cosine * cos_m - sine * sin_m # cos(theta + m)
            phi = torch.where((cosine - th) > 0, phi, cosine - mm)
            one_hot = torch.zeros_like(cosine, device=cosine.device)
            one_hot.scatter_(1, label.view(-1, 1), 1)
            
            logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
            logits = logits * 30
            return logits

        student_out = student_output / self.student_temp
        student_out = student_out.chunk(self.n_crops + 2)
        
        # teacher centering and sharpening
        temp = self.teacher_temp_schedule[step]
        teacher_out = F.softmax((teacher_output - self.center) / temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2)

        total_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            label = q.argmax(1)
            for v in range(len(student_out)):
                if v == iq:
                    # we skip cases where student and teacher operate on the same view
                    continue
                loss = torch.sum(-q * F.log_softmax(aam(student_out[v], label), dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1
        total_loss /= n_loss_terms
        self.update_center(teacher_output)
        return total_loss

    def forward_v5(self, student_output: torch.Tensor, teacher_output: torch.Tensor, step):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        """
        # use student temp schedule
        student_temp = self.student_temp_scheduler[step]
        student_out = student_output / student_temp
        student_out = student_out.chunk(self.n_crops + 2)
        
        # teacher centering and sharpening
        temp = self.teacher_temp_schedule[step]
        teacher_out = F.softmax((teacher_output - self.center) / temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2)

        total_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v == iq:
                    # we skip cases where student and teacher operate on the same view
                    continue
                loss = torch.sum(-q * F.log_softmax(student_out[v], dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1
        total_loss /= n_loss_terms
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
class DinoConfidenceLossConfig:
    dino_out_dim: int = 65536
    dino_teacher_temp: float = 0.04
    dino_nsteps: int = 10000
    dino_n_crops: int = 8
    dino_student_temp: float = 0.1
    dino_center_momentum: float = 0.9
    dino_version: int = 1
    dino_freeze_step: int = 1000
    # v1
    dino_target_gate: float = 0.6
    # v2
    dino_memory_bank: int = 1000
    dino_refresh_step: int = 1000
    dino_gate_algo: int = 1

class DinoConfidenceLoss(nn.Module):
    def __init__(self, cfg: DinoConfidenceLossConfig):
        super().__init__()
        self.cfg = cfg
        self.n_crops = cfg.dino_n_crops
        self.teacher_temp = cfg.dino_teacher_temp
        self.student_temp = cfg.dino_student_temp
        self.center_momentum = cfg.dino_center_momentum
        self.center: torch.Tensor
        self.register_buffer("center", torch.zeros(1, cfg.dino_out_dim))

        if cfg.dino_version == 1:
            self.forward = self.forward_v1 
            self.freeze_step = cfg.dino_freeze_step
            self.target_gate = cfg.dino_target_gate
        elif cfg.dino_version == 2:
            self.forward = self.forward_v2
            self.cur_target = -100
            self.freeze_step = cfg.dino_freeze_step
            self.memory_bank_size = cfg.dino_memory_bank
            self.refresh_step = cfg.dino_refresh_step
            self.gate_algo = cfg.dino_gate_algo
            assert self.gate_algo in [1, 2, 3], f'invalid gate algorithm {cfg.dino_gate_algo}'
            self.cur_pos: torch.Tensor
            self.cur_step: torch.Tensor
            self.memory_bank: torch.Tensor
            self.drop_num: torch.Tensor
            self.register_buffer('cur_pos', torch.zeros(1, dtype=torch.int))
            self.register_buffer('cur_step', torch.zeros(1, dtype=torch.int))
            self.register_buffer('memory_bank', torch.zeros(cfg.dino_memory_bank))
            self.register_buffer('drop_num', torch.zeros(1, dtype=torch.int))
            # self.register_buffer('cur_target', torch.zeros(cfg.dino_accu_chunk))
        else:
            raise ValueError(f'invalid dino version: {cfg.dino_version}')
    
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

    def forward_v1(self, student_output: torch.Tensor, teacher_output: torch.Tensor, step):
        """
        filter out confidence, after sharpening, lower than gate
        """
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(self.n_crops + 2)
        
        # teacher centering and sharpening
        teacher_out = F.softmax((teacher_output - self.center) / self.teacher_temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2)

        total_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            if step <= self.freeze_step:
                hc_index = torch.tensor([True] * q.shape[0])
            else:
                high_confidence, _ = q.max(1)
                hc_index = high_confidence >= self.target_gate
            q = q[hc_index]
            for v in range(len(student_out)):
                if v == iq:
                    # we skip cases where student and teacher operate on the same view
                    continue
                loss = torch.sum(-q * F.log_softmax(student_out[v][hc_index], dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1
        total_loss /= n_loss_terms
        self.update_center(teacher_output)
        return total_loss
    
    def forward_v2(self, student_output: torch.Tensor, teacher_output: torch.Tensor, step):
        """
        filter out confidence, after sharpening, lower than gate
        estimate gate by gaussian
        """
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(self.n_crops + 2)
        
        # teacher centering and sharpening
        teacher_out = F.softmax((teacher_output - self.center) / self.teacher_temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2)

        total_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            # update 
            B = q.shape[0]
            qmax = q.detach().max(1)[0]
            self.memory_bank[self.cur_pos:self.cur_pos+B] = qmax
            self.cur_pos += B
            if self.cur_pos >= self.memory_bank_size:
                self.cur_pos -= self.cur_pos

            if step <= self.freeze_step:
                hc_index = torch.tensor([True] * B, device=q.device)
            else:
                if self.cur_step >= self.refresh_step or self.cur_target == -100:
                    if self.gate_algo == 1:
                        self.cur_target = 2 * self.memory_bank.mean().cpu().item() - 1
                    elif self.gate_algo == 2:
                        m = GaussianMixture().fit(self.memory_bank.reshape(-1, 1).cpu().numpy())
                        self.cur_target = m.means_ - m.covariances_
                    elif self.gate_algo == 3:
                        self.cur_target = self.memory_bank.mean().cpu().item()
                    self.cur_step -= self.cur_step
                    drop_rate = (self.drop_num / self.memory_bank_size * 100).item()
                    self.drop_num -= self.drop_num
                    rank_print(0, f"rank{get_rank()} {self.cur_target}, {drop_rate: .1f}%")

                hc_index = qmax >= self.cur_target
                self.cur_step += 1
            self.drop_num += hc_index.sum()
            q = q[hc_index]

            for iv, v in enumerate(student_out):
                if iv == iq:
                    # we skip cases where student and teacher operate on the same view
                    continue
                v = v[hc_index]
                loss = torch.sum(-q * F.log_softmax(v, dim=-1), dim=-1)
                total_loss += loss.sum()
                n_loss_terms += hc_index.sum()
                
        total_loss /= n_loss_terms
        self.update_center(teacher_output)
        return total_loss