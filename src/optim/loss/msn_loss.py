# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copy-paste from https://github.com/facebookresearch/msn/blob/main/src/losses.py

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F


class AllReduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if (
            dist.is_available()
            and dist.is_initialized()
            and (dist.get_world_size() > 1)
        ):
            x = x.contiguous() / dist.get_world_size()
            dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grads):
        return grads

@dataclass
class MsnLossConfig:
    msn_num_views: int = 1
    msn_tau: float = 0.1
    msn_me_max: bool = True
    msn_memax_weight: float = 1.
    msn_ent_weight: float = 0.

    msn_num_proto: int = 1024
    msn_proto_dim: int = 256
    msn_freeze_proto: bool = False
    msn_label_smoothing: float = 0.0

    msn_use_entropy: bool = True
    msn_use_sinkhorn: bool = True
    msn_temp_init: float = 0.25
    msn_temp_final: float = 0.25
    msn_total_steps: int = 1000
    msn_subcenter_k: int = 1

class MsnLoss(nn.Module):
    def __init__(
        self, 
        cfg: MsnLossConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.num_views = cfg.msn_num_views
        self.tau = cfg.msn_tau
        self.me_max = cfg.msn_me_max
        self.memax_weight = cfg.msn_memax_weight
        self.ent_weight = cfg.msn_ent_weight
        self.use_entropy = cfg.msn_use_entropy
        self.use_sinkhorn = cfg.msn_use_sinkhorn
        self.subcenter_k = cfg.msn_subcenter_k

        self.prototypes = torch.empty(cfg.msn_num_proto, cfg.msn_proto_dim)
        _sqrt_k = (1./cfg.msn_proto_dim)**0.5
        torch.nn.init.uniform_(self.prototypes, -_sqrt_k, _sqrt_k)
        self.prototypes = torch.nn.Parameter(
            self.prototypes * cfg.msn_subcenter_k, 
            requires_grad=True
        )
        # -- init prototype labels
        self.proto_labels = self.one_hot(
            torch.tensor([i for i in range(cfg.msn_num_proto)]), 
            cfg.msn_num_proto,
            cfg.msn_label_smoothing
        )
        self.proto_labels = torch.nn.Parameter(self.proto_labels, False)
        if cfg.msn_freeze_proto:
            self.prototypes.requires_grad_(False)

        _increment_T = (cfg.msn_temp_final - cfg.msn_temp_init) / (cfg.msn_total_steps )
        self.sharpen_scheduler = list(cfg.msn_temp_init + (_increment_T*i) for i in range(int(cfg.msn_total_steps)+1))

    @staticmethod
    def one_hot(targets, num_classes, smoothing):
        off_value = smoothing / num_classes
        on_value = 1. - smoothing + off_value
        targets = targets.long().view(-1, 1)
        return torch.full(
                (len(targets), num_classes), 
                off_value
            ).scatter_(1, targets, on_value)

    @staticmethod
    def sharpen(p, T):
        sharp_p = p**(1./T)
        sharp_p /= torch.sum(sharp_p, dim=1, keepdim=True)
        return sharp_p

    @staticmethod
    def snn(query, supports, support_labels, temp, proto_num, subcenter_k, indices=None):
        """ Soft Nearest Neighbours similarity classifier """
        query = F.normalize(query) 
        supports = F.normalize(supports)
        sims = query @ supports.T
        if subcenter_k > 1:
            sims = sims.reshape(-1, proto_num, subcenter_k)
            if indices:
                sims = sims.gather(2, indices).squeeze(-1)
            else:
                sims, indices = sims.max(2, keepdim=True)
                sims = sims.squeeze(-1)
        return F.softmax(sims / temp, dim=1) @ support_labels, indices

    def forward(
        self,
        anchor_views,
        target_views,
        step
    ):
        # Step 1: compute targets for anchor predictions
        with torch.no_grad():
            targets, indices = self.snn(
                    target_views, 
                    self.prototypes, 
                    self.proto_labels, 
                    self.tau,
                    self.cfg.msn_num_proto,
                    self.subcenter_k,
                )
            targets = self.sharpen(
                targets, 
                T=self.sharpen_scheduler[step]
            )
            if self.use_sinkhorn:
                targets = self.distributed_sinkhorn(targets)
            targets = torch.cat(
                [targets for _ in range(self.num_views)], 
                dim=0
            )

        # Step 2
        probs, indices = self.snn(
            anchor_views, 
            self.prototypes, 
            self.proto_labels, 
            self.tau,
            self.cfg.msn_num_proto,
            self.subcenter_k,
            indices
        )

        # Step 3: compute cross-entropy loss H(targets, queries)
        loss = torch.mean(torch.sum(torch.log(probs**(-targets)), dim=1))

        # Step 4: compute me-max regularizer
        rloss = 0.
        if self.me_max:
            avg_probs = AllReduce.apply(torch.mean(probs, dim=0))
            rloss = - torch.sum(torch.log(avg_probs**(-avg_probs))) + math.log(float(len(avg_probs)))

        sloss = 0.
        if self.use_entropy:
            sloss = torch.mean(torch.sum(torch.log(probs**(-probs)), dim=1))

        loss = loss + self.memax_weight * rloss + self.ent_weight * sloss
        return loss


    @staticmethod
    @torch.no_grad()
    def distributed_sinkhorn(Q, num_itr=3, use_dist=True):
        _got_dist = use_dist and dist.is_available() \
            and dist.is_initialized() \
            and (dist.get_world_size() > 1)

        if _got_dist:
            world_size = dist.get_world_size()
        else:
            world_size = 1

        Q = Q.T
        B = Q.shape[1] * world_size  # number of samples to assign
        K = Q.shape[0]  # how many prototypes

        # make the matrix sums to 1
        sum_Q = torch.sum(Q)
        if _got_dist:
            dist.all_reduce(sum_Q)
        Q /= sum_Q

        for it in range(num_itr):
            # normalize each row: total weight per prototype must be 1/K
            sum_of_rows = torch.sum(Q, dim=1, keepdim=True)
            if _got_dist:
                dist.all_reduce(sum_of_rows)
            Q /= sum_of_rows
            Q /= K

            # normalize each column: total weight per sample must be 1/B
            Q /= torch.sum(Q, dim=0, keepdim=True)
            Q /= B

        Q *= B  # the colomns must sum to 1 so that Q is an assignment
        return Q.T
