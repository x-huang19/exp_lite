"""Training targets for the frozen dense f+H candidate location-quality head."""

import torch
from torch.nn import functional as F

from src.model.weak_line_single_band import BAND_START_HZ


MATCH_HZ = .75


def quality_targets(hz, probability, batch, threshold):
    """Return soft targets and a valid mask, in [batch, time, frequency] order."""
    frequency = batch["f_hz"].float()
    grid = torch.arange(hz.shape[-1], device=hz.device) + BAND_START_HZ
    active = batch["activity"]
    localizable = active & batch["position_valid"]
    raw = frequency.round()
    conflict = ((raw[:,:,None] == raw[:,None,:]) & active[:,None,:]).sum(2) > 1
    d = abs(frequency[...,None] - hz[:,None]).masked_fill(~localizable[...,None], torch.inf)
    minimum = d.amin(1)
    nearest = d == minimum[:,None]
    positive = minimum < MATCH_HZ
    target = (1.-minimum/MATCH_HZ).clamp_min(0.)
    local_grid = abs(raw[...,None]-grid) <= 1
    requested = (localizable[...,None] & local_grid).any(1) | ((probability>threshold) & ~positive)
    left,right = batch["position_interval_hz"].unbind(-1)
    unknown = ((active & ~localizable)[...,None] & (left[...,None]<=hz[:,None])
               & (right[...,None]>=hz[:,None])).any(1)
    same_cell_conflict = (active[...,None] & conflict[...,None]
                          & ((raw[...,None]==grid) | (nearest & (d<=MATCH_HZ)))).any(1)
    tie = minimum.isfinite() & (nearest.sum(1)>1)
    valid = requested & ~unknown & ~same_cell_conflict & ~tie & ~batch["native_background_unknown"][:,None,None]
    return target,valid


def quality_loss(logits,target,valid):
    positive = valid & (target>0)
    zero = valid & ~positive
    num_pos,num_zero = positive.sum(),zero.sum()
    loss = F.binary_cross_entropy_with_logits(logits,target,reduction="none")
    return (((loss*positive).sum()/num_pos.clamp_min(1) + (loss*zero).sum()/num_zero.clamp_min(1))
            / ((num_pos>0).int()+(num_zero>0).int()).clamp_min(1))
