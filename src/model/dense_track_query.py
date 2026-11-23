"""Clip-wide query ownership of frozen dense line candidates."""

from itertools import permutations
from math import sqrt

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

QUERY_COUNT = 4
THRESHOLD = 0.9601374864578247
MATCH_HZ = .75
LOCALIZABLE, UNRESOLVED, OFF = range(3)


def pack_candidates(hz, probability):
    """Keep all gated [B,T,F] input cells, in native frequency order."""
    gate = probability > THRESHOLD
    n = hz.shape[-1]
    k = max(1, int(gate.sum(-1).amax()))
    grid = torch.arange(n, device=hz.device).expand_as(hz).masked_fill(~gate, n)
    cell = grid.topk(k, dim=-1, largest=False).values
    valid = cell < n
    safe = cell.clamp_max(n - 1)
    return cell, hz.gather(-1, safe), probability.gather(-1, safe), valid


class DenseTrackQuery(nn.Module):
    """Four clip-level slots attend to all observed candidates once."""

    def __init__(self):
        super().__init__()
        width = 32
        self.token = nn.Sequential(nn.Linear(4, width), nn.GELU(), nn.Linear(width, width))
        self.query = nn.Parameter(torch.randn(QUERY_COUNT, width) / sqrt(width))
        self.null_token = nn.Parameter(torch.zeros(1, width))
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.time = nn.Sequential(nn.Linear(1, width), nn.GELU(), nn.Linear(width, width))
        self.pointer = nn.Linear(width, width)
        self.missing = nn.Linear(width, 1)
        self.state = nn.Linear(2 * width, 3)

    def forward(self, cell, hz, probability, valid):
        length = cell.shape[1]
        time = torch.linspace(-1, 1, length, device=hz.device)
        inputs = torch.stack((time[None,:,None].expand_as(hz),
                              cell.to(hz.dtype) / 127.5 - 1,
                              (hz - cell - 30) * 2,
                              (probability - THRESHOLD) / (1 - THRESHOLD)), dim=-1)
        inputs = inputs.masked_fill(~valid[..., None], 0.)
        tokens = self.token(inputs)
        count = cell.shape[0]
        all_tokens = torch.cat((tokens.flatten(1,2), self.null_token.expand(count,1,-1)), dim=1)
        key_mask = F.pad(~valid.flatten(1), (0,1), value=False)
        start = self.query.expand(count,-1,-1)
        context, _ = self.attention(start, all_tokens, all_tokens, key_padding_mask=key_mask, need_weights=False)
        query_frames = self.norm(start + context)[:,:,None] + self.time(time[:,None])[None,None]
        point_logits = torch.einsum("bqtd,btkd->bqtk",self.pointer(query_frames),tokens) / sqrt(tokens.shape[-1])
        point_logits = point_logits.masked_fill(~valid[:,None], -1.e4)
        logits = torch.cat((point_logits,self.missing(query_frames)),dim=-1)
        attended = torch.einsum("bqtk,btkd->bqtd",logits.softmax(-1)[...,:-1],tokens)
        return logits.float(), self.state(torch.cat((query_frames,attended),dim=-1)).float()


def anchor_assignment(cost, eligible):
    """Return only query/source assignments common to all optimal clip matches."""
    result=[]
    for b,(row, mask) in enumerate(zip(cost.detach().cpu().numpy(),eligible.cpu().numpy())):
        sources=np.flatnonzero(mask)
        if not len(sources):
            continue
        choices=np.array(list(permutations(range(QUERY_COUNT),len(sources))),dtype=int)
        values=row[choices,sources].sum(axis=1)
        optimal=choices[np.isclose(values,values.min(),rtol=0,atol=1e-9)]
        for j,s in enumerate(sources):
            if (optimal[:,j]==optimal[0,j]).all():
                result.append((b,int(optimal[0,j]),int(s)))
    return torch.tensor(result,device=cost.device,dtype=torch.long).reshape(-1,3)


def objective(logits, states, packed, batch):
    _,hz,_,valid = packed
    frequency=batch["f_hz"].float()
    active=batch["activity"] & batch["present"][...,None]
    localizable=active & batch["position_valid"]
    distance=abs(frequency[...,None]-hz[:,None])
    possible=active[...,None] & (distance<=MATCH_HZ) & valid[:,None]
    exclusive=possible & (possible.sum(1)==1)[:,None]
    low,high=batch["position_interval_hz"].unbind(-1)
    unresolved=active & ~localizable
    uncertain=(unresolved[...,None] & (low[...,None]<=hz[:,None]) & (hz[:,None]<=high[...,None])).any(1)
    group=exclusive & localizable[...,None] & ~uncertain[:,None]
    covered=group.any(-1)
    attribution=batch["attribution_valid"] & localizable

    # Use two covered pre-valley anchors whenever pre-valley identity exists.
    # Otherwise use the first two eligible observations in the clip.
    before=attribution & batch["before"][:,None]
    pre=before & covered
    pre_rank=pre.flip(-1).cumsum(-1).flip(-1)
    all_anchors=attribution & covered
    early=all_anchors & (all_anchors.cumsum(-1)<=2)
    anchors=torch.where((before.sum(-1)>=2)[...,None],pre & (pre_rank<=2),early)
    anchor_ready=anchors.sum(-1)==2
    point_logp=logits.log_softmax(-1)[...,:-1]
    group_logp=point_logp[:,:,None].masked_fill(~group[:,None],-1.e4).logsumexp(-1)
    cost=-(group_logp*anchors[:,None]).sum(-1)/2
    matched=anchor_assignment(cost,anchor_ready)
    b,q,s=matched.T
    memberships=covered[b,s]
    associate_loss=-(group_logp[b,q,s]*memberships).sum()/memberships.sum().clamp_min(1)

    # In a merged frame, keep a state label only with evidence for this source:
    # a supported peak, an exclusive candidate, and observations on both sides.
    earlier=attribution.cumsum(-1)>0
    later=attribution.flip(-1).cumsum(-1).flip(-1)>0
    present_peak=abs(batch["mixture_peak_hz"]-frequency)<=MATCH_HZ
    continued=(unresolved & exclusive.any(-1) & earlier & later & present_peak
               & ~batch["native_background_unknown"][:,None,None])
    closed=~active & batch["audited_off"] & batch["present"][...,None]
    target_state=torch.full_like(states[...,0],-100,dtype=torch.long)
    source_state=torch.full_like(frequency,-100,dtype=torch.long)
    source_state[localizable]=LOCALIZABLE
    source_state[continued]=UNRESOLVED
    source_state[closed]=OFF
    used=torch.zeros_like(states[:,:,0,0],dtype=torch.bool)
    used[b,q]=True
    fully_matched=used.sum(1)==batch["present"].sum(1)
    known_empty=~used & (fully_matched & ~batch["native_background_unknown"])[:,None]
    target_state[known_empty]=OFF
    target_state[b,q]=source_state[b,s]
    state_count=(target_state!=-100).sum()
    state_loss=F.cross_entropy(states.flatten(0,2),target_state.flatten(),ignore_index=-100,reduction="sum")
    state_loss=state_loss/state_count.clamp_min(1)
    return associate_loss+state_loss,torch.stack((memberships.sum(),state_count,len(matched)*torch.ones_like(state_count),
          (localizable & ~covered).sum(),(anchor_ready.sum()-len(matched)),
          (target_state==UNRESOLVED).sum(),closed[b,s].sum(),known_empty.sum()))


def decode(cell, valid, logits, states, frequencies):
    """One-to-one per frame with a zero-relative-score null for each query."""
    result=np.full((QUERY_COUNT,cell.shape[0]),np.nan)
    keep=np.zeros_like(frequencies,dtype=bool)
    for t in range(cell.shape[0]):
        active=states[:,t].argmax(axis=-1)==LOCALIZABLE
        use=valid[t]
        points=cell[t,use]
        if not len(points) or not active.any():
            continue
        gain=logits[:,t,:-1][:,use]-logits[:,t,-1:]
        costs=np.where(active[:,None] & (gain>0),-gain,np.inf)
        query,assigned=linear_sum_assignment(np.column_stack((costs,np.zeros((QUERY_COUNT,QUERY_COUNT)))))
        finite=assigned<len(points)
        selected=points[assigned[finite]]
        keep[selected,t]=True
        result[query[finite],t]=frequencies[selected,t]
    return result,keep
