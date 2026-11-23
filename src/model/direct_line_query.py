"""Direct source-query readout on the frozen pre-threshold spectrogram features."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

SLOTS = 9
BAND_ORIGIN = 30
LOCATABLE, UNRESOLVED, OFF = range(3)


class DirectLineQuery(nn.Module):
    def __init__(self, channels, num_queries=SLOTS):
        super().__init__()
        self.expanded = num_queries != SLOTS
        width = 96 if self.expanded else 24
        self.project = nn.Conv2d(channels, width, 1)
        self.position = nn.Linear(2, width)
        self.query = nn.Parameter(torch.randn(num_queries, width) / width**.5)
        if self.expanded:
            layer = nn.TransformerDecoderLayer(width, 4, dim_feedforward=384, dropout=0.,
                                               activation="gelu", batch_first=True)
            self.decoder = nn.TransformerDecoder(layer, num_layers=3)
        else:
            self.context = nn.MultiheadAttention(width, 4, batch_first=True)
            self.norm = nn.LayerNorm(width)
        self.frequency = nn.Linear(width, width)
        self.temporal = nn.Conv1d(width, width, 5, padding=2)
        self.center = nn.Linear(width, width)
        self.grid_offset = nn.Linear(width, 1)
        self.query_offset = nn.Linear(width, 1)
        self.state = nn.Linear(width, 3)
        self.exists = nn.Linear(width, 1)
        self.scale = width**-.5

    def forward(self, features):
        b, _, t, f = features.shape
        time = torch.linspace(-1., 1., t, device=features.device)
        frequency = torch.linspace(-1., 1., f, device=features.device)
        pos = torch.stack(torch.meshgrid(time, frequency, indexing="ij"), dim=-1)
        tokens = self.project(features).permute(0, 2, 3, 1) + self.position(pos)
        memory = F.adaptive_avg_pool2d(tokens.permute(0, 3, 1, 2), (16, 64)).flatten(2).transpose(1, 2)
        query = self.query.expand(b, -1, -1)
        if self.expanded:
            query = self.decoder(query, memory)
        else:
            context, _ = self.context(query, memory, memory, need_weights=False)
            query = self.norm(query + context)
        scores = torch.einsum("bqd,btfd->bqtf", self.frequency(query), tokens) * self.scale
        per_frame = torch.einsum("bqtf,btfd->bqtd", scores.softmax(-1), tokens) + query[:, :, None]
        temporal = self.temporal(per_frame.flatten(0,1).transpose(1,2)).transpose(1,2)
        per_frame = per_frame + F.gelu(temporal).reshape_as(per_frame)
        centers = torch.einsum("bqtd,btfd->bqtf", self.center(per_frame), tokens) * self.scale
        delta = .5 * (self.grid_offset(tokens).squeeze(-1)[:, None] + self.query_offset(per_frame)).tanh()
        whole = query if self.expanded else per_frame.mean(dim=2)
        return dict(instance=self.exists(whole).squeeze(-1).float(),
                    state=self.state(per_frame).float(), center=centers.float(), offset=delta.float())


def readout(output):
    """Keep raw scores for a common validation working point and slot IDs as rows."""
    state = output["state"].softmax(-1)
    winner = state.argmax(-1)
    cell = output["center"].argmax(-1, keepdim=True)
    hz = cell.squeeze(-1) + BAND_ORIGIN + output["offset"].gather(-1, cell).squeeze(-1)
    probability = output["instance"].sigmoid()[..., None] * state[..., LOCATABLE]
    return hz.clamp(BAND_ORIGIN, BAND_ORIGIN + output["center"].shape[-1] - 1), probability, winner


def report_mask(probability, winner, threshold):
    return (winner == LOCATABLE) & (probability > threshold)


def assign(cost, available):
    """Suppress pair assignments when an equal-cost alternative changes identity."""
    result = []
    for scene, (all_cost, mask) in enumerate(zip(cost.detach().cpu().numpy(), available.cpu().numpy())):
        sources = np.flatnonzero(mask)
        if not len(sources):
            continue
        matrix = all_cost[:, sources]
        query, indices = linear_sum_assignment(matrix)
        optimum = matrix[query, indices].sum(dtype=np.float64)
        for q, i in zip(query, indices):
            alternative = matrix.copy()
            alternative[q, i] = np.inf
            try:
                aq, ai = linear_sum_assignment(alternative)
            except ValueError:
                alternate = np.inf
            else:
                alternate = alternative[aq, ai].sum(dtype=np.float64)
            if not np.isclose(alternate, optimum, rtol=0., atol=1e-9):
                result.append((scene, int(q), int(sources[i])))
    return torch.tensor(result, device=cost.device, dtype=torch.long).reshape(-1, 3)


def source_frame_mean(values, mask, scenes, count, eligible_only=False):
    """Average valid frames within each source, then sources and scenes."""
    valid = mask.any(-1)
    values = (values * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    sums = values.new_zeros(count).scatter_add(0, scenes, values)
    supported = values.new_zeros(count).scatter_add(0, scenes, valid.float())
    per_scene = sums / supported.clamp_min(1)
    return per_scene.sum() / (supported > 0).sum().clamp_min(1) if eligible_only else per_scene.mean()


def center_targets(output, batch):
    """Return differentiable center-geometry costs and masks that never use a report gate."""
    logits, offsets = output["center"], output["offset"]
    b, q, t, bins = logits.shape
    if batch["present"].shape[1] > q:
        raise ValueError("source capacity exceeds query count")
    frequency = batch["f_hz"].float()
    active = batch["activity"] & batch["present"][..., None]
    cell = (frequency.round().long() - BAND_ORIGIN).clamp(0, bins - 1)
    occupied = (cell[:, :, None] == cell[:, None, :]) & active[:, None]
    loc = active & batch["position_valid"] & (occupied.sum(2) == 1)
    trusted = loc & batch["attribution_valid"]
    pre = trusted & batch["before"][:, None]
    anchors = torch.where((pre.sum(-1) >= 2)[..., None], pre, trusted)

    index = cell.transpose(1,2)[:, None].expand(b,q,t,-1)
    nll = -logits.log_softmax(-1).gather(-1,index).transpose(2,3)
    offsets_at_truth = offsets.gather(-1,index).transpose(2,3)
    delta = frequency - frequency.round()
    position_loss = nll + abs(offsets_at_truth - delta[:, None])
    cost = (position_loss * anchors[:, None]).sum(-1) / anchors[:, None].sum(-1).clamp_min(1)
    return cost, position_loss, loc, trusted, anchors, active


def local_negative(output, batch, instance, active, trusted, weak_matched):
    """At audited weak-line frames penalize unmatched reports in the exclusive band."""
    real = batch["native_background_unknown"]
    e_logit = output["instance"]
    e_logit = torch.where(real[:, None], e_logit.detach(), e_logit)
    state = output["state"]
    weak_hz = batch["f_hz"][:, :1]
    others = batch["f_hz"][:, 1:]
    lo, hi = batch["position_interval_hz"][:, 1:].unbind(-1)
    close = abs(others-weak_hz) <= 1.5
    intersects = (hi >= weak_hz-.75) & (lo <= weak_hz+.75)
    conflict = (active[:, 1:] & torch.where(trusted[:, 1:], close, intersects)).any(1)
    audited = (batch["audited_off"][:, 0] | (batch["audited_ref"][:, 0] & trusted[:, 0]))
    audited = audited & ~conflict & weak_matched[:, None]
    with torch.no_grad():
        centers, _, _ = readout(output)
        selected = (abs(centers-weak_hz) <= .75) & ~instance[..., None] & audited[:, None]
    log_not_loc = state[..., 1:].logsumexp(-1) - state.logsumexp(-1)
    error = -torch.logaddexp(F.logsigmoid(-e_logit)[..., None],
                            F.logsigmoid(e_logit)[..., None] + log_not_loc)
    frames = selected.any(1)
    averaged = (error * selected).sum(1) / selected.sum(1).clamp_min(1)
    per_scene = averaged.sum(1) / frames.sum(1).clamp_min(1)
    return per_scene.sum() / frames.any(1).sum().clamp_min(1), selected


def objective(output, batch, expanded=False):
    cost, position_loss, loc, trusted, anchors, active = center_targets(output, batch)
    b = cost.shape[0]
    if expanded:
        log_loc = output["state"].log_softmax(-1)[..., LOCATABLE]
        log_e = F.logsigmoid(output["instance"])
        cost = cost - log_e[..., None] - (
            log_loc[:, :, None] * anchors[:, None]).sum(-1) / anchors[:, None].sum(-1).clamp_min(1)
    j,k,s = assign(cost, anchors.sum(-1)>=2).T

    instance = torch.zeros_like(output["instance"], dtype=torch.bool)
    instance[j,k] = True
    complete = (instance.sum(1) == batch["present"].sum(1)) & ~batch["native_background_unknown"]
    instance_mask = instance | complete[:, None]
    raw = F.binary_cross_entropy_with_logits(output["instance"], instance.float(), reduction="none")
    empty = complete[:, None] & ~instance
    if expanded:
        positive_loss = (raw * instance).sum(1) / instance.sum(1).clamp_min(1)
        empty_loss = (raw * empty).sum(1) / empty.sum(1).clamp_min(1)
        li = (positive_loss + empty_loss).mean()
    else:
        li = ((raw * instance_mask).sum(-1) / instance_mask.sum(-1).clamp_min(1)).mean()

    # Position can be unknown even with bracketed evidence for an active source.
    left, right = trusted.cumsum(-1)>0, trusted.flip(-1).cumsum(-1).flip(-1)>0
    frequency = batch["f_hz"].float()
    peaks = batch["mixture_peak_hz"]
    distance = abs(peaks[:, :, None] - frequency[:, None, :])
    own_peak = (abs(peaks-frequency)<=.75) & (((distance<=.75) & active[:, None]).sum(2) == 1)
    unresolved = (active & ~batch["position_valid"] & left & right & own_peak
                  & ~batch["native_background_unknown"][:, None, None])
    closed = ~active & batch["audited_off"] & batch["present"][..., None]
    states = torch.full_like(active, -100, dtype=torch.long)
    reliable = trusted if expanded else loc
    states[reliable] = LOCATABLE
    states[unresolved] = UNRESOLVED
    states[closed] = OFF
    y = states[j,s]
    state_error = F.cross_entropy(output["state"][j,k].transpose(1,2), y, ignore_index=-100, reduction="none")
    ls = source_frame_mean(state_error, y!=-100, j, b, expanded)
    lc = source_frame_mean(position_loss[j,k,s], reliable[j,s], j, b, expanded)
    parts = (li, ls, lc)
    if expanded:
        weak_matched = torch.zeros_like(complete)
        weak_matched[j[s==0]] = True
        ll, local = local_negative(output, batch, instance, active, trusted, weak_matched)
        parts += (ll,)

    real = batch["native_background_unknown"]
    counters = []
    for scenes in (~real, real):
        selected = scenes[j]
        metrics = (scenes.sum(), (instance_mask & scenes[:, None]).sum(),
                   (instance & scenes[:, None]).sum(), (selected[:, None] & (y != -100)).sum(),
                   (selected[:, None] & reliable[j, s]).sum(), (selected[:, None] & (y == UNRESOLVED)).sum(),
                   (selected[:, None] & (y == OFF)).sum(),
                   (scenes[:, None] & batch["present"] & (anchors.sum(-1) < 2)).sum())
        if expanded:
            local_scene = local & scenes[:, None, None]
            state_support = torch.zeros_like(complete)
            pos_support = torch.zeros_like(complete)
            state_support[j[(y != -100).any(1)]] = True
            pos_support[j[reliable[j, s].any(1)]] = True
            metrics += ((empty & scenes[:, None]).sum(), (~instance_mask & scenes[:, None]).sum(),
                        local_scene.sum(), local_scene.any(1).sum(), local_scene.flatten(1).any(1).sum(),
                        (instance_mask.any(1) & scenes).sum(), (state_support & scenes).sum(),
                        (pos_support & scenes).sum(), (selected & (y != -100).any(1)).sum(),
                        (selected & reliable[j, s].any(1)).sum())
        counters.append(torch.stack(metrics))
    return sum(parts), parts, torch.stack(counters)
