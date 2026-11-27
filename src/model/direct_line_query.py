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
    def __init__(self, channels, num_queries=SLOTS, source_report=False):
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
        self.report = nn.Linear(width,1) if source_report else None

    def forward(self, features, return_report_features=False, *, refine=None):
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
        grid_offset = self.grid_offset(tokens).squeeze(-1)[:, None]
        if refine is not None:
            # The final read must cast these same weights with gradients.
            with torch.no_grad(), torch.autocast("cuda", enabled=torch.is_autocast_enabled(), cache_enabled=False):
                first, offset = self.read_geometry(per_frame, tokens, grid_offset)
                hz = continuous_centers(first.float(), offset.float())
            per_frame = refine(per_frame, hz)
        centers, delta = self.read_geometry(per_frame, tokens, grid_offset)
        whole = query if self.expanded else per_frame.mean(dim=2)
        output = dict(instance=self.exists(whole).squeeze(-1).float(),
                      state=self.state(per_frame).float(),center=centers.float(),offset=delta.float())
        if self.report is not None:
            output["report"] = self.report(per_frame).squeeze(-1).float()
        if return_report_features:
            output["report_features"] = per_frame
        return output

    def read_geometry(self, per_frame, tokens, grid_offset):
        centers = torch.einsum("bqtd,btfd->bqtf", self.center(per_frame), tokens) * self.scale
        delta = .5 * (grid_offset + self.query_offset(per_frame)).tanh()
        return centers, delta


def continuous_centers(center, offset):
    cell = center.argmax(-1, keepdim=True)
    hz = cell.squeeze(-1) + BAND_ORIGIN + offset.gather(-1, cell).squeeze(-1)
    return hz.clamp(BAND_ORIGIN, BAND_ORIGIN + center.shape[-1] - 1)


def readout(output):
    """Keep raw scores for a common validation working point and slot IDs as rows."""
    state = output["state"].softmax(-1)
    winner = state.argmax(-1)
    hz = continuous_centers(output["center"], output["offset"])
    probability = (output["report"].sigmoid() if "report" in output else
                   output["instance"].sigmoid()[..., None] * state[..., LOCATABLE])
    return hz, probability, winner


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


def center_targets(output, batch, source_report=False):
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
    if source_report:
        trusted, anchors = independent_sources(batch,active)

    index = cell.transpose(1,2)[:, None].expand(b,q,t,-1)
    nll = -logits.log_softmax(-1).gather(-1,index).transpose(2,3)
    offsets_at_truth = offsets.gather(-1,index).transpose(2,3)
    delta = frequency - frequency.round()
    position_loss = nll + abs(offsets_at_truth - delta[:, None])
    cost = (position_loss * anchors[:, None]).sum(-1) / anchors[:, None].sum(-1).clamp_min(1)
    return cost, position_loss, loc, trusted, anchors, active


def independent_sources(batch, active):
    """Use each component's measured peak and its own two flank witnesses."""
    f = batch["f_hz"].float()
    peak = batch["mixture_peak_hz"].float()
    witness = batch["audited_ref"].clone()
    if f.shape[1]>1:
        witness[:,1] |= (batch["audited_off"] | batch["audited_ref"])[:,0]
    attributed = batch["attribution_valid"]
    if "native_overlap" in batch:
        # Recheck the original identity requirement after removing native-conflicted flank anchors.
        certified = ((attributed & batch["before"][:, None]).sum(-1) >= 2) & (
            (attributed & batch["after"][:, None]).sum(-1) >= 2)
        affected = batch["native_overlap"].any(-1)
        attributed = attributed & (~affected | certified)[..., None]
    known = attributed | witness
    own = active & (batch["shape_valid"] | known) & (abs(peak-f)<=.75)
    competing_center = (abs(peak[:,:,None]-f[:,None])<=.75) & active[:,None]
    same_peak = (abs(peak[:,:,None]-peak[:,None])<=.0625) & own[:,None]
    distinct = own & (competing_center.sum(2)==1) & (same_peak.sum(2)==1)
    pre = distinct & batch["before"][:,None]
    post = distinct & batch["after"][:,None]
    bracket = (pre.sum(-1)>=2) & (post.sum(-1)>=2)
    reliable = distinct & (known | bracket[...,None])
    pre = reliable & batch["before"][:,None]
    anchors = torch.where((pre.sum(-1)>=2)[...,None],pre,reliable)
    common = reliable & batch["common_anchors"]
    anchors = torch.where((common.sum(-1)>=2)[...,None],common,anchors)
    return reliable, anchors


@torch.no_grad()
def report_labels(output,batch,reliable,active,assignment):
    """Give a report one owner, and ignore unlabelled real or ambiguous bands."""
    j,k,s = assignment
    hz,_,_ = readout(output)
    f = batch["f_hz"].float()
    near = abs(hz[:,:,None]-f[:,None])<=.75
    sources = near & reliable[:,None]
    exclusive = (sources.sum(2)==1) & ((near & active[:,None]).sum(2)==1)
    positive = torch.zeros_like(hz,dtype=torch.bool)
    positive[j,k] = sources[j,k,s] & exclusive[j,k]
    represented = torch.zeros_like(reliable)
    represented[j,s] = positive[j,k]
    unresolved = active & ~reliable
    lo,hi = batch["position_interval_hz"].float().unbind(-1)
    unclear = ((hz[:,:,None]>=lo[:,None]) & (hz[:,:,None]<=hi[:,None]) & unresolved[:,None]).any(2)
    physical = (near & active[:,None]).any(2)
    audited_off = (near & batch["audited_off"][:,None]).any(2) & ~physical
    duplicate = (sources & represented[:,None]).any(2) & exclusive
    wrong = torch.zeros_like(positive)
    wrong[j,k] = reliable[j,s] & ~near[j,k,s] & exclusive[j,k]
    background = ~batch["native_background_unknown"][:,None,None] & ~physical
    # Testable labels are mutually exclusive for denominator reporting.
    available = ~positive & ~unclear & (sources.sum(2)<=1)
    negatives = []
    for reason in (audited_off,duplicate,wrong,background):
        negatives.append(available & reason)
        available &= ~reason
    return positive,negatives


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


def matched_sources(output, batch, expanded=False):
    source_report = "report" in output
    cost,position_loss,loc,trusted,anchors,active = center_targets(output,batch,source_report)
    if expanded:
        log_loc = output["state"].log_softmax(-1)[..., LOCATABLE]
        log_e = F.logsigmoid(output["instance"])
        cost = cost - log_e[..., None] - (
            log_loc[:, :, None] * anchors[:, None]).sum(-1) / anchors[:, None].sum(-1).clamp_min(1)
    return assign(cost,anchors.sum(-1)>=2).T, position_loss, loc, trusted, anchors, active


def report_bce_by_view(logits, positive, negative):
    error = F.binary_cross_entropy_with_logits(logits,positive.float(),reduction="none")
    return tuple((error*mask).flatten(1).sum(1).div(mask.flatten(1).sum(1).clamp_min(1))
                 for mask in (positive,negative))


def source_states(batch, active, trusted, loc, *, source_report, expanded):
    left, right = trusted.cumsum(-1)>0, trusted.flip(-1).cumsum(-1).flip(-1)>0
    frequency = batch["f_hz"].float()
    if source_report:
        # Only an independently located neighbor can resolve a shared interval.
        lo, hi = batch["position_interval_hz"].unbind(-1)
        in_lane = (frequency[:, None] >= lo[:, :, None]) & (frequency[:, None] <= hi[:, :, None])
        unresolved = active & ~trusted & left & right & (in_lane & trusted[:, None]).any(2)
    else:
        peaks = batch["mixture_peak_hz"]
        distance = abs(peaks[:, :, None] - frequency[:, None, :])
        own_peak = (abs(peaks-frequency)<=.75) & (((distance<=.75) & active[:, None]).sum(2) == 1)
        unresolved = (active & ~batch["position_valid"] & left & right & own_peak
                      & ~batch["native_background_unknown"][:, None, None])
    closed = ~active & batch["audited_off"] & batch["present"][..., None]
    states = torch.full_like(active, -100, dtype=torch.long)
    states[trusted if expanded else loc] = LOCATABLE
    states[unresolved] = UNRESOLVED
    states[closed] = OFF
    if "native_overlap" in batch:
        states[batch["native_overlap"]] = -100
    return states


def objective(output, batch, expanded=False):
    source_report = "report" in output
    assignment,position_loss,loc,trusted,anchors,active = matched_sources(output,batch,expanded)
    j,k,s = assignment
    b = batch["present"].shape[0]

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

    reliable = trusted if expanded else loc
    states = source_states(batch, active, trusted, loc, source_report=source_report, expanded=expanded)
    y = states[j,s]
    state_error = F.cross_entropy(output["state"][j,k].transpose(1,2), y, ignore_index=-100, reduction="none")
    ls = source_frame_mean(state_error, y!=-100, j, b, expanded)
    lc = source_frame_mean(position_loss[j,k,s], reliable[j,s], j, b, expanded)
    parts = (li, ls, lc)
    if source_report:
        report_pos,reasons = report_labels(output,batch,trusted,active,(j,k,s))
        local = torch.stack(reasons).any(0)
        # Equal-mother weighting and balanced classes, even with 31 spare slots.
        lr = sum(x.mean() for x in report_bce_by_view(output["report"],report_pos,local))
        parts += (lr,)
    elif expanded:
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
        if source_report:
            for target in (report_pos,*reasons):
                mask = target & scenes[:,None,None]
                metrics += (mask.sum(), mask.any(1).sum(), mask.flatten(1).any(1).sum())
        counters.append(torch.stack(metrics))
    return sum(parts), parts, torch.stack(counters)
