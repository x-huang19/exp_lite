"""Associate observed short tracks. All emissions retain their detector cell and frequency."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn


@dataclass
class Segments:
    # Each row is a tracklet; -1 denotes missing. Values are original frequency cells.
    cells: np.ndarray
    hz: np.ndarray

    def bounds(self):
        visible = self.cells >= 0
        return visible.argmax(1), visible.shape[1] - 1 - visible[:, ::-1].argmax(1)


class ObservedTracklets(nn.Module):
    """One query per observed segment, with a private new-ID option per successor."""

    def __init__(self, decoder_channels, shape_bins, width=32):
        super().__init__()
        self.token = nn.Sequential(nn.Linear(decoder_channels + shape_bins + 2, width), nn.GELU())
        self.start_query = nn.Linear(2 * width, width)
        self.end_key = nn.Linear(2 * width, width)
        self.relative = nn.Sequential(nn.Linear(2, width), nn.GELU(), nn.Linear(width, 1))
        self.new_id = nn.Linear(width, 1)

    def forward(self, segments, features, shape_logits, probability):
        """Score [successor, predecessor or new] for a clip, without any source labels."""
        device = features.device
        starts, ends = segments.bounds()
        row, time = np.nonzero(segments.cells >= 0)
        cell = segments.cells[row, time]
        row, time, cell = [torch.as_tensor(a, device=device) for a in (row, time, cell)]
        count, length = segments.cells.shape
        hz = torch.as_tensor(segments.hz, device=device, dtype=features.dtype)
        local = features[:, time, cell].T
        shape = shape_logits[:, time, cell].T.softmax(-1)
        tokens = self.token(torch.cat((local, shape, probability[time, cell, None],
                                       hz[row, time, None] / probability.shape[1]), dim=-1))
        pooled = tokens.new_zeros(count, tokens.shape[-1]).index_add(0, row, tokens)
        sizes = torch.bincount(row, minlength=count)
        pooled = pooled / sizes.clamp_min(1)[:, None]
        offsets = sizes.cumsum(0)
        query = self.start_query(torch.cat((pooled, tokens[offsets - sizes]), dim=-1))
        key = self.end_key(torch.cat((pooled, tokens[offsets - 1]), dim=-1))
        starts, ends = [torch.as_tensor(a, device=device) for a in (starts, ends)]
        dt = starts[:, None] - ends
        index = torch.arange(count, device=device)
        df = hz[index, starts][:, None] - hz[index, ends]
        relative = torch.stack((dt / length, df / probability.shape[1]), dim=-1)
        pairs = query @ key.T / query.shape[-1] ** .5 + self.relative(relative).squeeze(-1)
        return torch.cat((pairs.masked_fill(dt <= 0, -torch.inf), self.new_id(query)), dim=1)


def association_targets(segments, sample, tolerance):
    """Use only uniquely attributable observations. Mixed segments have no ID teacher."""
    f = sample["f_hz"]
    active = sample["activity"]
    valid = active & sample["position_valid"] & sample["attribution_valid"]
    ids = np.asarray(sample["physical_id"])
    if ids.shape != (len(f),) or len(set(ids.tolist())) != len(ids) or (ids < 0).any():
        raise ValueError("expected unique, nonnegative physical source IDs")
    lower, upper = np.moveaxis(sample["position_interval_hz"], -1, 0)
    owners = np.full(len(segments.cells), -1, dtype=int)
    starts, ends = segments.bounds()
    for i, row in enumerate(segments.cells):
        frames = np.flatnonzero(row >= 0)
        observed = segments.hz[i, frames]
        nearby = active[:, frames] & (abs(f[:, frames] - observed) <= tolerance)
        ambiguous = ((active & ~sample["position_valid"])[:, frames]
                     & (lower[:, frames] <= observed) & (observed <= upper[:, frames])).any(0)
        votes = nearby & valid[:, frames] & (nearby.sum(0) == 1) & ~ambiguous
        sources = np.flatnonzero(votes.any(1))
        if len(sources) == 1:
            owners[i] = ids[sources[0]]

    targets = np.zeros((len(owners), len(owners) + 1), dtype=bool)
    for source, source_id in enumerate(ids):
        for i in np.flatnonzero(owners == source_id):
            earlier = (owners == source_id) & (ends < starts[i])
            if earlier.any():
                # If multiple earlier fragments represent the source, use the most recent end.
                targets[i, :-1] = earlier & (ends == ends[earlier].max())
            elif not active[source, :starts[i]].any():
                targets[i, -1] = True
    return owners, targets


def association_loss(logits, owners, targets):
    """Marginalize equivalent predecessors, then average over supervised physical sources."""
    valid = targets.any(1)
    if not valid.any():
        return logits[:, -1].sum() * 0
    good = torch.as_tensor(targets[valid], device=logits.device)
    alternatives = torch.as_tensor(np.r_[owners >= 0, True], device=logits.device)
    rows = logits[torch.as_tensor(valid, device=logits.device)].float()
    rows = rows.masked_fill(~alternatives, -torch.inf).log_softmax(-1)
    losses = -rows.masked_fill(~good, -torch.inf).logsumexp(1)
    _, index = np.unique(owners[valid], return_inverse=True)
    index = torch.as_tensor(index, device=logits.device)
    sums = losses.new_zeros(int(index.max()) + 1).index_add(0, index, losses)
    return (sums / index.bincount()).mean()


def assign_ids(segments, logits):
    """Solve a disjoint path cover. Every segment survives, including singleton births."""
    count = len(segments.cells)
    if tuple(logits.shape) != (count, count + 1):
        raise ValueError("different logit and segment counts")
    scores = logits.detach().float().cpu().numpy()
    # Compare linking against each successor's own birth score; allow equality to stay new.
    gain = scores[:, :-1] - scores[:, -1:]
    starts, ends = segments.bounds()
    legal = (ends < starts[:, None]) & (gain > 0)
    costs = np.column_stack((np.where(legal, -gain, np.inf), np.zeros((count, count))))
    children, parents = linear_sum_assignment(costs)
    previous = dict(zip(children[parents < count], parents[parents < count]))
    ids = np.empty(count, dtype=np.int64)
    n_ids = 0
    for i in np.argsort(starts, kind="stable"):
        if i in previous:
            ids[i] = ids[previous[i]]
        else:
            ids[i] = n_ids
            n_ids += 1
    cells = np.full((n_ids, segments.cells.shape[1]), -1, dtype=np.int64)
    hz = np.full(cells.shape, np.nan, dtype=segments.hz.dtype)
    row, time = np.nonzero(segments.cells >= 0)
    cells[ids[row], time] = segments.cells[row, time]
    hz[ids[row], time] = segments.hz[row, time]
    return Segments(cells, hz)
