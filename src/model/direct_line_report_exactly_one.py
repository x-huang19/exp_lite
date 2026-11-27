"""Along-track mixture evidence and source-count supervision for frozen slots."""

import torch
from torch import nn
from torch.nn import functional as F

from src.model.direct_line_query import BAND_ORIGIN
from src.model.direct_line_report_context import SameFrameReportResidual
from src.model.single_band_dense_hann import HANN_BINS

COUNT_SOURCES = 9


def sample_profile(spectrum, hz):
    """Sample [B,Q,T,17*2] at each frame's own continuous center."""
    assert spectrum.shape[1] == 2
    offsets = torch.arange(HANN_BINS, device=hz.device) - HANN_BINS // 2
    grid = (hz.transpose(1, 2)[..., None] - BAND_ORIGIN + offsets).clamp(0, spectrum.shape[-1] - 1)
    lo = grid.long()
    hi = (lo + 1).clamp_max(spectrum.shape[-1] - 1)
    values = spectrum.permute(0, 2, 3, 1)
    left = values.gather(2, lo.flatten(2)[..., None].expand(-1, -1, -1, 2))
    right = values.gather(2, hi.flatten(2)[..., None].expand_as(left))
    local = torch.lerp(left, right, (grid - lo).flatten(2)[..., None])
    return local.reshape(*grid.shape[:3], HANN_BINS * 2).transpose(1, 2)


def temporal_profile(value):
    """Concatenate the preceding, current and following sampled frames."""
    before = torch.cat((value[:, :, :1], value[:, :, :-1]), dim=2)
    after = torch.cat((value[:, :, 1:], value[:, :, -1:]), dim=2)
    return torch.cat((before, value, after), dim=-1)


class SpectralReportResidual(SameFrameReportResidual):
    def __init__(self, channels, weights):
        super().__init__(channels, same_frame=True)
        self.load_state_dict(weights)
        self.spectral = nn.Linear(3 * HANN_BINS * 2, 32, bias=False)
        nn.init.zeros_(self.spectral.weight)

    def forward(self, features, hz, local, profile):
        center = 2 * (hz - BAND_ORIGIN) / 255 - 1
        embedded = self.embed(torch.cat((features, center[..., None], local), dim=-1))
        with torch.autocast(profile.device.type, enabled=False):
            extra = self.spectral(profile.float())
        return self.read_embedded(embedded + extra.to(embedded.dtype))


def source_owners(hz, batch, reliable, active, wrong):
    """Return a physical source index per slot-frame, or -1 for excluded slots."""
    near = (hz[:, :, None] - batch["f_hz"].float()[:, None]).abs() <= .75
    candidates = near & reliable[:, None]
    lo, hi = batch["position_interval_hz"].float().unbind(-1)
    unresolved = active & ~reliable
    unclear = ((hz[:, :, None] >= lo[:, None]) & (hz[:, :, None] <= hi[:, None])
               & unresolved[:, None]).any(2)
    unique = (near & active[:, None]).sum(2) == 1
    eligible = candidates & unique[:, :, None] & ~(unclear | wrong)[:, :, None]
    return eligible.long().argmax(2).masked_fill(~eligible.any(2), -1), candidates.any(1)


def group_terms(logits, owners, positive, source_count=COUNT_SOURCES):
    """Exactly-one NLL and support for each physical source and frame.

    Group zero accounts for excluded slots and is sliced out. A singleton
    already supervised by positive BCE has no additional loss.
    """
    idx = (owners.long() + 1).transpose(1, 2)
    z = logits.float().transpose(1, 2)
    zeros = z.new_zeros((*z.shape[:2], source_count + 1))
    with torch.no_grad():
        largest = zeros.scatter_reduce(2, idx, z, reduce="amax", include_self=False)
        count = zeros.scatter_add(2, idx, torch.ones_like(z))
        positives = zeros.scatter_add(2, idx, positive.transpose(1, 2).float())
    shifted = (z - largest.gather(2, idx)).exp()
    total = zeros.scatter_add(2, idx, shifted)
    loss = zeros.scatter_add(2, idx, F.softplus(z)) - largest - total.clamp_min(1).log()
    supported = (count > 0) & ((count > 1) | (positives == 0))
    return loss[..., 1:], supported[..., 1:]


def exactly_one_by_view(logits, owners, positive):
    terms, valid = group_terms(logits, owners, positive)
    per_frame = (terms * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    frames = valid.any(-1)
    return per_frame.sum(-1) / frames.sum(-1).clamp_min(1), frames.any(-1)
