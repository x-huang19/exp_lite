"""Candidate-only supervision for one detectable center per injected source."""

import torch

from src.model.dense_hann_location_quality import MATCH_HZ
from src.model.weak_line_single_band import BAND_START_HZ


def center_targets(hz, probability, batch, threshold):
    """Return binary center targets, the loss mask, and detached audit counters."""
    frequency = batch["f_hz"].float()
    active = batch["activity"]
    localizable = active & batch["position_valid"]
    grid = torch.arange(hz.shape[-1], device=hz.device) + BAND_START_HZ
    owner = frequency.round()[..., None] == grid
    occupancy = (active[..., None] & owner).sum(dim=1)
    gate = probability > threshold

    left, right = batch["position_interval_hz"].unbind(-1)
    unresolved = (active & ~localizable)[..., None]
    touches_unknown = (unresolved & (left[..., None] <= grid + .5)
                       & (grid - .5 <= right[..., None])).any(dim=1)
    support = localizable[..., None] & (abs(frequency[..., None] - hz[:, None]) <= MATCH_HZ)
    unique_support = support.sum(1) == 1
    positive_source = owner & support & unique_support[:, None] & (occupancy == 1)[:, None]
    positive_source &= (gate & ~touches_unknown & batch["valid"])[:, None]
    positive = positive_source.any(dim=1)
    represented = positive_source.any(dim=-1)

    duplicate = unique_support & (support & represented[..., None]).any(dim=1)
    # A cell can contain only frequencies within half a bin of its native center.
    nearby = abs(frequency[..., None] - grid) <= MATCH_HZ + .5
    possible_source = (active[..., None] & (nearby | support)).any(dim=1)
    missing_source = (localizable[..., None] & ~represented[..., None] & (nearby | support)).any(dim=1)
    known_empty = ~possible_source
    negative = (gate & batch["valid"] & ~touches_unknown & ~missing_source
                & (occupancy == 0) & (duplicate | known_empty))
    negative &= ~batch["native_background_unknown"][:, None, None]
    valid = positive | negative

    unique_owner = (owner & (occupancy == 1)[:, None]).any(dim=-1)
    has_gated_owner = (owner & gate[:, None]).any(dim=-1)
    return positive.float(), valid, {
        "ignored": (gate & ~valid).sum(),
        "missing_center": (localizable & unique_owner & ~has_gated_owner).sum(),
        "gated_owner_unassigned": (localizable & unique_owner & has_gated_owner & ~represented).sum(),
        "duplicate_negative": (negative & duplicate).sum(),
        "background_negative": (negative & known_empty).sum(),
    }
