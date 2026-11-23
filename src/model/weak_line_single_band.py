"""Native-grid dense readout for the single-band recovery experiment."""

import numpy as np
from scipy.signal import find_peaks
import torch
from torch import nn

from src.data.preprocess.attribution_grid import FREQUENCY_BINS, TILE_ORIGINS_HZ, TIME_FRAMES


BAND_START_HZ = TILE_ORIGINS_HZ[0]
BAND_STOP_HZ = BAND_START_HZ + FREQUENCY_BINS
GRID_HZ = np.arange(BAND_START_HZ, BAND_STOP_HZ)


class SingleBandRecovery(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, mixture):
        if mixture.ndim != 4 or mixture.shape[1:] != (1, TIME_FRAMES, FREQUENCY_BINS):
            raise ValueError("expected one [256 time, 256 frequency] magnitude image per view")
        return {"pixel_logits": self.backbone(mixture)["seg"]}


def dense_targets(frequency, activity, position_valid, intervals, background_unknown):
    """Linear sub-bin center labels and a mask for trustworthy supervision."""
    grid = GRID_HZ[None, None, :]
    weights = np.maximum(1. - abs(grid - frequency[..., None]), 0.)
    positive = np.where(position_valid[..., None], weights, 0.).max(axis=0, initial=0.)
    left, right = intervals[..., 0, None], intervals[..., 1, None]
    unresolved = (activity & ~position_valid)[..., None]
    ignore = (unresolved & (left <= grid) & (grid <= right)).any(axis=0)
    valid = ((not background_unknown) & ~ignore) | (positive > 0)
    return positive.astype(np.float32), valid


@torch.no_grad()
def decode_dense(logits, threshold, link_candidates):
    """Link distinct local peaks. One peak can belong to only one path."""
    if (logits.shape != (TIME_FRAMES, FREQUENCY_BINS)
            or not bool(torch.isfinite(logits).all()) or not 0 <= threshold <= 1):
        raise ValueError("expected finite [256,256] logits and a probability threshold")
    frames = []
    for row in logits.detach().float().sigmoid().cpu().numpy():
        # Preserve two peaks in one above-threshold island when a valley
        # separates them. A flat peak produces one candidate.
        peaks, details = find_peaks(np.r_[-1., row, -1.], prominence=.10, plateau_size=1)
        candidates = []
        for peak, left, right in zip(peaks - 1, details["left_edges"] - 1, details["right_edges"] - 1):
            if row[peak] <= threshold or right - left + 1 == FREQUENCY_BINS:
                continue
            offset = (left + right) / 2 - peak
            if left == right and 0 < peak < FREQUENCY_BINS - 1:
                a, b, c = (float(x) for x in row[peak-1:peak+2])
                offset = .5 * (a - c) / (a - 2*b + c)
            candidates.append(float(GRID_HZ[peak] + offset))
        frames.append(candidates)
    return link_candidates(frames)
