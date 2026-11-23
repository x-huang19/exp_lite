"""Frequency-cell centers and Hann supervision on the native single-band grid."""

import torch
from torch import nn
from torch.nn import functional as F

from src.data.preprocess.attribution_grid import FREQUENCY_BINS, TIME_FRAMES
from src.model.weak_line_recovery import masked_average
from src.model.weak_line_single_band import BAND_START_HZ, BAND_STOP_HZ, SingleBandRecovery


DENSE_HANN = "dense+h"
HANN_BINS = 17


class DenseHannReadout(SingleBandRecovery):
    arm = DENSE_HANN

    def __init__(self, backbone):
        super().__init__(backbone)
        self.readout = nn.Conv2d(backbone.decoder.out_channels, 2 + HANN_BINS, 1)

    def forward(self, mixture, *, return_features=False):
        if mixture.shape[1:] != (1, TIME_FRAMES, FREQUENCY_BINS):
            raise ValueError("expected one single-band amplitude spectrogram")
        features = self.backbone(mixture, return_decoder_features=True)["decoder_features"]
        output = self.readout(features).float()
        result = dict(center_logits=output[:, 0], offset_logits=output[:, 1], shape_logits=output[:, 2:])
        if return_features:
            result["decoder_features"] = features
        return result


def dense_hann_candidates(out):
    """Return per-cell candidates [batch, frequency cell, time]."""
    grid = torch.arange(BAND_START_HZ, BAND_STOP_HZ, device=out["offset_logits"].device)
    hz = (grid + .5 * out["offset_logits"].tanh()).clamp(BAND_START_HZ, BAND_STOP_HZ - 1)
    return hz.transpose(1, 2), out["center_logits"].sigmoid().transpose(1, 2)


def paper_center_loss(score, batch, grid, source_bin):
    """Binary paper-grid centers, with known adjacent negatives averaged separately."""
    active = batch["activity"]
    position = batch["position_valid"]
    positive = ((active & position)[..., None] & source_bin).any(dim=1)
    left, right = batch["position_interval_hz"].unbind(-1)
    unresolved = ((active & ~position)[..., None] & (left[..., None] <= grid)
                  & (grid <= right[..., None])).any(dim=1)
    negative = (batch["valid"] & ~unresolved & ~positive
                & ~batch["native_background_unknown"][:, None, None])
    adjacent = torch.zeros_like(positive)
    adjacent[..., 1:] |= positive[..., :-1]
    adjacent[..., :-1] |= positive[..., 1:]
    near = negative & adjacent
    other = negative & ~adjacent
    error = F.softplus(score)
    groups = near.any().float() + other.any().float()
    negative_loss = (masked_average(error, near) + masked_average(error, other)) / groups.clamp_min(1)
    return .5 * (masked_average(F.softplus(-score), positive) + negative_loss)


def dense_hann_loss(out, batch, *, paper_centers=False):
    score = out["center_logits"]
    freq = batch["f_hz"].float()
    grid = torch.arange(BAND_START_HZ, BAND_STOP_HZ, device=score.device)
    owner = (freq.round().long() - BAND_START_HZ).clamp(0, FREQUENCY_BINS - 1)
    source_bin = freq.round()[..., None] == grid
    active = batch["activity"]
    occupancy = (active[..., None] & source_bin).sum(dim=1)
    r = torch.arange(score.shape[0], device=score.device)[:, None, None]
    t = torch.arange(score.shape[1], device=score.device)[None, None, :]
    unique = occupancy[r, t, owner] == 1
    localizable = active & batch["position_valid"] & unique
    pos = (localizable[..., None] & source_bin).any(dim=1)

    # Ignore a cell if its representable interval touches an unresolved region.
    left, right = batch["position_interval_hz"].unbind(dim=-1)
    unresolved = (active & ~batch["position_valid"])[..., None]
    unknown = (unresolved & (left[..., None] <= grid + .5)
               & (right[..., None] >= grid - .5)).any(dim=1)
    negative = (~batch["native_background_unknown"][:, None, None]
                & ~unknown & (occupancy == 0))
    if paper_centers:
        classification = paper_center_loss(score, batch, grid, source_bin)
    else:
        classification = .5 * (masked_average(F.softplus(-score), pos)
                                + masked_average(F.softplus(score), negative))
    delta = .5 * out["offset_logits"][r, t, owner].tanh()
    position = masked_average(F.smooth_l1_loss(delta, freq - freq.round(), reduction="none"), localizable)

    # H is source-specific and stays attached to an occupied, unambiguous cell.
    # As in the four-slot arm, active sources with anchors can supervise H
    # even when the center is not position-valid in the mixture.
    shape = out["shape_logits"].permute(0, 2, 3, 1)[r, t, owner]
    shape_valid = (active & unique & batch["anchor"].any(-1)[..., None] & batch["shape_valid"]
                   & (batch["band_start_hz"] == freq.round() - HANN_BINS // 2))
    hann = masked_average(.5 * (shape.softmax(-1) - batch["h"]).abs().sum(-1), shape_valid)
    return classification + position + hann
