"""Matched single-band pixel and four-track readouts with anchor-based supervision."""
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F

from src.model.weak_line_single_band import BAND_START_HZ, SingleBandRecovery
from src.model.weak_line_recovery import masked_average


ARMS = ("pixel", "f", "f+h", "f+q")
SLOTS = 4


class SingleBandTracks(SingleBandRecovery):
    def __init__(self, backbone, arm):
        super().__init__(backbone)
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.readout = None if arm == "pixel" else nn.Conv2d(backbone.decoder.out_channels, 3*SLOTS, 1)

    def forward(self, mixture):
        if self.arm == "pixel":
            return super().forward(mixture)
        if mixture.shape[1:] != (1, 256, 256):
            raise ValueError("expected one single-band amplitude spectrogram")
        features = self.backbone(mixture, return_decoder_features=True)["decoder_features"]
        location, active, shape = self.readout(features).float().chunk(3, dim=1)
        distribution = location.softmax(-1)
        grid = torch.arange(256, device=features.device) + BAND_START_HZ
        return dict(f_hz=(distribution * grid).sum(-1), activity_logits=(distribution * active).sum(-1),
                    shape_logits=shape)


def training_item(sample, p):
    """Keep physical rows, pad only inside the batch, retain explicit empty scenes."""
    fields = ("mixture", "target", "valid", "activity", "f_hz", "position_valid", "shape_valid",
              "band_start_hz", "h", "q", "native_background_unknown")
    item = {k: np.asarray(sample[k]) for k in fields}
    source_count = len(item["activity"])
    if not 0 <= source_count <= SLOTS:
        raise ValueError("source count exceeds the protocol capacity")
    anchor = np.zeros_like(item["activity"])
    before = sample["centers_s"] < p["onset_s"] - p["fall_s"]
    for i, valid in enumerate(sample["attribution_valid"]):
        ids = np.flatnonzero(before & valid)[-2:]
        if len(ids) == 2:
            anchor[i, ids] = True
    item["anchor"] = anchor
    for k in ("activity", "f_hz", "position_valid", "shape_valid", "band_start_hz", "h", "q", "anchor"):
        a = item[k]
        item[k] = np.pad(a, [(0, SLOTS - source_count)] + [(0, 0)] * (a.ndim - 1))
    item["present"] = np.arange(SLOTS) < source_count
    return {k: torch.as_tensor(v) for k, v in item.items()}


def isolated_activity_average(loss, mask, positive, use_balance):
    """Equalize the two activity classes per eligible mother before batch reduction."""
    dims = (1, 2)
    positive = mask & positive
    negative = mask & ~positive
    pos_count = positive.sum(dims)
    neg_count = negative.sum(dims)
    count = pos_count + neg_count
    pos_sum = (loss * positive).sum(dims)
    neg_sum = (loss * negative).sum(dims)
    balanced = count * .5 * (pos_sum / pos_count.clamp_min(1) + neg_sum / neg_count.clamp_min(1))
    selected = use_balance & (pos_count > 0) & (neg_count > 0)
    return torch.where(selected, balanced, pos_sum + neg_sum).sum() / count.sum().clamp_min(1)


def single_band_loss(out, batch, arm, *, balance_isolated=False):
    if arm == "pixel":
        logits = out["pixel_logits"][:, 0].float()
        target, valid = batch["target"], batch["valid"]
        return (masked_average(F.softplus(-logits), valid * target)
                + masked_average(F.softplus(logits), valid * (1-target))) / 2

    freq = batch["f_hz"].float()
    anchor = batch["anchor"]
    anchored = anchor.any(-1)
    costs = ((out["f_hz"].detach()[:, :, None] - freq[:, None]).abs() * anchor[:, None]).sum(-1)
    permutations = []
    for cost, mask in zip(costs.cpu().numpy(), anchored.cpu().numpy()):
        sources = np.flatnonzero(mask)
        slots, ids = linear_sum_assignment(cost[:, sources])
        order = np.empty(SLOTS, dtype=int)
        order[sources[ids]] = slots
        order[~mask] = np.setdiff1d(np.arange(SLOTS), slots)
        permutations.append(order)
    order = torch.as_tensor(np.stack(permutations), device=freq.device)
    rows = torch.arange(len(order), device=freq.device)[:, None]
    # Unmatched slots are certain negatives only if every real source was accounted for.
    all_assigned = (anchored == batch["present"]).all(-1) & ~batch["native_background_unknown"]
    active_mask = (anchored | all_assigned[:, None]).unsqueeze(-1).expand_as(batch["activity"])
    active = F.binary_cross_entropy_with_logits(out["activity_logits"][rows, order],
                                                batch["activity"].float(), reduction="none")
    center = F.smooth_l1_loss(out["f_hz"][rows, order], freq, reduction="none")
    if balance_isolated:
        isolated = all_assigned & (batch["present"].sum(-1) == 1)
        activity_loss = isolated_activity_average(active, active_mask, batch["activity"], isolated)
    else:
        activity_loss = masked_average(active, active_mask)
    loss = activity_loss + masked_average(center, anchored[..., None] & batch["position_valid"])
    shape = out["shape_logits"][rows, order]
    if arm == "f":
        return loss + shape.sum() * 0.
    bins = batch["band_start_hz"].long()[..., None] + torch.arange(17, device=freq.device) - BAND_START_HZ
    valid = anchored[..., None] & batch["activity"] & batch["shape_valid"] & ((bins >= 0) & (bins < 256)).all(-1)
    estimate = shape.gather(-1, bins.clamp(0, 255)).softmax(-1)
    return loss + masked_average(.5 * (estimate - batch[arm[-1]]).abs().sum(-1), valid)
