"""Shared native-grid backbone and four supervision arms for the recovery study."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.data.preprocess.attribution_grid import OVERLAP_OWNERSHIP_HZ, TILE_ORIGINS_HZ
from src.metrics.paired_scene_evaluator import _runs


ARMS = ("pixel", "f", "f+h", "f+q")
LOW_HZ = TILE_ORIGINS_HZ[0]
HIGH_HZ = TILE_ORIGINS_HZ[1] + 255
N_BINS = HIGH_HZ - LOW_HZ + 1
SAMPLE_FIELDS = ("mixture", "centers_s", "f_hz", "position_valid", "activity", "attribution_valid",
                 "shape_valid", "band_start_hz", "h", "q", "position_interval_hz", "native_background_unknown")


def stitch(tiles):
    return torch.cat((tiles[:, 0, ..., :OVERLAP_OWNERSHIP_HZ - TILE_ORIGINS_HZ[0]],
                      tiles[:, 1, ..., OVERLAP_OWNERSHIP_HZ - TILE_ORIGINS_HZ[1]:]), dim=-1)


class RecoveryModel(nn.Module):
    """The predictor receives only the pair of fixed 256x256 mixture tiles."""

    def __init__(self, backbone, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown recovery arm {arm}")
        self.backbone = backbone
        self.arm = arm
        self.track_head = nn.Conv2d(backbone.decoder.out_channels, 6, 1) if arm != "pixel" else None

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (2, 256, 256):
            raise ValueError("recovery expects two fixed [256,256] mixture tiles")
        need_features = self.track_head is not None
        outputs = self.backbone(x.flatten(0, 1).unsqueeze(1), return_decoder_features=need_features)
        if not need_features:
            return {"pixel_logits": stitch(outputs["seg"].unflatten(0, (len(x), 2))).squeeze(1)}
        raw = self.track_head(outputs["decoder_features"])
        location, active, shape = stitch(raw.unflatten(0, (len(x), 2))).float().chunk(3, dim=1)
        distribution = location.softmax(-1)
        hz = torch.arange(LOW_HZ, HIGH_HZ + 1, device=x.device)
        return dict(f_hz=(distribution * hz).sum(-1), activity_logits=(distribution * active).sum(-1),
                    shape_logits=shape)


def read_sample(path, condition, shift, p):
    """Read a single immutable v3 scene view. Unused second slots stay inactive."""
    prefix = f"{condition}_{shift}_"
    with np.load(path, allow_pickle=False) as archive:
        if tuple(archive[prefix+"frequency_origin_hz"]) != TILE_ORIGINS_HZ:
            raise ValueError(f"recovery requires fixed input tiles: {path}")
        arrays = {key: archive[prefix+key] for key in SAMPLE_FIELDS}
    return prepare_sample(arrays, p)


def prepare_sample(arrays, p):
    arrays = {key: arrays[key] for key in SAMPLE_FIELDS}
    lines = len(arrays["f_hz"])
    if lines not in (1, 2):
        raise ValueError(f"expected one or two controlled sources: {path}")
    for key in ("f_hz", "position_valid", "activity", "attribution_valid",
                "shape_valid", "band_start_hz", "h", "q", "position_interval_hz"):
        a = arrays[key]
        arrays[key] = np.pad(a, [(0, 2-lines)] + [(0, 0)]*(a.ndim-1))
    start_s = p["onset_s"] - p["fall_s"]
    arrays["pre_event"] = arrays["centers_s"] < start_s
    # Match using only the last two clean frames per source before the event.
    anchor_valid = arrays["attribution_valid"] & arrays["pre_event"]
    for mask in anchor_valid:
        indices = np.flatnonzero(mask)
        mask[:] = False
        if len(indices) >= 2:
            mask[indices[-2:]] = True
    arrays["anchor_valid"] = anchor_valid
    return {key: torch.as_tensor(a) for key, a in arrays.items()}


def pixel_targets(batch):
    center = batch["f_hz"].float().unsqueeze(-1)
    hz = torch.arange(LOW_HZ, HIGH_HZ + 1, device=center.device)
    weights = (1 - abs(hz-center)).clamp(min=0.) * batch["position_valid"].unsqueeze(-1)
    target = weights.amax(1)
    lo, hi = batch["position_interval_hz"].unsqueeze(-1).unbind(-2)
    uncertain = batch["activity"] & ~batch["position_valid"]
    ignore = ((lo <= hz) & (hi >= hz) & uncertain.unsqueeze(-1)).any(1)
    known_noise = ~batch["native_background_unknown"].reshape(-1, 1, 1)
    return target, (known_noise & ~ignore) | (target > 0)


def masked_average(values, mask):
    return (values * mask).sum() / mask.sum().clamp(min=1)


def recovery_loss(out, batch, arm):
    if arm == "pixel":
        target, valid = pixel_targets(batch)
        logits = out["pixel_logits"].float()
        positive = masked_average(F.softplus(-logits), valid*target)
        negative = masked_average(F.softplus(logits), valid*(1-target))
        return (positive+negative)/2
    truth = batch["f_hz"].float()
    anchor = batch["anchor_valid"]
    costs = (abs(out["f_hz"].detach()[:, :, None, :] - truth[:, None, :, :]) * anchor[:, None]).sum(-1)
    swap = (costs[:, 0, 1]+costs[:, 1, 0]) < (costs[:, 0, 0]+costs[:, 1, 1])
    order = torch.stack((swap.long(), (~swap).long()), dim=1)
    rows = torch.arange(len(order), device=order.device)[:, None]
    qualified = anchor.flatten(1).any(1).reshape(-1, 1, 1)
    active = batch["activity"]
    # A real background can contain additional unlabelled sources.
    active_valid = qualified & (active | ~batch["native_background_unknown"].reshape(-1, 1, 1))
    active_loss = F.binary_cross_entropy_with_logits(out["activity_logits"][rows, order],
                                                      active.float(), reduction="none")
    center_loss = F.smooth_l1_loss(out["f_hz"][rows, order], truth, reduction="none")
    result = masked_average(active_loss, active_valid)
    result = result + masked_average(center_loss, qualified & batch["position_valid"])
    aligned_shape = out["shape_logits"][rows, order]
    if arm == "f":
        return result + aligned_shape.sum()*0.
    band = batch["band_start_hz"].unsqueeze(-1) + torch.arange(17, device=order.device) - LOW_HZ
    common = qualified & active & batch["shape_valid"] & ((band >= 0) & (band < N_BINS)).all(-1)
    shape = aligned_shape.gather(-1, band.clamp(0, N_BINS-1)).softmax(-1)
    distance = abs(shape - batch[arm[-1]]).sum(-1) * .5
    return result + masked_average(distance, common)


def decode_tracks(out, threshold, link_candidates):
    """Output persistent rows on the shared absolute frequency axis."""
    if "pixel_logits" not in out:
        center = out["f_hz"][0].detach()
        keep = out["activity_logits"][0].detach().sigmoid() > threshold
        return torch.where(keep, center, torch.nan).cpu().numpy()
    frames = []
    for row in out["pixel_logits"][0].detach().sigmoid().cpu():
        candidates = []
        for run in _runs(row, threshold):
            lo, hi = int(run["lo"]), int(run["hi"])+1
            scores = row[lo:hi]
            center = (scores*torch.arange(lo, hi)).sum()/scores.sum()
            candidates.append(float(center)+LOW_HZ)
        frames.append(candidates)
    return link_candidates(frames)
