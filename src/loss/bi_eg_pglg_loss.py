"""Three-term masked objective for BiEGPGLGNetLite."""

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mask4(mask: Optional[torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
    if mask is None:
        return torch.ones_like(reference)
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.ndim != 4:
        raise ValueError("mask must be [B,T,F] or [B,1,T,F]")
    if mask.shape[-2:] != reference.shape[-2:]:
        mask = mask[..., :reference.shape[-2], :reference.shape[-1]]
    if mask.shape != reference.shape:
        raise ValueError(f"mask shape {tuple(mask.shape)} != reference {tuple(reference.shape)}")
    return mask.to(device=reference.device, dtype=reference.dtype).clamp(0., 1.)


def masked_asymmetric_focal(logits, target, valid_mask=None, gamma_pos=0., gamma_neg=4., clip=0.05):
    target = target.to(device=logits.device, dtype=logits.dtype)
    valid = _mask4(valid_mask, logits)
    prob = torch.sigmoid(logits)
    xs_pos = prob
    xs_neg = 1.0 - prob
    if clip:
        xs_neg = (xs_neg + clip).clamp(max=1.)
    loss = target * torch.log(xs_pos.clamp_min(1e-8)) + (1. - target) * torch.log(xs_neg.clamp_min(1e-8))
    if gamma_pos or gamma_neg:
        pt = xs_pos * target + xs_neg * (1. - target)
        gamma = gamma_pos * target + gamma_neg * (1. - target)
        loss = loss * (1. - pt).pow(gamma)
    return -(loss * valid).sum() / valid.sum().clamp_min(1.)


def masked_bce(logits, target, valid_mask=None):
    target = target.to(device=logits.device, dtype=logits.dtype)
    valid = _mask4(valid_mask, logits)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * valid).sum() / valid.sum().clamp_min(1.)


def line_balanced_local(outputs, target, valid, metadata, radius_hz=1., location_weight=.1):
    """Replace local BCE positives, retain its negative mass; localize on seg only.

    Independent per-line supports use physical frequencies after the shared crop.
    Ambiguous/unattributed positives keep their original pixel contribution.
    Localization skips overlapping physical supports, including unknown neighbors.
    No metadata or target enters model.forward.
    """
    local, seg = outputs['local'].float(), outputs['seg'].float()
    if local.shape != target.shape or seg.shape != target.shape:
        raise ValueError('line-balanced supervision requires native full-resolution local/seg outputs')
    if metadata is None or len(metadata) != target.shape[0]:
        raise ValueError('line-balanced supervision requires one line_metadata record per sample')
    if not np.isfinite(radius_hz) or not np.isfinite(location_weight) or radius_hz <= 0 or location_weight < 0:
        raise ValueError('support radius must be positive and location weight nonnegative')
    y = target.detach().float().cpu().numpy()[:, 0]
    v = valid.detach().float().cpu().numpy()[:, 0]
    b, nt, nf = y.shape
    positive_weights = np.zeros_like(y)
    owned = np.zeros_like(y, dtype=bool)
    locations, frequency_rows, centers, location_weights = [], [], [], []
    positive_lines = location_lines = candidates = overlap_skips = 0
    for bi, item in enumerate(metadata):
        if item is None or 'line_tracks' not in item:
            raise ValueError('missing line_tracks; H0 must explicitly use []')
        tracks = item['line_tracks']
        origin = float(item.get('frequency_origin_hz', 0.))
        df = float(item.get('frequency_resolution_hz', 1.))
        if not np.isfinite(origin) or not np.isfinite(df) or df <= 0:
            raise ValueError('frequency resolution must be positive')
        grid = origin + np.arange(nf) * df
        if not tracks:
            if np.any(y[bi] * v[bi] > 0):
                raise ValueError('positive labels without line tracks')
            continue
        def sequence(track, key, default=None):
            value = track.get(key)
            if value is None:
                if default is None:
                    raise ValueError('missing track field '+key)
                return np.full(nt, default)
            value = np.asarray(value)
            if value.shape != (nt,):
                raise ValueError('track field must match cropped time dimension: '+key)
            return value
        freq = np.stack([sequence(tr, 'f_emit_hz') for tr in tracks]).astype(np.float64)
        active = np.stack([sequence(tr, 'active') for tr in tracks]).astype(bool)
        unknown = np.stack([sequence(tr, 'unknown', False) for tr in tracks]).astype(bool)
        boundary = np.stack([sequence(tr, 'boundary', False) for tr in tracks]).astype(bool)
        off = np.stack([sequence(tr, 'true_off', False) for tr in tracks]).astype(bool)
        if not np.isfinite(freq).all():
            raise ValueError('nonfinite track frequency')
        known = active & ~unknown & ~boundary & ~off
        potential = active | unknown | boundary
        supports = np.abs(grid[None, None, :] - freq[:, :, None]) <= radius_hz
        ownership = (supports & potential[:, :, None]).sum(axis=0)
        for i in range(len(tracks)):
            positive = supports[i] & known[i, :, None] & (ownership == 1) & (y[bi] > 0) & (v[bi] > 0)
            weights = y[bi] * v[bi] * positive
            if weights.sum() > 0:
                positive_weights[bi] += weights / weights.sum()
                owned[bi] |= positive
                positive_lines += 1
            # Occupied supports of every other active/uncertain line prevent a
            # positional constraint, even when that other line has no positive label.
            overlaps = np.zeros(nt, dtype=bool)
            for j in range(len(tracks)):
                if j != i:
                    overlaps |= potential[j] & (np.abs(freq[i]-freq[j]) <= 2*radius_hz)
            center_bin = np.floor((freq[i]-origin)/df).astype(np.int64)
            in_band = (center_bin >= 0) & (center_bin < nf)
            safe_bin = np.clip(center_bin, 0, nf-1)
            eligible = known[i] & in_band & (y[bi, np.arange(nt), safe_bin] > 0) & (v[bi, np.arange(nt), safe_bin] > 0)
            candidates += int(eligible.sum())
            overlap_skips += int((eligible & overlaps).sum())
            eligible &= ~overlaps
            eligible &= (freq[i]-radius_hz >= grid[0]) & (freq[i]+radius_hz <= grid[-1])
            eligible &= (supports[i].sum(axis=-1) >= 2)
            eligible &= np.all(~supports[i] | (v[bi] > 0), axis=-1)
            times = np.flatnonzero(eligible)
            if len(times):
                location_lines += 1
                for t in times:
                    bins = np.flatnonzero(supports[i, t])
                    locations.append((bi*nt+t)*nf + bins)
                    frequency_rows.append(grid[bins])
                    centers.append(freq[i, t])
                    location_weights.append(1./len(times))
    device = local.device
    to_tensor = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)
    target_f, valid_f = target.float(), valid.float()
    denominator = valid_f.sum().clamp_min(1.)
    negative = (F.softplus(local) * (1-target_f) * valid_f).sum() / denominator
    fallback = (F.softplus(-local) * target_f * valid_f * to_tensor(~owned)[:, None]).sum() / denominator
    rho = (target_f * valid_f * to_tensor(owned)[:, None]).sum() / denominator
    per_line = (F.softplus(-local) * to_tensor(positive_weights)[:, None]).sum() / max(positive_lines, 1)
    position = seg.sum() * 0.
    if locations:
        width = max(map(len, locations))
        indices = np.zeros((len(locations), width), dtype=np.int64)
        frequencies = np.zeros_like(indices, dtype=np.float32)
        mask = np.zeros_like(indices, dtype=bool)
        for i, (idx, freq_row) in enumerate(zip(locations, frequency_rows)):
            indices[i, :len(idx)] = idx
            frequencies[i, :len(idx)] = freq_row
            mask[i, :len(idx)] = True
        values = seg.flatten()[torch.as_tensor(indices, device=device)]
        log_mass = F.logsigmoid(values).masked_fill(~torch.as_tensor(mask, device=device), -torch.inf)
        # Only the independent 2/3-bin support is normalized, never full frequency.
        mean = (log_mass.softmax(-1) * to_tensor(frequencies)).sum(-1)
        position = (((mean-to_tensor(centers))/radius_hz).square() * to_tensor(location_weights)).sum() / location_lines
    loss = negative + fallback + rho * per_line + location_weight * position
    logs = {'loss_local_background': negative.detach(), 'loss_local_line_positive': per_line.detach(),
            'loss_local_fallback_positive': fallback.detach(), 'loss_local_position': position.detach(),
            'line_positive_mass': rho.detach(), 'line_positive_count': local.new_tensor(positive_lines),
            'line_positive_coverage': (target_f * valid_f * to_tensor(owned)[:, None]).sum().detach() / (target_f * valid_f).sum().clamp_min(1.),
            'line_location_count': local.new_tensor(location_lines),
            'line_location_candidates': local.new_tensor(candidates),
            'line_location_frames': local.new_tensor(len(locations)),
            'line_overlap_skips': local.new_tensor(overlap_skips),
            'line_location_coverage': local.new_tensor(len(locations)/max(candidates, 1)),
            'config_line_support_radius_hz': local.new_tensor(radius_hz),
            'config_line_location_weight': local.new_tensor(location_weight)}
    return loss, logs


class BiEGPGLGLoss(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or {}
        seg_cfg = cfg.get("seg", {})
        self.seg_weight = float(seg_cfg.get("weight", 1.0))
        self.gamma_pos = float(seg_cfg.get("gamma_pos", 0.0))
        self.gamma_neg = float(seg_cfg.get("gamma_neg", 4.0))
        self.clip = float(seg_cfg.get("clip", 0.05))
        self.local_weight = float(cfg.get("local", {}).get("weight", .2))
        balanced = cfg.get('local', {}).get('line_balanced', {})
        self.line_balanced_enabled = bool(balanced.get('enable', False))
        self.line_support_radius_hz = float(balanced.get('support_radius_hz', 1.))
        self.line_location_weight = float(balanced.get('location_weight', .1))

    def forward(self, outputs: Dict[str, torch.Tensor], mask_obs: torch.Tensor, valid_mask=None, line_metadata=None):
        target = mask_obs
        if target.ndim == 3:
            target = target.unsqueeze(1)
        target = target.to(outputs["seg"].device, dtype=outputs["seg"].dtype)
        valid = _mask4(valid_mask, target)
        seg_target = target if target.shape[-2:] == outputs["seg"].shape[-2:] else F.interpolate(target, size=outputs["seg"].shape[-2:], mode="nearest")
        seg_valid = valid if valid.shape[-2:] == outputs["seg"].shape[-2:] else F.interpolate(valid, size=outputs["seg"].shape[-2:], mode="nearest")
        loss_seg = masked_asymmetric_focal(
            outputs["seg"],
            seg_target,
            seg_valid,
            gamma_pos=self.gamma_pos,
            gamma_neg=self.gamma_neg,
            clip=self.clip,
        )
        local_target = target if target.shape[-2:] == outputs["local"].shape[-2:] else F.interpolate(target, size=outputs["local"].shape[-2:], mode="nearest")
        local_valid = valid if valid.shape[-2:] == outputs["local"].shape[-2:] else F.interpolate(valid, size=outputs["local"].shape[-2:], mode="nearest")
        balanced_logs = {}
        if self.line_balanced_enabled:
            loss_local, balanced_logs = line_balanced_local(
                outputs, target, valid, line_metadata,
                self.line_support_radius_hz, self.line_location_weight)
        else:
            loss_local = masked_bce(outputs["local"], local_target, local_valid)
        total = self.seg_weight * loss_seg + self.local_weight * loss_local
        logs = {
            "loss_seg": loss_seg.detach(),
            "loss_local": loss_local.detach(),
            "loss_total": total.detach(),
            "config_gamma_pos": total.new_tensor(self.gamma_pos),
            "config_gamma_neg": total.new_tensor(self.gamma_neg),
            "config_focal_clip": total.new_tensor(self.clip),
            "config_local_weight": total.new_tensor(self.local_weight),
        }
        logs.update(balanced_logs)
        return total, logs
