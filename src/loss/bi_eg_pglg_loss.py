"""Three-term masked objective for BiEGPGLGNetLite."""

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.loss.trajectory_correlation_loss import is_target_track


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


def local_frequency_masks(target, valid, metadata, radius_hz=1.):
    """Full positional applicability mask, shared by training and offline strata.

    Returns one [lines,time] mask per sample; no model features enter this builder.
    """
    if metadata is None or len(metadata) != target.shape[0]:
        raise ValueError('local position supervision requires one line_metadata record per sample')
    if not np.isfinite(radius_hz) or radius_hz <= 0:
        raise ValueError('support radius must be positive')
    y = target.detach().float().cpu().numpy()[:, 0]
    v = valid.detach().float().cpu().numpy()[:, 0]
    rows = []
    for bi, item in enumerate(metadata):
        if item is None or 'line_tracks' not in item:
            raise ValueError('missing line_tracks; H0 must explicitly use []')
        tracks = item['line_tracks']
        nt, nf = y[bi].shape
        origin, df = float(item.get('frequency_origin_hz', 0.)), float(item.get('frequency_resolution_hz', 1.))
        if not np.isfinite(origin) or not np.isfinite(df) or df <= 0:
            raise ValueError('frequency resolution must be positive')
        grid = origin + np.arange(nf)*df
        def sequence(track, key, default=None):
            value = track.get(key)
            if value is None:
                if default is None:
                    raise ValueError('missing track field '+key)
                value = np.full(nt, default)
            value = np.asarray(value)
            if value.shape != (nt,):
                raise ValueError('track field must match cropped time dimension: '+key)
            return value
        if not tracks:
            if np.any(y[bi]*v[bi] > 0):
                raise ValueError('positive labels without line tracks')
            rows.append({'masks': np.zeros((0, nt), bool), 'supports': np.zeros((0, nt, nf), bool),
                         'frequency': np.zeros((0, nt)), 'grid': grid, 'candidates': 0, 'overlap_skips': 0})
            continue
        freq = np.stack([sequence(tr, 'f_emit_hz') for tr in tracks]).astype(np.float64)
        if not np.isfinite(freq).all():
            raise ValueError('nonfinite track frequency')
        active = np.stack([sequence(tr, 'active') for tr in tracks]).astype(bool)
        unknown = np.stack([sequence(tr, 'unknown', False) for tr in tracks]).astype(bool)
        boundary = np.stack([sequence(tr, 'boundary', False) for tr in tracks]).astype(bool)
        off = np.stack([sequence(tr, 'true_off', False) for tr in tracks]).astype(bool)
        known, potential = active & ~unknown & ~boundary & ~off, active | unknown | boundary
        supports = np.abs(grid[None, None, :]-freq[:, :, None]) <= radius_hz
        bins = np.floor((freq-origin)/df).astype(np.int64)
        safe = np.clip(bins, 0, nf-1)
        times = np.arange(nt)[None, :]
        eligible = known & (bins >= 0) & (bins < nf) & (y[bi][times, safe] > 0) & (v[bi][times, safe] > 0)
        candidates = int(eligible.sum())
        overlaps = np.zeros_like(eligible)
        for i in range(len(tracks)):
            for j in range(len(tracks)):
                if i != j:
                    overlaps[i] |= potential[j] & (np.abs(freq[i]-freq[j]) <= 2*radius_hz)
        skips = int((eligible & overlaps).sum())
        eligible &= ~overlaps
        eligible &= (freq-radius_hz >= grid[0]) & (freq+radius_hz <= grid[-1])
        eligible &= supports.sum(-1) >= 2
        eligible &= np.all(~supports | (v[bi] > 0)[None], axis=-1)
        rows.append({'masks': eligible, 'supports': supports, 'frequency': freq,
                     'grid': grid, 'candidates': candidates, 'overlap_skips': skips})
    return rows


def local_frequency_position(seg, target, valid, metadata, radius_hz=1.):
    """Independent sigmoid-mass centroid MSE, mean per frame then per line."""
    if seg.shape != target.shape:
        raise ValueError('local position supervision requires native full-resolution seg output')
    rows = local_frequency_masks(target, valid, metadata, radius_hz)
    indices, frequencies, centers, weights = [], [], [], []
    nt, nf = target.shape[-2:]
    lines = frames = 0
    for bi, row in enumerate(rows):
        for i, mask in enumerate(row['masks']):
            ts = np.flatnonzero(mask)
            if not len(ts):
                continue
            lines += 1
            frames += len(ts)
            # Vectorized rows avoid a Python iteration for every supervised frame.
            support = row['supports'][i, ts]
            width = int(support.sum(-1).max())
            bins = np.where(support, np.arange(nf), nf)
            bins = np.sort(bins, axis=-1)[:, :width]
            present = bins < nf
            safe = np.minimum(bins, nf-1)
            idx = (bi*nt+ts[:, None])*nf+safe
            indices.append((idx, present))
            frequencies.append(row['grid'][safe])
            centers.append(row['frequency'][i, ts])
            weights.append(np.full(len(ts), 1./len(ts)))
    value = seg.float().sum()*0.
    if indices:
        width = max(idx.shape[1] for idx, _ in indices)
        pad = lambda a, fill: np.pad(a, ((0, 0), (0, width-a.shape[1])), constant_values=fill)
        idx = np.concatenate([pad(a, 0) for a, _ in indices])
        present = np.concatenate([pad(m, False) for _, m in indices])
        freq = np.concatenate([pad(f, 0.) for f in frequencies])
        tensor = lambda x: torch.as_tensor(x, device=seg.device)
        logits = seg.float().flatten()[tensor(idx)]
        mass = F.logsigmoid(logits).masked_fill(~tensor(present), -torch.inf).softmax(-1)
        center = (mass*tensor(freq).float()).sum(-1)
        value = (((center-tensor(np.concatenate(centers)).float())/radius_hz).square()
                 *tensor(np.concatenate(weights)).float()).sum()/lines
    candidates = sum(row['candidates'] for row in rows)
    logs = {'loss_local_position': value.detach(), 'line_location_count': value.new_tensor(lines),
            'line_location_candidates': value.new_tensor(candidates), 'line_location_frames': value.new_tensor(frames),
            'line_overlap_skips': value.new_tensor(sum(row['overlap_skips'] for row in rows)),
            'line_location_coverage': value.new_tensor(frames/max(candidates, 1))}
    return value, logs


def dual_candidate_loss(seg, target, valid, metadata):
    """Weak-target/neighbor confidence on eligible native-frequency windows."""
    if seg.shape != target.shape:
        raise ValueError('dual candidate supervision requires native segmentation grid')
    rows = local_frequency_masks(target, valid, metadata, 1.)
    pairs = {}
    frames = 0
    for bi, (item, row) in enumerate(zip(metadata, rows)):
        tracks = item['line_tracks']
        targets = [i for i, t in enumerate(tracks) if is_target_track(t, item)]
        neighbors = [i for i, t in enumerate(tracks) if t.get('role') == 'background_neighbor']
        if not targets or not neighbors:
            continue
        if len(targets) != 1 or len(neighbors) != 1:
            raise ValueError('dual candidate supervision requires one target and neighbor')
        ti, ni = targets[0], neighbors[0]
        weak = np.asarray(tracks[ti]['weak'], dtype=bool)
        selected = np.flatnonzero(row['masks'][ti] & row['masks'][ni] & weak)
        if not len(selected):
            continue
        values = []
        for t in selected:
            a = torch.as_tensor(np.flatnonzero(row['supports'][ti,t]), device=seg.device)
            b = torch.as_tensor(np.flatnonzero(row['supports'][ni,t]), device=seg.device)
            za, zb = seg[bi,0,t,a].float().max(), seg[bi,0,t,b].float().max()
            values.append(F.softplus(-torch.minimum(za, zb)))
        pairs.setdefault(item['pair_id'], []).extend(values)
        frames += len(values)
    zero = seg.float().sum()*0.
    value = torch.stack([torch.stack(v).mean() for v in pairs.values()]).mean() if pairs else zero
    return value, {'loss_dual_candidate': value.detach(),
                   'dual_candidate_pairs': value.new_tensor(len(pairs)),
                   'dual_candidate_frames': value.new_tensor(frames)}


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
    positive_lines = 0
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
    device = local.device
    to_tensor = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)
    target_f, valid_f = target.float(), valid.float()
    denominator = valid_f.sum().clamp_min(1.)
    negative = (F.softplus(local) * (1-target_f) * valid_f).sum() / denominator
    fallback = (F.softplus(-local) * target_f * valid_f * to_tensor(~owned)[:, None]).sum() / denominator
    rho = (target_f * valid_f * to_tensor(owned)[:, None]).sum() / denominator
    per_line = (F.softplus(-local) * to_tensor(positive_weights)[:, None]).sum() / max(positive_lines, 1)
    position, position_logs = local_frequency_position(seg, target, valid, metadata, radius_hz)
    loss = negative + fallback + rho * per_line + location_weight * position
    logs = {'loss_local_background': negative.detach(), 'loss_local_line_positive': per_line.detach(),
            'loss_local_fallback_positive': fallback.detach(), 'loss_local_position': position.detach(),
            'line_positive_mass': rho.detach(), 'line_positive_count': local.new_tensor(positive_lines),
            'line_positive_coverage': (target_f * valid_f * to_tensor(owned)[:, None]).sum().detach() / (target_f * valid_f).sum().clamp_min(1.),
            'config_line_support_radius_hz': local.new_tensor(radius_hz),
            'config_line_location_weight': local.new_tensor(location_weight)}
    logs.update(position_logs)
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
        position = cfg.get('position', {})
        self.position_enabled = bool(position.get('enable', False))
        self.position_weight = float(position.get('weight', .005))
        self.position_radius_hz = float(position.get('support_radius_hz', 1.))
        dual = cfg.get('dual_candidate', {})
        self.dual_candidate_enabled = bool(dual.get('enable', False))
        self.dual_candidate_weight = float(dual.get('weight', .01))
        if not np.isfinite(self.dual_candidate_weight) or self.dual_candidate_weight < 0:
            raise ValueError('dual candidate weight must be finite and nonnegative')
        if self.position_enabled and self.line_balanced_enabled:
            raise ValueError('independent position and line-balanced supervision are mutually exclusive')
        if not np.isfinite(self.position_weight) or self.position_weight < 0:
            raise ValueError('position weight must be finite and nonnegative')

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
        if self.position_enabled:
            position, position_logs = local_frequency_position(
                outputs['seg'], target, valid, line_metadata, self.position_radius_hz)
            total = total + self.position_weight*position
            balanced_logs.update(position_logs)
            balanced_logs['config_position_weight'] = total.new_tensor(self.position_weight)
        if self.dual_candidate_enabled:
            dual, dual_logs = dual_candidate_loss(outputs['seg'], target, valid, line_metadata)
            total = total + self.dual_candidate_weight * dual
            balanced_logs.update(dual_logs)
            balanced_logs['config_dual_candidate_weight'] = total.new_tensor(self.dual_candidate_weight)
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
