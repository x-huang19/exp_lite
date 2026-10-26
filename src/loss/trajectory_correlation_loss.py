"""Soft correspondence supervision for the bounded L3 trajectory reader."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


TARGET_VERSION = "v4-coarse-legal-support-v2"


def is_target_track(track, metadata):
    """Component IDs are identities, never indices into line_tracks."""
    target_id = metadata.get("target_component_id")
    if target_id is None:
        return track.get("role", "target") == "target"
    return str(track.get("component_id")) == str(target_id)


def target_track(metadata):
    return next(track for track in metadata["line_tracks"] if is_target_track(track, metadata))


class TrajectoryCorrelationLoss:
    """Build soft offset/null targets after forward; metadata never enters the net."""

    def __init__(self, temporal_lags: Sequence[int], frequency_offsets: Sequence[int], stride=(4, 2)):
        self.temporal_lags = tuple(int(x) for x in temporal_lags)
        self.frequency_offsets = tuple(int(x) for x in frequency_offsets)
        self.stride_t, self.stride_f = map(int, stride)

    def frame_centers(self, count):
        """Historical target convention: integer block midpoint (4t+2)."""
        return np.arange(count) * self.stride_t + self.stride_t // 2

    def frequency_cells(self, frequencies, metadata):
        origin = float(metadata.get("frequency_origin_hz", 0.0))
        return np.floor((np.asarray(frequencies) - origin) / self.stride_f).astype(np.int64)

    def build_targets(self, metadata, target, valid_mask=None, coarse_shape=None, *, return_audit=False):
        """CPU targets shared by train, val and offline diagnostics.

        Labels are [B,L,Tc,Fc,O+1]. Mixed physical state, unknown,
        boundary and collision queries retain the historical ignore rules.
        Four-frame null denotes coarse correspondence, not short-off accuracy.
        No prediction or inference feature is an input to this builder.
        """
        b = target.shape[0]
        tc, fc = coarse_shape or (target.shape[-2] // self.stride_t,
                                 target.shape[-1] // self.stride_f)
        n_lag, n_class = len(self.temporal_lags), len(self.frequency_offsets) + 1
        if metadata is None or len(metadata) != b:
            raise ValueError("L_corr requires one metadata record per sample; H0 uses line_tracks=[]")
        if any(item is None or "line_tracks" not in item for item in metadata):
            raise ValueError("L_corr metadata is missing line_tracks; an empty H0 list is valid")

        st, sf = self.stride_t, self.stride_f
        labels = np.zeros((b, n_lag, tc, fc, n_class), dtype=np.float32)
        positive = np.zeros((b, n_lag, tc, fc), dtype=bool)
        null = np.zeros_like(positive)
        ignored = np.zeros_like(positive)
        active_cells = np.zeros((b, tc, fc), dtype=bool)
        metadata_unknown = np.zeros_like(active_cells)
        metadata_boundary = np.zeros_like(active_cells)
        collision_count = candidate_count = 0
        # Optional, read-only reasons at target-component queries. Keep these
        # beside the decisions they explain rather than duplicating validity
        # rules in a population evaluator. They never feed the labels or net.
        audit_queries = []

        # One device-to-host transfer per batch; target construction then uses
        # vectorized NumPy operations rather than thousands of per-cell kernels.
        y = target.detach().float().cpu()
        if y.ndim == 3:
            y = y[:, None]
        if y.shape[-2:] != (tc * st, fc * sf):
            y = F.interpolate(y, size=(tc * st, fc * sf), mode="nearest")
        y = y[:, 0].numpy().reshape(b, tc, st, fc, sf).max(axis=(2, 4)) > 0
        if valid_mask is None:
            valid = np.ones_like(y)
        else:
            v = valid_mask.detach().float().cpu()
            if v.ndim == 3:
                v = v[:, None]
            if v.shape[-2:] != (tc * st, fc * sf):
                v = F.interpolate(v, size=(tc * st, fc * sf), mode="nearest")
            valid = v[:, 0].numpy().reshape(b, tc, st, fc, sf).min(axis=(2, 4)) > 0

        times = np.arange(tc)
        centers = self.frame_centers(tc)
        for bi, item in enumerate(metadata):
            origin = float(item.get('frequency_origin_hz',0.0))
            unknown = item.get("unknown_mask")
            boundary = item.get("boundary_mask")
            unknown = None if unknown is None else np.asarray(unknown, dtype=bool)
            boundary = None if boundary is None else np.asarray(boundary, dtype=bool)
            mask_frames = min(unknown.shape[0] if unknown is not None else tc * st,
                              boundary.shape[0] if boundary is not None else tc * st)
            for t3 in range(tc):
                a, z = t3 * st, min((t3 + 1) * st, mask_frames)
                if z <= a:
                    continue
                if unknown is not None:
                    metadata_unknown[bi, t3] = unknown[a:z, :fc * sf].reshape(z - a, fc, sf).any(axis=(0, 2))
                if boundary is not None:
                    metadata_boundary[bi, t3] = boundary[a:z, :fc * sf].reshape(z - a, fc, sf).any(axis=(0, 2))

            tracks = []
            track_sources = []
            for tr in item.get("line_tracks", []):
                freq = np.asarray(tr.get("f_emit_hz"), dtype=np.float32)
                active = np.asarray(tr.get("active"), dtype=bool)
                n = min(len(freq), len(active))
                if n:
                    track_unknown = None if tr.get("unknown") is None else np.asarray(tr["unknown"], dtype=bool)[:n]
                    track_boundary = None if tr.get("boundary") is None else np.asarray(tr["boundary"], dtype=bool)[:n]
                    tracks.append((freq[:n], active[:n], track_unknown, track_boundary))
                    track_sources.append(tr)
            if not tracks:
                continue
            frames = min(len(freq) for freq, _, _, _ in tracks)
            frames = min(frames, tc * st)
            frame_valid = centers < frames
            center_idx = np.minimum(centers, max(frames - 1, 0))

            # Occupancy counts distinct components in each L3 time/frequency
            # cell; floor matches the simulator's Hz-to-bin label convention.
            occupancy = np.zeros((tc, fc), dtype=np.int16)
            track_data = []
            for freq, active, track_unknown, track_boundary in tracks:
                padded_active = np.zeros(tc * st, dtype=bool)
                active_count = min(active.size, padded_active.size)
                padded_active[:active_count] = active[:active_count]
                blocks = padded_active.reshape(tc, st)
                block_active = blocks.all(axis=1)
                block_mixed = blocks.any(axis=1) != block_active
                if active_count < tc * st:
                    # A truncated coarse cell has no unique physical state.
                    block_mixed[active_count // st] = True

                def status_blocks(mask):
                    result = np.zeros(tc, dtype=bool)
                    if mask is None:
                        return result
                    padded = np.ones(tc * st, dtype=bool)
                    count = min(mask.size, padded.size)
                    padded[:count] = mask[:count]
                    if count < tc * st:
                        padded[count:] = True
                    return padded.reshape(tc, st).any(axis=1)

                unknown_blocks = status_blocks(track_unknown)
                boundary_blocks = status_blocks(track_boundary)
                f_center = freq[center_idx]
                f_cell = self.frequency_cells(f_center, item)
                f_cell[~np.isfinite(f_center)] = -1
                track_data.append((freq, active, unknown_blocks, boundary_blocks, block_active, block_mixed, f_center, f_cell))
                for t3 in range(tc):
                    a, z = t3 * st, min((t3 + 1) * st, frames)
                    cells = {int(np.floor((freq[t]-origin) / sf)) for t in range(a, z)
                             if active[t] and np.isfinite(freq[t])}
                    for f3 in cells:
                        if 0 <= f3 < fc:
                            occupancy[t3, f3] += 1
                            active_cells[bi, t3, f3] = True

            def spatial_mask_by_line(mask, freq):
                line_mask = np.zeros(tc, dtype=bool)
                if mask is None:
                    return line_mask
                for t3 in range(tc):
                    a, z = t3 * st, min((t3 + 1) * st, min(frames, mask.shape[0]))
                    if z <= a:
                        continue
                    ts = np.arange(a, z)
                    fs = np.floor(freq[ts]-origin).astype(np.int64)
                    good = np.isfinite(freq[ts]) & (fs >= 0) & (fs < mask.shape[1])
                    line_mask[t3] = np.any(mask[ts[good], fs[good]]) if good.any() else False
                return line_mask

            def assign_targets(lag_idx, qtime, qfreq, values, is_positive):
                """Assign one target per query; contradictory track identities are ignored."""
                if not qtime.size:
                    return
                old_positive = positive[bi, lag_idx, qtime, qfreq]
                old_null = null[bi, lag_idx, qtime, qfreq]
                old_values = labels[bi, lag_idx, qtime, qfreq]
                same_values = np.isclose(old_values, values, rtol=0., atol=1e-6).all(axis=1)
                already_assigned = old_positive | old_null
                conflict = already_assigned & (
                    (old_positive != is_positive) | ~same_values
                )
                if conflict.any():
                    ct, cf = qtime[conflict], qfreq[conflict]
                    labels[bi, lag_idx, ct, cf] = 0.
                    positive[bi, lag_idx, ct, cf] = False
                    null[bi, lag_idx, ct, cf] = False
                    ignored[bi, lag_idx, ct, cf] = True
                fresh = ~already_assigned & ~ignored[bi, lag_idx, qtime, qfreq]
                if not fresh.any():
                    return
                ft, ff = qtime[fresh], qfreq[fresh]
                labels[bi, lag_idx, ft, ff] = values[fresh]
                if is_positive:
                    positive[bi, lag_idx, ft, ff] = True
                else:
                    null[bi, lag_idx, ft, ff] = True

            for lag_idx, lag in enumerate(self.temporal_lags):
                source_times = times + lag
                in_time = (
                    (source_times >= 0) & (source_times < tc)
                    & frame_valid & frame_valid[np.clip(source_times, 0, tc - 1)]
                )
                valid_queries = np.flatnonzero(in_time)
                if not valid_queries.size:
                    continue
                source_times = source_times[valid_queries]
                for track_index, (freq, active, unknown_blocks, boundary_blocks, block_active, block_mixed, f_center, f_cell) in enumerate(track_data):
                    f0 = f_center[valid_queries]
                    f1 = f_center[source_times]
                    current_f = f_cell[valid_queries]
                    source_f = f_cell[source_times]
                    finite = np.isfinite(f0) & np.isfinite(f1)
                    in_freq = (current_f >= 0) & (current_f < fc) & (source_f >= 0) & (source_f < fc)
                    candidate = finite & in_freq
                    candidate_count += int(candidate.sum())
                    if not candidate.any():
                        continue
                    qtime = valid_queries[candidate]
                    stime = source_times[candidate]
                    qfreq = current_f[candidate]
                    sfreq = source_f[candidate]

                    mixed = block_mixed[qtime] | block_mixed[stime]
                    if mixed.any():
                        ignored[bi, lag_idx, qtime[mixed], qfreq[mixed]] = True
                    good = ~mixed & valid[bi, qtime, qfreq] & valid[bi, stime, sfreq]

                    unknown_line = spatial_mask_by_line(unknown, freq)
                    boundary_line = spatial_mask_by_line(boundary, freq)
                    unknown_line |= unknown_blocks
                    boundary_line |= boundary_blocks
                    is_unknown = unknown_line[qtime] | unknown_line[stime]
                    is_boundary = boundary_line[qtime] | boundary_line[stime]
                    ignored[bi, lag_idx, qtime[is_unknown | is_boundary], qfreq[is_unknown | is_boundary]] = True
                    good &= ~is_unknown & ~is_boundary

                    collision = (occupancy[qtime, qfreq] > 1) | (occupancy[stime, sfreq] > 1)
                    if return_audit and is_target_track(track_sources[track_index], item):
                        audit_queries.append({
                            "sample_index": bi, "lag_index": lag_idx, "lag": lag,
                            "query_time": qtime.copy(), "source_time": stime.copy(),
                            "query_frequency": qfreq.copy(), "source_frequency": sfreq.copy(),
                            "displacement_hz": f_center[stime] - f_center[qtime],
                            "mixed": mixed.copy(), "unknown": is_unknown.copy(),
                            "boundary": is_boundary.copy(), "collision": collision.copy(),
                            "invalid_mask": ~(valid[bi, qtime, qfreq] & valid[bi, stime, sfreq]),
                            "query_active": block_active[qtime], "source_active": block_active[stime],
                            "query_occupancy": occupancy[qtime, qfreq],
                            "source_occupancy": occupancy[stime, sfreq],
                        })
                    if collision.any():
                        collision_count += int((good & collision).sum())
                        ignored[bi, lag_idx, qtime[collision], qfreq[collision]] = True
                        ignored[bi, lag_idx, stime[collision], sfreq[collision]] = True
                    good &= ~collision
                    if not good.any():
                        continue
                    qtime, stime = qtime[good], stime[good]
                    qfreq, sfreq = qfreq[good], sfreq[good]
                    qactive = block_active[qtime]
                    sactive = block_active[stime]
                    is_null = ~(qactive & sactive)
                    if is_null.any():
                        # An inactive target cannot claim a query cell occupied
                        # by another component. Source-off remains a valid null
                        # when the query belongs to this active component.
                        other_owns_query = (~qactive) & (occupancy[qtime, qfreq] > 0)
                        use_null = is_null & ~other_owns_query
                        if use_null.any():
                            qnull, fnull = qtime[use_null], qfreq[use_null]
                            null_values = np.zeros((qnull.size, n_class), dtype=np.float32)
                            null_values[:, -1] = 1.
                            assign_targets(lag_idx, qnull, fnull, null_values, is_positive=False)
                    moving = ~is_null
                    if not moving.any():
                        continue
                    delta = (f_center[stime[moving]] - f_center[qtime[moving]]) / sf
                    in_offset = (delta >= self.frequency_offsets[0]) & (delta <= self.frequency_offsets[-1])
                    if (~in_offset).any():
                        ti, fi = qtime[moving][~in_offset], qfreq[moving][~in_offset]
                        null_values = np.zeros((ti.size, n_class), dtype=np.float32)
                        null_values[:, -1] = 1.
                        assign_targets(lag_idx, ti, fi, null_values, is_positive=False)
                    if in_offset.any():
                        ti, fi = qtime[moving][in_offset], qfreq[moving][in_offset]
                        offsets = delta[in_offset]
                        positive_values = np.zeros((ti.size, n_class), dtype=np.float32)
                        for class_idx, offset in enumerate(self.frequency_offsets):
                            soft_weight = np.maximum(0., 1. - np.abs(offsets - offset))
                            # Match the reader's finite frequency support. At an
                            # edge only the legal interpolation support remains.
                            soft_weight *= (fi + offset >= 0) & (fi + offset < fc)
                            positive_values[:, class_idx] = soft_weight
                        mass = positive_values.sum(axis=1, keepdims=True)
                        if np.any(mass <= 0):
                            raise ValueError("same-line target has no legal reader interpolation support")
                        positive_values /= mass
                        assign_targets(lag_idx, ti, fi, positive_values, is_positive=True)

        # Deterministic background null queries are bounded to the positive
        # count per lag. True-off and out-of-search line queries stay included.
        for lag_idx, lag in enumerate(self.temporal_lags):
            q0, q1 = max(0, -lag), min(tc, tc - lag)
            if q1 <= q0:
                continue
            for bi in range(b):
                for t3 in range(q0, q1):
                    source_t = t3 + lag
                    eligible = (~y[bi, t3]) & (~y[bi, source_t]) & valid[bi, t3] & valid[bi, source_t]
                    eligible &= ~positive[bi, lag_idx, t3] & ~null[bi, lag_idx, t3] & ~ignored[bi, lag_idx, t3]
                    eligible &= ~active_cells[bi, t3] & ~active_cells[bi, source_t]
                    eligible &= ~metadata_unknown[bi, t3] & ~metadata_unknown[bi, source_t]
                    eligible &= ~metadata_boundary[bi, t3] & ~metadata_boundary[bi, source_t]
                    ids = np.flatnonzero(eligible)
                    limit = max(1, int(positive[bi, lag_idx, q0:q1].sum()))
                    if ids.size > limit:
                        ids = ids[np.rint(np.linspace(0, ids.size - 1, limit)).astype(int)]
                    labels[bi, lag_idx, t3, ids, -1] = 1.
                    null[bi, lag_idx, t3, ids] = True

        result = {"targets": labels, "positive": positive, "null": null,
                  "ignored": ignored, "collision_count": collision_count,
                  "candidate_count": candidate_count}
        if return_audit:
            result["audit_queries"] = audit_queries
        return result

    def __call__(self, probs, metadata, target, valid_mask=None, return_targets=False):
        # probs: [B,L,O+1,Tc,Fc], null is the final class.
        b, n_lag, n_class, tc, fc = probs.shape
        if target.shape[0] != b:
            raise ValueError("correspondence probabilities and targets have different batch sizes")
        if n_lag != len(self.temporal_lags) or n_class != len(self.frequency_offsets) + 1:
            raise ValueError("correspondence probabilities do not match configured lag/offset classes")
        built = self.build_targets(metadata, target, valid_mask, (tc, fc))
        targets = torch.as_tensor(built["targets"], device=probs.device, dtype=torch.float32)
        class_last = probs.permute(0, 1, 3, 4, 2).float()
        ce = -(targets * class_last.clamp_min(1e-8).log()).sum(dim=-1)
        pos_mask = torch.as_tensor(built["positive"], device=probs.device)
        null_mask = torch.as_tensor(built["null"], device=probs.device)
        pos_losses, null_losses = ce[pos_mask], ce[null_mask]
        if pos_losses.numel() and null_losses.numel():
            loss = .5 * (pos_losses.mean() + null_losses.mean())
        elif pos_losses.numel():
            loss = pos_losses.mean()
        elif null_losses.numel():
            loss = null_losses.mean()
        else:
            loss = probs.sum() * 0.
        supervised = int(pos_mask.sum().item() + null_mask.sum().item())
        logs = {
            "loss_corr": loss.detach(),
            "corr/supervised_ratio": probs.new_tensor(supervised / max(1, b * n_lag * tc * fc)),
            "corr/collision_ratio": probs.new_tensor(built["collision_count"] / max(built["candidate_count"], 1)),
            "corr/positive_count": probs.new_tensor(float(pos_losses.numel())),
            "corr/null_count": probs.new_tensor(float(null_losses.numel())),
        }
        if return_targets:
            return loss, logs, {"targets": targets, "positive": pos_mask, "null": null_mask,
                                "ignored": torch.as_tensor(built["ignored"], device=probs.device)}
        return loss, logs
