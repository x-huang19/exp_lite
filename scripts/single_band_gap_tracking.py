"""Reconnect disjoint pixel tracks using training-calibrated motion bounds."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.single_band_scale_evaluate_fast import bounded_link


def decode_gap(candidate, threshold, config):
    hz, score, pixel = candidate
    if not pixel:
        raise ValueError("gap tracking requires pixel candidates")
    keep = score > threshold
    tracks = bounded_link([column[mask] for column, mask in zip(hz.T, keep.T)])
    return reconnect(tracks, config)


def reconnect(tracks, config):
    tracks = np.asarray(tracks, dtype=float)
    if tracks.ndim != 2:
        raise ValueError("tracks must have shape (track, frame)")
    if not len(tracks):
        return tracks.copy()
    finite = np.isfinite(tracks)
    lengths = finite.sum(axis=1)
    ids = np.flatnonzero(lengths >= 2)
    if not len(ids):
        return tracks.copy()
    starts = np.argmax(finite[ids], axis=1)
    ends = tracks.shape[1] - 1 - np.argmax(finite[ids, ::-1], axis=1)
    start_freq = tracks[ids, starts]
    order = np.argsort(start_freq, kind="stable")
    sorted_freq = start_freq[order]
    unmatched = float(config["unmatched_cost_hz"])
    radius = float(config["max_extrapolation_error_hz"])
    gap_max = int(config["max_missing_frames"])
    slopes = np.empty(len(ids))
    for n, track_id in enumerate(ids):
        frame = np.flatnonzero(finite[track_id])
        previous, last = frame[-2:]
        slopes[n] = (tracks[track_id, last] - tracks[track_id, previous]) / (last - previous)

    # A separate unmatched column for every predecessor makes matching optional.
    count = len(ids)
    costs = np.full((count, count * 2), unmatched * 1e6)
    costs[:, count:] = unmatched
    for i, track_id in enumerate(ids):
        dt = starts - ends[i]
        eligible = (dt >= 5) & (dt <= gap_max + 1)
        for j in np.flatnonzero(eligible):
            predicted = tracks[track_id, ends[i]] + slopes[i] * dt[j]
            distance = abs(start_freq[j] - predicted)
            if distance <= radius:
                costs[i, j] = distance
    left, right = linear_sum_assignment(costs)
    links = {int(ids[i]): int(ids[j]) for i, j in zip(left, right)
             if j < count and costs[i, j] < unmatched}
    predecessor = {target: source for source, target in links.items()}
    merged = []
    for i in range(len(tracks)):
        if i in predecessor:
            continue
        track = tracks[i].copy()
        while i in links:
            i = links[i]
            assert not np.any(np.isfinite(track) & finite[i])
            track[finite[i]] = tracks[i, finite[i]]
        merged.append(track)
    return np.asarray(merged).reshape(-1, tracks.shape[1])
