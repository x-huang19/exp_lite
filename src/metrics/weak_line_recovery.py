"""Score recovery against a trajectory ID selected before the weak segment."""

import numpy as np


def recovery_outcome(truth_hz, attribution_valid, centers_s, start_s, end_s,
                     tracks_hz, track_intervals_hz=None, tolerance_hz=.75):
    """Return the target (truth row 0) outcome and the anchors used.

    Prediction rows are persistent track IDs. A missing point is NaN. A row
    can instead provide a finite interval on frames where it abstains.
    """
    valid = attribution_valid[0]
    before = np.flatnonzero(valid & (centers_s < start_s))[-2:]
    after = np.flatnonzero(valid & (centers_s >= end_s))[:2]
    result = dict(before=before.tolist(), after=after.tolist(), prediction_row=None)
    if len(before) < 2 or len(after) < 2:
        return dict(result, outcome="truth_undecidable")

    errors = abs(tracks_hz[:, None, :] - truth_hz[None, :, :])
    best = np.min(errors, axis=1, keepdims=True)
    ties = np.isclose(errors, best, rtol=0, atol=1e-9)
    supported = ties & (errors <= tolerance_hz)
    assigned = supported & (ties.sum(axis=1, keepdims=True) == 1)
    uncertain = supported[:, 0, :] & ~assigned[:, 0, :]
    if track_intervals_hz is not None:
        lo, hi = track_intervals_hz[..., 0], track_intervals_hz[..., 1]
        uncertain |= (lo <= truth_hz[0]) & (hi >= truth_hz[0])
    target = assigned[:, 0, :]
    candidates = np.flatnonzero(target[:, before].all(axis=1))
    if not candidates.size:
        has_evidence = (target[:, before] | uncertain[:, before]).any()
        return dict(result, outcome="abstain" if has_evidence else "lost")
    anchor_error = errors[candidates, 0][:, before].mean(1)
    winners = candidates[np.isclose(anchor_error, anchor_error.min(), rtol=0, atol=1e-9)]
    if len(winners) != 1:
        return dict(result, outcome="abstain")
    row = int(winners[0])
    result["prediction_row"] = row
    if target[row, after].all():
        return dict(result, outcome="correct")
    if assigned.shape[1] > 1 and assigned[row, 1, after].all():
        return dict(result, outcome="wrong_neighbor")
    has_output = np.isfinite(tracks_hz[row, after]).any() or uncertain[row, after].any()
    return dict(result, outcome="abstain" if has_output else "lost")
