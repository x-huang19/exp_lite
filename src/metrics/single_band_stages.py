"""Separate candidate availability, activity gating, and persistent recovery identity."""
import numpy as np
from scipy.signal import find_peaks

from scripts.trajectory_attribution_pilot import link_candidates
from src.metrics.weak_line_recovery import recovery_outcome
from src.model.weak_line_single_band import GRID_HZ


def candidates(output, index):
    if "pixel_logits" not in output:
        return (output["f_hz"][index].detach().cpu().numpy(),
                output["activity_logits"][index].detach().sigmoid().cpu().numpy(), False)
    image = output["pixel_logits"][index, 0].detach().float().sigmoid().cpu().numpy()
    hz = np.full(image.T.shape, np.nan, dtype=np.float32)
    scores = np.zeros_like(hz)
    for t, row in enumerate(image):
        peaks, prop = find_peaks(np.r_[-1., row, -1.], prominence=.10, plateau_size=1)
        for peak, left, right in zip(peaks-1, prop["left_edges"]-1, prop["right_edges"]-1):
            if right-left+1 == len(row):
                continue
            offset = (left+right)/2-peak
            if left == right and 0 < peak < len(row)-1:
                a,b,c = map(float, row[peak-1:peak+2])
                offset = .5*(a-c)/(a-2*b+c)
            hz[peak,t] = GRID_HZ[peak]+offset
            scores[peak,t] = row[peak]
    return hz, scores, True


def decode(candidate, threshold):
    hz, scores, pixel = candidate
    keep = scores > threshold
    if pixel:
        return link_candidates([col[mask] for col,mask in zip(hz.T,keep.T)])
    return np.where(keep, hz, np.nan)


def target_support(hz, truth, frames):
    if not len(frames):
        return np.zeros((len(hz), 0), dtype=bool)
    distance = abs(hz[:, None, frames] - truth[None, :, frames])
    hit = distance[:, 0] <= .75
    if len(truth) > 1:
        hit &= distance[:, 0] + 1e-9 < distance[:, 1:].min(axis=1)
    return hit


def false_count(tracks, sample):
    """Count unsupported multi-frame predictions; reserve each labelled point once."""
    ids, ts = np.nonzero(np.isfinite(tracks))
    if not len(ids):
        return 0
    truth = sample["f_hz"]
    if not len(truth):
        return int((np.bincount(ids, minlength=len(tracks)) >= 2).sum())
    value = tracks[ids, ts]
    dist = np.abs(truth[:, ts] - value)
    active = sample["activity"][:, ts]
    dist[~active] = np.inf
    source = dist.argmin(axis=0)
    err = dist[source, np.arange(len(ids))]
    unique = ((dist == err).sum(0) == 1) & (err <= .75)
    valid = sample["position_valid"][:, ts]
    qualified = unique & valid[source, np.arange(len(ids))]
    intervals = sample["position_interval_hz"][:, ts]
    unknown = ((active & ~valid) & (intervals[..., 0] <= value) & (value <= intervals[..., 1])).any(0)
    known = ~unknown if not sample["native_background_unknown"] else qualified
    points = np.flatnonzero(qualified & known)
    ordered = points[np.argsort(err[points], kind="stable")]
    _, first = np.unique(source[ordered]*256+ts[ordered], return_index=True)
    winner = ordered[first]
    support = np.bincount(ids[winner]*len(truth)+source[winner],
                          minlength=len(tracks)*len(truth)).reshape(len(tracks),len(truth))
    return int(((np.bincount(ids[known], minlength=len(tracks)) >= 2) & (support.max(1) < 2)).sum())


def score(candidate, threshold, sample, row):
    request, event = row["request"], row["event"]
    p, truth = request["p"], sample["f_hz"]
    frames = event.get("visible", [])
    hz, scores, _ = candidate
    hits = target_support(hz, truth, frames)
    tracks = decode(candidate, threshold)
    result = dict(key=row["key"], group=request["group"], count=len(truth), V=len(frames),
                  C=int(hits.any(0).sum()), G=int((hits & (scores[:, frames] > threshold)).any(0).sum()),
                  false_tracks=false_count(tracks, sample), candidates=int(np.isfinite(hz).sum()), outcome=None)
    result["visible_candidates"] = int(np.isfinite(hz[:, frames]).sum())
    result["duplicate_neighbor_frames"] = 0
    if frames:
        neighbor_first = truth[[1, 0, *range(2, len(truth))]]
        neighbor_hits = target_support(hz, neighbor_first, frames)
        result["duplicate_neighbor_frames"] = int((neighbor_hits.sum(0) > 1).sum())
    if event.get("recovered_eligible", False):
        rec = recovery_outcome(truth, sample["attribution_valid"], sample["centers_s"],
                               p["onset_s"]-p["fall_s"], p["onset_s"]+p["duration_s"]+p["rise_s"], tracks)
        assert rec["before"] == event["before"] and rec["after"] == event["after"]
        outcome = rec["outcome"]
        track_id = rec["prediction_row"]
        if track_id is not None and outcome == "abstain" and len(truth) > 2:
            for other in range(2,len(truth)):
                order = [other] + [i for i in range(len(truth)) if i != other]
                if target_support(tracks[track_id:track_id+1], truth[order], rec["after"]).all():
                    outcome = "wrong_other"
                    break
        result.update(outcome=outcome, prediction_id=track_id)
        for name in ("before", "after"):
            indices = rec[name]
            support = target_support(hz, truth, indices)
            result[name] = dict(frames=indices, candidate=support.any(0).tolist(),
                                kept=(support & (scores[:, indices] > threshold)).any(0).tolist())
    return result
