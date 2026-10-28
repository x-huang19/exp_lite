"""Offline temporal supplements to the frozen paired-scene matching contract."""
import numpy as np
import torch

from src.loss.trajectory_correlation_loss import is_target_track
from src.metrics.paired_scene_evaluator import _match, _runs


def longest_run(mask):
    longest = current = 0
    for value in mask:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def temporal_scene(logits, meta, threshold):
    """Return per-line active coverage and gaps; off/unknown split active runs.

    Exactly the existing strict > threshold, run peak, maximum-cardinality
    one-to-one 2Hz matching. Ambiguity is supplemental, never changes matches.
    True-off matching uses only candidates left after all active assignments.
    """
    scores = torch.as_tensor(logits).float().sigmoid()
    tracks = meta['line_tracks']; n, frames = len(tracks), scores.shape[0]
    valid = np.array([np.asarray(t['active'], bool) & ~np.asarray(t['unknown'], bool)
                      & ~np.asarray(t['boundary'], bool) for t in tracks]).reshape(n, frames)
    hits = np.zeros((n, frames), bool); ambiguous = hits.copy()
    off_count = off_hits = both_count = both_hits = both_confirmed = 0
    for frame in range(frames):
        ids = np.flatnonzero(valid[:, frame]).tolist()
        truth = [float(tracks[j]['f_emit_hz'][frame]) for j in ids]
        detections = _runs(scores[frame], threshold)
        for d in detections:
            d['center'] += float(meta.get('frequency_origin_hz', 0))
        assignment = _match(truth, detections, 2.)
        for j, k in assignment.items():
            hits[ids[j], frame] = True
            ambiguous[ids[j], frame] = any(
                a != j and abs(detections[k]['center'] - f) <= 2. for a, f in enumerate(truth))
        off = [t for t in tracks if t['true_off'][frame] and not t['unknown'][frame]
               and not t['boundary'][frame]]
        remaining = [d for k, d in enumerate(detections) if k not in assignment.values()]
        off_count += len(off)
        off_hits += len(_match([float(t['f_emit_hz'][frame]) for t in off], remaining, 2.))
        for j in ids:
            tr = tracks[j]
            if not is_target_track(tr, meta) or not tr['weak'][frame]:
                continue
            neighbors = [k for k in ids if tracks[k].get('role') == 'background_neighbor'
                         and tr.get('neighbor_group_id', -1) >= 0
                         and tracks[k].get('neighbor_group_id') == tr['neighbor_group_id']]
            for k in neighbors:
                both_count += 1
                both_hits += int(hits[j, frame] and hits[k, frame])
                both_confirmed += int(hits[j, frame] and hits[k, frame]
                                      and not ambiguous[j, frame] and not ambiguous[k, frame])
    dt = float(meta['frame_shift_ms']) / 1000
    lines = []
    for j, tr in enumerate(tracks):
        count = int(valid[j].sum())
        lines.append({'component_id': tr.get('component_id', j), 'role': tr.get('role'),
                      'target': is_target_track(tr, meta), 'active_frames': count,
                      'hits': int(hits[j].sum()), 'ambiguous_hits': int(ambiguous[j].sum()),
                      'coverage': float(hits[j].sum()/count) if count else None,
                      'longest_active_miss_seconds': longest_run(valid[j] & ~hits[j])*dt
                      if count else None})
    return {'pair_id': meta['pair_id'], 'sample_id': meta['sample_id'], 'variant': meta['variant'],
            'lines': lines, 'both_frames': both_count, 'both_hits': both_hits,
            'both_confirmed': both_confirmed, 'off_frames': off_count, 'off_hits': off_hits}


def motion_geometry(meta, lags=(1, 2, 4, 8), offsets=tuple(range(-3, 4))):
    """Physical event-frame geometry, not receptive-field or identity truth.

    Supports use the preexisting triangular soft-offset convention. Coverage
    uses the actual finite candidate range; off-query displacement is latent.
    """
    target = next(t for t in meta['line_tracks'] if is_target_track(t, meta))
    f = np.asarray(target['f_emit_hz']); frames = len(f)
    known = ~np.asarray(target['unknown'], bool) & ~np.asarray(target['boundary'], bool)
    active = np.asarray(target['active'], bool)
    weak = np.asarray(target['weak'], bool)
    off = np.asarray(target['true_off'], bool)
    hz = 2 * float(meta['frequency_resolution_hz'])
    dt = 4 * float(meta['frame_shift_ms']) / 1000
    origin = float(meta.get('frequency_origin_hz', 0))
    result = []
    for event, queries in [('weak', np.flatnonzero(known & active & weak)),
                           ('true_off', np.flatnonzero(known & off))]:
        for lag in lags:
            rows = []
            for q in queries:
                s = q + 4*lag
                if s >= frames:
                    continue
                source_valid = bool(known[s] and active[s])
                row = {'source_active': source_valid,
                       'source_nonweak': source_valid and not bool(weak[s])}
                if source_valid:
                    delta = float(f[s]-f[q]); cells = delta/hz
                    support = {o for o in offsets if abs(cells-o) < 1}
                    neighbor_support = set()
                    for tr in meta['line_tracks']:
                        if tr.get('role') == 'background_neighbor' and tr['active'][s] and not tr['unknown'][s] and not tr['boundary'][s]:
                            neighbor_support.update(o for o in offsets if abs((float(tr['f_emit_hz'][s])-f[q])/hz-o) < 1)
                    row.update(abs_delta_hz=abs(delta), covered=min(offsets) <= cells <= max(offsets),
                               cross_cell=np.floor((f[s]-origin)/hz) != np.floor((f[q]-origin)/hz),
                               neighbor_in_search=bool(neighbor_support), overlap=bool(support & neighbor_support))
                rows.append(row)
            valid_rows = [r for r in rows if r['source_active']]
            record = {'event': event, 'lag_seconds': dt*lag, 'queries': len(queries),
                      'in_time': len(rows), 'active_sources': len(valid_rows)}
            for key in ['source_active', 'source_nonweak']:
                record[key] = float(np.mean([r[key] for r in rows])) if rows else None
            for key in ['abs_delta_hz', 'covered', 'cross_cell', 'neighbor_in_search', 'overlap']:
                record[key] = float(np.mean([r[key] for r in valid_rows])) if valid_rows else None
            result.append(record)
    return result
