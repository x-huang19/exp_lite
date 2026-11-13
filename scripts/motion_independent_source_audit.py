#!/usr/bin/env python
"""Render frozen paired scenes and audit source truth without model inference."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.motion_evidence_data import dataset
from src.loss.trajectory_correlation_loss import target_track

DS = None


def init(config, seed):
    global DS
    torch.set_num_threads(1)
    DS = dataset(OmegaConf.load(config), 'test', 1800, 'mixed')
    DS.simulation['test_seed'] = seed


def evaluate(item):
    index, descriptor = item
    try:
        samples = {v: DS[index * 5 + j] for j, v in enumerate(('A', 'B', 'C', 'D', 'H0'))}
        meta = {v: s.metadata for v, s in samples.items()}
        assert all(m['pair_id'] == descriptor['pair_id'] and m['scene_seed'] == descriptor['scene_seed'] for m in meta.values())
        assert len({m['background_recording_id'] for m in meta.values()}) == 1
        assert max(m['background_power'] for m in meta.values()) - min(m['background_power'] for m in meta.values()) < 1e-7
        assert meta['C']['motion_evidence']['background_type'] == descriptor['background_type']
        targets = {v: target_track(meta[v]) for v in ('A', 'B', 'C', 'D')}
        c, d = targets['C'], targets['D']
        f, weak = np.asarray(c['f_emit_hz']), np.asarray(c['weak'], dtype=bool)
        off = np.asarray(d['true_off'], dtype=bool)
        assert weak.any() and np.array_equal(weak, off)
        assert all(np.array_equal(f, targets[v]['f_emit_hz']) for v in ('A', 'B', 'D'))
        assert np.asarray(c['active'])[weak].all() and (np.asarray(c['amplitude'])[weak] > 0).all()
        assert not np.asarray(d['active'])[off].any() and (np.asarray(d['amplitude'])[off] == 0).all()
        assert not meta['H0']['line_tracks'] and not samples['H0'].ground_truth.any()
        neighbor = next(t for t in meta['C']['line_tracks'] if t['role'] == 'background_neighbor')
        gap = np.abs(np.asarray(neighbor['f_emit_hz']) - f)[weak]
        ratio = 20 * np.log10(np.asarray(neighbor['amplitude'])[weak] / np.asarray(c['amplitude'])[weak])
        lag_rows = {}
        for lag in (4, 8, 16, 32):
            q = np.flatnonzero(weak & (np.arange(256) + lag < 256))
            valid = np.asarray(c['active'])[q + lag] & ~np.asarray(c['unknown'])[q + lag] & ~np.asarray(c['boundary'])[q + lag]
            q = q[valid]
            delta = np.abs(f[q + lag] - f[q])
            lag_rows[str(lag)] = {'frames': len(q), 'abs_delta_hz': delta.tolist()}
        # Exact geometric/validity rules used by the existing L3 anchor audit.
        strict = {str(lag): {'query_lags': 0, 'zero_supported': 0} for lag in (4, 8, 16, 32)}
        valid_mask = samples['C'].valid_mask[0].numpy() > .5
        for q in np.flatnonzero(weak & (np.arange(256) % 4 == 0)):
            qf = int(np.floor(f[q] / 2 + .5)); anchor = 2 * qf
            for lag in (4, 8, 16, 32):
                s = q + lag
                if s + 4 > 256 or not 3 <= qf <= 124:
                    continue
                qa, sa = slice(q, q + 4), slice(s, s + 4)
                if not np.asarray(c['active'])[qa].all() or not np.asarray(c['active'])[sa].all():
                    continue
                if any(np.asarray(c[k])[qa].any() or np.asarray(c[k])[sa].any() for k in ('unknown', 'boundary')) or weak[sa].any():
                    continue
                sf = int(np.floor(f[s] / 2))
                if not 0 <= sf < 128 or not valid_mask[qa, 2*qf:2*qf+2].all() or not valid_mask[sa, 2*sf:2*sf+2].all():
                    continue
                same = {j for freq in f[sa] for j in range(-3, 4) if abs((freq-anchor)/2-j) < 1}
                if not same:
                    continue
                other, collision = set(), False
                for t in meta['C']['line_tracks']:
                    if t is c:
                        continue
                    tf = np.asarray(t['f_emit_hz']); own = np.asarray(t['active']) | np.asarray(t['unknown']) | np.asarray(t['boundary'])
                    collision |= bool(np.any(own[qa] & (np.floor(tf[qa]/2+.5) == qf)))
                    other.update(j for frame in range(s, s+4) if own[frame] for j in range(-3, 4) if abs((tf[frame]-anchor)/2-j) < 1)
                if collision or same & other:
                    continue
                strict[str(lag)]['query_lags'] += 1
                strict[str(lag)]['zero_supported'] += int(0 in same)
        max32 = float(np.max(np.abs(f[32:] - f[:-32])))
        movement = 'stable' if max32 < .25 else 'small' if max32 < 1 else 'more_motion'
        motion = meta['C']['motion_evidence']
        return {'pair_id': descriptor['pair_id'], 'state': 'ok', 'background': descriptor['background_type'],
                'movement': movement, 'max_32s_delta_hz': max32, 'weak_frames': int(weak.sum()),
                'off_frames': int(off.sum()), 'off_boundary_frames': int(np.asarray(d['boundary']).sum()),
                'gap_min_hz': float(gap.min()), 'gap_mean_hz': float(gap.mean()),
                'neighbor_minus_weak_db_mean': float(ratio.mean()), 'lag': lag_rows, 'strict': strict,
                'scene_attempts': int(meta['C']['scene_attempts']), 'motion': motion}
    except Exception:
        return {'pair_id': descriptor['pair_id'], 'state': 'failed', 'error': traceback.format_exc(limit=8)}


def main(root):
    manifest = root/'manifest.json'
    spec = json.loads(manifest.read_text())
    assert spec['state'] == 'frozen_descriptors_not_rendered' and len(spec['rows']) == 360
    with ProcessPoolExecutor(max_workers=2, initializer=init,
                             initargs=(str(ROOT/'runs/motion_correspondence_20261104/diagnostic_v1/baseline_resolved_config.yaml'), spec['base_seed'])) as pool:
        rows = list(pool.map(evaluate, enumerate(spec['rows']), chunksize=2))
    assert len(rows) == 360 and len({r['pair_id'] for r in rows}) == 360
    ok = [r for r in rows if r['state'] == 'ok']
    requests = sum(r['motion']['transition_requested'] for r in ok)
    applied = sum(r['motion']['transition_applied'] for r in ok)
    result = {'requested_pairs': 360, 'successful_pairs': len(ok), 'failed_pairs': 360-len(ok),
              'verified_variants': 5*len(ok), 'movement': dict(Counter(r['movement'] for r in ok)),
              'background': dict(Counter(r['background'] for r in ok)),
              'transition_requested': requests, 'transition_applied': applied,
              'strict_by_lag': {str(l): {'query_lags': sum(r['strict'][str(l)]['query_lags'] for r in ok),
                                        'zero_supported': sum(r['strict'][str(l)]['zero_supported'] for r in ok)} for l in (4,8,16,32)},
              'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(), 'rows': rows}
    output = root/'source_audit.json'; temp = root/'source_audit.json.tmp'
    with temp.open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.link(temp, output); temp.unlink()
    print(json.dumps({k:v for k,v in result.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
