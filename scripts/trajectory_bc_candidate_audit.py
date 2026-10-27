#!/usr/bin/env python
"""Matched-fixed validation B/C counterfactual audit; cached logits only."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scripts.trajectory_line_balance_diagnose import peaks
from src.loss.trajectory_correlation_loss import is_target_track
from src.metrics.paired_scene_evaluator import _match, _runs

BASE = ROOT / 'runs/trajectory_feasibility_20261023/readout_training/evaluation_20261024/fixed'
OUT = ROOT / 'runs/trajectory_feasibility_20261023/readout_training/bc_candidate_audit_20261027'
FIELDS = ('seed', 'scene_seed', 'noise_seed', 'snr_seed', 'requested_snr_db',
          'fade_start_frame', 'fade_end_frame', 'fade_db', 'background_recording_id',
          'background_power', 'noise_power', 'target_component_id', 'frequency_origin_hz',
          'frequency_resolution_hz', 'background_boost_db')
TRACK_FIELDS = ('f_emit_hz', 'amplitude', 'base_amplitude', 'fade_gain', 'active',
                'weak', 'true_off', 'unknown', 'boundary')


def matching(prob, meta, t, threshold):
    tracks = [x for x in meta['line_tracks'] if x['active'][t] and not x['unknown'][t] and not x['boundary'][t]]
    target = next(i for i, x in enumerate(tracks) if is_target_track(x, meta))
    neighbor = next((i for i, x in enumerate(tracks) if x['role'] == 'background_neighbor'), None)
    origin = float(meta['frequency_origin_hz'])
    detections = _runs(prob, threshold)
    physical = [dict(d, center=d['center'] + origin) for d in detections]
    truth = [float(x['f_emit_hz'][t]) for x in tracks]
    assigned = _match(truth, physical, 2.)
    return tracks, target, neighbor, truth, physical, assigned


def main():
    torch.set_num_threads(2)
    threshold = json.loads((BASE / 'threshold.json').read_text())['threshold']
    assert threshold == .7927
    OUT.mkdir(exist_ok=False)
    protocol = {'scope': 'all existing matched-fixed validation B/C caches; no forwards',
        'threshold': threshold, 'global_matching_hz': 2., 'local_window_hz': 1.,
        'local_peaks': 'existing plateau-aware local maxima; no prominence cut',
        'ambiguous': 'overlapping discrete local windows, invalid or truncated windows, or other active line in either window',
        'bootstrap': '120 pair resamples, 10000 repetitions, seed 20261026, percentile 95%',
        'background': 'paired seed/metadata evidence; no clean component arrays available',
        'decision': 'compare separable eligible frames and all pairs; no threshold sweep'}
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    pairs = defaultdict(dict)
    for path in sorted((BASE / 'cache/validation').glob('*.pt')):
        batch = torch.load(path, map_location='cpu')
        for i, m in enumerate(batch['metadata']):
            if m['variant'] in ('B', 'C'):
                assert m['variant'] not in pairs[m['pair_id']]
                pairs[m['pair_id']][m['variant']] = (m, batch['valid_mask'][i], batch['seg'][i, 0])
    assert len(pairs) == 120 and all(set(v) == {'B', 'C'} for v in pairs.values())
    rows, checks = [], []
    for pid, pair in pairs.items():
        b, bv, bs = pair['B']; c, cv, cs = pair['C']
        differences = [k for k in FIELDS if b.get(k) != c.get(k)]
        bt = next(x for x in b['line_tracks'] if is_target_track(x, b))
        ct = next(x for x in c['line_tracks'] if is_target_track(x, c))
        differences += ['target.'+k for k in TRACK_FIELDS if not np.array_equal(bt[k], ct[k])]
        btracks = {x['component_id']: x for x in b['line_tracks']}
        ctracks = {x['component_id']: x for x in c['line_tracks'] if x['role'] != 'background_neighbor'}
        if set(btracks) != set(ctracks): differences.append('base_component_ids')
        else:
            for idx in btracks:
                for field in TRACK_FIELDS:
                    if not np.array_equal(btracks[idx][field], ctracks[idx][field]):
                        differences.append(f'component.{idx}.{field}')
        if not torch.equal(bv, cv): differences.append('valid_mask')
        checks.append({'pair_id': pid, 'differences': differences})
        if differences: continue
        for t in np.flatnonzero(np.asarray(bt['weak'], dtype=bool)):
            if not (bt['active'][t] and not bt['unknown'][t] and not bt['boundary'][t]): continue
            pb, pc = bs[t].sigmoid(), cs[t].sigmoid()
            _, bi, _, _, _, bm = matching(pb, b, t, threshold)
            tracks, ti, ni, truth, det, cm = matching(pc, c, t, threshold)
            if ni is None: continue
            f, n = truth[ti], truth[ni]
            origin = float(c['frequency_origin_hz']); resolution = float(c['frequency_resolution_hz'])
            assert resolution == 1.
            grid = np.arange(pc.numel()) * resolution + origin
            tw = np.flatnonzero(np.abs(grid-f) <= 1.)
            nw = np.flatnonzero(np.abs(grid-n) <= 1.)
            reasons = []
            if not len(tw) or not len(nw) or min(f,n)-1 < grid[0] or max(f,n)+1 > grid[-1]: reasons.append('truncated')
            if np.intersect1d(tw, nw).size: reasons.append('overlap')
            if not bool(torch.all(cv[0,t,torch.as_tensor(np.union1d(tw,nw))] > .5)): reasons.append('invalid')
            if any(i not in (ti,ni) and (abs(q-f) <= 1 or abs(q-n) <= 1) for i,q in enumerate(truth)): reasons.append('other_line')
            pk = peaks(pc.numpy())
            shape = _match([f,n], [{'center':i+origin} for i in pk], 1.)
            above = _match([f,n], [{'center':i+origin} for i in pk if pc[i] > threshold], 1.)
            ambiguous_candidates = [d['center'] for d in det if abs(d['center']-f)<=2 and abs(d['center']-n)<=2]
            assigned_target = det[cm[ti]]['center'] if ti in cm else None
            rows.append({'pair_id':pid, 'frame':int(t), 'B_hit':bi in bm, 'C_hit':ti in cm,
                'C_neighbor_hit':ni in cm, 'C_both':ti in cm and ni in cm,
                'local_shape_two':len(shape)==2, 'local_above_two':len(above)==2,
                'target_shape':0 in shape, 'neighbor_shape':1 in shape,
                'target_above':0 in above, 'neighbor_above':1 in above,
                'shared_2hz_candidate':bool(ambiguous_candidates),
                'assigned_target_shared_2hz':assigned_target is not None and abs(assigned_target-n)<=2,
                'reasons':reasons, 'separation_hz':abs(f-n)})
    assert rows
    groups = defaultdict(list)
    for row in rows: groups[row['pair_id']].append(row)
    categories = Counter((int(r['B_hit']), int(r['C_hit'])) for r in rows)
    fields = ['B_hit','C_hit','C_neighbor_hit','C_both','local_shape_two','local_above_two',
              'target_shape','neighbor_shape','target_above','neighbor_above','shared_2hz_candidate','assigned_target_shared_2hz']
    def summary(selected):
        by = defaultdict(list)
        for row in selected: by[row['pair_id']].append(row)
        result = {'frames':len(selected), 'pairs':len(by)}
        for field in fields:
            result[field] = {'frames':sum(r[field] for r in selected),
                'pair_mean':float(np.mean([np.mean([r[field] for r in group]) for group in by.values()])) if by else None}
        return result
    per_pair = [np.mean([int(r['C_hit'])-int(r['B_hit']) for r in g]) for g in groups.values()]
    rng = np.random.default_rng(20261026)
    bootstrap = np.mean(np.asarray(per_pair)[rng.integers(0,len(per_pair),(10000,len(per_pair)))],axis=1)
    result = {'protocol':protocol, 'pair_checks':checks, 'pair_failures':sum(bool(x['differences']) for x in checks),
        'all':summary(rows), 'separable':summary([r for r in rows if not r['reasons']]),
        'ambiguous':summary([r for r in rows if r['reasons']]),
        'ambiguity_reasons':dict(Counter(reason for r in rows for reason in r['reasons'])),
        'transition_frames':{f'B{k[0]}_C{k[1]}':v for k,v in categories.items()},
        'transition_pair_means':{f'B{b}_C{c}':float(np.mean([np.mean([r['B_hit']==bool(b) and r['C_hit']==bool(c) for r in g]) for g in groups.values()])) for b in (0,1) for c in (0,1)},
        'C_minus_B_pair_mean':float(np.mean(per_pair)), 'C_minus_B_pair_ci95':np.quantile(bootstrap,[.025,.975]).tolist(),
        'rows':rows}
    (OUT / 'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','pair_checks')}))


if __name__ == '__main__': main()
