#!/usr/bin/env python
"""Count zero-excluding source geometry using frozen trajectories and masks."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main(root, output):
    selected_path = root/'selected.json'
    geometry_path = root/'geometry.jsonl.gz'
    anchor_path = root/'anchor_audit_v2.json'
    mask_path = root/'anchor_masks_complete.json'
    selected = json.loads(selected_path.read_text())
    wanted = {r['pair_id'] for r in selected}
    original = json.loads(anchor_path.read_text())
    masked = json.loads(mask_path.read_text())
    assert len(wanted) == len(selected) == 360
    counters = {str(lag): Counter() for lag in (4, 8, 16, 32)}
    independent = {str(lag): defaultdict(set) for lag in (4, 8, 16, 32)}
    accepted = defaultdict(list)
    rows_seen = set()
    with gzip.open(geometry_path, 'rt') as f:
        for line in f:
            row = json.loads(line)
            pid = row['pair_id']
            if pid not in wanted:
                continue
            assert pid not in rows_seen
            rows_seen.add(pid)
            tracks = row['tracks']
            target = next(t for t in tracks if any(t['weak']))
            freq = np.asarray(target['f_emit_hz'])
            weak = np.asarray(target['weak'], dtype=bool)
            for q in np.flatnonzero(weak & (np.arange(len(weak)) % 4 == 0)):
                qf = int(np.floor(freq[q]/2 + .5))
                anchor = 2*qf
                for lag in (4, 8, 16, 32):
                    c = counters[str(lag)]
                    s = q + lag
                    c['all_query_lags'] += 1
                    time_bad = s+4 > len(freq)
                    frequency_bad = not 3 <= qf <= 124
                    c['time_outside'] += int(time_bad)
                    c['frequency_not_full_support'] += int(frequency_bad)
                    c['time_or_frequency_boundary'] += int(time_bad or frequency_bad)
                    if time_bad:
                        c['exclusive_time_invalid'] += 1
                        continue
                    if frequency_bad:
                        c['exclusive_frequency_boundary'] += 1
                        continue
                    qa, sa = slice(q,q+4), slice(s,s+4)
                    if not np.asarray(target['active'])[qa].all() or not np.asarray(target['active'])[sa].all():
                        c['exclusive_inactive'] += 1
                        continue
                    if any(np.asarray(target[k])[qa].any() or np.asarray(target[k])[sa].any() for k in ('unknown','boundary')):
                        c['exclusive_unknown_boundary'] += 1
                        continue
                    if weak[sa].any():
                        c['exclusive_source_weak'] += 1
                        continue
                    same = {j for f0 in freq[sa] for j in range(-3,4) if abs((f0-anchor)/2-j)<1}
                    if not same:
                        c['exclusive_outside_search'] += 1
                        continue
                    if 0 not in same:
                        c['zero_excluded_before_collision_overlap'] += 1
                        independent[str(lag)]['zero_before_collision_overlap'].add(pid)
                    other = set()
                    collision = False
                    for tr in tracks:
                        if tr is target:
                            continue
                        tf = np.asarray(tr['f_emit_hz'])
                        own = np.asarray(tr['active']) | np.asarray(tr['unknown']) | np.asarray(tr['boundary'])
                        if np.any(own[qa] & (np.floor(tf[qa]/2+.5) == qf)):
                            collision = True
                        other.update(j for t in range(s,s+4) if own[t] for j in range(-3,4)
                                     if abs((tf[t]-anchor)/2-j)<1)
                    if collision:
                        c['exclusive_query_collision'] += 1
                        if 0 not in same: c['zero_excluded_collision'] += 1
                        continue
                    if same & other:
                        c['exclusive_source_overlap'] += 1
                        if 0 not in same: c['zero_excluded_overlap'] += 1
                        continue
                    c['exclusive_eligible_geometry'] += 1
                    if 0 not in same:
                        c['zero_excluded_geometry'] += 1
                    accepted[pid].append({'q_frame': int(q), 'lag_seconds': lag, 'query_cell': qf,
                                          'same_support': sorted(same)})
    assert rows_seen == wanted
    original_by_id = {r['pair_id']: r['eligible'] for r in original['rows']}
    masked_by_id = {r['pair_id']: r['eligible'] for r in masked['rows']}
    def key(e):
        return (e['q_frame'],e['lag_seconds'],e['query_cell'],tuple(e['same_support']))
    for pid in wanted:
        assert {key(e) for e in accepted[pid]} == {key(e) for e in original_by_id[pid]}
        assert {key(e) for e in masked_by_id[pid]} <= {key(e) for e in original_by_id[pid]}
    masked_zero = []
    geometry_zero = 0
    for pid in wanted:
        geometry_zero += sum(0 not in e['same_support'] for e in original_by_id[pid])
        for e in masked_by_id[pid]:
            if 0 not in e['same_support']:
                masked_zero.append({'pair_id':pid, **e})
                counters[str(e['lag_seconds'])]['zero_excluded_masked'] += 1
                independent[str(e['lag_seconds'])]['zero_excluded_masked'].add(pid)
    for lag, c in counters.items():
        c['eligible_masked'] = sum(e['lag_seconds']==int(lag) for r in masked['rows'] for e in r['eligible'])
        independent[lag]['eligible_masked'] = {r['pair_id'] for r in masked['rows']
                                                if any(e['lag_seconds']==int(lag) for e in r['eligible'])}
    pair_ids = sorted({r['pair_id'] for r in masked_zero})
    result = {'selected_pairs':len(wanted),'geometry_query_lags':sum(c['all_query_lags'] for c in counters.values()),
              'strict_masked_query_lags':sum(c['eligible_masked'] for c in counters.values()),
              'strict_masked_pairs':sum(bool(r['eligible']) for r in masked['rows']),
              'zero_excluded_geometry_query_lags':geometry_zero,'zero_excluded_masked_query_lags':len(masked_zero),
              'zero_excluded_masked_pairs':len(pair_ids),'zero_excluded_pair_ids':pair_ids,
              'by_lag':{lag:{**dict(c), 'independent_pairs':{k:len(v) for k,v in independent[lag].items()}}
                        for lag,c in counters.items()},
              'zero_excluded_rows':sorted(masked_zero,key=lambda r:(r['pair_id'],r['q_frame'],r['lag_seconds'])),
              'source_sha256':{str(p):sha(p) for p in (selected_path,geometry_path,anchor_path,mask_path)},
              'notes':['bounds use nominal L3 anchors and full seven-offset support',
                       'exclusive reasons follow original ordered filters; independent boundary flags overlap',
                       'mask check from existing C-variant audit, not a new data or model run',
                       'source supports are geometric and do not establish physical feature purity',
                       'selected test pool is stratified and does not estimate natural prevalence']}
    assert not output.exists()
    output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('zero_excluded_rows','source_sha256')},indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
