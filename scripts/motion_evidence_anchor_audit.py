#!/usr/bin/env python
"""Check locked events against nominal feature anchors using saved truth only."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
import numpy as np


def main(root):
    selected=json.loads((root/'selected.json').read_text())
    wanted={r['pair_id'] for r in selected}
    rows=[]
    with gzip.open(root/'geometry.jsonl.gz','rt') as f:
        for line in f:
            row=json.loads(line)
            if row['pair_id'] in wanted:rows.append(row)
    assert len(rows)==len(wanted)==360
    counts=Counter();pairs=set();larger=set();lags=Counter();perpair=[]
    for row in rows:
        tracks=row['tracks'];target=next(t for t in tracks if any(t['weak']))
        f=np.asarray(target['f_emit_hz']);weak=np.asarray(target['weak'],bool)
        eligible=[]
        for q in np.flatnonzero(weak & (np.arange(256)%4==0)):
            qa=slice(q,q+4);qf=int(np.floor(f[q]/2+.5));anchor=2*qf
            for lag in (4,8,16,32):
                counts['queries']+=1;s=q+lag
                if s+4>256:counts['time_invalid']+=1;continue
                if not 3<=qf<=124:counts['frequency_boundary']+=1;continue
                sa=slice(s,s+4)
                if not np.asarray(target['active'])[qa].all() or not np.asarray(target['active'])[sa].all():counts['inactive']+=1;continue
                if any(np.asarray(target[k])[qa].any() or np.asarray(target[k])[sa].any() for k in ('unknown','boundary')):counts['unknown_boundary']+=1;continue
                if np.asarray(target['weak'])[sa].any():counts['source_weak']+=1;continue
                same={j for x in f[sa] for j in range(-3,4) if abs((x-anchor)/2-j)<1}
                if not same:counts['outside_search']+=1;continue
                others=set();collision=False
                for tr in tracks:
                    if tr is target:continue
                    tf=np.asarray(tr['f_emit_hz']);own=np.asarray(tr['active'])|np.asarray(tr['unknown'])|np.asarray(tr['boundary'])
                    if np.any(own[qa] & (np.floor(tf[qa]/2+.5)==qf)):collision=True
                    others.update(j for t in range(s,s+4) if own[t] for j in range(-3,4) if abs((tf[t]-anchor)/2-j)<1)
                if collision:counts['query_collision']+=1;continue
                if same&others:counts['source_overlap']+=1;continue
                delta=float(f[s]-f[q]);counts['eligible']+=1;lags[lag]+=1;pairs.add(row['pair_id'])
                if abs(delta)>=1:larger.add(row['pair_id'])
                eligible.append({'q_frame':int(q),'lag_seconds':lag,'delta_hz':delta,'query_anchor_hz':anchor,
                                 'query_cell':qf,'source_cell':int(np.floor(f[s]/2)),
                                 'source_relative_anchor_cells':float((f[s]-anchor)/2),'same_support':sorted(same)})
        perpair.append({'pair_id':row['pair_id'],'eligible':eligible})
    result={'pairs':len(rows),'eligible_pairs_upper_bound':len(pairs),'larger_displacement_pairs_upper_bound':len(larger),
            'eligible_by_lag':dict(lags),'counts':dict(counts),'rows':perpair,
            'limitations':'nominal stride anchors t=4q and f=2k; no saved valid masks checked here, so counts are upper bounds; receptive fields and feature identity are not established'}
    with (root/'anchor_audit_v2.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
