#!/usr/bin/env python
"""Audit unused frozen pool geometries and mask-check zero-excluding candidates."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from omegaconf import OmegaConf
from scripts.motion_evidence_anchor_masks import init_worker, one
from scripts.motion_evidence_data import dataset, digest
from src.experiments.run_artifacts import write_json_atomic


def geometry(row):
    tracks = row['tracks']
    target = next(t for t in tracks if any(t['weak']))
    f = np.asarray(target['f_emit_hz'])
    weak = np.asarray(target['weak'], bool)
    accepted, reasons = [], Counter()
    for q in np.flatnonzero(weak & (np.arange(len(weak)) % 4 == 0)):
        qf = int(np.floor(f[q]/2+.5)); anchor = 2*qf
        for lag in (4,8,16,32):
            reasons[f'{lag}/queries'] += 1
            s = q+lag
            if s+4 > len(f): reason='time_invalid'
            elif not 3 <= qf <= 124: reason='frequency_boundary'
            elif not np.asarray(target['active'])[q:q+4].all() or not np.asarray(target['active'])[s:s+4].all(): reason='inactive'
            elif any(np.asarray(target[k])[q:q+4].any() or np.asarray(target[k])[s:s+4].any() for k in ('unknown','boundary')): reason='unknown_boundary'
            elif weak[s:s+4].any(): reason='source_weak'
            else:
                same = {j for x in f[s:s+4] for j in range(-3,4) if abs((x-anchor)/2-j)<1}
                if not same: reason='outside_search'
                else:
                    other=set(); collision=False
                    for tr in tracks:
                        if tr is target: continue
                        tf=np.asarray(tr['f_emit_hz']); own=np.asarray(tr['active'])|np.asarray(tr['unknown'])|np.asarray(tr['boundary'])
                        collision |= bool(np.any(own[q:q+4] & (np.floor(tf[q:q+4]/2+.5)==qf)))
                        other.update(j for t in range(s,s+4) if own[t] for j in range(-3,4) if abs((tf[t]-anchor)/2-j)<1)
                    if collision: reason='query_collision'
                    elif same & other: reason='source_overlap'
                    else:
                        reason='eligible'
                        accepted.append({'q_frame':int(q),'lag_seconds':lag,'delta_hz':float(f[s]-f[q]),
                          'query_anchor_hz':anchor,'query_cell':qf,'source_cell':int(np.floor(f[s]/2)),
                          'source_relative_anchor_cells':float((f[s]-anchor)/2),'same_support':sorted(same)})
            reasons[f'{lag}/{reason}'] += 1
    return accepted, reasons


def main(root, out):
    pool=root/'diagnostic_pool_v1'; old=root/'diagnostic_v1'
    selected=json.loads((pool/'selected.json').read_text()); excluded={r['pair_id'] for r in selected}
    previous={r['pair_id']:r['eligible'] for r in json.loads((pool/'anchor_audit_v2.json').read_text())['rows']}
    assert len(excluded)==len(previous)==360
    for path,name in ((ROOT/'src/data/preprocess/spec_augment.py','spec_augment.py'),
                      (ROOT/'src/data/module/simulate_line_dataset.py','simulate_line_dataset.py'),
                      (ROOT/'scripts/motion_evidence_data.py','motion_evidence_data.py')):
        assert digest(path)==digest(old/'source'/name)
    out.mkdir(exist_ok=False)
    plan={'rule':'all remaining 1080 pool pairs, metadata geometry only; zero absent from same support; existing strict rules and exact C valid-mask check',
          'geometry_sha256':digest(pool/'geometry.jsonl.gz'),'selected_sha256':digest(pool/'selected.json'),
          'prior_anchor_sha256':digest(pool/'anchor_audit_v2.json'), 'generator_config_sha256':digest(old/'baseline_resolved_config.yaml'),
          'new_model_forwards':0,'workers':2,'DO_NOT_RELAUNCH':True}
    write_json_atomic(str(out/'plan.json'),plan)
    t=time.time();reasons=Counter();candidates=[];rows=0;prior_checked=0
    with gzip.open(pool/'geometry.jsonl.gz','rt') as f:
        for index,line in enumerate(f):
            row=json.loads(line); rows+=1; accepted,counts=geometry(row);pid=row['pair_id']
            if pid in excluded:
                assert accepted==previous[pid],f'prior audit mismatch {pid}'
                prior_checked+=1;continue
            reasons.update(counts)
            eligible=[e for e in accepted if 0 not in e['same_support']]
            if eligible:candidates.append((index,{'pair_id':pid,'eligible':eligible}))
    assert rows==1440 and prior_checked==360
    cfg=old/'baseline_resolved_config.yaml'
    descriptor_dataset=dataset(OmegaConf.load(cfg),'test',7200,'mixed')
    with ProcessPoolExecutor(max_workers=2,initializer=init_worker,initargs=(str(cfg),)) as pool_executor:
        checked=list(pool_executor.map(one,candidates,chunksize=2))
    manifest=[];mask_rejected=0
    for (index,candidate),valid in zip(candidates,checked):
        assert valid['pair_id']==candidate['pair_id']
        mask_rejected+=len(candidate['eligible'])-len(valid['eligible'])
        if valid['eligible']:
            desc=descriptor_dataset.v4_sample_descriptor(index*5)
            assert desc['pair_id']==candidate['pair_id']
            manifest.append({'pool_index':index,'pair_id':candidate['pair_id'],'scene_seed':desc['scene_seed'],
                             'eligible':valid['eligible']})
    lags={}
    for lag in (4,8,16,32):
        lag_rows=[(r,e) for r in manifest for e in r['eligible'] if e['lag_seconds']==lag]
        lags[str(lag)]={'queries':len(lag_rows),'pairs':len({r['pair_id'] for r,e in lag_rows}),
          'rising_pairs':len({r['pair_id'] for r,e in lag_rows if e['delta_hz']>0}),
          'falling_pairs':len({r['pair_id'] for r,e in lag_rows if e['delta_hz']<0}),
          'static_pairs':len({r['pair_id'] for r,e in lag_rows if e['delta_hz']==0}),
          'rising_queries':sum(e['delta_hz']>0 for r,e in lag_rows),
          'falling_queries':sum(e['delta_hz']<0 for r,e in lag_rows)}
    result={'remaining_pairs':1080,'geometry_candidate_pairs':len(candidates),
      'geometry_candidate_queries':sum(len(r['eligible']) for i,r in candidates),
      'actual_mask_rejected_queries':mask_rejected,'eligible_pairs':len(manifest),
      'eligible_query_lags':sum(len(r['eligible']) for r in manifest),'by_lag':lags,
      'exclusive_filter_counts':dict(sorted(reasons.items())),'rows':manifest,'elapsed_seconds':time.time()-t,
      'limitations':'geometry, source activity and C mask only; no physical V attribution; pair counts across lag and direction may overlap'}
    write_json_atomic(str(out/'complete.json'),result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','exclusive_filter_counts')},indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
