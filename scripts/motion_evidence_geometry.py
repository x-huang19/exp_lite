#!/usr/bin/env python
"""Recover compact truth trajectories and audit independent usable sources."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.motion_evidence_data import dataset, digest
from scripts.trajectory_mechanism_check import support
from src.experiments.run_artifacts import write_json_atomic
from src.loss.trajectory_correlation_loss import is_target_track,target_track

DATASET=None


def init_worker(cfg, count=1800):
    global DATASET
    torch.set_num_threads(1);DATASET=dataset(OmegaConf.load(cfg),'test',count,'mixed')


def one(index):
    sample=DATASET[index*5+2];meta=sample.metadata;target=target_track(meta)
    f=np.asarray(target['f_emit_hz'],float);weak=np.asarray(target['weak'],bool);valid=sample.valid_mask[0].numpy()>.5
    counts=Counter();eligible=[]
    for cell in np.unique(np.flatnonzero(weak)//4):
        qt=int(cell);q=4*qt+2;qa=slice(qt*4,(qt+1)*4)
        if q>=256 or not weak[q]:continue
        qf=int(np.floor(f[q]/2));counts['weak_center']+=1
        for lag in (1,2,4,8):
            counts['queries']+=1;st=qt+lag;s=4*st+2
            if st>=64:counts['time_invalid']+=1;continue
            if not 3<=qf<=124:counts['frequency_boundary']+=1;continue
            sa=slice(st*4,(st+1)*4)
            if not np.asarray(target['active'])[qa].all() or not np.asarray(target['active'])[sa].all():counts['mixed_or_inactive']+=1;continue
            if np.asarray(target['unknown'])[qa].any() or np.asarray(target['unknown'])[sa].any() or np.asarray(target['boundary'])[qa].any() or np.asarray(target['boundary'])[sa].any():counts['unknown_boundary']+=1;continue
            if not valid[qa,2*qf:2*qf+2].all():counts['invalid_mask']+=1;continue
            if np.asarray(target['weak'])[sa].any():counts['source_still_weak']+=1;continue
            same=set()
            for freq in f[sa]:same |= support((freq-f[q]))
            if not same:counts['outside_search']+=1;continue
            neighbor=set();others=set();ambiguous_query=False
            for tr in meta['line_tracks']:
                if is_target_track(tr,meta):continue
                tf=np.asarray(tr['f_emit_hz'],float);active=np.asarray(tr['active'],bool);unknown=np.asarray(tr['unknown'],bool);boundary=np.asarray(tr['boundary'],bool)
                own=active|unknown|boundary
                if np.any(own[qa] & (np.floor(tf[qa]/2).astype(int)==qf)):ambiguous_query=True
                for t in range(st*4,(st+1)*4):
                    if own[t]:
                        if tr['role']=='background_neighbor':neighbor |= support(tf[t]-f[q])
                        else:others |= support(tf[t]-f[q])
            if ambiguous_query:counts['query_collision']+=1;continue
            if not neighbor:counts['neighbor_unavailable']+=1;continue
            if same&(neighbor|others) or neighbor&others:counts['source_overlap']+=1;continue
            counts['strict_nonweak']+=1
            eligible.append({'query_frame':q,'lag_seconds':lag*4,'delta_hz':float(f[s]-f[q]),
                             'source_nonweak':True,'same_support':sorted(same),'neighbor_support':sorted(neighbor)})
    tracks=[]
    for tr in meta['line_tracks']:
        tracks.append({'component_id':tr['component_id'],'role':tr['role'],
          **{k:np.asarray(tr[k]).tolist() for k in ('f_emit_hz','active','weak','true_off','unknown','boundary')}})
    return {'pair_id':meta['pair_id'],'fade_start':int(meta['fade_start_frame']),'fade_frames':int(meta['fade_frames']),
            'background_id':meta['background_recording_id'],'counts':dict(counts),'eligible':eligible,'tracks':tracks}


def main(out):
    assert (out/'data_complete.json').exists();start=time.time();destination=out/'line_trajectories.jsonl.gz'
    if destination.exists():raise FileExistsError(destination)
    expected=out/'source'
    for source,snapshot in ((ROOT/'src/data/preprocess/spec_augment.py',expected/'spec_augment.py'),
      (ROOT/'src/data/module/simulate_line_dataset.py',expected/'simulate_line_dataset.py'),
      (ROOT/'scripts/motion_evidence_data.py',expected/'motion_evidence_data.py')):
        assert digest(source)==digest(snapshot),f'data source changed: {source}'
    with ProcessPoolExecutor(max_workers=2,initializer=init_worker,initargs=(str(out/'baseline_resolved_config.yaml'),)) as pool:
        rows=list(pool.map(one,range(360),chunksize=2))
    assert len({r['pair_id'] for r in rows})==360
    with gzip.open(destination,'xt') as f:
        for row in rows:f.write(json.dumps(row,separators=(',',':'))+'\n')
    totals=Counter()
    for r in rows:totals.update(r['counts'])
    perlag={str(lag):{'pairs':sum(any(x['lag_seconds']==lag for x in r['eligible']) for r in rows),
                      'query_lags':sum(sum(x['lag_seconds']==lag for x in r['eligible']) for r in rows)} for lag in (4,8,16,32)}
    result={'pairs':360,'strict_nonweak_source_pairs':sum(bool(r['eligible']) for r in rows),
      'strict_nonweak_query_lags':sum(len(r['eligible']) for r in rows),'per_lag':perlag,'reasons':dict(totals),
      'seconds':time.time()-start,'trajectories':str(destination),'source_snapshot_verified':True,
      'rule':'weak query center; full 4-frame source known, active and nonweak; query ownership and all source supports unambiguous; all frequency offsets legal',
      'interpretation':'source nonweak is an amplitude-state proxy, not a learned feature-quality measurement; disjoint support is geometric'}
    write_json_atomic(str(out/'source_geometry.json'),result);print(json.dumps(result,indent=2))


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
