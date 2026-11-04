#!/usr/bin/env python
"""Validate saved anchor queries against the actual regenerated C masks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.motion_evidence_data import dataset,digest
from src.experiments.run_artifacts import write_json_atomic
DATASET=None


def init_worker(cfg):
    global DATASET
    torch.set_num_threads(1);DATASET=dataset(OmegaConf.load(cfg),'test',7200,'mixed')


def one(item):
    index,row=item;sample=DATASET[index*5+2]
    assert sample.metadata['pair_id']==row['pair_id']
    valid=sample.valid_mask[0].numpy()>.5;kept=[]
    for e in row['eligible']:
        q=e['q_frame'];s=q+e['lag_seconds'];qf=e['query_cell'];sf=e['source_cell']
        if 0<=sf<128 and valid[q:q+4,2*qf:2*qf+2].all() and valid[s:s+4,2*sf:2*sf+2].all():kept.append(e)
    return {'pair_id':row['pair_id'],'eligible':kept}


def main(root):
    old=root/'diagnostic_v1';out=root/'diagnostic_pool_v1'
    for path,name in ((ROOT/'src/data/preprocess/spec_augment.py','spec_augment.py'),(ROOT/'src/data/module/simulate_line_dataset.py','simulate_line_dataset.py'),(ROOT/'scripts/motion_evidence_data.py','motion_evidence_data.py')):
        assert digest(path)==digest(old/'source'/name)
    sel=json.loads((out/'selected.json').read_text());rows=json.loads((out/'anchor_audit_v2.json').read_text())['rows']
    ids={r['pair_id']:r['pool_index'] for r in sel};assert len(ids)==len(rows)==360
    write_json_atomic(str(out/'anchor_masks_plan.json'),{'input_sha256':digest(out/'anchor_audit_v2.json'),
      'reason':'nominal feature anchor correction requires checking the new query/source mask coordinates',
      'new_C_forwards':0,'regenerated_C_samples':360,'workers':2,'DO_NOT_RELAUNCH':True})
    t=time.time()
    with ProcessPoolExecutor(max_workers=2,initializer=init_worker,initargs=(str(old/'baseline_resolved_config.yaml'),)) as pool:
        result=list(pool.map(one,[(ids[r['pair_id']],r) for r in rows],chunksize=2))
    lags=Counter(e['lag_seconds'] for r in result for e in r['eligible'])
    summary={'pairs':360,'eligible_pairs':sum(bool(r['eligible']) for r in result),
      'larger_displacement_pairs':sum(any(abs(e['delta_hz'])>=1 for e in r['eligible']) for r in result),
      'eligible_by_lag':dict(lags),'query_lags':sum(len(r['eligible']) for r in result),
      'seconds':time.time()-t,'rows':result,
      'limits':'geometry and masks only, not proof of feature ownership or successful reading'}
    write_json_atomic(str(out/'anchor_masks_complete.json'),summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
