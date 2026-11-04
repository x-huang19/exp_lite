#!/usr/bin/env python
"""Audit all variants of the preregistered pool selection, reusing old results."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
import scripts.motion_evidence_data as data
from src.experiments.run_artifacts import write_json_atomic


def init_worker(config):
    torch.set_num_threads(1)
    data.DATASET = data.dataset(OmegaConf.load(config), 'test', 7200, 'mixed')


def main(root):
    old = root/'diagnostic_v1'; out = root/'diagnostic_pool_v1'
    selected = json.loads((out/'selected.json').read_text())
    previous = json.loads((old/'data_audit.json').read_text())['rows']
    indices = [r['pool_index'] for r in selected]
    assert len(indices) == 360 and len(set(indices)) == 360
    new = [i for i in indices if i >= 360]
    write_json_atomic(str(out/'variant_audit_plan.json'),
        {'selected_sha256':data.digest(out/'selected.json'),'reuse_original_pairs':360-len(new),
         'new_pairs':len(new),'new_variants':len(new)*5,'workers':2,'DO_NOT_RELAUNCH':True})
    start = time.time()
    with ProcessPoolExecutor(max_workers=2,initializer=init_worker,initargs=(str(old/'baseline_resolved_config.yaml'),)) as pool:
        fresh = list(pool.map(data.audit_pair,new,chunksize=2))
    rows = {i:previous[i] for i in indices if i < 360}
    rows.update(zip(new,fresh))
    assert all(rows[r['pool_index']]['pair_id']==r['pair_id'] for r in selected)
    ds = data.dataset(OmegaConf.load(old/'baseline_resolved_config.yaml'),'test',7200,'mixed')
    with (out/'test_selected.jsonl').open('x') as f:
        for i in indices:
            for j in range(5):
                r = ds.v4_sample_descriptor(i*5+j)
                kind = ('white','colored','nonstationary')[int(np.random.default_rng(r['scene_seed']+919).integers(0,3))]
                r['background_recording_id'] = f"{kind}:{r['split']}:{r['noise_seed']}"
                r['background_type'] = kind
                f.write(json.dumps(r,sort_keys=True)+'\n')
    values = [rows[i] for i in indices]
    summary = {'pairs':360,'new_pairs_rendered':len(new),'variants_verified':1800,
        'lengths':dict(Counter(r['length'] for r in values)),
        'phase':dict(Counter(r['phase'] for r in values)),
        'background':dict(Counter(r['background'] for r in values)),
        'neighbor_side':dict(Counter(r['neighbor_side'] for r in values)),
        'crossings':sum(r['crosses_neighbor'] for r in values),
        'transition_requested':sum(r['motion']['transition_requested'] for r in values),
        'transition_applied':sum(r['motion']['transition_applied'] for r in values),
        'selected_manifest_sha256':data.digest(out/'test_selected.jsonl'),
        'seconds':time.time()-start,
        'interpretation':'stratified diagnostic set; selection based only on geometry, not model outputs or natural incidence'}
    write_json_atomic(str(out/'variant_audit_complete.json'),summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
