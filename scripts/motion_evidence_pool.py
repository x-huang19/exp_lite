#!/usr/bin/env python
"""Pre-register and select a metadata-only diagnostic pool, never model outputs."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omegaconf import OmegaConf
from scripts.motion_evidence_data import SEEDS, dataset, digest
from scripts.motion_evidence_geometry import init_worker, one
from src.experiments.run_artifacts import write_json_atomic


def main(out):
    old = out / 'diagnostic_v1'
    dest = out / 'diagnostic_pool_v1'
    dest.mkdir(exist_ok=False)
    cfg = old / 'baseline_resolved_config.yaml'
    for source, snapshot in ((ROOT/'src/data/preprocess/spec_augment.py', old/'source/spec_augment.py'),
                             (ROOT/'src/data/module/simulate_line_dataset.py', old/'source/simulate_line_dataset.py'),
                             (ROOT/'scripts/motion_evidence_data.py', old/'source/motion_evidence_data.py')):
        assert digest(source) == digest(snapshot), f'generator mismatch: {source}'
    ds = dataset(OmegaConf.load(cfg), 'test', 7200, 'mixed')
    descriptors = [ds.v4_sample_descriptor(i*5) for i in range(1440)]
    val = {json.loads(line)['scene_seed'] for line in (old/'validation.jsonl').open()}
    train = {int((SEEDS['train']*1000003+i*9176+e*131+101)&0xffffffff)
             for e in range(27) for i in range(3780)}
    seeds = [r['scene_seed'] for r in descriptors]
    assert len(set(seeds)) == 1440 and not set(seeds)&val and not set(seeds)&train
    plan = {'pool_pairs':1440, 'already_audited_pairs':360, 'additional_C_variants':1080,
            'selection':'in increasing pair index select up to 30 strict-source pairs with max eligible |delta| >= 1 Hz, then up to 70 with .25 <= max < 1 Hz, then up to 70 with max < .25 Hz; fill remaining slots to 360 by increasing pool index; shortage is reported, no replacement parameter changes',
            'source_rule':'full 4-frame source active, nonweak and known; all candidate offsets legal; all active/unknown/boundary line supports disjoint',
            'selection_inputs':'simulation metadata only; no predictions, logits, scores or thresholds',
            'generator_config_sha256':digest(cfg), 'scene_seed_intersections':0,
            'workers':2, 'DO_NOT_RELAUNCH':True}
    write_json_atomic(str(dest/'plan.json'), plan)
    t = time.time()
    with gzip.open(old/'line_trajectories.jsonl.gz', 'rt') as f:
        rows = [json.loads(s) for s in f]
    assert len(rows) == 360
    with ProcessPoolExecutor(max_workers=2, initializer=init_worker, initargs=(str(cfg),7200)) as pool:
        rows.extend(pool.map(one, range(360,1440), chunksize=2))
    assert len(rows) == len({r['pair_id'] for r in rows}) == 1440
    groups = {'larger':[], 'small':[], 'static':[]}
    for i, row in enumerate(rows):
        if not row['eligible']:
            continue
        delta = max(abs(x['delta_hz']) for x in row['eligible'])
        groups['larger' if delta >= 1 else 'small' if delta >= .25 else 'static'].append(i)
    chosen = set()
    for name, quota in (('larger',30), ('small',70), ('static',70)):
        chosen.update(groups[name][:quota])
    for i in range(len(rows)):
        if len(chosen) == 360:
            break
        chosen.add(i)
    indices = sorted(chosen)
    with gzip.open(dest/'geometry.jsonl.gz', 'xt') as f:
        for row in rows:
            f.write(json.dumps(row, separators=(',',':'))+'\n')
    selected = [{'pool_index':i, 'pair_id':rows[i]['pair_id'], 'scene_seed':seeds[i],
                 'eligible_query_lags':rows[i]['eligible']} for i in indices]
    write_json_atomic(str(dest/'selected.json'), selected)
    counters = Counter()
    for row in rows:
        counters.update(row['counts'])
    result = {'pool_pairs':len(rows), 'selected_pairs':len(indices), 'eligible_pool':{k:len(v) for k,v in groups.items()},
              'eligible_selected':{k:sum(i in chosen for i in v) for k,v in groups.items()},
              'selection_shortfall':{k:max(0,n-len(groups[k])) for k,n in (('larger',30),('small',70),('static',70))},
              'all_pair_reasons':dict(counters), 'seconds':time.time()-t,
              'warning':'stratified diagnostic set; proportions do not estimate natural prevalence'}
    write_json_atomic(str(dest/'complete.json'), result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
