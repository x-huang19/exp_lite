#!/usr/bin/env python
"""Lock the existing 19 strict-validation pairs and report paired results."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.trajectory_read_evidence import source_rows
from src.experiments.run_artifacts import write_json_atomic


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(run,old,out):
    coverage=old/'strict_geometry_coverage.json';data=json.loads(coverage.read_text());assert data['no_logits_used']
    assert data['all_unique_pairs']==19 and data['query_lags']==69
    grouped=defaultdict(list)
    for row in data['candidates']:grouped[row['pair_id']].append(row)
    manifest_path=run.parent.parent/'motion/data/validation.jsonl'
    manifest=[json.loads(line) for line in manifest_path.read_text().splitlines()]
    refs=defaultdict(dict)
    for i,row in enumerate(manifest):
        if row['pair_id'] in grouped:
            refs[row['pair_id']][row['variant']]={'batch':f'{i//4:04d}.pt','index':i%4,'sample_id':row['sample_id']}
    old_selection=json.loads((old/'selection.json').read_text());old_by={x['pair_id']:x for x in old_selection['selected']}
    ordered=sorted(grouped,key=lambda pid:int(pid.rsplit('p',1)[1]));selected=[]
    for pid in ordered:
        rows=grouped[pid];frames={r['query_frame'] for r in rows};cells={r['frequency_cell'] for r in rows}
        assert len(frames)==len(cells)==1 and set(refs[pid])=={'A','B','C','D','H0'}
        frame=next(iter(frames));qf=next(iter(cells));c=refs[pid]['C']
        batch=torch.load(run/'evaluation/cache/validation'/c['batch'],map_location='cpu');meta=batch['metadata'][c['index']]
        assert meta['sample_id']==c['sample_id'];qt=frame//4
        selected.append({'pair_id':pid,'query_cell':qt,'center_frame':frame,'frequency_cell':qf,
          'selection_bucket':'strict_source_separable','lags':source_rows(meta,qt,qf),'samples':refs[pid],
          'strict_lag_seconds':sorted(r['lag_seconds'] for r in rows)})
    reused=[p for p in ordered if p in old_by and
      (next(x for x in selected if x['pair_id']==p)['query_cell'],next(x for x in selected if x['pair_id']==p)['frequency_cell'])==
      (old_by[p]['query_cell'],old_by[p]['frequency_cell'])]
    assert {p.rsplit(':',1)[-1] for p in reused}=={'p2','p15'}
    all_batches=sorted({v['batch'] for x in selected for v in x['samples'].values()})
    fresh=sorted({v['batch'] for x in selected if x['pair_id'] not in reused for v in x['samples'].values()})
    out.mkdir(exist_ok=False)
    write_json_atomic(str(out/'selection.json'),{'rule':'all 19 pair IDs and all 69 query-lags from previously frozen strict_geometry_coverage.json; no prediction-based selection',
      'coverage_sha256':digest(coverage),'validation_manifest_sha256':digest(manifest_path),'selected':selected,
      'batch_files':fresh,'all_batch_files':all_batches,'reuse_pair_ids':reused,'reuse_directory':str(old),
      'skip_legacy_plot':True,'strict_query_lags':69,'no_logits_read':True})
    print(json.dumps({'pairs':len(selected),'strict_query_lags':sum(len(x['strict_lag_seconds']) for x in selected),
      'reused':reused,'fresh_pairs':len(selected)-len(reused),'fresh_batches':len(fresh),'all_batches':len(all_batches)}))


def analyze(out):
    data=json.loads((out/'summary.json').read_text());sel=json.loads((out/'selection.json').read_text())
    strict={(x['pair_id'],x['center_frame'],lag) for x in sel['selected'] for lag in x['strict_lag_seconds']}
    rows=[x for x in data['C_lag_rows'] if (x['pair_id'],x['query_center'],x['lag_seconds']) in strict]
    assert len(rows)==len(strict)==69 and all(x['classification']=='separable_no_overlap' and x['common_full_frequency'] for x in rows)
    for row in rows:
        scores=row['correlation'];order=sorted(range(7),key=lambda i:scores[i],reverse=True)
        same=max(row['same_unique'],key=lambda i:scores[i]);neighbor=max(row['neighbor_unique'],key=lambda i:scores[i])
        row.update(best_same_offset=same-3,best_neighbor_offset=neighbor-3,
                   best_same_rank=order.index(same)+1,best_neighbor_rank=order.index(neighbor)+1,
                   best_score_margin=scores[same]-scores[neighbor])
    perlag={}
    for lag in (4,8,16,32):
        a=[r for r in rows if r['lag_seconds']==lag];assert len(a)==len({r['pair_id'] for r in a})
        perlag[str(lag)]={'pairs':len(a),'same_mass_mean':float(np.mean([r['same_unique_mass'] for r in a])),
          'neighbor_mass_mean':float(np.mean([r['neighbor_unique_mass'] for r in a])),
          'same_mass_greater':sum(r['same_unique_mass']>r['neighbor_unique_mass'] for r in a),
          'same_best_score_greater':sum(r['best_score_margin']>0 for r in a),
          'neighbor_best_score_greater':sum(r['best_score_margin']<0 for r in a),
          'same_best_rank_mean':float(np.mean([r['best_same_rank'] for r in a])),
          'neighbor_best_rank_mean':float(np.mean([r['best_neighbor_rank'] for r in a])),
          'same_top':sum(r['winner_class']=='same_only' for r in a),
          'neighbor_top':sum(r['winner_class']=='neighbor_only' for r in a),
          'other_or_unassigned_top':sum(r['winner_class']=='other_or_unassigned' for r in a),
          'lag_weight_mean':float(np.mean([r['lag_weight'] for r in a])),
          'context_change_norm_median':float(np.median([r['per_lag_context_change_norm'] for r in a]))}
    metrics={};pairs=data['pairs'];rng=np.random.default_rng(20261026)
    for name,num,den in [('B_weak','B_weak_hits','B_weak_frames'),('C_weak','C_weak_hits','C_weak_frames'),
      ('C_confirmed','C_weak_confirmed','C_weak_frames'),('C_ambiguous','C_weak_ambiguous','C_weak_frames'),
      ('neighbor','C_neighbor_hits','C_neighbor_frames'),('both','C_both_hits','C_both_frames'),
      ('both_confirmed','C_both_confirmed','C_both_frames'),('off','D_off_hits','D_off_frames'),
      ('background_far','background_false_pixels','negative_pixels')]:
        eligible=[p for p in pairs if p['modes']['original'][den] and p['modes']['offset0'][den]]
        a=np.array([p['modes']['original'][num]/p['modes']['original'][den] for p in eligible]);b=np.array([p['modes']['offset0'][num]/p['modes']['offset0'][den] for p in eligible]);delta=b-a
        boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(1)
        metrics[name]={'pairs':len(a),'original':float(a.mean()),'offset0':float(b.mean()),'delta':float(delta.mean()),
                       'delta_ci95':np.quantile(boot,[.025,.975]).tolist()}
    metrics['H0']={m:sum(p['modes'][m]['H0_any'] for p in pairs) for m in ('original','offset0')}
    evidence=json.loads((out/'evidence.json').read_text());events={(e['pair_id'],e['variant']):e for e in evidence['events']}
    weak_neighbor={m:[] for m in ('original','offset0')}
    for pair in pairs:
        e=events[(pair['pair_id'],'C')]
        for mode in weak_neighbor:
            seq=[x['neighbor_hit'] for x in e['weak'][mode] if x['neighbor_hit'] is not None]
            assert seq;weak_neighbor[mode].append(float(np.mean(seq)))
    a=np.array(weak_neighbor['original']);b=np.array(weak_neighbor['offset0']);delta=b-a
    boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(1)
    metrics['neighbor_on_weak']={'pairs':len(a),'original':float(a.mean()),'offset0':float(b.mean()),
      'delta':float(delta.mean()),'delta_ci95':np.quantile(boot,[.025,.975]).tolist()}
    grouped=defaultdict(list)
    for row in rows:grouped[row['pair_id']].append(row)
    assert len(grouped)==19
    weighted=np.array([sum(r['lag_weight']*(r['same_unique_mass']-r['neighbor_unique_mass']) for r in rs) for rs in grouped.values()])
    boot=weighted[rng.integers(0,len(weighted),size=(10000,len(weighted)))].mean(1)
    pair_score={'pairs':len(weighted),'same_minus_neighbor_original_lag_weighted_mean':float(weighted.mean()),
      'ci95':np.quantile(boot,[.025,.975]).tolist(),'pairs_positive':int((weighted>0).sum()),
      'note':'sum of original lag-weighted mass differences over strict eligible lags only; no renormalization'}
    result={'pair_count':19,'strict_lag_count':69,'per_lag':perlag,'metrics':metrics,'pair_score':pair_score,'pairs':pairs,'strict_query_rows':rows,
      'scope':'metadata-selected validation subset; pair-weighted bootstrap describes these pairs, not seed uncertainty; source support is geometric, not physical feature purity',
      'causal_limit':'global offset0 includes all valid positions; downstream normalized and temporal layers couple positions; both paths retain temporal processing'}
    dest=out/'strict_paired_results_final.json'
    if dest.exists():raise FileExistsError(dest)
    write_json_atomic(str(dest),result);print(json.dumps({k:v for k,v in result.items() if k not in ('pairs','strict_query_rows')},indent=2))


if __name__=='__main__':
    torch.set_num_threads(2);mode,*args=sys.argv[1:]
    if mode=='prepare':prepare(*(Path(x).resolve() for x in args))
    elif mode=='analyze':analyze(Path(args[0]).resolve())
    else:raise ValueError(mode)
