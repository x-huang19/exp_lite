#!/usr/bin/env python
"""Pair-equal candidate stage comparison from completed prediction caches."""
from collections import defaultdict
import hashlib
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


def main(run):
    protocol = json.loads((run/'protocol.json').read_text())
    base = Path(protocol['baseline_evaluation'])
    arms = {'baseline': base, 'dual': run/'evaluation'}
    thresholds = {a: json.loads((p/'threshold.json').read_text())['threshold'] for a,p in arms.items()}
    dest = run/'results/dual_stage_results_v2.json'
    if dest.exists(): raise FileExistsError(dest)
    result = {}
    for split in ['test', 'legacy_test']:
        groups = defaultdict(lambda: defaultdict(list))
        for file in sorted((base/'cache'/split).glob('*.pt')):
            batches = {a: torch.load(p/'cache'/split/file.name, map_location='cpu') for a,p in arms.items()}
            for key in ['network_input','ground_truth','valid_mask']:
                assert torch.equal(batches['baseline'][key], batches['dual'][key]), (file,key)
            for i,meta in enumerate(batches['baseline']['metadata']):
                assert meta['sample_id'] == batches['dual']['metadata'][i]['sample_id']
                if meta['variant'] != 'C': continue
                target=next(t for t in meta['line_tracks'] if is_target_track(t,meta))
                for t in np.flatnonzero(target['weak']):
                    tracks=[x for x in meta['line_tracks'] if x['active'][t] and not x['unknown'][t] and not x['boundary'][t]]
                    ti=next((j for j,x in enumerate(tracks) if is_target_track(x,meta)),None)
                    ni=next((j for j,x in enumerate(tracks) if x['role']=='background_neighbor'),None)
                    if ti is None or ni is None: continue
                    truth=[float(x['f_emit_hz'][t]) for x in tracks]; f,n=truth[ti],truth[ni]
                    origin=float(meta['frequency_origin_hz']); df=float(meta['frequency_resolution_hz'])
                    grid=origin+np.arange(batches['baseline']['seg'].shape[-1])*df
                    tw=np.flatnonzero(abs(grid-f)<=1.); nw=np.flatnonzero(abs(grid-n)<=1.)
                    unambiguous=bool(len(tw) and len(nw) and min(f,n)-1>=grid[0] and max(f,n)+1<=grid[-1]
                        and not np.intersect1d(tw,nw).size
                        and torch.all(batches['baseline']['valid_mask'][i,0,t,torch.as_tensor(np.union1d(tw,nw))]>.5)
                        and not any(j not in (ti,ni) and (abs(v-f)<=1 or abs(v-n)<=1) for j,v in enumerate(truth)))
                    for arm,batch in batches.items():
                        prob=batch['seg'][i,0,t].sigmoid(); all_peaks=peaks(prob.numpy())
                        shape=_match([f,n],[{'center':j*df+origin} for j in all_peaks],1.)
                        above=[j for j in all_peaks if prob[j]>thresholds[arm]]
                        matched=_match([f,n],[{'center':j*df+origin} for j in above],1.)
                        runs=_runs(prob,thresholds[arm])
                        comps=[next(k for k,r in enumerate(runs) if r['lo']<=above[matched[j]]<=r['hi']) for j in (0,1)] if len(matched)==2 else []
                        det=[dict(r,center=origin+df*r['center']) for r in runs]
                        final=_match(truth,det,2.); both=ti in final and ni in final
                        amb=bool(both and (any(j!=ti and abs(det[final[ti]]['center']-v)<=2 for j,v in enumerate(truth)) or
                                           any(j!=ni and abs(det[final[ni]]['center']-v)<=2 for j,v in enumerate(truth))))
                        groups[meta['pair_id']][arm].append({'frame':int(t),'eligible':unambiguous,
                            'shape_two':len(shape)==2,'above_two':len(matched)==2,
                            'same_run':len(comps)==2 and comps[0]==comps[1],
                            'separate_runs':len(comps)==2 and comps[0]!=comps[1],
                            'both':both,'both_ambiguous':amb,'both_confirmed':both and not amb,
                            'above_and_both':len(matched)==2 and both,
                            'above_without_both':len(matched)==2 and not both,
                            'both_without_above':both and len(matched)!=2})
        assert len(groups)==120
        totals={}; tables={}
        fields=['shape_two','above_two','same_run','separate_runs','both','both_ambiguous','both_confirmed',
                'above_and_both','above_without_both','both_without_above']
        for subset in ['all','eligible']:
            per=[]; counts={a:defaultdict(int) for a in arms}
            for pid,record in groups.items():
                assert [r['frame'] for r in record['baseline']]==[r['frame'] for r in record['dual']]
                assert [r['eligible'] for r in record['baseline']]==[r['eligible'] for r in record['dual']]
                rr={a:[r for r in record[a] if subset=='all' or r['eligible']] for a in arms}
                if not rr['baseline']: continue
                row={'pair_id':pid}
                for a in arms:
                    counts[a]['frames']+=len(rr[a])
                    for key in fields:counts[a][key]+=sum(r[key] for r in rr[a])
                    row[a]={key:float(np.mean([r[key] for r in rr[a]])) for key in fields}
                per.append(row)
            rng=np.random.default_rng(20261026); idx=rng.integers(0,len(per),(10000,len(per)))
            table=[]
            for key in fields:
                x=np.array([p['baseline'][key] for p in per]);y=np.array([p['dual'][key] for p in per]);delta=y-x
                table.append({'metric':key,'baseline':float(x.mean()),'dual':float(y.mean()),'delta':float(delta.mean()),
                    'ci95':np.quantile(delta[idx].mean(1),[.025,.975]).tolist(),'pairs':len(per)})
            totals[subset]={a:dict(v) for a,v in counts.items()}; tables[subset]=table
        result[split]={'tables':tables,'counts':totals,'thresholds':thresholds,'pairs_total':len(groups)}
    result['provenance']={'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'no_new_forwards':True,'local_windows_hz':1.,'matching_tolerance_hz':2.,
        'warning':'local windows and tolerance are computational rules, not physical separability'}
    dest.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    torch.set_num_threads(2); main(Path(sys.argv[1]).resolve())
