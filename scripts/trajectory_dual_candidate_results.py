#!/usr/bin/env python
"""Pair-level unambiguous weak/double outcomes from already saved predictions."""
import json
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scripts.trajectory_readout_results import paired_metrics
from src.loss.trajectory_correlation_loss import is_target_track
from src.metrics.paired_scene_evaluator import _runs, _match


def main(run):
    protocol=json.loads((run/'protocol.json').read_text()); baseline=Path(protocol['baseline_evaluation'])
    assert (run/'evaluation/complete.json').is_file()
    output=run/'results'; output.mkdir(exist_ok=True)
    dest=output/'independent_results_all_truths.json'
    if dest.exists(): raise FileExistsError(dest)
    thresholds={name:json.loads((path/'threshold.json').read_text())['threshold'] for name,path in [('baseline',baseline),('dual',run/'evaluation')]}
    results={}
    for split in ['test','legacy_test']:
        groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        false_alarms=defaultdict(lambda:defaultdict(lambda:{'fp':0,'negative':0,'h0_alarm':None}))
        metric_file='metrics.json' if split=='test' else 'legacy_metrics.json'
        scenes={arm:{(s['pair_id'],s['variant']):s for s in paired_metrics(json.loads((path/metric_file).read_text()))['scenes']}
                for arm,path in [('baseline',baseline),('dual',run/'evaluation')]}
        sample_counts=defaultdict(int)
        for old in sorted((baseline/'cache'/split).glob('*.pt')):
            batches={'baseline':torch.load(old,map_location='cpu'), 'dual':torch.load(run/'evaluation/cache'/split/old.name,map_location='cpu')}
            for key in ['network_input','ground_truth','valid_mask']:
                assert torch.equal(batches['baseline'][key],batches['dual'][key]), (old,key)
            for i,meta in enumerate(batches['baseline']['metadata']):
                assert meta['sample_id']==batches['dual']['metadata'][i]['sample_id']
                sample_counts['all']+=1
                for arm,batch in batches.items():
                    pred=batch['seg'][i,0].sigmoid()>thresholds[arm]
                    valid=batch['valid_mask'][i,0]>.5
                    negative=(batch['ground_truth'][i,0]<=.5)&valid
                    fp=int((pred & negative).sum())
                    acc=false_alarms[meta['pair_id']][arm]
                    acc['fp']+=fp; acc['negative']+=int(negative.sum())
                    if meta['variant']=='H0':
                        assert acc['h0_alarm'] is None
                        acc['h0_alarm']=int((pred & valid).any())
                if meta['variant'] not in ('B','C'): continue
                target=next(t for t in meta['line_tracks'] if is_target_track(t,meta))
                for arm,batch in batches.items():
                    hits=total=0
                    for t in np.flatnonzero(target['weak']):
                        tracks=[v for v in meta['line_tracks'] if v['active'][t] and not v['unknown'][t] and not v['boundary'][t]]
                        ti=next((j for j,v in enumerate(tracks) if is_target_track(v,meta)),None)
                        if ti is None: continue
                        ni=next((j for j,v in enumerate(tracks) if v['role']=='background_neighbor'),None)
                        origin=float(meta.get('frequency_origin_hz',0.)); truth=[float(v['f_emit_hz'][t]) for v in tracks]
                        det=[dict(d,center=d['center']+origin) for d in _runs(batch['seg'][i,0,t].sigmoid(),thresholds[arm])]
                        m=_match(truth,det,2.); hit=ti in m; hits+=hit; total+=1
                        amb=bool(hit and any(j != ti and abs(det[m[ti]]['center']-f)<=2. for j,f in enumerate(truth)))
                        n_hit=ni is not None and ni in m
                        both=bool(hit and n_hit)
                        both_amb=bool(both and (amb or any(j != ni and abs(det[m[ni]]['center']-f)<=2. for j,f in enumerate(truth))))
                        row={'weak_hit':hit,'weak_ambiguous':amb,'weak_confirmed':hit and not amb,
                             'neighbor_hit':bool(n_hit),'both':both,'both_confirmed':both and not both_amb}
                        groups[meta['pair_id']][arm][meta['variant']].append(row)
                    reference=scenes[arm][(meta['pair_id'],meta['variant'])]
                    assert total==reference['weak_frames'] and hits==reference['weak_hits']
        assert sample_counts['all']==600 and len(groups)==120
        fields=['weak_hit','weak_ambiguous','weak_confirmed','neighbor_hit','both','both_confirmed']
        per=[]
        for pid,arms in groups.items():
            item={'pair_id':pid}
            for arm in ['baseline','dual']:
                b,c=arms[arm]['B'],arms[arm]['C']; assert b and c
                item[arm]={key:float(np.mean([v[key] for v in (b+c if key.startswith('weak_') else c)])) for key in fields}
                counts=false_alarms[pid][arm]
                assert counts['negative']>0 and counts['h0_alarm'] is not None
                item[arm]['background_far']=counts['fp']/counts['negative']
                item[arm]['h0_scene_alarm']=counts['h0_alarm']
            per.append(item)
        rng=np.random.default_rng(20261026); idx=rng.integers(0,len(per),(10000,len(per)))
        table=[]
        for field in fields+['background_far','h0_scene_alarm']:
            a=np.array([p['baseline'][field] for p in per]);b=np.array([p['dual'][field] for p in per]);delta=b-a
            table.append({'metric':field,'baseline':float(a.mean()),'dual':float(b.mean()),'delta':float(delta.mean()),
                          'ci95':np.quantile(delta[idx].mean(1),[.025,.975]).tolist(),'pairs':len(per)})
        totals={arm:{'fp':sum(false_alarms[pid][arm]['fp'] for pid in groups),
                     'negative':sum(false_alarms[pid][arm]['negative'] for pid in groups),
                     'h0_alarms':sum(false_alarms[pid][arm]['h0_alarm'] for pid in groups)}
                for arm in ['baseline','dual']}
        results[split]={'table':table,'pairs':per,'pixel_totals':totals,'samples_verified':sample_counts['all'],'thresholds':thresholds}
    dest.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({k:v['table'] for k,v in results.items()}))


if __name__=='__main__':
    torch.set_num_threads(2); main(Path(sys.argv[1]).resolve())
