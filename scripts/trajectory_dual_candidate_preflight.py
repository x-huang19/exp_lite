#!/usr/bin/env python
"""Inspect raw-minmax validation caches and proposed loss; never load a model."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from scripts.trajectory_line_balance_diagnose import peaks
from src.loss.trajectory_correlation_loss import is_target_track
from src.metrics.paired_scene_evaluator import _match, _runs

RUN = ROOT/'runs/trajectory_feasibility_20261023/raw_minmax_20261027'
OUT = ROOT/'runs/trajectory_feasibility_20261023/dual_candidate_preflight_20261027'


def main():
    torch.set_num_threads(2)
    threshold = json.loads((RUN/'evaluation/threshold.json').read_text())['threshold']
    assert threshold == .7836
    OUT.mkdir(exist_ok=False)
    protocol = {'source':'raw-minmax frozen validation predictions, all C weak frames',
        'threshold':threshold, 'windows':'truth-centered ±1 Hz, distinct discrete bins; not physical separability',
        'candidate':'existing threshold-connected runs, one argmax per run; global 2Hz one-to-one',
        'ambiguity':'assigned weak candidate also within 2Hz of neighbor OR assigned neighbor candidate within 2Hz of target',
        'loss_probe':'first 64 valid nonoverlapping frames in cache order, actual frozen logits; autograd on logits only',
        'new_model_forwards':0, 'training':False}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    rows, probes = [], []
    for path in sorted((RUN/'evaluation/cache/validation').glob('*.pt')):
        batch = torch.load(path,map_location='cpu')
        for i, meta in enumerate(batch['metadata']):
            if meta['variant'] != 'C': continue
            target = next(t for t in meta['line_tracks'] if is_target_track(t,meta))
            for frame in np.flatnonzero(target['weak']):
                tracks = [t for t in meta['line_tracks'] if t['active'][frame] and not t['unknown'][frame] and not t['boundary'][frame]]
                ti = next((j for j,t in enumerate(tracks) if is_target_track(t,meta)),None)
                ni = next((j for j,t in enumerate(tracks) if t['role']=='background_neighbor'),None)
                if ti is None or ni is None: continue
                origin=float(meta['frequency_origin_hz']); assert float(meta['frequency_resolution_hz'])==1.
                truth=[float(t['f_emit_hz'][frame]) for t in tracks]; f,n=truth[ti],truth[ni]
                logits=batch['seg'][i,0,frame]; prob=logits.sigmoid(); grid=np.arange(len(prob))+origin
                tw=np.flatnonzero(np.abs(grid-f)<=1); nw=np.flatnonzero(np.abs(grid-n)<=1)
                reasons=[]
                if not len(tw) or not len(nw) or min(f,n)-1<grid[0] or max(f,n)+1>grid[-1]: reasons.append('truncated')
                if np.intersect1d(tw,nw).size: reasons.append('overlap')
                if not bool(torch.all(batch['valid_mask'][i,0,frame,torch.as_tensor(np.union1d(tw,nw))]>.5)): reasons.append('invalid')
                if any(j not in (ti,ni) and (abs(q-f)<=1 or abs(q-n)<=1) for j,q in enumerate(truth)): reasons.append('other_line')
                pk=peaks(prob.numpy()); local_truth=[f,n]
                sh=_match(local_truth,[{'center':p+origin} for p in pk],1.)
                above=[p for p in pk if prob[p]>threshold]
                am=_match(local_truth,[{'center':p+origin} for p in above],1.)
                runs=_runs(prob,threshold)
                physical=[dict(x,center=x['center']+origin) for x in runs]
                final=_match(truth,physical,2.)
                components=[]
                if len(am)==2:
                    components=[next(j for j,r in enumerate(runs) if r['lo']<=above[am[k]]<=r['hi']) for k in (0,1)]
                both=ti in final and ni in final
                ambiguous=both and (abs(physical[final[ti]]['center']-n)<=2 or abs(physical[final[ni]]['center']-f)<=2)
                row={'pair_id':meta['pair_id'],'frame':int(frame),'cache':path.name,'index':i,
                    'target_hz':f,'neighbor_hz':n,'reasons':reasons,'shape_two':len(sh)==2,
                    'above_two':len(am)==2,'above_same_run':len(components)==2 and components[0]==components[1],
                    'above_separate_runs':len(components)==2 and components[0]!=components[1],
                    'final_both':both,'final_both_ambiguous':ambiguous,'confirmed_both':both and not ambiguous,
                    'target_hit':ti in final,'neighbor_hit':ni in final,
                    'target_hit_ambiguous':ti in final and abs(physical[final[ti]]['center']-n)<=2}
                rows.append(row)
                if not reasons and len(probes)<64:
                    z=logits.detach().float().clone().requires_grad_()
                    loss=F.softplus(-torch.minimum(z[tw].max(),z[nw].max())); loss.backward()
                    grad=z.grad; nz=torch.nonzero(grad).flatten().tolist()
                    assert torch.isfinite(loss) and torch.isfinite(grad).all() and nz
                    probes.append({'pair_id':meta['pair_id'],'frame':int(frame),'loss':float(loss),
                        'gradient_bins':nz,'gradient_values':[float(grad[k]) for k in nz],
                        'shape_two':row['shape_two'],'above_two':row['above_two'],'same_run':row['above_same_run']})
    assert len(rows)==272 and len({x['pair_id'] for x in rows})==120
    fields=['shape_two','above_two','above_same_run','above_separate_runs','final_both','final_both_ambiguous',
            'confirmed_both','target_hit','target_hit_ambiguous','neighbor_hit']
    def summarize(items):
        groups=defaultdict(list)
        for x in items: groups[x['pair_id']].append(x)
        return {'frames':len(items),'pairs':len(groups), 'metrics':{key:{'frames':sum(x[key] for x in items),
            'pair_mean':float(np.mean([np.mean([x[key] for x in group]) for group in groups.values()])) if groups else None}
            for key in fields}}
    separable=[x for x in rows if not x['reasons']]
    result={'protocol':protocol,'all':summarize(rows),'separable':summarize(separable),
        'reasons':dict(Counter(k for x in rows for k in x['reasons'])),
        'probes':probes,'rows':rows}
    (OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','probes')}))
    print('loss probes:',len(probes),'nonzero-bin counts:',dict(Counter(len(p['gradient_bins']) for p in probes)))


if __name__ == '__main__': main()
