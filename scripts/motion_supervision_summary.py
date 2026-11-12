#!/usr/bin/env python
"""Pair-weighted comparison of completed frozen prediction caches."""
from collections import defaultdict
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.trajectory_readout_results import paired_metrics
from src.loss.trajectory_correlation_loss import is_target_track
from src.metrics.paired_scene_evaluator import _runs,_match
from src.experiments.run_artifacts import write_json_atomic


def compare(pair,split,expected=None):
    control=pair/'control/evaluation';treated=pair/'supervised/evaluation'
    roots={'control':control,'supervised':treated}
    thresholds={a:json.loads((p/'threshold.json').read_text())['threshold'] for a,p in roots.items()}
    file='metrics.json' if split=='test' else 'legacy_metrics.json'
    scenes={a:{(s['pair_id'],s['variant']):s for s in paired_metrics(json.loads((p/file).read_text()))['scenes']} for a,p in roots.items()}
    grouped=defaultdict(lambda:defaultdict(lambda:defaultdict(list)));locations={}
    totals=defaultdict(lambda:defaultdict(lambda:{'fp':0,'neg':0,'h0':None}))
    for path in sorted((control/'cache'/split).glob('*.pt')):
        batches={'control':torch.load(path,map_location='cpu'),'supervised':torch.load(treated/'cache'/split/path.name,map_location='cpu')}
        for key in ('network_input','ground_truth','valid_mask'):assert torch.equal(batches['control'][key],batches['supervised'][key])
        for i,meta in enumerate(batches['control']['metadata']):
            assert meta['sample_id']==batches['supervised']['metadata'][i]['sample_id']
            pid,variant=meta['pair_id'],meta['variant']
            locations[(pid,variant)]=(path.name,i)
            for arm,batch in batches.items():
                scores=batch['seg'][i,0].sigmoid();valid=batch['valid_mask'][i,0]>.5
                binary=scores>thresholds[arm];negative=(batch['ground_truth'][i,0]<=.5)&valid
                t=totals[pid][arm];t['fp']+=int((binary&negative).sum());t['neg']+=int(negative.sum())
                if variant=='H0':t['h0']=int((binary&valid).any())
            if variant not in ('B','C'):continue
            target=next(t for t in meta['line_tracks'] if is_target_track(t,meta))
            for frame in np.flatnonzero(target['weak']):
                active=[t for t in meta['line_tracks'] if t['active'][frame] and not t['unknown'][frame] and not t['boundary'][frame]]
                ti=next((j for j,t in enumerate(active) if is_target_track(t,meta)),None)
                if ti is None:continue
                ni=next((j for j,t in enumerate(active) if t['role']=='background_neighbor'),None)
                truth=[float(t['f_emit_hz'][frame]) for t in active];origin=float(meta.get('frequency_origin_hz',0.))
                per={}
                for arm,batch in batches.items():
                    det=[dict(d,center=d['center']+origin) for d in _runs(batch['seg'][i,0,frame].sigmoid(),thresholds[arm])]
                    match=_match(truth,det,2.);hit=ti in match;near=ni is not None and ni in match
                    ambiguous=bool(hit and any(j!=ti and abs(det[match[ti]]['center']-f)<=2. for j,f in enumerate(truth)))
                    neighbor_ambiguous=bool(near and any(j!=ni and abs(det[match[ni]]['center']-f)<=2. for j,f in enumerate(truth)))
                    per[arm]={'weak':int(hit),'confirmed':int(hit and not ambiguous),'ambiguous':int(ambiguous),
                       'both':int(hit and near),'both_confirmed':int(hit and near and not ambiguous and not neighbor_ambiguous),
                       'neighbor':int(near),'error':abs(det[match[ti]]['center']-truth[ti]) if hit else None}
                for arm in roots:
                    per[arm]['common_error']=per[arm]['error'] if all(per[a]['weak'] for a in roots) else None
                    grouped[pid][arm][variant].append(per[arm])
    if expected is None:expected=360 if split=='test' else 120
    assert len(grouped)==len(totals)==expected
    rows=[]
    for pid,arms in grouped.items():
        row={'pair_id':pid,'locations':{v:list(locations[(pid,v)]) for v in ('B','C','D')}}
        for arm in roots:
            b,c=arms[arm]['B'],arms[arm]['C'];assert b and c
            def mean(seq,k):
                values=[x[k] for x in seq if x[k] is not None]
                return float(np.mean(values)) if values else None
            C=scenes[arm][pid,'C'];D=scenes[arm][pid,'D'];acc=totals[pid][arm]
            assert acc['h0'] is not None and acc['neg']>0
            row[arm]={'weak_recall':mean(b+c,'weak'),'attributable_weak_recall':mean(b+c,'confirmed'),
              'ambiguous_weak_fraction':mean(b+c,'ambiguous'),'C_weak_recall':mean(c,'weak'),
              'C_both':mean(c,'both'),'C_both_attributable':mean(c,'both_confirmed'),
              'C_neighbor_weak_frames':mean(c,'neighbor'),
              'C_neighbor_all_frames':C['strong_neighbor_hits']/C['strong_neighbor_frames'] if C['strong_neighbor_frames'] else None,
              'common_weak_mae_hz':mean(b+c,'common_error'),'true_off_false_fill':D['off_false_fill_ratio'],
              'background_pixel_far':acc['fp']/acc['neg'],'h0_scene_alarm':acc['h0']}
        rows.append(row)
    def table_for(items):
        rng=np.random.default_rng(20261026);table=[]
        if not items:return table
        for field in rows[0]['control']:
            p=[r for r in items if r['control'][field] is not None and r['supervised'][field] is not None]
            if not p:continue
            a=np.array([r['control'][field] for r in p]);b=np.array([r['supervised'][field] for r in p]);d=b-a
            idx=rng.integers(0,len(d),(10000,len(d)));ci=np.quantile(d[idx].mean(axis=1),[.025,.975])
            table.append({'metric':field,'pairs':len(p),'control':float(a.mean()),'supervised':float(b.mean()),
                          'delta':float(d.mean()),'ci95':ci.tolist()})
        return table
    strata={}
    if split=='test':
        anchor=json.loads((ROOT/'runs/motion_correspondence_20261104/diagnostic_pool_v1/anchor_masks_complete.json').read_text())['rows']
        eligible={r['pair_id']:r['eligible'] for r in anchor}
        assert all(r['pair_id'] in eligible for r in rows)
        for name,predicate in [('source_separable',lambda e:bool(e)),
                               ('source_separable_abs_delta_ge1_hz',lambda e:any(abs(x['delta_hz'])>=1 for x in e)),
                               ('source_separable_abs_delta_ge2_hz',lambda e:any(abs(x['delta_hz'])>=2 for x in e))]:
            chosen=[r for r in rows if predicate(eligible[r['pair_id']])]
            strata[name]={'pairs':len(chosen),'table':table_for(chosen)}
    return {'split':split,'pair_count':expected,'thresholds':thresholds,'table':table_for(rows),'strata':strata,'pairs':rows,
            'uncertainty':'bootstrap independent pair IDs, 10000 draws, seed20261026; not frames',
            'limits':'conditional common MAE is only over matched intersection; ambiguity means candidate also lies within another active truth tolerance; source strata select pairs with at least one qualifying query, not only qualifying frames; no natural-prevalence interpretation'}


def plot(pair,result,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=result['pairs'];key=lambda r:r['supervised']['weak_recall']-r['control']['weak_recall']
    selected=[max(rows,key=key),min(rows,key=key)]
    out.mkdir(exist_ok=True)
    for index,row in enumerate(selected):
        fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
        for ai,arm in enumerate(('control','supervised')):
            threshold=result['thresholds'][arm]
            for vi,variant in enumerate(('B','C','D')):
                filename,i=row['locations'][variant]
                batch=torch.load(pair/arm/'evaluation/cache/test'/filename,map_location='cpu')
                meta=batch['metadata'][i];spec=batch['network_input'][i,0].numpy()
                prob=batch['seg'][i,0].sigmoid().numpy();target=next(t for t in meta['line_tracks'] if is_target_track(t,meta))
                frame=np.flatnonzero(np.asarray(target['weak'])|np.asarray(target['true_off']))
                if not len(frame):continue
                center=int(np.median(frame));lo=max(0,center-20);hi=min(spec.shape[0],center+21)
                freq=np.asarray(target['f_emit_hz']);fmid=int(freq[center]);left=max(0,fmid-12);right=min(spec.shape[1],fmid+13)
                ax=axes[ai,vi];ax.imshow(np.log1p(spec[lo:hi,left:right]),origin='lower',aspect='auto',extent=(left,right,lo,hi),cmap='gray')
                ax.axhspan(float(frame[0])-.5,float(frame[-1])+.5,color='deepskyblue',alpha=.12)
                yy,xx=np.nonzero(prob[lo:hi,left:right]>threshold);ax.scatter(xx+left,yy+lo,s=3,c='red',alpha=.5)
                ax.plot(freq[lo:hi],np.arange(lo,hi),color='cyan',lw=.7)
                for tr in meta['line_tracks']:
                    if tr['role']=='background_neighbor':ax.plot(np.asarray(tr['f_emit_hz'])[lo:hi],np.arange(lo,hi),color='orange',lw=.7)
                ax.set_title(f'{arm} / {variant}');ax.set_xlabel('Hz');ax.set_ylabel('frame')
        fig.suptitle(f"{row['pair_id']}  Δ weak recall {key(row):+.3f}; shaded weak/off, cyan target, orange neighbor, red prediction")
        fig.tight_layout();fig.savefig(out/f'pair_{index+1}.png',dpi=130);plt.close(fig)


def main(pair):
    torch.set_num_threads(2)
    for arm in ('control','supervised'):assert (pair/arm/'evaluation/complete.json').is_file()
    out=pair/'pair_results';out.mkdir(exist_ok=False)
    for split in ('test','legacy_test'):
        result=compare(pair,split);write_json_atomic(str(out/f'{split}.json'),result)
        if split=='test':plot(pair,result,out/'figures')
        print(json.dumps({'split':split,'table':result['table']}),flush=True)
    from scripts import trajectory_temporal_cache as temporal
    for arm in ('control','supervised'):
        temporal.analyze(pair/arm/'evaluation',out/arm)
    temporal.compare(out/'control',out/'supervised',out/'temporal_paired.json')
    write_json_atomic(str(out/'complete.json'),{'state':'complete','new_model_forwards':0})


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
