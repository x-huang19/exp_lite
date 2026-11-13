#!/usr/bin/env python
"""Bounded paired B/D input, logits and masks audit; no model forward."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.motion_evidence_data import digest
from src.loss.trajectory_correlation_loss import target_track
from src.metrics.paired_scene_evaluator import _runs,_match
from src.experiments.run_artifacts import write_json_atomic

BASE=ROOT/'runs/motion_correspondence_20261104'
PAIR=BASE/'paired_supervision_20261105/recovery_20261105/recovery_epoch10_20261105/supervised_resume11_20261112'


def candidate(logits,meta,frame,threshold):
    tracks=meta['line_tracks'];target=target_track(meta)
    valid=[t for t in tracks if t['active'][frame] and not t['unknown'][frame] and not t['boundary'][frame]]
    det=_runs(logits.sigmoid(),threshold)
    for d in det:d['center']+=float(meta.get('frequency_origin_hz',0))
    match=_match([float(t['f_emit_hz'][frame]) for t in valid],det,2.)
    remaining=[d for k,d in enumerate(det) if k not in match.values()]
    assigned=_match([float(target['f_emit_hz'][frame])],remaining,2.)
    nearby=[d for d in det if abs(d['center']-float(target['f_emit_hz'][frame]))<=2.]
    return {'off_hit':bool(assigned),'nearby_count':len(nearby),
            'nearby_assigned_active_count':sum(k in match.values() and abs(d['center']-float(target['f_emit_hz'][frame]))<=2. for k,d in enumerate(det)),
            'off_match_center':remaining[assigned[0]]['center'] if assigned else None}


def main(out):
    selection=json.loads((BASE/'diagnostic_pool_v1/selected.json').read_text())[:32]
    ids=[r['pair_id'] for r in selection];assert len(set(ids))==32
    refs={}
    for i,row in enumerate(selection):
        for j,v in ((1,'B'),(3,'D')):
            refs[(row['pair_id'],v)]=(f'{(5*i+j)//4:04d}.pt',(5*i+j)%4)
    names=sorted({name for name,index in refs.values()})
    assert not out.exists();out.mkdir()
    thresholds={a:json.loads((PAIR/a/'evaluation/threshold.json').read_text())['threshold'] for a in ('control','supervised')}
    write_json_atomic(str(out/'plan.json'),{'pair_ids':ids,'selection':'first 32 frozen test manifest order, no logits used',
      'selected_sha256':digest(BASE/'diagnostic_pool_v1/selected.json'),'batches':names,
      'thresholds':thresholds,'new_forwards':0,'DO_NOT_RELAUNCH':True})
    stored={};t=time.time()
    for name in names:
        b={a:torch.load(PAIR/a/'evaluation/cache/test'/name,map_location='cpu') for a in thresholds}
        for key in ('network_input','ground_truth','valid_mask'):assert torch.equal(b['control'][key],b['supervised'][key])
        for i,meta in enumerate(b['control']['metadata']):
            k=(meta['pair_id'],meta['variant'])
            if refs.get(k)!=(name,i):continue
            assert meta['sample_id']==b['supervised']['metadata'][i]['sample_id']
            stored[k]={'input':b['control']['network_input'][i,0], 'label':b['control']['ground_truth'][i,0],
                       'valid':b['control']['valid_mask'][i,0], 'meta':meta,
                       'logits':{a:b[a]['seg'][i,0] for a in thresholds}}
    assert len(stored)==64
    rows=[]
    for pid in ids:
        weak=stored[pid,'B'];off=stored[pid,'D'];mw=weak['meta'];md=off['meta'];tw=target_track(mw);td=target_track(md)
        assert mw['noise_seed']==md['noise_seed'] and mw['fade_start_frame']==md['fade_start_frame']
        assert np.array_equal(tw['f_emit_hz'],td['f_emit_hz'])
        assert np.array_equal(np.asarray(tw['weak'],bool),np.asarray(td['true_off'],bool))
        frames=np.flatnonzero(np.asarray(td['true_off'],bool)&~np.asarray(td['unknown'],bool)&~np.asarray(td['boundary'],bool))
        assert len(frames)>0
        row={'pair_id':pid,'event_frames':len(frames),'fade_start':int(md['fade_start_frame']),
             'fade_frames':int(md['fade_frames']),'frames':[],'boundary_frames':[]}
        for frame in frames:
            frame=int(frame);f=float(td['f_emit_hz'][frame]);ix=int(np.floor(f-float(md.get('frequency_origin_hz',0))))
            assert 1<=ix<255
            a=off['input'][frame].float();b=weak['input'][frame].float()
            def stats(x):
                lo=float(x.min());hi=float(x.max()); return {'linear_peak':float(x[ix-1:ix+2].max()),
                  'normalized_peak':float(((x-lo)/(hi-lo if hi-lo>1e-8 else 1e-8))[ix-1:ix+2].max()),
                  'linear_frame_median':float(x.median())}
            z={'frame':frame,'offset_in_event':frame-int(md['fade_start_frame']),'freq_hz':f,'frequency_bin':ix,
               'd_target_active':bool(td['active'][frame]),'d_true_off':bool(td['true_off'][frame]),
               'd_target_boundary':bool(td['boundary'][frame]),'d_target_valid':bool(off['valid'][frame,ix]>.5),
               'd_target_positive_label':bool(off['label'][frame,ix]>.5),'b_target_valid':bool(weak['valid'][frame,ix]>.5),
               'D_input':stats(a),'B_input':stats(b),'arms':{}}
            for arm,th in thresholds.items():
                z['arms'][arm]={'D':candidate(off['logits'][arm][frame],md,frame,th),
                   'D_max_prob_pm2hz':float(off['logits'][arm][frame,max(0,ix-2):min(256,ix+3)].sigmoid().max()),
                   'B_max_prob_pm2hz':float(weak['logits'][arm][frame,max(0,ix-2):min(256,ix+3)].sigmoid().max())}
            row['frames'].append(z)
        for frame in np.flatnonzero(np.asarray(td['boundary'],bool)):
            ix=int(np.floor(float(td['f_emit_hz'][frame])-float(md.get('frequency_origin_hz',0))))
            row['boundary_frames'].append({'frame':int(frame),'target_valid':bool(off['valid'][int(frame),ix]>.5),
              'target_positive_label':bool(off['label'][int(frame),ix]>.5),
              'another_active_label':bool(off['label'][int(frame),ix]>.5)})
        rows.append(row)
    def pm(values):return float(np.mean(values)) if values else None
    metrics={}
    for arm in thresholds:
        vals={}
        for r in rows:
            ff=r['frames'];n=len(ff)
            vals[r['pair_id']]={'off_hit_fraction':sum(x['arms'][arm]['D']['off_hit'] for x in ff)/n,
              'nearby_assigned_active_fraction':sum(x['arms'][arm]['D']['nearby_assigned_active_count']>0 for x in ff)/n,
              'D_prob_pm2':pm([x['arms'][arm]['D_max_prob_pm2hz'] for x in ff]),
              'B_prob_pm2':pm([x['arms'][arm]['B_max_prob_pm2hz'] for x in ff]),
              'D_raw_norm_local':pm([x['D_input']['normalized_peak'] for x in ff]),
              'B_raw_norm_local':pm([x['B_input']['normalized_peak'] for x in ff])}
        metrics[arm]={key:pm([v[key] for v in vals.values()]) for key in next(iter(vals.values()))}
    allframes=[z for r in rows for z in r['frames']];boundary=[z for r in rows for z in r['boundary_frames']]
    output={'pairs':len(rows),'frames':len(allframes),'metrics_pair_equal':metrics,
      'validity':{'off_frames_target_valid':sum(z['d_target_valid'] for z in allframes),
        'off_frames_target_label_positive':sum(z['d_target_positive_label'] for z in allframes),
        'weak_frames_target_valid':sum(z['b_target_valid'] for z in allframes),
        'target_boundary_frames':len(boundary),'boundary_target_masked':sum(not z['target_valid'] for z in boundary),
        'boundary_target_positive_label':sum(z['target_positive_label'] for z in boundary)},
      'rows':rows,'seconds':time.time()-t,'note':'local peak is ±1Hz of target bin in raw-minmax channel; not an estimate of target source power; D/B logits original model only'}
    write_json_atomic(str(out/'evidence.json'),output)
    write_json_atomic(str(out/'complete.json'),{'state':'complete','pairs':len(rows),'new_forwards':0})
    print(json.dumps({k:v for k,v in output.items() if k!='rows'},indent=2),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
