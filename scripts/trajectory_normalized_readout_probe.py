#!/usr/bin/env python
"""Bounded A2 coordinate replay on preselected validation caches, no training."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.trajectory_coordinate_probe import fixed_frequency_logits, state_digest
from scripts.trajectory_line_balance_diagnose import peaks
from scripts.trajectory_mechanism_check import raw_geometry, support
from scripts.trajlg_evaluate_checkpoint import load_model
from src.loss.trajectory_correlation_loss import target_track
from src.metrics.paired_scene_evaluator import _match, _runs

BASE = ROOT/'runs/trajectory_feasibility_20261023'
ALONG = BASE/'motion_along_rawminmax_20261028'
FIXED = BASE/'raw_minmax_20261027'
OUT = BASE/'normalized_readout_probe_20261030'
SELECTED = {'0000.pt': 'val:9127321:e0:p0', '0014.pt': 'val:9127321:e0:p11',
            '0019.pt': 'val:9127321:e0:p15', '0025.pt': 'val:9127321:e0:p20'}


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''): h.update(chunk)
    return h.hexdigest()


def write(p, value):
    p.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def shape_info(prob, meta, frame, threshold):
    tracks = [t for t in meta['line_tracks'] if t['active'][frame] and not t['unknown'][frame] and not t['boundary'][frame]]
    target = target_track(meta)
    neighbor = next((t for t in tracks if t.get('role') == 'background_neighbor'), None)
    if neighbor is None or not any(t is target for t in tracks): return None
    origin = float(meta.get('frequency_origin_hz', 0))
    truth = [float(target['f_emit_hz'][frame]), float(neighbor['f_emit_hz'][frame])]
    all_peaks = peaks(prob.numpy())
    peak_dets = [{'center': float(p)+origin} for p in all_peaks]
    shape = _match(truth, peak_dets, 1.)
    above = [p for p in all_peaks if float(prob[p]) > threshold]
    matched = _match(truth, [{'center': float(p)+origin} for p in above], 1.)
    runs = _runs(prob, threshold)
    components = [next(j for j,r in enumerate(runs) if r['lo'] <= above[matched[k]] <= r['hi']) for k in (0,1)] if len(matched)==2 else []
    detections = [dict(d, center=d['center']+origin) for d in runs]
    global_truth = [float(t['f_emit_hz'][frame]) for t in tracks]
    all_assignment = _match(global_truth, detections, 2.)
    ti = next(i for i,t in enumerate(tracks) if t is target); ni = next(i for i,t in enumerate(tracks) if t is neighbor)
    def ambiguous(i):
        return i in all_assignment and any(j != i and abs(detections[all_assignment[i]]['center']-f) <= 2. for j,f in enumerate(global_truth))
    return {'truth_hz': truth, 'shape_two': len(shape)==2, 'above_two': len(matched)==2,
            'same_run': len(components)==2 and components[0]==components[1],
            'separate_runs': len(components)==2 and components[0]!=components[1],
            'one_to_one_both': ti in all_assignment and ni in all_assignment,
            'both_confirmed': ti in all_assignment and ni in all_assignment and not ambiguous(ti) and not ambiguous(ni),
            'target_ambiguous': ambiguous(ti), 'local_peaks_hz': [float(p)+origin for p in all_peaks if min(truth)-3<=p+origin<=max(truth)+3],
            'local_runs': [d for d in detections if min(truth)-3<=d['center']<=max(truth)+3]}


def prepare():
    OUT.mkdir(exist_ok=False)
    old = json.loads((BASE/'readout_training/mechanism_validation_20261024/selection.json').read_text())
    assert {p['pair_id'] for p in old['selected']} == set(SELECTED.values())
    identity = {'source_commit': '86b48d44901b5667b30b938506947760509158b2',
                'selection': SELECTED, 'selection_basis': 'existing metadata-only geometry selection; no new test',
                'lags_raw_frames': [4,8,16,32], 'offsets_hz': [-6,-4,-2,0,2,4,6],
                'precision': 'FP32 evaluation, eval/no_grad', 'arms': {}, 'batches': {}}
    for name,root in [('fixed',FIXED),('along',ALONG)]:
        cfgp = root/'lightning_logs/version_0/config_final.yaml'; ckpt = root/'lightning_logs/version_0/checkpoints/last.ckpt'
        cfg = OmegaConf.load(cfgp); c = cfg.model.pglg
        assert c.input.raw_minmax and c.experiment_variant == 'A2'
        assert list(c.trajectory_correlation.temporal_lags) == [1,2,4,8]
        assert list(c.trajectory_correlation.frequency_offsets) == ([0] if name=='fixed' else list(range(-3,4)))
        status=json.loads((root/'evaluation/complete.json').read_text()); assert status['checkpoint_epoch']==26 and status['checkpoint_step']==36450
        threshold=json.loads((root/'evaluation/threshold.json').read_text())['threshold']
        identity['arms'][name]={'config':str(cfgp),'config_sha256':digest(cfgp),'checkpoint':str(ckpt),
                                'checkpoint_sha256':digest(ckpt),'threshold':threshold}
    rows=[]
    for name,pid in SELECTED.items():
        caches={arm:torch.load(root/'evaluation/cache/validation'/name,map_location='cpu') for arm,root in [('fixed',FIXED),('along',ALONG)]}
        for k in ['network_input','ground_truth','valid_mask']: assert torch.equal(caches['fixed'][k],caches['along'][k])
        identity['batches'][name]={arm:digest(root/'evaluation/cache/validation'/name) for arm,root in [('fixed',FIXED),('along',ALONG)]}
        for i,meta in enumerate(caches['along']['metadata']):
            assert meta['sample_id']==caches['fixed']['metadata'][i]['sample_id']
            if meta['pair_id'] != pid or meta['variant'] not in ('B','C','D'): continue
            tr=target_track(meta); event=np.flatnonzero(tr['true_off'] if meta['variant']=='D' else tr['weak'])
            row={'sample_id':meta['sample_id'],'index':i,'event_frames':event.tolist(), 'raw_geometry':raw_geometry(meta)[0] if meta['variant']=='C' else []}
            if meta['variant']=='C':
                row['peaks']={arm:[{'frame':int(t), **(shape_info(batch['seg'][i,0,t].sigmoid(),meta,int(t),identity['arms'][arm]['threshold']) or {})} for t in event]
                              for arm,batch in caches.items()}
            rows.append(row)
    assert len(rows)==12
    identity['no_new_forwards_in_prepare']=True
    write(OUT/'selection.json',identity);write(OUT/'cache_geometry_peaks.json',rows)
    print('frozen four metadata-selected pairs and 12 B/C/D samples',flush=True)


@torch.no_grad()
def replay(model, batch, cached, chosen):
    assert not model.training and model.experiment_variant=='A2' and not model.restore_stages
    c={}
    def capture(key): return lambda m,a,o:c.update({key:o})
    hooks=[model.trajectory_mixer.register_forward_pre_hook(lambda m,a:c.update(l3=a[0])),
           model.trajectory_correlation.register_forward_hook(capture('corr')),
           model.trajectory_mixer.drift.register_forward_hook(capture('drift')),
           model.trajectory_mixer.value_proj.register_forward_hook(capture('value')),
           model.trajectory_mixer.value_out.register_forward_hook(capture('aligned')),
           model.trajectory_mixer.lag_weight_proj.register_forward_hook(capture('lag')),
           model.trajectory_mixer.align_proj.register_forward_hook(capture('fused_base')),
           model.trajectory_mixer.short_temporal.register_forward_hook(capture('short')),
           model.trajectory_mixer.register_forward_hook(capture('mixer')),
           model.decoder.register_forward_pre_hook(lambda m,a:c.update(decoder=a))]
    try: logits=model(batch)['seg']
    finally:
        for h in hooks:h.remove()
    err=float((logits.cpu()-cached).abs().max())
    if err != 0: raise AssertionError(f'cache reproduction must be bitwise exact before intervention; max={err}')
    bottleneck,skips=c['decoder']; identity=model.seg_head(model.decoder(bottleneck,skips))
    assert torch.equal(identity,logits) and torch.equal(skips[1],c['mixer']['output'])
    altered={}
    def save(key): return lambda m,a,o:altered.update({key:o})
    hooks=[model.trajectory_mixer.drift.register_forward_hook(save('drift')),
           model.trajectory_mixer.value_proj.register_forward_hook(save('value')),
           model.trajectory_mixer.value_out.register_forward_hook(save('aligned')),
           model.trajectory_mixer.lag_weight_proj.register_forward_hook(save('lag')),
           model.trajectory_mixer.align_proj.register_forward_hook(save('fused_base')),
           model.trajectory_mixer.short_temporal.register_forward_hook(save('short'))]
    try:
        out=model.trajectory_mixer(c['l3'], alignment_logits=fixed_frequency_logits(c['corr']['offset_logits'],model.trajectory_mixer.frequency_offsets),
                                  valid_mask=c['corr']['correlation_valid_mask'],confidence=c['corr']['trajectory_confidence'])['output']
    finally:
        for h in hooks:h.remove()
    for key in ('drift','value','lag'): assert torch.equal(c[key],altered[key]),key
    newskips=list(skips);newskips[1]=out
    fixed=model.seg_head(model.decoder(bottleneck,newskips))
    assert torch.isfinite(fixed).all()
    return c,altered,logits,fixed,out,err


def run(device):
    selection=json.loads((OUT/'selection.json').read_text()); launch=OUT/'launch.json'
    if launch.exists(): raise FileExistsError('existing launch; do not duplicate')
    a=selection['arms']['along']; assert digest(Path(a['checkpoint']))==a['checkpoint_sha256'] and digest(Path(a['config']))==a['config_sha256']
    write(launch,{'device':device,'pid':os.getpid(),'pgid':os.getpgrp(),
                  'source_commit':selection['source_commit'],'start_unix':time.time(),
                  'DO_NOT_RELAUNCH':True,'max_full_batches':4,'expected':['result.json','complete.json']})
    model=load_model(OmegaConf.load(a['config']),a['checkpoint'],device).eval()
    before=state_digest(model); rows=[]; plots=[]
    for name,pid in SELECTED.items():
        path=ALONG/'evaluation/cache/validation'/name
        assert digest(path)==selection['batches'][name]['along']
        batch=torch.load(path,map_location='cpu')
        c,alt,learned,fixed,fixed_mixer,err=replay(model,batch['network_input'].to(device),batch['seg'],pid)
        cor=c['corr']; lag=c['lag'].softmax(1); logits=cor['offset_logits']; valid=cor['correlation_valid_mask']
        op=logits.masked_fill(~valid,-1e4).softmax(2)*valid.float(); op=op/op.sum(2,keepdim=True).clamp_min(1e-8)
        alpha=float(model.trajectory_mixer._residual_scale());
        for i,meta in enumerate(batch['metadata']):
            if meta['pair_id'] != pid or meta['variant'] not in ('B','C','D'): continue
            target=target_track(meta); weak=np.asarray(target['true_off' if meta['variant']=='D' else 'weak'],bool)
            frame=int(np.flatnonzero(weak)[0]); qt=frame//4; center=qt*4+2
            qf=int(np.floor((float(target['f_emit_hz'][center])-float(meta.get('frequency_origin_hz',0)))/2))
            freq=np.asarray(target['f_emit_hz']); confidence=float(cor['trajectory_confidence'][i,0,qt,qf]); lagp=lag[i,:,qt,qf].cpu().tolist()
            lr=[]
            for li,l in enumerate([1,2,4,8]):
                s=(qt+l)*4+2; in_time=s<len(freq)
                if in_time:
                    source=bool(target['active'][s] and not target['unknown'][s] and not target['boundary'][s]);delta=float(freq[s]-freq[center])
                    same=support(delta); ns=set()
                    for tr in meta['line_tracks']:
                        if tr.get('role')=='background_neighbor' and tr['active'][s] and not tr['unknown'][s] and not tr['boundary'][s]: ns |= support(float(tr['f_emit_hz'][s]-freq[center]))
                else: source=False;delta=None;same=set();ns=set()
                p=op[i,li,:,qt,qf].cpu(); raw=cor['trajectory_correlation'][i,li,:,qt,qf].cpu()
                lr.append({'lag_seconds':4*l,'source_center':s if in_time else None,'time_valid':in_time,'source_active_known':source,
                           'source_weak':bool(target['weak'][s]) if in_time else None,'delta_hz':delta,
                           'same_support':sorted(same),'neighbor_support':sorted(ns),'overlap':bool(same&ns),
                           'correlation':raw.tolist(),'offset_probability':p.tolist(),'lag_weight':lagp[li],
                           'same_only_weight':float(p[list(same-ns)].sum()) if same-ns else 0.,
                           'neighbor_only_weight':float(p[list(ns-same)].sum()) if ns-same else 0.})
            def vec(v):return v[i,:,qt,qf].float().cpu()
            orig_fused=c['fused_base']+c['short']; fix_fused=alt['fused_base']+alt['short']
            drift=vec(c['drift']); original=vec(c['mixer']['output']); change=vec(fixed_mixer)
            denom=(alpha*confidence)
            row={'sample_id':meta['sample_id'],'event_frame':frame,'query_center':center,'query_center_event':bool(weak[center]),
                 'query_cell':[qt,qf],'center_active_known':bool(target['active'][center] and not target['unknown'][center] and not target['boundary'][center]),
                 'confidence':confidence,'residual_scale':alpha,'cache_max_abs':err,'lags':lr,
                 'aligned_change_norm':float((vec(c['aligned'])-vec(alt['aligned'])).norm()),
                 'aligned_orig_norm':float(vec(c['aligned']).norm()),'fused_change_norm':float((vec(orig_fused)-vec(fix_fused)).norm()),
                 'delta_change_norm':float(((original-drift)-(change-drift)).norm()/denom) if denom>0 else None,
                 'mixer_change_norm':float((original-change).norm()),'mixer_orig_residual_norm':float((original-drift).norm()),
                 'full_logits_mean_abs_change':float((learned[i]-fixed[i]).abs().mean()),
                 'shapes_original':shape_info(learned[i,0,frame].sigmoid().cpu(),meta,frame,a['threshold']),
                 'shapes_offset0':shape_info(fixed[i,0,frame].sigmoid().cpu(),meta,frame,a['threshold'])}
            row['probs_original']=learned[i,0,frame].sigmoid().cpu().tolist()
            row['probs_offset0']=fixed[i,0,frame].sigmoid().cpu().tolist()
            row['event_target_hz']=float(freq[frame]);rows.append(row)
        print('processed',name,pid,flush=True)
    assert len(rows)==12 and state_digest(model)==before and not any(p.grad is not None for p in model.parameters())
    write(OUT/'result.json',{'rows':rows,'model_state_unchanged':True,'lag_value_drift_identical':True,
                             'confidence_and_mask_reused':True,'new_encoder_batches':4,'identity_exact':True})
    write(OUT/'complete.json',{'state':'complete','end_unix':time.time(),'new_encoder_batches':4})


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    info=json.loads((OUT/'selection.json').read_text()); rows=json.loads((OUT/'result.json').read_text())['rows']
    for pid in SELECTED.values():
        row=next(r for r in rows if r['sample_id']==pid+':C');t=row['event_target_hz'];lo=max(0,int(t)-8);hi=min(256,int(t)+9)
        lag=max(row['lags'],key=lambda x:x['lag_weight']); fig,ax=plt.subplots(1,3,figsize=(12,3.5))
        ax[0].plot(range(lo,hi),row['probs_original'][lo:hi],label='learned');ax[0].plot(range(lo,hi),row['probs_offset0'][lo:hi],label='offset0')
        ax[0].axhline(info['arms']['along']['threshold'],ls=':',c='k');ax[0].axvline(t,c='c');ax[0].legend(fontsize=8);ax[0].set(xlabel='Hz',ylabel='probability',title='event frame')
        ax[1].bar(range(-3,4),lag['correlation']);ax[1].set(xlabel='offset (2 Hz)',title='raw correlation, dominant lag')
        ax[2].bar(range(-3,4),lag['offset_probability']);ax[2].set(xlabel='offset (2 Hz)',title=f"readout, lag {lag['lag_seconds']} s, w={lag['lag_weight']:.3f}")
        fig.suptitle(f"{pid} C; frame={row['event_frame']}; center={row['query_center']}; center-event={row['query_center_event']}")
        fig.tight_layout();fig.savefig(OUT/(pid.split(':')[-1]+'.png'),dpi=140);plt.close(fig)


def table():
    rows=json.loads((OUT/'result.json').read_text())['rows']
    dest=OUT/'query_evidence.csv'
    if dest.exists(): raise FileExistsError(dest)
    records=[]
    for row in rows:
        for lag in row['lags']:
            v={k:row[k] for k in ('sample_id','event_frame','query_center','query_center_event',
                                   'center_active_known','confidence','residual_scale','aligned_change_norm',
                                   'aligned_orig_norm','fused_change_norm','delta_change_norm','mixer_change_norm',
                                   'mixer_orig_residual_norm','full_logits_mean_abs_change')}
            v.update(lag)
            for k in ('same_support','neighbor_support'):
                v[k]=json.dumps([i-3 for i in v[k]])
            for k in ('correlation','offset_probability'): v[k]=json.dumps(v[k])
            records.append(v)
    with dest.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    print(f'{len(records)} query-lag rows; saved {dest}')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','run','plot','table']);parser.add_argument('--device',default='cuda:0');args=parser.parse_args()
    torch.set_num_threads(2)
    {'prepare':prepare,'run':lambda:run(args.device),'plot':plot,'table':table}[args.stage]()
