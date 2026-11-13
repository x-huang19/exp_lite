#!/usr/bin/env python
"""Predefined B/D bidirectional input intervention on frozen pressure pairs."""
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.motion_pressure_replay import PAIR,VARIANTS,LAGS
from scripts.motion_evidence_data import digest
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_coordinate_probe import state_digest
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajectory_readout_results import weak_outcomes
from src.data.preprocess.spec_augment import generate_spec_v4_mainline
from src.experiments.run_artifacts import write_json_atomic
from src.metrics.line_temporal_diagnostics import temporal_scene


@torch.no_grad()
def run(prior,previous,out):
    assert (prior/'complete.json').exists() and (previous/'complete.json').exists() and not out.exists()
    plan=json.loads((prior/'selection.json').read_text());ident=json.loads((prior/'launch.json').read_text())
    reference=json.loads((previous/'evidence.json').read_text());original=json.loads((prior/'evidence.json').read_text())
    noctx={r['pair']['pair_id']:r for r in reference['results']}; pressure={r['pair']['pair_id']:r for r in original['results']}
    assert digest(prior/'selection.json')==ident['selection_sha256'] and len(plan['rows'])==len(noctx)==len(pressure)==32
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='3'
    out.mkdir(exist_ok=False)
    write_json_atomic(str(out/'launch.json'),{'pid':os.getpid(),'pgid':os.getpgrp(),'start_unix':time.time(),
      'selection_sha256':digest(prior/'selection.json'),'baseline_evidence_sha256':digest(previous/'evidence.json'),
      'original_evidence_sha256':digest(prior/'evidence.json'),'spatial_core_radius_bins':2,'spatial_taper_bins':2,
      'event_frame_weights':[.5,1.,1.,.5], 'rule':'linear magnitude crossfade; no replacement outside event window; adapter unchanged; L3 correction removed in all conditions',
      'DO_NOT_RELAUNCH':True})
    torch.set_num_threads(2);install_vectorized_ota();models={};thresholds={}
    for arm in ('control','supervised'):
        d=PAIR/arm;ckpt=d/'lightning_logs/version_0/checkpoints/last.ckpt';cfg=d/'resolved_config.yaml'
        assert digest(ckpt)==ident['models'][arm]['checkpoint_sha256'] and digest(cfg)==ident['models'][arm]['config_sha256']
        thresholds[arm]=json.loads((d/'evaluation/threshold.json').read_text())['threshold']
        assert thresholds[arm]==ident['models'][arm]['threshold']
        models[arm]=load_model(OmegaConf.load(cfg),str(ckpt),'cuda:0').eval()
    before={a:state_digest(m) for a,m in models.items()};results=[]
    for row in plan['rows']:
        pid=row['pair_id'];assert row==noctx[pid]['pair']==pressure[pid]['pair']
        q=row['q_frame'];lag=row['lag_seconds'];sign=1 if row['direction']=='up' else -1
        track=120.+sign*3.*np.clip((np.arange(256)-q)/lag,0.,1.)
        noise=np.random.default_rng(row['background_seed']).standard_normal(256*2000)
        samples=[];metas=[];labels=[]
        for variant in VARIANTS:
            spec,label,meta=generate_spec_v4_mainline(snr=-20,variant=variant,seed=row['seed'],split='pressure',scene_id=pid,
              external_background=noise,injected_tracks=[track],fade_frames=[4],fade_db=[12.],
              neighbor_spacing_hz=[4.],neighbor_delta_db=12.,background_boost_db=0.,dynamics_version='compact_motion_v1',
              motion_fade_fraction=0.,motion_evidence={'neighbor_side':'balanced','background_type':'white'})
            assert meta['fade_start_frame']==q and np.isfinite(spec).all()
            samples.append(torch.from_numpy(spec).unsqueeze(0));metas.append(meta);labels.append(label)
        assert all(np.isclose(m['background_power'],metas[0]['background_power'],rtol=1e-6) for m in metas)
        assert np.all(metas[1]['line_tracks'][0]['weak'][q:q+4]) and np.all(metas[3]['line_tracks'][0]['true_off'][q:q+4])
        assert len(metas[1]['line_tracks'])==len(metas[3]['line_tracks'])==1
        assert np.array_equal(metas[1]['line_tracks'][0]['f_emit_hz'],metas[3]['line_tracks'][0]['f_emit_hz'])
        data=torch.stack(samples);blend=torch.zeros_like(data[1]);grid=torch.arange(256)
        for j,tw in enumerate((.5,1.,1.,.5)):
            center=int(np.floor(track[q+j]));distance=(grid-center).abs()
            weights=torch.where(distance<=2,1.,torch.where(distance==3,2/3,torch.where(distance==4,1/3,0.)))
            blend[0,q+j]=tw*weights
        active=blend[0]>0
        for i in (1,3):assert np.asarray(metas[i]['valid_mask'])[active.numpy()].all()
        for t in range(q,q+4):
            cell=int(np.floor(track[t]));assert labels[1][t,cell]>.5 and labels[3][t,cell]==0
        changed=data.clone();changed[1]=data[1]*(1-blend)+data[3]*blend;changed[3]=data[3]*(1-blend)+data[1]*blend
        assert torch.equal(changed[1][blend==0],data[1][blend==0]) and torch.equal(changed[3][blend==0],data[3][blend==0])
        def edge_diagnostics(idx):
            base=data[idx,0];x=changed[idx,0];m=active
            mt=m[1:]!=m[:-1];mf=m[:,1:]!=m[:,:-1]
            edge_t=((x[1:]-x[:-1])-(base[1:]-base[:-1])).abs()[mt]
            edge_f=((x[:,1:]-x[:,:-1])-(base[:,1:]-base[:,:-1])).abs()[mf]
            return {'input_mean_abs_change':float((x-base).abs()[m].mean()),
              'temporal_edge_gradient_delta_mean':float(edge_t.mean()),'frequency_edge_gradient_delta_mean':float(edge_f.mean()),
              'reference_frame_median':float(base[q:q+4].median())}
        record={'pair':row,'mask':{'valid_support_pixels':int(active.sum()),'time_weights':[.5,1.,1.,.5]},
                'input_edges':{'B':edge_diagnostics(1),'D':edge_diagnostics(3)},'arms':{}}
        for arm,model in models.items():
            def forward(batch):
                cap={};mix=model.trajectory_mixer;corr=model.trajectory_correlation
                def h(k):return lambda m,a,o:cap.update({k:o})
                hooks=[corr.register_forward_hook(h('corr')),mix.register_forward_hook(h('mix')),
                       mix.drift.register_forward_hook(h('drift')),model.input_adapter.register_forward_hook(h('adapter')),
                       model.decoder.register_forward_pre_hook(lambda m,a:cap.update({'decoder':a}))]
                try:normal=model(batch.to('cuda:0'))['seg']
                finally:
                    for x in hooks:x.remove()
                bottleneck,skips=cap['decoder'];identity=model.seg_head(model.decoder(bottleneck,skips))
                assert torch.equal(normal,identity) and torch.equal(skips[1],cap['mix']['output'])
                sk=list(skips);sk[1]=cap['drift'];no_corr=model.seg_head(model.decoder(bottleneck,sk))
                assert torch.isfinite(no_corr).all()
                return normal,no_corr,cap
            normal,base,ca=forward(data);swapped_normal,swap,cb=forward(changed)
            assert torch.equal(base[[0,2,4]],swap[[0,2,4]])
            old=noctx[pid]['arms'][arm]['events'];th=thresholds[arm]
            for j,v in enumerate(VARIANTS):
                z=temporal_scene(normal[j,0].cpu(),metas[j],th);z2=temporal_scene(base[j,0].cpu(),metas[j],th)
                assert z==old[v]['original'] and z2==old[v]['no_correction'],(pid,arm,v,'baseline metrics')
                if v in ('B','C'):
                    assert weak_outcomes(base[j,0].cpu(),metas[j],th)==old[v]['weak']['no_correction']
            c=ca['corr'];li=LAGS.index(lag);qt=q//4;qf=pressure[pid]['geometry']['query_cell']
            prob=c['offset_logits'].float().masked_fill(~c['correlation_valid_mask'],-1e4).softmax(2)*c['correlation_valid_mask'].float()
            prob=prob/prob.sum(2,keepdim=True).clamp_min(1e-8)
            assert np.allclose(prob[2,li,:,qt,qf].cpu().numpy(),pressure[pid]['arms'][arm]['offset_probabilities'],rtol=1e-6,atol=1e-7)
            sub={}
            for variant,j in (('B',1),('D',3)):
                a=base[j,0].float().cpu();b=swap[j,0].float().cpu()
                ar=ca['adapter'][j].float().cpu();br=cb['adapter'][j].float().cpu()
                tm=torch.zeros_like(a,dtype=torch.bool);tm[q:q+4]=True
                core=active;outside_time=~tm;outside_support=tm&~core
                def avg(x,m):return float(x[m].abs().mean()) if m.any() else 0.
                local=[]
                for t in range(q,q+4):
                    f=int(np.floor(track[t]));local.append({'frame':t,'weight':float(blend[0,t,f]),
                      'original_logit':float(a[t,max(0,f-2):f+3].max()),'swapped_logit':float(b[t,max(0,f-2):f+3].max()),
                      'original_prob':float(a[t,max(0,f-2):f+3].sigmoid().max()),'swapped_prob':float(b[t,max(0,f-2):f+3].sigmoid().max())})
                event={'original':temporal_scene(a,metas[j],th),'swapped':temporal_scene(b,metas[j],th),
                  'local':local,'logit_delta_mean_abs_outside_event':avg(b-a,outside_time),
                  'logit_delta_mean_abs_event_outside_support':avg(b-a,outside_support),
                  'adapter_channel_delta_mean_abs_outside_event':[avg(br[k]-ar[k],outside_time) for k in range(ar.shape[0])],
                  'adapter_channel_delta_mean_abs_event_outside_support':[avg(br[k]-ar[k],outside_support) for k in range(ar.shape[0])]}
                if variant=='B':event['weak']={'original':weak_outcomes(a,metas[j],th),'swapped':weak_outcomes(b,metas[j],th)}
                sub[variant]=event
            record['arms'][arm]=sub
        results.append(record);print('completed',pid,flush=True)
    assert all(state_digest(m)==before[a] and not any(p.grad is not None for p in m.parameters()) for a,m in models.items())
    write_json_atomic(str(out/'evidence.json'),{'results':results,'thresholds':thresholds,
      'limits':'synthetic pressure; same no-L3-correction condition; D receiving B is counterfactual positive content, so its D-label match is not true-off false alarm; prior stress inputs and full logits not saved'})
    write_json_atomic(str(out/'complete.json'),{'state':'complete','pairs':len(results),'arms':2})


if __name__=='__main__':run(*(Path(x).resolve() for x in sys.argv[1:]))
