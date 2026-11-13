#!/usr/bin/env python
"""Pre-registered synthetic paired motion pressure test; no training."""
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.motion_zero_offset_pool import geometry
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_coordinate_probe import fixed_frequency_logits, state_digest
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajectory_readout_results import weak_outcomes
from scripts.motion_evidence_data import digest
from src.data.preprocess.spec_augment import generate_spec_v4_mainline
from src.experiments.run_artifacts import write_json_atomic
from src.metrics.line_temporal_diagnostics import temporal_scene

BASE=ROOT/'runs/motion_correspondence_20261104'
PAIR=BASE/'paired_supervision_20261105/recovery_20261105/recovery_epoch10_20261105/supervised_resume11_20261112'
LAGS=(4,8,16,32); OFFSETS=tuple(range(-3,4)); VARIANTS=('A','B','C','D','H0')


def write(path,obj):write_json_atomic(str(path),obj)


def fade_start(seed):
    rng=np.random.default_rng(seed+307); length=int(rng.choice(np.array([4],dtype=np.int64)))
    return int(rng.integers(1,max(2,256-length)))


def prepare(out):
    rows=[];seed=820000
    for lag in LAGS:
        for sign in (-1,1):
            for replicate in range(4):
                while True:
                    q=fade_start(seed)
                    if q%4==0 and 20<=q<=184:break
                    seed+=1
                rows.append({'pair_id':f'pressure:{lag}:{sign}:{replicate}', 'seed':seed,
                  'q_frame':q,'lag_seconds':lag,'direction':'up' if sign>0 else 'down',
                  'delta_hz':3.*sign,'slope_hz_per_second':3.*sign/lag,'frequency_anchor_hz':120.,
                  'background_seed':seed+1000000,'fade_frames':4,'fade_db':12.,'neighbor_offset_hz':4.})
                seed+=1
    assert len(rows)==32 and len({r['seed'] for r in rows})==32
    out.mkdir(exist_ok=False)
    write(out/'selection.json',{'rule':'32 predetermined pairs, 4 each for 4 lags x two directions; seeds selected only by event phase and time bounds',
      'model_output_used':False,'track':'linear transition of signed 3Hz over lag; constant before and after',
      'background':'per-pair deterministic white waveform shared across five variants; burst=0',
      'snr_db':-20.,'neighbor_delta_db':12.,'boundary':'stress-test assumed motion, not natural prevalence or empirically calibrated',
      'variants':list(VARIANTS),'rows':rows})


@torch.no_grad()
def run(out):
    plan=json.loads((out/'selection.json').read_text());assert not (out/'launch.json').exists()
    models={};ids={};torch.set_num_threads(2);install_vectorized_ota()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='3'
    for arm in ('control','supervised'):
        d=PAIR/arm;ckpt=d/'lightning_logs/version_0/checkpoints/last.ckpt';cfg=d/'resolved_config.yaml'
        c=torch.load(ckpt,map_location='cpu');assert (c['epoch'],c['global_step'])==(26,36450);del c
        ids[arm]={'checkpoint_sha256':digest(ckpt),'config_sha256':digest(cfg),
                  'threshold':json.loads((d/'evaluation/threshold.json').read_text())['threshold']}
        models[arm]=load_model(OmegaConf.load(cfg),str(ckpt),'cuda:0').eval()
    before={a:state_digest(m) for a,m in models.items()}
    write(out/'launch.json',{'pid':os.getpid(),'pgid':os.getpgrp(),'time':time.time(),
      'selection_sha256':digest(out/'selection.json'),'models':ids,'DO_NOT_RELAUNCH':True})
    # Verify execution precision and historical frozen logits before new scenes.
    replay={}
    for arm,model in models.items():
        old=torch.load(PAIR/arm/'evaluation/cache/test/0000.pt',map_location='cpu')
        logits=model(old['network_input'].to('cuda:0'))['seg']
        err=float((logits-old['seg'].to('cuda:0')).abs().max());assert err==0,(arm,err)
        replay[arm]=err
    results=[]
    for row in plan['rows']:
        seed=row['seed'];q=row['q_frame'];lag=row['lag_seconds'];sign=1 if row['direction']=='up' else -1
        track=120.+sign*3.*np.clip((np.arange(256)-q)/lag,0.,1.)
        background=np.random.default_rng(row['background_seed']).standard_normal(256*2000)
        samples=[];meta=[]
        for variant in VARIANTS:
            spec,label,m=generate_spec_v4_mainline(snr=-20,variant=variant,seed=seed,split='pressure',scene_id=row['pair_id'],
              external_background=background,injected_tracks=[track],fade_frames=[4],fade_db=[12.],
              neighbor_spacing_hz=[4.],neighbor_delta_db=12.,background_boost_db=0.,dynamics_version='compact_motion_v1',
              motion_fade_fraction=0.,motion_evidence={'neighbor_side':'balanced','background_type':'white'})
            assert m['fade_start_frame']==q and np.isfinite(spec).all()
            samples.append(torch.from_numpy(spec).unsqueeze(0));meta.append(m)
        assert all(np.isclose(m['background_power'],meta[0]['background_power'],rtol=1e-6) for m in meta)
        assert np.all(meta[1]['line_tracks'][0]['weak'][q:q+4]) and np.all(meta[3]['line_tracks'][0]['true_off'][q:q+4])
        geom,_=geometry({'tracks':meta[2]['line_tracks']})
        valid=[e for e in geom if e['q_frame']==q and e['lag_seconds']==lag and 0 not in e['same_support']]
        assert len(valid)==1,(row,valid);g=valid[0]
        assert meta[2]['valid_mask'][q:q+4,2*g['query_cell']:2*g['query_cell']+2].all()
        assert meta[2]['valid_mask'][q+lag:q+lag+4,2*g['source_cell']:2*g['source_cell']+2].all()
        item={'pair':row,'geometry':g,'arms':{}}
        inputs=torch.stack(samples).to('cuda:0')
        for arm,model in models.items():
            cap={};mix=model.trajectory_mixer;corr=model.trajectory_correlation
            def h(k):return lambda m,a,o:cap.update({k:o})
            def pre(k):return lambda m,a:cap.update({k:a[0]})
            hs=[corr.register_forward_hook(h('corr')),mix.register_forward_pre_hook(pre('l3')),
                mix.register_forward_hook(h('mix')),mix.drift.register_forward_hook(h('drift')),
                mix.value_proj.register_forward_hook(h('value')),mix.lag_weight_proj.register_forward_hook(h('lag')),
                mix.value_out.register_forward_pre_hook(pre('context')),mix.align_proj.register_forward_hook(h('fused')),
                model.decoder.register_forward_pre_hook(lambda m,a:cap.update({'decoder':a}))]
            try:original=model(inputs)['seg']
            finally:
                for hook in hs:hook.remove()
            bottleneck,skips=cap['decoder'];identity=model.seg_head(model.decoder(bottleneck,skips))
            assert torch.equal(identity,original) and torch.equal(skips[1],cap['mix']['output'])
            change={}
            def h2(k):return lambda m,a,o:change.update({k:o})
            def p2(k):return lambda m,a:change.update({k:a[0]})
            hs=[mix.drift.register_forward_hook(h2('drift')),mix.value_proj.register_forward_hook(h2('value')),
                mix.lag_weight_proj.register_forward_hook(h2('lag')),mix.value_out.register_forward_pre_hook(p2('context')),
                mix.align_proj.register_forward_hook(h2('fused'))]
            c=cap['corr']
            try:alter=mix(cap['l3'],alignment_logits=fixed_frequency_logits(c['offset_logits'],OFFSETS),
                          valid_mask=c['correlation_valid_mask'],confidence=c['trajectory_confidence'])['output']
            finally:
                for hook in hs:hook.remove()
            assert all(torch.equal(cap[k],change[k]) for k in ('drift','value','lag'))
            sk=list(skips);sk[1]=alter;zero=model.seg_head(model.decoder(bottleneck,sk))
            probs=c['offset_logits'].float().masked_fill(~c['correlation_valid_mask'],-1e4).softmax(2)*c['correlation_valid_mask'].float()
            probs=probs/probs.sum(2,keepdim=True).clamp_min(1e-8)
            i=2;qt=q//4;qf=g['query_cell'];li=LAGS.index(lag);mask=c['correlation_valid_mask'][i,li,:,qt,qf]
            assert bool(mask.all());p=probs[i,li,:,qt,qf];raw=c['trajectory_correlation'][i,li,:,qt,qf]
            neighbor=meta[i]['line_tracks'][1];other={o for t in range(q+lag,q+lag+4) for o in OFFSETS
              if abs((float(neighbor['f_emit_hz'][t])-2*qf)/2-o)<1}
            same=set(g['same_support']);assert same and other and not same&other and 0 not in same
            si=[OFFSETS.index(o) for o in sorted(same)];ni=[OFFSETS.index(o) for o in sorted(other)]
            events={};th=ids[arm]['threshold']
            for j,v in enumerate(VARIANTS):
                a=original[j,0].float().cpu();b=zero[j,0].float().cpu()
                ev={'original':temporal_scene(a,meta[j],th),'offset0':temporal_scene(b,meta[j],th),
                    'mean_abs_logit_delta':float((a-b).abs().mean())}
                if v in ('B','C'):ev['weak']={'original':weak_outcomes(a,meta[j],th),'offset0':weak_outcomes(b,meta[j],th)}
                if v=='H0':ev['alarm']={'original':bool((a.sigmoid()>th).any()),'offset0':bool((b.sigmoid()>th).any())}
                events[v]=ev
            item['arms'][arm]={'same_offsets':sorted(same),'neighbor_offsets':sorted(other),
              'raw_scores':raw.cpu().tolist(),'offset_probabilities':p.cpu().tolist(),
              'same_mass':float(p[si].sum()),'neighbor_mass':float(p[ni].sum()),
              'same_best_raw':float(raw[si].max()),'neighbor_best_raw':float(raw[ni].max()),
              'winner':OFFSETS[int(p.argmax())],'lag_weight':float(cap['lag'][i,:,qt,qf].softmax(0)[li]),
              'context_delta_norm':float((cap['context'][i,:,qt,qf]-change['context'][i,:,qt,qf]).norm()),
              'fused_delta_norm':float((cap['fused'][i,:,qt,qf]-change['fused'][i,:,qt,qf]).norm()),
              'skip_delta_norm':float((cap['mix']['output'][i,:,qt,qf]-alter[i,:,qt,qf]).norm()),'events':events}
        results.append(item)
        print('completed',row['pair_id'],flush=True)
    assert all(state_digest(m)==before[a] and not any(p.grad is not None for p in m.parameters()) for a,m in models.items())
    write(out/'evidence.json',{'cache_replay_max_abs':replay,'results':results,
      'limitations':'synthetic stress only; V source purity unproven; global offset0 affects boundaries and decoder coupling'})
    write(out/'complete.json',{'state':'complete','pairs':len(results),'models':ids})


if __name__=='__main__':
    mode,path=sys.argv[1:];{'prepare':prepare,'run':run}[mode](Path(path).resolve())
