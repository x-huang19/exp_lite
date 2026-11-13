#!/usr/bin/env python
"""Extract predeclared local L5 features for frozen pressure pairs."""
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
def run(prior,previous,swap,out):
    assert (prior/'complete.json').exists() and (previous/'complete.json').exists() and (swap/'complete.json').exists() and not out.exists()
    plan=json.loads((prior/'selection.json').read_text());identity=json.loads((prior/'launch.json').read_text())
    baseline=json.loads((previous/'evidence.json').read_text());pressure=json.loads((prior/'evidence.json').read_text())
    swaps=json.loads((swap/'evidence.json').read_text())
    base={r['pair']['pair_id']:r for r in baseline['results']};old={r['pair']['pair_id']:r for r in pressure['results']};sx={r['pair']['pair_id']:r for r in swaps['results']}
    assert digest(prior/'selection.json')==identity['selection_sha256'] and len(plan['rows'])==len(base)==len(old)==len(sx)==32
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='3';out.mkdir(exist_ok=False)
    write_json_atomic(str(out/'launch.json'),{'pid':os.getpid(),'pgid':os.getpgrp(),'start_unix':time.time(),
      'selection_sha256':digest(prior/'selection.json'),'baseline_evidence_sha256':digest(previous/'evidence.json'),
      'swap_evidence_sha256':digest(swap/'evidence.json'),'coordinate':'time floor(q/16), frequency floor(f(q)/8); fixed local L5 vector',
      'probe':'pairwise ridge regression on B-D differences, four replicate-stratified pair folds, train-fold standardization, lambda=1, 4096 label permutations',
      'DO_NOT_RELAUNCH':True})
    torch.set_num_threads(2);install_vectorized_ota();models={};thresholds={}
    for arm in ('control','supervised'):
        d=PAIR/arm;ckpt=d/'lightning_logs/version_0/checkpoints/last.ckpt';cfg=d/'resolved_config.yaml'
        assert digest(ckpt)==identity['models'][arm]['checkpoint_sha256'] and digest(cfg)==identity['models'][arm]['config_sha256']
        thresholds[arm]=json.loads((d/'evaluation/threshold.json').read_text())['threshold']
        assert thresholds[arm]==identity['models'][arm]['threshold']
        models[arm]=load_model(OmegaConf.load(cfg),str(ckpt),'cuda:0').eval()
    before={a:state_digest(m) for a,m in models.items()};features={a:[] for a in models};records=[]
    for row in plan['rows']:
        pid=row['pair_id'];assert row==base[pid]['pair']==old[pid]['pair']==sx[pid]['pair']
        q=row['q_frame'];lag=row['lag_seconds'];sign=1 if row['direction']=='up' else -1
        track=120.+sign*3.*np.clip((np.arange(256)-q)/lag,0.,1.)
        noise=np.random.default_rng(row['background_seed']).standard_normal(256*2000)
        samples=[];metas=[];labels=[]
        for variant in VARIANTS:
            spec,label,meta=generate_spec_v4_mainline(snr=-20,variant=variant,seed=row['seed'],split='pressure',scene_id=pid,
              external_background=noise,injected_tracks=[track],fade_frames=[4],fade_db=[12.],neighbor_spacing_hz=[4.],
              neighbor_delta_db=12.,background_boost_db=0.,dynamics_version='compact_motion_v1',motion_fade_fraction=0.,
              motion_evidence={'neighbor_side':'balanced','background_type':'white'})
            assert meta['fade_start_frame']==q and np.isfinite(spec).all()
            samples.append(torch.from_numpy(spec).unsqueeze(0));metas.append(meta);labels.append(label)
        assert all(np.isclose(m['background_power'],metas[0]['background_power'],rtol=1e-6) for m in metas)
        assert np.all(metas[1]['line_tracks'][0]['weak'][q:q+4]) and np.all(metas[3]['line_tracks'][0]['true_off'][q:q+4])
        assert np.array_equal(metas[1]['line_tracks'][0]['f_emit_hz'],metas[3]['line_tracks'][0]['f_emit_hz'])
        for t in range(q,q+4):
            f=int(np.floor(track[t]));assert metas[1]['valid_mask'][t,f] and metas[3]['valid_mask'][t,f]
            assert labels[1][t,f]>.5 and labels[3][t,f]==0
        inp=torch.stack(samples).to('cuda:0');record={'pair':row,'l5_time_index':q//16,
            'l5_frequency_index':int(np.floor(track[q]/8)),'fold':int(pid.rsplit(':',1)[1])}
        for arm,model in models.items():
            cap={};mix=model.trajectory_mixer;corr=model.trajectory_correlation
            def h(k):return lambda m,a,o:cap.update({k:o})
            hs=[corr.register_forward_hook(h('corr')),mix.register_forward_hook(h('mix')),
                mix.drift.register_forward_hook(h('drift')),
                model.decoder.register_forward_pre_hook(lambda m,a:cap.update({'decoder':a}))]
            try:original=model(inp)['seg']
            finally:
                for hook in hs:hook.remove()
            bottleneck,skips=cap['decoder'];assert tuple(bottleneck.shape[1:])==(512,16,32)
            assert torch.equal(skips[1],cap['mix']['output']) and torch.equal(model.seg_head(model.decoder(bottleneck,skips)),original)
            own=list(skips);own[1]=cap['drift'];result=model.seg_head(model.decoder(bottleneck,own));th=thresholds[arm]
            for j,v in enumerate(VARIANTS):
                assert temporal_scene(original[j,0].cpu(),metas[j],th)==base[pid]['arms'][arm]['events'][v]['original']
                assert temporal_scene(result[j,0].cpu(),metas[j],th)==base[pid]['arms'][arm]['events'][v]['no_correction']
                if v in ('B','C'):assert weak_outcomes(result[j,0].cpu(),metas[j],th)==base[pid]['arms'][arm]['events'][v]['weak']['no_correction']
            c=cap['corr'];li=LAGS.index(lag);qt=q//4;qf=old[pid]['geometry']['query_cell']
            p=c['offset_logits'].float().masked_fill(~c['correlation_valid_mask'],-1e4).softmax(2)*c['correlation_valid_mask'].float()
            p=p/p.sum(2,keepdim=True).clamp_min(1e-8)
            assert np.allclose(p[2,li,:,qt,qf].cpu().numpy(),old[pid]['arms'][arm]['offset_probabilities'],rtol=1e-6,atol=1e-7)
            tt=record['l5_time_index'];ff=record['l5_frequency_index'];vec=bottleneck[[1,3],:,tt,ff].float().cpu().numpy()
            assert vec.shape==(2,512) and np.isfinite(vec).all();features[arm].append(vec)
        records.append(record);print('completed',pid,flush=True)
    assert all(state_digest(m)==before[a] and not any(p.grad is not None for p in m.parameters()) for a,m in models.items())
    np.savez_compressed(out/'l5_local_features.npz',**{a:np.stack(v) for a,v in features.items()})
    write_json_atomic(str(out/'records.json'),{'rows':records,'thresholds':thresholds,'checks':'all pressure outcomes, selected probabilities and same-pass decoder replay',
      'limits':'old complete input/logits not saved; local L5 point is coarse and GroupNorm globally coupled; feature choice is offline using truth'})
    write_json_atomic(str(out/'complete.json'),{'state':'complete','pairs':len(records),'arms':2})


if __name__=='__main__':run(*(Path(x).resolve() for x in sys.argv[1:]))
