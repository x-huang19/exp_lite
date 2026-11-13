#!/usr/bin/env python
"""Remove the entire L3 temporal correction on frozen pressure scenes."""
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.motion_pressure_replay import PAIR,VARIANTS,OFFSETS,LAGS
from scripts.motion_evidence_data import digest
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_coordinate_probe import state_digest
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajectory_readout_results import weak_outcomes
from src.data.preprocess.spec_augment import generate_spec_v4_mainline
from src.experiments.run_artifacts import write_json_atomic
from src.metrics.line_temporal_diagnostics import temporal_scene


@torch.no_grad()
def run(prior,out):
    assert (prior/'complete.json').is_file() and not out.exists()
    plan=json.loads((prior/'selection.json').read_text())
    identity=json.loads((prior/'launch.json').read_text())
    previous=json.loads((prior/'evidence.json').read_text())
    assert digest(prior/'selection.json')==identity['selection_sha256']
    prior_by_id={x['pair']['pair_id']:x for x in previous['results']}
    assert len(prior_by_id)==len(plan['rows'])==32
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='3'
    out.mkdir(exist_ok=False)
    write_json_atomic(str(out/'launch.json'),{'pid':os.getpid(),'pgid':os.getpgrp(),
      'prior_selection_sha256':digest(prior/'selection.json'),'prior_evidence_sha256':digest(prior/'evidence.json'),
      'intervention':'replace L3 mixer skip output with its original drift output; remove mixed-fused temporal correction globally',
      'start_unix':time.time(),'DO_NOT_RELAUNCH':True})
    torch.set_num_threads(2);install_vectorized_ota();models={};thresholds={}
    for arm in ('control','supervised'):
        d=PAIR/arm;ckpt=d/'lightning_logs/version_0/checkpoints/last.ckpt';cfg=d/'resolved_config.yaml'
        assert digest(ckpt)==identity['models'][arm]['checkpoint_sha256']
        assert digest(cfg)==identity['models'][arm]['config_sha256']
        thresholds[arm]=json.loads((d/'evaluation/threshold.json').read_text())['threshold']
        assert thresholds[arm]==identity['models'][arm]['threshold']
        models[arm]=load_model(OmegaConf.load(cfg),str(ckpt),'cuda:0').eval()
    before={a:state_digest(m) for a,m in models.items()};results=[];checks=[]
    for row in plan['rows']:
        old=prior_by_id[row['pair_id']];assert old['pair']==row
        q=row['q_frame'];lag=row['lag_seconds'];sign=1 if row['direction']=='up' else -1
        track=120.+sign*3.*np.clip((np.arange(256)-q)/lag,0.,1.)
        noise=np.random.default_rng(row['background_seed']).standard_normal(256*2000)
        samples=[];metadata=[]
        for variant in VARIANTS:
            spec,label,meta=generate_spec_v4_mainline(snr=-20,variant=variant,seed=row['seed'],split='pressure',scene_id=row['pair_id'],
              external_background=noise,injected_tracks=[track],fade_frames=[4],fade_db=[12.],
              neighbor_spacing_hz=[4.],neighbor_delta_db=12.,background_boost_db=0.,dynamics_version='compact_motion_v1',
              motion_fade_fraction=0.,motion_evidence={'neighbor_side':'balanced','background_type':'white'})
            assert meta['fade_start_frame']==q and np.isfinite(spec).all()
            samples.append(torch.from_numpy(spec).unsqueeze(0));metadata.append(meta)
        assert np.all(metadata[1]['line_tracks'][0]['weak'][q:q+4])
        assert np.all(metadata[3]['line_tracks'][0]['true_off'][q:q+4])
        assert all(np.isclose(m['background_power'],metadata[0]['background_power'],rtol=1e-6) for m in metadata)
        inputs=torch.stack(samples).to('cuda:0');item={'pair':row,'arms':{}}
        for arm,model in models.items():
            captured={};mix=model.trajectory_mixer;corr=model.trajectory_correlation
            def hook(key):return lambda m,a,o:captured.update({key:o})
            hs=[corr.register_forward_hook(hook('corr')),mix.register_forward_hook(hook('mix')),
                mix.drift.register_forward_hook(hook('drift')),
                model.decoder.register_forward_pre_hook(lambda m,a:captured.update({'decoder':a}))]
            try:original=model(inputs)['seg']
            finally:
                for h in hs:h.remove()
            bottleneck,skips=captured['decoder'];identity_logits=model.seg_head(model.decoder(bottleneck,skips))
            assert torch.equal(identity_logits,original) and torch.equal(skips[1],captured['mix']['output'])
            changed=list(skips);changed[1]=captured['drift']
            removed=model.seg_head(model.decoder(bottleneck,changed))
            assert torch.isfinite(removed).all()
            c=captured['corr'];li=LAGS.index(lag);qt=q//4;qf=old['geometry']['query_cell']
            mask=c['correlation_valid_mask'][2,li,:,qt,qf];assert bool(mask.all())
            probs=c['offset_logits'].float().masked_fill(~c['correlation_valid_mask'],-1e4).softmax(2)*c['correlation_valid_mask'].float()
            probs=probs/probs.sum(2,keepdim=True).clamp_min(1e-8)
            p=probs[2,li,:,qt,qf].cpu().numpy();ref=np.asarray(old['arms'][arm]['offset_probabilities'])
            assert np.allclose(p,ref,rtol=1e-6,atol=1e-7),(row['pair_id'],arm,float(np.max(np.abs(p-ref))))
            events={}
            for j,v in enumerate(VARIANTS):
                a=original[j,0].float().cpu();b=removed[j,0].float().cpu();th=thresholds[arm]
                before_event=temporal_scene(a,metadata[j],th)
                assert before_event==old['arms'][arm]['events'][v]['original'],(row['pair_id'],arm,v,'temporal mismatch')
                ev={'original':before_event,'no_correction':temporal_scene(b,metadata[j],th),
                    'mean_abs_logit_delta':float((a-b).abs().mean()),'max_abs_logit_delta':float((a-b).abs().max())}
                if v in ('B','C'):
                    weak=weak_outcomes(a,metadata[j],th)
                    assert weak==old['arms'][arm]['events'][v]['weak']['original'],(row['pair_id'],arm,v,'weak mismatch')
                    ev['weak']={'original':weak,'no_correction':weak_outcomes(b,metadata[j],th)}
                if v=='H0':
                    a_alarm=bool((a.sigmoid()>th).any());assert a_alarm==old['arms'][arm]['events'][v]['alarm']['original']
                    ev['alarm']={'original':a_alarm,'no_correction':bool((b.sigmoid()>th).any())}
                events[v]=ev
            item['arms'][arm]={'events':events,'query_probability_max_abs_difference':float(np.max(np.abs(p-ref))),
              'skip_correction_norm':float((skips[1][2,:,qt,qf]-captured['drift'][2,:,qt,qf]).norm())}
            checks.append({'pair_id':row['pair_id'],'arm':arm,'identity_decoder_exact':True,
                           'prior_outcomes_equal':True,'prior_query_probabilities_equal':True})
        results.append(item);print('completed',row['pair_id'],flush=True)
    assert all(state_digest(m)==before[a] and not any(p.grad is not None for p in m.parameters()) for a,m in models.items())
    write_json_atomic(str(out/'evidence.json'),{'results':results,'checks':checks,'thresholds':thresholds,
      'limits':'prior stress logits and input were not persisted; verify original outcomes and selected probabilities, not bitwise equality of whole logits; replacement removes entire mixed-fused temporal correction, not only cross-frequency alignment'})
    write_json_atomic(str(out/'complete.json'),{'state':'complete','pairs':len(results),'checks':len(checks)})


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
