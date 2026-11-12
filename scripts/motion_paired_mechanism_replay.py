#!/usr/bin/env python
"""Frozen, bounded matched-arm reading intervention on preselected pairs."""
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
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_coordinate_probe import fixed_frequency_logits, state_digest
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajectory_readout_results import weak_outcomes
from src.experiments.run_artifacts import write_json_atomic
from src.loss.trajectory_correlation_loss import target_track
from src.metrics.line_temporal_diagnostics import temporal_scene
from scripts.motion_evidence_data import digest

STUDY = ROOT / 'runs/motion_correspondence_20261104'
PAIR = STUDY / 'paired_supervision_20261105/recovery_20261105/recovery_epoch10_20261105/supervised_resume11_20261112'
OFFSETS = tuple(range(-3, 4))
LAGS = (1, 2, 4, 8)


def write(path, data):
    write_json_atomic(str(path), data)


def prepare(out):
    selected = json.loads((STUDY/'diagnostic_pool_v1/selected.json').read_text())
    anchors = json.loads((STUDY/'diagnostic_pool_v1/anchor_masks_complete.json').read_text())
    byid = {x['pair_id']: x['eligible'] for x in anchors['rows']}
    groups = [('eligible_ge1hz', lambda e: any(abs(x['delta_hz']) >= 1 for x in e), 4),
              ('eligible_lt1hz', lambda e: bool(e) and all(abs(x['delta_hz']) < 1 for x in e), 4),
              ('no_eligible', lambda e: not e, 2)]
    chosen = []
    for label, predicate, count in groups:
        rows = [(i, x) for i, x in enumerate(selected) if predicate(byid[x['pair_id']])][:count]
        assert len(rows) == count
        for index, item in rows:
            refs = {v: {'batch': f'{(5*index+j)//4:04d}.pt', 'index': (5*index+j)%4}
                    for j, v in enumerate(('A','B','C','D','H0'))}
            chosen.append({'pair_id':item['pair_id'], 'group':label, 'references':refs,
                           'eligible':byid[item['pair_id']]})
    out.mkdir(exist_ok=False)
    write(out/'selection.json', {'rule':'first 4 >=1Hz eligible, 4 <1Hz eligible, 2 without eligible; frozen geometry and manifest order only',
          'selected':chosen, 'geometry_sha256':digest(STUDY/'diagnostic_pool_v1/anchor_masks_complete.json'),
          'manifest_sha256':digest(STUDY/'diagnostic_pool_v1/selected.json'), 'no_predictions_used':True})
    print('selected', [(x['pair_id'],x['group']) for x in chosen], flush=True)


@torch.no_grad()
def run(out):
    selection = json.loads((out/'selection.json').read_text())
    assert not (out/'launch.json').exists()
    selected = {x['pair_id']:x for x in selection['selected']}
    names = sorted({r['batch'] for x in selected.values() for r in x['references'].values()})
    ids = {}
    for arm in ('control','supervised'):
        d=PAIR/arm; ckpt=d/'lightning_logs/version_0/checkpoints/last.ckpt'
        ck=torch.load(ckpt,map_location='cpu'); assert (ck['epoch'],ck['global_step']) == (26,36450); del ck
        ids[arm]={'checkpoint':str(ckpt), 'checkpoint_sha256':digest(ckpt),
                  'config_sha256':digest(d/'resolved_config.yaml'),
                  'threshold':json.loads((d/'evaluation/threshold.json').read_text())['threshold']}
    write(out/'launch.json',{'pid':os.getpid(),'pgid':os.getpgrp(),'identities':ids,
          'selection_sha256':digest(out/'selection.json'),'batches':names,'precision':'FP32',
          'DO_NOT_RELAUNCH':True,'start_unix':time.time()})
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '3'
    install_vectorized_ota(); torch.set_num_threads(2)
    models={arm:load_model(OmegaConf.load(PAIR/arm/'resolved_config.yaml'),ids[arm]['checkpoint'],'cuda:0').eval()
            for arm in ('control','supervised')}
    states={a:state_digest(m) for a,m in models.items()}
    events=[]; queries=[]; checks=[]
    for name in names:
        caches={a:torch.load(PAIR/a/'evaluation/cache/test'/name,map_location='cpu') for a in models}
        for k in ('network_input','ground_truth','valid_mask'):
            assert torch.equal(caches['control'][k],caches['supervised'][k])
        for arm,model in models.items():
            batch=caches[arm]; cap={}; mix=model.trajectory_mixer; corr=model.trajectory_correlation
            def hook(key): return lambda m,a,o:cap.update({key:o})
            def pre(key): return lambda m,a:cap.update({key:a[0]})
            hs=[corr.register_forward_hook(hook('corr')),mix.register_forward_pre_hook(pre('l3')),
                mix.register_forward_hook(hook('mix')),mix.drift.register_forward_hook(hook('drift')),
                mix.value_proj.register_forward_hook(hook('value')),mix.lag_weight_proj.register_forward_hook(hook('lag')),
                mix.value_out.register_forward_pre_hook(pre('context')),mix.align_proj.register_forward_hook(hook('fused')),
                model.decoder.register_forward_pre_hook(lambda m,a:cap.update({'decoder':a}))]
            try: original=model(batch['network_input'].to('cuda:0'))['seg']
            finally:
                for h in hs:h.remove()
            error=float((original-batch['seg'].to('cuda:0')).abs().max())
            assert torch.allclose(original,batch['seg'].to('cuda:0'),rtol=1e-5,atol=1e-6),(arm,name,error)
            bottleneck,skips=cap['decoder']; identity=model.seg_head(model.decoder(bottleneck,skips))
            assert torch.allclose(identity,original,atol=1e-6,rtol=0) and torch.equal(skips[1],cap['mix']['output'])
            changed={}
            def ch(key):return lambda m,a,o:changed.update({key:o})
            def cp(key):return lambda m,a:changed.update({key:a[0]})
            hs=[mix.drift.register_forward_hook(ch('drift')),mix.value_proj.register_forward_hook(ch('value')),
                mix.lag_weight_proj.register_forward_hook(ch('lag')),mix.value_out.register_forward_pre_hook(cp('context')),
                mix.align_proj.register_forward_hook(ch('fused'))]
            c=cap['corr']
            try:
                alternate=mix(cap['l3'],alignment_logits=fixed_frequency_logits(c['offset_logits'],OFFSETS),
                              valid_mask=c['correlation_valid_mask'],confidence=c['trajectory_confidence'])['output']
            finally:
                for h in hs:h.remove()
            assert all(torch.equal(cap[k],changed[k]) for k in ('drift','value','lag'))
            sk=list(skips);sk[1]=alternate;zero=model.seg_head(model.decoder(bottleneck,sk))
            assert torch.isfinite(zero).all()
            probs=c['offset_logits'].float().masked_fill(~c['correlation_valid_mask'],-1e4).softmax(2)*c['correlation_valid_mask'].float()
            probs=probs/probs.sum(2,keepdim=True).clamp_min(1e-8)
            lag=cap['lag'].float().softmax(1)
            checks.append({'arm':arm,'batch':name,'cache_max_abs':error,'identity_max_abs':float((identity-original).abs().max()),'fixed_lag_drift_value':True})
            for i,meta in enumerate(batch['metadata']):
                pid=meta['pair_id'];variant=meta['variant']
                if pid not in selected or variant not in selected[pid]['references']:continue
                ref=selected[pid]['references'][variant]
                if ref != {'batch':name,'index':i}:continue
                a=original[i,0].float().cpu();b=zero[i,0].float().cpu();th=ids[arm]['threshold']
                item={'arm':arm,'pair_id':pid,'group':selected[pid]['group'],'variant':variant,
                      'mean_abs_logit_change':float((a-b).abs().mean()),'max_abs_logit_change':float((a-b).abs().max()),
                      'temporal':{k:temporal_scene(v,meta,th) for k,v in [('original',a),('offset0',b)]}}
                if variant in ('B','C'):
                    item['weak']={k:weak_outcomes(v,meta,th) for k,v in [('original',a),('offset0',b)]}
                if variant=='H0':item['h0']={'original':bool((a.sigmoid()>th).any()),'offset0':bool((b.sigmoid()>th).any())}
                events.append(item)
                if variant!='C':continue
                eligible=selected[pid]['eligible']
                seen=set()
                for e in eligible:
                    qt=e['q_frame']//4;qf=e['query_cell'];li=LAGS.index(e['lag_seconds']//4);key=(qt,qf,li)
                    if key in seen:continue
                    seen.add(key); valid=c['correlation_valid_mask'][i,li,:,qt,qf]
                    assert bool(valid.all())
                    p=probs[i,li,:,qt,qf];raw=c['trajectory_correlation'][i,li,:,qt,qf]
                    source=e['q_frame']+e['lag_seconds'];anchor=2*qf;other=set()
                    target=target_track(meta)
                    for track in meta['line_tracks']:
                        if track is target:continue
                        for t in range(source,source+4):
                            if track['active'][t] or track['unknown'][t] or track['boundary'][t]:
                                other.update(o for o in OFFSETS if abs((float(track['f_emit_hz'][t])-anchor)/2-o)<1)
                    same=set(e['same_support']); assert not same&other
                    candidates=[OFFSETS.index(o) for o in sorted(same)]; neigh=[OFFSETS.index(o) for o in sorted(other)]
                    other_i=[j for j in neigh if bool(valid[j])]
                    queries.append({'arm':arm,'pair_id':pid,'group':selected[pid]['group'],'query_frame':e['q_frame'],
                      'lag_seconds':e['lag_seconds'],'delta_hz':e['delta_hz'],'query_cell':qf,
                      'same_offsets':sorted(same),'neighbor_offsets':[OFFSETS[j] for j in other_i],
                      'raw_scores':raw.cpu().tolist(),'offset_probabilities':p.cpu().tolist(),
                      'same_mass':float(p[candidates].sum()),'neighbor_mass':float(p[other_i].sum()) if other_i else None,
                      'same_best_raw':float(raw[candidates].max()),'neighbor_best_raw':float(raw[other_i].max()) if other_i else None,
                      'lag_weight':float(lag[i,li,qt,qf]),'winner':OFFSETS[int(p.argmax())],
                      'context_delta_norm':float((cap['context'][i,:,qt,qf]-changed['context'][i,:,qt,qf]).norm()),
                      'fused_delta_norm':float((cap['fused'][i,:,qt,qf]-changed['fused'][i,:,qt,qf]).norm()),
                      'skip_delta_norm':float((cap['mix']['output'][i,:,qt,qf]-alternate[i,:,qt,qf]).norm())})
        print('completed',name,flush=True)
    assert len(events)==len(selected)*5*2,(len(events),len(selected))
    assert all(state_digest(m)==states[a] and not any(p.grad is not None for p in m.parameters()) for a,m in models.items())
    write(out/'evidence.json',{'events':events,'queries':queries,'checks':checks,'thresholds':ids,
          'scope':'C strict query-lags are common full support; offset0 is global; no physical V purity claim'})
    write(out/'complete.json',{'state':'complete','events':len(events),'queries':len(queries),'batches_per_arm':len(names)})


if __name__=='__main__':
    mode,path=sys.argv[1:]
    {'prepare':prepare,'run':run}[mode](Path(path).resolve())
