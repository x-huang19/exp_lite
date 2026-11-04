#!/usr/bin/env python
"""Preselect validation events and replay one shared-model offset intervention."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_coordinate_probe import fixed_frequency_logits, state_digest
from scripts.trajectory_mechanism_check import support
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajectory_readout_results import weak_outcomes
from src.experiments.run_artifacts import write_json_atomic
from src.loss.trajectory_correlation_loss import is_target_track, target_track
from src.metrics.line_temporal_diagnostics import temporal_scene
from src.metrics.paired_scene_evaluator import _runs, _match
from src.module.blocks.trajectory_correlation import _build_valid_mask, _shift_tensor

LAGS=(1,2,4,8)
OFFSETS=tuple(range(-3,4))
BUCKETS=('separate_rising','separate_falling','separate_static','overlap','unreachable','time_boundary')


def source_rows(meta, qt, qf):
    target=target_track(meta);t=qt*4+2; f=float(target['f_emit_hz'][t]);out=[]
    for li,lag in enumerate(LAGS):
        st=qt+lag;s=st*4+2
        valid=0<=st<64 and 0<=qf<128
        r={'lag':lag,'lag_seconds':lag*4,'source_frame':s,'time_valid':valid,
           'common_full_frequency':bool(valid and 3<=qf<=124),'same':[],'neighbor':[]}
        if valid:
            known=bool(target['active'][s] and not target['unknown'][s] and not target['boundary'][s])
            delta=float(target['f_emit_hz'][s])-f
            same=support(delta) if known else set()
            neighbors=[x for x in meta['line_tracks'] if x.get('role')=='background_neighbor'
              and x['active'][s] and not x['unknown'][s] and not x['boundary'][s]]
            neighbor=set().union(*(support(float(x['f_emit_hz'][s])-f) for x in neighbors))
            admissible={i for i,o in enumerate(OFFSETS) if 0<=qf+o<128}
            same &= admissible;neighbor &= admissible
            r.update(source_active=known,delta_hz=delta,same=sorted(same),neighbor=sorted(neighbor),
                     neighbor_frequencies=[float(x['f_emit_hz'][s]) for x in neighbors],
                     same_only=sorted(same-neighbor),neighbor_only=sorted(neighbor-same),
                     overlap=sorted(same&neighbor),valid_indices=sorted(admissible))
        out.append(r)
    return out


def select(run,out):
    """Read metadata only, before inspecting predictions; at most six pairs."""
    cache=run/'evaluation/cache/validation';references={};population=[]
    for path in sorted(cache.glob('*.pt')):
        batch=torch.load(path,map_location='cpu')
        for i,meta in enumerate(batch['metadata']):
            pid=meta['pair_id'];references[(pid,meta['variant'])]={'batch':path.name,'index':i,'sample_id':meta['sample_id']}
            if meta['variant']!='C':continue
            tr=target_track(meta);origin=float(meta.get('frequency_origin_hz',0));weak=np.asarray(tr['weak'],bool)
            for qt in np.unique(np.flatnonzero(weak)//4):
                qt=int(qt);t=4*qt+2
                if t>=len(weak) or not weak[t] or not tr['active'][t] or tr['unknown'][t] or tr['boundary'][t]:continue
                qf=int(np.floor((float(tr['f_emit_hz'][t])-origin)/2));rows=source_rows(meta,qt,qf);buckets=set()
                for row in rows:
                    if not row['time_valid']:buckets.add('time_boundary');continue
                    if not row['source_active']:continue
                    if row['same'] and row['overlap']:buckets.add('overlap')
                    if not row['same']:buckets.add('unreachable')
                    if row['same_only'] and row['neighbor_only'] and row['common_full_frequency']:
                        d=row['delta_hz'];buckets.add('separate_rising' if d>=.5 else 'separate_falling' if d<=-.5 else 'separate_static')
                if buckets:population.append({'pair_id':pid,'query_cell':qt,'center_frame':t,'frequency_cell':qf,
                                              'query_hz':float(tr['f_emit_hz'][t]),'buckets':sorted(buckets),'lags':rows})
    selected=[];used=set();available={}
    for bucket in BUCKETS:
        matches=[x for x in population if bucket in x['buckets']]
        available[bucket]={'queries':len(matches),'pairs':len({x['pair_id'] for x in matches})}
        item=next((x for x in matches if x['pair_id'] not in used),None)
        if item is not None:
            item=dict(item,selection_bucket=bucket);pid=item['pair_id'];used.add(pid)
            item['samples']={v:references[(pid,v)] for v in ('A','B','C','D','H0')}
            selected.append(item)
    assert selected and len(selected)<=6
    batches=sorted({v['batch'] for x in selected for v in x['samples'].values()})
    out.mkdir(exist_ok=False)
    write_json_atomic(str(out/'selection.json'),{'rule':'metadata only: first distinct pair by validation manifest order for each predefined bucket; weak query center must be active/known; full seven offsets interior for separable buckets',
      'buckets':list(BUCKETS),'eligible':available,'selected':selected,'batch_files':batches,'no_logits_read':True,
      'note':'support denotes triangular 2Hz feature-grid support, not physical source separation; source identity is offline only'})
    print(json.dumps({'eligible':available,'selected':[(x['pair_id'],x['selection_bucket'],x['center_frame']) for x in selected],
                      'batches':batches}),flush=True)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def replay(run,out,resume=False):
    """One encoder pass per batch; offset0 changes only readout coordinates."""
    selection=json.loads((out/'selection.json').read_text());pair=run.parent;fixed=pair/'fixed'
    assert (run/'evaluation/complete.json').exists() and (fixed/'evaluation/complete.json').exists()
    manifest=json.loads((pair/'source_manifest.json').read_text())
    assert all(sha(ROOT/name)==h for name,h in manifest.items() if name.startswith('src/'))
    paths={a:p/'lightning_logs/version_0/checkpoints/last.ckpt' for a,p in [('shared',run),('fixed',fixed)]}
    identities={}
    for arm,path in paths.items():
        ck=torch.load(path,map_location='cpu');assert (ck['epoch'],ck['global_step'])==(32,44550);del ck
        cfg=OmegaConf.load((run if arm=='shared' else fixed)/'resolved_config.yaml')
        assert cfg.model.pglg.input.raw_minmax
        offsets=list(cfg.model.pglg.trajectory_correlation.frequency_offsets)
        assert offsets==(list(OFFSETS) if arm=='shared' else [0])
        if arm=='shared':assert cfg.model.pglg.trajectory_correlation.candidate_score=='shared_correlation'
        identities[arm]={'checkpoint':str(path),'sha256':sha(path),'config_sha256':sha((run if arm=='shared' else fixed)/'resolved_config.yaml'),
                         'threshold':json.loads(((run if arm=='shared' else fixed)/'evaluation/threshold.json').read_text())['threshold']}
    threshold=identities['shared']['threshold'];cache=run/'evaluation/cache/validation'
    launch={'pid':os.getpid(),'pgid':os.getpgrp(),'start_unix':time.time(),'identities':identities,
      'selection_sha256':sha(out/'selection.json'),'source_manifest_sha256':sha(pair/'source_manifest.json'),
      'cache_sha256':{name:sha(cache/name) for name in selection['batch_files']},
      'precision':'FP32','threshold_frozen':threshold,'full_model_forwards_max':len(selection['batch_files']),
      'rule':'one model forward per cached batch; one offset0 mixer/decoder replay; no GT in model',
      'DO_NOT_RELAUNCH':True}
    if resume:
        original_launch=json.loads((out/'launch.json').read_text())
        assert original_launch['identities']==identities and original_launch['selection_sha256']==launch['selection_sha256']
        assert original_launch['cache_sha256']==launch['cache_sha256'] and not (out/'complete.json').exists()
        launch['resume_of']=str(out/'launch.json')
        with (out/'resume_launch.json').open('x') as f:json.dump(launch,f,indent=2)
    else:
        with (out/'launch.json').open('x') as f:json.dump(launch,f,indent=2)
    install_vectorized_ota();model=load_model(OmegaConf.load(run/'resolved_config.yaml'),str(paths['shared']),'cuda:0').eval()
    before=state_digest(model);events=[];queries=[];logits_store={};checks=[]
    selected={x['pair_id']:x for x in selection['selected']}
    reused=set(selection.get('reuse_pair_ids',[]))
    if reused:
        old=Path(selection['reuse_directory']);old_launch=json.loads((old/'launch.json').read_text())
        assert old_launch['identities']==identities and (old/'complete.json').exists()
        for name,h in old_launch['cache_sha256'].items():assert sha(cache/name)==h
        prior=json.loads((old/'evidence.json').read_text());old_logits=torch.load(old/'event_logits.pt',map_location='cpu')
        old_selection={x['pair_id']:x for x in json.loads((old/'selection.json').read_text())['selected']}
        for pid in reused:
            assert (selected[pid]['query_cell'],selected[pid]['frequency_cell'])==(old_selection[pid]['query_cell'],old_selection[pid]['frequency_cell'])
        events=[x for x in prior['events'] if x['pair_id'] in reused]
        queries=[x for x in prior['queries'] if x['pair_id'] in reused]
        logits_store={x['sample_id']:old_logits[x['sample_id']] for x in events}
        assert len(events)==5*len(reused) and len(queries)==20*len(reused)
        assert all(x['cache_max_abs']==0 and x['identity_max_abs']==0 and x['same_drift_lag_value'] for x in prior['checks'])
        launch.update(reused_pair_ids=sorted(reused),reuse_evidence_sha256=sha(old/'evidence.json'),
                      reuse_logits_sha256=sha(old/'event_logits.pt'))
        write_json_atomic(str(out/('resume_launch.json' if resume else 'launch.json')),launch)
    (out/'partial').mkdir(exist_ok=resume)
    if resume:
        for path in sorted((out/'partial').glob('*.pt')):
            saved=torch.load(path,map_location='cpu')
            assert saved['check']['same_drift_lag_value'] and saved['check']['identity_max_abs']<=1e-6
            assert all(x['pair_id'] in selected and x['pair_id'] not in reused for x in saved['events'])
            events.extend(saved['events']);queries.extend(saved['queries']);logits_store.update(saved['logits']);checks.append(saved['check'])
    for name in selection['batch_files']:
        if resume and (out/'partial'/name).exists():continue
        event_start=len(events);query_start=len(queries)
        batch=torch.load(cache/name,map_location='cpu')
        if not any(m['pair_id'] in selected and m['pair_id'] not in reused for m in batch['metadata']):continue
        # Preserve the original evaluation batch shape: changing it can select
        # a different GPU kernel and invalidate the frozen-logit comparison.
        capture={};mix=model.trajectory_mixer;corr=model.trajectory_correlation
        def save(store,key):return lambda m,a,o:store.update({key:o})
        def pre(store,key):return lambda m,a:store.update({key:a[0]})
        hooks=[corr.q_proj.register_forward_hook(save(capture,'q')),corr.k_proj.register_forward_hook(save(capture,'k')),
          corr.register_forward_hook(save(capture,'corr')),mix.register_forward_pre_hook(pre(capture,'feature')),
          mix.register_forward_hook(save(capture,'mixer')),mix.drift.register_forward_hook(save(capture,'drift')),
          mix.value_proj.register_forward_hook(save(capture,'value')),mix.lag_weight_proj.register_forward_hook(save(capture,'lag_logits')),
          mix.value_out.register_forward_pre_hook(pre(capture,'context')),mix.value_out.register_forward_hook(save(capture,'aligned')),
          mix.align_proj.register_forward_hook(save(capture,'fused_base')),mix.short_temporal.register_forward_hook(save(capture,'short')),
          model.decoder.register_forward_pre_hook(lambda m,a:capture.update({'decoder':a}))]
        try:original=model(batch['network_input'].to('cuda:0'))['seg']
        finally:
            for hook in hooks:hook.remove()
        cached=batch['seg'].to(original.device);cache_error=float((original-cached).abs().max())
        assert torch.allclose(original,cached,rtol=1e-5,atol=1e-6),f'cache mismatch {name}: {cache_error}'
        bottleneck,skips=capture['decoder'];identity=model.seg_head(model.decoder(bottleneck,skips))
        assert torch.allclose(identity,original,rtol=0,atol=1e-6) and torch.equal(skips[1],capture['mixer']['output'])
        changed={};hooks=[mix.drift.register_forward_hook(save(changed,'drift')),
          mix.value_proj.register_forward_hook(save(changed,'value')),mix.lag_weight_proj.register_forward_hook(save(changed,'lag_logits')),
          mix.value_out.register_forward_pre_hook(pre(changed,'context')),mix.value_out.register_forward_hook(save(changed,'aligned')),
          mix.align_proj.register_forward_hook(save(changed,'fused_base')),mix.short_temporal.register_forward_hook(save(changed,'short'))]
        c=capture['corr']
        try:
            forced_mix=mix(capture['feature'],alignment_logits=fixed_frequency_logits(c['offset_logits'],OFFSETS),
                           valid_mask=c['correlation_valid_mask'],confidence=c['trajectory_confidence'])['output']
        finally:
            for hook in hooks:hook.remove()
        assert all(torch.equal(capture[k],changed[k]) for k in ('drift','value','lag_logits'))
        alternate=list(skips);alternate[1]=forced_mix;forced=model.seg_head(model.decoder(bottleneck,alternate))
        assert torch.isfinite(original).all() and torch.isfinite(forced).all()
        probs=c['offset_logits'].float().masked_fill(~c['correlation_valid_mask'],-1e4).softmax(2)*c['correlation_valid_mask'].float()
        probs=probs/probs.sum(2,keepdim=True).clamp_min(1e-8);lag_prob=capture['lag_logits'].float().softmax(1)
        q=F.normalize(capture['q'],dim=1,eps=1e-6);k=F.normalize(capture['k'],dim=1,eps=1e-6)
        checks.append({'batch':name,'cache_max_abs':cache_error,'identity_max_abs':float((identity-original).abs().max()),
          'same_drift_lag_value':True,'confidence_unchanged':True,'max_logit_change':float((forced-original).abs().max())})
        for i,meta in enumerate(batch['metadata']):
            pid=meta['pair_id'];variant=meta['variant']
            if pid not in selected or pid in reused or variant not in ('A','B','C','D','H0'):continue
            chosen=selected[pid];qt=chosen['query_cell'];qf=chosen['frequency_cell'];center=chosen['center_frame']
            a=original[i,0].float().cpu();b=forced[i,0].float().cpu();valid=batch['valid_mask'][i,0]>.5
            temporal={mode:temporal_scene(x,meta,threshold) for mode,x in [('original',a),('offset0',b)]}
            event={'pair_id':pid,'variant':variant,'sample_id':meta['sample_id'],'selection_bucket':chosen['selection_bucket'],
              'query_center':center,'frequency_cell':qf,'temporal':temporal,
              'logit_mean_abs_change':float((a-b).abs().mean()),'logit_max_abs_change':float((a-b).abs().max()),
              'query_context_change_norm':float((capture['context'][i,:,qt,qf]-changed['context'][i,:,qt,qf]).norm()),
              'query_aligned_change_norm':float((capture['aligned'][i,:,qt,qf]-changed['aligned'][i,:,qt,qf]).norm()),
              'query_fused_change_norm':float(((capture['fused_base']+capture['short'])-(changed['fused_base']+changed['short']))[i,:,qt,qf].norm()),
              'query_l3_change_norm':float((capture['mixer']['output'][i,:,qt,qf]-forced_mix[i,:,qt,qf]).norm()),
              'background_false_positive_pixels':{mode:int(((x.sigmoid()>threshold)&valid&(batch['ground_truth'][i,0]<=.5)).sum()) for mode,x in [('original',a),('offset0',b)]},
              'negative_pixels':int((valid&(batch['ground_truth'][i,0]<=.5)).sum())}
            if variant in ('B','C'):
                event['weak']={mode:weak_outcomes(x,meta,threshold) for mode,x in [('original',a),('offset0',b)]}
            events.append(event);logits_store[meta['sample_id']]={'original':a,'offset0':b}
            geom=source_rows(meta,qt,qf) if variant!='H0' else [dict(r) for r in chosen['lags']]
            for li,row in enumerate(geom):
                mask=c['correlation_valid_mask'][i,li,:,qt,qf];p=probs[i,li,:,qt,qf];raw=c['trajectory_correlation'][i,li,:,qt,qf]
                source=qt+LAGS[li];candidates=[];vs=[]
                for oi,offset in enumerate(OFFSETS):
                    if not bool(mask[oi]):candidates.append(None);vs.append(None);continue
                    score=float((q[i,:,qt,qf]*k[i,:,source,qf+offset]).sum()/corr.temperature)
                    assert abs(score-float(raw[oi]))<1e-5
                    v=capture['value'][i,:,source,qf+offset].float();candidates.append(score);vs.append(v.cpu().tolist())
                if bool(mask[3]):
                    original_lag=sum((capture['value'][i,:,source,qf+o].float()*p[j] for j,o in enumerate(OFFSETS) if bool(mask[j])),torch.zeros_like(capture['value'][i,:,qt,qf]).float())
                    zero_lag=capture['value'][i,:,source,qf].float();change=float((original_lag-zero_lag).norm())
                else:change=None
                queries.append({'pair_id':pid,'variant':variant,'query_center':center,'q_cell':qt,'f_cell':qf,
                  'lag_seconds':LAGS[li]*4,'source_frame':row['source_frame'],'time_valid':row['time_valid'],
                  'common_full_frequency':row['common_full_frequency'],'source_geometry':row if variant!='H0' else None,
                  'valid_offsets':[OFFSETS[j] for j in range(7) if bool(mask[j])],
                  'correlation':candidates,'offset_probability':p.cpu().tolist(),'lag_weight':float(lag_prob[i,li,qt,qf]),
                  'selected_offset':OFFSETS[int(p.argmax())] if bool(mask.any()) else None,
                  'confidence':float(c['trajectory_confidence'][i,0,qt,qf]),'per_lag_context_change_norm':change,
                  'candidate_value_vectors':vs})
        saved_ids=[x['sample_id'] for x in events[event_start:]]
        partial=out/'partial'/name;temporary=partial.with_suffix('.tmp')
        torch.save({'events':events[event_start:],'queries':queries[query_start:],
                    'logits':{k:logits_store[k] for k in saved_ids},'check':checks[-1]},temporary)
        temporary.replace(partial)
        print('completed cached batch',name,flush=True)
    assert len(events)==5*len(selected) and state_digest(model)==before and not any(p.grad is not None for p in model.parameters())
    torch.save(logits_store,out/'event_logits.pt')
    write_json_atomic(str(out/'evidence.json'),{'events':events,'queries':queries,'checks':checks,
      'full_model_forwards':len(checks),'reused_pair_ids':sorted(reused),'threshold':threshold,
      'interpretation':'common domain is each query/lag with legal zero and all seven original offsets; original lag weights unchanged; full-map offset0 can affect all downstream positions via convolutions and normalization; V source purity unproven'})
    write_json_atomic(str(out/'complete.json'),{'state':'complete','events':len(events),'queries':len(queries),
      'elapsed_seconds':time.time()-launch['start_unix'],'full_model_forwards':len(checks),'reused_pair_ids':sorted(reused)})


def weak_attribution(scores,meta,threshold):
    target=target_track(meta);records=[]
    for t in np.flatnonzero(np.asarray(target['weak'],bool)):
        tracks=[v for v in meta['line_tracks'] if v['active'][t] and not v['unknown'][t] and not v['boundary'][t]]
        ti=next((j for j,v in enumerate(tracks) if is_target_track(v,meta)),None)
        if ti is None:continue
        truth=[float(v['f_emit_hz'][t]) for v in tracks];pred=_runs(scores[t].sigmoid(),threshold)
        for d in pred:d['center']+=float(meta.get('frequency_origin_hz',0.))
        matched=_match(truth,pred,2.);hit=ti in matched
        ambiguous=bool(hit and any(j!=ti and abs(pred[matched[ti]]['center']-f)<=2. for j,f in enumerate(truth)))
        records.append({'frame':int(t),'hit':hit,'ambiguous':ambiguous,'confirmed':bool(hit and not ambiguous)})
    return records


def summarize(run,out):
    """Offline source geometry and outcomes, including non-neighbor tracks."""
    assert (out/'complete.json').exists();dest=out/'summary.json'
    if dest.exists():raise FileExistsError(dest)
    selection=json.loads((out/'selection.json').read_text());data=json.loads((out/'evidence.json').read_text())
    predictions=torch.load(out/'event_logits.pt',map_location='cpu');metas={}
    for name in selection.get('all_batch_files',selection['batch_files']):
        batch=torch.load(run/'evaluation/cache/validation'/name,map_location='cpu')
        for meta in batch['metadata']:
            if meta['sample_id'] in predictions:metas[meta['sample_id']]=meta
    assert len(metas)==len(predictions)==5*len(selection['selected'])
    events={(e['pair_id'],e['variant']):e for e in data['events']};allrows=[]
    for row in data['queries']:
        if row['variant']!='C':continue
        event=events[(row['pair_id'],'C')];meta=metas[event['sample_id']];g=row['source_geometry'];enriched=dict(row)
        if not row['time_valid']:enriched['classification']='time_invalid'
        elif not g['source_active']:enriched['classification']='source_inactive_or_unknown'
        else:
            target=target_track(meta);q=row['query_center'];s=row['source_frame'];query_hz=float(target['f_emit_hz'][q])
            other=set();other_hz=[];uncertain=[]
            for tr in meta['line_tracks']:
                if is_target_track(tr,meta):continue
                if tr['unknown'][s] or tr['boundary'][s]:uncertain.append(str(tr.get('component_id')))
                if tr.get('role')=='background_neighbor':continue
                if tr['active'][s] and not tr['unknown'][s] and not tr['boundary'][s]:
                    h=float(tr['f_emit_hz'][s]);other_hz.append(h);other |= support(h-query_hz)
            valid=set(g['valid_indices']);other &= valid;same=set(g['same']);neighbor=set(g['neighbor'])
            so=same-(neighbor|other);no=neighbor-(same|other);shared=(same&neighbor)|(same&other)|(neighbor&other)
            if uncertain:cls='uncertain_other_source'
            elif not same:cls='same_outside_search'
            elif not neighbor:cls='no_neighbor_support'
            elif so and no and not shared:cls='separable_no_overlap'
            elif so and no:cls='partially_separable_overlap'
            else:cls='overlap_not_fully_separable'
            choice=OFFSETS.index(row['selected_offset']) if row['selected_offset'] is not None else None
            label=('same_only' if choice in so else 'neighbor_only' if choice in no else
                   'overlap' if choice in shared else 'other_or_unassigned')
            if uncertain:label='unattributable_unknown'
            p=row['offset_probability'];enriched.update(classification=cls,uncertain_source_ids=uncertain,other_support=sorted(other),
              other_source_hz=other_hz,same_unique=sorted(so),neighbor_unique=sorted(no),shared=sorted(shared),
              winner_class=label,same_unique_mass=sum(p[i] for i in so),neighbor_unique_mass=sum(p[i] for i in no),
              shared_mass=sum(p[i] for i in shared))
        allrows.append(enriched)
    paired=[]
    for sel in selection['selected']:
        pid=sel['pair_id'];item={'pair_id':pid,'bucket':sel['selection_bucket'],'center_frame':sel['center_frame'],'modes':{}}
        for mode in ('original','offset0'):
            c=events[(pid,'C')];b=events[(pid,'B')];d=events[(pid,'D')];h=events[(pid,'H0')]
            cattr=weak_attribution(predictions[c['sample_id']][mode],metas[c['sample_id']],data['threshold'])
            battr=weak_attribution(predictions[b['sample_id']][mode],metas[b['sample_id']],data['threshold'])
            ct=c['temporal'][mode];dt=d['temporal'][mode]
            neighbor=[v for v in ct['lines'] if v['role']=='background_neighbor']
            item['modes'][mode]={'B_weak_hits':sum(x['hit'] for x in battr),'B_weak_frames':len(battr),
              'C_weak_hits':sum(x['hit'] for x in cattr),'C_weak_frames':len(cattr),
              'C_weak_confirmed':sum(x['confirmed'] for x in cattr),'C_weak_ambiguous':sum(x['ambiguous'] for x in cattr),
              'C_neighbor_hits':sum(x['hits'] for x in neighbor),'C_neighbor_frames':sum(x['active_frames'] for x in neighbor),
              'C_both_hits':ct['both_hits'],'C_both_frames':ct['both_frames'],'C_both_confirmed':ct['both_confirmed'],
              'D_off_hits':dt['off_hits'],'D_off_frames':dt['off_frames'],
              'H0_false_pixels':h['background_false_positive_pixels'][mode],
              'H0_any':bool(h['background_false_positive_pixels'][mode]),
              'background_false_pixels':sum(events[(pid,v)]['background_false_positive_pixels'][mode] for v in ('A','B','C','D','H0')),
              'negative_pixels':sum(events[(pid,v)]['negative_pixels'] for v in ('A','B','C','D','H0'))}
        paired.append(item)
    def mean(xs):return sum(xs)/len(xs) if xs else None
    metrics={}
    for name,numer,denom in [('B_weak','B_weak_hits','B_weak_frames'),('C_weak','C_weak_hits','C_weak_frames'),
      ('C_weak_confirmed','C_weak_confirmed','C_weak_frames'),('C_weak_ambiguous','C_weak_ambiguous','C_weak_frames'),
      ('C_neighbor','C_neighbor_hits','C_neighbor_frames'),('C_both','C_both_hits','C_both_frames'),
      ('C_both_confirmed','C_both_confirmed','C_both_frames'),('D_off','D_off_hits','D_off_frames'),
      ('background_far','background_false_pixels','negative_pixels')]:
        values={m:[x['modes'][m][numer]/x['modes'][m][denom] for x in paired if x['modes'][m][denom]] for m in ('original','offset0')}
        assert len(values['original'])==len(values['offset0'])
        metrics[name]={'pairs':len(values['original']),'original':mean(values['original']),'offset0':mean(values['offset0']),
                       'paired_delta':mean([b-a for a,b in zip(values['original'],values['offset0'])])}
    metrics['H0_scene_alarm']={m:sum(x['modes'][m]['H0_any'] for x in paired) for m in ('original','offset0')}
    from collections import Counter
    common=[r for r in allrows if r['common_full_frequency']]
    byclass=Counter(r['classification'] for r in allrows);commonclass=Counter(r['classification'] for r in common)
    with_both=[r for r in common if r.get('same_unique') and r.get('neighbor_unique') and not r.get('uncertain_source_ids')]
    value={'selection_pairs':len(paired),'events':len(data['events']),'C_query_lags':len(allrows),
      'C_classes':dict(byclass),'C_common_query_lags':len(common),'C_common_classes':dict(commonclass),
      'C_common_winner_classes':dict(Counter(r.get('winner_class','unattributable') for r in common)),
      'C_common_both_unique':len(with_both),
      'C_common_both_unique_same_mass_gt_neighbor':sum(r['same_unique_mass']>r['neighbor_unique_mass'] for r in with_both),
      'paired_metrics':metrics,'pairs':paired,'C_lag_rows':allrows,
      'boundary':'common domain requires time valid and all seven frequency offsets valid; lag weights held fixed. Full-output rows are global offset0 including boundaries and downstream spatial/temporal propagation.',
      'limits':'support proximity uses 2Hz feature cells and observed truth, not physical source purity. Other active components included; unknown/boundary tracks cannot be assigned. Five selected pairs; no frame-level independent uncertainty.'}
    write_json_atomic(str(dest),value)
    print(json.dumps({k:v for k,v in value.items() if k not in ('pairs','C_lag_rows')},indent=2),flush=True)
    if selection.get('skip_legacy_plot'):return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,6));chosen={x['pair_id'].split(':')[-1]:x for x in selection['selected']}
    for ax,label in zip(axes.flat,('p6','p15','p1','p3')):
        sel=chosen[label];ev=events[(sel['pair_id'],'C')];meta=metas[ev['sample_id']];t=sel['center_frame']
        target=target_track(meta);hz=float(target['f_emit_hz'][t]);origin=float(meta.get('frequency_origin_hz',0));freq=np.arange(256)+origin
        for mode in ('original','offset0'):ax.plot(freq,predictions[ev['sample_id']][mode][t].sigmoid().numpy(),label=mode)
        ax.axhline(data['threshold'],color='gray',ls='--',lw=.8);ax.axvline(hz,color='green',lw=1,label='target')
        for tr in meta['line_tracks']:
            if tr.get('role')=='background_neighbor' and tr['active'][t]:ax.axvline(float(tr['f_emit_hz'][t]),color='orange',lw=1,label='neighbor')
        ax.set(xlim=(max(origin,hz-10),min(origin+255,hz+10)),ylim=(0,1),title=f'{label} / frame {t} / {sel["selection_bucket"]}',xlabel='Hz',ylabel='probability')
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=4);fig.tight_layout(rect=(0,0,1,.94));fig.savefig(out/'selected_events.png',dpi=140);plt.close(fig)


def plot_classified(run,out):
    """Relabel original metadata buckets using the all-active-track audit."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selection=json.loads((out/'selection.json').read_text());summary=json.loads((out/'summary.json').read_text())
    predictions=torch.load(out/'event_logits.pt',map_location='cpu');metas={}
    for name in selection['batch_files']:
        batch=torch.load(run/'evaluation/cache/validation'/name,map_location='cpu')
        for meta in batch['metadata']:
            if meta['sample_id'] in predictions:metas[meta['sample_id']]=meta
    chosen={x['pair_id'].split(':')[-1]:x for x in selection['selected']};fig,axes=plt.subplots(2,2,figsize=(10,6))
    for ax,label in zip(axes.flat,('p6','p15','p1','p3')):
        sel=chosen[label];sample=sel['samples']['C']['sample_id'];meta=metas[sample];t=sel['center_frame']
        target=target_track(meta);hz=float(target['f_emit_hz'][t]);origin=float(meta.get('frequency_origin_hz',0));freq=np.arange(256)+origin
        ax.plot(freq,predictions[sample]['original'][t].sigmoid().numpy(),color='tab:blue',label='original')
        ax.plot(freq,predictions[sample]['offset0'][t].sigmoid().numpy(),color='tab:red',ls='--',label='offset0')
        ax.axhline(json.loads((out/'evidence.json').read_text())['threshold'],color='gray',ls=':',lw=.8,label='threshold')
        ax.axvline(hz,color='green',lw=1,label='target')
        for tr in meta['line_tracks']:
            if tr.get('role')=='background_neighbor' and tr['active'][t]:
                ax.axvline(float(tr['f_emit_hz'][t]),color='magenta',lw=1,label='neighbor')
        classes=sorted({r['classification'] for r in summary['C_lag_rows'] if r['pair_id']==sel['pair_id']})
        ax.set(xlim=(max(origin,hz-10),min(origin+255,hz+10)),ylim=(0,1),title=f'{label}, frame {t}: '+', '.join(classes).replace('overlap_not_fully_separable','overlap').replace('separable_no_overlap','separable').replace('partially_separable_overlap','partial overlap'),xlabel='Hz',ylabel='probability')
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=5);fig.tight_layout(rect=(0,0,1,.93))
    destination=out/'selected_events_classified.png'
    if destination.exists():raise FileExistsError(destination)
    fig.savefig(destination,dpi=140);plt.close(fig)


def geometry_coverage(run,out):
    """Metadata-only availability check; never read predictions or choose by output."""
    from collections import defaultdict
    dest=out/'strict_geometry_coverage.json'
    if dest.exists():raise FileExistsError(dest)
    buckets=defaultdict(set);rows=[]
    for path in sorted((run/'evaluation/cache/validation').glob('*.pt')):
        batch=torch.load(path,map_location='cpu')
        for meta in batch['metadata']:
            if meta['variant']!='C':continue
            target=target_track(meta);weak=np.asarray(target['weak'],bool);origin=float(meta.get('frequency_origin_hz',0))
            for qt in np.unique(np.flatnonzero(weak)//4):
                qt=int(qt);t=4*qt+2
                if t>=len(weak) or not weak[t] or not target['active'][t] or target['unknown'][t] or target['boundary'][t]:continue
                qf=int(np.floor((float(target['f_emit_hz'][t])-origin)/2));query_hz=float(target['f_emit_hz'][t])
                for r in source_rows(meta,qt,qf):
                    if not r['common_full_frequency'] or not r.get('source_active'):continue
                    s=r['source_frame'];other=set();uncertain=False
                    for tr in meta['line_tracks']:
                        if is_target_track(tr,meta):continue
                        if tr['unknown'][s] or tr['boundary'][s]:uncertain=True
                        if tr.get('role')!='background_neighbor' and tr['active'][s] and not tr['unknown'][s] and not tr['boundary'][s]:
                            other |= support(float(tr['f_emit_hz'][s])-query_hz)
                    same=set(r['same']);neighbor=set(r['neighbor']);other &= set(r['valid_indices'])
                    if uncertain or not same or not neighbor or same&(neighbor|other) or neighbor&other:continue
                    delta=r['delta_hz'];motion='rising' if delta>=.5 else 'falling' if delta<=-.5 else 'static_or_small'
                    key=f"{motion}_{r['lag_seconds']}s";buckets[key].add(meta['pair_id'])
                    rows.append({'pair_id':meta['pair_id'],'sample_id':meta['sample_id'],'batch':path.name,'query_frame':t,
                      'frequency_cell':qf,'lag_seconds':r['lag_seconds'],'delta_hz':delta,'motion':motion})
    counts={k:{'pairs':len(v),'query_lags':sum(1 for r in rows if f"{r['motion']}_{r['lag_seconds']}s"==k)} for k,v in sorted(buckets.items())}
    write_json_atomic(str(dest),{'counts':counts,'all_unique_pairs':len({r['pair_id'] for r in rows}),
      'query_lags':len(rows),'candidates':rows,'no_logits_used':True,
      'rule':'active known weak query center, source active and known, all seven candidates valid; same and designated neighbor supports disjoint from each other and all other known active supports; no unknown/boundary other sources'})
    print(json.dumps({'all_unique_pairs':len({r['pair_id'] for r in rows}),'query_lags':len(rows),'counts':counts},indent=2))


if __name__=='__main__':
    torch.set_num_threads(2);mode,run,out=sys.argv[1:];run=Path(run).resolve();out=Path(out).resolve()
    if mode=='select':select(run,out)
    elif mode=='replay':replay(run,out)
    elif mode=='resume':replay(run,out,resume=True)
    elif mode=='summarize':summarize(run,out)
    elif mode=='plot':plot_classified(run,out)
    elif mode=='coverage':geometry_coverage(run,out)
    else:raise ValueError(mode)
