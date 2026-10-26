#!/usr/bin/env python
"""Bounded validation-only mechanism audit; cached selection and feature replays."""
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
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_coordinate_probe import fixed_frequency_logits, state_digest
from scripts.trajectory_population_audit import describe_sample
from src.experiments.run_artifacts import write_json_atomic
from src.loss.trajectory_correlation_loss import TrajectoryCorrelationLoss, target_track
from src.metrics.paired_scene_evaluator import PairedSceneEvaluator

ARMS = ('along', 'fixed')
BUILDER = TrajectoryCorrelationLoss((1, 2, 4, 8), range(-3, 4))


def write(path, value):
    write_json_atomic(str(path), value)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def support(delta, offsets=range(-3, 4)):
    return {i for i, offset in enumerate(offsets) if abs(delta / 2 - offset) < 1}


def raw_geometry(meta):
    tr = target_track(meta)
    f = np.asarray(tr['f_emit_hz']); origin = float(meta.get('frequency_origin_hz', 0))
    valid = np.asarray(tr['active'], bool) & ~np.asarray(tr['unknown'], bool) & ~np.asarray(tr['boundary'], bool)
    weak = np.asarray(tr['weak'], bool)
    rows = []
    for q in np.flatnonzero(weak & valid):
        for lag in (4, 8, 16, 32):
            s = int(q + lag)
            if s >= len(f) or not valid[s] or weak[s]:
                continue
            same = support(f[s]-f[q])
            neighbors = [t for t in meta['line_tracks'] if t.get('role') == 'background_neighbor'
                         and t['active'][s] and not t['unknown'][s] and not t['boundary'][s]]
            ns = set().union(*(support(t['f_emit_hz'][s]-f[q]) for t in neighbors))
            rows.append({'frame': int(q), 'source': s, 'lag': lag,
                         'delta_hz': float(f[s]-f[q]),
                         'cross_cell': int(np.floor((f[s]-origin)/2)) != int(np.floor((f[q]-origin)/2)),
                         'same_support': sorted(same), 'neighbor_support': sorted(ns),
                         'overlap': bool(same & ns), 'neighbor_present': bool(neighbors)})
    centers = np.unique(np.flatnonzero(weak)//4)*4+2
    return rows, bool(weak[centers].any())


def select(cohort, out):
    if (out/'selection.json').exists():
        raise FileExistsError('selection already frozen; reuse it')
    cache = cohort/'evaluation_20261024/along/cache/validation'
    population, references = [], {}
    for path in sorted(cache.glob('*.pt')):
        batch = torch.load(path, map_location='cpu')
        for i, meta in enumerate(batch['metadata']):
            references[(meta['pair_id'], meta['variant'])] = {'batch': path.name, 'index': i}
            if meta['variant'] != 'C':
                continue
            rows, center = raw_geometry(meta)
            separate = any(r['cross_cell'] and r['neighbor_present'] and not r['overlap'] and r['same_support'] for r in rows)
            overlap = any(r['cross_cell'] and r['overlap'] for r in rows)
            maximum = max((abs(r['delta_hz']) for r in rows), default=None)
            population.append({'pair_id': meta['pair_id'], 'center_weak': center,
                               'separate_crossing': separate, 'overlap_crossing': overlap,
                               'max_valid_nonweak_source_displacement_hz': maximum,
                               'raw_geometry': rows})
    assert len(population) == 120
    conditions = [('dynamic_separate_center', lambda p:p['separate_crossing'] and p['center_weak']),
                  ('dynamic_separate_offcenter', lambda p:p['separate_crossing'] and not p['center_weak']),
                  ('dynamic_overlap', lambda p:p['overlap_crossing']),
                  ('static', lambda p:p['max_valid_nonweak_source_displacement_hz'] is not None and p['max_valid_nonweak_source_displacement_hz'] <= 1e-9)]
    selected = []
    for label, predicate in conditions:
        eligible = [p for p in population if predicate(p)]
        chosen = dict(eligible[0]) if eligible else {'pair_id': None}
        chosen.update(category=label, eligible_pairs=len(eligible))
        if chosen['pair_id']:
            chosen['samples'] = {v: references[(chosen['pair_id'], v)] for v in ('B', 'C', 'D')}
        selected.append(chosen)
    batches = sorted({v['batch'] for p in selected if p['pair_id'] for v in p['samples'].values()})
    assert len(batches) <= 12
    write(out/'selection.json', {'rule': 'first validation pair in each predeclared geometry class; no logits read',
                                'selected': selected, 'batch_files': batches, 'population': population,
                                'cache_sha256': {name:digest(cache/name) for name in batches},
                                'new_forwards': 0, 'created_unix': time.time()})
    print(json.dumps([{k:p[k] for k in ('category','pair_id','eligible_pairs')} for p in selected]), flush=True)


@torch.no_grad()
def replay(model, inputs):
    """Capture once; two interventions use no GT or metadata and retain state."""
    if model.training or model.experiment_variant != 'A2' or model.restore_stages:
        raise ValueError('requires frozen eval-mode A2')
    captured = {}
    hooks = [model.trajectory_mixer.register_forward_pre_hook(lambda m,a:captured.update(l3=a[0])),
             model.trajectory_correlation.register_forward_hook(lambda m,a,o:captured.update(corr=o)),
             model.trajectory_mixer.register_forward_hook(lambda m,a,o:captured.update(mixer=o)),
             model.trajectory_mixer.drift.register_forward_hook(lambda m,a,o:captured.update(drift=o)),
             model.trajectory_mixer.value_proj.register_forward_hook(lambda m,a,o:captured.update(value=o)),
             model.trajectory_mixer.value_out.register_forward_hook(lambda m,a,o:captured.update(aligned=o)),
             model.trajectory_mixer.lag_weight_proj.register_forward_hook(lambda m,a,o:captured.update(lag_logits=o)),
             model.trajectory_mixer.align_proj.register_forward_hook(lambda m,a,o:captured.update(fused_base=o)),
             model.decoder.register_forward_pre_hook(lambda m,a:captured.update(decoder=a))]
    try:
        original = model(inputs)['seg']
    finally:
        for h in hooks:
            h.remove()
    bottleneck, skips = captured['decoder']
    identity = model.seg_head(model.decoder(bottleneck, skips))
    if not torch.equal(identity, original):
        raise AssertionError('identity decoder replay mismatch')
    assert torch.equal(skips[1], captured['mixer']['output'])
    corr = captured['corr']
    repeat = {}
    hooks = [model.trajectory_mixer.drift.register_forward_hook(lambda m,a,o:repeat.update(drift=o)),
             model.trajectory_mixer.lag_weight_proj.register_forward_hook(lambda m,a,o:repeat.update(lag_logits=o))]
    try:
        fixed = model.trajectory_mixer(captured['l3'],
                    alignment_logits=fixed_frequency_logits(corr['offset_logits'],model.trajectory_mixer.frequency_offsets),
                    valid_mask=corr['correlation_valid_mask'], confidence=corr['trajectory_confidence'])['output']
    finally:
        for h in hooks:
            h.remove()
    assert torch.equal(repeat['drift'],captured['drift']) and torch.equal(repeat['lag_logits'],captured['lag_logits'])
    values = {'original': original, 'identity': identity}
    for name, feature in [('offset0',fixed),('residual0',captured['drift'])]:
        modified = list(skips); modified[1] = feature
        values[name] = model.seg_head(model.decoder(bottleneck,modified))
    if not all(torch.isfinite(v).all() for v in values.values()):
        raise AssertionError('nonfinite replay')
    def cpu(value):
        if isinstance(value,torch.Tensor):return value.detach().cpu()
        if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [cpu(v) for v in value]
        return value
    return cpu({'logits':values,'features':captured,'fixed_mixer':fixed,
                'alpha':model.trajectory_mixer._residual_scale(),
                'identity_replay_max_abs':float((identity-original).abs().max()),
                'lag_and_drift_unchanged':True})


def export(cohort,out,device):
    selection=json.loads((out/'selection.json').read_text())
    if (out/'export_complete.json').exists():raise FileExistsError('completed export; reuse it')
    identity=json.loads((cohort/'evaluation_20261024/along/identity.json').read_text())
    assert digest(identity['checkpoint'])==identity['checkpoint_sha256']
    assert digest(identity['config'])==identity['config_sha256']
    write(out/'launch.json',{'pid':os.getpid(),'pgid':os.getpgrp(),'start_unix':time.time(),
                           'device':device,'DO_NOT_RELAUNCH':True,'checkpoint':identity,
                           'max_full_forward_batches':len(selection['batch_files'])})
    model=load_model(OmegaConf.load(identity['config']),identity['checkpoint'],device)
    before=state_digest(model); out.joinpath('batches').mkdir(exist_ok=True)
    comparisons=[]
    for name in selection['batch_files']:
        dest=out/'batches'/name
        if dest.exists():continue
        path=cohort/'evaluation_20261024/along/cache/validation'/name
        assert digest(path)==selection['cache_sha256'][name]
        cached=torch.load(path,map_location='cpu')
        result=replay(model,cached['network_input'].to(device))
        error=float((result['logits']['original']-cached['seg']).abs().max())
        if error != 0:raise AssertionError(f'original batch cache differs: {name}, {error}')
        result['original_cache_max_abs']=error
        torch.save(result,dest)
        comparisons.append({'batch':name,'cache_max_abs':error})
        print('saved',name,flush=True)
    assert state_digest(model)==before
    assert not any(p.grad is not None for p in model.parameters())
    write(out/'export_complete.json',{'state':'complete','model_state_unchanged':True,
          'comparisons':comparisons,'new_full_batches':len(comparisons),'end_unix':time.time()})


def average(values):
    values=[float(x) for x in values if x is not None]
    return float(np.mean(values)) if values else None


def cosine(a,b):
    return float(torch.nn.functional.cosine_similarity(a[None].float(),b[None].float(),dim=1))


def query_evidence(batch,features,index,adjacent=False):
    meta=batch['metadata'][index];tr=target_track(meta)
    freq=np.asarray(tr['f_emit_hz']);origin=float(meta.get('frequency_origin_hz',0))
    weak=np.asarray(tr['weak'],bool);off=np.asarray(tr['true_off'],bool)
    built=BUILDER.build_targets([meta],batch['ground_truth'][index:index+1],
                               batch['valid_mask'][index:index+1],return_audit=True)
    reason_rows={r['lag']:r for r in built['audit_queries']}
    c=features['corr']; logits=c['offset_logits'][index]; valid=c['correlation_valid_mask'][index]
    probs=logits.masked_fill(~valid,-1e4).softmax(1)*valid.float()
    probs=probs/probs.sum(1,keepdim=True).clamp_min(1e-8)
    lag_weights=features['lag_logits'][index].softmax(0)
    rows=[]
    event_cells=np.unique(np.flatnonzero(weak|off)//4)
    selected_cells=sorted({int(t+d) for t in event_cells for d in (-1,0,1) if 0<=t+d<probs.shape[-2]}) if adjacent else event_cells
    for qt in selected_cells:
        q=int(qt*4+2);qf=int(BUILDER.frequency_cells([freq[q]],meta)[0])
        if not 0<=qf<probs.shape[-1]:continue
        for li,lag in enumerate(BUILDER.temporal_lags):
            st=int(qt+lag);s=st*4+2
            if st>=probs.shape[-2]:continue
            delta=float(freq[s]-freq[q]);same=support(delta)
            ns=set();neighbor_f=[]
            for t in meta['line_tracks']:
                if t.get('role')=='background_neighbor' and t['active'][s] and not t['unknown'][s] and not t['boundary'][s]:
                    neighbor_f.append(float(t['f_emit_hz'][s]));ns |= support(t['f_emit_hz'][s]-freq[q])
            same={o for o in same if valid[li,o,qt,qf]};ns={o for o in ns if valid[li,o,qt,qf]}
            p=probs[li,:,qt,qf];lw=float(lag_weights[li,qt,qf])
            def mass(indices):return float(p[list(indices)].sum()) if indices else 0.
            sf=int(BUILDER.frequency_cells([freq[s]],meta)[0]);sx=int(np.floor(freq[s]-origin));qx=int(np.floor(freq[q]-origin))
            source_valid=bool(tr['active'][s] and not tr['unknown'][s] and not tr['boundary'][s])
            record={'pair_id':meta['pair_id'],'variant':meta['variant'],'query_cell':int(qt),'query_center':q,
                    'cell_relation':'event_intersecting' if qt in event_cells else 'adjacent',
                    'query_center_weak':bool(weak[q]),'query_center_off':bool(off[q]),'frequency_cell':qf,
                    'lag_raw':lag*4,'source_center':s,'source_weak':bool(weak[s]),'source_valid':source_valid,
                    'delta_hz':delta,'source_frequency_cell':sf,'cross_cell':sf!=qf,
                    'same_support':sorted(same),'neighbor_support':sorted(ns),
                    'same_only_mass':mass(same-ns),'neighbor_only_mass':mass(ns-same),'shared_mass':mass(same&ns),
                    'other_mass':mass(set(range(7))-same-ns),'same_total_mass':mass(same),
                    'same_nonweak_joint_mass':lw*mass(same) if source_valid and not weak[s] else 0.,
                    'lag_weight':lw,'offset_probabilities':p.tolist(),
                    'entropy_nats':float(-(p*p.clamp_min(1e-8).log()).sum()),
                    'offset_argmax':int(p.argmax())-3,
                    'argmax_same_only':int(p.argmax()) in same-ns,
                    'coarse_positive':bool(built['positive'][0,li,qt,qf]),
                    'coarse_ignored':bool(built['ignored'][0,li,qt,qf]),
                    'confidence':float(c['trajectory_confidence'][index,0,qt,qf]),
                    'source_input_bracket_mean':float(batch['network_input'][index,0,s,max(0,sx):min(256,sx+2)].mean()),
                    'fixed_input_bracket_mean':float(batch['network_input'][index,0,s,max(0,qx):min(256,qx+2)].mean()),
                    'neighbor_source_hz':neighbor_f,'null':'N/A'}
            raw=c['trajectory_correlation'][index,li,:,qt,qf]
            record['raw_correlation_by_offset']=raw.tolist()
            record['raw_correlation_argmax']=int(raw.argmax())-3
            audit=reason_rows.get(lag)
            if audit is not None:
                matches=np.flatnonzero(audit['query_time']==qt)
                if matches.size:
                    j=int(matches[0]);record['validity_reasons']={key:bool(audit[key][j]) for key in ['mixed','unknown','boundary','collision','invalid_mask']}
            x=features['drift'][index,:,qt,qf]; y=features['mixer']['output'][index,:,qt,qf]
            record['residual_relative_norm']=float((y-x).norm()/x.norm().clamp_min(1e-8))
            for stage in ('l3','drift','value'):
                value=features[stage][index]
                if not 0<=sf<value.shape[-1]:continue
                record[stage+'_same_fixed_cosine']=cosine(value[:,st,sf],value[:,st,qf])
                nfs=[int(BUILDER.frequency_cells([f],meta)[0]) for f in neighbor_f]
                distinct=[nf for nf in nfs if 0<=nf<value.shape[-1] and nf!=sf]
                record[stage+'_same_neighbor_cosine']=average([cosine(value[:,st,sf],value[:,st,nf]) for nf in distinct])
                record['same_neighbor_distinct_cells']=bool(distinct)
            rows.append(record)
    return rows


def summarize(cohort,out):
    from scripts.trajectory_readout_results import weak_outcomes
    selection=json.loads((out/'selection.json').read_text())
    assert (out/'export_complete.json').exists()
    thresholds={a:json.loads((cohort/'evaluation_20261024'/a/'threshold.json').read_text())['threshold'] for a in ARMS}
    scenes=[];queries=[];sensitivity=[];stored={}
    for selected in selection['selected']:
        if not selected['pair_id']:continue
        by_variant={}
        for variant,reference in selected['samples'].items():
            name=reference['batch'];i=reference['index']
            batch=torch.load(cohort/'evaluation_20261024/along/cache/validation'/name,map_location='cpu')
            fixed=torch.load(cohort/'evaluation_20261024/fixed/cache/validation'/name,map_location='cpu')
            result=torch.load(out/'batches'/name,map_location='cpu')
            assert torch.equal(batch['network_input'],fixed['network_input'])
            meta=batch['metadata'][i]
            features=result['features']; by_variant[variant]=(features,i,meta)
            rows=query_evidence(batch,features,i);queries+=rows
            common_outcomes={}
            for mode in ('original','offset0','residual0','trained_fixed'):
                logits=fixed['seg'][i:i+1] if mode=='trained_fixed' else result['logits'][mode][i:i+1]
                threshold=thresholds['fixed' if mode=='trained_fixed' else 'along']
                evaluator=PairedSceneEvaluator(threshold);evaluator.update(logits,[meta]);metrics=evaluator.compute()['scenes'][0]
                outcomes=weak_outcomes(logits[0,0],meta,threshold) if variant in ('B','C') else []
                common_outcomes[mode]=outcomes
                assert sum(r['hit'] for r in outcomes)==metrics['weak_hits']
                record={'category':selected['category'],'pair_id':meta['pair_id'],'variant':variant,'mode':mode,
                        'threshold':threshold,'weak_recall':metrics['weak_frame_recall'],
                        'weak_hits':metrics['weak_hits'],'weak_frames':metrics['weak_frames'],
                        'weak_mae_hz':average(r['error'] for r in outcomes),
                        'weak_width':average(r['width'] for r in outcomes),
                        'neighbor_retention':metrics['strong_neighbor_hits']/metrics['strong_neighbor_frames'] if metrics['strong_neighbor_frames'] else None,
                        'weak_neighbor_retention':average(r['neighbor_hit'] for r in outcomes),
                        'weak_both_hit':average(r['both_hit'] for r in outcomes),
                        'D_false_fill':metrics['off_false_fill_ratio'],
                        'confidence_mean':average(r['confidence'] for r in rows),
                        'residual_relative_norm':average(r['residual_relative_norm'] for r in rows),
                        'weak_frame_probabilities':[]}
                tr=target_track(meta);freq=np.asarray(tr['f_emit_hz']);origin=float(meta.get('frequency_origin_hz',0))
                for q in np.flatnonzero(np.asarray(tr['weak'],bool)|np.asarray(tr['true_off'],bool)):
                    f=int(np.floor(freq[q]-origin));lo=max(0,f-3);hi=min(256,f+5);p=logits[0,0,q].sigmoid();peak=lo+int(p[lo:hi].argmax())
                    record['weak_frame_probabilities'].append({'frame':int(q),'target_hz':float(freq[q]),'target_floor_probability':float(p[f]),'nearby_peak_hz':peak+origin,'nearby_peak_probability':float(p[peak])})
                scenes.append(record)
            for mode in ('offset0','residual0','trained_fixed'):
                original=common_outcomes['original'];other=common_outcomes[mode]
                assert [r['frame'] for r in original]==[r['frame'] for r in other]
                intersection=[(a,b) for a,b in zip(original,other) if a['hit'] and b['hit']]
                scenes[-4+list(('original','offset0','residual0','trained_fixed')).index(mode)]['common_with_original']={
                    'frames':len(intersection),'original_mae_hz':average(a['error'] for a,b in intersection),
                    'other_mae_hz':average(b['error'] for a,b in intersection)}
            stored[(meta['pair_id'],variant)]={'batch':batch,'index':i,'result':result,'fixed':fixed}
        # B/C sensitivity is observational: all encoder responses may change.
        bf,bi,bm=by_variant['B'];cf,ci,cm=by_variant['C']
        for q in [r for r in queries if r['pair_id']==selected['pair_id'] and r['variant']=='C']:
            st=q['source_center']//4;sf=q['source_frequency_cell']
            if not 0<=sf<cf['l3'].shape[-1]:continue
            rec={'pair_id':selected['pair_id'],'query_center':q['query_center'],'lag_raw':q['lag_raw'],'source_cell':sf,
                 'source_valid':q['source_valid'],'source_weak':q['source_weak']}
            for stage in ('l3','drift','value'):
                b=bf[stage][bi,:,st,sf];c=cf[stage][ci,:,st,sf]
                rec[stage+'_BC_relative_change']=float((c-b).norm()/b.norm().clamp_min(1e-8))
                rec[stage+'_BC_cosine']=cosine(b,c)
            sensitivity.append(rec)
    write(out/'evidence.json',{'scenes':scenes,'queries':queries,'BC_sensitivity':sensitivity,
                              'interpretation':'B/C changes are observational, not feature-identity purity; coarse-center validity explicit',
                              'new_forwards':0,'thresholds':thresholds})
    columns=['category','pair_id','variant','mode','threshold','weak_recall','weak_hits','weak_frames','weak_mae_hz',
             'weak_width','neighbor_retention','weak_neighbor_retention','weak_both_hit','D_false_fill','confidence_mean','residual_relative_norm']
    with (out/'evidence_table.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(scenes)
    plot_evidence(out,selection,stored,queries,thresholds)
    print(json.dumps([{k:s[k] for k in ('pair_id','variant','mode','weak_recall','neighbor_retention','D_false_fill')} for s in scenes]),flush=True)


def plot_evidence(out,selection,stored,queries,thresholds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    destination=out/'figures';destination.mkdir(exist_ok=True)
    for selected in selection['selected']:
        pid=selected['pair_id']
        if not pid:continue
        fig,axes=plt.subplots(3,3,figsize=(14,10))
        for row,variant in enumerate(('B','C','D')):
            item=stored[(pid,variant)];i=item['index'];meta=item['batch']['metadata'][i];tr=target_track(meta)
            event=np.flatnonzero(np.asarray(tr['weak'],bool)|np.asarray(tr['true_off'],bool));q=int(event[0]);freq=np.asarray(tr['f_emit_hz']);origin=float(meta.get('frequency_origin_hz',0))
            f=int(np.floor(freq[q]-origin));left=max(0,f-8);right=min(256,f+10);lo=max(0,q-8);hi=min(256,int(event[-1])+9)
            ax=axes[row,0];ax.imshow(item['batch']['network_input'][i,0,lo:hi,left:right],origin='lower',aspect='auto',extent=[left+origin-.5,right+origin-.5,lo-.5,hi-.5])
            for track in meta['line_tracks']:
                color='cyan' if track is tr else 'orange' if track.get('role')=='background_neighbor' else 'gray'
                active=np.asarray(track['active'])[lo:hi];fs=np.asarray(track['f_emit_hz'])[lo:hi]
                ax.plot(np.where(active,fs,np.nan),np.arange(lo,hi),color=color,lw=.9)
                if track is tr:ax.plot(np.where(~active,fs,np.nan),np.arange(lo,hi),color='magenta',ls='--')
            ax.set(xlim=(left+origin-.5,right+origin-.5),ylim=(lo-.5,hi-.5),title=f'{variant}: input / event frame {q}',xlabel='Hz',ylabel='raw frame')
            ax.axhspan(event[0]-.5,event[-1]+.5,color='white',alpha=.15)
            for mode,style in [('original','-'),('offset0','--'),('residual0',':'),('trained_fixed','-.')]:
                logits=item['fixed']['seg'] if mode=='trained_fixed' else item['result']['logits'][mode]
                axes[row,1].plot(np.arange(left,right)+origin,logits[i,0,q,left:right].sigmoid(),style,label=mode)
            axes[row,1].axhline(thresholds['along'],color='black',lw=.6,label='along frozen threshold')
            axes[row,1].axvline(freq[q],color='cyan',lw=1)
            for t in meta['line_tracks']:
                if t.get('role')=='background_neighbor':axes[row,1].axvline(t['f_emit_hz'][q],color='orange',lw=1)
            axes[row,1].set(ylim=(0,1.02),title='Event-frame probability profile',xlabel='Hz');axes[row,1].legend(fontsize=7)
            rows=[r for r in queries if r['pair_id']==pid and r['variant']==variant and r['query_cell']==q//4]
            ax=axes[row,2]
            for key,color in [('same_only_mass','green'),('shared_mass','gray'),('neighbor_only_mass','orange'),('other_mass','purple')]:
                ax.plot([r['lag_raw'] for r in rows],[r['lag_weight']*r[key] for r in rows],marker='o',label=key,color=color)
            ax.set(title=f"Center {q//4*4+2}: weak={bool(tr['weak'][q//4*4+2])}; offline support",xlabel='raw lag',ylabel='lag x offset mass');ax.legend(fontsize=7)
        fig.suptitle(f"{pid} / {selected['category']} | cyan=target, orange=neighbor | no threshold refit")
        fig.tight_layout();fig.savefig(destination/f"{pid.split(':')[-1]}.png",dpi=140);plt.close(fig)


def source_profiles(cohort,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selection=json.loads((out/'selection.json').read_text())
    evidence=json.loads((out/'evidence.json').read_text());records=[]
    for selected in selection['selected']:
        pid=selected['pair_id']
        if not pid:continue
        cr=selected['samples']['C'];br=selected['samples']['B']
        cb=torch.load(cohort/'evaluation_20261024/along/cache/validation'/cr['batch'],map_location='cpu')
        bb=torch.load(cohort/'evaluation_20261024/along/cache/validation'/br['batch'],map_location='cpu')
        cf=torch.load(out/'batches'/cr['batch'],map_location='cpu')['features']
        bf=torch.load(out/'batches'/br['batch'],map_location='cpu')['features']
        rows=[r for r in evidence['queries'] if r['pair_id']==pid and r['variant']=='C']
        center_rows=[r for r in rows if r['query_center_weak']]
        chosen=max(center_rows or rows,key=lambda r:r['lag_weight'])
        st=chosen['source_center']//4;sf=chosen['source_frequency_cell'];i=cr['index'];j=br['index']
        meta=cb['metadata'][i];tr=target_track(meta);origin=float(meta.get('frequency_origin_hz',0))
        q=chosen['query_center'];s=chosen['source_center'];source_frequency=tr['f_emit_hz'][s]
        left=max(0,int(source_frequency-origin)-10);right=min(256,int(source_frequency-origin)+11)
        freq=np.arange(left,right)+origin
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        profiles={}
        for label,batch,index in [('B',bb,j),('C',cb,i)]:
            values=batch['network_input'][index,0,s,left:right].numpy();profiles[label]=values.tolist()
            axes[0].plot(freq,values,label=label)
        axes[0].axvline(source_frequency,color='cyan',label='target source Hz')
        axes[0].axvline(tr['f_emit_hz'][q],color='gray',ls='--',label='fixed query Hz')
        for f in chosen['neighbor_source_hz']:axes[0].axvline(f,color='orange',label='neighbor source Hz')
        axes[0].set(title=f'Source input at raw frame {s}',xlabel='Hz',ylabel='input magnitude');axes[0].legend(fontsize=7)
        cell_lo=max(0,sf-4);cell_hi=min(128,sf+5);cells=list(range(cell_lo,cell_hi));cosines={};changes={}
        for stage in ('l3','drift','value'):
            b=bf[stage][j,:,st,sf];tensor=cf[stage][i]
            values=[cosine(b,tensor[:,st,f]) for f in cells];cosines[stage]=values
            axes[1].plot(np.asarray(cells)*2+1+origin,values,marker='.',label=stage)
            c=tensor[:,st,sf];changes[stage]=float((c-b).norm()/b.norm().clamp_min(1e-8))
        axes[1].axvline(source_frequency,color='cyan');axes[1].set(title='C source features vs B target-cell reference',xlabel='coarse cell center Hz',ylabel='cosine (not component purity)');axes[1].legend(fontsize=7)
        axes[2].bar(list(changes),list(changes.values()));axes[2].set(title='B to C change at target source cell',ylabel='relative feature norm change (observational)')
        fig.suptitle(f'{pid}: query center {q}, weak={chosen["query_center_weak"]}, dominant lag {chosen["lag_raw"]}')
        fig.tight_layout();fig.savefig(out/'figures'/f'{pid.split(":")[-1]}_sources.png',dpi=140);plt.close(fig)
        records.append({'pair_id':pid,'query':chosen,'input_frequency_hz':freq.tolist(),'input_source_profiles':profiles,
                        'feature_cells':cells,'cosine_profiles':cosines,'BC_relative_changes':changes})
    write(out/'source_profiles.json',{'new_forwards':0,'records':records,'interpretation':'observed paired features, not pure same-line/neighbor decomposition'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path,required=True)
    parser.add_argument('--mode',choices=['select','export','summarize','profiles'],required=True)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args();torch.set_num_threads(2)
    out=args.cohort/'mechanism_validation_20261024';out.mkdir(exist_ok=True)
    if args.mode=='select':select(args.cohort,out)
    elif args.mode=='export':export(args.cohort,out,args.device)
    elif args.mode=='summarize':summarize(args.cohort,out)
    else:source_profiles(args.cohort,out)


if __name__=='__main__':main()
