#!/usr/bin/env python
"""One offset-only cached mixer/decoder intervention on frozen p15/p20."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_coordinate_probe import state_digest
from scripts.trajectory_selection_root_cause import centered_offset_logits
from scripts.trajectory_readout_results import weak_outcomes
from src.metrics.paired_scene_evaluator import PairedSceneEvaluator
from src.loss.trajectory_correlation_loss import target_track
from src.experiments.run_artifacts import write_json_atomic


def write(path,value):write_json_atomic(str(path),value)


def to_device(obj,device):
    if isinstance(obj,torch.Tensor):return obj.to(device)
    if isinstance(obj,dict):return {k:to_device(v,device) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [to_device(v,device) for v in obj]
    return obj


@torch.no_grad()
def cached_replay(model,features,expected_logits):
    """No encoder/Drift/lag/value recomputation; GT-free cached tensors only."""
    if model.training or model.experiment_variant!='A2' or model.restore_stages:
        raise ValueError('requires frozen A2')
    mixer=model.trajectory_mixer;corr=features['corr']
    bias=model.trajectory_correlation.offset_logits_head.bias.view(1,len(mixer.temporal_lags),len(mixer.frequency_offsets),1,1)
    corrected=centered_offset_logits(corr['offset_logits'],bias)
    results={}
    with patch.object(mixer.drift,'forward',return_value=features['drift']), \
         patch.object(mixer.lag_weight_proj,'forward',return_value=features['lag_logits']), \
         patch.object(mixer.value_proj,'forward',return_value=features['value']):
        for mode,logits in [('original',corr['offset_logits']),('centered',corrected)]:
            mixed=mixer(features['l3'],alignment_logits=logits,
                        valid_mask=corr['correlation_valid_mask'],confidence=corr['trajectory_confidence'])['output']
            bottleneck,skips=features['decoder'];modified=list(skips);modified[1]=mixed
            seg=model.seg_head(model.decoder(bottleneck,modified))
            if not torch.isfinite(seg).all():raise AssertionError('nonfinite replay')
            if mode=='original':
                assert torch.equal(mixed,features['mixer']['output']),'original mixer differs'
                assert torch.equal(seg,expected_logits),'original decoder differs'
            results[mode]=seg.detach().cpu()
    valid=corr['correlation_valid_mask']
    p=corrected.masked_fill(~valid,-1e4).softmax(2)*valid.float()
    p=p/p.sum(2,keepdim=True).clamp_min(1e-8)
    results.update(offset_probabilities=p.cpu(),identity_max_abs=0.,
                   preserved=['lag_logits','confidence','drift','value','alpha','other_skips','bottleneck'])
    return results


def run(cohort,out,device):
    parent=cohort/'mechanism_validation_20261024'
    if (out/'replay_complete.json').exists():raise FileExistsError('completed replay; summarize existing cache')
    selection=json.loads((parent/'selection.json').read_text());selected=[p for p in selection['selected'] if p['pair_id'].endswith((':p15',':p20'))]
    identity=json.loads((cohort/'evaluation_20261024/along/identity.json').read_text())
    assert hashlib.sha256(Path(identity['checkpoint']).read_bytes()).hexdigest()==identity['checkpoint_sha256']
    write(out/'launch.json',{'pid':os.getpid(),'pgid':os.getpgrp(),'start_unix':time.time(),'device':device,'DO_NOT_RELAUNCH':True,'checkpoint':identity})
    model=load_model(OmegaConf.load(identity['config']),identity['checkpoint'],device);before=state_digest(model)
    checks=[]
    for chosen in selected:
        name=chosen['samples']['C']['batch'];dest=out/name
        if dest.exists():continue
        old=torch.load(parent/'batches'/name,map_location='cpu')
        result=cached_replay(model,to_device(old['features'],device),old['logits']['original'].to(device))
        torch.save(result,dest);checks.append({'batch':name,'identity_max_abs':0.})
        print('cached replay saved',name,flush=True)
    assert state_digest(model)==before and not any(p.grad is not None for p in model.parameters())
    write(out/'replay_complete.json',{'checks':checks,'model_state_unchanged':True,'new_encoder_forwards':0,
          'new_mixer_decoder_batches':2*len(checks),'end_unix':time.time()})


def mean(xs):
    xs=[float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def summarize(cohort,out):
    parent=cohort/'mechanism_validation_20261024';selection=json.loads((parent/'selection.json').read_text())
    selected=[p for p in selection['selected'] if p['pair_id'].endswith((':p15',':p20'))]
    assert (out/'replay_complete.json').exists()
    threshold=json.loads((cohort/'evaluation_20261024/along/threshold.json').read_text())['threshold'];assert threshold==.7905
    queries=json.loads((parent/'adjacent_query_evidence.json').read_text())['queries']
    rows=[];profiles=[];attention=[]
    for chosen in selected:
        name=chosen['samples']['C']['batch'];cached=torch.load(cohort/'evaluation_20261024/along/cache/validation'/name,map_location='cpu')
        result=torch.load(out/name,map_location='cpu')
        for variant,ref in chosen['samples'].items():
            i=ref['index'];meta=cached['metadata'][i];tr=target_track(meta);origin=float(meta.get('frequency_origin_hz',0));events=np.flatnonzero(np.asarray(tr['weak'],bool)|np.asarray(tr['true_off'],bool))
            outcomes={}
            for mode in ['original','centered']:
                logits=result[mode][i:i+1];e=PairedSceneEvaluator(threshold);e.update(logits,[meta]);s=e.compute()['scenes'][0]
                weak=weak_outcomes(logits[0,0],meta,threshold) if variant!='D' else [];outcomes[mode]=weak
                assert len(weak)==s['weak_frames'] and sum(w['hit'] for w in weak)==s['weak_hits']
                negatives=(cached['ground_truth'][i,0]<=.5)&(cached['valid_mask'][i,0]>.5)
                selected_mask=logits[0,0].sigmoid()>threshold
                row={'pair_id':meta['pair_id'],'variant':variant,'mode':mode,'weak_recall':s['weak_frame_recall'],
                     'weak_hits':s['weak_hits'],'weak_frames':s['weak_frames'],
                     'weak_unmatched':1-s['weak_frame_recall'] if s['weak_frame_recall'] is not None else None,
                     'weak_mae_hz':mean(w['error'] for w in weak),'weak_width':mean(w['width'] for w in weak),
                     'neighbor_retention':s['strong_neighbor_hits']/s['strong_neighbor_frames'] if s['strong_neighbor_frames'] else None,
                     'weak_neighbor_retention':mean(w['neighbor_hit'] for w in weak),'weak_both_hit':mean(w['both_hit'] for w in weak),
                     'D_false_fill':s['off_false_fill_ratio'],'D_filled_frames':s['off_false_fill_frames'],'D_off_frames':s['off_frames'],
                     'background_fp':int((selected_mask&negatives).sum()),'negative_pixels':int(negatives.sum()),'weak_outcomes':weak}
                rows.append(row)
            common=[(a,b) for a,b in zip(outcomes['original'],outcomes['centered']) if a['hit'] and b['hit']]
            rows[-1]['common_with_original']={'frames':len(common),'original_mae_hz':mean(a['error'] for a,b in common),'centered_mae_hz':mean(b['error'] for a,b in common)}
            for q in events:
                f=int(np.floor(tr['f_emit_hz'][q]-origin));left=max(0,f-8);right=min(256,f+10)
                profiles.append({'pair_id':meta['pair_id'],'variant':variant,'frame':int(q),'target_hz':float(tr['f_emit_hz'][q]),
                    'neighbor_hz':[float(t['f_emit_hz'][q]) for t in meta['line_tracks'] if t.get('role')=='background_neighbor'],
                    'frequency_hz':(np.arange(left,right)+origin).tolist(),
                    'probabilities':{mode:result[mode][i,0,q,left:right].sigmoid().tolist() for mode in ['original','centered']},
                    'input':cached['network_input'][i,0,q,left:right].tolist()})
            for q in [q for q in queries if q['pair_id']==meta['pair_id'] and q['variant']==variant]:
                li=[4,8,16,32].index(q['lag_raw']);p=result['offset_probabilities'][i,li,:,q['query_cell'],q['frequency_cell']]
                attention.append({**{k:q[k] for k in ['pair_id','variant','query_center','query_center_weak','lag_raw','cell_relation','lag_weight']},
                    'original_entropy':q['entropy_nats'],'centered_entropy':float(-(p*p.clamp_min(1e-8).log()).sum()),
                    'original_same_mass':q['same_total_mass'],'centered_same_mass':float(p[q['same_support']].sum()),
                    'original_neighbor_only_mass':q['neighbor_only_mass'],'centered_neighbor_only_mass':float(p[list(set(q['neighbor_support'])-set(q['same_support']))].sum()),
                    'original_probabilities':q['offset_probabilities'],'centered_probabilities':p.tolist()})
    result={'threshold':threshold,'scene_rows':rows,'profiles':profiles,'attention':attention,
            'pair_weight':'two fixed pairs only; frames are not independent samples','new_encoder_forwards':0}
    write(out/'metrics.json',result)
    with (out/'core_table.csv').open('w') as f:
        columns=[k for k in rows[0] if k!='weak_outcomes'];w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)
    plot(out,result)
    print(json.dumps([{k:r[k] for k in ['pair_id','variant','mode','weak_hits','weak_frames','weak_mae_hz','weak_width','neighbor_retention','weak_neighbor_retention','D_false_fill','background_fp']} for r in rows]),flush=True)


def plot(out,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for pid in sorted({p['pair_id'] for p in result['profiles']}):
        fig,axes=plt.subplots(3,2,figsize=(12,10))
        for ri,variant in enumerate(['B','C','D']):
            profiles=[p for p in result['profiles'] if p['pair_id']==pid and p['variant']==variant]
            p=profiles[0];ax=axes[ri,0]
            for mode,style in [('original','-'),('centered','--')]:ax.plot(p['frequency_hz'],p['probabilities'][mode],style,label=mode)
            ax.axhline(result['threshold'],color='black',lw=.7,label='frozen threshold');ax.axvline(p['target_hz'],color='cyan',label='target')
            for freq in p['neighbor_hz']:ax.axvline(freq,color='orange',label='neighbor')
            ax.set(ylim=(0,1.02),title=f"{variant} first event frame {p['frame']}",xlabel='Hz',ylabel='probability');ax.legend(fontsize=8)
            rows=[r for r in result['attention'] if r['pair_id']==pid and r['variant']==variant and r['query_center']==p['frame']//4*4+2]
            row=next(r for r in rows if r['lag_raw']==32);ax=axes[ri,1]
            ax.plot(range(-3,4),row['original_probabilities'],'-o',label='original');ax.plot(range(-3,4),row['centered_probabilities'],'--o',label='centered')
            ax.set(title=f"center {row['query_center']}, weak={row['query_center_weak']}, lag32 retained",xlabel='offset',ylabel='weight');ax.legend(fontsize=8)
        fig.suptitle(f'{pid}: offset-only spatial-mean removal, cached mixer/decoder replay')
        fig.tight_layout();fig.savefig(out/f'{pid.split(":")[-1]}_comparison.png',dpi=140);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',type=Path,required=True);p.add_argument('--mode',choices=['run','summarize'],required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args();torch.set_num_threads(2)
    out=a.cohort/'mechanism_validation_20261024/centered_offset_replay';out.mkdir(exist_ok=True)
    if a.mode=='run':run(a.cohort,out,a.device)
    else:summarize(a.cohort,out)


if __name__=='__main__':main()
