#!/usr/bin/env python
"""CPU-only p15/p20 correlation/head audit from frozen feature caches."""
import argparse
import csv
import hashlib
import json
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
from scripts.trajectory_coordinate_probe import state_digest
from src.experiments.run_artifacts import write_json_atomic


def write(path,value):write_json_atomic(str(path),value)


def margin_parts(weight,bias,local,spatial_mean,winner,competitor):
    """Exact affine-logit margin = explicit bias + mean feature + local deviation."""
    w=weight[winner]-weight[competitor]
    return {'bias':float(bias[winner]-bias[competitor]),'mean_feature':float(w@spatial_mean),
            'local_deviation':float(w@(local-spatial_mean)),
            'total':float(w@local+bias[winner]-bias[competitor])}


def centered_offset_logits(logits,bias):
    """Offline candidate only: remove W*mean(encoded), retaining explicit bias."""
    return logits-logits.mean(dim=(-2,-1),keepdim=True)+bias


def entropy(p):return float(-(p*p.clamp_min(1e-8).log()).sum())


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',required=True,type=Path)
    args=parser.parse_args();torch.set_num_threads(2)
    cohort=args.cohort;parent=cohort/'mechanism_validation_20261024';out=parent/'selection_root_cause'
    out.mkdir(exist_ok=True)
    if (out/'result.json').exists():raise FileExistsError('completed audit exists; reuse it')
    identity=json.loads((cohort/'evaluation_20261024/along/identity.json').read_text())
    assert hashlib.sha256(Path(identity['checkpoint']).read_bytes()).hexdigest()==identity['checkpoint_sha256']
    model=load_model(OmegaConf.load(identity['config']),identity['checkpoint'],'cpu')
    before=state_digest(model);corr=model.trajectory_correlation;laghead=model.trajectory_mixer.lag_weight_proj[0]
    selection=json.loads((parent/'selection.json').read_text())
    queries=json.loads((parent/'adjacent_query_evidence.json').read_text())['queries']
    selected=[p for p in selection['selected'] if p['pair_id'].endswith((':p15',':p20'))]
    offsets=list(corr.frequency_offsets);rows=[];checks=[];maps=[];embeddings={}
    write(out/'protocol.json',{'selection':'previously frozen p15/p20 B/C/D only, all event and adjacent queries',
        'new_encoder_forwards':0,'decoder_replays':0,'training':False,'threshold_changes':False,
        'identity':identity,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'transformations':['original','zero correlations','offset-flat correlations','offset-reflected correlations'],
        'interpretation':'out-of-distribution head sensitivity probes, no intervention claim of optimal inference',
        'start_unix':time.time()})
    for item in selected:
        name=item['samples']['C']['batch'];saved=torch.load(parent/'batches'/name,map_location='cpu')['features']
        raw=saved['corr']['trajectory_correlation'];valid=saved['corr']['correlation_valid_mask']
        b,nlag,no,nt,nf=raw.shape
        def read(volume,mask):
            encoded=corr.structure_encoder(volume.reshape(b,nlag*no,nt,nf).masked_fill(~mask.reshape(b,nlag*no,nt,nf),0))
            logits=corr.offset_logits_head(encoded).reshape(b,nlag,no,nt,nf)
            return encoded,logits
        encoded,logits=read(raw,valid)
        laglogits=laghead(saved['drift'])
        offset_error=float((logits-saved['corr']['offset_logits']).abs().max())
        lag_error=float((laglogits-saved['lag_logits']).abs().max())
        probability_error=float((logits.softmax(2)-saved['corr']['offset_logits'].softmax(2)).abs().max())
        # CPU and the original GPU convolutions need not be bitwise identical.
        # Retain the error and require stable queried decisions, never score detections.
        assert probability_error<1e-3 and lag_error<1e-4,(offset_error,probability_error,lag_error)
        probes={}
        for label,volume,mask in [('zero',torch.zeros_like(raw),valid),
                                  ('offset_flat',raw.mean(2,keepdim=True).expand_as(raw),valid),
                                  ('offset_reflected',raw.flip(2),valid.flip(2))]:
            pe,pl=read(volume,mask);probes[label]=pl
        ow=corr.offset_logits_head.weight[:,:,0,0];ob=corr.offset_logits_head.bias
        lw=laghead.weight[:,:,0,0];lb=laghead.bias
        for variant,ref in item['samples'].items():
            i=ref['index'];mu=encoded[i].mean((1,2));lm=saved['drift'][i].mean((1,2))
            vp=logits[i].masked_fill(~valid[i],-1e4).softmax(1)
            lp=laglogits[i].softmax(0)
            interior=valid[i].flatten(0,1).all(0)
            maps.append({'pair_id':item['pair_id'],'variant':variant,'valid_locations':int(interior.sum()),
                'offset_argmax_histogram':[(vp.argmax(1)[li][interior].bincount(minlength=no)).tolist() for li in range(nlag)],
                'lag_argmax_histogram':lp.argmax(0)[interior].bincount(minlength=nlag).tolist(),
                'mean_lag_weights':[float(lp[li][interior].mean()) for li in range(nlag)]})
            for q in [q for q in queries if q['pair_id']==item['pair_id'] and q['variant']==variant]:
                ti=q['query_cell'];fi=q['frequency_cell'];li=corr.temporal_lags.index(q['lag_raw']//4)
                local=encoded[i,:,ti,fi];lvec=saved['drift'][i,:,ti,fi]
                same=q['same_support'];neighbor=q['neighbor_support']
                p=vp[li,:,ti,fi];rp=raw[i,li,:,ti,fi].masked_fill(~valid[i,li,:,ti,fi],-1e4).softmax(0)
                winner=int(p.argmax());best_same=max(same,key=lambda oi:float(logits[i,li,oi,ti,fi])) if same else winner
                assert winner==int(saved['corr']['offset_logits'][i,li,:,ti,fi].argmax())
                competing_same=[oi for oi in same if oi!=winner]
                competitor=max(competing_same,key=lambda oi:float(logits[i,li,oi,ti,fi])) if competing_same else max([oi for oi in range(no) if oi!=winner],key=lambda oi:float(logits[i,li,oi,ti,fi]))
                sl=slice(li*no,(li+1)*no)
                lagwinner=int(lp[:,ti,fi].argmax());lagcompetitor=int(laglogits[i,:,ti,fi].masked_fill(torch.arange(nlag)==lagwinner,-torch.inf).argmax())
                parts=margin_parts(ow,ob,local,mu,li*no+winner,li*no+competitor)
                lparts=margin_parts(lw,lb,lvec,lm,lagwinner,lagcompetitor)
                r=dict(q)
                r.update({'variant':variant,'cell_relation':q['cell_relation'],'raw_probabilities':rp.tolist(),
                    'raw_entropy':entropy(rp),'learned_entropy':entropy(p),
                    'raw_same_mass':float(rp[same].sum()) if same else 0.,
                    'raw_neighbor_mass':float(rp[neighbor].sum()) if neighbor else 0.,
                    'raw_same_best_minus_other':float(raw[i,li,same,ti,fi].max()-raw[i,li,[oi for oi in range(no) if oi not in same],ti,fi].max()) if same and len(same)<no else None,
                    'raw_offset_argmax':offsets[int(rp.argmax())],'learned_offset_argmax':offsets[winner],
                    'offset_margin_competitor':offsets[competitor], 'offset_margin_parts':parts,
                    'offset_bias_only_probabilities':ob[sl].softmax(0).tolist(),
                    'offset_mean_only_probabilities':(ow[sl]@mu+ob[sl]).softmax(0).tolist(),
                    'offset_local_only_probabilities':(ow[sl]@(local-mu)).softmax(0).tolist(),
                    'lag_probabilities':lp[:,ti,fi].tolist(),'lag_margin_parts':lparts,
                    'lag_margin_competitor_raw':corr.temporal_lags[lagcompetitor]*4,
                    'lag_bias_only_probabilities':lb.softmax(0).tolist(),
                    'lag_mean_only_probabilities':(lw@lm+lb).softmax(0).tolist(),
                    'lag_local_only_probabilities':(lw@(lvec-lm)).softmax(0).tolist(),
                    'head_probes':{label:pl[i,li,:,ti,fi].softmax(0).tolist() for label,pl in probes.items()}})
                for margin in [parts,lparts]:assert abs(margin['bias']+margin['mean_feature']+margin['local_deviation']-margin['total'])<1e-4
                rows.append(r)
                if variant=='C' and q['lag_raw']==32 and q['query_center'] in [174,74]:
                    embeddings[item['pair_id']]={'encoded':local.tolist(),'raw_patch':raw[i,:,:,ti-1:ti+2,fi-1:fi+2].flatten().tolist(),
                                                'encoded_mean':mu.tolist()}
        checks.append({'batch':name,'offset_replay_max_abs':offset_error,'offset_probability_max_abs':probability_error,
                       'queried_offset_argmax_stable':True,'lag_replay_max_abs':lag_error})
        print('head replay',checks[-1],flush=True)
    assert before==state_digest(model)
    assert not any(p.grad is not None for p in model.parameters())
    similarity={}
    if len(embeddings)==2:
        a,b=embeddings.values()
        for key in a:similarity[key+'_p15_p20_cosine']=float(F.cosine_similarity(torch.tensor(a[key])[None],torch.tensor(b[key])[None]))
    result={'rows':rows,'maps':maps,'checks':checks,'p15_p20_feature_similarity':similarity,
            'model_state_unchanged':True,'new_encoder_forwards':0,'new_decoder_replays':0,'end_unix':time.time()}
    write(out/'result.json',result)
    compact=[]
    for r in rows:
        if r['variant']=='C' and r['query_center'] in [174,74] and r['lag_raw']==32:
            compact.append(r)
    write(out/'core_rows.json',compact)
    plot(out,compact)
    print(json.dumps([{k:r[k] for k in ['pair_id','raw_same_mass','raw_neighbor_mass','offset_margin_parts','lag_margin_parts','offset_bias_only_probabilities','offset_mean_only_probabilities','lag_bias_only_probabilities','lag_mean_only_probabilities','head_probes']} for r in compact]),flush=True)


def plot(out,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ri,r in enumerate(rows):
        ax=axes[ri,0]
        for key,label in [('raw_probabilities','raw-correlation softmax'),('offset_probabilities','learned offset'),('offset_mean_only_probabilities','mean-feature head'),('offset_bias_only_probabilities','bias only')]:
            ax.plot(range(-3,4),r[key],marker='.',label=label)
        ax.set(title=f"{r['pair_id'].split(':')[-1]} center {r['query_center']}, lag32",xlabel='offset',ylabel='probability');ax.legend(fontsize=7)
        for label,p in r['head_probes'].items():axes[ri,1].plot(range(-3,4),p,marker='.',label=label)
        axes[ri,1].set(title='Structure + head sensitivity (cached correlations)',xlabel='offset',ylabel='probability');axes[ri,1].legend(fontsize=7)
        for key,label in [('lag_probabilities','learned'),('lag_mean_only_probabilities','mean-feature'),('lag_bias_only_probabilities','bias only')]:axes[ri,2].plot([4,8,16,32],r[key],marker='.',label=label)
        axes[ri,2].set(title='Lag head: local drift vs spatial mean vs bias',xlabel='raw lag',ylabel='probability');axes[ri,2].legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'head_diagnostics.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
