#!/usr/bin/env python
"""One bounded FP32 export of preselected validation event features."""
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
import torch.nn.functional as F
from omegaconf import OmegaConf
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_coordinate_probe import state_digest
from src.loss.trajectory_correlation_loss import target_track

BASE = ROOT/'runs/trajectory_feasibility_20261023'
PRIOR = BASE/'normalized_readout_probe_20261030'
OUT = BASE/'shared_score_probe_20261030'
ALONG = BASE/'motion_along_rawminmax_20261028'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()


def write(path, data):
    path.write_text(json.dumps(data,indent=2)+'\n')


@torch.no_grad()
def run(device):
    OUT.mkdir(exist_ok=False)
    source=json.loads((PRIOR/'selection.json').read_text())
    arm=source['arms']['along']; ckpt=Path(arm['checkpoint']); cfgp=Path(arm['config'])
    assert digest(ckpt)==arm['checkpoint_sha256'] and digest(cfgp)==arm['config_sha256']
    write(OUT/'launch.json',{'pid':os.getpid(),'pgid':os.getpgrp(),'start_unix':time.time(),
       'head':'7c953bee44aeebea88eaa12a18a0d923c5d813db','device':device,
       'samples':source['selection'],'precision':'FP32','DO_NOT_RELAUNCH':True,
       'expected':['queries.pt','complete.json'],'max_encoder_batches':4})
    model=load_model(OmegaConf.load(cfgp),str(ckpt),device).eval()
    before=state_digest(model); all_rows=[]; events=[]; comparisons=[]
    for name,pid in source['selection'].items():
        path=ALONG/'evaluation/cache/validation'/name; assert digest(path)==source['batches'][name]['along']
        batch=torch.load(path,map_location='cpu'); c={}
        def save(key):return lambda m,a,o:c.update({key:o})
        mix=model.trajectory_mixer; corr=model.trajectory_correlation
        hooks=[corr.q_proj.register_forward_hook(save('q')),corr.k_proj.register_forward_hook(save('k')),
               corr.structure_encoder.register_forward_hook(save('encoded')),
               corr.register_forward_hook(save('corr')),mix.drift.register_forward_hook(save('drift')),
               mix.value_proj.register_forward_hook(save('value')),mix.value_out.register_forward_hook(save('aligned')),
               mix.align_proj.register_forward_hook(save('fused0')),mix.short_temporal.register_forward_hook(save('short')),
               mix.lag_weight_proj.register_forward_hook(save('lag')),mix.register_forward_hook(save('mixer'))]
        try: logits=model(batch['network_input'].to(device))['seg']
        finally:
            for h in hooks:h.remove()
        err=float((logits.cpu()-batch['seg']).abs().max())
        if err!=0:raise AssertionError(f'cache discrepancy {name}: {err}; stop')
        q=F.normalize(c['q'],dim=1,eps=1e-6);k=F.normalize(c['k'],dim=1,eps=1e-6)
        confidence=c['corr']['trajectory_confidence']; cp=c['corr']; lagp=c['lag'].softmax(1)
        prob=cp['offset_logits'].masked_fill(~cp['correlation_valid_mask'],-1e4).softmax(2)*cp['correlation_valid_mask'].float()
        prob=prob/prob.sum(2,keepdim=True).clamp_min(1e-8)
        fused=c['fused0']+c['short']; alpha=float(mix._residual_scale());
        for i,meta in enumerate(batch['metadata']):
            if meta['pair_id']!=pid or meta['variant'] not in ('B','C','D'):continue
            tr=target_track(meta); event=np.asarray(tr['true_off' if meta['variant']=='D' else 'weak'],bool)
            frames=np.flatnonzero(event); assert len(frames)
            lo=max(0,int(frames[0])-8);hi=min(len(event),int(frames[-1])+9)
            events.append({'sample_id':meta['sample_id'],'lo':lo,'hi':hi,'event_frames':frames.tolist(),
                           'logits':logits[i,0,lo:hi].cpu(), 'frequency':torch.as_tensor(np.asarray(tr['f_emit_hz'])[lo:hi].copy()),
                           'metadata':meta})
            freq=np.asarray(tr['f_emit_hz']); origin=float(meta.get('frequency_origin_hz',0))
            for qt in range(lo//4, min((hi-1)//4+1, q.shape[-2])):
                center=4*qt+2; qf=int(np.floor((freq[center]-origin)/2))
                if qf<0 or qf>=q.shape[-1]:continue
                def v(x):return x[i,:,qt,qf].float().cpu()
                candidate_k=torch.zeros(4,7,k.shape[1]);candidate_v=torch.zeros(4,7,c['value'].shape[1])
                mask=cp['correlation_valid_mask'][i,:,:,qt,qf]
                for li,lag in enumerate((1,2,4,8)):
                    for oi,offset in enumerate(range(-3,4)):
                        if mask[li,oi]:
                            candidate_k[li,oi]=k[i,:,qt+lag,qf+offset].cpu()
                            candidate_v[li,oi]=c['value'][i,:,qt+lag,qf+offset].float().cpu()
                conf=float(confidence[i,0,qt,qf]); x=v(c['drift']); y=v(c['mixer']['output'])
                all_rows.append({'sample_id':meta['sample_id'],'query_cell':[qt,qf],'center_frame':center,
                   'center_event':bool(event[center]),'cell_event_frames':[int(f) for f in frames if f//4==qt],
                   'center_active_known':bool(tr['active'][center] and not tr['unknown'][center] and not tr['boundary'][center]),
                   'correlation':cp['trajectory_correlation'][i,:,:,qt,qf].cpu(),
                   'valid':mask.cpu(),'offset_logits':cp['offset_logits'][i,:,:,qt,qf].cpu(),
                   'offset_probability':prob[i,:,:,qt,qf].cpu(),'lag_logits':c['lag'][i,:,qt,qf].cpu(),
                   'lag_probability':lagp[i,:,qt,qf].cpu(),'confidence':conf,'alpha':alpha,
                   'q':q[i,:,qt,qf].cpu(),'candidate_k':candidate_k,'candidate_v':candidate_v,
                   'aligned':v(c['aligned']),'fused':v(fused),'drift':x,'output':y,
                   'delta':(y-x)/(alpha*conf) if alpha*conf else torch.zeros_like(x),
                   'encoded_local':v(c['encoded']),'encoded_spatial_mean':c['encoded'][i].mean((1,2)).float().cpu(),
                   'drift_spatial_mean':c['drift'][i].mean((1,2)).float().cpu()})
        comparisons.append({'batch':name,'max_abs_logits':err});print('saved',name,flush=True)
    assert len(events)==12 and state_digest(model)==before and not any(p.grad is not None for p in model.parameters())
    weights={'offset_weight':corr.offset_logits_head.weight.detach().flatten(1).cpu(),
             'offset_bias':corr.offset_logits_head.bias.detach().cpu(),
             'lag_weight':mix.lag_weight_proj[0].weight.detach().flatten(1).cpu(),
             'lag_bias':mix.lag_weight_proj[0].bias.detach().cpu()}
    torch.save({'queries':all_rows,'events':events,'weights':weights},OUT/'queries.pt')
    write(OUT/'complete.json',{'state':'complete','comparisons':comparisons,'query_count':len(all_rows),
          'events':len(events),'encoder_batches':4,'elapsed_seconds':time.time()-json.loads((OUT/'launch.json').read_text())['start_unix'],
          'model_state_unchanged':True,'new_train_steps':0})


if __name__=='__main__':
    torch.set_num_threads(2);run(sys.argv[1] if len(sys.argv)>1 else 'cuda:0')
