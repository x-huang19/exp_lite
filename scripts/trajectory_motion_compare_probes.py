#!/usr/bin/env python
"""Compare two preselected validation queries after both models finish."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.trajlg_evaluate_checkpoint import load_model
from src.loss.trajectory_correlation_loss import is_target_track


def main(run,device):
    protocol=json.loads((run/'protocol.json').read_text())
    baseline=Path(protocol['baseline_run']); assert (run/'evaluation/complete.json').is_file()
    out=run/'motion_query_figures';out.mkdir(exist_ok=False)
    selected={'0019.pt':'val:9127321:e0:p15','0025.pt':'val:9127321:e0:p20'}
    info={'selection':selected,'variants':['C'],'selection_basis':'existing validation geometry list, before normalized along training',
          'model_inputs':'identical original spectra; each adapter applies raw-minmax and original equalization',
          'grid':'L3 stride4 frames and 2 frequency bins; floor weak query; raw t=4*t3 is grid anchor, not empirical receptive-field center',
          'weights':'valid offset softmax conditional on lag times learned lag probability; no cross-lag renormalization',
          'interpretation':'truth used offline for plotting only; approximate supports, not physical identity evidence',
          'models':{}}
    models={};capture={}
    for name,root in [('fixed',baseline),('along',run)]:
        cfg=OmegaConf.load(root/'lightning_logs/version_0/config_final.yaml')
        assert cfg.model.pglg.input.raw_minmax and cfg.model.pglg.experiment_variant=='A2'
        model=load_model(cfg,str(root/'lightning_logs/version_0/checkpoints/last.ckpt'),device).eval()
        model.trajectory_correlation.register_forward_hook(lambda m,a,o,key=name:capture.setdefault(key,{}).update(corr=o))
        model.trajectory_mixer.lag_weight_proj.register_forward_hook(lambda m,a,o,key=name:capture.setdefault(key,{}).update(lag=o))
        models[name]=model
        info['models'][name]={'checkpoint':str(root/'lightning_logs/version_0/checkpoints/last.ckpt'),
                              'threshold':json.loads((root/'evaluation/threshold.json').read_text())['threshold'],
                              'offsets':list(cfg.model.pglg.trajectory_correlation.frequency_offsets)}
    rows=[]
    for file,pid in selected.items():
        cached={name:torch.load(root/'evaluation/cache/validation'/file,map_location='cpu') for name,root in [('fixed',baseline),('along',run)]}
        for k in ['network_input','ground_truth','valid_mask']:assert torch.equal(cached['fixed'][k],cached['along'][k])
        batch=cached['fixed'];i=next(i for i,m in enumerate(batch['metadata']) if m['pair_id']==pid and m['variant']=='C')
        meta=batch['metadata'][i];target=next(x for x in meta['line_tracks'] if is_target_track(x,meta));neighbor=next(x for x in meta['line_tracks'] if x.get('role')=='background_neighbor')
        weak=int(np.flatnonzero(target['weak'])[0]);qt=weak//4;qraw=qt*4;origin=float(meta['frequency_origin_hz']);f0=float(target['f_emit_hz'][qraw]);qf=int((float(target['f_emit_hz'][weak])-origin)//2)
        lo=max(0,int(f0-origin)-12);hi=min(256,int(f0-origin)+13);tlo=max(0,weak-12);thi=min(256,weak+13)
        fig,axes=plt.subplots(2,3,figsize=(13,7)); row={'pair_id':pid,'weak_frame':weak,'grid_anchor_raw_frame':qraw,'query_bin':qf,'models':{}}
        x=batch['network_input'].to(device)
        for j,name in enumerate(['fixed','along']):
            with torch.no_grad():prediction=models[name](x)['seg'].detach().cpu()
            diff=float((prediction-cached[name]['seg']).abs().max());assert diff<1e-4,diff
            corr=capture[name]['corr'];lags=capture[name]['lag'][i,:,qt,qf].float().softmax(0)
            logits=corr['offset_logits'][i,:,:,qt,qf].float();valid=corr['correlation_valid_mask'][i,:,:,qt,qf]
            weights=logits.masked_fill(~valid,-1e4).softmax(1)*valid.float();weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-8)
            joint=(weights*lags[:,None]).cpu().numpy();offsets=info['models'][name]['offsets'];gate=float(corr['trajectory_confidence'][i,0,qt,qf]);prob=prediction[i,0].sigmoid().numpy()
            axes[j,0].imshow(np.log1p(batch['network_input'][i,0,tlo:thi,lo:hi].numpy()),origin='lower',aspect='auto',extent=[lo+origin-.5,hi+origin-.5,tlo-.5,thi-.5],cmap='magma')
            axes[j,0].plot(target['f_emit_hz'][tlo:thi],np.arange(tlo,thi),color='cyan',lw=1);axes[j,0].plot(neighbor['f_emit_hz'][tlo:thi],np.arange(tlo,thi),color='orange',lw=1)
            axes[j,0].set(title='original spectrum (log display)',xlabel='Hz',ylabel='raw frame')
            axes[j,1].plot(np.arange(lo,hi)+origin,prob[weak,lo:hi]);axes[j,1].axvline(float(target['f_emit_hz'][weak]),color='cyan');axes[j,1].axvline(float(neighbor['f_emit_hz'][weak]),color='orange');axes[j,1].axhline(info['models'][name]['threshold'],color='red',ls='--');axes[j,1].set(title=f'{name}: segmentation',xlabel='Hz',ylim=(0,1))
            axes[j,2].imshow(joint,origin='lower',aspect='auto',cmap='viridis',vmin=0,vmax=1);axes[j,2].set_xticks(range(len(offsets)));axes[j,2].set_xticklabels(offsets);axes[j,2].set_yticks(range(4));axes[j,2].set_yticklabels(['4','8','16','32']);axes[j,2].set(xlabel='L3 frequency offset (2 Hz/bin)',ylabel='source lag (raw frames)',title=f'{name}: lag × offset, gate={gate:.3f}')
            geometry=[]
            for k,lag in enumerate([1,2,4,8]):
                source=qraw+4*lag
                if source>=256:continue
                for tr,color in [(target,'cyan'),(neighbor,'orange')]:
                    if tr['active'][source] and not tr['unknown'][source] and not tr['boundary'][source]:
                        offset=(float(tr['f_emit_hz'][source])-f0)/2
                        if offsets[0]<=offset<=offsets[-1]:axes[j,2].scatter(offset-offsets[0],k,marker='x',color=color,s=45)
                        geometry.append({'lag':lag,'role':tr['role'],'offset_l3':offset})
            row['models'][name]={'max_cache_difference':diff,'confidence':gate,'lag_weights':lags.cpu().tolist(),'joint_weights':joint.tolist(),'valid':valid.cpu().tolist(),'source_geometry':geometry}
        fig.suptitle(f'{pid} weak frame {weak}; cyan target, orange neighbor; crosses are offline source geometry');fig.tight_layout();fig.savefig(out/(pid.split(':')[-1]+'.png'),dpi=140);plt.close(fig);rows.append(row)
    (out/'result.json').write_text(json.dumps({'protocol':info,'queries':rows},indent=2)+'\n')


if __name__=='__main__':torch.set_num_threads(2);main(Path(sys.argv[1]).resolve(),sys.argv[2])
