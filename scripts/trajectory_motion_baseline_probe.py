#!/usr/bin/env python
"""Inspect two preselected raw-minmax fixed-readout validation samples."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.trajlg_evaluate_checkpoint import load_model
from src.loss.trajectory_correlation_loss import is_target_track

RUN = ROOT/'runs/trajectory_feasibility_20261023/raw_minmax_20261027'
OUT = ROOT/'runs/trajectory_feasibility_20261023/motion_aggregation_20261028_preflight'


def main():
    torch.set_num_threads(2)
    targets = {'0019.pt':'val:9127321:e0:p15','0025.pt':'val:9127321:e0:p20'}
    protocol = {'samples': targets, 'variant':'C', 'selection':'existing fixed geometry list, independent of model score',
                'arm':'trained raw-minmax A2 fixed offset0', 'checkpoint':'last epoch26/step36450',
                'network_forwards':2, 'precision':'FP32, four-sample cached batches',
                'coordinates':'L3 grid anchor raw t=4t3, raw f=2f3; floor for query, not claimed receptive-field center',
                'metadata_use':'offline indexing only; never model forward feature'}
    (OUT/'baseline_probe_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    cfg=OmegaConf.load(RUN/'lightning_logs/version_0/config_final.yaml')
    model=load_model(cfg,str(RUN/'lightning_logs/version_0/checkpoints/last.ckpt'),'cuda:0').eval()
    captured={}
    model.trajectory_correlation.register_forward_hook(lambda m,a,o: captured.update(corr=o))
    model.trajectory_mixer.lag_weight_proj.register_forward_hook(lambda m,a,o: captured.update(lags=o))
    records=[]
    for name,pid in targets.items():
        batch=torch.load(RUN/'evaluation/cache/validation'/name,map_location='cpu')
        i=next(i for i,m in enumerate(batch['metadata']) if m['pair_id']==pid and m['variant']=='C')
        meta=batch['metadata'][i]; target=next(t for t in meta['line_tracks'] if is_target_track(t,meta))
        weak=np.flatnonzero(target['weak']); assert len(weak)
        frame=int(weak[0]); frequency=float(target['f_emit_hz'][frame]); t3=frame//4; f3=int((frequency-float(meta['frequency_origin_hz']))//2)
        with torch.no_grad(): out=model(batch['network_input'].cuda())
        discrepancy=float((out['seg'].cpu()-batch['seg']).abs().max())
        assert discrepancy < 1e-4, discrepancy
        corr=captured['corr']; lag=captured['lags'].softmax(1)
        valid=corr['correlation_valid_mask'][i,:,:,t3,f3].detach().cpu().numpy()
        weights=lag[i,:,t3,f3].detach().cpu().numpy()
        gate=float(corr['trajectory_confidence'][i,0,t3,f3]); score=out['seg'][i,0,frame].sigmoid().cpu().numpy()
        row={'pair_id':pid,'sample_id':meta['sample_id'],'weak_frame':frame,'target_hz':frequency,'l3_t':t3,'l3_f':f3,
             'raw_cache_max_abs_difference':discrepancy,'confidence':gate,'lags':[1,2,4,8],
             'lag_weights':weights.tolist(),'valid_by_lag':valid[:,0].tolist(), 'offsets':[0]}
        records.append(row)
        left=max(0,int(frequency)-12);right=min(256,int(frequency)+13); fig,axes=plt.subplots(1,2,figsize=(10,3.5))
        axes[0].plot(np.arange(left,right),score[left:right],marker='.');axes[0].axvline(frequency,color='cyan',label='target')
        neighbor=next((x for x in meta['line_tracks'] if x.get('role')=='background_neighbor'),None)
        if neighbor is not None:axes[0].axvline(float(neighbor['f_emit_hz'][frame]),color='orange',label='neighbor')
        axes[0].axhline(.7836,color='red',ls='--',label='frozen threshold');axes[0].set(xlabel='Hz',ylabel='seg probability',ylim=(0,1));axes[0].legend(fontsize=8)
        axes[1].bar(['4','8','16','32'],weights);axes[1].set(xlabel='source lag (raw frames)',ylabel='lag weight',ylim=(0,1),title=f'fixed offset=0; confidence={gate:.3f}')
        fig.suptitle(f'{pid} frame {frame}: actual input raw-minmax + equalized');fig.tight_layout();fig.savefig(OUT/(pid.split(':')[-1]+'_fixed_weights.png'),dpi=140);plt.close(fig)
    (OUT/'baseline_probe.json').write_text(json.dumps({'protocol':protocol,'records':records},indent=2)+'\n')
    print(json.dumps(records))


if __name__ == '__main__':main()
