#!/usr/bin/env python
"""Frozen-model qualitative native and injected real-background examples.

No native quantitative scores or test-derived thresholds. References must be
created from raw data before prediction, and remain explicitly provisional.
"""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.trajlg_evaluate_checkpoint import load_model
from src.experiments.run_artifacts import write_json_atomic


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(2)
    manifest=json.loads(args.manifest.read_text())
    origin=float(manifest['frequency_origin_hz'])
    reference=json.loads(args.reference.read_text())
    if reference['basis'] != 'raw waveform/spectrogram and original experiment metadata; no model predictions':
        raise ValueError('native reference must be independent of model predictions')
    args.output.mkdir(parents=True,exist_ok=False)
    model=load_model(OmegaConf.load(args.config),str(args.checkpoint),'cpu')
    records=[]
    with torch.no_grad():
        for record in manifest['records']:
            for clip in record['clips']:
                source=Path(clip['path'])
                spectrum=np.load(source)['spectrum']
                probability=model(torch.as_tensor(spectrum)[None,None])['seg'][0,0].sigmoid().numpy()
                fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
                extent=[origin-.5,origin+255.5,-.5,255.5]
                axes[0].imshow(np.log1p(spectrum),origin='lower',aspect='auto',cmap='magma',extent=extent)
                axes[1].imshow(probability,origin='lower',aspect='auto',vmin=0,vmax=1,extent=extent)
                for ax in axes:
                    ax.axvspan(48,50,color='cyan',alpha=.2,label='raw-only provisional reference band')
                    ax.set_xlabel('frequency (Hz)')
                axes[0].set_ylabel('frame (1s)');axes[0].set_title(source.stem+' native, other bins unknown')
                axes[1].set_title('frozen checkpoint probability, qualitative only')
                fig.tight_layout();fig.savefig(args.output/(source.stem+'.png'),dpi=140);plt.close(fig)
                records.append({'source':str(source),'prediction_figure':str(args.output/(source.stem+'.png'))})
        semi=json.loads((args.manifest.parent/'semi_synthetic/manifest.json').read_text())
        selected=[row for row in semi['samples'] if row['split']=='test' and row['pair_id'].endswith(':0') and row['variant'] in ('B','C','D')]
        for row in selected:
            path=Path(row['path'])
            if not path.is_absolute():path=args.manifest.parent/'semi_synthetic'/path.name
            data=np.load(path);spectrum=data['network_input'];truth=data['ground_truth']
            probability=model(torch.as_tensor(spectrum)[None,None])['seg'][0,0].sigmoid().numpy()
            fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
            for ax,value,title in zip(axes,(np.log1p(spectrum),truth,probability),('measured background + injected line','injected reference','frozen probability')):
                ax.imshow(value[:,int(180-origin):int(195-origin)],origin='lower',aspect='auto',extent=[179.5,194.5,-.5,255.5]);ax.set_title(title);ax.set_xlabel('Hz')
            axes[0].set_ylabel('frame (1s)');fig.tight_layout();fig.savefig(args.output/(path.stem+'.png'),dpi=140);plt.close(fig)
    checkpoint=torch.load(args.checkpoint,map_location='cpu')
    write_json_atomic(str(args.output/'status.json'),{'state':'qualitative_complete','checkpoint':str(args.checkpoint),
        'epoch':checkpoint.get('epoch'),'global_step':checkpoint.get('global_step'),'reference':str(args.reference),
        'manifest':str(args.manifest),'native':records,'semi_synthetic_examples':len(selected),
        'frequency_origin_hz':origin,'frequency_hz':[origin,origin+255],
        'quantitative_state':'pending terminal common-budget checkpoints and simulation-val thresholds',
        'limitation':'Intermediate checkpoint; provisional native references, no trustworthy native quantitative gain.'})


if __name__=='__main__':main()
