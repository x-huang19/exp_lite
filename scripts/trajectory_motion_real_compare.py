#!/usr/bin/env python
"""Two preselected native real clips; matched model inputs, qualitative only."""
import hashlib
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


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def main(run,device):
    protocol=json.loads((run/'protocol.json').read_text());baseline=Path(protocol['baseline_run'])
    assert (run/'evaluation/complete.json').is_file()
    out=run/'native_real_compare';out.mkdir(exist_ok=False)
    # Fixed before looking at either model: one 180 s-start clip per existing event.
    files=[ROOT/'runs/v4_followup/real20/S5_180s.npz',ROOT/'runs/v4_followup/real20/S59_180s.npz']
    meta={'selection':[str(p) for p in files],'selection_basis':'first 180s clip of each existing source event, before model comparison',
          'band_hz':[40,60],'band_basis':'pre-existing raw-only provisional 48-50Hz reference with context; not a model-selected band',
          'limitations':'native labels unavailable; no accuracy, true weak presence, or independent causal gain claim',
          'input':'same native spectrum for both; each applies raw-minmax and equalization from original input',
          'models':{},'clips':[]}
    models={}
    for name,root in [('fixed',baseline),('along',run)]:
        cfg=OmegaConf.load(root/'lightning_logs/version_0/config_final.yaml')
        assert cfg.model.pglg.input.raw_minmax and cfg.model.pglg.experiment_variant=='A2'
        ckpt=root/'lightning_logs/version_0/checkpoints/last.ckpt'
        models[name]=load_model(cfg,str(ckpt),device).eval()
        meta['models'][name]={'checkpoint':str(ckpt),'sha256':digest(ckpt),'threshold':json.loads((root/'evaluation/threshold.json').read_text())['threshold']}
    for path in files:
        with np.load(path,allow_pickle=False) as d:
            spectrum=d['spectrum'].astype(np.float32);frequency=d['frequency_hz'];times=d['frame_center_seconds']
        assert spectrum.shape==(256,256) and np.array_equal(frequency,np.arange(20,276)) and np.isfinite(spectrum).all()
        x=torch.from_numpy(spectrum)[None,None].to(device)
        scores={}
        with torch.no_grad():
            for name,model in models.items():scores[name]=model(x)['seg'][0,0].sigmoid().cpu().numpy()
        lo,hi=20,41; f=frequency[lo:hi];fig,axes=plt.subplots(1,3,figsize=(12,5),sharey=True)
        axes[0].imshow(np.log1p(spectrum[:,lo:hi]),origin='lower',aspect='auto',extent=[f[0]-.5,f[-1]+.5,times[0]-.5,times[-1]+.5],cmap='magma');axes[0].set_title('input (log display only)')
        for ax,name in zip(axes[1:],['fixed','along']):
            image=scores[name][:,lo:hi];ax.imshow(image,origin='lower',aspect='auto',extent=[f[0]-.5,f[-1]+.5,times[0]-.5,times[-1]+.5],vmin=0,vmax=1)
            binary=image>meta['models'][name]['threshold']
            if binary.any() and not binary.all():ax.contour(f,times,binary,levels=[.5],colors='red',linewidths=.5)
            ax.set_title(f'{name}: frozen val threshold')
        for ax in axes:ax.axvspan(48,50,color='cyan',alpha=.15);ax.set_xlabel('Hz')
        axes[0].set_ylabel('seconds from source event');fig.suptitle(f'{path.stem}: native qualitative, labels unavailable');fig.tight_layout();fig.savefig(out/(path.stem+'.png'),dpi=140);plt.close(fig)
        np.savez_compressed(out/(path.stem+'_probabilities.npz'),fixed=scores['fixed'],along=scores['along'])
        meta['clips'].append({'path':str(path),'sha256':digest(path),'input_shape':list(spectrum.shape),'figure':str(out/(path.stem+'.png'))})
    (out/'result.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':torch.set_num_threads(2);main(Path(sys.argv[1]).resolve(),sys.argv[2])
