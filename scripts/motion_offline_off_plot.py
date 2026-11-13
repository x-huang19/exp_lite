#!/usr/bin/env python
"""Draw the first prelocked cached pair without model forward."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
PAIR=ROOT/'runs/motion_correspondence_20261104/paired_supervision_20261105/recovery_20261105/recovery_epoch10_20261105/supervised_resume11_20261112'


def main(output):
    batches={a:torch.load(PAIR/a/'evaluation/cache/test/0000.pt',map_location='cpu') for a in ('control','supervised')}
    fig,axes=plt.subplots(4,2,figsize=(10,10),sharex=True,sharey=True)
    for col,(variant,index) in enumerate((('B',1),('D',3))):
        b=batches['control'];meta=b['metadata'][index];assert meta['pair_id'].endswith(':p0') and meta['variant']==variant
        target=next(t for t in meta['line_tracks'] if t['role']=='target');f=np.asarray(target['f_emit_hz'])
        start=int(meta['fade_start_frame']);end=int(meta['fade_end_frame']);lo=max(0,start-8);hi=min(256,end+8)
        f0=int(f[start]);left=max(0,f0-10);right=min(256,f0+11)
        raw=b['network_input'][index,0].float();mn=raw.amin(-1,keepdim=True);mx=raw.amax(-1,keepdim=True);raw=((raw-mn)/(mx-mn).clamp_min(1e-8)).numpy()
        images=[raw,batches['control']['seg'][index,0].sigmoid().numpy(),batches['supervised']['seg'][index,0].sigmoid().numpy(),b['valid_mask'][index,0].numpy()]
        titles=['raw min-max','control probability','supervised probability','valid mask']
        for r,(image,title) in enumerate(zip(images,titles)):
            ax=axes[r,col];ax.imshow(image[lo:hi,left:right],origin='lower',aspect='auto',extent=(left,right,lo,hi),vmin=0,vmax=1,cmap='viridis')
            ax.plot(f[lo:hi],np.arange(lo,hi)+.5,color='red',lw=1)
            ax.axhspan(start,end,color='white',alpha=.13);ax.set_title(f'{variant}: {title}');ax.set_ylabel('frame')
        axes[-1,col].set_xlabel('frequency (Hz)')
    fig.suptitle('First frozen pair p0; shaded weak/off, red target; original model output')
    fig.tight_layout();fig.savefig(output,dpi=140);plt.close(fig)


if __name__=='__main__':main(Path(sys.argv[1]))
