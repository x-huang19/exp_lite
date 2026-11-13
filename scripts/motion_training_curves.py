#!/usr/bin/env python
"""Export comparable sampled train and validation metrics from resumed runs."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'runs/motion_correspondence_20261104/paired_supervision_20261105'
REC=BASE/'recovery_20261105/recovery_epoch10_20261105'


def load(path):
    files=list(path.glob('events.out.tfevents*')); assert len(files)==1,(path,files)
    ev=EventAccumulator(str(files[0]),size_guidance={'scalars':0}).Reload()
    return {tag:{x.step:x.value for x in ev.Scalars(tag)} for tag in ev.Tags()['scalars']}


def main(out):
    out.mkdir(exist_ok=False)
    sources={'control':[(BASE/'control/lightning_logs/version_0',0,2700),
                        (BASE/'recovery_20261105/control/lightning_logs/version_0',2700,13500),
                        (REC/'control/lightning_logs/version_0',13500,36450)],
             'supervised':[(REC/'supervised/lightning_logs/version_0',0,14850),
                           (REC/'supervised_resume11_20261112/supervised/lightning_logs/version_0',14850,36450)]}
    tags=('val/loss_total','val/loss_seg','val/loss_local','val_anchor_precision','val_anchor_recall','val_anchor_f1')
    result=[]
    for arm,segments in sources.items():
        events=[(load(path),start,end) for path,start,end in segments]
        for epoch in range(27):
            lo,hi=epoch*1350,(epoch+1)*1350
            train=[];vals={tag:[] for tag in tags}
            for data,start,end in events:
                seg=data.get('train/loss_seg',{});local=data.get('train/loss_local',{})
                train.extend((step,seg[step]+.05*local[step]) for step in seg.keys()&local.keys()
                             if lo<=step<hi and start<=step<end)
                for tag in tags:
                    vals[tag].extend((step,value) for step,value in data.get(tag,{}).items()
                                     if lo<=step<hi and start<=step<end)
            assert len({s for s,v in train})==len(train),(arm,epoch,'duplicate train')
            row={'arm':arm,'epoch':epoch+1,'train_sampled_batches':len(train),
                 'train_sampled_seg_plus_local':float(np.mean([v for s,v in train])) if train else None}
            for tag,values in vals.items():
                assert len(values)<=1,(arm,epoch,tag,values)
                row[tag]=values[0][1] if values else None
            result.append(row)
    with (out/'curves.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,(key,title) in zip(axes.flat,[('train_sampled_seg_plus_local','Train sampled seg + 0.05 local'),
      ('val/loss_total','Validation total loss'),('val/loss_seg','Validation segmentation loss'),
      ('val_anchor_precision','Validation precision @ 0.5'),('val_anchor_recall','Validation recall @ 0.5'),
      ('val_anchor_f1','Validation F1 @ 0.5')]):
        for arm in sources:
            rows=[r for r in result if r['arm']==arm and r[key] is not None]
            ax.plot([r['epoch'] for r in rows],[r[key] for r in rows],label=arm)
        ax.axvline(15.5,color='gray',linestyle=':',linewidth=.8);ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.2)
    axes[0,0].legend();fig.tight_layout();fig.savefig(out/'curves.png',dpi=150)
    print('saved',out,'rows',len(result),'missing',[(r['arm'],r['epoch']) for r in result if r['val/loss_total'] is None])


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
