#!/usr/bin/env python
"""Join recorded training and validation scalars across the three recoveries."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def event(path):
    ev=EventAccumulator(str(path),size_guidance={'scalars':0}).Reload()
    return {tag:{x.step:x.value for x in ev.Scalars(tag)} for tag in ev.Tags()['scalars']}


def one(directory):
    paths=list(Path(directory).glob('events.out.tfevents*'));assert len(paths)==1,(directory,paths)
    return paths[0]


def main(out):
    out.mkdir(exist_ok=False)
    resumed=Path('/tmp/el_1hz_resume_a100_20261117')
    old=Path('/tmp/el_1hz_matched_a100_20261117')
    sources={'C':[(Path('/tmp/el_1hz_eval_20261118/C_original_events.tfevents'),0,18*270),
                  (one(resumed/'C/lightning_logs/version_0'),18*270,54*270)],
             'B':[(one(old/'B/lightning_logs/version_0'),0,48*270),
                  (one(resumed/'B/lightning_logs/version_0'),48*270,54*270)],
             'supervised':[(one(old/'supervised/lightning_logs/version_0'),0,45*270),
                           (one(resumed/'supervised/lightning_logs/version_0'),45*270,54*270)]}
    valtags=('val/loss_total','val_anchor_precision','val_anchor_recall','val_anchor_f1')
    rows=[]
    for arm,segments in sources.items():
        events=[(event(p),start,end) for p,start,end in segments]
        for epoch in range(54):
            lo,hi=epoch*270,(epoch+1)*270;train=[];values={k:[] for k in valtags}
            for data,start,end in events:
                seg=data.get('train/loss_seg',{});local=data.get('train/loss_local',{})
                train.extend((s,seg[s]+.05*local[s]) for s in seg.keys()&local.keys() if lo<=s<hi and start<=s<end)
                for key in valtags:
                    values[key].extend((s,v) for s,v in data.get(key,{}).items() if lo<=s<hi and start<=s<end)
            assert train and len({s for s,_ in train})==len(train),(arm,epoch,'train coverage')
            assert all(len(v)==1 for v in values.values()),(arm,epoch,{k:len(v) for k,v in values.items()})
            row={'arm':arm,'epoch':epoch+1,'train_sampled_batches':len(train),
                 'train_sampled_seg_plus_local':float(np.mean([v for _,v in train]))}
            row.update({k:values[k][0][1] for k in valtags});rows.append(row)
    with (out/'curves.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for ax,(key,title) in zip(axes.flat,[('train_sampled_seg_plus_local','Train: sampled seg + 0.05 local'),
                                        ('val/loss_total','Validation loss'),('val_anchor_f1','Validation F1 @ 0.5'),
                                        ('val_anchor_recall','Validation recall @ 0.5')]):
        for arm,color in (('B','#0072BD'),('C','#D95319'),('supervised','#7E2F8E')):
            part=[r for r in rows if r['arm']==arm];ax.plot([r['epoch'] for r in part],[r[key] for r in part],color=color,label=arm)
        ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.22)
    axes[0,0].legend();fig.tight_layout();fig.savefig(out/'curves.png',dpi=150);plt.close(fig)
    info={'state':'complete','epochs_per_arm':54,'rows':len(rows),
          'sources':{a:[{'path':str(p),'sha256':sha(p),'start_step':s,'end_step':e} for p,s,e in v] for a,v in sources.items()},
          'train':'logged batch-sampled segmentation plus 0.05 local loss; excludes additional positive correspondence loss',
          'validation':'anchor metrics at probability 0.5; not frozen evaluation thresholds'}
    with (out/'metadata.json').open('x') as f:json.dump(info,f,indent=2);f.write('\n')
    print(json.dumps({'state':'complete','rows':len(rows),'epochs_per_arm':54}),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
