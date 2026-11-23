#!/usr/bin/env python
"""Combine existing scalar exports with the six-epoch continuation events."""
import csv
from pathlib import Path
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT=Path(__file__).resolve().parents[1]
EXPORT=ROOT/'.trellis/tasks/archive/2026-11/10-23-trajectory-feasibility/training_scalar_export'
ORIGINAL={'fixed':'raw_minmax_20261027','shared':'shared_score_20261030'}
TAGS=('train/loss_seg','train/loss_local','val/loss_total','val/loss_seg','val/loss_local',
      'val_anchor_precision','val_anchor_recall','val_anchor_f1','val/final_precision','val/final_recall')


def add(store,tag,step,value):
    if step in store[tag] and abs(store[tag][step]-value)>1e-7:
        raise ValueError(f'conflicting scalar {tag} at {step}')
    store[tag][step]=value


def main(pair):
    output=pair/'training_curves.csv'
    if output.exists():raise FileExistsError(output)
    rows=[]
    for arm,old in ORIGINAL.items():
        store={tag:{} for tag in TAGS}
        with (EXPORT/old/'scalars.csv').open() as f:
            for x in csv.DictReader(f):
                if x['tag'] in store:add(store,x['tag'],int(x['step']),float(x['value']))
        events=EventAccumulator(str(pair/arm/'lightning_logs/version_0'),size_guidance={'scalars':0});events.Reload()
        for tag in TAGS:
            if tag in events.Tags()['scalars']:
                for x in events.Scalars(tag):add(store,tag,x.step,float(x.value))
        for epoch in range(33):
            lo=epoch*1350;hi=(epoch+1)*1350
            steps=sorted(k for k in store['train/loss_seg'] if lo<=k<hi and k in store['train/loss_local'])
            assert steps, (arm,epoch,'no same-step train scalars')
            row={'arm':arm,'epoch':epoch+1,'phase':'course' if epoch<15 else 'mixed',
                 'train_sampled_batches':len(steps),
                 'train_seg_plus_005_local_sampled_mean':sum(store['train/loss_seg'][s]+.05*store['train/loss_local'][s] for s in steps)/len(steps)}
            for tag in TAGS[2:]:
                vals=[v for s,v in store[tag].items() if lo<=s<hi]
                assert len(vals)==1,(arm,epoch,tag,len(vals))
                row[tag]=vals[0]
            rows.append(row)
    with output.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    print(f'{len(rows)} epoch rows written to {output}; train values are logged-batch means, not full-epoch means')


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
