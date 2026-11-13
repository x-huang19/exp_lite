#!/usr/bin/env python
"""Pair-weighted summaries for frozen temporal-correction intervention."""
import json
from pathlib import Path
import sys
import numpy as np


def main(root):
    evidence=json.loads((root/'evidence.json').read_text());rows=evidence['results']
    assert len(rows)==32 and (root/'complete.json').exists()
    rng=np.random.default_rng(20261113);result={}
    for arm in ('control','supervised'):
        by={}
        for label,variant,metric in [('clear_A_coverage','A','coverage'),('weak_B','B','hit'),
          ('weak_C','C','hit'),('neighbor_C','C','neighbor_hit'),('both_C','C','both_hit'),('off_D','D','off')]:
            pairs=[]
            for row in rows:
                e=row['arms'][arm]['events'][variant];a=e['original'];b=e['no_correction']
                if metric=='coverage':
                    x=next(t['coverage'] for t in a['lines'] if t['target'])
                    y=next(t['coverage'] for t in b['lines'] if t['target'])
                elif metric=='off':
                    assert a['off_frames']==b['off_frames'] and a['off_frames']
                    x=a['off_hits']/a['off_frames'];y=b['off_hits']/b['off_frames']
                else:
                    w=e['weak'];items=[(x[metric],y[metric]) for x,y in zip(w['original'],w['no_correction'])
                                      if x[metric] is not None and y[metric] is not None]
                    if not items:continue
                    x=np.mean([i for i,j in items]);y=np.mean([j for i,j in items])
                pairs.append((x,y))
            values=np.asarray(pairs);delta=values[:,1]-values[:,0]
            boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
            by[label]={'pairs':len(values),'original':float(values[:,0].mean()),'no_correction':float(values[:,1].mean()),
              'delta':float(delta.mean()),'delta_ci95':np.quantile(boot,[.025,.975]).tolist(),'pairs_changed':int((delta!=0).sum())}
        by['H0']={k:sum(r['arms'][arm]['events']['H0']['alarm'][k] for r in rows)
                  for k in ('original','no_correction')}
        by['off_by_lag']={}
        for lag in (4,8,16,32):
            lagrows=[r['arms'][arm]['events']['D'] for r in rows if r['pair']['lag_seconds']==lag]
            by['off_by_lag'][str(lag)]={mode:float(np.mean([e[mode]['off_hits']/e[mode]['off_frames'] for e in lagrows]))
                                         for mode in ('original','no_correction')}
        result[arm]=by
    output={'pairs':len(rows),'arms':result,'bootstrap':'10000 paired resamples of pair IDs, no-correction minus original',
      'limits':'synthetic pressure not natural prevalence; removing mixed-fused correction includes more than alignment; baseline full logits not previously saved'}
    out=root/'summary.json';assert not out.exists();out.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__':main(Path(sys.argv[1]))
