#!/usr/bin/env python
"""Summarize a frozen pressure replay at independent-pair granularity."""
import json
from pathlib import Path
import sys
import numpy as np


def main(root):
    evidence=json.loads((root/'evidence.json').read_text()); rows=evidence['results']
    assert len(rows)==32 and (root/'complete.json').is_file()
    rng=np.random.default_rng(20261113);summary={}
    for arm in ('control','supervised'):
        subsets={str(lag):[r['arms'][arm] for r in rows if r['pair']['lag_seconds']==lag] for lag in (4,8,16,32)}
        perlag={}
        for lag,values in subsets.items():
            perlag[lag]={'pairs':len(values),
              'same_weight':float(np.mean([x['same_mass'] for x in values])),
              'neighbor_weight':float(np.mean([x['neighbor_mass'] for x in values])),
              'raw_same_wins':sum(x['same_best_raw']>x['neighbor_best_raw'] for x in values),
              'winner_same':sum(x['winner'] in x['same_offsets'] for x in values),
              'winner_neighbor':sum(x['winner'] in x['neighbor_offsets'] for x in values),
              'lag_weight':float(np.mean([x['lag_weight'] for x in values]))}
        allvalues=[r['arms'][arm] for r in rows]
        metrics={}
        for name,variant,field in [('weak_B','B','hit'),('weak_C','C','hit'),
                                   ('neighbor_C','C','neighbor_hit'),('both_C','C','both_hit')]:
            values=[]
            for item in allvalues:
                w=item['events'][variant]['weak'];a=w['original'];b=w['offset0']
                aligned=[(u[field],v[field]) for u,v in zip(a,b) if u[field] is not None and v[field] is not None]
                if aligned:values.append((np.mean([u for u,v in aligned]),np.mean([v for u,v in aligned])))
            values=np.asarray(values);delta=values[:,0]-values[:,1]
            boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
            metrics[name]={'pairs':len(values),'original':float(values[:,0].mean()),'offset0':float(values[:,1].mean()),
              'difference':float(delta.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'pairs_changed':int((delta!=0).sum())}
        vals=[]
        for item in allvalues:
            e=item['events']['D'];a=e['original'];b=e['offset0'];assert a['off_frames']==b['off_frames'] and a['off_frames']
            vals.append((a['off_hits']/a['off_frames'],b['off_hits']/b['off_frames']))
        vals=np.asarray(vals);diff=vals[:,0]-vals[:,1];boot=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(1)
        metrics['off_D']={'pairs':len(vals),'original':float(vals[:,0].mean()),'offset0':float(vals[:,1].mean()),
          'difference':float(diff.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'pairs_changed':int((diff!=0).sum())}
        summary[arm]={'per_lag':perlag,'metrics':metrics,
          'H0_alarms':{mode:sum(x['events']['H0']['alarm'][mode] for x in allvalues) for mode in ('original','offset0')},
          'feature_change_median':{k:float(np.median([x[k] for x in allvalues])) for k in ('context_delta_norm','fused_delta_norm','skip_delta_norm')},
          'clear_A_line_coverage':float(np.mean([next(v['coverage'] for v in x['events']['A']['original']['lines'] if v['target']) for x in allvalues]))}
    result={'cache_replay_max_abs':evidence['cache_replay_max_abs'],'pairs':32,'arms':summary,
      'intervals':'10000 bootstrap resamples of independent pair IDs; original minus offset0',
      'limits':'per-lag 8 pairs only; synthetic pressure, global offset0 changes boundaries; no physical V purity'}
    out=root/'summary.json';assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main(Path(sys.argv[1]))
