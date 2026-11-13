#!/usr/bin/env python
"""Summarize frozen L5 swaps, bootstrapping independent pairs."""
import json
from pathlib import Path
import sys
import numpy as np


def main(root):
    rows=json.loads((root/'evidence.json').read_text())['results'];assert len(rows)==32 and (root/'complete.json').exists()
    rng=np.random.default_rng(20261113);arms={}
    for arm in ('control','supervised'):
        samples={k:[] for k in ('B_fixed_logit','D_fixed_logit','B_fixed_probability','D_fixed_probability','B_weak_hit','D_reference_match')}
        for r in rows:
            variants=r['arms'][arm]['variants'];b=variants['B'];d=variants['D']
            for variant,e in (('B',b),('D',d)):
                for suffix in ('logit','probability'):
                    key='prob' if suffix=='probability' else 'logit'
                    samples[f'{variant}_fixed_{suffix}'].append(tuple(np.mean([x[f'{mode}_{key}'] for x in e['local']]) for mode in ('original','swapped')))
            samples['B_weak_hit'].append(tuple(np.mean([x['hit'] for x in b['weak'][mode]]) for mode in ('original','swapped')))
            samples['D_reference_match'].append(tuple(d[mode]['off_hits']/d[mode]['off_frames'] for mode in ('original','swapped')))
        metrics={}
        for name,values in samples.items():
            a=np.asarray(values);delta=a[:,1]-a[:,0];boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
            metrics[name]={'pairs':len(a),'original':float(a[:,0].mean()),'swapped':float(a[:,1].mean()),
              'delta':float(delta.mean()),'delta_ci95':np.quantile(boot,[.025,.975]).tolist(),
              'positive_pairs':int((delta>0).sum()),'negative_pairs':int((delta<0).sum()),'unchanged_pairs':int((delta==0).sum())}
        effects={}
        for v in ('B','D'):
            e=[r['arms'][arm]['variants'][v] for r in rows]
            effects[v]={k:{'mean':float(np.mean([x[k] for x in e])),'max':float(np.max([x[k] for x in e]))}
              for k in ('outside_event_logit_abs_mean','outside_event_logit_abs_max','outside_event_threshold_flip_fraction')}
        rel={k:{'mean':float(np.mean([r['arms'][arm][k] for r in rows])),
                'median':float(np.median([r['arms'][arm][k] for r in rows])),
                'max':float(np.max([r['arms'][arm][k] for r in rows]))}
             for k in ('l5_relative_change_B','l5_relative_change_D')}
        b=np.asarray(samples['B_fixed_logit']);d=np.asarray(samples['D_fixed_logit'])
        arms[arm]={'metrics':metrics,'outside_event':effects,'l5_relative_change':rel,
          'both_predicted_direction_pairs':int(((b[:,1]<b[:,0])&(d[:,1]>d[:,0])).sum()),
          'opposite_direction_pairs':int(((b[:,1]>b[:,0])&(d[:,1]<d[:,0])).sum())}
    result={'pairs':32,'arms':arms,'bootstrap':'10000 pair-ID resamples; swapped minus original',
      'limits':'L5 whole-tensor swaps may be off-manifold; unchanged A/H0 is integrity check, not sham; D swapped is counterfactual, not natural FAR'}
    out=root/'summary.json';assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main(Path(sys.argv[1]))
