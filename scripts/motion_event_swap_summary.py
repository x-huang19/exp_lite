#!/usr/bin/env python
"""Independent-pair statistics for the frozen B/D crossfade intervention."""
import json
from pathlib import Path
import sys
import numpy as np


def main(root):
    d=json.loads((root/'evidence.json').read_text());rows=d['results'];assert len(rows)==32 and (root/'complete.json').is_file()
    rng=np.random.default_rng(20261113);arms={}
    for arm in ('control','supervised'):
        arrays={k:[] for k in ('B_probability','D_probability','B_weak_hit','D_label_match')}
        effects={'B':{},'D':{}}
        for r in rows:
            b=r['arms'][arm]['B'];off=r['arms'][arm]['D']
            for key,e in (('B_probability',b),('D_probability',off)):
                arrays[key].append((np.mean([x['original_prob'] for x in e['local']]),np.mean([x['swapped_prob'] for x in e['local']])))
            arrays['B_weak_hit'].append(tuple(np.mean([x['hit'] for x in b['weak'][mode]]) for mode in ('original','swapped')))
            arrays['D_label_match'].append(tuple(off[mode]['off_hits']/off[mode]['off_frames'] for mode in ('original','swapped')))
        metrics={}
        for k,values in arrays.items():
            a=np.asarray(values);delta=a[:,1]-a[:,0];bootstrap=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
            metrics[k]={'pairs':len(a),'original':float(a[:,0].mean()),'swapped':float(a[:,1].mean()),
              'delta':float(delta.mean()),'delta_ci95':np.quantile(bootstrap,[.025,.975]).tolist(),
              'positive_pairs':int((delta>0).sum()),'negative_pairs':int((delta<0).sum()),'unchanged_pairs':int((delta==0).sum())}
        for v in ('B','D'):
            ev=[r['arms'][arm][v] for r in rows]
            for key in ('logit_delta_mean_abs_outside_event','logit_delta_mean_abs_event_outside_support'):
                values=[e[key] for e in ev];effects[v][key]={'mean':float(np.mean(values)),'max':float(np.max(values))}
            for key in ('adapter_channel_delta_mean_abs_outside_event','adapter_channel_delta_mean_abs_event_outside_support'):
                arr=np.asarray([e[key] for e in ev]);effects[v][key]={'mean':arr.mean(0).tolist(),'max':arr.max(0).tolist()}
        arms[arm]={'metrics':metrics,'outside_effects':effects}
    edges={}
    for v in ('B','D'):
        values=[r['input_edges'][v] for r in rows]
        edges[v]={k:{'mean':float(np.mean([x[k] for x in values])),'max':float(np.max([x[k] for x in values]))}
                  for k in values[0]}
    result={'pairs':32,'arms':arms,'input_edges':edges,'clear_H0_checks':'unchanged original inputs; no-correction logits asserted exact',
      'intervals':'10000 paired pair-level bootstrap; swapped minus original',
      'limits':'D receiving B contains weak signal: D label match is counterfactual, not true-off false alarm; synthetic pressure; minmax/equalization may change outside replacement support'}
    out=root/'summary.json';assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main(Path(sys.argv[1]))
