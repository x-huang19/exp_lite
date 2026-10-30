#!/usr/bin/env python
"""Decompose saved readout heads on CPU; no network forward."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from src.loss.trajectory_correlation_loss import target_track
from scripts.trajectory_mechanism_check import support

OUT=ROOT/'runs/trajectory_feasibility_20261023/shared_score_probe_20261030'


def main():
    dest=OUT/'analysis.json'
    if dest.exists():raise FileExistsError(dest)
    data=torch.load(OUT/'queries.pt',map_location='cpu'); weights=data['weights']
    metadata={e['sample_id']:e['metadata'] for e in data['events']}; rows=[]; errors=[]
    for q in data['queries']:
        qt,qf=q['query_cell'];meta=metadata[q['sample_id']]; tr=target_track(meta);t=q['center_frame']
        li=int(q['lag_probability'].argmax()); w=weights['offset_weight'].reshape(4,7,-1)[li]; b=weights['offset_bias'].reshape(4,7)[li]
        local=q['encoded_local']; mean=q['encoded_spatial_mean']; recomputed=w@local+b
        error=float((recomputed-q['offset_logits'][li]).abs().max());errors.append(error)
        assert error<.001
        assert int(recomputed.masked_fill(~q['valid'][li],-1e4).argmax())==int(q['offset_probability'][li].argmax())
        p=q['offset_probability'][li]; winner=int(p.argmax()); candidates=[i for i in range(7) if i!=winner and q['valid'][li,i]]
        competitor=max(candidates,key=lambda i:float(p[i])) if candidates else winner
        diff=w[winner]-w[competitor]
        components={'bias':float(b[winner]-b[competitor]),'mean':float(diff@mean),
                    'local':float(diff@(local-mean))}
        lg=weights['lag_weight']; lb=weights['lag_bias'];ld=q['drift'];lm=q['drift_spatial_mean']
        assert torch.allclose(lg@ld+lb,q['lag_logits'],atol=2e-5,rtol=1e-5)
        lagwin=int(q['lag_probability'].argmax()); lagrunner=int(torch.topk(q['lag_probability'],2).indices[1]); d=lg[lagwin]-lg[lagrunner]
        lagparts={'bias':float(lb[lagwin]-lb[lagrunner]),'mean':float(d@lm),'local':float(d@(ld-lm))}
        lag=(1,2,4,8)[li]; source=t+4*lag; source_valid=source<len(tr['active']) and tr['active'][source] and not tr['unknown'][source] and not tr['boundary'][source]
        delta=float(tr['f_emit_hz'][source]-tr['f_emit_hz'][t]) if source<len(tr['active']) else None
        same=support(delta) if delta is not None and source_valid else set();neighbor=set()
        if source<len(tr['active']):
            for x in meta['line_tracks']:
                if x.get('role')=='background_neighbor' and x['active'][source] and not x['unknown'][source] and not x['boundary'][source]:
                    neighbor |= support(float(x['f_emit_hz'][source]-tr['f_emit_hz'][t]))
        same={i for i in same if q['valid'][li,i]};neighbor={i for i in neighbor if q['valid'][li,i]}
        corr=q['correlation'][li].masked_fill(~q['valid'][li],-1e4).softmax(0)
        def mass(x,s):return float(x[list(s)].sum()) if s else 0.
        rows.append({'sample_id':q['sample_id'],'center_frame':t,'cell_event_frames':q['cell_event_frames'],
          'center_event':q['center_event'],'center_active_known':q['center_active_known'],'query_cell':[qt,qf],
          'lag_seconds':lag*4,'lag_weight':float(q['lag_probability'][li]),'lag_probability':q['lag_probability'].tolist(),
          'offset_peak':winner-3,'runner':competitor-3,'offset_peak_probability':float(p[winner]),
          'offset_prob_bias_only':float(b.softmax(0)[winner]),'offset_prob_mean_plus_bias':float((w@mean+b).softmax(0)[winner]),
          'offset_margin_parts':components,'lag_margin_parts':lagparts,'source_time_valid':source<len(tr['active']),
          'source_active_known':bool(source_valid),'same_delta_hz':delta,
          'same_support':sorted(i-3 for i in same),'neighbor_support':sorted(i-3 for i in neighbor),
          'support_overlap':bool(same&neighbor),'raw_same_only':mass(corr,same-neighbor),
          'raw_neighbor_only':mass(corr,neighbor-same),'weight_same_only':mass(p,same-neighbor),
          'weight_neighbor_only':mass(p,neighbor-same),'weight_shared':mass(p,same&neighbor),
          'raw_max_offset':int(corr.argmax())-3})
    summary={}
    for category, subset in [('all',rows),('C', [r for r in rows if r['sample_id'].endswith(':C')]),
                              ('C_event_cell',[r for r in rows if r['sample_id'].endswith(':C') and r['cell_event_frames']]),
                              ('C_center_weak',[r for r in rows if r['sample_id'].endswith(':C') and r['center_event']])]:
        if not subset:continue
        summary[category]={'queries':len(subset),'offset_plus1':sum(r['offset_peak']==1 for r in subset),
          'lag32':sum(r['lag_seconds']==32 for r in subset),
          'lag32_mean_probability':float(np.mean([r['lag_probability'][3] for r in subset])),
          'offset_bias_only_mean_peak_probability':float(np.mean([r['offset_prob_bias_only'] for r in subset])),
          'offset_mean_plus_bias_mean_peak_probability':float(np.mean([r['offset_prob_mean_plus_bias'] for r in subset]))}
    dest.write_text(json.dumps({'summary':summary,'rows':rows,'no_new_forward':True,
                               'cpu_head_max_logit_error':max(errors),'peak_indices_match':True},indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':torch.set_num_threads(2);main()
