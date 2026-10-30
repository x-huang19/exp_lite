#!/usr/bin/env python
"""Offline two-peak matches and errors, with both-model common-frame intersection."""
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.trajectory_position_results import interval
from src.loss.trajectory_correlation_loss import is_target_track
from src.metrics.paired_scene_evaluator import _runs, _match


def detect_pair(probability, threshold, truth, ti, ni, origin=0.):
    det=_runs(probability,threshold)
    for d in det:d['center']+=origin
    match=_match(truth,det,2.);both=ti in match and ni in match
    ambiguous=bool(both and any(any(j!=idx and abs(det[match[idx]]['center']-v)<=2. for j,v in enumerate(truth)) for idx in (ti,ni)))
    return {'both':both,'ambiguous':ambiguous,
            'weak_error_hz':abs(det[match[ti]]['center']-truth[ti]) if both else None,
            'neighbor_error_hz':abs(det[match[ni]]['center']-truth[ni]) if both else None}


def main(run):
    assert (run/'evaluation/complete.json').is_file()
    base=Path(json.loads((run/'protocol.json').read_text())['baseline_evaluation'])
    dest=run/'results/paired_peak_errors.json'
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():raise FileExistsError(dest)
    arms={'fixed':base,'treatment':run/'evaluation'}
    threshold={k:json.loads((p/'threshold.json').read_text())['threshold'] for k,p in arms.items()}
    result={}
    for split in ('test','legacy_test'):
        pairs=defaultdict(list)
        for path in sorted((base/'cache'/split).glob('*.pt')):
            batches={name:torch.load(p/'cache'/split/path.name,map_location='cpu') for name,p in arms.items()}
            for field in ('network_input','ground_truth','valid_mask'):
                assert torch.equal(batches['fixed'][field],batches['treatment'][field])
            for i,meta in enumerate(batches['fixed']['metadata']):
                assert meta['sample_id']==batches['treatment']['metadata'][i]['sample_id']
                if meta['variant']!='C':continue
                target=next(t for t in meta['line_tracks'] if is_target_track(t,meta))
                for t in np.flatnonzero(target['weak']):
                    tracks=[v for v in meta['line_tracks'] if v['active'][t] and not v['unknown'][t] and not v['boundary'][t]]
                    ti=next((j for j,v in enumerate(tracks) if is_target_track(v,meta)),None)
                    ni=next((j for j,v in enumerate(tracks) if v.get('role')=='background_neighbor' and v.get('neighbor_group_id')==target.get('neighbor_group_id') and target.get('neighbor_group_id',-1)>=0),None)
                    if ti is None or ni is None:continue
                    truth=[float(v['f_emit_hz'][t]) for v in tracks]; origin=float(meta.get('frequency_origin_hz',0))
                    row={'frame':int(t),'truth_separation_hz':abs(truth[ti]-truth[ni])}
                    for name,b in batches.items():
                        row[name]=detect_pair(b['seg'][i,0,t].sigmoid(),threshold[name],truth,ti,ni,origin)
                    pairs[meta['pair_id']].append(row)
        assert len(pairs)==120
        per=[]
        for pid,frames in pairs.items():
            row={'pair_id':pid,'frames':frames}
            for mode in ('all','unambiguous'):
                common=[f for f in frames if all(f[a]['both'] and (mode=='all' or not f[a]['ambiguous']) for a in arms)]
                for name in arms:
                    for metric in ('weak_error_hz','neighbor_error_hz'):
                        row[f'{mode}_{name}_{metric}']=float(np.mean([f[name][metric] for f in common])) if common else None
            per.append(row)
        table={}
        for mode in ('all','unambiguous'):
            for metric in ('weak_error_hz','neighbor_error_hz'):
                a=f'{mode}_fixed_{metric}';b=f'{mode}_treatment_{metric}'
                eligible=[p for p in per if p[a] is not None and p[b] is not None]
                table[f'{mode}_{metric}']={'fixed':interval([p[a] for p in eligible]),'treatment':interval([p[b] for p in eligible]),
                  'paired_delta':interval([p[b]-p[a] for p in eligible]),'common_frames':sum(sum(f['fixed']['both'] and f['treatment']['both'] and (mode=='all' or not f['fixed']['ambiguous'] and not f['treatment']['ambiguous']) for f in p['frames']) for p in eligible)}
        result[split]={'thresholds':threshold,'table':table,'pairs':per,
                       'rule':'same frames with both truth tracks matched in both models; pair weighted; no new forward'}
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({s:v['table'] for s,v in result.items()}))


if __name__=='__main__':torch.set_num_threads(2);main(Path(sys.argv[1]).resolve())
