#!/usr/bin/env python
"""Offline baseline metadata audit and deterministic training-startup resample."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from scripts.trajectory_mechanism_check import support
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate
from src.experiments.run_artifacts import write_json_atomic
from src.loss.trajectory_correlation_loss import target_track


def summarize(metas):
    lag_by_pair={s:[] for s in (4,8,16,32)};all_lines=[];phases=Counter();lengths=Counter();sides=Counter();availability=Counter();overlap=Counter()
    for meta in metas:
        assert meta['variant']=='C'
        target=target_track(meta);weak=np.asarray(target['weak'],bool);freq=np.asarray(target['f_emit_hz'],float)
        frames=np.flatnonzero(weak);assert frames.size
        lengths[int(len(frames))]+=1;phases[int(frames[0]%4)]+=1
        neighbors=[tr for tr in meta['line_tracks'] if tr.get('role')=='background_neighbor']
        assert len(neighbors)==1
        neighbor=neighbors[0];nf=np.asarray(neighbor['f_emit_hz'],float)
        sides['higher' if nf[frames[0]]>freq[frames[0]] else 'lower']+=1
        for tr in meta['line_tracks']:
            f=np.asarray(tr['f_emit_hz'],float);valid=np.asarray(tr['active'],bool)&~np.asarray(tr['unknown'],bool)&~np.asarray(tr['boundary'],bool)
            d=np.abs(np.diff(f));mask=valid[:-1]&valid[1:]
            all_lines.append({'pair_id':meta['pair_id'],'component_id':tr['component_id'],
               'active_frames':int(valid.sum()),'absolute_velocity_hz_s_mean':float(d[mask].mean()) if mask.any() else None,
               'excursion_hz':float(np.ptp(f[valid])) if valid.any() else None})
        valid=np.asarray(target['active'],bool)&~np.asarray(target['unknown'],bool)&~np.asarray(target['boundary'],bool)
        for lag in lag_by_pair:
            source=frames+lag;inside=source<len(freq);q=frames[inside];s=source[inside]
            legal=valid[q]&valid[s];q=q[legal];s=s[legal];availability[str(lag)]+=int(len(q))
            if len(q):lag_by_pair[lag].append(float(np.mean(np.abs(freq[s]-freq[q]))))
            for t,u in zip(q,s):
                same=support(freq[u]-freq[t]);near=support(nf[u]-freq[t]);overlap[str(lag)]+=int(bool(same&near))
    def stats(v):
        v=[x for x in v if x is not None]
        return {'count':len(v),'mean':float(np.mean(v)) if v else None,'p50':float(np.median(v)) if v else None,
                'p95':float(np.quantile(v,.95)) if v else None}
    return {'pairs':len(metas),'line_components':len(all_lines),'fade_lengths':dict(lengths),'fade_start_mod4':dict(phases),
      'neighbor_side':dict(sides),'absolute_weak_lag_hz_pair_weighted':{str(k):stats(v) for k,v in lag_by_pair.items()},
      'weak_lag_valid_frames':dict(availability),'weak_lag_overlap_frames':dict(overlap),
      'per_line_mean_absolute_velocity_hz_s':stats([x['absolute_velocity_hz_s_mean'] for x in all_lines]),
      'per_line_total_excursion_hz':stats([x['excursion_hz'] for x in all_lines]),'lines':all_lines}


def main(source,out):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    val=[]
    for path in sorted((source/'evaluation/cache/validation').glob('*.pt')):
        batch=torch.load(path,map_location='cpu');val.extend(m for m in batch['metadata'] if m['variant']=='C')
    assert len(val)==120
    cfg=OmegaConf.load(source/'resolved_config.yaml');dc=instantiate(cfg.data.dataset)
    dc.random_snr=True;dc.snr_range=[-28,-19]
    dataset=DatasetOnlineGenerate(dc,[],dataset_role='train');dataset.set_epoch(27)
    startup=json.loads((source/'startup.json').read_text());ids=[s for b in startup['batches'] for s in b['sample_ids'] if s.endswith(':C')]
    train=[]
    for sample_id in ids:
        pair=int(sample_id.split(':')[-2][1:]);block,group=divmod(pair,7)
        assert group in (0,4);index=block*10+(5 if group==0 else 6)
        assert dataset.v4_sample_descriptor(index)['sample_id']==sample_id
        sample=dataset[index];assert sample.metadata['sample_id']==sample_id;train.append(sample.metadata)
    result={'validation_C':summarize(val),'train_startup_C':summarize(train),
      'sampling':'validation all 120 pairs; train C examples among actual first 32 shuffled batches of resumed epoch27, not a full-epoch census',
      'model_forward_count':0,'weak_source':'weak means nonzero attenuation; true off and unknown excluded',
      'support_rule':'legacy 2Hz triangular support; overlap is geometric, not physical source identity'}
    write_json_atomic(str(out/'baseline_geometry.json'),result)
    print(json.dumps({k:{z:v[z] for z in ('pairs','line_components','fade_lengths','fade_start_mod4','neighbor_side','absolute_weak_lag_hz_pair_weighted','weak_lag_valid_frames','weak_lag_overlap_frames')} for k,v in result.items() if isinstance(v,dict)},indent=2))


if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
