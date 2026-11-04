#!/usr/bin/env python
"""Freeze and audit a deterministic v4 motion-evidence diagnostic population."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from scripts.trajectory_mechanism_check import support
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate
from src.experiments.run_artifacts import write_json_atomic
from src.loss.trajectory_correlation_loss import is_target_track, target_track

SEEDS={'train':4725101,'validation':4725102,'test':4725103}
DATASET=None


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def dataset(cfg,role,count,background):
    dc=instantiate(cfg.data.dataset);dc.len_each_epoch=count;dc.random_snr=True;dc.snr_range=[-28,-19]
    sim=dict(OmegaConf.to_container(dc.simulation,resolve=True) if OmegaConf.is_config(dc.simulation) else dc.simulation)
    sim.update(seed=SEEDS['train'],validation_seed=SEEDS['validation'],test_seed=SEEDS['test'])
    sim['dynamics_version']='compact_motion_v1';sim['fade']=dict(sim.get('fade',{}),duration_frames=[1,2,4,8,16,32],motion_fraction=.5)
    sim['motion_evidence']={'transition_probability':.2,'neighbor_side':'balanced',
        'neighbor_independent_probability':.2,'background_type':background}
    dc.simulation=sim
    return DatasetOnlineGenerate(dc,[],dataset_role=role)


def prepare(base,out):
    out.mkdir(parents=True,exist_ok=False);cfg=OmegaConf.load(base/'resolved_config.yaml')
    OmegaConf.save(cfg,out/'baseline_resolved_config.yaml')
    sets={};counts={'train':5400,'validation':600,'test':1800}
    for role,count in counts.items():
        ds=dataset(cfg,role,count,'mixed' if role=='test' else 'white')
        rows=[ds.v4_sample_descriptor(i) for i in range(count)]
        if role=='test':
            for r in rows:
                kind=('white','colored','nonstationary')[int(np.random.default_rng(r['scene_seed']+919).integers(0,3))]
                r['background_recording_id']=f"{kind}:{r['split']}:{r['noise_seed']}";r['background_type']=kind
        with (out/f'{role}.jsonl').open('x') as f:
            for row in rows:f.write(json.dumps(row,sort_keys=True)+'\n')
        sets[role]={r['scene_seed'] for r in rows}
    train_all={int((SEEDS['train']*1000003+i*9176+e*131+101)&0xffffffff) for e in range(27) for i in range(3780)}
    assert not train_all&sets['validation'] and not train_all&sets['test'] and not sets['validation']&sets['test']
    assert len(sets['validation'])==120 and len(sets['test'])==360
    write_json_atomic(str(out/'manifest.json'),{'seeds':SEEDS,'samples':counts,'unique_pairs':{k:len(v) for k,v in sets.items()},
      'source_config_sha256':digest(base/'resolved_config.yaml'),'files':{f'{r}.jsonl':digest(out/f'{r}.jsonl') for r in counts},
      'train_scene_epochs_checked':27,'train_val_test_scene_seed_intersections':0,
      'diagnostic_test':'360 sequential independent pairs; no acceptance/rejection by motion or model output; 5 variants each',
      'new_data_assumptions':'short 1/2/4 and long 8/16/32 seconds equiprobable; transition probability .2 and 2–4 Hz / 32–96 s; neighbor independent probability .2, relative total drift +/-1.5 Hz; balanced side requested; synthetic backgrounds equally likely by seed; not natural prevalence',
      'snr':'requested total foreground before fade / noise power, dB; not local weak-line SNR',
      'DO_NOT_RELAUNCH':True})
    print(json.dumps({'pairs':{k:len(v) for k,v in sets.items()},'test_background_pairs':dict(Counter(r['background_type'] for r in rows if r['variant']=='C'))}))


def init_worker(config_path):
    global DATASET
    torch.set_num_threads(1);DATASET=dataset(OmegaConf.load(config_path),'test',1800,'mixed')


def audit_pair(index):
    samples={v:DATASET[index*5+j] for j,v in enumerate(('A','B','C','D','H0'))};metas={v:s.metadata for v,s in samples.items()}
    assert len({m['pair_id'] for m in metas.values()})==1
    assert len({m['noise_seed'] for m in metas.values()})==1
    assert len({m['background_recording_id'] for m in metas.values()})==1
    assert len({m['fade_start_frame'] for m in metas.values()})==1
    assert max(m['background_power'] for m in metas.values())-min(m['background_power'] for m in metas.values())<1e-7
    targets={v:target_track(metas[v]) for v in ('A','B','C','D')}
    for v in ('B','C','D'):assert np.array_equal(targets['A']['f_emit_hz'],targets[v]['f_emit_hz'])
    tr=targets['C'];base=targets['B'];off=targets['D'];weak=np.asarray(tr['weak'],bool);off_mask=np.asarray(off['true_off'],bool)
    assert np.array_equal(weak,off_mask) and weak.sum()>0
    assert np.asarray(tr['active'])[weak].all() and (np.asarray(tr['amplitude'])[weak]>0).all()
    assert not np.asarray(off['active'])[off_mask].any() and (np.asarray(off['amplitude'])[off_mask]==0).all()
    assert not metas['H0']['line_tracks'] and not samples['H0'].ground_truth.any()
    for sample in samples.values():
        assert torch.isfinite(sample.network_input).all() and torch.isfinite(sample.ground_truth).all()
        assert sample.network_input.shape==sample.ground_truth.shape==sample.valid_mask.shape==(1,256,256)
    f=np.asarray(tr['f_emit_hz'],float);neighbor=next(x for x in metas['C']['line_tracks'] if x['role']=='background_neighbor')
    nf=np.asarray(neighbor['f_emit_hz'],float);frame=np.flatnonzero(weak);lags={};counts={}
    for lag in (4,8,16,32):
        q=frame[frame+lag<256];s=q+lag;valid=np.asarray(tr['active'])[s]&~np.asarray(tr['unknown'])[s]&~np.asarray(tr['boundary'])[s]
        q=q[valid];s=s[valid];diff=f[s]-f[q]
        lags[str(lag)]=float(np.mean(np.abs(diff))) if diff.size else None
        counts[str(lag)]={'valid':int(len(q)),'same_neighbor_overlap':int(sum(bool(support(f[u]-f[t])&support(nf[u]-f[t])) for t,u in zip(q,s)))}
    delta=nf-f;max32=lags['32'];stratum='unavailable' if max32 is None else 'static' if max32<.25 else 'small' if max32<1. else 'larger'
    strict=0;strict_lags=Counter();centers=np.unique(frame//4)*4+2
    for q in centers:
        if q>=256 or not weak[q] or not tr['active'][q] or tr['unknown'][q] or tr['boundary'][q]:continue
        qcell=int(np.floor(f[q]/2))
        if not 3<=qcell<=124:continue
        for lag in (4,8,16,32):
            s=int(q+lag)
            if s>=256 or not tr['active'][s] or tr['unknown'][s] or tr['boundary'][s]:continue
            same=support(f[s]-f[q]);near=support(nf[s]-f[q]);other=set();uncertain=False
            for line in metas['C']['line_tracks']:
                if is_target_track(line,metas['C']):continue
                if line['unknown'][s] or line['boundary'][s]:uncertain=True
                if line['role']!='background_neighbor' and line['active'][s] and not line['unknown'][s] and not line['boundary'][s]:
                    other |= support(float(line['f_emit_hz'][s])-f[q])
            if same and near and not uncertain and not same&(near|other) and not near&other:
                strict+=1;strict_lags[str(lag)]+=1
    off_blocks=off_mask.reshape(64,4);mixed_off=int(np.sum(off_blocks.any(axis=1)&~off_blocks.all(axis=1)))
    return {'pair_id':metas['C']['pair_id'],'length':int(weak.sum()),'phase':int(frame[0]%4),'lag_abs_mean_hz':lags,
      'lag_counts':counts,'stratum':stratum,'neighbor_side':'higher' if delta[frame[0]]>0 else 'lower',
      'neighbor_initial_gap_hz':float(abs(delta[frame[0]])),'neighbor_min_gap_hz':float(np.abs(delta).min()),
      'crosses_neighbor':bool(np.any(np.diff(np.sign(delta))!=0)),'background':metas['C']['motion_evidence']['background_type'],
      'motion':metas['C']['motion_evidence'],'target_excursion_hz':float(np.ptp(f)),
      'target_velocity_abs_max_hz_s':float(np.max(np.abs(np.diff(f)))),
      'strict_query_lags':strict,'strict_lags':dict(strict_lags),'mixed_off_blocks':mixed_off,
      'scene_attempts':metas['C']['scene_attempts'],'track_count':len(metas['C']['line_tracks']),
      'visual':{'spec':samples['C'].network_input[0].numpy(),'label':samples['C'].ground_truth[0].numpy(),
        'valid':samples['C'].valid_mask[0].numpy(),'target':f,'neighbor':nf,'weak':weak} if index in (0,1,2,3) else None}


def audit(out):
    manifest=json.loads((out/'manifest.json').read_text());start=time.time()
    with (out/'audit_launch.json').open('x') as f:json.dump({'start_unix':start,'workers':2,'pairs':360,'DO_NOT_RELAUNCH':True},f)
    with ProcessPoolExecutor(max_workers=2,initializer=init_worker,initargs=(str(out/'baseline_resolved_config.yaml'),)) as pool:
        rows=list(pool.map(audit_pair,range(360),chunksize=2))
    assert len({r['pair_id'] for r in rows})==360
    plots=[r.pop('visual') for r in rows[:4]]
    data={'pairs':len(rows),'variants_rendered':len(rows)*5,'seconds':time.time()-start,
      'lengths':dict(Counter(r['length'] for r in rows)),'phase':dict(Counter(r['phase'] for r in rows)),
      'strata':dict(Counter(r['stratum'] for r in rows)),'neighbor_side':dict(Counter(r['neighbor_side'] for r in rows)),
      'neighbor_crossing_pairs':sum(r['crosses_neighbor'] for r in rows),
      'background':dict(Counter(r['background'] for r in rows)),
      'transition_requested':sum(r['motion']['transition_requested'] for r in rows),
      'transition_applied':sum(r['motion']['transition_applied'] for r in rows),
      'transition_failed':sum(r['motion']['transition_requested'] and not r['motion']['transition_applied'] for r in rows),
      'neighbor_independent_requested':sum(r['motion']['neighbor_independent_requested'] for r in rows),
      'neighbor_independent_applied':sum(r['motion']['neighbor_independent_applied'] for r in rows),
      'strict_eligible_pairs':sum(r['strict_query_lags']>0 for r in rows),
      'strict_query_lags':sum(r['strict_query_lags'] for r in rows),
      'strict_pairs_by_stratum':dict(Counter(r['stratum'] for r in rows if r['strict_query_lags']>0)),
      'mixed_off_blocks':sum(r['mixed_off_blocks'] for r in rows),
      'lag_abs_mean_hz':{str(l):float(np.mean([r['lag_abs_mean_hz'][str(l)] for r in rows if r['lag_abs_mean_hz'][str(l)] is not None])) for l in (4,8,16,32)},
      'source_valid_counts':{str(l):sum(r['lag_counts'][str(l)]['valid'] for r in rows) for l in (4,8,16,32)},
      'overlap_counts':{str(l):sum(r['lag_counts'][str(l)]['same_neighbor_overlap'] for r in rows) for l in (4,8,16,32)},
      'rows':rows,'interpretation':'fixed stress mixture and sequential seed sample; not a natural prevalence estimate; support overlap is geometric'}
    write_json_atomic(str(out/'data_audit.json'),data)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ax,p in zip(axes.flat,plots):
        ax.imshow(p['spec'],origin='lower',aspect='auto',interpolation='nearest',cmap='magma')
        ax.plot(p['target'],np.arange(256),color='cyan',lw=.7);ax.plot(p['neighbor'],np.arange(256),color='lime',lw=.7)
        ax.scatter(p['target'][p['weak']],np.flatnonzero(p['weak']),s=3,c='white');ax.set(xlabel='frequency bin',ylabel='frame')
    fig.tight_layout();fig.savefig(out/'data_examples.png',dpi=130);plt.close(fig)
    write_json_atomic(str(out/'data_complete.json'),{'state':'complete','pairs':len(rows),'elapsed_seconds':data['seconds']})
    print(json.dumps({k:v for k,v in data.items() if k!='rows'},indent=2))


if __name__=='__main__':
    torch.set_num_threads(2);mode,*args=sys.argv[1:]
    if mode=='prepare':prepare(*(Path(x).resolve() for x in args))
    elif mode=='audit':audit(Path(args[0]).resolve())
    else:raise ValueError(mode)
