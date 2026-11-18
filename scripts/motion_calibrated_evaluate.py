#!/usr/bin/env python
"""Audit frozen calibrated scenes, then evaluate three completed arms."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate
from src.data.preprocess.spec_augment import generate_background_noise
from src.loss.trajectory_correlation_loss import target_track
from scripts.motion_abc_evaluate import publish,sha
from scripts.motion_abc_summary import table
from scripts.motion_supervision_summary import compare
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajectory_readout_results import paired_metrics
from scripts.v4_mainline_evaluate import calibrate,evaluate_split,evaluation_dataset
import scripts.motion_independent_source_audit as source_audit

STUDY=Path(os.environ.get('MOTION_STUDY',str(ROOT/'runs/motion_correspondence_20261104'))).resolve()
MANIFEST=STUDY/'weak1hz_matched_a100_20261117/independent_manifest.json'
MANIFEST_SHA='4e04f2335bebff0aef68ed525fbab3f545cae6aa6db214c00e4dc7af36154bd8'
EXPECTED={'B':'1ca6a92fad174c1ca0498a7b036ed2c531e0de6e97d002114360ba0edbeeae74',
          'C':'877c9119ea6c6f92f3072c75b86789e56baf3c203a3f9bbc7804980a6e2b5372',
          'supervised':'06b2a7e6c2c2f33fcf6f0bf152fb58e11e03ab58fbb9c73f7eedd4f50519f377'}
ARMS=tuple(EXPECTED)
DS=None


def inputs():
    p=STUDY/'weak1hz_resume_a100_20261117'
    out={a:{'config':p/a/'resolved_config.yaml','checkpoint':p/a/'checkpoints/epoch53.ckpt'} for a in ARMS}
    for a,x in out.items():
        status=json.loads((p/a/'status.json').read_text());assert status['state']=='training_complete_evaluation_pending'
        assert sha(x['checkpoint'])==EXPECTED[a]
    assert sha(MANIFEST)==MANIFEST_SHA
    return out


def test_dataset(config,seed):
    dc=instantiate(OmegaConf.load(config).data.dataset)
    dc.len_each_epoch=1800
    dc.simulation=(OmegaConf.to_container(dc.simulation,resolve=True)
                   if OmegaConf.is_config(dc.simulation) else dict(dc.simulation))
    dc.simulation['test_seed']=seed
    return DatasetOnlineGenerate(dc,[],dataset_role='test')


def init_audit(config,seed):
    global DS
    torch.set_num_threads(1)
    DS=test_dataset(config,seed);source_audit.DS=DS


def audit_one(item):
    index,descriptor=item
    expected=dict(descriptor,background_type='white')
    row=source_audit.evaluate((index,expected))
    if row['state']!='ok':return row
    try:
        sample=DS[index*5+2];meta=sample.metadata;target=target_track(meta);weak=np.asarray(target['weak'],bool)
        assert meta['weak_line_snr_1hz_db']==descriptor['weak_line_snr_1hz_db']
        assert int(weak.sum())==32 and meta['fade_db']==6. and meta['background_boost_db']==0.
        noise=generate_background_noise(256*2000,1.,np.random.default_rng(meta['noise_seed'])).reshape(256,2000)
        w=np.mean(noise**2,axis=1)[weak]
        actual=10*np.log10(np.sum(w*10**(np.asarray(target['weak_snr_db'])[weak]/10))/(np.sum(w)/1000))
        assert abs(actual-descriptor['weak_line_snr_1hz_db'])<.001
        row['weak_snr_1hz_db']=float(actual);return row
    except Exception as e:
        return {'pair_id':descriptor['pair_id'],'state':'failed','error':repr(e)}


def audit(scratch,durable):
    paths=inputs();manifest=json.loads(MANIFEST.read_text());assert manifest['pairs']==360
    ds=test_dataset(paths['B']['config'],manifest['base_seed'])
    for i,row in enumerate(manifest['rows']):
        for j,v in enumerate(('A','B','C','D','H0')):
            d=ds.v4_sample_descriptor(5*i+j)
            for key in ('pair_id','scene_seed','noise_seed','weak_line_snr_1hz_db'):
                assert d[key]==row[key],(i,key)
            assert d['variant']==v
    with ProcessPoolExecutor(max_workers=2,initializer=init_audit,initargs=(str(paths['B']['config']),manifest['base_seed'])) as pool:
        rows=list(pool.map(audit_one,enumerate(manifest['rows']),chunksize=2))
    ok=[r for r in rows if r['state']=='ok']
    result={'state':'complete' if len(ok)==360 else 'failed','manifest_sha256':MANIFEST_SHA,
            'requested_pairs':360,'successful_pairs':len(ok),'failed_pairs':360-len(ok),
            'verified_variants':5*len(ok),'movement':dict(Counter(r['movement'] for r in ok)),
            'background':dict(Counter(r['background'] for r in ok)),
            'weak_snr_1hz_minmax':[min(r['weak_snr_1hz_db'] for r in ok),max(r['weak_snr_1hz_db'] for r in ok)] if ok else None,
            'scene_attempts_total':sum(r['scene_attempts'] for r in ok), 'rows':rows}
    publish(durable/'source_audit.json',result)
    assert result['state']=='complete',f"source audit failed: {result['failed_pairs']} pairs"
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


def validate(scratch,durable):
    paths=inputs();audit_result=json.loads((durable/'source_audit.json').read_text())
    assert audit_result['state']=='complete' and audit_result['manifest_sha256']==MANIFEST_SHA
    result={}
    for arm in ARMS:
        cfg=OmegaConf.load(paths[arm]['config']);val=evaluation_dataset(cfg,'validation')
        model=load_model(cfg,str(paths[arm]['checkpoint']),'cuda:0')
        threshold,detail=calibrate(model,val,'cuda:0')
        result[arm]={'threshold':threshold,**detail}
        del model;torch.cuda.empty_cache()
    publish(durable/'thresholds.json',{'state':'validation_thresholds_frozen','arms':result,
       'checkpoint_sha256':{a:sha(paths[a]['checkpoint']) for a in ARMS},
       'config_sha256':{a:sha(paths[a]['config']) for a in ARMS},'manifest_sha256':MANIFEST_SHA,
       'source_audit_sha256':sha(durable/'source_audit.json'),
       'selection':'last epoch53/step14580; 10000-bin validation valid negative-pixel FAR <= 0.001'})
    print(json.dumps(result),flush=True)


def independent(scratch,durable):
    paths=inputs();frozen=json.loads((durable/'thresholds.json').read_text())
    assert frozen['state']=='validation_thresholds_frozen' and frozen['manifest_sha256']==MANIFEST_SHA
    assert frozen['source_audit_sha256']==sha(durable/'source_audit.json')
    assert all(sha(paths[a]['checkpoint'])==frozen['checkpoint_sha256'][a] and sha(paths[a]['config'])==frozen['config_sha256'][a] for a in ARMS)
    manifest=json.loads(MANIFEST.read_text())
    for arm in ARMS:
        data=test_dataset(paths[arm]['config'],manifest['base_seed'])
        for i,row in enumerate(manifest['rows']):
            d=data.v4_sample_descriptor(i*5)
            assert all(d[k]==row[k] for k in ('pair_id','scene_seed','noise_seed','weak_line_snr_1hz_db'))
        cfg=OmegaConf.load(paths[arm]['config']);model=load_model(cfg,str(paths[arm]['checkpoint']),'cuda:0')
        out=scratch/arm/'evaluation';out.mkdir(parents=True,exist_ok=False)
        threshold=frozen['arms'][arm]['threshold'];publish(out/'threshold.json',{'threshold':threshold})
        metrics=evaluate_split(model,data,threshold,device='cuda:0',prediction_cache=out/'cache/independent')
        assert metrics['sample_count']==1800
        publish(out/'legacy_metrics.json',metrics);publish(durable/(arm+'_metrics.json'),metrics)
        del model;torch.cuda.empty_cache()
    publish(durable/'independent_complete.json',{'state':'independent_complete','manifest_sha256':MANIFEST_SHA,
        'source_audit_sha256':sha(durable/'source_audit.json'),'thresholds_sha256':sha(durable/'thresholds.json'),
        'arms':list(ARMS),'pairs':360,'variants_per_pair':5})


def summary(scratch,durable):
    done=json.loads((durable/'independent_complete.json').read_text())
    assert done['thresholds_sha256']==sha(durable/'thresholds.json')
    audit_rows=json.loads((durable/'source_audit.json').read_text())['rows']
    source={r['pair_id']:r for r in audit_rows if r['state']=='ok'};assert len(source)==360
    frozen=json.loads((durable/'thresholds.json').read_text())['arms']
    scenes={a:{(x['pair_id'],x['variant']):x for x in paired_metrics(json.loads((scratch/a/'evaluation/legacy_metrics.json').read_text()))['scenes']} for a in ARMS}
    groups={'all':set(source)}
    for label in ('stable','small','more_motion'):
        groups['movement:'+label]={p for p,r in source.items() if r['movement']==label}
    raw={name:{a:Counter() for a in ARMS} for name in groups}
    for arm in ARMS:
        paths=sorted((scratch/arm/'evaluation/cache/independent').glob('*.pt'));assert len(paths)==450
        seen=set()
        for path in paths:
            batch=torch.load(path,map_location='cpu')
            for i,m in enumerate(batch['metadata']):
                pid,v=m['pair_id'],m['variant'];assert pid in source and (pid,v) not in seen;seen.add((pid,v))
                neg=(batch['ground_truth'][i,0]<=.5)&(batch['valid_mask'][i,0]>.5)
                pred=batch['seg'][i,0].sigmoid()>frozen[arm]['threshold'];fp=int((pred&neg).sum());n=int(neg.sum())
                for group in ('all','movement:'+source[pid]['movement']):
                    item=raw[group][arm];item['negative_fp']+=fp;item['negative_pixels']+=n
                    if v=='H0':item['h0_fp']+=fp;item['h0_negative_pixels']+=n;item['h0_scenes']+=1;item['h0_scene_alarms']+=int(fp>0)
        assert len(seen)==1800
    comparisons={}
    for first,second in (('B','C'),('C','supervised')):
        pair=scratch/f'compare_{first}_{second}'
        for alias,arm in (('control',first),('supervised',second)):
            parent=pair/alias;parent.mkdir(parents=True)
            (parent/'evaluation').symlink_to(scratch/arm/'evaluation',target_is_directory=True)
        data=compare(pair,'independent',expected=360);rows=data['pairs'];assert {r['pair_id'] for r in rows}==set(source)
        for row in rows:
            for alias,arm in (('control',first),('supervised',second)):
                pid=row['pair_id'];clear=scenes[arm][pid,'A'];near=scenes[arm][pid,'C']
                row[alias]['clear_all_line_recall']=1-clear['unmatched_line_frame_ratio'] if clear['unmatched_line_frame_ratio'] is not None else None
                row[alias]['weak_neighbor_merge']=near['weak_strong_neighbor_merge_ratio']
                row[alias]['weak_neighbor_mismatch']=near['weak_strong_neighbor_mismatch_ratio']
        comparisons[first+'_to_'+second]={name:{'pairs':len(ids),'table':table([r for r in rows if r['pair_id'] in ids])} for name,ids in groups.items()}
        comparisons[first+'_to_'+second]['per_pair']=rows
    publish(durable/'summary.json',{'state':'complete','pairs':360,'thresholds':frozen,'comparisons':comparisons,
      'pooled_negative_counts':raw,'manifest_sha256':MANIFEST_SHA,'source_audit_sha256':sha(durable/'source_audit.json'),
      'definition':'pair-weighted, 10000 paired bootstrap draws; delta is second minus first',
      'limits':'white synthetic background only; localization conditional on common weak hits; neighbor mismatch is a proxy; C trained partly on A40'})


if __name__=='__main__':
    torch.set_num_threads(2)
    phase,scratch,durable=sys.argv[1:];scratch=Path(scratch).resolve();durable=Path(durable).resolve()
    if phase in ('validate','independent'):install_vectorized_ota()
    with (durable/(phase+'_launch.json')).open('x') as f:
        json.dump({'phase':phase,'pid':os.getpid(),'pgid':os.getpgrp(),'DO_NOT_RELAUNCH':True},f)
    {'audit':audit,'validate':validate,'independent':independent,'summary':summary}[phase](scratch,durable)
