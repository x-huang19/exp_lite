#!/usr/bin/env python
"""One bounded validation-only observation of a completed shared continuation."""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_mechanism_check import query_evidence
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajectory_readout_results import weak_outcomes
from src.experiments.run_artifacts import write_json_atomic
from src.metrics.line_temporal_diagnostics import temporal_scene

BATCHES=('0000.pt','0013.pt','0014.pt','0018.pt','0019.pt','0025.pt')
PAIR_SUFFIXES=('p0','p11','p15','p20')


def cpu(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    return x


@torch.no_grad()
def main(run,out):
    assert (run/'evaluation/complete.json').is_file()
    manifest=json.loads((run.parent/'source_manifest.json').read_text())
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha
               for name,sha in manifest.items() if name.startswith('src/')), 'model source differs from training snapshot'
    out.mkdir(exist_ok=False);start=time.monotonic()
    threshold=json.loads((run/'evaluation/threshold.json').read_text())['threshold']
    checkpoint=run/'lightning_logs/version_0/checkpoints/last.ckpt'
    ck=torch.load(checkpoint,map_location='cpu');assert (ck['epoch'],ck['global_step'])==(32,44550);del ck
    write_json_atomic(str(out/'launch.json'),{'checkpoint':str(checkpoint),'threshold':threshold,
      'selection':'existing validation pairs p0/p11/p15/p20; A/B/C/D',
      'batches':BATCHES,'precision':'FP32','DO_NOT_RELAUNCH':True})
    install_vectorized_ota();model=load_model(OmegaConf.load(run/'resolved_config.yaml'),str(checkpoint),'cuda:0')
    all_queries=[];events=[];checks=[]
    for name in BATCHES:
        batch=torch.load(run/'evaluation/cache/validation'/name,map_location='cpu');capture={}
        def save(key):return lambda m,a,o:capture.update({key:o})
        def before(key):return lambda m,a:capture.update({key:a[0]})
        mix=model.trajectory_mixer;corr=model.trajectory_correlation
        hooks=[corr.register_forward_pre_hook(before('correlation_input')),corr.register_forward_hook(save('corr')),
               mix.register_forward_pre_hook(before('l3')),mix.register_forward_hook(save('mixer')),
               mix.drift.register_forward_hook(save('drift')),mix.value_proj.register_forward_pre_hook(before('value_input')),
               mix.value_proj.register_forward_hook(save('value')),mix.lag_weight_proj.register_forward_pre_hook(before('lag_input')),
               mix.lag_weight_proj.register_forward_hook(save('lag_logits')),
               mix.value_out.register_forward_hook(save('aligned')),mix.align_proj.register_forward_hook(save('fused_base')),
               mix.short_temporal.register_forward_hook(save('short')),
               model.decoder.register_forward_pre_hook(lambda m,a:capture.update({'decoder_skips':a[1]}))]
        try:logits=model(batch['network_input'].to('cuda:0'))['seg']
        finally:
            for hook in hooks:hook.remove()
        delta=float((logits.float().cpu()-batch['seg']).abs().max())
        assert torch.allclose(logits.float().cpu(),batch['seg'],atol=1e-6,rtol=1e-5), (name,delta)
        checks.append({'batch':name,'cache_max_abs':delta,
          'qk_pre_drift':torch.equal(capture['correlation_input'],capture['l3']),
          'value_post_drift':torch.equal(capture['value_input'],capture['drift']),
          'lag_post_drift':torch.equal(capture['lag_input'],capture['drift']),
          'mixer_output_to_l3_skip':torch.equal(capture['decoder_skips'][1],capture['mixer']['output'])})
        features=cpu({k:capture[k] for k in ('l3','corr','mixer','drift','value','lag_logits','aligned','fused_base','short')})
        for i,meta in enumerate(batch['metadata']):
            if meta['pair_id'].split(':')[-1] not in PAIR_SUFFIXES or meta['variant'] not in ('A','B','C','D'):continue
            temporal=temporal_scene(batch['seg'][i,0],meta,threshold)
            event={'sample_id':meta['sample_id'],'variant':meta['variant'],'temporal':temporal}
            if meta['variant'] in ('B','C'):
                weak=weak_outcomes(batch['seg'][i,0],meta,threshold)
                event['weak_frames']=len(weak);event['weak_hits']=sum(x['hit'] for x in weak)
            if meta['variant'] in ('B','C','D'):
                rows=query_evidence(batch,features,i,adjacent=True)
                for row in rows:
                    t,f=row['query_cell'],row['frequency_cell']
                    x=features['drift'][i,:,t,f];aligned=features['aligned'][i,:,t,f]
                    fused=features['fused_base'][i,:,t,f]+features['short'][i,:,t,f]
                    row.update(aligned_norm=float(aligned.norm()),fused_norm=float(fused.norm()),
                      drift_norm=float(x.norm()),output_norm=float(features['mixer']['output'][i,:,t,f].norm()))
                all_queries.extend(rows);event['query_rows']=len(rows)
            events.append(event)
        del features,capture,logits,batch
    assert len(events)==16 and all(all(c[k] for k in ('qk_pre_drift','value_post_drift','lag_post_drift','mixer_output_to_l3_skip')) for c in checks)
    write_json_atomic(str(out/'evidence.json'),{'checks':checks,'events':events,'queries':all_queries,
      'seconds':time.monotonic()-start,'full_model_forwards':len(BATCHES),
      'interpretation':'validation event observations; overlapping supports are ambiguous, not identified source contributions; '
        'input bracket values are original pre-adapter spectra, not the normalized raw model channel'})
    write_json_atomic(str(out/'complete.json'),{'state':'complete','events':len(events),'queries':len(all_queries)})


if __name__=='__main__':
    torch.set_num_threads(2);main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
