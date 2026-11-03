#!/usr/bin/env python
"""Scoped 27->33 epoch continuation and isolated throughput measurement."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from src.callbacks.readout_run_audit import ReadoutRunAudit, state_digest, training_state_digest
from src.experiments.run_artifacts import write_json_atomic
from scripts.trajectory_feasibility_audit import digest

DATA_ROOT=Path(os.environ.get('EXP_LITE_RUNTIME_ROOT',str(ROOT))).resolve()
BASE=DATA_ROOT/'runs/trajectory_feasibility_20261023'
ORIGINAL={'fixed':BASE/'raw_minmax_20261027','shared':BASE/'shared_score_20261030'}
OLD_PREFIX='/data/gpfs/huangxian/cds/exp_lite'


def install_vectorized_ota():
    """Vectorize the existing 3-bin OTA calculation; no change to its formula."""
    import src.model.FLDNet as fld
    def ota(p):
        pt=p.permute(0,2,1)
        padded=torch.cat((pt[:,:,:1],pt,pt[:,:,-1:]),dim=2)
        windows=padded.unfold(2,3,1)
        values=torch.sort(windows,dim=-1).values
        keep=values < (1.2*values.float().mean(dim=-1,keepdim=True))
        denominator=keep.sum(dim=-1,dtype=p.dtype)
        numerator=(values*keep).sum(dim=-1)
        result=torch.where(denominator.abs()>1e-9,numerator/denominator.clamp_min(1),torch.zeros_like(numerator))
        return result.permute(0,2,1)
    fld.OTA_smooth=ota


def remap(value):
    if isinstance(value,str) and (value==OLD_PREFIX or value.startswith(OLD_PREFIX+'/')):
        return str(DATA_ROOT)+value[len(OLD_PREFIX):]
    if isinstance(value,dict):return {k:remap(v) for k,v in value.items()}
    if isinstance(value,list):return [remap(v) for v in value]
    return value


def normalize_completed_epoch_progress(checkpoint):
    """Repair Lightning's pre-epoch-end bookkeeping in memory only.

    Last checkpoints are written after all batches/validation/scheduler but
    before epoch_progress.completed increments. Refuse mid-epoch checkpoints.
    Model/optimizer/scheduler/scaler/RNG and all total step counts stay intact.
    """
    completed_epoch=int(checkpoint['epoch']); expected=completed_epoch+1
    assert completed_epoch>=26 and checkpoint['global_step']==expected*1350
    fit=checkpoint['loops']['fit_loop'];epoch=fit['epoch_progress'];batch=fit['epoch_loop.batch_progress']
    for which in ('current','total'):
        e=epoch[which];assert e['processed']==e['ready']==e['started']==expected and e['completed']==completed_epoch
    assert batch['is_last_batch'] and all(batch['current'][k]==1350 for k in ('ready','started','processed','completed'))
    assert fit['epoch_loop.scheduler_progress']['total']['completed']==expected
    for which in ('current','total'):epoch[which]['completed']=epoch[which]['processed']
    def clear_current(progress):
        for key in progress['current']:progress['current'][key]=0
        if 'is_last_batch' in progress:progress['is_last_batch']=False
    clear_current(batch)
    clear_current(fit['epoch_loop.scheduler_progress'])
    clear_current(fit['epoch_loop.val_loop.batch_progress'])
    optim=fit['epoch_loop.automatic_optimization.optim_progress']['optimizer']
    for v in optim.values():clear_current(v)
    clear_current(fit['epoch_loop.manual_optimization.optim_step_progress'])


class ContinuationAudit(ReadoutRunAudit):
    """Resume own checkpoint and compare new epoch order against fixed arm."""
    def __init__(self,reference_run=None, benchmark=False, **kwargs):
        super().__init__(**kwargs);self.reference_run=Path(reference_run) if reference_run else None
        self.benchmark=bool(benchmark)

    def on_load_checkpoint(self,trainer,pl_module,checkpoint):
        normalize_completed_epoch_progress(checkpoint)

    def on_train_epoch_start(self,trainer,pl_module):
        super().on_train_epoch_start(trainer,pl_module)
        self.epoch_started=time.perf_counter()

    def on_validation_epoch_start(self,trainer,pl_module):
        self.validation_started=time.perf_counter()

    def on_validation_epoch_end(self,trainer,pl_module):
        if not trainer.sanity_checking:
            directory=self.run_dir/'timing';directory.mkdir(exist_ok=True)
            write_json_atomic(str(directory/f'validation_epoch{trainer.current_epoch:02d}.json'),
                              {'seconds':time.perf_counter()-self.validation_started})

    def on_train_epoch_end(self,trainer,pl_module):
        super().on_train_epoch_end(trainer,pl_module)
        if self.benchmark:return
        name=f'epoch{trainer.current_epoch:02d}.json'
        current=json.loads((self.run_dir/'data_order'/name).read_text())
        assert current['samples']==5400
        directory=self.run_dir/'timing';directory.mkdir(exist_ok=True)
        write_json_atomic(str(directory/name),{'samples':self.samples,'epoch_seconds_including_validation':time.perf_counter()-self.epoch_started,
                          'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
        if self.reference_run:
            reference=json.loads((self.reference_run/'data_order'/name).read_text())
            assert current==reference, f'new epoch data order mismatch: {name}'


class ThroughputAudit(ContinuationAudit):
    """Sync only in an isolated timing run; never applied to formal training."""
    def __init__(self,**kwargs):
        super().__init__(**kwargs);self.timings=[];self.last_end=None;self.order=hashlib.sha256();self.batch_hashes=[]

    def on_train_batch_start(self,trainer,pl_module,batch,batch_idx):
        torch.cuda.synchronize();now=time.perf_counter()
        self.data_and_transfer=0. if self.last_end is None else now-self.last_end
        if batch_idx<8:
            self.batch_hashes.append(state_digest({'input':batch.network_input,'label':batch.ground_truth,'valid':batch.valid_mask}))
        self.order.update(json.dumps(batch.keys).encode()+b'\n')
        self.start=time.perf_counter();self.gpu_start=torch.cuda.Event(enable_timing=True);self.gpu_end=torch.cuda.Event(enable_timing=True);self.gpu_start.record()
        super().on_train_batch_start(trainer,pl_module,batch,batch_idx)

    def on_train_batch_end(self,trainer,pl_module,outputs,batch,batch_idx):
        super().on_train_batch_end(trainer,pl_module,outputs,batch,batch_idx)
        self.gpu_end.record();torch.cuda.synchronize();end=time.perf_counter()
        self.timings.append({'batch':batch_idx,'wall_compute_s':end-self.start,
                             'data_and_transfer_s':self.data_and_transfer,
                             'gpu_ms':self.gpu_start.elapsed_time(self.gpu_end)})
        self.last_end=time.perf_counter()

    def on_train_end(self,trainer,pl_module):
        rows=self.timings[20:120];assert len(rows)==100
        full=np.array([v['wall_compute_s']+v['data_and_transfer_s'] for v in rows])
        report={'warmup_steps':20,'measured_steps':len(rows),'samples_per_second':400/float(full.sum()),
                'step_median_s':float(np.median(full)),'step_p95_s':float(np.quantile(full,.95)),
                'data_and_transfer_mean_s':float(np.mean([v['data_and_transfer_s'] for v in rows])),
                'wall_compute_mean_s':float(np.mean([v['wall_compute_s'] for v in rows])),
                'gpu_event_mean_ms':float(np.mean([v['gpu_ms'] for v in rows])),
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'order_sha256':self.order.hexdigest(),
                'first_8_batch_hashes':self.batch_hashes,'timings':rows,'note':'data+H2D combined; GPU events include enqueued kernels, wall compute also includes logging/sync'}
        write_json_atomic(str(self.run_dir/'throughput.json'),report)


class ProfileAudit(ContinuationAudit):
    """Five post-warmup steps, bounded profiler summaries only."""
    def on_train_batch_start(self,trainer,pl_module,batch,batch_idx):
        if batch_idx==35:
            self.prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
            self.prof.__enter__()
        super().on_train_batch_start(trainer,pl_module,batch,batch_idx)

    def on_train_batch_end(self,trainer,pl_module,outputs,batch,batch_idx):
        super().on_train_batch_end(trainer,pl_module,outputs,batch,batch_idx)
        if batch_idx==39:
            self.prof.__exit__(None,None,None)
            rows=[{'name':x.key,'count':x.count,'cpu_self_us':x.self_cpu_time_total,
                   'cuda_self_us':x.self_cuda_time_total} for x in self.prof.key_averages()]
            write_json_atomic(str(self.run_dir/'profile_summary.json'),{'profiled_batch_indices':[35,36,37,38,39],
              'note':'profiler overhead applies; operator CUDA times are aggregate, not end-to-end wall time','operators':rows})


class EquivalenceAudit(ContinuationAudit):
    def on_train_batch_start(self,trainer,pl_module,batch,batch_idx):
        self.inputs=state_digest({'input':batch.network_input,'label':batch.ground_truth,'valid':batch.valid_mask})
        super().on_train_batch_start(trainer,pl_module,batch,batch_idx)

    def on_before_optimizer_step(self,trainer,pl_module,optimizer):
        super().on_before_optimizer_step(trainer,pl_module,optimizer)
        gradients={n:p.grad.detach().cpu() for n,p in pl_module.named_parameters() if p.grad is not None}
        self.grads=state_digest(gradients)
        torch.save(gradients,self.run_dir/'gradients.pt')

    def on_train_batch_end(self,trainer,pl_module,outputs,batch,batch_idx):
        super().on_train_batch_end(trainer,pl_module,outputs,batch,batch_idx)
        torch.save({n:p.detach().cpu() for n,p in pl_module.model.named_parameters()},self.run_dir/'updated_model.pt')
        write_json_atomic(str(self.run_dir/'equivalence.json'),{'inputs':self.inputs,'gradients':self.grads,
          'loss':float(outputs['loss'].detach().cpu()),'updated_model':state_digest(pl_module.model.state_dict())})


def prepare(pair):
    ckpts={name:root/'lightning_logs/version_0/checkpoints/last.ckpt' for name,root in ORIGINAL.items()}
    checkpoints={name:torch.load(path,map_location='cpu') for name,path in ckpts.items()}
    for name,c in checkpoints.items():
        assert (c['epoch'],c['global_step'])==(26,36450)
        assert len(c['optimizer_states'])==len(c['lr_schedulers'])==1
        assert 'MixedPrecisionPlugin' in c and set(c['readout_rng_state'])=={'python','numpy','torch','cuda'}
        assert c['lr_schedulers'][0]['_last_lr']==[3e-5]
    a,b=(checkpoints[k]['readout_rng_state'] for k in ('fixed','shared'))
    assert a['python']==b['python'] and a['numpy'][0]==b['numpy'][0] and np.array_equal(a['numpy'][1],b['numpy'][1]) and a['numpy'][2:]==b['numpy'][2:]
    assert torch.equal(a['torch'],b['torch']) and len(a['cuda'])==len(b['cuda'])==1 and torch.equal(a['cuda'][0],b['cuda'][0])
    pair.mkdir(exist_ok=False)
    for arm in ('fixed','shared'):
        run=pair/arm;run.mkdir();(run/'tmp').mkdir();(run/'mpl').mkdir()
        cfg=OmegaConf.create(remap(OmegaConf.to_container(OmegaConf.load(ORIGINAL[arm]/'resolved_config.yaml'),resolve=True)))
        assert cfg.model.pglg.input.raw_minmax and cfg.trainer.max_epochs==27 and cfg.data.dataloader.batch_size==4
        assert cfg.data.dataloader.num_workers==12 and not cfg.trainer.detect_anomaly
        offsets=list(cfg.model.pglg.trajectory_correlation.frequency_offsets)
        assert offsets==([0] if arm=='fixed' else list(range(-3,4)))
        if arm=='shared':assert cfg.model.pglg.trajectory_correlation.candidate_score=='shared_correlation'
        cfg.trainer.max_epochs=33;cfg.trainer.default_root_dir=str(run)
        cfg.checkpoint=None;cfg.resume=False;cfg.resume_checkpoint=str(ckpts[arm]);cfg.experiment_name='resume6_'+arm
        cfg.callback.readout_audit._target_='scripts.trajectory_paired_resume.ContinuationAudit'
        cfg.callback.readout_audit.run_dir=str(run);cfg.callback.readout_audit.resume_checkpoint=str(ckpts[arm])
        cfg.callback.readout_audit.reference_run=str(pair/'fixed') if arm=='shared' else None
        cfg.callback.readout_audit.benchmark=False
        OmegaConf.save(cfg,run/'resolved_config.yaml')
        prior=json.loads((ORIGINAL[arm]/'protocol.json').read_text())
        write_json_atomic(str(run/'protocol.json'),{'arm':arm,'parent_checkpoint':str(ckpts[arm]),
          'parent_sha256':digest(ckpts[arm]),'parent_epoch':26,'parent_step':36450,'target_epoch':32,'target_step':44550,
          'baseline_evaluation':str(ORIGINAL[arm]/'evaluation'),'legacy_reference_evaluation':remap(prior.get('legacy_reference_evaluation',prior['baseline_evaluation'])),
          'data_splits':remap(prior['data_splits']),'threshold_rule':prior['threshold_rule'],
          'figures':'first maximal weak-recall gain, maximal decrease, first unchanged; manifest order',
          'config_sha256':digest(run/'resolved_config.yaml'),'DO_NOT_RELAUNCH':True})
    src=pair/'source';src.mkdir()
    for name in ('src','scripts','config'):shutil.copytree(ROOT/name,src/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'train.py',src/'train.py')
    write_json_atomic(str(pair/'source_manifest.json'),{str(p.relative_to(src)):digest(p) for p in src.rglob('*') if p.is_file()})
    print('prepared distinct checkpoint resumes; all RNG states match',flush=True)


def train(run):
    from src.train import train
    cfg=OmegaConf.load(run/'resolved_config.yaml'); p=json.loads((run/'protocol.json').read_text())
    assert digest(Path(p['parent_checkpoint']))==p['parent_sha256'] and digest(run/'resolved_config.yaml')==p['config_sha256']
    manifest=json.loads((run.parent/'source_manifest.json').read_text())
    assert all(digest(ROOT/name)==sha for name,sha in manifest.items()), 'frozen source mismatch'
    install_vectorized_ota()
    status={'state':'starting','pid':os.getpid(),'pgid':os.getpgrp(),'start_unix':time.time(),'DO_NOT_RELAUNCH':True}
    with (run/'status.json').open('x') as f:json.dump(status,f,indent=2)
    try:
        train(cfg)
        ck=torch.load(run/'lightning_logs/version_0/checkpoints/last.ckpt',map_location='cpu')
        assert (ck['epoch'],ck['global_step'])==(p['target_epoch'],p['target_step'])
        status.update(state='training_complete',training_seconds=time.time()-status['start_unix'])
        write_json_atomic(str(run/'status.json'),status)
        evaluate(run,cfg,p)
        status.update(state='evaluation_complete')
    except BaseException as exc:
        status.update(state='failed',error=repr(exc));raise
    finally:
        status['elapsed_seconds']=time.time()-status['start_unix'];write_json_atomic(str(run/'status.json'),status)


def evaluate(run,cfg,protocol):
    from scripts.v4_mainline_evaluate import calibrate,evaluate_split,evaluation_dataset
    from scripts.trajlg_evaluate_checkpoint import load_model
    checkpoint=run/'lightning_logs/version_0/checkpoints/last.ckpt'
    ck=torch.load(checkpoint,map_location='cpu');assert (ck['epoch'],ck['global_step'])==(32,44550);del ck
    out=run/'evaluation';out.mkdir(exist_ok=False);model=load_model(cfg,str(checkpoint),'cuda:0')
    threshold,calibration=calibrate(model,evaluation_dataset(cfg,'validation'),'cuda:0',out/'cache/validation')
    write_json_atomic(str(out/'threshold.json'),{'threshold':threshold,**calibration})
    for split,name in [('validation','validation.json'),('test','metrics.json')]:
        x=evaluate_split(model,evaluation_dataset(cfg,split),threshold,prediction_cache=out/'cache'/split);x['threshold']=threshold
        write_json_atomic(str(out/name),x)
    legacy_base=Path(protocol['legacy_reference_evaluation']); launch=json.loads((legacy_base/'legacy_launch.json').read_text())
    command=launch.get('command',launch.get('argv'));old=Path(remap(command[command.index('--legacy-config')+1]))
    # Unused historical Hydra runtime interpolations (e.g. ${now:...}) need
    # not be resolved merely to construct the frozen legacy dataset.
    legacy=OmegaConf.create(remap(OmegaConf.to_container(OmegaConf.load(old),resolve=False)))
    x=evaluate_split(model,evaluation_dataset(legacy,'test'),threshold,prediction_cache=out/'cache/legacy_test')
    x.update(threshold=threshold,legacy_data_config_sha256=digest(old));write_json_atomic(str(out/'legacy_metrics.json'),x)
    write_json_atomic(str(out/'complete.json'),{'state':'evaluation_complete','checkpoint':str(checkpoint),'checkpoint_epoch':32,'checkpoint_step':44550})


def recover_legacy_evaluation(run):
    """Resume only an evaluator stopped by the unused Hydra now interpolation."""
    from scripts.v4_mainline_evaluate import evaluate_split,evaluation_dataset
    from scripts.trajlg_evaluate_checkpoint import load_model
    status=json.loads((run/'status.json').read_text())
    assert status['state']=='failed' and 'UnsupportedInterpolationType' in status['error']
    out=run/'evaluation'; assert all((out/p).is_file() for p in ('threshold.json','validation.json','metrics.json'))
    assert not (out/'legacy_metrics.json').exists() and not (out/'complete.json').exists()
    cfg=OmegaConf.load(run/'resolved_config.yaml');protocol=json.loads((run/'protocol.json').read_text())
    manifest=json.loads((run.parent/'source_manifest.json').read_text())
    assert all(digest(ROOT/name)==sha for name,sha in manifest.items() if name.startswith('src/'))
    checkpoint=run/'lightning_logs/version_0/checkpoints/last.ckpt'
    ck=torch.load(checkpoint,map_location='cpu');assert (ck['epoch'],ck['global_step'])==(32,44550);del ck
    launch=json.loads((Path(protocol['legacy_reference_evaluation'])/'legacy_launch.json').read_text())
    command=launch.get('command',launch.get('argv'));old=Path(remap(command[command.index('--legacy-config')+1]))
    legacy=OmegaConf.create(remap(OmegaConf.to_container(OmegaConf.load(old),resolve=False)))
    threshold=json.loads((out/'threshold.json').read_text())['threshold']
    install_vectorized_ota();model=load_model(cfg,str(checkpoint),'cuda:0')
    result=evaluate_split(model,evaluation_dataset(legacy,'test'),threshold,prediction_cache=out/'cache/legacy_test')
    result.update(threshold=threshold,legacy_data_config_sha256=digest(old))
    write_json_atomic(str(out/'legacy_metrics.json'),result)
    write_json_atomic(str(out/'complete.json'),{'state':'evaluation_complete','checkpoint':str(checkpoint),
      'checkpoint_epoch':32,'checkpoint_step':44550,'recovered_from':status['error']})
    status.update(state='evaluation_complete_recovered',recovery_pid=os.getpid(),recovery_unix=time.time())
    write_json_atomic(str(run/'status.json'),status)


def benchmark(run,workers):
    from src.build import build_task,build_dataset,build_trainer
    cfg=OmegaConf.load(run/'resolved_config.yaml');ckpt=cfg.resume_checkpoint
    out=run.parent/'benchmark'/f'{run.name}_workers{workers}';out.mkdir(parents=True,exist_ok=False)
    (out/'tmp').mkdir();(out/'mpl').mkdir()
    cfg.trainer.default_root_dir=str(out);cfg.trainer.max_steps=36570;cfg.trainer.limit_val_batches=0.0
    cfg.data.dataloader.num_workers=workers;cfg.save_best_manifest=False
    cfg.callback.readout_audit._target_='scripts.trajectory_paired_resume.ThroughputAudit'
    cfg.callback.readout_audit.run_dir=str(out);cfg.callback.readout_audit.reference_run=None;cfg.callback.readout_audit.benchmark=True
    seed_everything(cfg.seed,workers=True);dataset=build_dataset(cfg);task=build_task(cfg);trainer=build_trainer(cfg)
    trainer.fit(task,datamodule=dataset,ckpt_path=ckpt)


def benchmark_optimized(run,workers):
    install_vectorized_ota()
    benchmark(run,workers)


def equivalence(run,optimized):
    from src.build import build_task,build_dataset,build_trainer
    if optimized:install_vectorized_ota()
    cfg=OmegaConf.load(run/'resolved_config.yaml');ckpt=cfg.resume_checkpoint
    out=run.parent/'equivalence_detail'/('optimized' if optimized else 'original');out.mkdir(parents=True,exist_ok=False)
    cfg.trainer.default_root_dir=str(out);cfg.trainer.max_steps=36451;cfg.trainer.limit_val_batches=0.
    cfg.save_best_manifest=False;cfg.callback.readout_audit._target_='scripts.trajectory_paired_resume.EquivalenceAudit'
    cfg.callback.readout_audit.run_dir=str(out);cfg.callback.readout_audit.reference_run=None;cfg.callback.readout_audit.benchmark=True
    seed_everything(cfg.seed,workers=True);dataset=build_dataset(cfg);task=build_task(cfg);trainer=build_trainer(cfg)
    trainer.fit(task,datamodule=dataset,ckpt_path=ckpt)


def profile(run):
    from src.build import build_task,build_dataset,build_trainer
    cfg=OmegaConf.load(run/'resolved_config.yaml');ckpt=cfg.resume_checkpoint
    out=run.parent/'benchmark'/f'{run.name}_profile';out.mkdir(parents=True,exist_ok=False)
    cfg.trainer.default_root_dir=str(out);cfg.trainer.max_steps=36491;cfg.trainer.limit_val_batches=0.
    cfg.save_best_manifest=False;cfg.callback.readout_audit._target_='scripts.trajectory_paired_resume.ProfileAudit'
    cfg.callback.readout_audit.run_dir=str(out);cfg.callback.readout_audit.reference_run=None;cfg.callback.readout_audit.benchmark=True
    seed_everything(cfg.seed,workers=True);dataset=build_dataset(cfg);task=build_task(cfg);trainer=build_trainer(cfg)
    trainer.fit(task,datamodule=dataset,ckpt_path=ckpt)


if __name__=='__main__':
    torch.set_num_threads(2);mode,path,*extra=sys.argv[1:];path=Path(path).resolve()
    if mode=='prepare':prepare(path)
    elif mode=='train':train(path)
    elif mode=='benchmark':benchmark(path,int(extra[0]))
    elif mode=='benchmark_optimized':benchmark_optimized(path,int(extra[0]))
    elif mode=='equivalence':equivalence(path,extra[0]=='optimized')
    elif mode=='recover_legacy_evaluation':recover_legacy_evaluation(path)
    elif mode=='profile':profile(path)
    else:raise ValueError(mode)
