#!/usr/bin/env python
"""Continue the interrupted paired experiment from its complete checkpoint."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from omegaconf import OmegaConf
from scripts.motion_resume_preflight import normalize
from scripts.motion_supervision_experiment import PairAudit,evaluate
from scripts.trajectory_feasibility_audit import digest
from scripts.trajectory_paired_resume import install_vectorized_ota
from src.experiments.run_artifacts import write_json_atomic


class RecoveryAudit(PairAudit):
    def __init__(self,order_reference,**kwargs):
        super().__init__(**kwargs);self.order_reference=Path(order_reference)

    def on_load_checkpoint(self,trainer,pl_module,checkpoint):
        assert (checkpoint['epoch'],checkpoint['global_step'])==(1,2700)
        normalize(checkpoint)

    def on_train_epoch_end(self,trainer,pl_module):
        super().on_train_epoch_end(trainer,pl_module)
        name=f'epoch{trainer.current_epoch:02d}.json'
        source=self.run_dir/'data_order'/name;target=self.order_reference/'data_order'/name
        assert not target.exists();shutil.copy2(source,target)


def prepare(root):
    old=root.parent;pre=json.loads((old/'recovery_preflight.json').read_text())
    original=old/'control';ckpt=original/'lightning_logs/version_0/checkpoints/last.ckpt'
    assert digest(ckpt)==pre['checkpoint_sha256']
    assert not (old/'supervised/status.json').exists()
    manifest=json.loads((old/'source_manifest.json').read_text())
    assert all(digest(ROOT/name)==sha for name,sha in manifest.items())
    root.mkdir(exist_ok=False);reference=root/'reference_order/data_order';reference.mkdir(parents=True)
    for epoch in (0,1):
        src=original/'data_order'/f'epoch{epoch:02d}.json';v=json.loads(src.read_text())
        assert v['epoch']==epoch and v['samples']==5400
        shutil.copy2(src,reference/src.name)
    for arm in ('control','supervised'):
        run=root/arm;run.mkdir();(run/'tmp').mkdir();(run/'mpl').mkdir()
        cfg=OmegaConf.load(old/arm/'resolved_config.yaml')
        cfg.trainer.default_root_dir=str(run);cfg.experiment_name='motion_recovered_'+arm
        if arm=='control':
            cfg.checkpoint=None;cfg.resume=False;cfg.resume_checkpoint=str(ckpt)
            cfg.callback.readout_audit._target_='scripts.motion_resume_pair.RecoveryAudit'
            cfg.callback.readout_audit.run_dir=str(run);cfg.callback.readout_audit.resume_checkpoint=str(ckpt)
            cfg.callback.readout_audit.reference_run=None;cfg.callback.readout_audit.order_reference=str(root/'reference_order')
        else:
            cfg.callback.readout_audit.run_dir=str(run);cfg.callback.readout_audit.reference_run=str(root/'reference_order')
        OmegaConf.save(cfg,run/'resolved_config.yaml')
        p=json.loads((old/arm/'protocol.json').read_text());p['config_sha256']=digest(run/'resolved_config.yaml')
        p['recovery_parent_checkpoint']=str(ckpt) if arm=='control' else None
        p['recovery_parent_sha256']=pre['checkpoint_sha256'] if arm=='control' else None
        p['reference_order']=str(root/'reference_order');p['DO_NOT_RELAUNCH']=True
        write_json_atomic(str(run/'protocol.json'),p)
    src=root/'source';src.mkdir()
    for name in ('src','scripts','config'):shutil.copytree(ROOT/name,src/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'train.py',src/'train.py')
    write_json_atomic(str(root/'source_manifest.json'),{str(p.relative_to(src)):digest(p) for p in src.rglob('*') if p.is_file()})
    write_json_atomic(str(root/'prepared.json'),{'state':'prepared','next_epoch':2,'step':2700,
      'target_epoch':26,'target_step':36450,'checkpoint_sha256':pre['checkpoint_sha256'],
      'paired_reference':'original completed epochs 0,1 plus recovered 2..26','DO_NOT_RELAUNCH':True})


def run_one(run):
    from src.train import train
    cfg=OmegaConf.load(run/'resolved_config.yaml');p=json.loads((run/'protocol.json').read_text())
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='3' and digest(run/'resolved_config.yaml')==p['config_sha256']
    assert digest(Path(p['initial_state']))==p['initial_sha256']
    if p['arm']=='control':assert digest(Path(p['recovery_parent_checkpoint']))==p['recovery_parent_sha256']
    manifest=json.loads((run.parent/'source_manifest.json').read_text())
    assert all(digest(ROOT/name)==sha for name,sha in manifest.items()),'frozen source mismatch'
    status={'state':'starting','pid':os.getpid(),'pgid':os.getpgrp(),'start_unix':time.time(),'DO_NOT_RELAUNCH':True}
    with (run/'status.json').open('x') as f:json.dump(status,f,indent=2)
    try:
        install_vectorized_ota();train(cfg)
        ck=torch.load(run/'lightning_logs/version_0/checkpoints/last.ckpt',map_location='cpu')
        assert (ck['epoch'],ck['global_step'])==(26,36450);del ck
        if p['arm']=='control':
            assert (run/'resume_verified.json').is_file()
            order=run.parent/'reference_order/data_order';assert len(list(order.glob('epoch*.json')))==27
        status.update(state='training_complete',training_seconds=time.time()-status['start_unix'])
        write_json_atomic(str(run/'status.json'),status)
        evaluate(run,cfg,p);status['state']='evaluation_complete'
    except BaseException as exc:
        status.update(state='failed',error=repr(exc));raise
    finally:
        status['elapsed_seconds']=time.time()-status['start_unix'];write_json_atomic(str(run/'status.json'),status)


def controller(root):
    status={'state':'starting','pid':os.getpid(),'pgid':os.getpgrp(),'start_unix':time.time(),'DO_NOT_RELAUNCH':True}
    with (root/'controller_status.json').open('x') as f:json.dump(status,f,indent=2)
    try:
        for arm in ('control','supervised'):
            mem=subprocess.check_output(['nvidia-smi','--id=3','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
            assert int(mem.strip())==0,f'GPU3 occupied ({mem.strip()} MiB)'
            run=root/arm;status.update(state='running',arm=arm);write_json_atomic(str(root/'controller_status.json'),status)
            with (run/'training.log').open('x') as log:
                child=subprocess.Popen([sys.executable,str(ROOT/'scripts/motion_resume_pair.py'),'run',str(run)],
                     cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
                status['child_pid']=child.pid;write_json_atomic(str(root/'controller_status.json'),status)
                code=child.wait()
            assert code==0 and json.loads((run/'status.json').read_text())['state']=='evaluation_complete'
        status['state']='pair_evaluation_complete'
    except BaseException as e:
        status.update(state='failed',error=repr(e));raise
    finally:
        status['elapsed_seconds']=time.time()-status['start_unix'];write_json_atomic(str(root/'controller_status.json'),status)


if __name__=='__main__':
    torch.set_num_threads(2);mode,path=sys.argv[1:];path=Path(path).resolve()
    {'prepare':prepare,'run':run_one,'controller':controller}[mode](path)
