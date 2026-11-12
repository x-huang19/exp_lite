#!/usr/bin/env python
"""Continue the sole paired experiment on the selected A40, in new outputs."""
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
from scripts.motion_supervision_experiment import evaluate
from scripts.trajectory_feasibility_audit import digest
from scripts.trajectory_paired_resume import install_vectorized_ota
from src.experiments.run_artifacts import write_json_atomic


def prepare(root):
    old=root.parent;prior=old/'recovery_epoch10_20261105'
    ckpt=old/'control/lightning_logs/version_0/checkpoints/last.ckpt'
    protocol=json.loads((prior/'prepared.json').read_text());assert digest(ckpt)==protocol['checkpoint_sha256']
    probe=ROOT/'runs/motion_correspondence_20261104/a40_compat_preflight_20261111/restore_smoke_shorttmp/complete.json'
    assert json.loads(probe.read_text())['state']=='passed'
    frozen=json.loads((prior/'source_manifest.json').read_text())
    assert all(digest(ROOT/name)==sha for name,sha in frozen.items()),'prior source changed'
    root.mkdir(exist_ok=False);reference=root/'reference_order/data_order';reference.mkdir(parents=True)
    for epoch in range(10):
        f=prior/'reference_order/data_order'/f'epoch{epoch:02d}.json';row=json.loads(f.read_text())
        assert row['epoch']==epoch and row['samples']==5400;shutil.copy2(f,reference/f.name)
    for arm in ('control','supervised'):
        run=root/arm;run.mkdir();(run/'tmp').mkdir();(run/'mpl').mkdir()
        cfg=OmegaConf.load(prior/arm/'resolved_config.yaml')
        cfg.trainer.default_root_dir=str(run);cfg.experiment_name='motion_a40_'+arm
        cfg.callback.readout_audit.run_dir=str(run)
        if arm=='control':cfg.callback.readout_audit.order_reference=str(root/'reference_order')
        else:cfg.callback.readout_audit.reference_run=str(root/'reference_order')
        OmegaConf.save(cfg,run/'resolved_config.yaml')
        p=json.loads((prior/arm/'protocol.json').read_text());p['config_sha256']=digest(run/'resolved_config.yaml')
        p['reference_order']=str(root/'reference_order');p['DO_NOT_RELAUNCH']=True
        p['hardware']='A40 podID1, GPU0; first 10 control epochs A100';write_json_atomic(str(run/'protocol.json'),p)
    src=root/'source';src.mkdir()
    for name in ('src','scripts','config'):shutil.copytree(ROOT/name,src/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'train.py',src/'train.py')
    write_json_atomic(str(root/'source_manifest.json'),{str(p.relative_to(src)):digest(p) for p in src.rglob('*') if p.is_file()})
    overlay=ROOT/'runs/motion_correspondence_20261104/a40_compat_preflight_20261111/overlay'
    write_json_atomic(str(root/'overlay_manifest.json'),{str(p.relative_to(overlay)):digest(p) for p in overlay.rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith('.pyc')})
    write_json_atomic(str(root/'prepared.json'),{'state':'prepared','checkpoint_sha256':digest(ckpt),
       'next_epoch':10,'step':13500,'target_epoch':26,'target_step':36450,'gpu_uuid':'GPU-b7a480e8-6033-7cdf-a551-9119ad539575',
       'runtime':'podID1 Python3.10 Torch2.0.1 CUDA11.7 Lightning2.0.9 isolated overlay',
       'caveat':'same GPFS cluster; node09 experienced recent remounts; user requested A40 node06',
       'DO_NOT_RELAUNCH':True})


def run_one(run):
    from src.train import train
    cfg=OmegaConf.load(run/'resolved_config.yaml');p=json.loads((run/'protocol.json').read_text())
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and digest(run/'resolved_config.yaml')==p['config_sha256']
    assert digest(Path(p['initial_state']))==p['initial_sha256']
    if p['arm']=='control':assert digest(Path(p['recovery_parent_checkpoint']))==p['recovery_parent_sha256']
    files=json.loads((run.parent/'source_manifest.json').read_text())
    assert all(digest(ROOT/name)==sha for name,sha in files.items()),'frozen source mismatch'
    overlay=Path(os.environ['PYTHONPATH']);expected=json.loads((run.parent/'overlay_manifest.json').read_text())
    assert all(digest(overlay/name)==sha for name,sha in expected.items()),'overlay changed'
    status={'state':'starting','pid':os.getpid(),'pgid':os.getpgrp(),'start_unix':time.time(),'DO_NOT_RELAUNCH':True}
    with (run/'status.json').open('x') as f:json.dump(status,f,indent=2)
    try:
        install_vectorized_ota();train(cfg)
        ck=torch.load(run/'lightning_logs/version_0/checkpoints/last.ckpt',map_location='cpu')
        assert (ck['epoch'],ck['global_step'])==(26,36450);del ck
        if p['arm']=='control':
            assert (run/'resume_verified.json').is_file()
            assert len(list((run.parent/'reference_order/data_order').glob('epoch*.json')))==27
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
            mem=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
            assert int(mem.strip())==0,f'A40 occupied ({mem.strip()} MiB)'
            run=root/arm;status.update(state='running',arm=arm);write_json_atomic(str(root/'controller_status.json'),status)
            with (run/'training.log').open('x') as log:
                child=subprocess.Popen([sys.executable,str(ROOT/'scripts/motion_a40_pair.py'),'run',str(run)],cwd=str(ROOT),
                                       stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
                status['child_pid']=child.pid;write_json_atomic(str(root/'controller_status.json'),status)
                code=child.wait()
            assert code==0 and json.loads((run/'status.json').read_text())['state']=='evaluation_complete'
        status['state']='pair_evaluation_complete'
    except BaseException as exc:
        status.update(state='failed',error=repr(exc));raise
    finally:
        status['elapsed_seconds']=time.time()-status['start_unix'];write_json_atomic(str(root/'controller_status.json'),status)


if __name__=='__main__':
    torch.set_num_threads(2);mode,path=sys.argv[1:];path=Path(path).resolve()
    {'prepare':prepare,'run':run_one,'controller':controller}[mode](path)
