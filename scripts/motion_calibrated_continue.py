#!/usr/bin/env python
"""Continue the three interrupted calibrated-SNR runs from full checkpoints."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from omegaconf import OmegaConf
from src.callbacks.readout_run_audit import ReadoutRunAudit
from scripts.motion_calibrated_train import ArchiveCheckpoints, sha, write
from scripts.trajectory_paired_resume import install_vectorized_ota

STUDY = ROOT/'runs/motion_correspondence_20261104'
ARMS = {
    'C': {'gpu':1, 'old':'weak1hz_retrain_a40_20261117', 'epoch':17,
          'sha':'5157ef59b2f5becf7f0179cd20bbdeb3f0bbbe0ad457f02c3e00b3579df7d225'},
    'B': {'gpu':2, 'old':'weak1hz_matched_a100_20261117/B', 'epoch':47,
          'sha':'04e179d5298b869af602ce002651c6b0cfaf0a1382df2d7c27220a31b402970a'},
    'supervised': {'gpu':3, 'old':'weak1hz_matched_a100_20261117/supervised', 'epoch':44,
                   'sha':'82a9ee5dc8f84796c623760230c4d8206db7e0945951e17a209692b54fc088a8'},
}


class RecoveryAudit(ReadoutRunAudit):
    def __init__(self, reference_order, **kwargs):
        super().__init__(**kwargs)
        self.reference_order = Path(reference_order)

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        name = f'epoch{trainer.current_epoch:02d}.json'
        actual = json.loads((self.run_dir/'data_order'/name).read_text())
        assert actual['samples'] == 5400
        previous = self.reference_order/name
        if previous.exists():
            assert actual == json.loads(previous.read_text()), f'resumed order differs: {name}'


class RecoveryArchive(ArchiveCheckpoints):
    def __init__(self, destination, first_epoch):
        super().__init__(destination)
        self.first_epoch = int(first_epoch)

    def on_train_epoch_start(self, trainer, pl_module):
        # The initial resumed epoch already has a verified durable predecessor.
        if trainer.current_epoch != self.first_epoch:
            super().on_train_epoch_start(trainer, pl_module)


def prepare(scratch, durable):
    assert os.geteuid() == 0
    prior = STUDY/'weak1hz_matched_a100_20261117/source_manifest.json'
    old = json.loads(prior.read_text())
    assert all((ROOT/name).is_file() and sha(ROOT/name)==digest for name,digest in old.items())
    assert json.loads((STUDY/'cleanup_old_snr_20261117/complete.json').read_text())['state']=='complete'
    for arm, p in ARMS.items():
        old_dir = STUDY/p['old']; status = json.loads((old_dir/'status.json').read_text())
        assert status['state']=='failed' and status['error']=="OSError(122, 'Disk quota exceeded')"
        ckpt = old_dir/'checkpoints'/f"epoch{p['epoch']:02d}.ckpt"
        assert sha(ckpt)==p['sha']
        ck = torch.load(ckpt, map_location='cpu')
        assert (ck['epoch'],ck['global_step'])==(p['epoch'],(p['epoch']+1)*270)
        assert ck['optimizer_states'] and ck['lr_schedulers'] and ck.get('readout_rng_state') and 'MixedPrecisionPlugin' in ck
    scratch.mkdir(exist_ok=False); durable.mkdir(exist_ok=False)
    reference = scratch/'reference_order'
    shutil.copytree('/tmp/el_1hz_matched_a100_20261117/B/data_order',reference)
    assert len(list(reference.glob('epoch*.json')))==48
    snapshot = scratch/'source'; snapshot.mkdir()
    for name in ('src','scripts','config'):
        shutil.copytree(ROOT/name,snapshot/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'train.py',snapshot/'train.py')
    files={str(p.relative_to(snapshot)):sha(p) for p in sorted(snapshot.rglob('*')) if p.is_file()}
    write(durable/'source_manifest.json',files)
    for arm,p in ARMS.items():
        run=scratch/arm;out=durable/arm
        for path in (run,run/'tmp',run/'mpl',out,out/'checkpoints'):path.mkdir()
        old_dir=STUDY/p['old']; old_ckpt=old_dir/'checkpoints'/f"epoch{p['epoch']:02d}.ckpt"
        copied=run/'resume.ckpt';shutil.copy2(old_ckpt,copied);assert sha(copied)==p['sha']
        cfg=OmegaConf.load(old_dir/'resolved_config.yaml')
        assert cfg.trainer.max_epochs==54 and cfg.data.dataset.len_each_epoch==5400 and cfg.data.dataloader.batch_size==20
        cfg.checkpoint=None;cfg.load_optim=False;cfg.resume=False;cfg.resume_checkpoint=str(copied)
        cfg.new_data_root='/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/motion/data'
        cfg.trainer.default_root_dir=str(run);cfg.experiment_name='motion_1hz_resume_'+arm
        cfg.save_best_manifest=False  # preexisting external best paths are not the frozen last-epoch rule
        cfg.callback.readout_audit._target_='scripts.motion_calibrated_continue.RecoveryAudit'
        cfg.callback.readout_audit.run_dir=str(run);cfg.callback.readout_audit.resume_checkpoint=str(copied)
        cfg.callback.readout_audit.reference_order=str(reference)
        if 'reference_run' in cfg.callback.readout_audit:del cfg.callback.readout_audit.reference_run
        cfg.callback.archive._target_='scripts.motion_calibrated_continue.RecoveryArchive'
        cfg.callback.archive.destination=str(out/'checkpoints');cfg.callback.archive.first_epoch=p['epoch']+1
        OmegaConf.save(cfg,run/'resolved_config.yaml');shutil.copy2(run/'resolved_config.yaml',out/'resolved_config.yaml')
        write(out/'protocol.json',{'arm':arm,'gpu':p['gpu'],'DO_NOT_RELAUNCH':True,'state':'prepared',
              'parent_epoch':p['epoch'],'parent_step':(p['epoch']+1)*270,'parent_sha256':p['sha'],
              'initial_epoch':p['epoch']+1,'target_epoch':53,'target_step':14580,
              'config_sha256':sha(out/'resolved_config.yaml'),'source_manifest_sha256':sha(durable/'source_manifest.json'),
              'reference_order':'frozen old B data order; checked whenever corresponding epoch is available',
              'hardware':'A100; C previously trained on A40' if arm=='C' else 'A100',
              'identity':'container root','checkpoint_selection':'last epoch; validation threshold frozen later'})


def run(scratch,durable,arm):
    from src.train import train
    assert os.geteuid()==0 and arm in ARMS
    p=json.loads((durable/arm/'protocol.json').read_text());cfgpath=scratch/arm/'resolved_config.yaml'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(p['gpu'])
    assert sha(cfgpath)==sha(durable/arm/'resolved_config.yaml')==p['config_sha256']
    assert sha(scratch/arm/'resume.ckpt')==p['parent_sha256']
    assert sha(durable/'source_manifest.json')==p['source_manifest_sha256']
    assert all(sha(scratch/'source'/name)==v for name,v in json.loads((durable/'source_manifest.json').read_text()).items())
    status={'state':'starting','pid':os.getpid(),'pgid':os.getpgrp(),'gpu':p['gpu'],
            'start_unix':time.time(),'DO_NOT_RELAUNCH':True}
    with (durable/arm/'launch.json').open('x') as f:
        json.dump(status,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    try:
        install_vectorized_ota();train(OmegaConf.load(cfgpath))
        ck=torch.load(scratch/arm/'lightning_logs/version_0/checkpoints/last.ckpt',map_location='cpu')
        assert (ck['epoch'],ck['global_step'])==(53,14580)
        assert (durable/arm/'checkpoints/epoch53.ckpt').is_file()
        status['state']='training_complete_evaluation_pending'
    except BaseException as exc:
        status.update(state='failed',error=repr(exc));raise
    finally:
        status['elapsed_seconds']=time.time()-status['start_unix'];write(durable/arm/'status.json',status)


if __name__=='__main__':
    torch.set_num_threads(2)
    if sys.argv[1]=='prepare':prepare(Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve())
    else:run(Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve(),sys.argv[4])
