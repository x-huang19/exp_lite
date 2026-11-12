#!/usr/bin/env python
"""Prepare a single continuation from the complete 10-epoch checkpoint."""
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from omegaconf import OmegaConf
from scripts.motion_resume_pair import RecoveryAudit,controller,run_one
from scripts.motion_resume_preflight import normalize
from scripts.trajectory_feasibility_audit import digest
from src.experiments.run_artifacts import write_json_atomic


class RecoveryEpoch10Audit(RecoveryAudit):
    def on_load_checkpoint(self,trainer,pl_module,checkpoint):
        assert (checkpoint['epoch'],checkpoint['global_step'])==(9,13500)
        normalize(checkpoint)


def prepare(root):
    old=root.parent;ckpt=old/'control/lightning_logs/version_0/checkpoints/last.ckpt'
    ck=torch.load(ckpt,map_location='cpu')
    assert (ck['epoch'],ck['global_step'])==(9,13500)
    assert len(ck['optimizer_states'])==len(ck['lr_schedulers'])==1
    assert 'MixedPrecisionPlugin' in ck and set(ck['readout_rng_state'])=={'python','numpy','torch','cuda'}
    normalize(ck);del ck
    assert not (old/'supervised/status.json').exists()
    manifest=json.loads((old/'source_manifest.json').read_text())
    assert all(digest(ROOT/name)==sha for name,sha in manifest.items()),'prior training source changed'
    root.mkdir(exist_ok=False);reference=root/'reference_order/data_order';reference.mkdir(parents=True)
    for epoch in range(10):
        src=old/'reference_order/data_order'/f'epoch{epoch:02d}.json';v=json.loads(src.read_text())
        assert v['epoch']==epoch and v['samples']==5400
        shutil.copy2(src,reference/src.name)
    checkpoint_hash=digest(ckpt)
    for arm in ('control','supervised'):
        run=root/arm;run.mkdir();(run/'tmp').mkdir();(run/'mpl').mkdir()
        cfg=OmegaConf.load(old/arm/'resolved_config.yaml')
        cfg.trainer.default_root_dir=str(run);cfg.experiment_name='motion_recovered_epoch10_'+arm
        if arm=='control':
            cfg.checkpoint=None;cfg.resume=False;cfg.resume_checkpoint=str(ckpt)
            cfg.callback.readout_audit._target_='scripts.motion_resume_epoch10.RecoveryEpoch10Audit'
            cfg.callback.readout_audit.run_dir=str(run);cfg.callback.readout_audit.resume_checkpoint=str(ckpt)
            cfg.callback.readout_audit.reference_run=None;cfg.callback.readout_audit.order_reference=str(root/'reference_order')
        else:
            cfg.callback.readout_audit.run_dir=str(run);cfg.callback.readout_audit.reference_run=str(root/'reference_order')
        OmegaConf.save(cfg,run/'resolved_config.yaml')
        protocol=json.loads((old/arm/'protocol.json').read_text());protocol['config_sha256']=digest(run/'resolved_config.yaml')
        protocol['recovery_parent_checkpoint']=str(ckpt) if arm=='control' else None
        protocol['recovery_parent_sha256']=checkpoint_hash if arm=='control' else None
        protocol['reference_order']=str(root/'reference_order');protocol['DO_NOT_RELAUNCH']=True
        write_json_atomic(str(run/'protocol.json'),protocol)
    source=root/'source';source.mkdir()
    for name in ('src','scripts','config'):
        shutil.copytree(ROOT/name,source/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'train.py',source/'train.py')
    write_json_atomic(str(root/'source_manifest.json'),{str(p.relative_to(source)):digest(p) for p in source.rglob('*') if p.is_file()})
    write_json_atomic(str(root/'prepared.json'),{'state':'prepared','next_epoch':10,'step':13500,
      'target_epoch':26,'target_step':36450,'checkpoint_sha256':checkpoint_hash,
      'paired_reference':'completed epochs 0..9 plus resumed 10..26','DO_NOT_RELAUNCH':True})


if __name__=='__main__':
    torch.set_num_threads(2);mode,path=sys.argv[1:];path=Path(path).resolve()
    {'prepare':prepare,'controller':controller,'run':run_one}[mode](path)
