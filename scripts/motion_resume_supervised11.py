#!/usr/bin/env python
"""Resume the interrupted supervised arm and compare frozen evaluations once."""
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
from scripts.motion_resume_preflight import normalize
from scripts.motion_supervision_experiment import PairAudit, evaluate
from scripts.trajectory_feasibility_audit import digest
from scripts.trajectory_paired_resume import install_vectorized_ota
from src.experiments.run_artifacts import write_json_atomic


class SupervisedResumeAudit(PairAudit):
    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        assert (checkpoint['epoch'], checkpoint['global_step']) == (10, 14850)
        normalize(checkpoint)


def prepare(root):
    old = root.parent
    old_run = old / 'supervised'
    ckpt = old_run / 'lightning_logs/version_0/checkpoints/last.ckpt'
    assert (old / 'control/evaluation/complete.json').is_file()
    assert not (old_run / 'evaluation/complete.json').exists()
    ck = torch.load(ckpt, map_location='cpu')
    assert (ck['epoch'], ck['global_step']) == (10, 14850)
    assert len(ck['optimizer_states']) == len(ck['lr_schedulers']) == 1
    assert 'MixedPrecisionPlugin' in ck and set(ck['readout_rng_state']) == {'python', 'numpy', 'torch', 'cuda'}
    normalize(ck)
    del ck
    manifest = json.loads((old / 'source_manifest.json').read_text())
    assert all(digest(ROOT / name) == sha for name, sha in manifest.items())
    reference = old / 'reference_order/data_order'
    assert len(list(reference.glob('epoch*.json'))) == 27
    for epoch in range(11):
        name = f'epoch{epoch:02d}.json'
        assert json.loads((old_run / 'data_order' / name).read_text()) == json.loads((reference / name).read_text())
    root.mkdir(exist_ok=False)
    (root / 'control').symlink_to(old / 'control', target_is_directory=True)
    run = root / 'supervised'
    run.mkdir()
    for name in ('tmp', 'mpl', 'data_order'):
        (run / name).mkdir()
    for epoch in range(11):
        name = f'epoch{epoch:02d}.json'
        shutil.copy2(old_run / 'data_order' / name, run / 'data_order' / name)
    cfg = OmegaConf.load(old_run / 'resolved_config.yaml')
    cfg.trainer.default_root_dir = str(run)
    cfg.checkpoint = None
    cfg.resume = False
    cfg.resume_checkpoint = str(ckpt)
    cfg.callback.readout_audit._target_ = 'scripts.motion_resume_supervised11.SupervisedResumeAudit'
    cfg.callback.readout_audit.run_dir = str(run)
    cfg.callback.readout_audit.resume_checkpoint = str(ckpt)
    cfg.callback.readout_audit.reference_run = str(old / 'reference_order')
    OmegaConf.save(cfg, run / 'resolved_config.yaml')
    protocol = json.loads((old_run / 'protocol.json').read_text())
    protocol.update(config_sha256=digest(run / 'resolved_config.yaml'),
                    recovery_parent_checkpoint=str(ckpt), recovery_parent_sha256=digest(ckpt),
                    source_manifest=str(old / 'source_manifest.json'),
                    resume_script_sha256=digest(Path(__file__)))
    write_json_atomic(str(run / 'protocol.json'), protocol)
    write_json_atomic(str(root / 'prepared.json'), {'state': 'prepared', 'next_epoch': 11,
        'step': 14850, 'target_epoch': 26, 'target_step': 36450,
        'control_evaluation': str(old / 'control/evaluation'), 'DO_NOT_RELAUNCH': True})


def run(root):
    from src.train import train
    from scripts.motion_supervision_summary import main as summarize
    arm = root / 'supervised'
    cfg = OmegaConf.load(arm / 'resolved_config.yaml')
    p = json.loads((arm / 'protocol.json').read_text())
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '3'
    assert digest(arm / 'resolved_config.yaml') == p['config_sha256']
    assert digest(Path(p['recovery_parent_checkpoint'])) == p['recovery_parent_sha256']
    assert digest(Path(p['initial_state'])) == p['initial_sha256']
    assert digest(Path(__file__)) == p['resume_script_sha256']
    manifest = json.loads(Path(p['source_manifest']).read_text())
    assert all(digest(ROOT / name) == sha for name, sha in manifest.items())
    status = {'state': 'starting', 'pid': os.getpid(), 'pgid': os.getpgrp(),
              'start_unix': time.time(), 'DO_NOT_RELAUNCH': True}
    with (arm / 'status.json').open('x') as f:
        json.dump(status, f, indent=2)
    try:
        install_vectorized_ota()
        train(cfg)
        ck = torch.load(arm / 'lightning_logs/version_0/checkpoints/last.ckpt', map_location='cpu')
        assert (ck['epoch'], ck['global_step']) == (26, 36450)
        del ck
        assert len(list((arm / 'data_order').glob('epoch*.json'))) == 27
        status.update(state='training_complete', training_seconds=time.time()-status['start_unix'])
        write_json_atomic(str(arm / 'status.json'), status)
        evaluate(arm, cfg, p)
        status['state'] = 'evaluation_complete'
        write_json_atomic(str(arm / 'status.json'), status)
        summarize(root)
        status['state'] = 'pair_summary_complete'
    except BaseException as exc:
        status.update(state='failed', error=repr(exc))
        raise
    finally:
        status['elapsed_seconds'] = time.time() - status['start_unix']
        write_json_atomic(str(arm / 'status.json'), status)


if __name__ == '__main__':
    torch.set_num_threads(2)
    mode, path = sys.argv[1:]
    {'prepare': prepare, 'run': run}[mode](Path(path).resolve())
