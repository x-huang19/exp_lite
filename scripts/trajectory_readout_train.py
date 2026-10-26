#!/usr/bin/env python
"""Prepare two frozen matched initializations, or run ONE existing training job."""
import argparse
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
from pytorch_lightning import seed_everything

from scripts.trajectory_feasibility_audit import digest
from src.callbacks.readout_run_audit import state_digest
from src.experiments.run_artifacts import build_provenance, write_json_atomic
from src.model.BiEGTrajLGNet import BiEGTrajLGNet


def copy_shared_initialization(along, fixed):
    reference, destination = along.state_dict(), fixed.state_dict()
    different = {k for k,v in destination.items() if k not in reference or v.shape != reference[k].shape}
    assert different == {'trajectory_correlation.structure_encoder.0.weight'}, different
    absent = set(reference)-set(destination)
    assert absent == {'trajectory_correlation.offset_logits_head.weight','trajectory_correlation.offset_logits_head.bias'}, absent
    shared = sorted(set(destination)-different)
    for key in shared:
        destination[key] = reference[key].clone()
    fixed.load_state_dict(destination, strict=True)
    assert all(torch.equal(fixed.state_dict()[k],reference[k]) for k in shared)
    return {'shared_tensors':len(shared),'shared_sha256':state_digest({k:reference[k] for k in shared}),
            'different_shapes':sorted(different),'along_only':sorted(absent)}


def prepare(audit_root):
    data = audit_root/'motion/data'
    cohort = audit_root/'readout_training'
    assert (cohort/'eligibility/result.json').is_file(), 'eligibility audit required'
    assert (cohort/'eligibility/decision.json').is_file(), 'record evidence-based decision before preparation'
    assert json.loads((cohort/'eligibility/decision.json').read_text())['arms'] == ['along','fixed']
    if (cohort/'protocol.json').exists():
        raise FileExistsError('prepared protocol exists; never overwrite/relaunch')
    cfg = OmegaConf.load(data/'config.yaml')
    manifest = json.loads((data/'manifest.json').read_text())
    assert digest(data/'config.yaml') == manifest['config_sha256']
    for split, row in manifest['splits'].items():
        assert digest(data/f'{split}.jsonl') == row['sha256']
    assert cfg.seed == 42 and cfg.trainer.max_epochs == 27
    assert cfg.data.dataloader.batch_size == 4 and cfg.data.dataset.len_each_epoch == 5400
    assert cfg.model.pglg.experiment_variant == 'A2' and cfg.model.loss.local.weight == .05
    cfg.new_data_root = str(data)
    # The frozen recipe config retains Hydra's display-only ${now:...} tag;
    # this standalone preparation fixes it instead of depending on wall time.
    cfg.tag = 'compact_motion_readout_seed42'
    cfg.model.pglg.trajectory_correlation.structure_channels = 28
    cfg.trainer.enable_progress_bar = False
    cfg.trainer.detect_anomaly = False
    models, configs = {}, {}
    for arm in ('along','fixed'):
        config = OmegaConf.create(OmegaConf.to_container(cfg,resolve=True))
        run = cohort/arm; run.mkdir(exist_ok=False)
        for subdir in ('tmp','mpl'):
            (run/subdir).mkdir()
        if arm == 'fixed':
            config.model.pglg.trajectory_correlation.frequency_offsets = [0]
        config.trainer.default_root_dir = str(run)
        config.experiment_name = f'A2_{arm}_compact_motion_seed42'
        seed_everything(42,workers=True)
        models[arm] = BiEGTrajLGNet(OmegaConf.to_container(config.model,resolve=True))
        configs[arm] = config
    shared = copy_shared_initialization(models['along'],models['fixed'])
    arms = {}
    for arm, model in models.items():
        run = cohort/arm
        initial = run/'initial_state.pt'
        torch.save({'state_dict':model.state_dict(),'purpose':'random matched initialization; not a trained checkpoint'},initial)
        config = configs[arm]; config.checkpoint = str(initial)
        config.resume = False; config.load_optim = False
        config.callback.readout_audit = {'_target_':'src.callbacks.readout_run_audit.ReadoutRunAudit',
                                      'run_dir':str(run),'initial_state_sha256':state_digest(model.state_dict()),'seed':42}
        OmegaConf.save(config,run/'resolved_config.yaml')
        # Exercise the exact production checkpoint reader before an expensive job.
        loaded = BiEGTrajLGNet.build(config.model,checkpoint=str(initial))
        assert state_digest(loaded.state_dict()) == state_digest(model.state_dict())
        arms[arm] = {'config_sha256':digest(run/'resolved_config.yaml'),
                     'initial_file_sha256':digest(initial),'initial_state_sha256':state_digest(model.state_dict()),
                     'parameters':sum(p.numel() for p in model.parameters()),'gpu':4 if arm == 'along' else 5}
    source = cohort/'source'; source.mkdir(exist_ok=False)
    for directory in ('src','scripts','config','tests'):
        shutil.copytree(ROOT/directory,source/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'train.py',source/'train.py')
    provenance = build_provenance(str(ROOT))
    write_json_atomic(str(source/'.source_identity.json'),provenance)
    files = {str(p.relative_to(source)):digest(p) for p in sorted(source.rglob('*'))
             if p.is_file() and p.suffix in ('.py','.yaml','.yml')}
    write_json_atomic(str(cohort/'source_manifest.json'),files)
    write_json_atomic(str(cohort/'protocol.json'),
                      {'source':provenance,'shared_initialization':shared,'arms':arms,
                       'data_manifest_sha256':digest(data/'manifest.json'),'data_splits':manifest['splits'],
                       'eligibility_decision_sha256':digest(cohort/'eligibility/decision.json'),
                       'seed':42,'epochs':27,'samples_per_epoch':5400,'batch_size':4,
                       'read_raw_lags':[4,8,16,32],'lag_mixer_bidirectional':True,
                       'threshold_rule':'validation conservative 10000-bin quantile FAR<=0.001; report actual test FAR',
                       'checkpoint_selection':'last','auto_evaluation':False,'DO_NOT_RELAUNCH':True})
    print(json.dumps({'arms':arms,'shared_initialization':shared}),flush=True)


def run_one(run):
    from src.train import train
    protocol = json.loads((run.parent/'protocol.json').read_text())
    identity = protocol['arms'][run.name]
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(identity['gpu'])
    assert digest(run/'resolved_config.yaml') == identity['config_sha256']
    assert digest(run/'initial_state.pt') == identity['initial_file_sha256']
    files = json.loads((run.parent/'source_manifest.json').read_text())
    assert all(digest(ROOT/p) == h for p,h in files.items()), 'frozen source changed'
    cfg = OmegaConf.load(run/'resolved_config.yaml')
    assert digest(Path(cfg.new_data_root)/'manifest.json') == protocol['data_manifest_sha256']
    state_path = run/'status.json'
    # Exclusive marker before building anything: no restart/resume inference.
    with state_path.open('x') as stream:
        status = {'state':'starting','pid':os.getpid(),'pgid':os.getpgid(0),'start_unix':time.time(),
                  'source':protocol['source'],'arm':run.name,'DO_NOT_RELAUNCH':True}
        json.dump(status,stream,indent=2)
    try:
        train(cfg)  # Existing continuous Trainer, curriculum, task and loaders.
        last = list(run.glob('**/last.ckpt'))
        assert len(last) == 1, last
        status.update(state='training_complete',last_checkpoint=str(last[0]),evaluation='pending')
    except BaseException as exc:
        status.update(state='failed',error=repr(exc))
        raise
    finally:
        status['elapsed_seconds'] = time.time()-status['start_unix']
        write_json_atomic(str(state_path),status)


def resume_one(attempt):
    """Continue an explicitly prepared, full-epoch recovery; never initialize anew."""
    from src.train import train
    protocol = json.loads((attempt.parent/'recovery_protocol.json').read_text())
    identity = json.loads((attempt/'resume_identity.json').read_text())
    assert all(identity[k] == v for k,v in protocol['arms'][attempt.name].items())
    run = Path(identity['original_run'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(identity['gpu'])
    assert not Path(f"/proc/{identity['previous_pid']}").exists(), 'old trainer still exists'
    assert digest(attempt/'resolved_config.yaml') == identity['config_sha256']
    assert digest(attempt/'resume.ckpt') == identity['checkpoint_sha256']
    files = json.loads((attempt.parent/'source_manifest.json').read_text())
    assert all(digest(ROOT/p) == h for p,h in files.items()), 'recovery source changed'
    cfg = OmegaConf.load(attempt/'resolved_config.yaml')
    assert not cfg.trainer.detect_anomaly and cfg.resume_checkpoint == str(attempt/'resume.ckpt')
    assert cfg.trainer.max_epochs == 27 and cfg.resume and not cfg.load_optim
    assert identity['global_step'] == 1350, 'this recovery preserves the first full epoch'
    assert digest(Path(cfg.new_data_root)/'manifest.json') == protocol['data_manifest_sha256']
    status = {'state':'resuming', 'pid':os.getpid(), 'pgid':os.getpgid(0),
              'start_unix':time.time(), 'arm':attempt.name, 'DO_NOT_RELAUNCH':True,
              'source':protocol['source'], 'recovery_attempt':str(attempt),
              'resume_checkpoint':str(attempt/'resume.ckpt'),
              'resumed_global_step':identity['global_step']}
    with (attempt/'status.json').open('x') as stream:
        json.dump(status,stream,indent=2)
    write_json_atomic(str(run/'status.json'),status)
    try:
        train(cfg)
        last = list(run.glob('lightning_logs/version_0/checkpoints/last.ckpt'))
        assert len(last) == 1, last
        terminal = torch.load(last[0],map_location='cpu')
        assert terminal['global_step'] == 27*1350 and terminal['epoch'] == 26, 'budget incomplete'
        status.update(state='training_complete',last_checkpoint=str(last[0]),evaluation='pending')
    except BaseException as exc:
        status.update(state='failed',error=repr(exc))
        raise
    finally:
        status['elapsed_seconds'] = time.time()-status['start_unix']
        write_json_atomic(str(attempt/'status.json'),status)
        write_json_atomic(str(run/'status.json'),status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',type=Path,metavar='AUDIT_ROOT')
    group.add_argument('--run-dir',type=Path)
    group.add_argument('--resume-attempt',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.prepare:
        prepare(args.prepare.resolve())
    elif args.run_dir:
        run_one(args.run_dir.resolve())
    else:
        resume_one(args.resume_attempt.resolve())
