#!/usr/bin/env python
"""One matched-fixed + Lpos experiment; immutable preparation and terminal evaluation."""
import argparse
import importlib.util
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
from src.callbacks.readout_run_audit import ReadoutRunAudit, state_digest
from src.experiments.run_artifacts import write_json_atomic
from scripts.trajectory_feasibility_audit import digest

BASE = ROOT/'runs/trajectory_feasibility_20261023/readout_training'


class PositionRunAudit(ReadoutRunAudit):
    """Keep original startup/RNG audit and require every epoch's exact old order."""
    def __init__(self, reference_run, **kwargs):
        super().__init__(**kwargs)
        self.reference_run = Path(reference_run)

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        name = f'epoch{trainer.current_epoch:02d}.json'
        actual = json.loads((self.run_dir/'data_order'/name).read_text())
        reference = json.loads((self.reference_run/'data_order'/name).read_text())
        assert actual == reference, 'data order differs from frozen matched-fixed'


def prepare(run):
    from src.model.BiEGTrajLGNet import BiEGTrajLGNet
    from src.loss.bi_eg_pglg_loss import BiEGPGLGLoss
    run.mkdir(exist_ok=False)
    for sub in ['tmp', 'mpl']:
        (run/sub).mkdir()
    baseline = BASE/'fixed'
    protocol = json.loads((BASE/'protocol.json').read_text())
    cfg = OmegaConf.load(baseline/'resolved_config.yaml')
    ckpt = baseline/'lightning_logs/version_0/checkpoints/last.ckpt'
    terminal = torch.load(ckpt, map_location='cpu')
    assert (terminal['epoch'], terminal['global_step']) == (26, 36450)
    del terminal
    initial = Path(cfg.checkpoint)
    assert digest(initial) == protocol['arms']['fixed']['initial_file_sha256']
    for spec in protocol['data_splits'].values():
        assert digest(spec['path']) == spec['sha256']
    assert cfg.seed == 42 and cfg.trainer.max_epochs == 27
    assert cfg.data.dataloader.batch_size == 4 and cfg.data.dataset.len_each_epoch == 5400
    assert list(cfg.model.pglg.trajectory_correlation.frequency_offsets) == [0]
    assert not OmegaConf.select(cfg, 'model.pglg.corr_supervision.enable', default=False)
    # Prove that encoder/decoder, simulation and optimizer implementation are unchanged.
    frozen = BASE/'runtime_repair/source'
    manifest = json.loads((BASE/'runtime_repair/source_manifest.json').read_text())
    allowed = {'src/loss/bi_eg_pglg_loss.py', 'src/model/BiEGTrajLGNet.py', 'src/task/LineSpecDetec.py'}
    changes = [p for p, sha in manifest.items() if p.startswith('src/') and digest(ROOT/p) != sha]
    assert set(changes) <= allowed, changes
    # The former loss is loaded verbatim, not reconstructed from a seed or prose.
    spec = importlib.util.spec_from_file_location('frozen_matched_loss', frozen/'src/loss/bi_eg_pglg_loss.py')
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    torch.manual_seed(42)
    a = {k: torch.randn(2, 1, 8, 12, requires_grad=True) for k in ['seg', 'local']}
    b = {k: t.detach().clone().requires_grad_() for k, t in a.items()}
    y = torch.randint(0, 2, a['seg'].shape).float(); valid = torch.ones_like(y)
    lcfg = OmegaConf.to_container(cfg.model.loss, resolve=True)
    la, logs_a = old.BiEGPGLGLoss(lcfg)(a, y, valid)
    lb, logs_b = BiEGPGLGLoss(lcfg)(b, y, valid)
    assert torch.equal(la, lb) and logs_a.keys() == logs_b.keys()
    assert all(torch.equal(logs_a[k], logs_b[k]) for k in logs_a)
    la.backward(); lb.backward()
    assert all(torch.equal(a[k].grad, b[k].grad) for k in a)
    original = OmegaConf.to_container(cfg, resolve=True)
    cfg.model.loss.position = {'enable': True, 'weight': .005, 'support_radius_hz': 1.}
    cfg.model.loss.local.line_balanced = {'enable': False, 'support_radius_hz': 1., 'location_weight': .1}
    cfg.trainer.default_root_dir = str(run)
    cfg.trainer.detect_anomaly = False
    cfg.experiment_name = 'A2_fixed_position_seed42'
    cfg.callback.readout_audit = {
        '_target_': 'scripts.trajectory_position_experiment.PositionRunAudit',
        'reference_run': str(baseline), 'run_dir': str(run),
        'initial_state_sha256': protocol['arms']['fixed']['initial_state_sha256'], 'seed': 42}
    model = BiEGTrajLGNet.build(cfg.model, checkpoint=str(initial))
    assert state_digest(model.state_dict()) == protocol['arms']['fixed']['initial_state_sha256']
    assert model.position_supervision_enabled and not model.line_balanced_supervision_enabled
    assert sum(p.numel() for p in model.parameters()) == protocol['arms']['fixed']['parameters']
    OmegaConf.save(cfg, run/'resolved_config.yaml')
    source = run/'source'; source.mkdir()
    for name in ['src', 'scripts', 'config']:
        shutil.copytree(ROOT/name, source/name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(ROOT/'train.py', source/'train.py')
    files = {str(p.relative_to(source)): digest(p) for p in source.rglob('*') if p.is_file()}
    write_json_atomic(str(run/'source_manifest.json'), files)
    write_json_atomic(str(run/'protocol.json'), {
        'base_commit': 'd2052f587e0d5dffe5ba30e40febca48e8b8a327',
        'baseline_run': str(baseline), 'baseline_evaluation': str(BASE/'evaluation_20261024/fixed'),
        'baseline_checkpoint': str(ckpt), 'initial_state': str(initial),
        'initial_state_sha256': protocol['arms']['fixed']['initial_state_sha256'],
        'data_splits': protocol['data_splits'], 'original_config': original,
        'config_sha256': digest(run/'resolved_config.yaml'), 'changed_source': changes,
        'loss': 'original_total + 0.005 * Lpos; original local BCE retained',
        'seed': 42, 'epochs': 27, 'samples_per_epoch': 5400, 'steps': 36450,
        'checkpoint_selection': 'last', 'gpu': 5, 'environment': 'hx4 /workplace/conda/bin/python A40',
        'threshold_rule': protocol['threshold_rule'], 'test_status': 'development evidence',
        'strata': 'exact local_frequency_masks at target weak frames; covered/skipped retained in overall denominator',
        'uncertainty': 'paired pair_id bootstrap percentile 95%, seed20261026, 10000 resamples; single training seed',
        'figures': 'first pair with maximal recall improvement, first with maximal decrease; then first unchanged pair; ties in manifest order; B/C/D, thresholds frozen',
        'checks': {'original_loss_and_gradients_exact': True, 'initial_parameters_exact': True,
                   'data_and_network_sources_unchanged': True}, 'DO_NOT_RELAUNCH': True})
    print('Preparation complete; no training started', flush=True)


def artifact_path(run, recorded):
    """Resolve this experiment's durable artifact paths across the verified mounts.

    This is confined to reading protocol/launch artifacts, never edits a frozen
    manifest/config or invents a data.path_remap contract for dataset loaders.
    """
    path = Path(recorded)
    repository = run.parents[2]
    for prefix in ['/data/gpfs/huangxian/cds/exp_lite', '/gpfs/home/huangxian/cds/exp_lite',
                   '/huangxian/cds/exp_lite']:
        try:
            return repository/path.relative_to(prefix)
        except ValueError:
            pass
    return path


def evaluate(run):
    from scripts.v4_mainline_evaluate import calibrate, evaluate_split, evaluation_dataset
    from scripts.trajlg_evaluate_checkpoint import load_model
    version = run/'lightning_logs/version_0'
    checkpoint = version/'checkpoints/last.ckpt'
    terminal = torch.load(checkpoint, map_location='cpu')
    assert (terminal['epoch'], terminal['global_step']) == (26, 36450)
    del terminal
    cfg = OmegaConf.load(version/'config_final.yaml')
    out = run/'evaluation'; out.mkdir(exist_ok=True)
    model = load_model(cfg, str(checkpoint), 'cuda:0')
    path = out/'threshold.json'
    if not path.exists():
        threshold, calibration = calibrate(model, evaluation_dataset(cfg, 'validation'), 'cuda:0', out/'cache/validation')
        write_json_atomic(str(path), {'threshold': threshold, **calibration})
    threshold = json.loads(path.read_text())['threshold']
    print(f'Frozen validation threshold: {threshold}', flush=True)
    for split, name in [('validation', 'validation.json'), ('test', 'metrics.json')]:
        if not (out/name).exists():
            result = evaluate_split(model, evaluation_dataset(cfg, split), threshold, prediction_cache=out/'cache'/split)
            result['threshold'] = threshold
            write_json_atomic(str(out/name), result)
            print(f'{split} complete', flush=True)
    protocol = json.loads((run/'protocol.json').read_text())
    baseline_evaluation = artifact_path(run, protocol.get('legacy_reference_evaluation', protocol['baseline_evaluation']))
    legacy_launch = json.loads((baseline_evaluation/'legacy_launch.json').read_text())
    # Use the exact previously selected old-distribution config, not a new matrix.
    command = legacy_launch.get('command', legacy_launch.get('argv'))
    legacy_path = artifact_path(run, command[command.index('--legacy-config')+1])
    if not (out/'legacy_metrics.json').exists():
        legacy_cfg = OmegaConf.load(legacy_path)
        result = evaluate_split(model, evaluation_dataset(legacy_cfg, 'test'), threshold,
                                prediction_cache=out/'cache/legacy_test')
        result.update(threshold=threshold, legacy_data_config_sha256=digest(legacy_path))
        write_json_atomic(str(out/'legacy_metrics.json'), result)
    write_json_atomic(str(out/'complete.json'), {'state': 'evaluation_complete', 'end_unix': time.time(),
                      'checkpoint': str(checkpoint), 'checkpoint_epoch': 26, 'checkpoint_step': 36450})


def run_one(run):
    from src.train import train
    protocol = json.loads((run/'protocol.json').read_text())
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(protocol['gpu'])
    assert digest(run/'resolved_config.yaml') == protocol['config_sha256']
    files = json.loads((run/'source_manifest.json').read_text())
    assert all(digest(ROOT/p) == sha for p, sha in files.items()), 'frozen source changed'
    status = {'state': 'starting', 'pid': os.getpid(), 'pgid': os.getpgid(0),
              'start_unix': time.time(), 'environment': protocol['environment'], 'DO_NOT_RELAUNCH': True}
    with (run/'status.json').open('x') as stream:
        json.dump(status, stream, indent=2)
    try:
        train(OmegaConf.load(run/'resolved_config.yaml'))
        ckpt = torch.load(run/'lightning_logs/version_0/checkpoints/last.ckpt', map_location='cpu')
        assert (ckpt['epoch'], ckpt['global_step']) == (26, 36450)
        status.update(state='training_complete', training_seconds=time.time()-status['start_unix'])
        write_json_atomic(str(run/'status.json'), status)
        del ckpt
        evaluate(run)
        status.update(state='evaluation_complete')
    except BaseException as exc:
        status.update(state='failed', error=repr(exc))
        raise
    finally:
        status['elapsed_seconds'] = time.time()-status['start_unix']
        write_json_atomic(str(run/'status.json'), status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'evaluate'])
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    {'prepare': prepare, 'run': run_one, 'evaluate': evaluate}[args.mode](args.run_dir.resolve())
