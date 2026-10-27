#!/usr/bin/env python
"""One matched-fixed raw-channel normalization experiment."""
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from omegaconf import OmegaConf
from scripts.trajectory_feasibility_audit import digest
from scripts.trajectory_position_experiment import BASE, run_one
from src.callbacks.readout_run_audit import state_digest
from src.experiments.run_artifacts import write_json_atomic


def prepare(run):
    from src.model.BiEGTrajLGNet import BiEGTrajLGNet
    baseline = BASE / 'fixed'
    reference = json.loads((BASE / 'protocol.json').read_text())
    cfg = OmegaConf.load(baseline / 'resolved_config.yaml')
    initial = Path(cfg.checkpoint)
    assert digest(initial) == reference['arms']['fixed']['initial_file_sha256']
    assert len(list((baseline / 'data_order').glob('epoch*.json'))) == 27
    terminal = torch.load(baseline / 'lightning_logs/version_0/checkpoints/last.ckpt', map_location='cpu')
    assert (terminal['epoch'], terminal['global_step']) == (26, 36450)
    del terminal
    for spec in reference['data_splits'].values():
        assert digest(spec['path']) == spec['sha256']
    assert cfg.seed == 42 and cfg.trainer.max_epochs == 27
    assert cfg.data.dataloader.batch_size == 4 and cfg.data.dataset.len_each_epoch == 5400
    assert not OmegaConf.select(cfg, 'model.loss.position.enable', default=False)
    assert not OmegaConf.select(cfg, 'model.loss.local.line_balanced.enable', default=False)
    original = OmegaConf.to_container(cfg, resolve=True)
    cfg.model.pglg.input.raw_minmax = True
    cfg.trainer.default_root_dir = str(run)
    cfg.trainer.detect_anomaly = False
    cfg.experiment_name = 'A2_fixed_raw_minmax_seed42'
    cfg.callback.readout_audit = {
        '_target_': 'scripts.trajectory_position_experiment.PositionRunAudit',
        'reference_run': str(baseline), 'run_dir': str(run),
        'initial_state_sha256': reference['arms']['fixed']['initial_state_sha256'], 'seed': 42}
    model = BiEGTrajLGNet.build(cfg.model, checkpoint=str(initial))
    assert state_digest(model.state_dict()) == reference['arms']['fixed']['initial_state_sha256']
    assert sum(p.numel() for p in model.parameters()) == reference['arms']['fixed']['parameters']
    run.mkdir(exist_ok=False)
    for sub in ['tmp', 'mpl']:
        (run / sub).mkdir()
    OmegaConf.save(cfg, run / 'resolved_config.yaml')
    source = run / 'source'; source.mkdir()
    for name in ['src', 'scripts', 'config']:
        shutil.copytree(ROOT / name, source / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(ROOT / 'train.py', source / 'train.py')
    files = {str(p.relative_to(source)): digest(p) for p in source.rglob('*') if p.is_file()}
    write_json_atomic(str(run / 'source_manifest.json'), files)
    write_json_atomic(str(run / 'protocol.json'), {
        'baseline_run': str(baseline), 'baseline_evaluation': str(BASE / 'evaluation_20261024/fixed'),
        'initial_state': str(initial), 'initial_state_sha256': reference['arms']['fixed']['initial_state_sha256'],
        'data_splits': reference['data_splits'], 'original_config': original,
        'config_sha256': digest(run / 'resolved_config.yaml'), 'seed': 42, 'epochs': 27,
        'samples_per_epoch': 5400, 'steps': 36450, 'checkpoint_selection': 'last',
        'gpu': 5, 'environment': 'hx4 /workplace/conda/bin/python A40',
        'threshold_rule': reference['threshold_rule'],
        'figures': 'first pair with maximal recall improvement, first with maximal decrease, then first unchanged; ties in manifest order',
        'treatment': 'raw per-frame frequency min-max FP32, epsilon 1e-8; equalized from original input',
        'DO_NOT_RELAUNCH': True})


if __name__ == '__main__':
    torch.set_num_threads(2)
    mode, path = sys.argv[1:]
    run = Path(path).resolve()
    if mode == 'prepare':
        prepare(run)
    elif mode == 'run':
        run_one(run)
    else:
        raise ValueError(mode)
