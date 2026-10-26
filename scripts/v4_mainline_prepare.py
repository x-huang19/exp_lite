#!/usr/bin/env python
"""Freeze split recipes and run only physical/isolation/gradient correctness checks."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate
from src.data.training_batch import SpecLineDataBatch
from src.experiments.run_artifacts import build_provenance, write_json_atomic
from src.experiments.trajlg_protocols import ProtocolStateMachine


def make_dataset(cfg, role, length):
    data_cfg = instantiate(cfg.data.dataset)
    data_cfg.len_each_epoch = length
    if role != 'train':
        data_cfg.random_snr = True
        data_cfg.snr_range = [-28, -19]
    return DatasetOnlineGenerate(data_cfg, [], dataset_role=role)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=ROOT / 'runs/v4_mainline')
    parser.add_argument('--simulation', choices=['line_sim_v4', 'line_sim_v4_motion'], default='line_sim_v4')
    parser.add_argument('--recipes-only', action='store_true', help='freeze split recipes/config only; no model execution')
    args = parser.parse_args()
    out = args.run_root.resolve() / 'data'
    if (out / 'manifest.json').exists():
        raise FileExistsError(f'frozen manifest already exists: {out}')
    out.mkdir(parents=True, exist_ok=True)
    with initialize_config_dir(config_dir=str(ROOT / 'config'), version_base=None):
        cfg = compose(config_name='train_v4_mainline', overrides=[f'data/simulation={args.simulation}'])
    datasets = {role: make_dataset(cfg, role, size) for role, size in
                [('train', 5400), ('validation', 600), ('test', 600)]}
    sets = {}
    actual_seeds = {}
    descriptors = {}
    machine = ProtocolStateMachine('V4_MAINLINE')
    for role, dataset in datasets.items():
        path = out / f'{role}.jsonl'
        identities = set()
        seeds = set()
        count = 0
        with path.open('w') as handle:
            for epoch in (range(27) if role == 'train' else [0]):
                dataset.set_epoch(epoch)
                if role == 'train':
                    stage = machine.stage_for_epoch(epoch)
                    dataset.cfg.random_snr = stage['kind'] == 'mixed'
                    dataset.cfg.snr = stage['snrs'][0]
                    dataset.cfg.snr_range = [-28, -19]
                for index in range(len(dataset)):
                    descriptor = dataset.v4_sample_descriptor(index)
                    identities.add(descriptor['scene_id'])
                    seeds.add(descriptor['scene_seed'])
                    handle.write(json.dumps({'index': index, **descriptor}, sort_keys=True) + '\n')
                    count += 1
        sets[role] = identities
        actual_seeds[role] = seeds
        descriptors[role] = {'path': str(path), 'records': count,
                             'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                             'scene_count': len(identities)}
    assert sets['train'].isdisjoint(sets['validation'])
    assert sets['train'].isdisjoint(sets['test'])
    assert sets['validation'].isdisjoint(sets['test'])
    for left, right in [('train','validation'),('train','test'),('validation','test')]:
        assert actual_seeds[left].isdisjoint(actual_seeds[right])
    if args.recipes_only:
        OmegaConf.save(cfg, out / 'config.yaml')
        manifest = {'version': cfg.data.simulation.simulation.get('dynamics_version', 'legacy_v4'),
                    'provenance': build_provenance(str(ROOT)), 'splits': descriptors,
                    'config_sha256': hashlib.sha256((out/'config.yaml').read_bytes()).hexdigest(),
                    'model_seeds_if_activated': [42], 'training_started': False,
                    'train_samples_per_epoch': 5400, 'epochs': 27, 'batch_size': 4,
                    'checks': {'split_isolation': True, 'model_execution': False},
                    'threshold_rule': 'unchanged validation FAR<=0.001, frozen test',
                    'purpose': 'opt-in supplement, old v4 regression manifest retained separately'}
        write_json_atomic(str(out/'manifest.json'), manifest)
        print(json.dumps(manifest, indent=2), flush=True)
        return
    dataset = datasets['test']
    quartet = [dataset[i] for i in range(4)]
    assert [s.metadata['variant'] for s in quartet] == ['A', 'B', 'C', 'D']
    assert len({s.metadata['pair_id'] for s in quartet}) == 1
    assert len({s.metadata['noise_seed'] for s in quartet}) == 1
    assert len({s.metadata['background_power'] for s in quartet}) == 1
    for sample in quartet[1:3]:
        target = next(t for t in sample.metadata['line_tracks'] if t['role'] == 'target')
        weak = np.asarray(target['weak'], bool)
        bins = np.floor(target['f_emit_hz']).astype(int)
        assert weak.any() and np.asarray(target['active'])[weak].all()
        assert (sample.ground_truth[0, np.flatnonzero(weak), bins[weak]] == 1).all()
    off = quartet[3]
    track = next(t for t in off.metadata['line_tracks'] if t['role'] == 'target')
    indices = np.flatnonzero(track['true_off'])
    assert len(indices) > 0 and not np.asarray(track['active'])[indices].any()
    # Another simultaneous component can legitimately own the same fine bin.
    for frame in indices:
        bin_ = int(np.floor(track['f_emit_hz'][frame]))
        other = any(t['role'] != 'target' and t['active'][frame] and int(np.floor(t['f_emit_hz'][frame])) == bin_ for t in off.metadata['line_tracks'])
        assert bool(off.ground_truth[0, frame, bin_]) == other
        assert off.valid_mask[0, frame, bin_] == 1
    batch = SpecLineDataBatch.default_collate_fn(quartet)
    from src.model.BiEGTrajLGNet import BiEGTrajLGNet
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    model_cfg['pglg'].update({'experiment_variant': 'A2S', 'corr_supervision': {'enable': True}})
    model_cfg['loss']['corr'] = {'weight': .1}
    model = BiEGTrajLGNet(model_cfg).cuda()
    model.train()
    torch.cuda.reset_peak_memory_stats()
    with torch.cuda.amp.autocast():
        _, loss = model.forward_train(batch.network_input.cuda(), batch.ground_truth.cuda(),
                                      valid_mask=batch.valid_mask.cuda(), line_metadata=batch.metadata)
    assert torch.isfinite(loss), model.last_loss_logs
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.trajectory_correlation.confidence_head is None
    assert not model.trajectory_memory.enable and not model.restore_stages
    manifest = {'version': 'v4-mainline', 'provenance': build_provenance(str(ROOT)),
                'source_spec_sha256': hashlib.sha256((ROOT / '.trellis/tasks/10-22-weak-dynamic-v4/source-spec.md').read_bytes()).hexdigest(),
                'splits': descriptors, 'seeds': [42,6,7777], 'single_no_corr_seed':42,
                'train_samples_per_epoch':5400, 'epochs':27, 'batch_size':4,
                'lambda_corr':.1, 'validation_background_pixel_far':.001,
                'threshold_rule':'val conservative 10000-bin quantile; freeze on test',
                'stft': {'sample_rate':2000,'window_ms':1000,'hop_ms':1000,'frequency_hz':1},
                'checks': {'physical_labels':True,'split_isolation':True,'fp16_forward_backward':True,
                           'loss':float(loss.detach()), 'peak_bytes':torch.cuda.max_memory_allocated()}}
    write_json_atomic(str(out / 'manifest.json'), manifest)
    OmegaConf.save(cfg, out / 'config.yaml')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
