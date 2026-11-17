#!/usr/bin/env python
"""Post-hoc independent comparison of the frozen positive-supervision arm and C."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.motion_abc_evaluate import AUDIT_SHA, MANIFEST_SHA, publish, sha
from scripts.motion_abc_summary import table
from scripts.motion_evidence_data import dataset
from scripts.motion_supervision_summary import compare
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajectory_readout_results import paired_metrics
from scripts.v4_mainline_evaluate import evaluate_split


def main(study, scratch, output, old_scratch):
    arm = study/'paired_supervision_20261105/recovery_20261105/recovery_epoch10_20261105/supervised_resume11_20261112/supervised'
    ckpt = arm/'lightning_logs/version_0/checkpoints/last.ckpt'
    cfg_path = arm/'resolved_config.yaml'
    old = study/'abc_independent_evaluation_20261115'
    manifest_path = study/'independent_20261113/manifest.json'
    audit_path = study/'independent_20261113/source_audit.json'
    assert sha(ckpt) == '5ed6748331713b682c98dd59e9c5d4f4a95841e02ab1f45ffb635c36a226680b'
    assert sha(cfg_path) == 'b72b5761569c06e4f99ee9077d1d819e9dce40ac77a7de75ef9fe6cdcfc14243'
    assert sha(manifest_path) == MANIFEST_SHA and sha(audit_path) == AUDIT_SHA
    assert sha(old/'summary.json') == '86d6dfe7856daf9bba022d8dfdfa1d25ebd751088b65848edc24e6cf04eb45d7'
    threshold = json.loads((arm/'evaluation/threshold.json').read_text())
    c_threshold = json.loads((old/'thresholds.json').read_text())['arms']['C']
    assert threshold['threshold'] == .7927 and threshold['split'] == 'val'
    assert c_threshold['threshold'] == .7812 and c_threshold['split'] == 'val'
    assert json.loads((arm/'evaluation/complete.json').read_text())['checkpoint_step'] == 36450
    manifest = json.loads(manifest_path.read_text())
    cfg = OmegaConf.load(cfg_path)
    data = dataset(cfg, 'test', 1800, 'mixed')
    data.simulation['test_seed'] = manifest['base_seed']
    for i, row in enumerate(manifest['rows']):
        for j, variant in enumerate(('A', 'B', 'C', 'D', 'H0')):
            d = data.v4_sample_descriptor(5*i+j)
            assert (d['pair_id'], d['scene_seed'], d['variant'], d['noise_seed'], d['requested_snr_db']) == (
                row['pair_id'], row['scene_seed'], variant, row['noise_seed'], row['requested_snr_db'])
        assert ('white', 'colored', 'nonstationary')[int(np.random.default_rng(row['scene_seed']+919).integers(0,3))] == row['background_type']
    assert len(list((old_scratch/'C/evaluation/cache/independent').glob('*.pt'))) == 450
    model = load_model(cfg, str(ckpt), 'cuda:0')
    saved = torch.load(arm/'evaluation/cache/validation/0000.pt', map_location='cpu')
    with torch.no_grad():
        replay = model(saved['network_input'].to('cuda:0'))['seg'].detach().cpu()
    assert torch.allclose(replay, saved['seg'], rtol=1e-5, atol=1e-6)
    replay_error = float((replay-saved['seg']).abs().max())
    del replay, saved
    root = scratch/'supervised/evaluation'
    root.mkdir(parents=True, exist_ok=False)
    publish(root/'threshold.json', threshold)
    metrics = evaluate_split(model, data, threshold['threshold'], device='cuda:0', prediction_cache=root/'cache/independent')
    assert metrics['sample_count'] == 1800
    publish(root/'legacy_metrics.json', metrics)
    publish(output/'supervised_independent_metrics.json', metrics)
    publish(output/'inference_complete.json', {'state':'complete', 'pairs':360, 'sample_count':1800,
            'checkpoint_sha256':sha(ckpt), 'config_sha256':sha(cfg_path),
            'manifest_sha256':MANIFEST_SHA, 'validation_replay_max_abs_error':replay_error})
    del model
    torch.cuda.empty_cache()
    pair = scratch/'comparison'
    for name, target in [('control', old_scratch/'C/evaluation'), ('supervised', root)]:
        (pair/name).mkdir(parents=True)
        (pair/name/'evaluation').symlink_to(target, target_is_directory=True)
    comparison = compare(pair, 'independent', expected=360)
    audit = json.loads(audit_path.read_text())
    source = {r['pair_id']:r for r in audit['rows'] if r['state'] == 'ok'}
    rows = comparison['pairs']
    assert len(source) == 360 and {r['pair_id'] for r in rows} == set(source)
    scenes = {}
    for name, path in [('control', old_scratch/'C/evaluation'), ('supervised', root)]:
        paired = paired_metrics(json.loads((path/'legacy_metrics.json').read_text()))
        scenes[name] = {(s['pair_id'],s['variant']):s for s in paired['scenes']}
    for row in rows:
        for name in ('control', 'supervised'):
            near = scenes[name][row['pair_id'], 'C']
            row[name]['weak_neighbor_merge'] = near['weak_strong_neighbor_merge_ratio']
            row[name]['weak_neighbor_mismatch'] = near['weak_strong_neighbor_mismatch_ratio']
    groups = {'all':set(source)}
    for dimension, labels in [('movement', ('stable','small','more_motion')),
                              ('background', ('white','colored','nonstationary'))]:
        for label in labels:
            groups[f'{dimension}:{label}'] = {pid for pid, row in source.items() if row[dimension] == label}
    raw = {group:{name:Counter() for name in ('control','supervised')} for group in groups}
    for name, path, cutoff in [('control',old_scratch/'C/evaluation',c_threshold['threshold']),
                                ('supervised',root,threshold['threshold'])]:
        seen = set()
        paths = sorted((path/'cache/independent').glob('*.pt'))
        assert len(paths) == 450
        for batch_path in paths:
            batch = torch.load(batch_path, map_location='cpu')
            for i, meta in enumerate(batch['metadata']):
                pid, variant = meta['pair_id'], meta['variant']
                assert pid in source and (pid,variant) not in seen
                seen.add((pid,variant))
                neg = (batch['ground_truth'][i,0] <= .5) & (batch['valid_mask'][i,0] > .5)
                fp, n = int(((batch['seg'][i,0].sigmoid() > cutoff) & neg).sum()), int(neg.sum())
                for group in ('all', f"movement:{source[pid]['movement']}", f"background:{source[pid]['background']}"):
                    item = raw[group][name]
                    item['negative_fp'] += fp; item['negative_pixels'] += n
                    if variant == 'H0':
                        item['h0_fp'] += fp; item['h0_negative_pixels'] += n
                        item['h0_scenes'] += 1; item['h0_scene_alarms'] += int(fp > 0)
        assert len(seen) == 1800
    result = {'state':'complete', 'analysis':'post-hoc supplemental; no training or threshold reselection',
        'pairs':360, 'thresholds':{'control':c_threshold, 'supervised':threshold},
        'manifest_sha256':MANIFEST_SHA, 'source_audit_sha256':AUDIT_SHA,
        'groups':{name:{'pairs':len(ids), 'table':table([r for r in rows if r['pair_id'] in ids])} for name,ids in groups.items()},
        'pooled_negative_counts':raw, 'per_pair':rows,
        'definitions':'10000 paired mother-scene bootstrap draws; delta supervised minus control; 2 Hz matching; common MAE conditional on both matched; mismatch is proxy, not physical source identity'}
    publish(output/'summary.json', result)


if __name__ == '__main__':
    torch.set_num_threads(2)
    install_vectorized_ota()
    study, scratch, output, old_scratch = map(lambda p:Path(p).resolve(), sys.argv[1:])
    started = time.time()
    try:
        main(study, scratch, output, old_scratch)
    except BaseException as exc:
        publish(output/'status.json', {'state':'failed', 'error':repr(exc), 'elapsed_seconds':time.time()-started, 'DO_NOT_RELAUNCH':True})
        raise
    publish(output/'status.json', {'state':'complete', 'elapsed_seconds':time.time()-started, 'DO_NOT_RELAUNCH':True})
