#!/usr/bin/env python
"""Freeze validation thresholds, then evaluate the frozen independent cohort."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.motion_evidence_data import dataset
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.v4_mainline_evaluate import calibrate, evaluate_split

MANIFEST_SHA = '1247643448cda2bb87556e2d0bf0d55240fb665a7b30d70d0448d5cdd62281fe'
AUDIT_SHA = '327bf3ff2c6cd92237c9e8f1e6c878c2ea764f63dcf675fe3b99533349a9a632'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def publish(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.link(temporary, path)
    temporary.unlink()


def inputs(study):
    abc = study/'abc_a100_v2_20261113'
    c = study/'paired_supervision_20261105/recovery_20261105/recovery_epoch10_20261105/control'
    original = study/'paired_supervision_20261105/control/resolved_config.yaml'
    paths = {a: {'config': abc/a/'resolved_config.yaml', 'checkpoint': abc/a/'checkpoints/epoch26.ckpt'} for a in ('A', 'B')}
    paths['C'] = {'config': original, 'checkpoint': c/'lightning_logs/version_0/checkpoints/last.ckpt'}
    expected = {'A': 'cf087583eb4d9de52debded203c53030c52689a0debbe52466ee496da1fb49b5',
                'B': 'c763c75aa088323715930a9b6981b0cbcdcbda61106c8cde3d04b7324e486d5c'}
    for arm, digest in expected.items():
        assert sha(paths[arm]['checkpoint']) == digest
    c_threshold = json.loads((c/'evaluation/threshold.json').read_text())
    assert c_threshold['threshold'] == .7812 and c_threshold['split'] == 'val'
    return paths, c_threshold


def validate(study, scratch, durable):
    paths, c_threshold = inputs(study)
    # Reproduce an existing C validation batch before trusting its frozen threshold.
    cache = study/'paired_supervision_20261105/recovery_20261105/recovery_epoch10_20261105/control/evaluation/cache/validation/0000.pt'
    saved = torch.load(cache, map_location='cpu')
    model = load_model(OmegaConf.load(paths['C']['config']), str(paths['C']['checkpoint']), 'cuda:0')
    with torch.no_grad():
        actual = model(saved['network_input'].to('cuda:0'))['seg'].detach().cpu()
    assert torch.allclose(actual, saved['seg'], rtol=1e-5, atol=1e-6), 'C validation replay differs'
    replay_error = float((actual-saved['seg']).abs().max())
    del model, saved, actual
    torch.cuda.empty_cache()
    values = {'C': c_threshold}
    for arm in ('A', 'B'):
        cfg = OmegaConf.load(paths[arm]['config'])
        model = load_model(cfg, str(paths[arm]['checkpoint']), 'cuda:0')
        val = dataset(cfg, 'validation', 600, 'white')
        threshold, detail = calibrate(model, val, 'cuda:0', scratch/arm/'cache/validation')
        values[arm] = {'threshold': threshold, **detail}
        del model
        torch.cuda.empty_cache()
    output = {'state': 'validation_thresholds_frozen', 'arms': values,
              'checkpoint_sha256': {a: sha(p['checkpoint']) for a, p in paths.items()},
              'config_sha256': {a: sha(p['config']) for a, p in paths.items()},
              'C_validation_replay_max_abs_error': replay_error,
              'selection': 'last epoch 26/step 36450; 10000-bin validation negative-pixel FAR <= 0.001',
              'note': 'C threshold is the previously frozen validation threshold; no independent test outputs read'}
    publish(durable/'thresholds.json', output)
    print(json.dumps(output, indent=2), flush=True)


def independent(study, scratch, durable):
    thresholds = json.loads((durable/'thresholds.json').read_text())
    assert thresholds['state'] == 'validation_thresholds_frozen'
    paths, _ = inputs(study)
    assert all(sha(paths[a]['checkpoint']) == thresholds['checkpoint_sha256'][a] and
               sha(paths[a]['config']) == thresholds['config_sha256'][a] for a in paths)
    manifest_path = study/'independent_20261113/manifest.json'
    audit_path = study/'independent_20261113/source_audit.json'
    assert sha(manifest_path) == MANIFEST_SHA and sha(audit_path) == AUDIT_SHA
    manifest = json.loads(manifest_path.read_text())
    assert manifest['pairs'] == 360 and manifest['state'] == 'frozen_descriptors_not_rendered'
    # Check the whole descriptor list before any independent model forward.
    for arm in ('A', 'B', 'C'):
        cfg = OmegaConf.load(paths[arm]['config'])
        data = dataset(cfg, 'test', 1800, 'mixed')
        data.simulation['test_seed'] = manifest['base_seed']
        for i, row in enumerate(manifest['rows']):
            for j, variant in enumerate(('A', 'B', 'C', 'D', 'H0')):
                d = data.v4_sample_descriptor(5*i+j)
                assert d['pair_id'] == row['pair_id'] and d['scene_seed'] == row['scene_seed'] and d['variant'] == variant
                assert d['noise_seed'] == row['noise_seed'] and d['requested_snr_db'] == row['requested_snr_db']
            kind = ('white', 'colored', 'nonstationary')[int(np.random.default_rng(row['scene_seed']+919).integers(0,3))]
            assert kind == row['background_type']
    for arm in ('A', 'B', 'C'):
        cfg = OmegaConf.load(paths[arm]['config'])
        data = dataset(cfg, 'test', 1800, 'mixed')
        data.simulation['test_seed'] = manifest['base_seed']
        model = load_model(cfg, str(paths[arm]['checkpoint']), 'cuda:0')
        root = scratch/arm/'evaluation'; root.mkdir(parents=True, exist_ok=False)
        threshold = thresholds['arms'][arm]['threshold']
        publish(root/'threshold.json', {'threshold': threshold})
        metrics = evaluate_split(model, data, threshold, device='cuda:0', prediction_cache=root/'cache/independent')
        assert metrics['sample_count'] == 1800
        # Existing paired-cache summarizer uses this filename for non-development splits.
        publish(root/'legacy_metrics.json', metrics)
        # Preserve each completed arm even if a later arm or summary fails.
        publish(durable/(arm + '_independent_metrics.json'), metrics)
        del model
        torch.cuda.empty_cache()
    publish(durable/'independent_inference_complete.json', {
        'state': 'independent_inference_complete', 'manifest_sha256': MANIFEST_SHA,
        'source_audit_sha256': AUDIT_SHA, 'thresholds_sha256': sha(durable/'thresholds.json'),
        'scratch': str(scratch), 'arms': ['A', 'B', 'C'], 'pairs': 360, 'variants_per_pair': 5})


if __name__ == '__main__':
    torch.set_num_threads(2)
    install_vectorized_ota()
    phase, study, scratch, durable = sys.argv[1:]
    study, scratch, durable = map(lambda p: Path(p).resolve(), (study, scratch, durable))
    marker = durable/(phase + '_launch.json')
    with marker.open('x') as f:
        json.dump({'pid': os.getpid(), 'pgid': os.getpgrp(), 'start_unix': time.time(),
                   'phase': phase, 'DO_NOT_RELAUNCH': True}, f, indent=2)
    {'validate': validate, 'independent': independent}[phase](study, scratch, durable)
