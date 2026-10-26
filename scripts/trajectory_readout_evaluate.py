#!/usr/bin/env python
"""Frozen last-checkpoint evaluation using the existing v4 evaluator, with caches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from omegaconf import OmegaConf
from scripts.v4_mainline_evaluate import calibrate, evaluate_split, evaluation_dataset
from scripts.trajlg_evaluate_checkpoint import load_model
from src.experiments.run_artifacts import write_json_atomic


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--arm', choices=['along', 'fixed'], required=True)
    parser.add_argument('--legacy-config', type=Path, help='old-distribution regression with the already frozen threshold')
    args = parser.parse_args()
    torch.set_num_threads(2)
    run = args.cohort / args.arm
    out = args.cohort / 'evaluation_20261024' / args.arm
    out.mkdir(parents=True, exist_ok=True)
    destination = out / ('legacy_metrics.json' if args.legacy_config else 'metrics.json')
    if destination.exists():
        raise FileExistsError('completed evaluation exists; reuse it')
    status = json.loads((run / 'status.json').read_text())
    assert status['state'] == 'training_complete'
    version = run / 'lightning_logs/version_0'
    config = version / 'config_final.yaml'
    checkpoint = version / 'checkpoints/last.ckpt'
    state = torch.load(checkpoint, map_location='cpu')
    assert (state['epoch'], state['global_step']) == (26, 36450)
    del state
    cfg = OmegaConf.load(config)
    protocol = json.loads((args.cohort / 'protocol.json').read_text())
    for split in ['validation', 'test']:
        spec = protocol['data_splits'][split]
        assert digest(spec['path']) == spec['sha256']
    write_json_atomic(str(out / ('legacy_identity.json' if args.legacy_config else 'identity.json')), {
        'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint),
        'config': str(config), 'config_sha256': digest(config),
        'epoch': 26, 'global_step': 36450, 'pid': os.getpid(), 'pgid': os.getpgrp(),
        'source': str(ROOT), 'start_unix': time.time(), 'DO_NOT_RELAUNCH': True,
        'precision': 'float32 evaluation, existing v4 rule', 'protocol': protocol})
    model = load_model(cfg, str(checkpoint), 'cuda:0')
    threshold_file = out / 'threshold.json'
    if args.legacy_config:
        threshold = json.loads(threshold_file.read_text())['threshold']
        legacy_cfg = OmegaConf.load(args.legacy_config)
        result = evaluate_split(model, evaluation_dataset(legacy_cfg, 'test'), threshold,
                                prediction_cache=out / 'cache/legacy_test')
        result.update(threshold=threshold, legacy_data_config_sha256=digest(args.legacy_config),
                      interpretation='old-distribution regression only; same frozen new validation threshold')
        write_json_atomic(str(destination), result)
        print(f'{args.arm}: legacy test complete', flush=True)
        return
    if threshold_file.exists():
        threshold = json.loads(threshold_file.read_text())['threshold']
    else:
        threshold, calibration = calibrate(model, evaluation_dataset(cfg, 'validation'),
                                         'cuda:0', out / 'cache/validation')
        write_json_atomic(str(threshold_file), {'threshold': threshold, **calibration})
    print(f'{args.arm}: frozen validation threshold={threshold}', flush=True)
    for split, filename in [('validation', 'validation.json'), ('test', 'metrics.json')]:
        if (out / filename).exists():
            continue
        result = evaluate_split(model, evaluation_dataset(cfg, split), threshold,
                                prediction_cache=out / 'cache' / split)
        result['threshold'] = threshold
        write_json_atomic(str(out / filename), result)
        print(f'{args.arm}: {split} complete', flush=True)
    write_json_atomic(str(out / 'complete.json'), {'state': 'evaluation_complete', 'end_unix': time.time()})


if __name__ == '__main__':
    main()
