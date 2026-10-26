#!/usr/bin/env python
"""Reuse terminal metrics, recover the missing FAR denominator, export identities."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.trajectory_feasibility_audit import digest, pair_summary, write_json
from scripts.v4_mainline_evaluate import evaluation_dataset
from src.data.preprocess.line_scene import generate_stateful_track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--followup', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    final = args.output/'historical_summary.json'
    if final.exists():
        raise FileExistsError('reuse completed historical summary')
    audit = json.loads((args.output/'audit.json').read_text())
    denominator_path = args.output/'test_denominator.json'
    if denominator_path.exists():
        denominator = json.loads(denominator_path.read_text())
    else:
        cfg = OmegaConf.load(audit['models']['A2']['identity']['config'])
        assert not cfg.data.dataset.time_masking
        dataset = evaluation_dataset(cfg,'test')
        # Only D has invalid boundary pixels in this frozen v4 distribution.
        # Labels/valid masks are regenerated; model predictions are never run.
        ignored = 0
        for i in range(3,len(dataset),5):
            sample = dataset[i]
            assert sample.metadata['variant'] == 'D'
            assert not np.asarray(sample.metadata['unknown_mask']).any()
            ignored += int((sample.valid_mask <= 0).sum())
        denominator = {'samples': len(dataset), 'pixels': len(dataset)*256*256,
                       'invalid_boundary_pixels': ignored, 'regenerated_D_labels': len(dataset)//5,
                       'new_model_forwards': 0, 'simulation': 'legacy_v4',
                       'manifest_sha256': digest(args.original/'data/manifest.json')}
        write_json(denominator_path, denominator)
    # Golden equivalence to the pre-edit track source, not a reimplementation.
    old_path = args.output/'pre_edit/line_scene.py'
    spec = importlib.util.spec_from_file_location('old_line_scene',old_path)
    old = importlib.util.module_from_spec(spec); sys.modules[spec.name] = old; spec.loader.exec_module(old)
    for seed in range(20):
        options = dict(n_frames=256,start_frequency=100.,frequency_bounds=(2.,254.),
                       track_type='local_bump',variation_range=(1.,3.))
        before = old.generate_stateful_track(rng=np.random.default_rng(seed),**options)
        after = generate_stateful_track(rng=np.random.default_rng(seed),local_bump_version='legacy_v4',**options)
        assert np.array_equal(before,after)
    results = {'denominator': denominator, 'legacy_bump_bitwise_regression_seeds': list(range(20)),
               'no_corr': {'state': 'not_found', 'searched': [str(args.original),str(args.followup)],
                           'replacement_launched': False}, 'models': {}}
    for name in ('A2','A2-S'):
        root = args.original/f'V4_MAINLINE_{name}_seed42'
        metrics_path = args.followup/root.name/'eval/last/metrics.json'
        metrics = json.loads(metrics_path.read_text())
        original = json.loads((root/'eval/last/metrics.json').read_text())
        assert metrics['paired_scene'] == original['paired_scene']
        assert metrics['overall']['false_positive'] == original['overall']['false_positive']
        negative = denominator['pixels'] - denominator['invalid_boundary_pixels'] - metrics['overall']['positive_count']
        export = args.output/'frozen_models'/name
        export.mkdir(parents=True,exist_ok=True)
        identity = audit['models'][name]['identity']
        shutil.copyfile(identity['config'],export/'config_final.yaml')
        for filename in ('threshold.json','cost.json'):
            shutil.copyfile(root/'eval/last'/filename,export/filename)
        shutil.copyfile(metrics_path,export/'metrics.json')
        write_json(export/'checkpoint.json',identity)
        status = json.loads((root/'status.json').read_text())
        results['models'][name] = {
            'identity': identity, 'threshold': audit['models'][name]['threshold'],
            'metrics_source': str(metrics_path), 'metrics_sha256': digest(metrics_path),
            'pair_summary': pair_summary(metrics['paired_scene']['scenes']),
            'pooled': metrics['paired_scene']['overall'], 'by_variant': metrics['paired_scene']['by_variant'],
            'by_condition': metrics['paired_scene']['by_condition'],
            'test_false_pixels': metrics['overall']['false_positive'], 'test_background_pixels': negative,
            'test_far': metrics['overall']['false_positive']/negative,
            'h0_sample_far': metrics['overall']['h0_sample_far'], 'h0_samples': metrics['overall']['h0_sample_count'],
            'training_seconds': status['training_seconds']}
    write_json(final,results)
    for name,result in results['models'].items():
        print(name, result['pair_summary']['mean'], 'test FAR',result['test_far'],flush=True)


if __name__ == '__main__':
    main()
