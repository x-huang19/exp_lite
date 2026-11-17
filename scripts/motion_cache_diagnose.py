#!/usr/bin/env python
"""Exploratory frozen-cache diagnosis; never run a model or select a threshold."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.stats import spearmanr
import torch
from scripts.motion_abc_evaluate import AUDIT_SHA, MANIFEST_SHA, publish, sha
from src.loss.trajectory_correlation_loss import is_target_track
from src.metrics.paired_scene_evaluator import _match, _runs


def weak_class(score, threshold, frequency, origin, truth, target):
    """Exhaustive categories under the existing run-peak/one-to-one matcher."""
    predictions = [dict(p, center=p['center']+origin) for p in _runs(score, threshold)]
    assignment = _match(truth, predictions, 2.)
    if target in assignment:
        return 'matched'
    near = any(abs(p['center']-frequency) <= 2. for p in predictions)
    if near:
        return 'candidate_assigned_elsewhere'
    bins = torch.arange(score.numel()) + origin
    if bool((score[(bins-frequency).abs() <= 2.] > threshold).any()):
        return 'near_pixel_run_peak_outside'
    return 'no_above_threshold_near_pixel'


def main(study, cache, output):
    manifest = study/'independent_20261113/manifest.json'
    audit_path = study/'independent_20261113/source_audit.json'
    previous = study/'abc_independent_evaluation_20261115/summary.json'
    assert sha(manifest) == MANIFEST_SHA and sha(audit_path) == AUDIT_SHA
    assert sha(previous) == '86d6dfe7856daf9bba022d8dfdfa1d25ebd751088b65848edc24e6cf04eb45d7'
    audit = json.loads(audit_path.read_text())
    source = {r['pair_id']:r for r in audit['rows'] if r['state']=='ok'}
    prior = json.loads(previous.read_text())
    threshold = prior['thresholds']['C']['threshold']
    assert threshold == .7812 and len(source) == 360
    expected = {r['pair_id']:r['supervised']['weak_recall'] for r in prior['comparisons']['A_to_C']['per_pair']}
    weak = defaultdict(Counter)
    weak_pair = defaultdict(Counter)
    bg_freq = {kind:{'fp':np.zeros(256,dtype=np.int64), 'neg':np.zeros(256,dtype=np.int64),
                     'input_sum':np.zeros(256), 'scenes':0, 'correlations':[]} for kind in ('white','colored','nonstationary')}
    seen = set()
    paths = sorted(cache.glob('*.pt'))
    assert len(paths) == 450
    for path in paths:
        batch = torch.load(path, map_location='cpu')
        for i, meta in enumerate(batch['metadata']):
            pid, variant = meta['pair_id'], meta['variant']
            assert pid in source and (pid,variant) not in seen
            seen.add((pid,variant))
            background = source[pid]['background']
            scores = batch['seg'][i,0].sigmoid()
            if variant == 'H0':
                valid = batch['valid_mask'][i,0] > .5
                assert not bool((batch['ground_truth'][i,0] > .5).any())
                fp = (scores > threshold) & valid
                row = bg_freq[background]
                row['fp'] += fp.sum(dim=0).numpy()
                row['neg'] += valid.sum(dim=0).numpy()
                input_freq = batch['network_input'][i,0].mean(dim=0).numpy()
                row['input_sum'] += input_freq
                row['scenes'] += 1
                if fp.any():
                    correlation = float(spearmanr(input_freq, fp.float().mean(dim=0).numpy())[0])
                    if np.isfinite(correlation): row['correlations'].append(correlation)
            if variant not in ('B','C'):
                continue
            target = next(t for t in meta['line_tracks'] if is_target_track(t,meta))
            for frame in np.flatnonzero(target['weak']):
                active = [t for t in meta['line_tracks'] if t['active'][frame] and not t['unknown'][frame] and not t['boundary'][frame]]
                ti = next((j for j,t in enumerate(active) if is_target_track(t,meta)),None)
                if ti is None: continue
                frequency = float(target['f_emit_hz'][frame])
                truth = [float(t['f_emit_hz'][frame]) for t in active]
                category = weak_class(scores[frame], threshold, frequency, float(meta.get('frequency_origin_hz',0.)), truth, ti)
                for group in ('all', f'background:{background}', f'variant:{variant}'):
                    weak[group][category] += 1
                weak_pair[pid][category] += 1
    assert len(seen) == 1800 and len(weak_pair) == 360
    for pid, counts in weak_pair.items():
        assert abs(counts['matched']/sum(counts.values()) - expected[pid]) < 1e-12, pid
    background = {}
    for kind, x in bg_freq.items():
        prior_count = prior['pooled_negative_counts'][f'background:{kind}']['C']
        assert int(x['fp'].sum()) == prior_count['h0_fp'] and int(x['neg'].sum()) == prior_count['h0_negative_pixels']
        bands = {}
        for lo,hi in ((0,32),(32,64),(64,128),(128,256)):
            bands[f'{lo}-{hi-1}'] = {'false_positives':int(x['fp'][lo:hi].sum()), 'negative_pixels':int(x['neg'][lo:hi].sum())}
        corr = x['correlations']
        background[kind] = {'scenes':x['scenes'], 'h0_false_positives':int(x['fp'].sum()),
            'h0_negative_pixels':int(x['neg'].sum()), 'bands':bands,
            'per_scene_frequency_rank_corr_median':float(np.median(corr)) if corr else None,
            'rank_corr_scenes':len(corr), 'fp_by_frequency':x['fp'].tolist(), 'neg_by_frequency':x['neg'].tolist(),
            'mean_input_by_frequency':(x['input_sum']/x['scenes']).tolist()}
    publish(output, {'state':'complete', 'posthoc':True, 'new_forwards':0,
        'threshold':threshold, 'manifest_sha256':MANIFEST_SHA, 'source_audit_sha256':AUDIT_SHA,
        'weak':dict(weak), 'h0_background':background,
        'limits':'frame-pooled descriptive counts, not independent observations; within-scene rank correlation is observational; input is raw cached network input, not estimated source SNR'})


if __name__ == '__main__':
    torch.set_num_threads(2)
    main(*(Path(x).resolve() for x in sys.argv[1:]))
