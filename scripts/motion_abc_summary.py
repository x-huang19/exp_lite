#!/usr/bin/env python
"""Pair-bootstrap frozen independent A/B/C caches by predeclared strata."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scripts.motion_abc_evaluate import AUDIT_SHA, MANIFEST_SHA, publish, sha
from scripts.motion_supervision_summary import compare
from scripts.trajectory_readout_results import paired_metrics


def table(rows):
    if not rows:
        return []
    rng = np.random.default_rng(20261026)
    result = []
    for field in rows[0]['control']:
        selected = [r for r in rows if r['control'][field] is not None and r['supervised'][field] is not None]
        if not selected:
            continue
        a = np.asarray([r['control'][field] for r in selected], dtype=float)
        b = np.asarray([r['supervised'][field] for r in selected], dtype=float)
        difference = b-a
        indices = rng.integers(0, len(difference), (10000, len(difference)))
        result.append({'metric': field, 'pairs': len(selected), 'control': float(a.mean()),
                       'supervised': float(b.mean()), 'delta': float(difference.mean()),
                       'ci95': np.quantile(difference[indices].mean(axis=1), [.025,.975]).tolist()})
    return result


def main(study, scratch, durable):
    marker = durable/'independent_inference_complete.json'
    complete = json.loads(marker.read_text())
    assert complete['state'] == 'independent_inference_complete'
    assert complete['manifest_sha256'] == MANIFEST_SHA and complete['source_audit_sha256'] == AUDIT_SHA
    assert sha(durable/'thresholds.json') == complete['thresholds_sha256']
    audit = json.loads((study/'independent_20261113/source_audit.json').read_text())
    assert sha(study/'independent_20261113/source_audit.json') == AUDIT_SHA
    source = {r['pair_id']: r for r in audit['rows'] if r['state'] == 'ok'}
    assert len(source) == 360
    thresholds = json.loads((durable/'thresholds.json').read_text())['arms']
    scenes = {}
    for arm in ('A','B','C'):
        value = json.loads((scratch/arm/'evaluation/legacy_metrics.json').read_text())
        paired = paired_metrics(value)
        assert paired is not None
        scenes[arm] = {(x['pair_id'],x['variant']): x for x in paired['scenes']}
    groups = {'all': set(source)}
    for dimension, labels in [('movement', ('stable','small','more_motion')),
                              ('background', ('white','colored','nonstationary'))]:
        for label in labels:
            groups[f'{dimension}:{label}'] = {pid for pid, row in source.items() if row[dimension] == label}
    assert sum(len(groups[f'movement:{x}']) for x in ('stable','small','more_motion')) == 360
    raw = {name: {arm: Counter() for arm in ('A','B','C')} for name in groups}
    for arm in ('A','B','C'):
        paths = sorted((scratch/arm/'evaluation/cache/independent').glob('*.pt'))
        assert len(paths) == 450
        seen = set()
        for path in paths:
            batch = torch.load(path, map_location='cpu')
            for i, meta in enumerate(batch['metadata']):
                pid, variant = meta['pair_id'], meta['variant']
                assert pid in source and (pid,variant) not in seen
                seen.add((pid,variant))
                negative = (batch['ground_truth'][i,0] <= .5) & (batch['valid_mask'][i,0] > .5)
                pred = batch['seg'][i,0].sigmoid() > thresholds[arm]['threshold']
                fp, n = int((pred & negative).sum()), int(negative.sum())
                for name in ('all', f"movement:{source[pid]['movement']}", f"background:{source[pid]['background']}"):
                    item = raw[name][arm]
                    item['negative_fp'] += fp; item['negative_pixels'] += n
                    if variant == 'H0':
                        item['h0_fp'] += fp; item['h0_negative_pixels'] += n
                        item['h0_scenes'] += 1; item['h0_scene_alarms'] += int(fp > 0)
        assert len(seen) == 1800
    comparisons = {}
    for first, second in (('A','B'),('A','C'),('B','C')):
        pair = scratch/f'compare_{first}_{second}'
        for alias, arm in (('control',first),('supervised',second)):
            parent = pair/alias
            parent.mkdir(parents=True)
            (parent/'evaluation').symlink_to(scratch/arm/'evaluation', target_is_directory=True)
        data = compare(pair, 'independent', expected=360)
        rows = data['pairs']
        assert {r['pair_id'] for r in rows} == set(source)
        for row in rows:
            pid = row['pair_id']
            for alias, arm in (('control',first),('supervised',second)):
                clear = scenes[arm][pid,'A']; near = scenes[arm][pid,'C']
                row[alias]['clear_all_line_recall'] = (1-clear['unmatched_line_frame_ratio'] if clear['unmatched_line_frame_ratio'] is not None else None)
                row[alias]['weak_neighbor_merge'] = near['weak_strong_neighbor_merge_ratio']
                row[alias]['weak_neighbor_mismatch'] = near['weak_strong_neighbor_mismatch_ratio']
        comparisons[f'{first}_to_{second}'] = {
            name: {'pairs':len(ids), 'table':table([r for r in rows if r['pair_id'] in ids])}
            for name, ids in groups.items()}
        comparisons[f'{first}_to_{second}']['per_pair'] = rows
    output = {'state':'complete', 'pairs':360, 'thresholds':thresholds,
              'manifest_sha256':MANIFEST_SHA, 'source_audit_sha256':AUDIT_SHA,
              'comparisons':comparisons, 'pooled_negative_counts':raw,
              'definition':'pair-weighted metrics and 10000 paired mother-scene bootstrap draws; delta is second minus first',
              'clear_all_line_recall':'all line-frames in clear A scenes; not target-only',
              'far':'all A/B/C/D/H0 valid label-negative pixels; H0 reported separately',
              'localization':'weak MAE conditional on both arms matching the same weak frame',
              'limitations':'independent synthetic cohort; 2 Hz matching tolerance and ambiguity proxy do not prove physical source purity'}
    publish(durable/'summary.json', output)


if __name__ == '__main__':
    torch.set_num_threads(2)
    main(*(Path(x).resolve() for x in sys.argv[1:]))
