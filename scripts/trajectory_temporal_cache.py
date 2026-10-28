#!/usr/bin/env python
"""CPU cache-only temporal supplement; never loads a model or recalibrates."""
import argparse
from collections import defaultdict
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
from scripts.trajectory_readout_results import paired_metrics
from scripts.trajectory_position_results import interval
from src.metrics.line_temporal_diagnostics import motion_geometry, temporal_scene
from src.experiments.run_artifacts import write_json_atomic


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def analyze(evaluation, output, splits=('validation', 'test', 'legacy_test')):
    started = time.monotonic()
    if not (evaluation/'complete.json').exists():
        raise FileNotFoundError('original evaluation not complete; wait, never create predictions here')
    output.mkdir(parents=True, exist_ok=True)
    threshold_file = evaluation/'threshold.json'
    threshold = json.loads(threshold_file.read_text())['threshold']
    for split in splits:
        destination = output/f'{split}.json'
        if destination.exists():
            saved = json.loads(destination.read_text())
            assert saved['schema'] == 1 and saved['evaluation'] == str(evaluation)
            assert saved['threshold_sha256'] == hashlib.sha256(threshold_file.read_bytes()).hexdigest()
            print(f'reuse {destination}', flush=True)
            continue
        begin = time.monotonic(); scenes = []; geometry = []; inputs = []
        metrics_file = {'validation': 'validation.json', 'test': 'metrics.json',
                        'legacy_test': 'legacy_metrics.json'}[split]
        reference = {s['scene_id']+':'+s['variant']: s for s in
                     paired_metrics(json.loads((evaluation/metrics_file).read_text()))['scenes']}
        files = sorted((evaluation/'cache'/split).glob('*.pt'))
        if not files:
            raise FileNotFoundError(f'no cache: {split}')
        for path in files:
            batch = torch.load(path, map_location='cpu')
            inputs.append({'file': path.name, 'bytes': path.stat().st_size})
            for i, meta in enumerate(batch['metadata']):
                assert meta['frequency_resolution_hz'] == 1. and meta['frame_shift_ms'] == 1000
                row = temporal_scene(batch['seg'][i, 0], meta, threshold)
                # H0 has no tracks and is absent from original paired summaries.
                if meta['line_tracks']:
                    old = reference[meta['sample_id']]
                    assert sum(t['active_frames'] for t in row['lines']) == old['line_frames']
                    assert sum(t['hits'] for t in row['lines']) == old['line_frames']-old['unmatched_line_frames']
                    assert (row['off_frames'], row['off_hits']) == (old['off_frames'], old['off_false_fill_frames'])
                scenes.append(row)
                if meta['variant'] in ('C', 'D'):
                    geometry.append({'pair_id': meta['pair_id'], 'variant': meta['variant'],
                                     'rows': motion_geometry(meta)})
            if len(inputs) % 50 == 0:
                print(f'{split}: {len(inputs)}/{len(files)} cache batches, {time.monotonic()-begin:.1f}s', flush=True)
        by_pair = defaultdict(list)
        for row in scenes:
            by_pair[row['pair_id']].append(row)
        pairs = []
        for pid, rows in by_pair.items():
            assert sorted(r['variant'] for r in rows) == ['A', 'B', 'C', 'D', 'H0']
            lines = [t for r in rows for t in r['lines'] if t['active_frames']]
            c = next(r for r in rows if r['variant'] == 'C')
            d = next(r for r in rows if r['variant'] == 'D')
            pairs.append({'pair_id': pid,
                          'line_coverage': mean([t['coverage'] for t in lines]),
                          'active_longest_miss_seconds': mean([t['longest_active_miss_seconds'] for t in lines]),
                          'target_coverage': mean([t['coverage'] for t in lines if t['target']]),
                          'target_longest_miss_seconds': mean([t['longest_active_miss_seconds'] for t in lines if t['target']]),
                          'both': c['both_hits']/c['both_frames'] if c['both_frames'] else None,
                          'both_confirmed': c['both_confirmed']/c['both_frames'] if c['both_frames'] else None,
                          'off_false_fill': d['off_hits']/d['off_frames'] if d['off_frames'] else None})
        groups = defaultdict(list)
        for pair in geometry:
            for r in pair['rows']:
                if r['queries']:
                    groups[(pair['variant'], r['event'], r['lag_seconds'])].append(r)
        geometry_table = []
        for (variant, event, lag), rows in groups.items():
            geometry_table.append({'variant': variant, 'event': event, 'lag_seconds': lag,
                                   'pairs': len(rows), 'queries': sum(r['queries'] for r in rows),
                                   **{k: {'pair_mean': mean([r[k] for r in rows]),
                                          'pairs': sum(r[k] is not None for r in rows)} for k in
                                      ['source_active', 'source_nonweak', 'abs_delta_hz', 'covered',
                                       'cross_cell', 'neighbor_in_search', 'overlap']}})
        value = {'schema': 1, 'evaluation': str(evaluation), 'split': split, 'threshold': threshold,
                 'threshold_sha256': hashlib.sha256(threshold_file.read_bytes()).hexdigest(),
                 'new_forwards': 0, 'seconds': time.monotonic()-begin, 'inputs': inputs,
                 'scenes': scenes, 'pairs': pairs, 'geometry': geometry, 'geometry_table': geometry_table,
                 'table': {k: interval([p[k] for p in pairs]) for k in pairs[0] if k != 'pair_id'},
                 'semantics': 'line mean within pair then equal pairs; gaps break at inactive/unknown/boundary; '
                              'off queries use latent location, not a real source line; geometry uses raw event frames '
                              'and triangular candidate support, not physical separability or learned weights'}
        write_json_atomic(str(destination), value)
        print(json.dumps({'split': split, 'seconds': value['seconds'], 'table': value['table']}), flush=True)
    print(f'total_seconds={time.monotonic()-started:.1f}', flush=True)


def plot_summary(output):
    """One compact plot from summaries only; no features or logits reread."""
    destination = output/'temporal_geometry.png'
    if destination.exists():
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for split in ('validation', 'test', 'legacy_test'):
        data = json.loads((output/f'{split}.json').read_text())
        rows = [r for r in data['geometry_table'] if r['variant'] == 'C' and r['event'] == 'weak']
        x = [r['lag_seconds'] for r in rows]
        for ax, key in zip(axes, ['abs_delta_hz', 'overlap', 'cross_cell']):
            ax.plot(x, [r[key]['pair_mean'] for r in rows], 'o-', label=split)
    for ax, title in zip(axes, ['Same-line displacement (Hz)', 'Shared offset support fraction', 'Crosses 2Hz feature cell']):
        ax.set(xlabel='Positive lag (seconds)', title=title)
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.suptitle('C weak queries: equal pair means; valid active sources only; geometry is not identity')
    fig.tight_layout(); fig.savefig(destination, dpi=150); plt.close(fig)


def compare(baseline, treatment, output):
    """Pair intervals from completed supplements; no cache IO or forward."""
    if output.exists():
        raise FileExistsError(output)
    result = {}
    for split in ('validation', 'test', 'legacy_test'):
        a = json.loads((baseline/f'{split}.json').read_text())
        b = json.loads((treatment/f'{split}.json').read_text())
        aa = {p['pair_id']: p for p in a['pairs']}; bb = {p['pair_id']: p for p in b['pairs']}
        assert aa.keys() == bb.keys()
        # Predictions must refer to the same line denominators, roles and physical samples.
        for x, y in zip(a['scenes'], b['scenes']):
            assert (x['sample_id'], x['off_frames'], x['both_frames']) == (y['sample_id'], y['off_frames'], y['both_frames'])
            assert [(t['component_id'], t['active_frames']) for t in x['lines']] == [(t['component_id'], t['active_frames']) for t in y['lines']]
        assert len(a['scenes']) == len(b['scenes'])
        result[split] = {k: {'baseline': a['table'][k], 'treatment': b['table'][k],
                            'paired_delta': interval([bb[p][k]-aa[p][k] for p in aa
                                                      if aa[p][k] is not None and bb[p][k] is not None])}
                         for k in a['table']}
    write_json_atomic(str(output), result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluation', type=Path); parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('set CUDA_VISIBLE_DEVICES= for this CPU-only reader')
    torch.set_num_threads(2)
    analyze(args.evaluation.resolve(), args.output.resolve())
    plot_summary(args.output.resolve())
