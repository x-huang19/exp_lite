#!/usr/bin/env python
"""One pair-level Lpos comparison from terminal predictions; no model forwards."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from scripts.trajectory_readout_results import mean, ratio, paired_metrics, weak_outcomes
from src.experiments.run_artifacts import write_json_atomic
from src.loss.bi_eg_pglg_loss import local_frequency_masks
from src.loss.trajectory_correlation_loss import is_target_track, target_track
from src.metrics.paired_scene_evaluator import _runs


def interval(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return {'pairs': 0, 'mean': None, 'ci95': None}
    rng = np.random.default_rng(20261026)
    boot = values[rng.integers(0, len(values), (10000, len(values)))].mean(1)
    return {'pairs': len(values), 'mean': float(values.mean()),
            'ci95': np.quantile(boot, [.025, .975]).tolist()}


def summarize(run, split='test'):
    protocol = json.loads((run/'protocol.json').read_text())
    old = Path(protocol['baseline_evaluation'])
    locations = {'baseline': old, 'position': run/'evaluation'}
    thresholds = {a: json.loads((path/'threshold.json').read_text())['threshold'] for a, path in locations.items()}
    filename = 'metrics.json' if split == 'test' else 'legacy_metrics.json'
    scenes = {a: {(s['pair_id'], s['variant']): s for s in paired_metrics(json.loads((path/filename).read_text()))['scenes']}
              for a, path in locations.items()}
    pairs, frames, totals = {}, {}, {a: dict(fp=0, negative_pixels=0, H0_fp=0, H0_pixels=0, H0_alarms=0, H0_scenes=0) for a in locations}
    samples = []
    coverage = {'B': {'weak_frames': 0, 'covered': 0, 'annotated_weak': 0},
                'C': {'weak_frames': 0, 'covered': 0, 'annotated_weak': 0}}
    for path in sorted((old/'cache'/split).glob('*.pt')):
        batches = {a: torch.load(root/'cache'/split/path.name, map_location='cpu') for a, root in locations.items()}
        for key in ['network_input', 'ground_truth', 'valid_mask']:
            assert torch.equal(batches['baseline'][key], batches['position'][key]), (path, key)
        rows = local_frequency_masks(batches['baseline']['ground_truth'], batches['baseline']['valid_mask'],
                                    batches['baseline']['metadata'])
        for i, meta in enumerate(batches['baseline']['metadata']):
            assert meta['sample_id'] == batches['position']['metadata'][i]['sample_id']
            assert float(meta.get('frequency_resolution_hz', 1.)) == 1.
            samples.append(meta['sample_id'])
            pid, variant = meta['pair_id'], meta['variant']
            pair = pairs.setdefault(pid, {'pair_id': pid})
            ti = next((i for i, tr in enumerate(meta['line_tracks']) if is_target_track(tr, meta)), None)
            applicable = rows[i]['masks'][ti] if ti is not None else None
            for arm, batch in batches.items():
                score = batch['seg'][i, 0]
                binary = score.sigmoid() > thresholds[arm]
                valid = batch['valid_mask'][i, 0] > .5
                negative = (batch['ground_truth'][i, 0] <= .5) & valid
                t = totals[arm]
                t['fp'] += int((binary & negative).sum()); t['negative_pixels'] += int(negative.sum())
                if variant == 'H0':
                    t['H0_fp'] += int((binary & negative).sum()); t['H0_pixels'] += int(negative.sum())
                    t['H0_alarms'] += int((binary & valid).any()); t['H0_scenes'] += 1
                if variant not in ['B', 'C']:
                    continue
                outcomes = weak_outcomes(score, meta, thresholds[arm])
                for row in outcomes:
                    row['covered'] = bool(applicable[row['frame']])
                reference = scenes[arm][(pid, variant)]
                assert len(outcomes) == reference['weak_frames']
                assert sum(r['hit'] for r in outcomes) == reference['weak_hits']
                frames[(pid, variant, arm)] = outcomes
                if arm == 'baseline':
                    coverage[variant]['weak_frames'] += len(outcomes)
                    coverage[variant]['covered'] += sum(r['covered'] for r in outcomes)
                    coverage[variant]['annotated_weak'] += int(np.asarray(target_track(meta)['weak']).sum())
    assert len(samples) == 600 and len(pairs) == 120
    if split == 'test':
        manifest = [json.loads(line)['sample_id'] for line in Path(protocol['data_splits']['test']['path']).read_text().splitlines()]
        assert samples == manifest
    for pid, pair in pairs.items():
        for arm in locations:
            rows = frames[(pid, 'B', arm)]+frames[(pid, 'C', arm)]
            common, common_width = [], []
            common_by_coverage = {True: [], False: []}
            for variant in ['B', 'C']:
                own, other = frames[(pid, variant, arm)], frames[(pid, variant, 'position' if arm == 'baseline' else 'baseline')]
                assert [r['frame'] for r in own] == [r['frame'] for r in other]
                common += [r['error'] for r, o in zip(own, other) if r['hit'] and o['hit']]
                common_width += [r['width'] for r, o in zip(own, other) if r['hit'] and o['hit']]
                for r, o in zip(own, other):
                    if r['hit'] and o['hit']:
                        common_by_coverage[r['covered']].append(r['error'])
            c, d = scenes[arm][(pid, 'C')], scenes[arm][(pid, 'D')]
            active = [scenes[arm][(pid, v)] for v in ['A', 'B', 'C', 'D']]
            row = {'weak_recall': mean([r['hit'] for r in rows]),
                   'B_weak_recall': mean([r['hit'] for r in frames[(pid, 'B', arm)]]),
                   'C_weak_recall': mean([r['hit'] for r in frames[(pid, 'C', arm)]]),
                   'weak_unmatched': 1-mean([r['hit'] for r in rows]),
                   'all_line_unmatched': ratio(sum(s['unmatched_line_frames'] for s in active), sum(s['line_frames'] for s in active)),
                   'common_weak_mae_hz': mean(common), 'own_weak_mae_hz': mean([r['error'] for r in rows]),
                   'common_weak_width_bins': mean(common_width),
                   'weak_width_bins': mean([r['width'] for r in rows]),
                   'C_neighbor_retention': ratio(c['strong_neighbor_hits'], c['strong_neighbor_frames']),
                   'C_weak_neighbor_retention': mean([r['neighbor_hit'] for r in frames[(pid, 'C', arm)]]),
                   'C_both_hit': mean([r['both_hit'] for r in frames[(pid, 'C', arm)]]),
                   'C_interference_proxy': c['weak_strong_neighbor_mismatch_ratio'],
                   'D_false_fill': d['off_false_fill_ratio']}
            for name, value in [('covered', True), ('skipped', False)]:
                selected = [r for r in rows if r['covered'] == value]
                row[name+'_weak_recall'] = mean([r['hit'] for r in selected])
                row[name+'_fraction'] = len(selected)/len(rows)
                row[name+'_overall_recall_contribution'] = sum(r['hit'] for r in selected)/len(rows)
                row[name+'_weak_mae_hz'] = mean([r['error'] for r in selected])
                row[name+'_common_weak_mae_hz'] = mean(common_by_coverage[value])
                for variant in ['B', 'C']:
                    seq = frames[(pid, variant, arm)]
                    selected_v = [r for r in seq if r['covered'] == value]
                    row[variant+'_'+name+'_recall'] = mean([r['hit'] for r in selected_v])
                    row[variant+'_'+name+'_fraction'] = len(selected_v)/len(seq)
            pair[arm] = row
        pair['weak_recall_delta'] = pair['position']['weak_recall']-pair['baseline']['weak_recall']
    table = []
    for metric in next(iter(pairs.values()))['baseline']:
        a = [p['baseline'][metric] for p in pairs.values()]
        b = [p['position'][metric] for p in pairs.values()]
        delta = [y-x for x, y in zip(a, b) if x is not None and y is not None]
        table.append({'metric': metric, 'baseline': mean(a), 'position': mean(b),
                      'baseline_pairs': sum(v is not None for v in a), 'position_pairs': sum(v is not None for v in b),
                      'delta': interval(delta)})
    for arm, t in totals.items():
        t['background_FAR'] = t['fp']/t['negative_pixels']
        t['H0_scene_FAR'] = t['H0_alarms']/t['H0_scenes']
        t['H0_pixel_FAR'] = t['H0_fp']/t['H0_pixels']
    for c in coverage.values():
        c['coverage'] = c['covered']/c['weak_frames']
        c['skipped'] = c['weak_frames']-c['covered']
    frame_totals = {arm: {variant: {'weak_frames': sum(len(frames[(pid, variant, arm)]) for pid in pairs),
                                  'weak_hits': sum(sum(r['hit'] for r in frames[(pid, variant, arm)]) for pid in pairs)}
                         for variant in ['B', 'C']} for arm in locations}
    return {'result_schema': 2, 'split': split, 'thresholds': thresholds, 'pairs': list(pairs.values()), 'table': table,
            'frame_totals': frame_totals,
            'totals': totals, 'weak_mask_coverage': coverage, 'samples_verified': len(samples),
            'new_model_forwards': 0, 'tolerance_hz': 2., 'interpretation': 'development evidence; equal pair weight; conditional MAE excludes unmatched; common MAE uses exact intersection',
            'bootstrap': 'pair_id resampling, 10000, seed20261026, percentile95%; one training seed'}


def plot(run, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pairs = result['pairs']
    chosen = [max(pairs, key=lambda p: p['weak_recall_delta']), min(pairs, key=lambda p: p['weak_recall_delta'])]
    same = next((p for p in pairs if p['weak_recall_delta'] == 0), None)
    if same:
        chosen.append(same)
    chosen = list({p['pair_id']: p for p in chosen}.values())
    ids = {p['pair_id'] for p in chosen}
    protocol = json.loads((run/'protocol.json').read_text())
    samples = {}
    for arm, root in [('baseline', Path(protocol['baseline_evaluation'])), ('position', run/'evaluation')]:
        for path in sorted((root/'cache/test').glob('*.pt')):
            batch = torch.load(path, map_location='cpu')
            for i, meta in enumerate(batch['metadata']):
                if meta['pair_id'] in ids and meta['variant'] in ['B', 'C', 'D']:
                    samples[(arm, meta['pair_id'], meta['variant'])] = (batch['network_input'][i, 0].numpy(), batch['seg'][i, 0].sigmoid().numpy(), meta)
    out = run/'results/figures'; out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(str(out/'selection.json'), {'rule': protocol['figures'], 'pairs': chosen})
    for number, pair in enumerate(chosen):
        fig, axes = plt.subplots(3, 3, figsize=(12, 8))
        for row, variant in enumerate(['B', 'C', 'D']):
            x, _, meta = samples[('baseline', pair['pair_id'], variant)]
            target = target_track(meta)
            event = np.flatnonzero(target['true_off' if variant == 'D' else 'weak'])
            lo, hi = max(0, int(event[0])-8), min(256, int(event[-1])+9)
            frequency = np.asarray(target['f_emit_hz']); origin = float(meta.get('frequency_origin_hz', 0.))
            left, right = max(0, int(frequency[lo:hi].min()-origin)-12), min(256, int(frequency[lo:hi].max()-origin)+13)
            for col, arm in enumerate(['input', 'baseline', 'position']):
                image = x if arm == 'input' else samples[(arm, pair['pair_id'], variant)][1]
                ax = axes[row, col]
                ax.imshow(image[lo:hi, left:right], origin='lower', aspect='auto', extent=[left+origin-.5, right+origin-.5, lo-.5, hi-.5], cmap='viridis', **({} if arm == 'input' else {'vmin': 0, 'vmax': 1}))
                if arm != 'input':
                    binary = image[lo:hi, left:right] > result['thresholds'][arm]
                    if binary.any() and not binary.all():
                        ax.contour(np.arange(left, right)+origin, np.arange(lo, hi), binary, levels=[.5], colors='red', linewidths=.7)
                    peaks = [(candidate['center']+origin, t) for t in range(lo, hi)
                             for candidate in _runs(torch.from_numpy(image[t]), result['thresholds'][arm])
                             if left <= candidate['center'] < right]
                    if peaks:
                        ax.scatter(*zip(*peaks), marker='x', s=12, c='black', linewidths=.7)
                for track in meta['line_tracks']:
                    f = np.asarray(track['f_emit_hz'])[lo:hi]; active = np.asarray(track['active'])[lo:hi]
                    color = 'cyan' if is_target_track(track, meta) else 'orange' if track.get('role') == 'background_neighbor' else 'gray'
                    ax.plot(np.where(active, f, np.nan), np.arange(lo, hi), color=color, lw=.8)
                    if is_target_track(track, meta):
                        ax.plot(np.where(~active, f, np.nan), np.arange(lo, hi), color='magenta', ls='--', lw=.8)
                ax.axhspan(event[0]-.5, event[-1]+.5, color='white', alpha=.1)
                ax.set(xlim=(left+origin-.5, right+origin-.5), ylim=(lo-.5, hi-.5), title=f'{variant} / {arm}', xlabel='Hz', ylabel='frame')
        fig.suptitle(f"{pair['pair_id']} | weak recall delta={pair['weak_recall_delta']:+.3f}\ncyan=target; orange=neighbor; magenta=true off; red=frozen threshold; black x=final peaks")
        fig.tight_layout(); fig.savefig(out/f'pair_{number+1}.png', dpi=150); plt.close(fig)


def main(run):
    assert (run/'evaluation/complete.json').exists(), 'terminal evaluation required'
    out = run/'results'; out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():
        raise FileExistsError('completed analysis exists; reuse it')
    for split, filename in [('test', 'core_results.json'), ('legacy_test', 'legacy_results.json')]:
        path = out/filename
        saved = json.loads(path.read_text()) if path.exists() else None
        if saved is not None and saved.get('result_schema') != 2:
            path.rename(path.with_suffix('.v1.json'))
            saved = None
        value = saved if saved is not None else summarize(run, split)
        if saved is None:
            write_json_atomic(str(path), value)
        if split == 'test':
            result = value
    with (out/'core_table.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=['metric', 'baseline', 'position', 'baseline_pairs', 'position_pairs', 'delta', 'ci95_low', 'ci95_high'])
        writer.writeheader()
        for row in result['table']:
            flat = dict(row); delta = flat.pop('delta')
            flat.update(delta=delta['mean'], ci95_low=delta['ci95'][0] if delta['ci95'] else None,
                        ci95_high=delta['ci95'][1] if delta['ci95'] else None)
            writer.writerow(flat)
    plot(run, result)
    write_json_atomic(str(out/'complete.json'), {'state': 'analysis_complete', 'new_forwards': 0})
    print(json.dumps({'table': result['table'], 'totals': result['totals'], 'coverage': result['weak_mask_coverage']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--temporal-only', action='store_true',
                        help='CPU cache-only temporal supplement; requires completed original evaluation')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.temporal_only:
        import os
        from scripts.trajectory_temporal_cache import analyze, compare
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise RuntimeError('temporal supplement requires CUDA_VISIBLE_DEVICES=')
        run = args.run_dir.resolve()
        assert (run/'evaluation/complete.json').exists(), 'wait for original evaluation'
        baseline = Path(json.loads((run/'protocol.json').read_text())['baseline_evaluation'])
        baseline_output = baseline.parent/'temporal_diagnostics_20261028'
        treatment_output = run/'temporal_diagnostics_20261028'
        analyze(baseline, baseline_output)
        analyze(run/'evaluation', treatment_output)
        compare(baseline_output, treatment_output, treatment_output/'paired.json')
    else:
        main(args.run_dir.resolve())
