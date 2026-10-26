#!/usr/bin/env python
"""CPU-only, original test population geometry; reuse predictions, never train."""
import argparse
import csv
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

from scripts.trajectory_feasibility_audit import digest, write_json
from scripts.v4_mainline_evaluate import evaluation_dataset, neighbor_offset_classes
from src.loss.trajectory_correlation_loss import TrajectoryCorrelationLoss, target_track, TARGET_VERSION

LAGS = (-8, -4, -2, -1, 1, 2, 4, 8)


def distribution(values):
    values = [float(v) for v in values if v is not None]
    return {'pairs': len(values), 'mean': float(np.mean(values)) if values else None,
            'median': float(np.median(values)) if values else None,
            'p90': float(np.quantile(values, .9)) if values else None,
            'max': max(values) if values else None}


def describe_sample(sample, builder):
    meta = sample['metadata']
    track = target_track(meta)
    frequency = np.asarray(track['f_emit_hz'])
    active = np.asarray(track['active'], bool)
    event = np.asarray(track['true_off' if meta['variant'] == 'D' else 'weak'], bool)
    event_frames = np.flatnonzero(event)
    if not event_frames.size:
        raise ValueError(f"missing physical event: {meta['sample_id']}")
    tc, fc = sample['ground_truth'].shape[-2]//builder.stride_t, sample['ground_truth'].shape[-1]//builder.stride_f
    centers = builder.frame_centers(tc)
    event_cells = np.unique(event_frames // builder.stride_t)
    built = builder.build_targets([meta], sample['ground_truth'][None], sample['valid_mask'][None],
                                  return_audit=True)
    records = {r['lag']: r for r in built['audit_queries']}
    unknown = np.asarray(track.get('unknown', np.zeros_like(active)), bool)
    boundary = np.asarray(track.get('boundary', np.zeros_like(active)), bool)
    raw_valid = active & ~unknown & ~boundary & np.isfinite(frequency)
    by_lag = {}
    for li, lag in enumerate(builder.temporal_lags):
        source = event_frames + lag*builder.stride_t
        in_time = (source >= 0) & (source < len(frequency))
        q, s = event_frames[in_time], source[in_time]
        good = raw_valid[q] & raw_valid[s]
        delta = np.abs(frequency[s[good]] - frequency[q[good]])
        rec = records.get(lag)
        counts = {'event_cells': len(event_cells), 'candidate_cells': 0, 'positive': 0,
                  'null': 0, 'ignored': 0, 'label_and_ignore': 0, 'mixed': 0, 'unknown': 0,
                  'boundary': 0, 'collision': 0, 'invalid_mask': 0,
                  'source_cell_in_reader': 0, 'positive_with_neighbor': 0,
                  'support_overlap': 0, 'source_same_l3_cell': 0, 'source_same_input_bin': 0}
        center_delta = []
        if rec is not None:
            selected = np.flatnonzero(np.isin(rec['query_time'], event_cells))
            counts['candidate_cells'] = len(selected)
            for key in ('mixed', 'unknown', 'boundary', 'collision', 'invalid_mask'):
                counts[key] = int(rec[key][selected].sum())
            for index in selected:
                qt, st = int(rec['query_time'][index]), int(rec['source_time'][index])
                qf, sf = int(rec['query_frequency'][index]), int(rec['source_frequency'][index])
                pos = bool(built['positive'][0, li, qt, qf])
                null = bool(built['null'][0, li, qt, qf])
                ignored = bool(built['ignored'][0, li, qt, qf])
                counts['positive'] += int(pos)
                counts['null'] += int(null)
                counts['ignored'] += int(ignored)
                counts['label_and_ignore'] += int((pos or null) and ignored)
                counts['source_cell_in_reader'] += int(sf-qf in builder.frequency_offsets)
                center_delta.append(abs(float(rec['displacement_hz'][index])))
                neighbors = [tr for tr in meta['line_tracks'] if tr.get('role') == 'background_neighbor'
                             and tr['active'][centers[st]]]
                if pos and neighbors:
                    counts['positive_with_neighbor'] += 1
                    classes = neighbor_offset_classes(meta, builder, centers[qt], centers[st], qf, fc)
                    weights = built['targets'][0, li, qt, qf, :-1]
                    counts['support_overlap'] += int(any(weights[oi] > 0 for oi in classes))
                    neighbor_freq = np.asarray([tr['f_emit_hz'][centers[st]] for tr in neighbors])
                    counts['source_same_l3_cell'] += int(np.any(builder.frequency_cells(neighbor_freq, meta) == sf))
                    origin = float(meta.get('frequency_origin_hz', 0.))
                    counts['source_same_input_bin'] += int(np.any(np.floor(neighbor_freq-origin) ==
                                                                  np.floor(frequency[centers[st]]-origin)))
        by_lag[str(lag*builder.stride_t)] = {
            'counts': {k: int(v) for k, v in counts.items()},
            'raw_valid_weak_frames': int(len(delta)),
            'raw_abs_hz': delta.tolist(), 'coarse_center_abs_hz': center_delta,
            'raw_same_frequency_cell': (builder.frequency_cells(frequency[s[good]], meta) ==
                                        builder.frequency_cells(frequency[q[good]], meta)).tolist(),
        }
    bins = np.floor(frequency-float(meta.get('frequency_origin_hz', 0.))).astype(int)
    frames = event_frames[(bins[event_frames] >= 0) & (bins[event_frames] < sample['ground_truth'].shape[-1])]
    y = sample['ground_truth'][0].numpy()
    valid = sample['valid_mask'][0].numpy()
    return {'variant': meta['variant'], 'event_frames': event_frames.tolist(),
            'event_start_phase_mod4': int(event_frames[0] % builder.stride_t),
            'event_duration': int(len(event_frames)), 'event_coarse_cells': int(len(event_cells)),
            'pure_off_coarse_cells': int((~active.reshape(tc, builder.stride_t).any(1))[event_cells].sum()),
            'event_valid_negative_frames': int(((y[frames, bins[frames]] == 0) & (valid[frames, bins[frames]] > 0)).sum()),
            'by_raw_lag': by_lag}


def ratio_for_pair(pair, variant, numerator, denominator='event_cells', raw_lags=None):
    rows = pair['variants'][variant]['by_raw_lag']
    chosen = [r['counts'] for lag, r in rows.items() if raw_lags is None or int(lag) in raw_lags]
    den = sum(row[denominator] for row in chosen)
    return sum(row[numerator] for row in chosen)/den if den else None


def aggregate(pairs, historical):
    groups = {'all': pairs}
    for kind in sorted({p['track_type'] for p in pairs}):
        groups[kind] = [p for p in pairs if p['track_type'] == kind]
    result = {}
    for kind, members in groups.items():
        data = {'pairs': len(members), 'by_raw_lag': {}, 'coverage': {}, 'detection': {}}
        # Signed lag detail is retained. The core table combines +/- within
        # each pair first; observations from a pair are never independent N.
        for lag_set in [(x,) for x in (-32,-16,-8,-4,4,8,16,32)] + [(-x,x) for x in (4,8,16,32)]:
            name = str(lag_set[0]) if len(lag_set) == 1 else f'abs{lag_set[1]}'
            values, maxima, moving, over1, over2, unchanged_cell = [], [], [], [], [], []
            for pair in members:
                rows = pair['variants']['B']['by_raw_lag']
                delta = [x for lag in lag_set for x in rows[str(lag)]['raw_abs_hz']]
                cells = [x for lag in lag_set for x in rows[str(lag)]['raw_same_frequency_cell']]
                if delta:
                    arr = np.asarray(delta)
                    values.append(float(arr.mean())); maxima.append(float(arr.max()))
                    moving.append(float((arr > 1e-6).mean()))
                    over1.append(float((arr >= 1.).mean())); over2.append(float((arr >= 2.).mean()))
                    unchanged_cell.append(float(np.mean(cells)))
            data['by_raw_lag'][name] = {
                'pair_mean_abs_hz': distribution(values), 'pair_max_abs_hz': distribution(maxima),
                'pair_moving_fraction': distribution(moving), 'pair_ge_1hz_fraction': distribution(over1),
                'pair_ge_2hz_fraction': distribution(over2), 'pair_same_2hz_cell_fraction': distribution(unchanged_cell),
                'coverage': {v: {key: distribution([ratio_for_pair(p, v, key, raw_lags=lag_set) for p in members])
                               for key in ('positive','null','collision','mixed','boundary')}
                             for v in ('B','C','D')},
            }
        for variant in ('B','C','D'):
            data['coverage'][variant] = {
                key: distribution([ratio_for_pair(p, variant, key) for p in members])
                for key in ('positive','null','ignored','mixed','unknown','boundary','collision','invalid_mask',
                            'candidate_cells','source_cell_in_reader','label_and_ignore')}
            data['coverage'][variant]['overlap_given_positive_neighbor'] = distribution([
                ratio_for_pair(p, variant, 'support_overlap', 'positive_with_neighbor') for p in members])
            data['coverage'][variant]['same_input_bin_given_positive_neighbor'] = distribution([
                ratio_for_pair(p, variant, 'source_same_input_bin', 'positive_with_neighbor') for p in members])
        for model in ('A2','A2-S'):
            old = historical['models'][model]['pair_summary']['by_pair']
            data['detection'][model] = {key: distribution([old[p['pair_id']][key] for p in members])
                                      for key in next(iter(old.values()))}
        result[kind] = data
    return result


def write_core_table(output, summary):
    rows = []
    for kind, group in summary.items():
        row = {'track_type': kind, 'pairs': group['pairs']}
        for lag in (4,8,16,32):
            row[f'abs_delta_{lag}_hz_pair_mean'] = group['by_raw_lag'][f'abs{lag}']['pair_mean_abs_hz']['mean']
        row.update({f'{v}_positive_coverage': group['coverage'][v]['positive']['mean'] for v in ('B','C')})
        row.update(C_collision=group['coverage']['C']['collision']['mean'],
                   C_support_overlap=group['coverage']['C']['overlap_given_positive_neighbor']['mean'])
        row.update({f'{model}_weak_recall': group['detection'][model]['weak_recall']['mean'] for model in ('A2','A2-S')})
        rows.append(row)
    with (output/'core_table.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-root', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    output = args.audit_root/'stage1_population'
    output.mkdir(exist_ok=True)
    if (output/'population.json').exists():
        raise FileExistsError('reuse completed population.json; no repeated generation')
    cache = output/'pairs'; cache.mkdir(exist_ok=True)
    started = time.time()
    print(f'pid={os.getpid()} started_unix={started} CPU_only=YES', flush=True)
    historical = json.loads((args.audit_root/'historical_summary.json').read_text())
    manifest = json.loads((args.original/'data/manifest.json').read_text())
    assert digest(args.original/'data/manifest.json') == historical['denominator']['manifest_sha256']
    assert digest(args.original/'data/test.jsonl') == manifest['splits']['test']['sha256']
    recipes = [json.loads(line) for line in (args.original/'data/test.jsonl').read_text().splitlines()]
    cfg = OmegaConf.load(args.audit_root/'frozen_models/A2/config_final.yaml')
    dataset = evaluation_dataset(cfg, 'test')
    assert dataset.simulation.get('dynamics_version', 'legacy_v4') == 'legacy_v4'
    assert not cfg.data.dataset.time_masking
    assert len(dataset) == len(recipes) == 600
    for index, recipe in enumerate(recipes):
        descriptor = dataset.v4_sample_descriptor(index)
        assert all(recipe[key] == value for key, value in descriptor.items()), (index, descriptor, recipe)
    builder = TrajectoryCorrelationLoss(LAGS, range(-3,4))
    pairs = []
    for index in range(len(dataset)//5):
        result_path = cache/f'p{index:03d}.json'
        if result_path.exists():
            pair = json.loads(result_path.read_text())
        else:
            sample_path = cache/f'p{index:03d}.pt'
            if sample_path.exists():
                samples = torch.load(sample_path, map_location='cpu')
            else:
                samples = []
                for slot in (1,2,3):
                    sample = dataset[index*5+slot]
                    samples.append({'metadata': sample.metadata, 'ground_truth': sample.ground_truth,
                                    'valid_mask': sample.valid_mask})
                torch.save(samples, sample_path)
            meta = samples[0]['metadata']
            tr = target_track(meta)
            track_index = next(i for i,t in enumerate(meta['line_tracks']) if t is tr)
            pair = {'pair_id': meta['pair_id'], 'track_type': str(meta['track_types'][track_index]),
                    'variants': {s['metadata']['variant']: describe_sample(s, builder) for s in samples}}
            assert set(pair['variants']) == {'B','C','D'}
            assert pair['variants']['B']['event_frames'] == pair['variants']['C']['event_frames'] == pair['variants']['D']['event_frames']
            write_json(result_path, pair)
        pairs.append(pair)
        if (index+1) % 20 == 0:
            print(f'{index+1}/120 pairs; elapsed={time.time()-started:.1f}s', flush=True)
    assert {p['pair_id'] for p in pairs} == set(historical['models']['A2']['pair_summary']['by_pair'])
    assert {p['pair_id'] for p in pairs} == set(historical['models']['A2-S']['pair_summary']['by_pair'])
    summary = aggregate(pairs, historical)
    write_core_table(output, summary)
    provenance = {'target_version': TARGET_VERSION, 'source_sha256': digest(__file__),
                  'builder_sha256': digest(ROOT/'src/loss/trajectory_correlation_loss.py'),
                  'manifest_sha256': digest(args.original/'data/manifest.json'),
                  'test_recipe_sha256': digest(args.original/'data/test.jsonl'),
                  'config_sha256': digest(args.audit_root/'frozen_models/A2/config_final.yaml'),
                  'recipe_records_verified': len(recipes), 'new_model_forwards': 0, 'training_steps': 0,
                  'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                  'seconds': time.time()-started}
    write_json(output/'population.json', {'provenance': provenance, 'summary': summary, 'pairs': pairs})
    print(json.dumps(provenance), flush=True)


if __name__ == '__main__':
    main()
