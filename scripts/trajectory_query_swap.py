#!/usr/bin/env python
"""Fixed A sources, A versus D queries on the frozen p15/p20 cache only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.trajectory_input_l3_audit import LEVELS, descriptor
from src.loss.trajectory_correlation_loss import target_track


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    parent = args.cohort / 'mechanism_validation_20261024'
    old = parent / 'input_l3_audit'
    out = parent / 'query_swap_20261026'
    out.mkdir(exist_ok=True)
    if (out / 'protocol.json').exists():
        raise FileExistsError('Reuse existing attempt/artifacts; do not overwrite.')
    old_protocol = json.loads((old / 'protocol.json').read_text())
    prior_source = json.loads((old / 'attempt02_source.json').read_text())
    sampler = ROOT / 'scripts/trajectory_input_l3_audit.py'
    assert digest(sampler) == prior_source['scripts/trajectory_input_l3_audit.py']
    target_code = ROOT / 'src/loss/trajectory_correlation_loss.py'
    assert digest(target_code) == old_protocol['source_files']['src/loss/trajectory_correlation_loss.py']
    identities = {name: value for name, value in old_protocol['input_files'].items()}
    for path in [old / 'result.json', old / 'analysis_cache.pt', Path(__file__),
                 ROOT / 'scripts/trajectory_input_l3_audit.py',
                 ROOT / 'src/loss/trajectory_correlation_loss.py']:
        identities[str(path)] = digest(path)
    for name, expected in identities.items():
        assert digest(Path(name)) == expected, name
    protocol = {
        'date': '2026-10-26', 'DO_NOT_RELAUNCH': True,
        'input_source_sha256': identities,
        'scope': 'p15/p20 raw plus p20 L1/L2/L3; 31 original A queries, all lags',
        'sources': 'A only, identical normalized vectors for both query modes',
        'coordinates_masks': 'exact existing A path rows, no new filtering',
        'descriptor': 'unchanged five-point physical sampler and cosine',
        'primary': 'm_A, m_D, delta=m_A-m_D; same minus fixed',
        'secondary': 'same minus mirrored; no new rank/pass threshold',
        'aggregation': 'within lag mean, then equal mean of four original lags',
        'neural_query_limit': 'cached D features may include receptive-field/GroupNorm effects',
        'new_forward_training_samples_threshold_changes': 0,
        'expected': 'result.json, query_table.csv, lag_table.csv, pair_level_table.csv',
    }
    write(out / 'protocol.json', protocol)
    (out / 'source.py').write_bytes(Path(__file__).read_bytes())
    previous = json.loads((old / 'result.json').read_text())
    stored = torch.load(old / 'analysis_cache.pt', map_location='cpu')
    feature_batch = torch.load(parent / 'batches/0025.pt', map_location='cpu')['features']
    raw_dir = args.cohort / 'evaluation_20261024/along/cache/validation'
    raw_batches = {name: torch.load(raw_dir / name, map_location='cpu')
                   for name in ['0018.pt', '0019.pt', '0025.pt']}
    rows = []
    reproduction = []
    algebra_errors = []
    for pid, data in stored['plots'].items():
        if pid.endswith(':p15'):
            refs = {'A': ('0018.pt', 3), 'D': ('0019.pt', 2)}
        elif pid.endswith(':p20'):
            refs = {'A': ('0025.pt', 0), 'D': ('0025.pt', 3)}
        else:
            raise ValueError(pid)
        features = {}
        metadata = {}
        for variant, (name, index) in refs.items():
            batch = raw_batches[name]
            meta = batch['metadata'][index]
            assert meta['pair_id'] == pid and meta['variant'] == variant
            assert float(meta.get('frequency_origin_hz', 0.)) == 0.
            assert float(meta['frequency_resolution_hz']) == 1.
            raw = torch.from_numpy(data['raw'][variant])[None]
            assert torch.equal(raw, batch['network_input'][index])
            features[variant] = {'input': raw}
            metadata[variant] = meta
            if pid.endswith(':p20'):
                skips = feature_batch['decoder'][1]
                features[variant].update(L1=skips[3][index], L2=skips[2][index],
                                         L3=feature_batch['l3'][index])
        for old_row in previous['path_queries']:
            if old_row['pair_id'] != pid or old_row['variant'] != 'A':
                continue
            level = old_row['level']
            if level not in features['A']:
                continue
            q, source_time = old_row['frame'], old_row['source']
            d_track = target_track(metadata['D'])
            assert d_track['true_off'][q] and not d_track['unknown'][q]
            assert not d_track['boundary'][q]
            hz = old_row['candidate_hz']
            stride = LEVELS[level]
            source = {kind: descriptor(features['A'][level], source_time, hz[kind], stride, 0.)
                      for kind in ['same', 'fixed', 'mirrored']}
            assert all(value is not None for value in source.values())
            queries = {v: descriptor(features[v][level], q, hz['fixed'], stride, 0.)
                       for v in ['A', 'D']}
            assert all(value is not None for value in queries.values())
            new_a = {kind: float(queries['A'] @ value) for kind, value in source.items()}
            d_scores = {kind: float(queries['D'] @ value) for kind, value in source.items()}
            a_scores = old_row['scores']
            reproduction.extend(abs(new_a[k] - a_scores[k]) for k in source)
            m_a = a_scores['same'] - a_scores['fixed']
            m_d = d_scores['same'] - d_scores['fixed']
            delta = m_a - m_d
            direct_delta = float((queries['A'] - queries['D']) @ (source['same'] - source['fixed']))
            algebra_errors.append(abs(delta - direct_delta))
            rows.append({
                'pair_id': pid, 'level': level, 'query': q, 'source': source_time,
                'lag': old_row['lag'], 'delta_hz': hz['same'] - hz['fixed'],
                'm_A': m_a, 'm_D': m_d, 'target_delta': delta,
                'A_same': a_scores['same'], 'A_fixed': a_scores['fixed'],
                'A_mirrored': a_scores['mirrored'],
                'D_same': d_scores['same'], 'D_fixed': d_scores['fixed'],
                'D_mirrored': d_scores['mirrored'],
                'same_mirrored_A': a_scores['same'] - a_scores['mirrored'],
                'same_mirrored_D': d_scores['same'] - d_scores['mirrored'],
                'query_unit_change': float((queries['A'] - queries['D']).norm()),
                'source_fixed_unit_distance': float((source['same'] - source['fixed']).norm()),
                'D_true_off_at_raw_query': True,
            })
    assert len(rows) == 31
    assert len({(r['pair_id'], r['level'], r['query'], r['lag']) for r in rows}) == 31
    assert max(reproduction) <= 1e-6 and max(algebra_errors) <= 1e-6
    zero_shift = [r for r in rows if r['delta_hz'] == 0]
    assert len(zero_shift) == 4
    assert all(r['m_A'] == r['m_D'] == r['target_delta'] == 0 for r in zero_shift)
    metric_keys = ['m_A', 'm_D', 'target_delta', 'same_mirrored_A', 'same_mirrored_D']
    lag_rows = []
    pair_rows = []
    for pid, level in sorted({(r['pair_id'], r['level']) for r in rows}):
        groups = []
        for lag in [4, 8, 16, 32]:
            group = [r for r in rows if (r['pair_id'], r['level'], r['lag']) == (pid, level, lag)]
            assert group
            entry = {'pair_id': pid, 'level': level, 'lag': lag, 'queries': len(group)}
            entry.update({key: float(np.mean([r[key] for r in group])) for key in metric_keys})
            lag_rows.append(entry)
            groups.append(entry)
        summary = {'pair_id': pid, 'level': level, 'usable_lags': 4}
        summary.update({key: float(np.mean([r[key] for r in groups])) for key in metric_keys})
        pair_rows.append(summary)
    assert all(np.isfinite(r[k]) for r in rows for k in metric_keys)
    for name, expected in identities.items():
        assert digest(Path(name)) == expected, name
    result = {
        'query_rows': rows, 'lag_rows': lag_rows, 'pair_level_rows': pair_rows,
        'verification': {'queries': 31, 'lag_rows': 20, 'pair_levels': 5,
                         'max_A_reproduction_error': max(reproduction),
                         'max_delta_identity_error': max(algebra_errors),
                         'zero_displacement_rows_exactly_zero': 4,
                         'all_input_source_hashes_unchanged': True,
                         'model_forwards': 0, 'new_samples': 0, 'threshold_changes': 0},
        'limit': 'raw query swap is local; cached neural D queries include receptive-field/normalization effects',
    }
    for name, values in [('query_table.csv', rows), ('lag_table.csv', lag_rows),
                         ('pair_level_table.csv', pair_rows)]:
        with (out / name).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    write(out / 'result.json', result)
    print(json.dumps({'verification': result['verification'], 'lag_rows': lag_rows,
                      'pair_level_rows': pair_rows}), flush=True)


if __name__ == '__main__':
    main()
