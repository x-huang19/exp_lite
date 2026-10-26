#!/usr/bin/env python
"""Export bounded existing evidence, without model inference or new sampling sites."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.trajectory_input_l3_audit import LEVELS, sample_physical


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cohort = args.cohort.resolve()
    run = cohort.parent
    parent = cohort / 'mechanism_validation_20261024'
    old = parent / 'input_l3_audit'
    swap = parent / 'query_swap_20261026'
    out = ROOT / 'evidence/trajectory-feasibility-20261026'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'manifest.json').exists():
        raise FileExistsError('Existing export must be reused.')
    work = run / 'delivery_20261026'
    work.mkdir(exist_ok=True)
    original = json.loads((old / 'result.json').read_text())
    swap_result = json.loads((swap / 'result.json').read_text())
    data = torch.load(old / 'analysis_cache.pt', map_location='cpu')['plots']
    batches = {name: torch.load(parent / 'batches' / name, map_location='cpu')['features']
               for name in ['0019.pt', '0025.pt']}
    features = {}
    origins = {}
    for pid, pair in data.items():
        short = pid.rsplit(':', 1)[-1]
        name = '0019.pt' if short == 'p15' else '0025.pt'
        idx = {'B': 0, 'C': 1, 'D': 2} if short == 'p15' else {'A': 0, 'B': 1, 'C': 2, 'D': 3}
        origins[pid] = float(pair['metadata'].get('frequency_origin_hz', 0.))
        for variant, raw in pair['raw'].items():
            levels = {'input': torch.from_numpy(raw)[None]}
            if variant in idx:
                i = idx[variant]
                cached = batches[name]
                skips = cached['decoder'][1]
                levels.update(L1=skips[3][i], L2=skips[2][i], L3=cached['l3'][i])
            features[pid, variant] = levels
    arrays, records, errors = {}, [], []

    def capture(key, pid, variant, level, time, freq):
        values, valid = sample_physical(features[pid, variant][level], [time] * 5,
                                       np.array([-2, -1, 0, 1, 2]) + freq,
                                       LEVELS[level], origins[pid])
        assert valid.all()
        arrays[key] = values.numpy().copy()  # Unnormalized float32, no quantization.
        return values.flatten() / values.norm()

    for index, row in enumerate(original['path_queries']):
        if row['level'] == 'entry':
            continue  # Entry can be rebuilt from the retained raw input; no extra sampling.
        pid, variant, level = row['pair_id'], row['variant'], row['level']
        prefix = f'path_{index:03d}'
        query_key = prefix + '_query'
        query = capture(query_key, pid, variant, level, row['frame'], row['candidate_hz']['fixed'])
        refs = {'query': query_key}
        for kind, freq in row['candidate_hz'].items():
            key = prefix + '_' + kind
            source = capture(key, pid, variant, level, row['source'], freq)
            errors.append(abs(float(query @ source) - row['scores'][kind]))
            refs[kind] = key
        records.append({'kind': 'original_path', 'original_row': index, 'pair_id': pid,
                        'variant': variant, 'level': level, 'query': row['frame'],
                        'source': row['source'], 'lag': row['lag'], 'arrays': refs,
                        'expected_scores': row['scores']})
    for index, row in enumerate(swap_result['query_rows']):
        pid, level = row['pair_id'], row['level']
        old_row = next(x for x in original['path_queries'] if x['pair_id'] == pid
                       and x['variant'] == 'A' and x['level'] == level
                       and x['frame'] == row['query'] and x['lag'] == row['lag'])
        prefix = f'swap_{index:03d}'
        refs, queries = {}, {}
        for variant in ['A', 'D']:
            key = prefix + '_query_' + variant
            queries[variant] = capture(key, pid, variant, level, row['query'], old_row['candidate_hz']['fixed'])
            refs['query_' + variant] = key
        for kind in ['same', 'fixed', 'mirrored']:
            key = prefix + '_' + kind
            source = capture(key, pid, 'A', level, row['source'], old_row['candidate_hz'][kind])
            refs[kind] = key
            for variant in ['A', 'D']:
                errors.append(abs(float(queries[variant] @ source) - row[variant + '_' + kind]))
        records.append({'kind': 'query_swap', 'original_row': index, 'pair_id': pid,
                        'level': level, 'query': row['query'], 'source': row['source'],
                        'lag': row['lag'], 'arrays': refs,
                        'm_A': row['m_A'], 'm_D': row['m_D'], 'delta': row['target_delta']})
    assert len(records) == 214 and max(errors) <= 1e-6
    np.savez_compressed(work / 'sampled_vectors.npz', **arrays)
    write(work / 'sampled_vectors.json', {'records': records, 'max_score_error': max(errors),
          'excluded_original_entry_rows': 57, 'sample_layout': 'channels x five frequency points',
          'coordinates': 'exact original rows; raw time/Hz, unchanged continuous sampler',
          'new_positions': 0, 'new_model_forwards': 0})

    selected = set()
    def add(path):
        if path.is_file():
            selected.add(path)
    for base in [run, cohort, run / 'stage1_population', run / 'coordinate_probe',
                 run / 'motion_probe', cohort / 'eligibility', cohort / 'runtime_audit_20261023',
                 cohort / 'runtime_repair']:
        for path in base.glob('*'):
            if path.suffix in {'.json', '.csv', '.yaml', '.md', '.png', '.patch'}:
                add(path)
    blocked = {'cache', 'source', 'source_attempt02', 'source_attempt01', 'batches',
               'tmp', 'mpl', '__pycache__', 'lightning_logs'}
    for base in [parent, cohort / 'evaluation_20261024']:
        for path in base.rglob('*'):
            if not set(path.relative_to(base).parts[:-1]) & blocked and path.suffix in {'.json', '.csv', '.yaml', '.md', '.png'}:
                add(path)
    for arm in ['along', 'fixed']:
        for path in (cohort / arm).glob('*.json'):
            add(path)
        for name in ['resolved_config.yaml', 'config_at_fit.yaml']:
            add(cohort / arm / name)
    add(old / 'analysis_cache.pt')
    for name in ['0018.pt', '0019.pt', '0025.pt']:
        add(cohort / 'evaluation_20261024/along/cache/validation' / name)
    for name in ['0019.pt', '0025.pt']:
        add(cohort / 'evaluation_20261024/fixed/cache/validation' / name)
        add(parent / 'centered_offset_replay' / name)
    for path in [work / 'sampled_vectors.npz', work / 'sampled_vectors.json']:
        add(path)
    # Retain execution-time tool overrides, without duplicating entire source trees.
    for base in [parent / 'analysis_source', cohort / 'evaluation_20261024/analysis_source',
                 cohort / 'evaluation_20261024/final_tools']:
        for path in base.rglob('*.py'):
            add(path)
    for base in [old / 'source', old / 'source_attempt02', swap]:
        if base == swap:
            add(base / 'source.py')
        else:
            add(base / 'scripts/trajectory_input_l3_audit.py')
            add(base / 'tests/test_trajectory_input_l3_audit.py')
    manifest = []
    archive = work / 'trajectory-evidence.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as stream:
        for path in sorted(selected):
            relative = str(path.relative_to(ROOT))
            item = {'path': relative, 'bytes': path.stat().st_size, 'sha256': sha(path)}
            stream.write(path, relative)
            manifest.append(item)
    with zipfile.ZipFile(archive) as stream:
        assert stream.testzip() is None
        for item in manifest:
            assert hashlib.sha256(stream.read(item['path'])).hexdigest() == item['sha256']
    parts = []
    with archive.open('rb') as stream:
        index = 0
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            path = out / f'evidence.zip.part{index:03d}'
            path.write_bytes(block)
            parts.append({'path': path.name, 'bytes': len(block), 'sha256': sha(path)})
            index += 1
    write(out / 'manifest.json', {'schema': 'trajectory-evidence-v1', 'date': '2026-10-26',
          'authorization': 'user explicitly requested pushing necessary analysis caches',
          'archive_sha256': sha(archive), 'archive_bytes': archive.stat().st_size,
          'parts': parts, 'files': manifest, 'sampled_vector_records': len(records),
          'max_vector_score_error': max(errors), 'new_model_forwards': 0,
          'not_included': ['checkpoints/optimizers', 'complete 7.4GB prediction cache',
                           'complete 205MB feature batches', 'arbitrary new feature positions'],
          'originals_retained': True})
    print(json.dumps({'files': len(manifest), 'archive_bytes': archive.stat().st_size,
                      'parts': len(parts), 'vector_records': len(records),
                      'max_vector_score_error': max(errors)}), flush=True)


if __name__ == '__main__':
    main()
