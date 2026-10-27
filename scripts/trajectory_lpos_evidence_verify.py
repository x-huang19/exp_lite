#!/usr/bin/env python
"""Verify/restore bounded Lpos delivery evidence without loading a trained model."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scripts.trajectory_readout_results import weak_outcomes
from src.loss.bi_eg_pglg_loss import local_frequency_masks


def verify(bundle, restore=None):
    manifest = json.loads((bundle/'manifest.json').read_text())
    blocks = []
    for part in manifest['parts']:
        raw = (bundle/part['path']).read_bytes()
        assert len(raw) == part['bytes'] and hashlib.sha256(raw).hexdigest() == part['sha256']
        blocks.append(raw)
    raw = b''.join(blocks)
    assert len(raw) == manifest['archive_bytes'] and hashlib.sha256(raw).hexdigest() == manifest['archive_sha256']
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert set(archive.namelist()) == {f['path'] for f in manifest['files']}
        for entry in manifest['files']:
            path = PurePosixPath(entry['path'])
            assert not path.is_absolute() and '..' not in path.parts
            content = archive.read(entry['path'])
            assert len(content) == entry['bytes'] and hashlib.sha256(content).hexdigest() == entry['sha256']
        index = json.loads(archive.read(manifest['selected_index']))
        arrays = np.load(io.BytesIO(archive.read(manifest['selected_arrays'])), allow_pickle=False)
        checks = 0
        for record in index['samples']:
            prefix, meta = record['array_prefix'], record['metadata']
            target, valid = (torch.from_numpy(arrays[prefix+k])[None] for k in ['ground_truth', 'valid_mask'])
            masks = local_frequency_masks(target, valid, [meta])[0]['masks'].tolist()
            assert masks == record['position_masks']
            for arm in ['baseline', 'position']:
                outcomes = weak_outcomes(torch.from_numpy(arrays[prefix+'seg_'+arm][0]), meta, index['thresholds'][arm])
                assert outcomes == record['weak_outcomes'][arm], (meta['sample_id'], arm)
                checks += 1
        calibration = np.load(io.BytesIO(archive.read(manifest['calibration_arrays'])), allow_pickle=False)
        for arm in ['baseline', 'position']:
            histogram = calibration[arm]
            count = int(histogram.sum())
            tails = histogram[::-1].cumsum()[::-1]
            valid = np.flatnonzero(tails <= count*.001)
            threshold = float(valid[0])/10000 if len(valid) else 1.
            assert threshold == index['thresholds'][arm]
        core = json.loads(archive.read(manifest['core_results']))
        deltas = np.array([p['weak_recall_delta'] for p in core['pairs']])
        rng = np.random.default_rng(20261026)
        ci = np.quantile(deltas[rng.integers(0, len(deltas), (10000, len(deltas)))].mean(1), [.025, .975])
        row = next(row for row in core['table'] if row['metric'] == 'weak_recall')
        assert np.allclose(ci, row['delta']['ci95'], rtol=0, atol=1e-12)
        for arm in ['baseline', 'position']:
            metrics = {row['metric']: row[arm] for row in core['table']}
            assert abs(metrics['covered_overall_recall_contribution']+metrics['skipped_overall_recall_contribution']-metrics['weak_recall']) < 1e-12
        if restore:
            if restore.exists() and (not restore.is_dir() or any(restore.iterdir())):
                raise FileExistsError('restore destination must be absent or empty')
            for entry in manifest['files']:
                path = restore/entry['path']
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as output:
                    output.write(archive.read(entry['path']))
    return {'files_verified': len(manifest['files']), 'selected_samples': len(index['samples']),
            'weak_outcome_replays': checks, 'full_position_masks_exact': True,
            'validation_thresholds_reproduced': index['thresholds'], 'pair_interval_reproduced': ci.tolist(),
            'restore': str(restore) if restore else None, 'model_forwards': 0, 'training_steps': 0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=ROOT/'evidence/lpos-controlled-20261027')
    parser.add_argument('--restore', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(verify(args.bundle, args.restore)), flush=True)
