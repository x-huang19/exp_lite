#!/usr/bin/env python
"""Stratify frozen paired predictions by the manifest's background type."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import torch


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def counts(seg, target, valid, threshold):
    negative = (target <= .5) & (valid > .5)
    detected = (seg.sigmoid() > threshold) & negative
    return int(detected.sum()), int(negative.sum())


def audit(pair, manifest):
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    by_sample = {r['sample_id']: r for r in rows}
    assert len(rows) == len(by_sample) == 1800
    arms = ('control', 'supervised')
    roots = {a: pair / a / 'evaluation' for a in arms}
    thresholds = {a: json.loads((roots[a] / 'threshold.json').read_text())['threshold'] for a in arms}
    files = {a: sorted((roots[a] / 'cache/test').glob('*.pt')) for a in arms}
    assert files['control'] and [p.name for p in files['control']] == [p.name for p in files['supervised']]
    summary = defaultdict(lambda: {a: Counter() for a in arms})
    seen, pair_background = set(), {}
    for i, path in enumerate(files['control']):
        batch = {a: torch.load(files[a][i], map_location='cpu') for a in arms}
        for k in ('ground_truth', 'valid_mask'):
            assert torch.equal(batch['control'][k], batch['supervised'][k])
        for j, meta in enumerate(batch['control']['metadata']):
            sid = meta['sample_id']
            assert sid not in seen and sid in by_sample
            assert sid == batch['supervised']['metadata'][j]['sample_id']
            row = by_sample[sid]
            assert meta['pair_id'] == row['pair_id'] and meta['variant'] == row['variant']
            kind, variant, pid = row['background_type'], row['variant'], row['pair_id']
            assert kind in ('white', 'colored', 'nonstationary') and variant in ('A', 'B', 'C', 'D', 'H0')
            assert pair_background.setdefault(pid, kind) == kind
            seen.add(sid)
            for a in arms:
                fp, neg = counts(batch[a]['seg'][j, 0], batch[a]['ground_truth'][j, 0],
                                 batch[a]['valid_mask'][j, 0], thresholds[a])
                s = summary[kind][a]
                s['all_negative_fp'] += fp
                s['all_negative_pixels'] += neg
                if variant == 'H0':
                    assert not (batch[a]['ground_truth'][j, 0] > .5).any()
                    s['h0_scenes'] += 1
                    s['h0_scene_alarms'] += int(fp > 0)
                    s['h0_negative_fp'] += fp
                    s['h0_negative_pixels'] += neg
    assert seen == set(by_sample) and len(pair_background) == 360
    for kind, by_arm in summary.items():
        assert all(s['h0_scenes'] == sum(x == kind for x in pair_background.values()) for s in by_arm.values())
    return {'manifest_sha256': digest(manifest), 'thresholds': thresholds,
            'pairs': len(pair_background), 'samples': len(seen), 'backgrounds': summary,
            'definitions': {'negative': 'valid_mask > 0.5 and ground_truth <= 0.5',
                            'detection': 'sigmoid(seg) > frozen validation threshold',
                            'all': 'A/B/C/D/H0 pooled negative pixels, not independent scenes',
                            'h0_alarm': 'at least one valid H0 pixel detected'},
            'limitation': 'development set selected by geometry; background strata are descriptive, not natural prevalence'}


if __name__ == '__main__':
    torch.set_num_threads(2)
    pair, manifest, output = map(Path, sys.argv[1:])
    result = audit(pair, manifest)
    temporary = output.with_suffix(output.suffix + '.tmp')
    with temporary.open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.link(temporary, output)  # publish without replacing an existing result
    temporary.unlink()
