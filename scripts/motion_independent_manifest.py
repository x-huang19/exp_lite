#!/usr/bin/env python
"""Freeze a bounded, prediction-blind v4 mother-scene manifest."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from omegaconf import OmegaConf
from scripts.motion_evidence_data import dataset
from src.data.preprocess.line_scene import make_seed


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(study, output):
    old = study / 'diagnostic_v1'
    config_path = old / 'baseline_resolved_config.yaml'
    cfg = OmegaConf.load(config_path)
    # Fixed before rendering or reading any held-out model outputs. No filtering.
    base_seed, pairs = 9813117, 360
    ds = dataset(cfg, 'test', pairs * 5, 'mixed')
    ds.simulation['test_seed'] = base_seed
    rows = []
    for i in range(pairs):
        descriptors = [ds.v4_sample_descriptor(i * 5 + j) for j in range(5)]
        assert [r['variant'] for r in descriptors] == ['A', 'B', 'C', 'D', 'H0']
        assert len({r['scene_seed'] for r in descriptors}) == 1
        row = descriptors[0]
        row['variants'] = [r['variant'] for r in descriptors]
        row['background_type'] = ('white', 'colored', 'nonstationary')[
            int(np.random.default_rng(row['scene_seed'] + 919).integers(0, 3))]
        rows.append(row)
    scene_seeds = {r['scene_seed'] for r in rows}
    noise_seeds = {r['noise_seed'] for r in rows}
    assert len(scene_seeds) == len(noise_seeds) == pairs
    # Both current 27-epoch pair and the legacy initial-run data use 5400
    # samples/epoch, corresponding to 3780 unique scene indices.
    train = {make_seed(base, i, e, 'scene') for base in (4725101, 20260724)
             for e in range(27) for i in range(3780)}
    dev = {int(r['scene_seed']) for r in json.loads((study/'diagnostic_pool_v1/selected.json').read_text())}
    # The entire 1440-candidate pool, not only the selected 360, was explored.
    dev.update(make_seed(4725103, i, 0, 'scene') for i in range(1440))
    dev.update(make_seed(base, i, 0, 'scene') for base in (4725102, 9127321, 7127391) for i in range(120))
    pressure = json.loads((study/'pressure_replay_20261113/selection.json').read_text())['rows']
    used_scenes = train | dev | {int(r['seed']) for r in pressure}
    used_noise = {s + 503 for s in train | dev} | {int(r['background_seed']) for r in pressure}
    assert not scene_seeds & used_scenes and not noise_seeds & used_noise
    source = [config_path, ROOT/'src/data/preprocess/spec_augment.py',
              ROOT/'src/data/module/simulate_line_dataset.py', ROOT/'scripts/motion_evidence_data.py',
              study/'diagnostic_pool_v1/selected.json', study/'pressure_replay_20261113/selection.json',
              ROOT/'scripts/motion_independent_manifest.py']
    result = {'state': 'frozen_descriptors_not_rendered', 'pairs': pairs, 'base_seed': base_seed,
              'selection': 'first 360 consecutive v4 test scene indices; no geometry or model-based filtering',
              'variants': ['A', 'B', 'C', 'D', 'H0'],
              'distribution': 'existing compact_motion_v1 mixed-background development generator; no parameter changes',
              'independence': 'scene and background seeds disjoint from recorded paired and legacy 27-epoch training, validation, 1440-pool and 32 pressure scenes; not proof of independence from unrecorded data',
              'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in source}, 'rows': rows}
    temporary = output.with_suffix(output.suffix + '.tmp')
    with temporary.open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.link(temporary, output)
    temporary.unlink()
    print('frozen', len(rows), 'mother scenes; sha256', sha(output))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
