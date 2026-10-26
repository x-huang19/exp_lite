#!/usr/bin/env python
"""Check the committed evidence package and optionally restore to an empty directory."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parents[1]
                        / 'evidence/trajectory-feasibility-20261026')
    parser.add_argument('--restore', type=Path, help='New/empty destination; existing files are never overwritten.')
    args = parser.parse_args()
    manifest = json.loads((args.bundle / 'manifest.json').read_text())
    blocks = []
    for part in manifest['parts']:
        raw = (args.bundle / part['path']).read_bytes()
        assert len(raw) == part['bytes']
        assert hashlib.sha256(raw).hexdigest() == part['sha256'], part['path']
        blocks.append(raw)
    archive = b''.join(blocks)
    assert len(archive) == manifest['archive_bytes']
    assert hashlib.sha256(archive).hexdigest() == manifest['archive_sha256']
    with zipfile.ZipFile(io.BytesIO(archive)) as stream:
        assert set(stream.namelist()) == {x['path'] for x in manifest['files']}
        for item in manifest['files']:
            path = PurePosixPath(item['path'])
            assert not path.is_absolute() and '..' not in path.parts
            raw = stream.read(item['path'])
            assert len(raw) == item['bytes']
            assert hashlib.sha256(raw).hexdigest() == item['sha256'], item['path']
        vector_path = next(x for x in stream.namelist() if x.endswith('/delivery_20261026/sampled_vectors.npz'))
        meta_path = vector_path.removesuffix('.npz') + '.json'
        records = json.loads(stream.read(meta_path))['records']
        arrays = np.load(io.BytesIO(stream.read(vector_path)), allow_pickle=False)
        errors = []
        def unit(key):
            vector = arrays[key].astype(np.float64).ravel()
            return vector / np.linalg.norm(vector)
        for record in records:
            refs = record['arrays']
            if record['kind'] == 'original_path':
                for kind, expected in record['expected_scores'].items():
                    errors.append(abs(float(unit(refs['query']) @ unit(refs[kind])) - expected))
            else:
                source = unit(refs['same']) - unit(refs['fixed'])
                m_a = float(unit(refs['query_A']) @ source)
                m_d = float(unit(refs['query_D']) @ source)
                errors.extend([abs(m_a - record['m_A']), abs(m_d - record['m_D']),
                               abs(m_a - m_d - record['delta'])])
        assert len(records) == manifest['sampled_vector_records'] == 214
        assert max(errors) < 2e-6, max(errors)
        if args.restore:
            if args.restore.exists() and (not args.restore.is_dir() or any(args.restore.iterdir())):
                raise FileExistsError('Restore destination must be absent or empty.')
            for item in manifest['files']:
                path = args.restore / item['path']
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as target:
                    target.write(stream.read(item['path']))
    print(json.dumps({'files_verified': len(manifest['files']), 'parts_verified': len(blocks),
                      'vector_records': len(records), 'independent_float64_max_score_error': max(errors),
                      'restored': str(args.restore) if args.restore else None,
                      'model_forwards': 0}), flush=True)


if __name__ == '__main__':
    main()
