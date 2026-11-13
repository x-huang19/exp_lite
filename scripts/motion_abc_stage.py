#!/usr/bin/env python
"""Freeze local sources and publish verified initial artifacts before training."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def publish(source, destination):
    temporary = destination.with_name(destination.name + '.tmp')
    with source.open('rb') as src, temporary.open('xb') as dst:
        shutil.copyfileobj(src, dst, 1024 * 1024)
        dst.flush(); os.fsync(dst.fileno())
    digest = sha(source)
    assert digest == sha(temporary)
    os.link(temporary, destination)
    temporary.unlink()
    return digest


def main(repo, scratch, durable):
    assert (scratch/'prepared.json').is_file() and (scratch/'benchmark.json').is_file()
    source = scratch/'source'
    source.mkdir()
    for name in ('src', 'scripts', 'config'):
        shutil.copytree(repo/name, source/name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(repo/'train.py', source/'train.py')
    source_hashes = {str(p.relative_to(source)): sha(p) for p in sorted(source.rglob('*')) if p.is_file()}
    assert source_hashes
    durable.mkdir(exist_ok=False)
    published = {}
    for arm in ('A', 'B'):
        (durable/arm/'checkpoints').mkdir(parents=True)
        for name in ('initial_state.pt', 'resolved_config.yaml'):
            published[f'{arm}/{name}'] = publish(scratch/arm/name, durable/arm/name)
    for name in ('prepared.json', 'benchmark.json', 'gpu_utilization.csv'):
        published[name] = publish(scratch/name, durable/name)
    manifest = durable/'source_manifest.json'
    with manifest.open('x') as f:
        json.dump(source_hashes, f, indent=2, sort_keys=True); f.write('\n')
    receipt = durable/'stage_complete.json'
    with receipt.open('x') as f:
        json.dump({'state': 'staged_not_trained', 'local_source': str(source),
                   'source_manifest_sha256': sha(manifest), 'published_sha256': published,
                   'DO_NOT_RELAUNCH': True}, f, indent=2, sort_keys=True); f.write('\n')
    print(receipt.read_text())


if __name__ == '__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
