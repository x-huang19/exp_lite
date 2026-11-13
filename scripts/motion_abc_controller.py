#!/usr/bin/env python
"""Run prepared A then B once, stopping on failures or GPU contention."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    temp = path.with_suffix('.json.tmp')
    with temp.open('w') as f:
        json.dump(obj, f, indent=2, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def main(scratch, durable, gpu):
    stage = json.loads((durable/'stage_complete.json').read_text())
    assert stage['state'] == 'staged_not_trained'
    assert sha(durable/'source_manifest.json') == stage['source_manifest_sha256']
    snapshot = scratch/'source'
    source_hashes = json.loads((durable/'source_manifest.json').read_text())
    assert all(sha(snapshot/name) == digest for name, digest in source_hashes.items())
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(gpu)
    status = {'state': 'starting', 'pid': os.getpid(), 'pgid': os.getpgrp(),
              'start_unix': time.time(), 'gpu': gpu, 'DO_NOT_RELAUNCH': True}
    launch = durable/'launch.json'
    with launch.open('x') as f:
        json.dump(status, f, indent=2, sort_keys=True); f.write('\n')
    try:
        for arm in ('A', 'B'):
            used = subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.used',
                                             '--format=csv,noheader,nounits'], text=True)
            uuid = subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=uuid',
                                             '--format=csv,noheader'], text=True).strip()
            processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                                  '--format=csv,noheader'], text=True)
            if int(used.strip()) > 10 or any(line.split(',')[0].strip() == uuid for line in processes.splitlines()):
                raise RuntimeError(f'GPU {gpu} not free before {arm}: {used.strip()} MiB')
            status.update(state='running', arm=arm)
            save(durable/'controller_status.json', status)
            with (scratch/arm/'training.log').open('x') as log:
                child = subprocess.Popen([sys.executable, str(snapshot/'scripts/motion_abc_run.py'),
                                          str(scratch/arm), str(durable/arm/'checkpoints')],
                                         cwd=str(snapshot), stdout=log, stderr=subprocess.STDOUT,
                                         env=os.environ.copy())
                status['child_pid'] = child.pid
                save(durable/'controller_status.json', status)
                code = child.wait()
            assert code == 0 and (durable/arm/'checkpoints/epoch26.ckpt').is_file(), (arm, code)
            status[f'{arm}_training_complete'] = True
            save(durable/'controller_status.json', status)
        status['state'] = 'training_complete_evaluation_pending'
    except BaseException as exc:
        status.update(state='failed', error=repr(exc))
        raise
    finally:
        status['elapsed_seconds'] = time.time() - status['start_unix']
        save(durable/'controller_status.json', status)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3]))
