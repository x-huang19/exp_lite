#!/usr/bin/env python
"""Run validation, frozen independent inference, then CPU summary once."""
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
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as f:
        json.dump(value, f, indent=2, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def ensure_free(gpu):
    def query(*args):
        return subprocess.check_output(['nvidia-smi', *args], text=True)
    used = int(query(f'--id={gpu}', '--query-gpu=memory.used', '--format=csv,noheader,nounits').strip())
    uuid = query(f'--id={gpu}', '--query-gpu=uuid', '--format=csv,noheader').strip()
    processes = query('--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader')
    if used > 10 or any(line.split(',')[0].strip() == uuid for line in processes.splitlines()):
        raise RuntimeError(f'GPU {gpu} is occupied: {uuid}, {used} MiB')


def main(study, scratch, durable, gpu):
    source = scratch/'source'
    plan = json.loads((durable/'plan.json').read_text())
    assert plan['DO_NOT_RELAUNCH'] and os.environ.get('CUDA_VISIBLE_DEVICES') == str(gpu)
    hashes = json.loads((durable/'source_manifest.json').read_text())
    assert sha(durable/'source_manifest.json') == plan['source_manifest_sha256']
    assert all(sha(source/name) == digest for name,digest in hashes.items())
    status = {'state':'starting', 'pid':os.getpid(), 'pgid':os.getpgrp(), 'start_unix':time.time(),
              'gpu':gpu, 'DO_NOT_RELAUNCH':True}
    with (durable/'controller_launch.json').open('x') as f:
        json.dump(status, f, indent=2, sort_keys=True); f.write('\n')
    try:
        for phase, script, terminal in (
            ('validate', 'motion_abc_evaluate.py', 'thresholds.json'),
            ('independent', 'motion_abc_evaluate.py', 'independent_inference_complete.json'),
            ('summary', 'motion_abc_summary.py', 'summary.json'),
        ):
            if phase != 'summary':
                ensure_free(gpu)
            command = [sys.executable, str(source/'scripts'/script)]
            if phase != 'summary':
                command.append(phase)
            command += [str(study), str(scratch), str(durable)]
            env = os.environ.copy()
            if phase == 'summary':
                env['CUDA_VISIBLE_DEVICES'] = ''
            status.update(state='running', phase=phase)
            save(durable/'controller_status.json', status)
            with (scratch/(phase + '.log')).open('x') as log:
                child = subprocess.Popen(command, cwd=str(source), env=env, stdout=log, stderr=subprocess.STDOUT)
                status['child_pid'] = child.pid
                save(durable/'controller_status.json', status)
                code = child.wait()
            if code or not (durable/terminal).is_file():
                raise RuntimeError(f'{phase} failed (exit {code}); preserve outputs')
            status[phase + '_complete'] = True
            status[phase + '_terminal_sha256'] = sha(durable/terminal)
            save(durable/'controller_status.json', status)
        status['state'] = 'complete'
    except BaseException as exc:
        status.update(state='failed', error=repr(exc))
        raise
    finally:
        status['elapsed_seconds'] = time.time()-status['start_unix']
        save(durable/'controller_status.json', status)


if __name__ == '__main__':
    main(*(Path(x).resolve() for x in sys.argv[1:4]), int(sys.argv[4]))
