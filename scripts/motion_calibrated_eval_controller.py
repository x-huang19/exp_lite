#!/usr/bin/env python
"""Run the remaining frozen calibrated-evaluation stages exactly once."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def ensure_free(gpu):
    def query(*args):return subprocess.check_output(['nvidia-smi',*args],text=True)
    used=int(query(f'--id={gpu}','--query-gpu=memory.used','--format=csv,noheader,nounits').strip())
    uuid=query(f'--id={gpu}','--query-gpu=uuid','--format=csv,noheader').strip()
    apps=query('--query-compute-apps=gpu_uuid,pid','--format=csv,noheader')
    if used>10 or any(line.split(',')[0].strip()==uuid for line in apps.splitlines()):
        raise RuntimeError(f'GPU {gpu} is occupied: {uuid}, {used} MiB')


def main(scratch,durable,gpu):
    assert os.geteuid()==0 and os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu)
    plan=json.loads((durable/'plan.json').read_text());assert plan['DO_NOT_RELAUNCH'] and plan['gpu']==gpu
    assert sha(durable/'source_manifest.json')==plan['source_manifest_sha256']
    assert sha(Path(__file__).resolve())==plan['controller_sha256']
    assert all(sha(scratch/'source'/n)==h for n,h in json.loads((durable/'source_manifest.json').read_text()).items())
    audit=json.loads((durable/'source_audit.json').read_text())
    assert audit['state']=='complete' and audit['successful_pairs']==360 and audit['failed_pairs']==0
    assert sha(durable/'source_audit.json')==plan['source_audit_sha256']
    assert sha(durable/'preflight.json')==plan['preflight_sha256']
    status={'state':'starting','pid':os.getpid(),'pgid':os.getpgrp(),'gpu':gpu,'start_unix':time.time(),'DO_NOT_RELAUNCH':True}
    with (durable/'controller_launch.json').open('x') as f:
        json.dump(status,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    try:
        for phase,terminal in (('validate','thresholds.json'),('independent','independent_complete.json'),('summary','summary.json')):
            if phase!='summary':ensure_free(gpu)
            status.update(state='running',phase=phase);save(durable/'controller_status.json',status)
            env=os.environ.copy()
            if phase=='summary':env['CUDA_VISIBLE_DEVICES']=''
            command=[sys.executable,str(scratch/'source/scripts/motion_calibrated_evaluate.py'),phase,str(scratch),str(durable)]
            with (scratch/(phase+'.log')).open('x') as log:
                child=subprocess.Popen(command,cwd=str(scratch/'source'),env=env,stdout=log,stderr=subprocess.STDOUT)
                status['child_pid']=child.pid;save(durable/'controller_status.json',status)
                code=child.wait()
            if code or not (durable/terminal).is_file():
                raise RuntimeError(f'{phase} failed (exit {code}); preserve outputs')
            status[phase+'_complete']=True;status[phase+'_terminal_sha256']=sha(durable/terminal)
            save(durable/'controller_status.json',status)
        status['state']='complete'
    except BaseException as exc:
        status.update(state='failed',error=repr(exc));raise
    finally:
        status['elapsed_seconds']=time.time()-status['start_unix'];save(durable/'controller_status.json',status)


if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),int(sys.argv[3]))
