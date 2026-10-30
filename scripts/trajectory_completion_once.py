#!/usr/bin/env python
"""Wait via Linux pidfd for one owned run; aggregate completed caches once."""
import ctypes
import json
import os
from pathlib import Path
import platform
import select
import subprocess
import sys
import time


def main(run, pid, expected_start):
    assert platform.machine()=='x86_64'
    status_file=run/'post_analysis_status.json'
    proc=Path('/proc')/str(pid)/'stat'
    # The comm field is parenthesized and can contain spaces; remaining index19 is starttime.
    start=int(proc.read_text().rsplit(')',1)[1].split()[19])
    assert start==expected_start, 'owned process identity changed'
    libc=ctypes.CDLL(None,use_errno=True);fd=libc.syscall(434,pid,0)
    if fd<0:raise OSError(ctypes.get_errno(),'pidfd_open failed')
    state={'state':'waiting_for_original_process','pid':os.getpid(),'training_pid':pid,
           'training_start_ticks':start,'mechanism':'blocking pidfd event; no periodic polling',
           'DO_NOT_RELAUNCH':True,'started_unix':time.time()}
    with status_file.open('x') as f:json.dump(state,f,indent=2)
    waiter=select.poll();waiter.register(fd,select.POLLIN);waiter.poll();os.close(fd)
    try:
        terminal=json.loads((run/'status.json').read_text())
        complete=json.loads((run/'evaluation/complete.json').read_text())
        assert terminal['state']=='evaluation_complete' and complete['state']=='evaluation_complete'
        assert (complete['checkpoint_epoch'],complete['checkpoint_step'])==(26,36450)
        state.update(state='aggregating',original_terminal=terminal['state']);status_file.write_text(json.dumps(state,indent=2)+'\n')
        source=Path(__file__).resolve().parents[1]
        env=dict(os.environ, CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                 TMPDIR=str(run/'tmp'),MPLCONFIGDIR=str(run/'mpl'))
        tasks=[('paired','trajectory_position_results.py',[]),
               ('temporal','trajectory_position_results.py',['--temporal-only']),
               ('independent','trajectory_dual_candidate_results.py',[]),
               ('peak_errors','trajectory_paired_peak_errors.py',[]),
               ('peak_shape','trajectory_dual_stage_results.py',[])]
        for label,script,args in tasks:
            with (run/f'post_{label}.log').open('x') as output:
                subprocess.run([sys.executable,str(source/'scripts'/script),str(run),*args],
                               cwd=str(source),env=env,stdout=output,stderr=subprocess.STDOUT,check=True)
        state.update(state='analysis_complete',end_unix=time.time(),new_forwards=0)
    except BaseException as exc:
        state.update(state='analysis_failed',error=repr(exc),end_unix=time.time());raise
    finally:
        status_file.write_text(json.dumps(state,indent=2)+'\n')


if __name__=='__main__':main(Path(sys.argv[1]).resolve(),int(sys.argv[2]),int(sys.argv[3]))
