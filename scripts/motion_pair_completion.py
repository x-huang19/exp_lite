#!/usr/bin/env python
"""Wait on the existing controller's process exit, then summarize its caches."""
import json
import ctypes
import os
from pathlib import Path
import select
import subprocess
import sys
import time


def main(pair,pid):
    if hasattr(os,'pidfd_open'):
        fd=os.pidfd_open(pid)
    else:
        # Python 3.9 lacks the wrapper; Linux x86_64 exposes pidfd_open as 434.
        libc=ctypes.CDLL(None,use_errno=True)
        fd=libc.syscall(434,pid,0)
        if fd<0:
            error=ctypes.get_errno();raise OSError(error,os.strerror(error))
    try:
        poll=select.poll();poll.register(fd,select.POLLIN);poll.poll()
    finally:
        os.close(fd)
    status=json.loads((pair/'controller_status.json').read_text())
    if status['state']!='pair_evaluation_complete':
        print('controller did not complete; preserving artifacts',status,flush=True);return 1
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
    script=Path(__file__).resolve().parent/'motion_supervision_summary.py'
    proc=subprocess.run([sys.executable,str(script),str(pair)],env=env)
    return proc.returncode


if __name__=='__main__':sys.exit(main(Path(sys.argv[1]).resolve(),int(sys.argv[2])))
