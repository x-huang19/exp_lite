#!/usr/bin/env python
"""Run the one preregistered pair sequentially; no retries or relaunches."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.experiments.run_artifacts import write_json_atomic


def main(pair):
    status_path=pair/'controller_status.json'
    with status_path.open('x') as f:
        json.dump({'state':'starting','pid':os.getpid(),'pgid':os.getpgrp(),'DO_NOT_RELAUNCH':True},f)
    status={'state':'starting','pid':os.getpid(),'pgid':os.getpgrp(),'start_unix':time.time(),'DO_NOT_RELAUNCH':True}
    try:
        for arm in ('control','supervised'):
            # The selected GPU must still be empty before each arm starts.
            mem=subprocess.check_output(['nvidia-smi','--id=3','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
            assert int(mem.strip())==0, f'GPU 3 occupied: {mem.strip()} MiB'
            run=pair/arm;status.update(state='running',arm=arm);write_json_atomic(str(status_path),status)
            with (run/'training.log').open('x') as log:
                child=subprocess.Popen([sys.executable,str(ROOT/'scripts/motion_supervision_experiment.py'),'run',str(run)],
                                       cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
                status['child_pid']=child.pid;write_json_atomic(str(status_path),status)
                code=child.wait()
            assert code==0, f'{arm} exited {code}'
            assert json.loads((run/'status.json').read_text())['state']=='evaluation_complete'
        status['state']='pair_evaluation_complete'
    except BaseException as exc:
        status.update(state='failed',error=repr(exc));raise
    finally:
        status['elapsed_seconds']=time.time()-status['start_unix'];write_json_atomic(str(status_path),status)


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
