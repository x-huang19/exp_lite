#!/usr/bin/env python
"""Read-only checkpoint recovery feasibility; never launches training."""
import copy
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import numpy as np
from scripts.trajectory_feasibility_audit import digest
from src.callbacks.readout_run_audit import training_state_digest
from src.experiments.run_artifacts import write_json_atomic


def normalize(checkpoint):
    epoch=int(checkpoint['epoch']);expected=epoch+1
    assert checkpoint['global_step']==expected*1350
    fit=checkpoint['loops']['fit_loop'];epochs=fit['epoch_progress'];batch=fit['epoch_loop.batch_progress']
    for name in ('current','total'):
        v=epochs[name];assert v['processed']==v['ready']==v['started']==expected and v['completed']==epoch
    assert batch['is_last_batch'] and all(batch['current'][k]==1350 for k in ('ready','started','processed','completed'))
    assert fit['epoch_loop.scheduler_progress']['total']['completed']==expected
    for name in ('current','total'):epochs[name]['completed']=epochs[name]['processed']
    def clear(progress):
        for k in progress['current']:progress['current'][k]=0
        if 'is_last_batch' in progress:progress['is_last_batch']=False
    clear(batch);clear(fit['epoch_loop.scheduler_progress']);clear(fit['epoch_loop.val_loop.batch_progress'])
    optimizer=fit['epoch_loop.automatic_optimization.optim_progress']['optimizer']
    for v in optimizer.values():clear(v)
    clear(fit['epoch_loop.manual_optimization.optim_step_progress'])


def main(pair):
    incident=json.loads((pair/'interruption_20261105.json').read_text())
    path=pair/'control/lightning_logs/version_0/checkpoints/last.ckpt'
    assert digest(path)==incident['checkpoint_sha256']
    ck=torch.load(path,map_location='cpu');assert (ck['epoch'],ck['global_step'])==(1,2700)
    keys=('state_dict','optimizer_states','lr_schedulers','MixedPrecisionPlugin')
    assert all(k in ck for k in (*keys,'readout_rng_state'))
    before={k:training_state_digest(ck[k]) for k in keys}
    candidate=copy.deepcopy(ck);normalize(candidate)
    after={k:training_state_digest(candidate[k]) for k in keys};assert before==after
    a,b=ck['readout_rng_state'],candidate['readout_rng_state']
    assert a['python']==b['python'] and a['numpy'][0]==b['numpy'][0] and np.array_equal(a['numpy'][1],b['numpy'][1]) and a['numpy'][2:]==b['numpy'][2:]
    assert torch.equal(a['torch'],b['torch']) and len(a['cuda'])==len(b['cuda']) and all(torch.equal(x,y) for x,y in zip(a['cuda'],b['cuda']))
    payload={'checkpoint':str(path),'checkpoint_sha256':digest(path),'checkpoint_epoch':1,'global_step':2700,
      'next_epoch_index':2,'target_epoch_index':26,'target_global_step':36450,
      'state_hashes':before,'normalization':'only Lightning completed-epoch and current-progress bookkeeping in memory; model, optimizer, scheduler, scaler and RNG unchanged',
      'limitations':'no runtime restore or data-order replay verified; root cause of interruption remains unknown; no resume launched',
      'state':'recovery_feasibility_only','DO_NOT_RELAUNCH':True}
    write_json_atomic(str(pair/'recovery_preflight.json'),payload)
    print(json.dumps(payload,indent=2))


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
