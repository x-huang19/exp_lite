#!/usr/bin/env python
"""Prepare and run one shared-candidate-score arm against raw-minmax fixed."""
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from omegaconf import OmegaConf
from scripts.trajectory_feasibility_audit import digest
from scripts.trajectory_position_experiment import run_one
from src.callbacks.readout_run_audit import state_digest
from src.experiments.run_artifacts import write_json_atomic

BASE=ROOT/'runs/trajectory_feasibility_20261023'
ALONG=BASE/'motion_along_rawminmax_20261028'
FIXED=BASE/'raw_minmax_20261027'


def prepare(run,gpu):
    from src.model.BiEGTrajLGNet import BiEGTrajLGNet
    protocol=json.loads((ALONG/'protocol.json').read_text())
    assert json.loads((FIXED/'evaluation/complete.json').read_text())['state']=='evaluation_complete'
    for spec in protocol['data_splits'].values():assert digest(spec['path'])==spec['sha256']
    assert len(list((FIXED/'data_order').glob('epoch*.json')))==27
    cfg=OmegaConf.load(ALONG/'resolved_config.yaml')
    assert cfg.model.pglg.input.raw_minmax and cfg.seed==42 and cfg.trainer.max_epochs==27
    assert list(cfg.model.pglg.trajectory_correlation.frequency_offsets)==list(range(-3,4))
    for p in ('model.loss.position.enable','model.loss.local.line_balanced.enable','model.loss.dual_candidate.enable'):
        assert not OmegaConf.select(cfg,p,default=False)
    initial=Path(protocol['initial_state'])
    reference=json.loads((BASE/'readout_training/protocol.json').read_text())
    assert digest(initial)==reference['arms']['along']['initial_file_sha256']
    cfg.model.pglg.trajectory_correlation.candidate_score='shared_correlation'
    # Load the saved along initial state, not a trained checkpoint; verify every
    # retained tensor exactly. The removed class head has no counterpart.
    torch.manual_seed(42)
    old=torch.load(initial,map_location='cpu')['state_dict']
    assert state_digest(old)==protocol['initial_state_sha256']
    model=BiEGTrajLGNet.build(cfg.model,checkpoint=str(initial))
    state=model.state_dict(); added=set(state)-set(old); removed=set(old)-set(state)
    assert added=={'trajectory_correlation.shared_score_log_scale'}
    assert removed=={'trajectory_correlation.offset_logits_head.weight','trajectory_correlation.offset_logits_head.bias'}
    assert all(torch.equal(state[k],old[k]) for k in state.keys() & old.keys())
    assert state['trajectory_correlation.shared_score_log_scale'].item()==0.
    run.mkdir(exist_ok=False)
    for sub in ['tmp','mpl']:(run/sub).mkdir()
    target=run/'initial_state.pt';torch.save({'state_dict':state,'purpose':'matched init plus log-scale zero'},target)
    init_hash=state_digest(state);cfg.checkpoint=str(target)
    cfg.trainer.default_root_dir=str(run);cfg.experiment_name='A2_shared_score_raw_minmax_seed42'
    cfg.callback.readout_audit.reference_run=str(FIXED);cfg.callback.readout_audit.run_dir=str(run)
    cfg.callback.readout_audit.initial_state_sha256=init_hash
    OmegaConf.save(cfg,run/'resolved_config.yaml')
    source=run/'source';source.mkdir()
    for name in ('src','scripts','config'):
        shutil.copytree(ROOT/name,source/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'train.py',source/'train.py')
    write_json_atomic(str(run/'source_manifest.json'),{str(p.relative_to(source)):digest(p) for p in source.rglob('*') if p.is_file()})
    write_json_atomic(str(run/'protocol.json'),{**protocol,'baseline_run':str(FIXED),
      'baseline_evaluation':str(FIXED/'evaluation'), 'baseline_checkpoint':str(FIXED/'lightning_logs/version_0/checkpoints/last.ckpt'),
      'initial_state':str(target),'initial_state_sha256':init_hash,'initial_file_sha256':digest(target),
      'config_sha256':digest(run/'resolved_config.yaml'),'gpu':int(gpu),'environment':'hx4 /workplace/conda/bin/python A40',
      'shared_retained_tensors':len(state.keys() & old.keys()),'new_parameter':'shared_score_log_scale=0; exp=1',
      'removed_initial_parameters':sorted(removed),'source_start_commit':'a2729ab',
      'treatment':'shared correlation score vs normalized fixed-grid; no offset class bias; lag unchanged',
      'DO_NOT_RELAUNCH':True})
    print('prepared',run,'parameters',sum(p.numel() for p in model.parameters()),'retained',len(state.keys() & old.keys()),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    mode,path,*extra=sys.argv[1:];run=Path(path).resolve()
    if mode=='prepare':prepare(run,extra[0])
    elif mode=='run':run_one(run)
    else:raise ValueError(mode)
