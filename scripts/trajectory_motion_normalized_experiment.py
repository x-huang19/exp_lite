#!/usr/bin/env python
"""One normalized line-aware A2 arm against the completed fixed-grid arm."""
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from omegaconf import OmegaConf
from scripts.trajectory_feasibility_audit import digest
from scripts.trajectory_position_experiment import BASE, run_one
from src.callbacks.readout_run_audit import state_digest
from src.experiments.run_artifacts import write_json_atomic

RAW = ROOT/'runs/trajectory_feasibility_20261023/raw_minmax_20261027'


def prepare(run, gpu):
    from src.model.BiEGTrajLGNet import BiEGTrajLGNet
    prior=json.loads((RAW/'protocol.json').read_text())
    reference=json.loads((BASE/'protocol.json').read_text())
    assert json.loads((RAW/'evaluation/complete.json').read_text())['state']=='evaluation_complete'
    ckpt=torch.load(RAW/'lightning_logs/version_0/checkpoints/last.ckpt',map_location='cpu')
    assert (ckpt['epoch'],ckpt['global_step'])==(26,36450)
    del ckpt
    assert len(list((RAW/'data_order').glob('epoch*.json')))==27
    cfg=OmegaConf.load(RAW/'resolved_config.yaml')
    assert cfg.model.pglg.input.raw_minmax and list(cfg.model.pglg.trajectory_correlation.frequency_offsets)==[0]
    assert not OmegaConf.select(cfg,'model.loss.position.enable',default=False)
    assert not OmegaConf.select(cfg,'model.loss.local.line_balanced.enable',default=False)
    assert not OmegaConf.select(cfg,'model.loss.dual_candidate.enable',default=False)
    initial=BASE/'along/initial_state.pt'
    assert digest(initial)==reference['arms']['along']['initial_file_sha256']
    for spec in prior['data_splits'].values(): assert digest(spec['path'])==spec['sha256']
    fixed=torch.load(Path(cfg.checkpoint),map_location='cpu')['state_dict']
    along=torch.load(initial,map_location='cpu')['state_dict']
    shared={k:along[k] for k in fixed if k in along and fixed[k].shape==along[k].shape}
    assert len(shared)==297 and all(torch.equal(fixed[k],along[k]) for k in shared)
    assert state_digest(shared)==reference['shared_initialization']['shared_sha256']
    cfg.checkpoint=str(initial)
    cfg.model.pglg.trajectory_correlation.frequency_offsets=[-3,-2,-1,0,1,2,3]
    cfg.trainer.default_root_dir=str(run)
    cfg.experiment_name='A2_along_raw_minmax_seed42'
    cfg.callback.readout_audit.reference_run=str(RAW)
    cfg.callback.readout_audit.run_dir=str(run)
    cfg.callback.readout_audit.initial_state_sha256=reference['arms']['along']['initial_state_sha256']
    model=BiEGTrajLGNet.build(cfg.model,checkpoint=str(initial))
    assert state_digest(model.state_dict())==reference['arms']['along']['initial_state_sha256']
    assert sum(p.numel() for p in model.parameters())==11431460
    run.mkdir(exist_ok=False)
    for sub in ['tmp','mpl']: (run/sub).mkdir()
    OmegaConf.save(cfg,run/'resolved_config.yaml')
    source=run/'source';source.mkdir()
    for name in ['src','scripts','config']:
        shutil.copytree(ROOT/name,source/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'train.py',source/'train.py')
    write_json_atomic(str(run/'source_manifest.json'),{str(p.relative_to(source)):digest(p) for p in source.rglob('*') if p.is_file()})
    write_json_atomic(str(run/'protocol.json'),{
        'baseline_run':str(RAW),'baseline_evaluation':str(RAW/'evaluation'),
        'legacy_reference_evaluation':str(BASE/'evaluation_20261024/fixed'),
        'baseline_checkpoint':str(RAW/'lightning_logs/version_0/checkpoints/last.ckpt'),
        'initial_state':str(initial),'initial_state_sha256':reference['arms']['along']['initial_state_sha256'],
        'shared_initialization':reference['shared_initialization'],'data_splits':prior['data_splits'],
        'config_sha256':digest(run/'resolved_config.yaml'),'seed':42,'epochs':27,'samples_per_epoch':5400,
        'steps':36450,'checkpoint_selection':'last','gpu':int(gpu),'environment':'hx4 /workplace/conda/bin/python A40',
        'threshold_rule':prior['threshold_rule'],
        'treatment':'A2 offsets -3..3 vs A2 offset0; both raw_minmax; extra correspondence head and different correlation input shape',
        'figures':'first maximal weak-recall gain, maximal decrease, first unchanged; manifest order',
        'DO_NOT_RELAUNCH':True})


if __name__=='__main__':
    torch.set_num_threads(2)
    mode,path,*extra=sys.argv[1:];run=Path(path).resolve()
    if mode=='prepare':prepare(run,extra[0])
    elif mode=='run':run_one(run)
    else:raise ValueError(mode)
