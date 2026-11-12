#!/usr/bin/env python
"""One paired A2 experiment: identical initialization, data and budget."""
import json
import os
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from omegaconf import OmegaConf
from torch.utils.data import Subset
from scripts.motion_evidence_data import dataset
from scripts.trajectory_feasibility_audit import digest
from scripts.trajectory_paired_resume import install_vectorized_ota
from src.callbacks.readout_run_audit import ReadoutRunAudit,state_digest
from src.experiments.run_artifacts import write_json_atomic

OLD=Path('/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/shared_score_20261030')
STUDY=ROOT/'runs/motion_correspondence_20261104'


class PairAudit(ReadoutRunAudit):
    def __init__(self,reference_run=None,**kwargs):
        super().__init__(**kwargs);self.reference_run=Path(reference_run) if reference_run else None

    def on_train_epoch_end(self,trainer,pl_module):
        super().on_train_epoch_end(trainer,pl_module)
        name=f'epoch{trainer.current_epoch:02d}.json'
        current=json.loads((self.run_dir/'data_order'/name).read_text())
        assert current['samples']==5400
        if self.reference_run:
            assert current==json.loads((self.reference_run/'data_order'/name).read_text()),'paired data order differs'


def prepare(pair):
    from src.model.BiEGTrajLGNet import BiEGTrajLGNet
    from hydra.utils import instantiate
    pair.mkdir(exist_ok=False)
    old=OmegaConf.load(OLD/'resolved_config.yaml')
    initial=OLD/'initial_state.pt';state=torch.load(initial,map_location='cpu')['state_dict'];identity=state_digest(state)
    assert identity=='745a1f5cfbcfc8b1fa472e8dd6e9be18e2d2312092d8b7fa10ba31896ab4bd45'
    assert old.model.pglg.input.raw_minmax and old.trainer.max_epochs==27 and old.data.dataset.len_each_epoch==5400
    assert list(old.model.pglg.trajectory_correlation.frequency_offsets)==list(range(-3,4))
    assert old.model.pglg.trajectory_correlation.candidate_score=='shared_correlation'
    actual=dataset(old,'train',5400,'white').cfg.simulation
    selected=json.loads((STUDY/'diagnostic_pool_v1/selected.json').read_text())
    assert len(selected)==360
    for arm in ('control','supervised'):
        run=pair/arm;run.mkdir();(run/'tmp').mkdir();(run/'mpl').mkdir()
        cfg=OmegaConf.create(OmegaConf.to_container(old,resolve=True))
        cfg.data.dataset.simulation=actual;cfg.data.simulation.simulation=actual
        cfg.data.dataloader.num_workers=4;cfg.checkpoint=str(initial)
        cfg.trainer.default_root_dir=str(run);cfg.trainer.detect_anomaly=False
        cfg.experiment_name='motion_offset_'+arm
        cfg.model.pglg.corr_supervision={'offset_positive':{'enable':arm=='supervised','weight':.002},'stride':[4,2]}
        cfg.callback.readout_audit={'_target_':'scripts.motion_supervision_experiment.PairAudit',
          'run_dir':str(run),'reference_run':str(pair/'control') if arm=='supervised' else None,
          'initial_state_sha256':identity,'seed':42}
        model=BiEGTrajLGNet.build(instantiate(cfg.model),checkpoint=str(initial))
        assert state_digest(model.state_dict())==identity
        OmegaConf.save(cfg,run/'resolved_config.yaml')
        write_json_atomic(str(run/'protocol.json'),{'arm':arm,'initial_state':str(initial),'initial_sha256':digest(initial),
          'initial_state_sha256':identity,'config_sha256':digest(run/'resolved_config.yaml'),'seed':42,
          'epochs':27,'samples_per_epoch':5400,'steps':36450,'last_checkpoint':True,
          'weight':.002 if arm=='supervised' else 0.,'test_pair_manifest_sha256':digest(STUDY/'diagnostic_pool_v1/selected.json'),
          'threshold_rule':'same validation 10000-bin conservative FAR <= 0.001, per arm; frozen before test',
          'test_selection':'fixed 360 pairs by metadata only, 5 variants, mixed synthetic backgrounds',
          'DO_NOT_RELAUNCH':True})
    source=pair/'source';source.mkdir()
    for name in ('src','scripts','config'):shutil.copytree(ROOT/name,source/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'train.py',source/'train.py')
    write_json_atomic(str(pair/'source_manifest.json'),{str(p.relative_to(source)):digest(p) for p in source.rglob('*') if p.is_file()})
    write_json_atomic(str(pair/'prepared.json'),{'state':'prepared','arms':['control','supervised'],'epoch_budget':27,
      'gpu':3,'order':'control then supervised, same A100','DO_NOT_RELAUNCH':True})


def evaluate(run,cfg,protocol):
    from scripts.v4_mainline_evaluate import calibrate,evaluate_split,evaluation_dataset
    from scripts.trajlg_evaluate_checkpoint import load_model
    checkpoint=run/'lightning_logs/version_0/checkpoints/last.ckpt'
    ck=torch.load(checkpoint,map_location='cpu');assert (ck['epoch'],ck['global_step'])==(26,36450);del ck
    out=run/'evaluation';out.mkdir(exist_ok=False)
    model=load_model(cfg,str(checkpoint),'cuda:0')
    val=dataset(cfg,'validation',600,'white')
    threshold,detail=calibrate(model,val,'cuda:0',out/'cache/validation')
    write_json_atomic(str(out/'threshold.json'),{'threshold':threshold,**detail})
    valresult=evaluate_split(model,val,threshold,prediction_cache=out/'cache/validation');valresult['threshold']=threshold
    write_json_atomic(str(out/'validation.json'),valresult)
    selected=json.loads((STUDY/'diagnostic_pool_v1/selected.json').read_text())
    assert digest(STUDY/'diagnostic_pool_v1/selected.json')==protocol['test_pair_manifest_sha256']
    diag=dataset(cfg,'test',7200,'mixed');indices=[r['pool_index']*5+j for r in selected for j in range(5)]
    result=evaluate_split(model,Subset(diag,indices),threshold,prediction_cache=out/'cache/test',figures=out/'figures')
    result['threshold']=threshold;write_json_atomic(str(out/'metrics.json'),result)
    legacy=OmegaConf.load(OLD/'resolved_config.yaml')
    result=evaluate_split(model,evaluation_dataset(legacy,'test'),threshold,prediction_cache=out/'cache/legacy_test')
    result['threshold']=threshold;write_json_atomic(str(out/'legacy_metrics.json'),result)
    write_json_atomic(str(out/'complete.json'),{'state':'evaluation_complete','checkpoint':str(checkpoint),
      'checkpoint_epoch':26,'checkpoint_step':36450,'threshold':threshold})


def run_one(run):
    from src.train import train
    cfg=OmegaConf.load(run/'resolved_config.yaml');p=json.loads((run/'protocol.json').read_text())
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='3'
    assert digest(run/'resolved_config.yaml')==p['config_sha256'] and digest(Path(p['initial_state']))==p['initial_sha256']
    source=json.loads((run.parent/'source_manifest.json').read_text())
    assert all(digest(ROOT/name)==sha for name,sha in source.items()),'execution source changed'
    status={'state':'starting','pid':os.getpid(),'pgid':os.getpgrp(),'start_unix':time.time(),'DO_NOT_RELAUNCH':True}
    with (run/'status.json').open('x') as f:json.dump(status,f,indent=2)
    try:
        install_vectorized_ota();train(cfg)
        ck=torch.load(run/'lightning_logs/version_0/checkpoints/last.ckpt',map_location='cpu')
        assert (ck['epoch'],ck['global_step'])==(26,36450);del ck
        status.update(state='training_complete',training_seconds=time.time()-status['start_unix'])
        write_json_atomic(str(run/'status.json'),status)
        evaluate(run,cfg,p);status['state']='evaluation_complete'
    except BaseException as exc:
        status.update(state='failed',error=repr(exc));raise
    finally:
        status['elapsed_seconds']=time.time()-status['start_unix'];write_json_atomic(str(run/'status.json'),status)


if __name__=='__main__':
    torch.set_num_threads(2);mode,path=sys.argv[1:];path=Path(path).resolve()
    {'prepare':prepare,'run':run_one}[mode](path)
