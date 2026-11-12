#!/usr/bin/env python
"""Isolated eight-step restore check; the formal checkpoint is read-only."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from omegaconf import OmegaConf
from scripts.motion_resume_epoch10 import RecoveryEpoch10Audit
from scripts.trajectory_paired_resume import install_vectorized_ota
from src.experiments.run_artifacts import write_json_atomic


class SmokeAudit(RecoveryEpoch10Audit):
    def on_train_epoch_end(self,trainer,pl_module):
        # This isolated probe deliberately ends partway through the epoch.
        pass


def main(out):
    from src.train import train
    base=ROOT/'runs/motion_correspondence_20261104/paired_supervision_20261105/recovery_20261105/recovery_epoch10_20261105/control/resolved_config.yaml'
    cfg=OmegaConf.load(base);out.mkdir(exist_ok=False)
    cfg.trainer.default_root_dir=str(out);cfg.trainer.max_steps=13508
    cfg.trainer.limit_val_batches=0.;cfg.trainer.num_sanity_val_steps=0
    cfg.callback.readout_audit._target_='scripts.motion_a40_restore_smoke.SmokeAudit'
    cfg.callback.readout_audit.run_dir=str(out);cfg.callback.readout_audit.order_reference=str(out)
    cfg.save_best_manifest=False;install_vectorized_ota();train(cfg)
    verified=json.loads((out/'resume_verified.json').read_text())
    startup=json.loads((out/'startup.json').read_text())
    assert verified['epoch']==10 and verified['global_step']==13500
    assert startup['normal'] and startup['global_step']==13508
    write_json_atomic(str(out/'complete.json'),{'state':'passed','steps':8,'resume_epoch':10,
      'resume_step':13500,'final_step':13508,'first_batch_sha256':startup['first_batch_sha256'],
      'peak_allocated_bytes':startup['peak_allocated_bytes'],'isolated':'weights and optimizer discarded'})


if __name__=='__main__':torch.set_num_threads(2);main(Path(sys.argv[1]).resolve())
