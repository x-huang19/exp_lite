#!/usr/bin/env python
"""Isolated complete-step throughput probe; never contributes training state."""
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from scripts.motion_evidence_data import dataset
from scripts.trajectory_paired_resume import install_vectorized_ota
from src.data.training_batch import SpecLineDataBatch
from src.experiments.run_artifacts import write_json_atomic
from src.model.BiEGTrajLGNet import BiEGTrajLGNet


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    old=Path('/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/shared_score_20261030')
    cfg=OmegaConf.load(old/'resolved_config.yaml')
    cfg.model.pglg.corr_supervision={'offset_positive':{'enable':True,'weight':.002},'stride':[4,2]}
    torch.set_num_threads(2);torch.manual_seed(42);install_vectorized_ota()
    ds=dataset(cfg,'train',5400,'white')
    generator=torch.Generator().manual_seed(42)
    loader=DataLoader(ds,batch_size=4,shuffle=True,num_workers=4,pin_memory=True,
                      collate_fn=SpecLineDataBatch.default_collate_fn,generator=generator)
    model=BiEGTrajLGNet.build(instantiate(cfg.model),checkpoint=str(old/'initial_state.pt')).cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=1e-4)
    scaler=torch.cuda.amp.GradScaler();torch.cuda.reset_peak_memory_stats()
    original=model.offset_supervision.targets;times=[]
    def timed(*args):
        start=time.perf_counter();result=original(*args);times.append(time.perf_counter()-start);return result
    model.offset_supervision.targets=timed
    rows=[];it=iter(loader);torch.cuda.synchronize();last=time.perf_counter()
    for i in range(120):
        batch=next(it);received=time.perf_counter()
        x=batch.network_input.cuda(non_blocking=True);label=batch.ground_truth.cuda(non_blocking=True);valid=batch.valid_mask.cuda(non_blocking=True)
        torch.cuda.synchronize();transferred=time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            _,loss=model.forward_train(x,label,valid_mask=valid,line_metadata=batch.metadata)
        torch.cuda.synchronize();forward=time.perf_counter()
        assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        torch.cuda.synchronize();backward=time.perf_counter()
        scaler.step(optimizer);scaler.update();torch.cuda.synchronize();end=time.perf_counter()
        rows.append({'data_s':received-last,'h2d_s':transferred-received,'forward_s':forward-transferred,
                     'target_s':times[-1],'backward_s':backward-forward,'optimizer_s':end-backward,'step_s':end-last})
        last=end
    use=rows[20:];seconds=np.asarray([r['step_s'] for r in use])
    report={'state':'complete','device':torch.cuda.get_device_name(),'warmup':20,'measured':100,
      'samples_per_second':float(400/seconds.sum()),'step_median_s':float(np.median(seconds)),
      'step_p95_s':float(np.quantile(seconds,.95)),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
      'mean_seconds':{k:float(np.mean([r[k] for r in use])) for k in rows[0] if k!='step_s'},
      'finite_loss_gradients':True,'batch_size':4,'workers':4,'precision':'fp16 autocast + GradScaler',
      'scope':'synchronized diagnostic steps, forward includes CPU target generation; finite checks and synchronization add overhead; separate model/optimizer/data RNG from formal training',
      'steps':rows}
    write_json_atomic(str(out/'throughput.json'),report);print(json.dumps({k:v for k,v in report.items() if k!='steps'},indent=2))


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
