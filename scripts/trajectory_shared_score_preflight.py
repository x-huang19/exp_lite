#!/usr/bin/env python
"""One fixed cached minibatch AMP backward; no optimizer update."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from omegaconf import OmegaConf
from scripts.trajlg_evaluate_checkpoint import load_model
from src.callbacks.readout_run_audit import state_digest


def main(run):
    out=run/'preflight.json'
    if out.exists():raise FileExistsError(out)
    cfg=OmegaConf.load(run/'resolved_config.yaml')
    model=load_model(cfg,str(run/'initial_state.pt'),'cuda:0').train()
    before=state_digest(model.state_dict())
    prior=run.parent/'raw_minmax_20261027/evaluation/cache/validation/0019.pt'
    batch=torch.load(prior,map_location='cpu')
    with torch.autocast(device_type='cuda',dtype=torch.float16):
        _,loss=model.forward_train(batch['network_input'].cuda(),batch['ground_truth'].cuda(),
                                   valid_mask=batch['valid_mask'].cuda())
    assert torch.isfinite(loss);(loss*4096).backward()
    gradients={}
    for name in ('trajectory_correlation.q_proj.weight','trajectory_correlation.k_proj.weight',
                 'trajectory_correlation.shared_score_log_scale'):
        p=dict(model.named_parameters())[name]; assert p.grad is not None and torch.isfinite(p.grad).all()
        norm=float(p.grad.float().norm()/4096);assert norm>0;gradients[name]=norm
    assert state_digest(model.state_dict())==before
    report={'loss':float(loss),'gradient_norms_unscaled':gradients,'state_unchanged':True,
            'optimizer_steps':0,'samples':len(batch['metadata']),'amp':'fp16 loss scale4096',
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'cache':str(prior)}
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':torch.set_num_threads(2);main(Path(sys.argv[1]).resolve())
