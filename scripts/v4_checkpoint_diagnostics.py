#!/usr/bin/env python
"""One bounded validation/GT correspondence audit of an existing checkpoint.

Uses the first paired validation scene only. This is a mechanism diagnostic,
not a formal test result or an additional training run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from omegaconf import OmegaConf
from scripts.v4_mainline_evaluate import evaluation_dataset,save_figures,EVALUATION_VERSION
from scripts.trajlg_evaluate_checkpoint import load_model
from src.experiments.run_artifacts import write_json_atomic,build_provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--redraw',action='store_true',help='reuse frozen source/validation evidence to repair an offline plot')
    args=parser.parse_args()
    torch.set_num_threads(2)
    cfg=OmegaConf.load(args.config)
    # Snapshot bytes once so a concurrently updated last.ckpt cannot change
    # provenance between hashing and loading. The original file is read-only.
    prior_path=args.output/'validation_diagnostic.json'
    previous=json.loads(prior_path.read_text()) if prior_path.exists() else None
    if previous and not args.redraw:
        raise FileExistsError('completed diagnostic already exists; reuse its evidence')
    args.output.mkdir(parents=True,exist_ok=True)
    frozen=args.output/'source.ckpt'
    content=frozen.read_bytes() if frozen.exists() else args.checkpoint.read_bytes()
    if not frozen.exists():frozen.write_bytes(content)
    cache=args.output/'diagnostic_cache.pt'
    if cache.exists():
        cached=torch.load(cache,map_location='cpu')
        samples,losses=cached['samples'],cached['losses']
    else:
        model=load_model(cfg,str(frozen),args.device)
        dataset=evaluation_dataset(cfg,'validation')
        samples={};losses=[]
        for i in range(4):
          with torch.no_grad():
            sample=dataset[i]
            x=sample.network_input[None].to(args.device)
            y=sample.ground_truth[None].to(args.device)
            valid=sample.valid_mask[None].to(args.device)
            kwargs={'valid_mask':valid}
            if getattr(model,'corr_supervision_enabled',False):kwargs['line_metadata']=[sample.metadata]
            if previous:
                losses.append(previous['losses'][i])
            else:
                model.forward_val(x,y,**kwargs)
                losses.append({k:float(v) for k,v in model.last_loss_logs.items() if isinstance(v,torch.Tensor) and v.numel()==1})
            outputs=model(x)
            diag={key:outputs[key][0].detach().float().cpu().numpy() for key in
                  ('correspondence_probs','non_null_mass') if key in outputs}
            samples[sample.metadata['variant']]=(x[0].cpu().squeeze().numpy(),y[0].cpu().squeeze().numpy(),
                outputs['seg'][0].sigmoid().cpu().squeeze().numpy(),sample.metadata,diag)
        torch.save({'samples':samples,'losses':losses},cache)
    # A plotting guide only: an intermediate checkpoint has no frozen formal
    # val threshold yet. No binary detection gain is inferred from these plots.
    save_figures(samples,.5,args.output/'figures')
    checkpoint=torch.load(frozen,map_location='cpu')
    write_json_atomic(str(args.output/'validation_diagnostic.json'),{
        'evaluation_version':EVALUATION_VERSION,'provenance':build_provenance(str(ROOT)),
        'source_checkpoint':str(args.checkpoint),'snapshot':str(frozen),
        'checkpoint_sha256':hashlib.sha256(content).hexdigest(),'config':str(args.config),
        'checkpoint_epoch':checkpoint.get('epoch'),'global_step':checkpoint.get('global_step'),
        'population':'first validation pair A/B/C/D, no test or training',
        'plot_threshold':.5,'threshold_state':'uncalibrated guide only; not a performance comparison',
        'losses':losses})
    print(json.dumps({'epoch':checkpoint.get('epoch'),'global_step':checkpoint.get('global_step'),
                      'loss_corr':[row.get('loss_corr') for row in losses]},indent=2))


if __name__=='__main__':main()
