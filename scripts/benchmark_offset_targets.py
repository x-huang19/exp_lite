#!/usr/bin/env python
"""Compare compiled and reference targets and gradients on fixed real metadata."""
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.motion_evidence_data import dataset
from src.loss.offset_positive_loss import OffsetPositiveLoss, _fill_compiled


def main(out):
    if _fill_compiled is None:raise RuntimeError('Numba is not available; compiled benchmark cannot run')
    torch.set_num_threads(1)
    cfg=OmegaConf.load(ROOT/'runs/motion_correspondence_20261104/diagnostic_v1/baseline_resolved_config.yaml')
    ds=dataset(cfg,'test',1800,'mixed')
    indices=[0,1,2,3,4,7,12,17,22,27,32,37,42,47,52,57]
    samples=[ds[i].metadata for i in indices]
    obj=OffsetPositiveLoss([1,2,4,8],[-3,-2,-1,0,1,2,3]);shape=(4,4,7,64,128)
    start=time.perf_counter();obj.targets(samples[:4],shape);compile_seconds=time.perf_counter()-start
    measurements=[];positive=0
    for start_index in range(0,len(samples),4):
        batch=samples[start_index:start_index+4]
        start=time.perf_counter();reference=obj._reference_targets(batch,shape);slow=time.perf_counter()-start
        start=time.perf_counter();fast=obj.targets(batch,shape);quick=time.perf_counter()-start
        np.testing.assert_array_equal(reference[0],fast[0]);np.testing.assert_array_equal(reference[1],fast[1]);assert reference[2]==fast[2]
        positive+=int(fast[1].sum())
        torch.manual_seed(start_index)
        logits=torch.randn(shape,requires_grad=True);other=logits.detach().clone().requires_grad_()
        def objective(x,result):
            labels,mask,_=result
            per=-(torch.from_numpy(labels)*torch.log_softmax(x,dim=2)).sum(dim=2)
            return per[torch.from_numpy(mask)].mean() if mask.any() else x.sum()*0
        loss=objective(logits,reference);new_loss=objective(other,fast)
        loss.backward();new_loss.backward()
        assert torch.equal(loss,new_loss) and torch.equal(logits.grad,other.grad)
        measurements.append({'reference_seconds':slow,'compiled_seconds':quick,'positive_queries':int(fast[1].sum())})
    summary={'indices':indices,'samples':len(samples),'batches':len(measurements),'shape':shape,
             'first_call_including_compilation_seconds':compile_seconds,'measurements':measurements,
             'reference_median_seconds':float(np.median([x['reference_seconds'] for x in measurements])),
             'compiled_median_seconds':float(np.median([x['compiled_seconds'] for x in measurements])),
             'positive_queries':positive,'labels_masks_counters_losses_gradients_exact':True,
             'scope':'CPU target construction; excludes online data generation, GPU compute and training end-to-end'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(summary,f,indent=2)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
