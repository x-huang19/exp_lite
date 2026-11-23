import numpy as np
import torch

from scripts.compare_dense_hann_dedup import suppress
from src.model.dense_hann_location_quality import quality_loss, quality_targets


def test_frozen_location_targets_and_masks():
    frequency = torch.tensor([[31.25,0.],[31.25,0.],[31.25,33.],
                              [30.5,31.5],[31.15,31.35],[0.,0.]])[:,:,None]
    activity = frequency>0
    valid = activity.clone()
    valid[2,1] = False
    batch = dict(f_hz=frequency,activity=activity,position_valid=valid,
                 position_interval_hz=frequency[...,None]+torch.tensor([-.5,.5]),
                 native_background_unknown=torch.tensor([False,True,False,False,False,False]))
    hz = torch.tensor([[30.4,31.,31.75,33.,34.]]).expand(6,-1,-1)
    prob = torch.full_like(hz,.99)
    target,mask = quality_targets(hz,prob,batch,.96)
    torch.testing.assert_close(target[0,0],torch.tensor([0.,2/3,1/3,0.,0.]))
    assert mask[0].all()
    assert not mask[1].any()
    assert not mask[2,0,3]
    assert not mask[3,0,1]
    assert not mask[4,0,1:3].any()
    assert mask[5].all() and not target[5].any()


def test_quality_reduction_weights_each_label_class_equally():
    logits=torch.zeros(1,4,requires_grad=True)
    truth=torch.tensor([[1.,0.,0.,0.]])
    valid=torch.tensor([[True,True,True,False]])
    quality_loss(logits,truth,valid).backward()
    torch.testing.assert_close(logits.grad,torch.tensor([[-.25,.125,.125,0.]]))
    positives=torch.tensor([[True,False,False,False]])
    torch.testing.assert_close(quality_loss(logits,truth,positives),torch.log(torch.tensor(2.)))


def test_quality_rank_does_not_change_candidate_admission():
    hz=np.array([[100.4],[100.8],[101.2]])
    p=np.array([[.98],[.97],[.90]])
    score=np.array([[.10],[.90],[.90]])
    assert suppress(hz,p,.96)[:,0].tolist()==[False,True,False]
    assert suppress(hz,p,.96,rank=score)[:,0].tolist()==[True,False,False]
