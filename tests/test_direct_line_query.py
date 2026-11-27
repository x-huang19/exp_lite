import torch

from src.model.direct_line_query import (
    DirectLineQuery, SLOTS, independent_sources, local_negative, objective, readout, report_labels, report_mask,
)


def sample(n, real=False):
    frequency=(torch.arange(SLOTS,dtype=torch.float32)*3+45)[None,:,None].expand(1,SLOTS,6).clone()
    present=(torch.arange(SLOTS)<n)[None,:]
    active=present[...,None].expand_as(frequency).clone()
    localizable=active.clone()
    if n:
        localizable[:,0,2:4]=False
        active[:,0,3]=False
    off=torch.zeros_like(active)
    off[:,0,3]=n>0
    return dict(f_hz=frequency, present=present, activity=active, position_valid=localizable,
        attribution_valid=localizable, mixture_peak_hz=frequency, audited_off=off,
        before=torch.tensor([[True,True,False,False,False,False]]),
        native_background_unknown=torch.tensor([real]))


def test_loss_masks_center_in_valley_and_reuses_source_slot_after_valley():
    model=DirectLineQuery(4)
    batch=sample(SLOTS)
    result=model(torch.randn(1,4,6,256))
    result["center"].retain_grad()
    result["offset"].retain_grad()
    loss,_,counts=objective(result,batch)
    assert loss.isfinite() and counts[0,2]==SLOTS
    assert counts[0,5]==counts[0,6]==1
    loss.backward()
    rows=(result["center"].grad.abs().sum(0).sum(-1)>0)
    assert (rows[:,2:4].sum(1)==0).sum()==1
    masked=torch.where(rows[:,2:4].sum(1)==0)[0][0]
    assert rows[masked,[0,1,4,5]].all()
    assert result["offset"].grad[0,masked,2:4].abs().sum()==0


def test_empty_and_unknown_background_have_distinct_slot_masks():
    model=DirectLineQuery(4)
    result=model(torch.randn(1,4,6,256))
    hz,prob,state=readout(result)
    assert hz.shape==prob.shape==state.shape==(1,SLOTS,6) and torch.isfinite(hz).all()
    loss,_,counts=objective(result,sample(0))
    assert loss.isfinite() and counts[0,1]==SLOTS and counts[:,3:5].sum()==0
    loss,_,counts=objective(result,sample(1,real=True))
    assert loss.isfinite() and counts[1,1]==counts[1,2]==1


def test_expanded_slot_activation_and_reliable_center_mask():
    model = DirectLineQuery(4,num_queries=32)
    batch = sample(SLOTS)
    batch["attribution_valid"][0,0,1] = False
    batch["audited_ref"] = torch.zeros_like(batch["activity"])
    batch["position_interval_hz"] = torch.stack((batch["f_hz"]-.5,batch["f_hz"]+.5),dim=-1)
    result = model(torch.randn(1,4,6,256))
    result["center"].retain_grad()
    loss,_,counts = objective(result,batch,expanded=True)
    loss.backward()
    assert loss.isfinite() and counts[0,2]==9 and counts[0,8]==23
    rows = result["center"].grad[0].abs().sum(-1)>0
    weak = torch.nonzero(rows[:,0] & ~rows[:,1]).flatten()
    assert weak.numel()==1 and not rows[weak,2:4].any() and rows[weak,4:].all()
    hz,score,winner = readout(result)
    assert hz.shape==score.shape==winner.shape==(1,32,6)
    score = torch.tensor([[.5,.8,.8],[.1,.4,.7],[.9,.9,.9]])
    winner = torch.tensor([[0,0,0],[0,0,0],[1,2,1]])
    assert report_mask(score,winner,.5).sum(0).tolist()==[0,1,2]


def test_audited_real_local_loss_masks_existence_and_overlap():
    batch = sample(2,real=True)
    batch["audited_ref"] = torch.zeros_like(batch["activity"])
    batch["audited_ref"][0,0,:2] = True
    batch["f_hz"][0,1,1] = 46
    batch["position_interval_hz"] = torch.stack((batch["f_hz"]-.5,batch["f_hz"]+.5),dim=-1)
    instance = torch.tensor([[True,True,False]])
    output = dict(instance=torch.zeros(1,3,requires_grad=True),
                  state=torch.zeros(1,3,6,3,requires_grad=True),
                  center=torch.zeros(1,3,6,256),offset=torch.zeros(1,3,6,256))
    output["center"][0,2,:,15] = 8
    loss,selected = local_negative(output,batch,instance,batch["activity"],batch["attribution_valid"],torch.tensor([True]))
    assert selected.nonzero().tolist()==[[0,2,0],[0,2,3]]
    loss.backward()
    assert output["instance"].grad.abs().sum()==0
    assert output["state"].grad.abs().sum(-1).ne(0).nonzero().tolist()==selected.nonzero().tolist()


def test_switch_targets_keep_the_strong_center_and_reserve_the_weak_slot():
    batch = sample(2,real=True)
    batch["shape_valid"] = batch["activity"].clone()
    batch["attribution_valid"][0,1,2:4] = False
    batch["after"] = torch.tensor([[False,False,False,False,True,True]])
    batch["common_anchors"] = torch.zeros_like(batch["activity"])
    batch["common_anchors"][0,0,:2] = True
    batch["audited_ref"] = torch.zeros_like(batch["activity"])
    batch["mixture_peak_hz"] = batch["mixture_peak_hz"].clone()
    batch["mixture_peak_hz"][0,0,2] = 48.
    batch["mixture_peak_hz"][0,0,3] = torch.nan
    batch["position_interval_hz"] = torch.stack((batch["f_hz"]-.5,batch["f_hz"]+.5),dim=-1)
    batch["position_interval_hz"][0,0,2] = torch.tensor([44.5,48.5])
    reliable,anchor = independent_sources(batch,batch["activity"])
    assert reliable[0,0].tolist()==[True,True,False,False,True,True]
    assert reliable[0,1].all() and anchor[0,0].nonzero().flatten().tolist()==[0,1]

    centers = torch.zeros(1,SLOTS,6,256)
    for k,f in enumerate((45,48,45,65)):
        centers[0,k,:,f-30] = 9.
    centers[0,2,:2,15] = 5.
    out = dict(instance=torch.zeros(1,SLOTS),state=torch.zeros(1,SLOTS,6,3),
               center=centers.requires_grad_(),offset=torch.zeros_like(centers),
               report=torch.zeros(1,SLOTS,6,requires_grad=True))
    pair = (torch.tensor([0,0]),torch.tensor([0,1]),torch.tensor([0,1]))
    positive,(off,duplicate,wrong,background) = report_labels(out,batch,reliable,batch["activity"],pair)
    assert positive[0,0].tolist()==[True,True,False,False,True,True]
    assert positive[0,1].all() and not positive[0,2:].any()
    assert off[0,0,3] and off[0,2,3] and not off[:,:,[0,1,2,4,5]].any()
    assert duplicate[0,2].tolist()==[True,True,False,False,True,True]
    assert not wrong.any() and not background.any()
    loss,_,_ = objective(out,batch,expanded=True)
    loss.backward()
    assert out["center"].grad[0,0,2:4].abs().sum()==0
    assert out["center"].grad[0,0,4:].abs().sum()>0
    assert out["center"].grad[0,1,3].abs().sum()>0
    assert out["report"].grad[0,3].abs().sum()==0

    batch["f_hz"][0,0,2] = 47.75
    reliable,_ = independent_sources(batch,batch["activity"])
    assert not reliable[0,:2,2].any()


def test_new_report_does_not_gate_the_center_or_change_shared_initialization():
    torch.manual_seed(42)
    a = DirectLineQuery(4,32)
    torch.manual_seed(42)
    b = DirectLineQuery(4,32,source_report=True)
    assert all(torch.equal(p,b.state_dict()[k]) for k,p in a.state_dict().items())
    features = torch.randn(1,4,6,256)
    out = b(features)
    out["state"] = torch.stack((torch.zeros_like(out["report"]),torch.ones_like(out["report"]),
                                torch.zeros_like(out["report"])),dim=-1)
    _,p,winner = readout(out)
    assert (winner==1).all() and torch.equal(p,out["report"].sigmoid())


def test_switch_scoring_uses_distinct_on_points_and_only_extra_off_points():
    import numpy as np
    from scripts.direct_line_query_switch import grade_pair

    truth = np.array([[45.,45.],[46.,46.]])
    on = np.array([[45.,45.],[46.,np.nan]])
    off = np.array([[45.6,45.6],[np.nan,45.]])
    frames = grade_pair(on,off,truth,[0,1])
    assert frames[0]["success"] and not frames[0]["off_weak_extra"]
    assert not frames[1]["success"] and frames[1]["off_weak_extra"] and frames[1]["on_strong_miss"]


def test_extracted_report_features_reproduce_frozen_logits():
    model = DirectLineQuery(4,32,source_report=True).eval().requires_grad_(False)
    with torch.inference_mode():
        out = model(torch.randn(1,4,6,256),return_report_features=True)
        assert out["report_features"].shape==(1,32,6,96)
        assert torch.equal(model.report(out["report_features"]).squeeze(-1).float(),out["report"])


def test_pair_ranking_uses_only_the_matched_weak_and_highest_off_residue():
    from scripts.direct_line_query_ranking import pair_masks, ranking_loss

    on = torch.tensor([[[0,0,-1,0],[1,1,1,-1]]])
    off = torch.tensor([[[-1,-1,-1,-1],[1,1,1,1]]])
    residue = torch.tensor([[[True,False,True,True],[True,True,True,True],[True,False,True,True]]])
    weak,mask,reasons = pair_masks(on,off,residue,torch.ones((1,4),dtype=torch.bool))
    assert weak.tolist()==[[0,-1,-1,-1]] and not mask[:,1].any()
    assert [m.nonzero()[:,1].tolist() for m in reasons]==[[2],[3],[1],[0]]
    a = torch.zeros(1,3,4,requires_grad=True)
    b = torch.tensor([[[1.,1.,1.,1.],[4.,4.,4.,4.],[2.,2.,2.,2.]]],requires_grad=True)
    loss = ranking_loss(a,b,weak,mask)
    loss.backward()
    assert a.grad[0,0,0]<0 and b.grad[0,2,0]>0
    assert a.grad.nonzero().tolist()==[[0,0,0]] and b.grad.nonzero().tolist()==[[0,2,0]]
    zero = ranking_loss(a,b,torch.full_like(weak,-1),mask)
    assert zero==0 and all(not x.any() for x in torch.autograd.grad(zero,(a,b)))
