import torch

from src.model.direct_line_query import DirectLineQuery, SLOTS, local_negative, objective, readout, report_mask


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
