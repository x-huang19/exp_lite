import torch

from scripts.single_band_activity_only import (
    activity_head, activity_loss, activity_supervision, frozen_parameters_equal, merged_readout,
)


def test_extra_bce_changes_only_the_anchored_active_single_slot():
    shape = (4,4,2)
    activity = torch.zeros(shape,dtype=torch.bool)
    activity[0,0,0] = activity[2,0,0] = True
    activity[3,:2] = True
    present = activity.any(-1)
    truth = activity.float()*120.
    truth[3,1] = 150.
    center = truth[:,[1,2,0,3]]
    batch = dict(f_hz=truth,activity=activity,present=present,anchor=activity,
                 native_background_unknown=torch.tensor([False,False,True,False]))
    order, labels, mask, extra = activity_supervision(center,batch)
    assert mask.sum().item() == 26 and extra.sum().item() == 1 and order[0,0] == 2
    z = torch.zeros(shape,requires_grad=True)
    raw = torch.autograd.grad(activity_loss(z,order,labels,mask,torch.zeros_like(extra)),z)[0]
    actual = torch.autograd.grad(activity_loss(z,order,labels,mask,extra),z)[0]
    expected = raw.clone()
    expected[0,2,0] *= 2
    torch.testing.assert_close(actual,expected)


def test_merge_preserves_all_non_activity_rows():
    readout = torch.nn.Conv2d(3,12,1)
    head = activity_head(readout)
    original = {"readout.weight":readout.weight,"readout.bias":readout.bias}
    weight,bias = merged_readout(readout,head)
    torch.testing.assert_close(weight,readout.weight,atol=0.,rtol=0.)
    torch.testing.assert_close(bias,readout.bias,atol=0.,rtol=0.)
    with torch.no_grad():
        head.weight.add_(1.)
    weight,bias = merged_readout(readout,head)
    assert frozen_parameters_equal(original,{"readout.weight":weight,"readout.bias":bias})
    assert not torch.equal(weight,readout.weight)
