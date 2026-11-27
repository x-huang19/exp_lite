import torch

from scripts.near_weak_fair_inputs import phase_order, reference_batches
from scripts.near_weak_fair_train import mother_weights, weighted_fld_parts
from scripts.single_band_fldnet_baseline import local_structure_loss


def test_auxiliary_views_do_not_change_primary_order_or_weight():
    protocol = {"order": [[i, 9 if i==2 else -1] for i in range(8)]}
    first = phase_order(protocol,1)
    later = phase_order(protocol,2)
    assert list(reference_batches(first))==[list(range(8))]
    assert list(reference_batches(later))==[list(range(8))+[9]]
    assert mother_weights(first) is None
    weights = mother_weights(later)
    assert len(weights)==9 and weights[2]==weights[-1]==.5 and sum(weights)==8.


def test_fldnet_pair_halves_equal_one_identical_single_view():
    logits = torch.zeros((2,5,5))
    logits[0,2] = torch.arange(5,dtype=torch.float32)
    target = torch.zeros_like(logits,dtype=torch.bool)
    target[:,2] = True
    known = torch.ones_like(target)
    a = weighted_fld_parts(logits,target,known,torch.ones(2))
    ids = [0,1,0]
    b = weighted_fld_parts(logits[ids],target[ids],known[ids],torch.tensor([.5,1.,.5]))
    for old,new in zip(a,b):
        torch.testing.assert_close(old,new)


def test_fldnet_empty_view_does_not_overflow_in_half_precision():
    logits = torch.full((2,256,256),-8.,dtype=torch.float16,requires_grad=True)
    target = torch.zeros_like(logits,dtype=torch.bool)
    target[1,128,128] = True
    known = torch.ones_like(target)
    assert torch.isfinite(logits).all() and torch.isneginf(logits[0].sum())

    bce, structure = weighted_fld_parts(logits,target,known,torch.tensor([.5,1.]))
    expected = weighted_fld_parts(logits[1:],target[1:],known[1:],torch.ones(1))[1]
    empty_structure = local_structure_loss(logits[:1],target[:1],known[:1])
    torch.testing.assert_close(structure,expected)
    assert torch.isfinite(bce) and torch.isfinite(structure)
    assert empty_structure.item()==0.
    (bce + .3*structure + empty_structure).backward()
    assert torch.isfinite(logits.grad).all()


def test_mdl_microbatch_order_and_weights():
    from scripts.single_band_mdl_train import micro_batches

    weights = [1.,.5,1.,1.,.5]
    batches = list(micro_batches(len(weights),weights))
    assert [i for a,b,_ in batches for i in range(a,b)]==list(range(len(weights)))
    assert all(b-a<=2 and weights[a:b]==[weight]*(b-a) for a,b,weight in batches)
    assert list(micro_batches(8))==[(i,i+2,1) for i in range(0,8,2)]
