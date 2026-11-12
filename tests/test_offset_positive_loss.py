import numpy as np
import pytest
import torch
from src.loss.offset_positive_loss import OffsetPositiveLoss, _fill_compiled
from src.module.blocks.trajectory_aligned_mixer import TrajectoryAlignedMixer


def track(freq,role='target'):
    f=np.asarray(freq,dtype=np.float32);n=len(f)
    return {'role':role,'f_emit_hz':f,'active':np.ones(n,bool),'unknown':np.zeros(n,bool),
            'boundary':np.zeros(n,bool),'weak':np.zeros(n,bool)}


def metadata(tracks,frames=32,freqs=16):
    return [{'line_tracks':tracks,'valid_mask':np.ones((frames,freqs),bool),'frequency_resolution_hz':1.}]


def test_continuous_subcell_shift_not_floor_cell_difference():
    f=7.75+.125*np.arange(32);loss=OffsetPositiveLoss([1],[-1,0,1]);labels,mask,_=loss.targets(metadata([track(f)]),(1,1,3,8,8))
    assert mask[0,0,0,4]
    # f(0)=7.75, f(4)=8.25: floor cells differ by 1, delta/2=.25,
    # but source relative to nearest 8 Hz convolution anchor is +.125.
    np.testing.assert_allclose(labels[0,0,:,0,4],[0,.875,.125])


def test_legal_edge_renormalization_and_outside_search_skip():
    f=np.full(32,.5);f[4:]=.0;obj=OffsetPositiveLoss([1],[-1,0,1]);labels,mask,_=obj.targets(metadata([track(f)]),(1,1,3,8,8))
    assert mask[0,0,0,0];np.testing.assert_allclose(labels[0,0,:,0,0],[0,1,0])
    f=np.full(32,4.);f[4:]=10.;_,mask,reasons=obj.targets(metadata([track(f)]),(1,1,3,8,8))
    assert not mask[0,0,0,2] and reasons['outside_search']>0


def test_negative_motion_uses_negative_source_offset():
    f=np.full(32,8.);f[4:]=7.5
    labels,mask,_=OffsetPositiveLoss([1],[-1,0,1]).targets(metadata([track(f)]),(1,1,3,8,8))
    assert mask[0,0,0,4]
    np.testing.assert_allclose(labels[0,0,:,0,4],[.25,.75,0])


def test_off_unknown_and_competing_support_are_not_positive():
    f=np.full(32,6.);obj=OffsetPositiveLoss([1],[-2,-1,0,1,2]);t=track(f);t['active'][4:6]=False
    _,mask,_=obj.targets(metadata([t]),(1,1,5,8,8));assert not mask[0,0,0,3]
    t=track(f);t['unknown'][4]=True;_,mask,_=obj.targets(metadata([t]),(1,1,5,8,8));assert not mask[0,0,0,3]
    _,mask,reasons=obj.targets(metadata([track(f),track(f+1,'background_neighbor')]),(1,1,5,8,8))
    assert not mask[0,0,0,3] and reasons['query_conflict']+reasons['source_conflict']>0


def test_exact_readout_probabilities_reach_logits_and_empty_batch_is_safe():
    torch.manual_seed(11);m=TrajectoryAlignedMixer(4,temporal_lags=[1],frequency_offsets=[-1,0,1],align_channels=4)
    feature=torch.randn(1,4,8,8);logits=torch.randn(1,1,3,8,8,requires_grad=True)
    valid=torch.ones_like(logits,dtype=torch.bool);lag=torch.ones(1,1,8,8)
    _,_,p=m._soft_align(feature,logits,valid,lag,return_weights=True)
    loss_fn=OffsetPositiveLoss([1],[-1,0,1]);loss,logs=loss_fn(p,metadata([track(np.full(32,6.))]))
    assert logs['offset/positive'].item()>0 and torch.isfinite(loss)
    loss.backward();assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum()>0
    empty=logits.detach().clone().requires_grad_();_,_,p=m._soft_align(feature,empty,valid,lag,return_weights=True)
    z,info=loss_fn(p,[{'line_tracks':[]}]);z.backward()
    assert z.item()==0 and info['offset/positive'].item()==0 and torch.isfinite(empty.grad).all()


def test_missing_metadata_fails_explicitly():
    with pytest.raises(ValueError,match='metadata'):
        OffsetPositiveLoss([1],[-1,0,1]).targets(None,(1,1,3,8,8))


@pytest.mark.skipif(_fill_compiled is None, reason='optional Numba backend unavailable')
def test_compiled_matches_reference_on_ambiguous_random_tracks():
    rng=np.random.default_rng(521);obj=OffsetPositiveLoss([1,2],[-2,-1,0,1,2])
    for _ in range(12):
        tracks=[]
        for _ in range(4):
            t=track(rng.choice([.0,.5,3.,5.5,8.,10.,14.5],size=32)+rng.normal(0,.25,size=32))
            t['active']=rng.random(32)>.12;t['unknown']=rng.random(32)<.04;t['boundary']=rng.random(32)<.04
            tracks.append(t)
        batch=metadata(tracks);batch[0]['valid_mask']=rng.random((32,16))>.03
        expected=obj._reference_targets(batch,(1,2,5,8,8));actual=obj.targets(batch,(1,2,5,8,8))
        np.testing.assert_array_equal(expected[0],actual[0]);np.testing.assert_array_equal(expected[1],actual[1]);assert expected[2]==actual[2]


@pytest.mark.skipif(_fill_compiled is None, reason='optional Numba backend unavailable')
def test_actual_probability_loss_gradient_matches_reference(monkeypatch):
    obj=OffsetPositiveLoss([1],[-1,0,1]);batch=metadata([track(np.full(32,6.))])
    logits=torch.randn(1,1,3,8,8,requires_grad=True)
    other=logits.detach().clone().requires_grad_()
    new_loss,_=obj(torch.softmax(logits,dim=2),batch)
    monkeypatch.setattr(obj,'targets',obj._reference_targets)
    old_loss,_=obj(torch.softmax(other,dim=2),batch)
    new_loss.backward();old_loss.backward()
    assert torch.equal(new_loss,old_loss) and torch.equal(logits.grad,other.grad)


def test_unavailable_numba_uses_reference(monkeypatch):
    import src.loss.offset_positive_loss as module
    obj=OffsetPositiveLoss([1],[-1,0,1]);batch=metadata([track(np.full(32,6.))]);shape=(1,1,3,8,8)
    expected=obj._reference_targets(batch,shape)
    monkeypatch.setattr(module,'_fill_compiled',None)
    actual=obj.targets(batch,shape)
    np.testing.assert_array_equal(actual[0],expected[0]);np.testing.assert_array_equal(actual[1],expected[1]);assert actual[2]==expected[2]
