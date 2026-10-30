import torch
import torch.nn.functional as F
import pytest

from src.module.blocks.trajectory_correlation import TrajectoryCorrelation
from src.module.blocks.trajectory_aligned_mixer import TrajectoryAlignedMixer


def block():
    return TrajectoryCorrelation(4, 4, temporal_lags=[1, 2], frequency_offsets=[-2, -1, 0, 1, 2],
                                 structure_channels=28, candidate_score='shared_correlation')


def test_shared_score_moves_with_candidate_coordinates_and_direction():
    model=block(); torch.manual_seed(2)
    q=F.normalize(torch.randn(1,4,6,12),dim=1)
    k=F.normalize(torch.randn(1,4,6,12),dim=1)
    original,_=model._compute_correlation(q,k)
    right,_=model._compute_correlation(q,torch.roll(k,1,dims=-1))
    left,_=model._compute_correlation(q,torch.roll(k,-1,dims=-1))
    # Interior: shifting candidate features by one bin shifts their scores by
    # one offset slot, without introducing any offset-dependent parameters.
    torch.testing.assert_close(right[:,:,1:,2,5],original[:,:,:-1,2,5])
    torch.testing.assert_close(left[:,:,:-1,2,5],original[:,:,1:,2,5])
    assert model.shared_score_log_scale.exp().item()==1.
    assert model.offset_logits_head is None


def test_mask_and_gradients_with_partial_and_empty_candidates():
    torch.manual_seed(5); model=block(); x=torch.randn(2,4,6,12,requires_grad=True)
    output=model(x)
    torch.testing.assert_close(output['offset_logits'],output['trajectory_correlation'])
    mixer=TrajectoryAlignedMixer(4,temporal_lags=[1,2],frequency_offsets=[-2,-1,0,1,2],align_channels=4)
    lag=torch.full((2,2,6,12),.5)
    out,entropy=mixer._soft_align(x,output['offset_logits'],output['correlation_valid_mask'],lag)
    assert torch.isfinite(out).all() and torch.isfinite(entropy).all()
    assert torch.count_nonzero(out[:,:,-1])==0
    loss=out.square().mean();loss.backward()
    for p in (x,model.q_proj.weight,model.k_proj.weight,model.shared_score_log_scale):
        assert p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)>0


def test_legacy_default_and_unsupported_null_contract():
    torch.manual_seed(3); a=TrajectoryCorrelation(4,4,temporal_lags=[1],frequency_offsets=[-1,0,1])
    torch.manual_seed(3); b=TrajectoryCorrelation(4,4,temporal_lags=[1],frequency_offsets=[-1,0,1],candidate_score='category')
    x=torch.randn(1,4,4,8)
    for key in ('trajectory_correlation','offset_logits','trajectory_confidence','correlation_valid_mask'):
        assert torch.equal(a(x)[key],b(x)[key])
    with pytest.raises(ValueError,match='without null'):
        TrajectoryCorrelation(4,4,null_enabled=True,candidate_score='shared_correlation')
