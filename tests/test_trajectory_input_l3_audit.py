import pytest
import torch
from scripts.trajectory_input_l3_audit import sample_physical,stable


@pytest.mark.parametrize('stride',[(1,1),(2,1),(4,2)])
def test_physical_sampling_origin_fractional_and_stride_shift(stride):
    ts,fs=torch.meshgrid(torch.arange(8),torch.arange(9),indexing='ij')
    feature=(10*ts*stride[0]+fs*stride[1]).float()[None]
    times=torch.tensor([0.,stride[0]*2.25,stride[0]*3.25]);freq=torch.tensor([0.,stride[1]*3.5,stride[1]*3.5])
    values,valid=sample_physical(feature,times,freq,stride)
    assert valid.all() and torch.allclose(values[0],10*times+freq,atol=1e-5)
    assert torch.allclose(values[0,2]-values[0,1],torch.tensor(10.*stride[0]))
    _,valid=sample_physical(feature,[-.1,7*stride[0],7*stride[0]+.1],[0.,8*stride[1],8*stride[1]],stride)
    assert valid.tolist()==[False,True,False]


def test_trigger_stability_is_fixed_not_best_lag():
    assert stable([{'margin':x} for x in [1.,1.,1.,-1.]])
    assert not stable([{'margin':x} for x in [1.,-1.,-1.,-1.]])
    assert not stable([{'margin':x} for x in [1.,1.,1.]])
    assert type(stable([{'margin':x} for x in [-1.,-1.,-1.,-1.]])) is bool
