import numpy as np
import torch

from src.metrics.single_band_stages import false_count
from src.model.single_band_tracks import single_band_loss


def test_permuting_physical_rows_preserves_assignment_and_empty_scene_teaches_silence():
    torch.manual_seed(42)
    freq = torch.tensor([150., 82., 90., 207.])[None, :, None].expand(1,4,3)
    active = torch.ones_like(freq, dtype=torch.bool)
    truth = dict(f_hz=freq, activity=active, anchor=active, position_valid=active,
                 present=torch.ones(1,4,dtype=torch.bool), shape_valid=active,
                 band_start_hz=freq.long()-8, native_background_unknown=torch.zeros(1,dtype=torch.bool),
                 q=torch.randn(1,4,3,17).softmax(-1))
    out = dict(f_hz=freq[:, [1,2,0,3]]+.2, activity_logits=torch.ones(1,4,3,requires_grad=True),
               shape_logits=torch.randn(1,4,3,256,requires_grad=True))
    permuted = {key:(v[:, [3,2,0,1]] if v.ndim>=2 else v) for key,v in truth.items()}
    torch.testing.assert_close(single_band_loss(out,truth,"f+q"),single_band_loss(out,permuted,"f+q"))
    empty = {key:torch.zeros_like(value) for key,value in truth.items()}
    single_band_loss(out,empty,"f+q").backward()
    assert torch.all(out["activity_logits"].grad>0)
    assert not out["shape_logits"].grad.any()


def test_duplicate_confirmed_track_counts_as_false_with_an_empty_scene_control():
    truth = np.array([[82.,82.],[90.,90.]])
    sample = dict(f_hz=truth,activity=np.ones_like(truth,dtype=bool),
                  position_valid=np.ones_like(truth,dtype=bool),
                  position_interval_hz=np.stack([truth-.5,truth+.5],axis=-1),
                  native_background_unknown=False)
    tracks = np.vstack((truth, truth[0]+.1))
    assert false_count(tracks,sample)==1
    assert false_count(tracks,dict(f_hz=truth[:0]))==3


def test_isolated_balance_changes_only_known_single_scene_activity_gradients():
    shape = (3,4,2)
    active = torch.zeros(shape,dtype=torch.bool)
    active[0,0] = True
    active[2,0] = True
    present = active.any(-1)
    truth_hz = active.float()*120
    batch = dict(f_hz=truth_hz,activity=active,anchor=active,position_valid=active,
                 present=present,shape_valid=active,band_start_hz=truth_hz.long()-8,
                 native_background_unknown=torch.tensor([False,False,True]),
                 h=torch.zeros(3,4,2,17).softmax(-1))
    out = dict(f_hz=truth_hz.clone().requires_grad_(),activity_logits=torch.zeros(shape,requires_grad=True),
               shape_logits=torch.zeros(3,4,2,256,requires_grad=True))
    variables = tuple(out.values())
    original = torch.autograd.grad(single_band_loss(out,batch,"f+h"),variables)
    variant = torch.autograd.grad(single_band_loss(out,batch,"f+h",balance_isolated=True),variables)
    torch.testing.assert_close(original[0],variant[0])
    torch.testing.assert_close(original[2],variant[2])
    torch.testing.assert_close(variant[1][0,0],original[1][0,0]*2)
    torch.testing.assert_close(variant[1][0,1:],original[1][0,1:]*(2/3))
    torch.testing.assert_close(variant[1][1:],original[1][1:])
    assert not variant[1][2,1:].any()
