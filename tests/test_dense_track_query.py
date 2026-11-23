import numpy as np
import torch

from src.model.dense_track_query import DenseTrackQuery, decode, objective, pack_candidates


def test_one_to_one_decode_keeps_original_cells_and_allows_empty_and_missing():
    hz = np.broadcast_to(np.arange(30., 33.)[:, None], (3, 3))
    cell = np.array([[0, 1], [2, 3], [3, 3]])
    valid = cell < 3
    logits = np.zeros((4, 3, 3))
    logits[0, 0, :2], logits[1, 0, :2] = [3., 1.], [4., 2.]
    logits[2, 1, 0] = 2.
    states = np.zeros((4, 3, 3))
    states[2, 1, 1] = 3.  # Unresolved, even though a candidate wins its pointer.
    tracks, keep = decode(cell, valid, logits, states, hz)
    np.testing.assert_array_equal(keep.sum(0), [2, 0, 0])
    np.testing.assert_array_equal(np.sort(tracks[np.isfinite(tracks)]), [30., 31.])


def test_loss_accepts_duplicate_candidates_and_masks_unobservable_valley():
    grid = torch.arange(30., 38.)
    hz = grid[None, None].expand(4, 6, 8).clone()
    score = torch.zeros_like(hz)
    score[0, :, [2, 3]] = .99
    hz[0, :, 3] = 32.6
    score[1, :, [2, 4]] = .99
    score[3, :, [2, 4]] = .99
    score[3, 3, :]=0.
    f = torch.zeros(4, 4, 6)
    f[:, 0], f[:, 1] = 32., 34.
    present = torch.tensor([[1,0,0,0],[1,1,0,0],[0,0,0,0],[1,1,0,0]],dtype=torch.bool)
    active = present[...,None].expand_as(f).clone()
    loc = active.clone()
    loc[3,:,2:4] = False
    active[3,0,3] = False
    off = torch.zeros_like(loc)
    off[3,0,3] = True
    batch = dict(f_hz=f,activity=active,present=present,position_valid=loc,attribution_valid=loc,
                 position_interval_hz=torch.stack((f-.5,f+.5),dim=-1),
                 mixture_peak_hz=f,before=torch.arange(6)[None].expand(4,-1)<2,audited_off=off,
                 native_background_unknown=torch.zeros(4,dtype=torch.bool))
    packed = pack_candidates(hz,score)
    assert packed[3].sum(dim=-1)[0].tolist() == [2] * 6
    assert not packed[3][2].any()
    torch.manual_seed(42)
    model = DenseTrackQuery()
    logits,states = model(*packed)
    loss,counts = objective(logits,states,packed,batch)
    assert loss.isfinite() and counts[2]==5
    assert counts[5]==2 and counts[6]==1
    assert counts[7]>=4  # Complete-annotation empty scene.
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
