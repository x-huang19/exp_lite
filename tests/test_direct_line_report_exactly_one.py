import torch

from src.model.direct_line_report_exactly_one import (
    exactly_one_by_view, group_terms, sample_profile, source_owners, temporal_profile,
)


def test_along_track_sampling_uses_each_frames_center_and_repeats_edges():
    raw = torch.arange(256.).view(1, 1, 1, -1).expand(1, 1, 3, 256)
    bands = torch.cat((raw, 2 * raw), dim=1)
    hz = torch.tensor([[[30.25, 100.75, 285.]]])
    sampled = sample_profile(bands, hz)
    torch.testing.assert_close(sampled[0, 0, :, 16:18], torch.tensor([[.25, .5], [70.75, 141.5], [255., 510.]]))
    assert sampled[0, 0, 0, 0] == 0 and sampled[0, 0, 2, -1] == 510
    patches = temporal_profile(sampled).reshape(1, 1, 3, 3, 34)
    assert torch.equal(patches[0, 0, 1], sampled[0, 0])
    assert torch.equal(patches[0, 0, 0, 0], patches[0, 0, 0, 1])
    assert torch.equal(patches[0, 0, -1, -1], patches[0, 0, -1, 1])


def test_owners_keep_audited_strong_and_mask_shared_or_unknown_centers():
    # Open dual, weak off, unresolved weak band, shared ambiguity.
    truth = torch.tensor([[[100., 100., 100., 100.], [103., 103., 103., 100.5]]])
    active = torch.tensor([[[True, False, True, True], [True, True, True, True]]])
    reliable = torch.tensor([[[True, False, False, True], [True, True, True, True]]])
    hz = torch.tensor([[[100., 100., 100., 100.], [100.3, 100.3, 101.4, 100.3],
                        [103., 103., 103., 100.5], [103.1, 103.1, 103.1, 103.1]]])
    intervals = torch.stack((truth - 1.5, truth + 1.5), dim=-1)
    wrong = torch.zeros_like(hz, dtype=torch.bool)
    wrong[:, 3, 0] = True
    owners, _ = source_owners(hz, dict(f_hz=truth, position_interval_hz=intervals), reliable, active, wrong)
    assert owners[0].tolist() == [[0, -1, -1, -1], [0, -1, -1, -1],
                                 [1, 1, 1, -1], [-1, 1, 1, -1]]


def test_exactly_one_loss_rewards_each_distinct_source_and_ignores_excluded_slots():
    owners = torch.tensor([[[0], [0], [1], [-1]]])
    positives = torch.tensor([[[True], [False], [True], [False]]])
    every = torch.tensor([[[5.], [5.], [5.], [10.]]], requires_grad=True)
    one = every.detach().clone()
    one[:, 1] = -5
    loss, valid = exactly_one_by_view(every, owners, positives)
    improved, _ = exactly_one_by_view(one, owners, positives)
    assert valid.item() and loss > improved
    loss.backward()
    assert every.grad[0, 1, 0] > 0
    assert every.grad[0, 2, 0] == every.grad[0, 3, 0] == 0
    terms, support = group_terms(one, owners, positives)
    p = one[0, :2, 0].sigmoid()
    expected = -(p[0] * (1 - p[1]) + p[1] * (1 - p[0])).log()
    assert support.sum() == 1
    torch.testing.assert_close(terms[support][0], expected, rtol=5e-5, atol=1e-6)
    empty, valid = exactly_one_by_view(one, torch.full_like(owners, -1), positives)
    assert empty.item() == 0 and not valid.item()
