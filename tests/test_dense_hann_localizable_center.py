import torch

from src.model.dense_hann_localizable_center import center_targets
from src.model.dense_hann_location_quality import quality_loss


def inputs(frequencies, localizable, intervals, *, real=False):
    hz = torch.arange(30, 40, dtype=torch.float32)[None, None]
    p = torch.zeros_like(hz)
    batch = dict(f_hz=torch.tensor(frequencies)[None, :, None],
                 activity=torch.ones(1, len(frequencies), 1, dtype=torch.bool),
                 position_valid=torch.tensor(localizable, dtype=torch.bool)[None, :, None],
                 position_interval_hz=torch.tensor(intervals).reshape(1, len(frequencies), 1, 2),
                 valid=torch.ones_like(p, dtype=torch.bool),
                 native_background_unknown=torch.tensor([real]))
    return hz, p, batch


def test_single_owner_and_duplicate_are_binary_with_strict_gate():
    hz, p, batch = inputs([32.45], [True], [[31.95, 32.95]])
    hz[..., 3] = 32.6
    p[..., [2, 3, 8]] = .95
    p[..., 9] = .90
    target, known, audit = center_targets(hz, p, batch, .90)
    assert target[known].tolist() == [1., 0., 0.]
    assert torch.where(known)[-1].tolist() == [2, 3, 8]
    assert audit["duplicate_negative"] == audit["background_negative"] == 1
    p[..., 2] = .90
    target, known, audit = center_targets(hz, p, batch, .90)
    assert torch.where(known)[-1].tolist() == [8]
    assert audit["missing_center"] == audit["ignored"] == 1


def test_unknown_edges_and_collisions_are_ignored():
    hz, p, batch = inputs([32.1, 32.3], [True, True], [[31.6, 32.6], [31.8, 32.8]])
    p[..., [2, 3, 8]] = .95
    assert torch.where(center_targets(hz, p, batch, .90)[1])[-1].tolist() == [8]
    hz, p, batch = inputs([32.9], [False], [[32.4, 33.4]])
    p[..., [2, 3, 8]] = .95
    assert torch.where(center_targets(hz, p, batch, .90)[1])[-1].tolist() == [8]


def test_resolved_neighbors_stay_positive_on_real_recordings():
    hz, p, batch = inputs([32.1, 34.1], [True, True], [[31.6, 32.6], [33.6, 34.6]], real=True)
    p[..., [2, 4, 8]] = .95
    target, known, audit = center_targets(hz, p, batch, .90)
    assert torch.where(known)[-1].tolist() == [2, 4]
    assert target[known].tolist() == [1., 1.]
    assert audit["background_negative"] == 0
    loss = quality_loss(torch.zeros_like(target, requires_grad=True), target, known)
    assert loss.isfinite()
    loss.backward()
