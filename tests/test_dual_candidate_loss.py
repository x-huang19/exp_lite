import numpy as np
import torch

from src.loss.bi_eg_pglg_loss import BiEGPGLGLoss, dual_candidate_loss


def sample():
    y = torch.zeros(1, 1, 2, 12)
    y[0, 0, :, [3, 8]] = 1
    tracks = []
    for i, f in enumerate([3., 8.]):
        tracks.append({'component_id': i, 'role': 'target' if i == 0 else 'background_neighbor',
                       'f_emit_hz': np.full(2, f), 'active': np.ones(2, bool),
                       'weak': np.full(2, i == 0, bool), 'true_off': np.zeros(2, bool),
                       'unknown': np.zeros(2, bool), 'boundary': np.zeros(2, bool)})
    return y, torch.ones_like(y), [{'pair_id': 'p', 'target_component_id': 0,
            'frequency_origin_hz': 0., 'frequency_resolution_hz': 1., 'line_tracks': tracks}]


def test_enabled_loss_has_finite_sparse_gradient_and_empty_h0():
    y, valid, meta = sample()
    z = torch.zeros_like(y, requires_grad=True)
    loss, logs = dual_candidate_loss(z, y, valid, meta)
    assert torch.isfinite(loss) and logs['dual_candidate_frames'] == 2
    loss.backward()
    assert torch.isfinite(z.grad).all() and torch.count_nonzero(z.grad) > 0
    empty = torch.zeros_like(y, requires_grad=True)
    result, logs = dual_candidate_loss(empty, torch.zeros_like(y), valid, [{'pair_id':'h0', 'line_tracks':[]}])
    result.backward()
    assert result == 0 and logs['dual_candidate_frames'] == 0 and torch.count_nonzero(empty.grad) == 0


def test_disabled_loss_exact_and_overlapping_windows_skipped():
    y, valid, meta = sample()
    a = {k: torch.randn_like(y, requires_grad=True) for k in ['seg', 'local']}
    b = {k: v.detach().clone().requires_grad_() for k, v in a.items()}
    x, xlogs = BiEGPGLGLoss({})(a, y, valid)
    z, zlogs = BiEGPGLGLoss({'dual_candidate': {'enable': False}})(b, y, valid)
    assert torch.equal(x, z) and xlogs.keys() == zlogs.keys()
    x.backward(); z.backward()
    assert all(torch.equal(a[k].grad, b[k].grad) for k in a)
    meta[0]['line_tracks'][1]['f_emit_hz'][:] = 5.
    v, logs = dual_candidate_loss(a['seg'], y, valid, meta)
    assert v == 0 and logs['dual_candidate_frames'] == 0


def test_pair_weights_ignore_number_of_eligible_frames():
    y, valid, meta = sample()
    other = sample()[2][0]
    other['pair_id'] = 'q'
    other['line_tracks'][0]['weak'][1] = False
    z = torch.zeros(2, 1, 2, 12, requires_grad=True)
    z.data[1] = 2.
    value, logs = dual_candidate_loss(z, y.repeat(2,1,1,1), valid.repeat(2,1,1,1), meta+[other])
    expected = (torch.nn.functional.softplus(torch.tensor(0.)) + torch.nn.functional.softplus(torch.tensor(-2.)))/2
    assert torch.allclose(value, expected)
    assert logs['dual_candidate_frames'] == 3 and logs['dual_candidate_pairs'] == 2
