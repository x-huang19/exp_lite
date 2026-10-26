import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.loss.bi_eg_pglg_loss import BiEGPGLGLoss, line_balanced_local, masked_bce
from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from src.task.LineSpecDetec import LineSpecDetecTask
from tests.test_bi_eg_traj_lg_forward import _tiny_config


def _case(frequencies=(3.,), frames=4, bins=12, active=None):
    target = torch.zeros(1, 1, frames, bins)
    tracks = []
    for i, frequency in enumerate(frequencies):
        on = np.asarray(active[i] if active is not None else [True]*frames)
        target[0, 0, np.flatnonzero(on), int(np.floor(frequency))] = 1.
        tracks.append({'component_id': 10+i*3, 'f_emit_hz': np.full(frames, frequency),
                       'active': on, 'true_off': ~on, 'unknown': np.zeros(frames, bool),
                       'boundary': np.zeros(frames, bool), 'amplitude': np.full(frames, 100. if i else .01)})
    metadata = [{'frequency_origin_hz': 0., 'frequency_resolution_hz': 1., 'line_tracks': tracks}]
    outputs = {key: torch.zeros_like(target, requires_grad=True) for key in ['local', 'seg']}
    return outputs, target, torch.ones_like(target), metadata


def test_disabled_option_preserves_total_logs_and_gradients_exactly():
    outputs, y, valid, _ = _case((3., 8.))
    torch.manual_seed(3)
    outputs = {k: torch.randn_like(v, requires_grad=True) for k, v in outputs.items()}
    other = {k: v.detach().clone().requires_grad_() for k, v in outputs.items()}
    cfg = {'local': {'weight': .05}}
    a, al = BiEGPGLGLoss(cfg)(outputs, y, valid)
    cfg['local']['line_balanced'] = {'enable': False}
    b, bl = BiEGPGLGLoss(cfg)(other, y, valid, line_metadata=[None])
    assert torch.equal(a, b) and al.keys() == bl.keys()
    assert all(torch.equal(al[k], bl[k]) for k in al)
    a.backward(); b.backward()
    assert all(torch.equal(outputs[k].grad, other[k].grad) for k in outputs)


def test_single_line_equivalent_positive_budget_and_negative_supervision():
    outputs, y, valid, metadata = _case()
    value, logs = line_balanced_local(outputs, y, valid, metadata, location_weight=0.)
    assert torch.allclose(value, masked_bce(outputs['local'], y, valid))
    assert logs['line_positive_count'] == 1 and logs['line_location_coverage'] == 1
    value.backward()
    assert torch.isfinite(outputs['local'].grad).all()
    assert (outputs['local'].grad[y == 1] < 0).all()
    assert (outputs['local'].grad[y == 0] > 0).all()


def test_each_line_equal_total_positive_weight_despite_length_width_and_strength():
    outputs, y, valid, metadata = _case((3., 8.), active=[[True]*4, [True, False, False, False]])
    y[0, 0, 0, 9] = 1.  # Second line has a wider positive support, but fewer frames.
    loss, logs = line_balanced_local(outputs, y, valid, metadata, location_weight=0.)
    loss.backward()
    g = outputs['local'].grad
    assert torch.allclose(g[0, 0, :, 3].sum(), g[0, 0, 0, 8:10].sum())
    assert logs['line_positive_count'] == 2
    changed = copy.deepcopy(metadata)
    for tr in changed[0]['line_tracks']:
        tr['amplitude'] *= 10000
    again, _ = line_balanced_local(outputs, y, valid, changed, location_weight=0.)
    assert torch.equal(loss, again)


def test_disjoint_frequency_constraint_uses_seg_and_never_pushes_other_line_negative():
    outputs, y, valid, metadata = _case((3.3, 8.2))
    outputs['seg'].data[..., 4] = 3.
    value, logs = line_balanced_local(outputs, y, valid, metadata)
    value.backward()
    assert logs['loss_local_position'] > 0 and logs['line_location_count'] == 2
    assert torch.isfinite(outputs['seg'].grad).all()
    assert outputs['seg'].grad[..., 4].sum() > 0  # Reduce displaced mass at 4 Hz.
    assert (outputs['local'].grad[y == 1] < 0).all()
    assert torch.count_nonzero(outputs['seg'].grad[..., [0, 1, 5, 6, 10, 11]]) == 0


@pytest.mark.parametrize('frequencies', [(4., 5.), (4., 6.)])
def test_overlapping_supports_skip_location_and_do_not_forge_a_valley(frequencies):
    outputs, y, valid, metadata = _case(frequencies)
    value, logs = line_balanced_local(outputs, y, valid, metadata)
    value.backward()
    assert logs['line_overlap_skips'] == 8 and logs['line_location_frames'] == 0
    assert logs['loss_local_position'] == 0 and outputs['seg'].grad.abs().sum() == 0
    assert (outputs['local'].grad[y == 1] < 0).all()


def test_true_off_remains_negative_and_never_gets_a_position_constraint():
    outputs, y, valid, metadata = _case(active=[[True, False, True, False]])
    value, logs = line_balanced_local(outputs, y, valid, metadata)
    value.backward()
    assert logs['line_location_frames'] == 2
    assert (outputs['local'].grad[0, 0, [1, 3], 3] > 0).all()
    assert outputs['seg'].grad[0, 0, [1, 3]].abs().sum() == 0


def test_h0_keeps_original_negative_loss_and_finite_graph_connected_gradients():
    outputs, y, valid, metadata = _case(())
    value, logs = line_balanced_local(outputs, y, valid, metadata)
    assert torch.equal(value, masked_bce(outputs['local'], y, valid))
    value.backward()
    assert logs['line_positive_count'] == logs['line_location_frames'] == 0
    assert (outputs['local'].grad > 0).all() and outputs['seg'].grad.abs().sum() == 0


def test_unknown_boundary_invalid_and_frequency_origin_are_respected():
    outputs, y, valid, metadata = _case((3.4,))
    metadata[0]['frequency_origin_hz'] = 20.
    metadata[0]['line_tracks'][0]['f_emit_hz'] += 20
    metadata[0]['line_tracks'][0]['unknown'][0] = True
    metadata[0]['line_tracks'][0]['boundary'][1] = True
    valid[0, 0, :2, 3] = 0
    valid[0, 0, 2, 4] = 0  # Whole localization window must be valid.
    value, logs = line_balanced_local(outputs, y, valid, metadata)
    value.backward()
    assert logs['line_location_frames'] == 1
    assert outputs['local'].grad[0, 0, :2, 3].abs().sum() == 0


def test_metadata_and_output_grid_fail_loudly_when_enabled():
    outputs, y, valid, metadata = _case()
    with pytest.raises(ValueError, match='line_metadata'):
        line_balanced_local(outputs, y, valid, None)
    outputs['local'] = outputs['local'][..., ::2]
    with pytest.raises(ValueError, match='native full-resolution'):
        line_balanced_local(outputs, y, valid, metadata)


def test_unrepresentable_position_and_edge_window_are_skipped():
    outputs, y, valid, metadata = _case((3.,))
    metadata[0]['frequency_resolution_hz'] = 2.
    metadata[0]['line_tracks'][0]['f_emit_hz'] *= 2
    _, logs = line_balanced_local(outputs, y, valid, metadata)
    assert logs['line_location_candidates'] == 4 and logs['line_location_frames'] == 0
    metadata[0]['frequency_resolution_hz'] = 1.
    metadata[0]['line_tracks'][0]['f_emit_hz'][:] = 0.
    y.zero_(); y[..., 0] = 1.
    _, logs = line_balanced_local(outputs, y, valid, metadata)
    assert logs['line_location_frames'] == 0


def test_model_crop_wiring_keeps_gt_out_of_forward_and_flag_enables_metadata():
    cfg = _tiny_config()
    cfg.pglg['experiment_variant'] = 'A2'
    cfg.pglg['trajectory_correlation']['frequency_offsets'] = [0]
    cfg.loss = {'local': {'weight': .05, 'line_balanced': {'enable': True}}}
    model = BiEGTrajLGNet(cfg)
    outputs, y, valid, metadata = _case()
    calls = []
    def forward(x):
        calls.append(x.shape)
        return outputs
    model.forward = forward
    _, loss = model.forward_train(torch.ones_like(y), y, valid_mask=valid, line_metadata=metadata)
    loss.backward()
    assert model.line_balanced_supervision_enabled and calls == [y.shape]
    assert model.last_loss_logs['line_positive_count'] == 1
    cfg.pglg['local_encoder']['downsample_strides'][0] = [1, 2]
    with pytest.raises(ValueError, match='native L1'):
        BiEGTrajLGNet(cfg)


@pytest.mark.parametrize('mode', ['train', 'val'])
@pytest.mark.parametrize('enabled', [True, False])
def test_task_forwards_metadata_only_when_supervision_needs_it(mode, enabled):
    _, y, valid, metadata = _case()
    def intercept(x, label, **kwargs):
        assert ('line_metadata' in kwargs) == enabled
        if enabled:
            assert kwargs['line_metadata'] is metadata
        raise RuntimeError('intercepted before inference')
    model = SimpleNamespace(corr_supervision_enabled=False, line_balanced_supervision_enabled=enabled,
                            forward_train=intercept, forward_val=intercept)
    task = SimpleNamespace(model=model, save_flag=False, is_deeplofar=False, is_bi_eg=True,
                           prepare=lambda batch: (y, y, None, None, False, None, valid, None))
    with pytest.raises(RuntimeError, match='intercepted before inference'):
        if mode == 'train':
            LineSpecDetecTask.training_step(task, SimpleNamespace(metadata=metadata), 0)
        else:
            LineSpecDetecTask._validation_step_bi_eg(task, y, y, valid, 0, line_metadata=metadata)


def test_enabled_objective_retains_original_segmentation_term_and_crop_alignment():
    outputs, y, valid, metadata = _case((3.2,))
    config = {'local': {'weight': .05, 'line_balanced': {'enable': True}}}
    value, logs = BiEGPGLGLoss(config)(outputs, y, valid, line_metadata=metadata)
    _, original = BiEGPGLGLoss({'local': {'weight': .05}})(outputs, y, valid)
    assert torch.equal(logs['loss_seg'], original['loss_seg'])
    assert torch.allclose(value, logs['loss_seg'] + .05*logs['loss_local'])
    cropped = BiEGTrajLGNet._crop_line_metadata(metadata, 1, 2, 12)
    cropped_outputs = {k: v[:, :, 1:3] for k, v in outputs.items()}
    _, crop_logs = line_balanced_local(cropped_outputs, y[:, :, 1:3], valid[:, :, 1:3], cropped)
    assert crop_logs['line_location_frames'] == 2


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
def test_tiny_probability_windows_are_stable_in_formal_precision(dtype):
    outputs, y, valid, metadata = _case((3.3, 8.2))
    outputs = {key: torch.full_like(value, -80., dtype=dtype, requires_grad=True)
               for key, value in outputs.items()}
    outputs['seg'].data[..., 4] = -75.
    value, _ = line_balanced_local(outputs, y, valid, metadata)
    value.backward()
    assert torch.isfinite(value) and all(torch.isfinite(v.grad).all() for v in outputs.values())
