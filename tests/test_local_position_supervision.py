import copy

import numpy as np
import pytest
import torch
from types import SimpleNamespace

from src.loss.bi_eg_pglg_loss import BiEGPGLGLoss, local_frequency_masks, local_frequency_position
from tests.test_line_balanced_local_loss import _case
from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from src.task.LineSpecDetec import LineSpecDetecTask
from tests.test_bi_eg_traj_lg_forward import _tiny_config


@pytest.mark.parametrize('enabled', [False, True])
def test_position_is_only_added_term_and_local_gradient_is_identical(enabled):
    outputs, y, valid, meta = _case((3.3, 8.2))
    torch.manual_seed(42)
    outputs = {k: torch.randn_like(v, requires_grad=True) for k, v in outputs.items()}
    baseline = {k: v.detach().clone().requires_grad_() for k, v in outputs.items()}
    cfg = {'local': {'weight': .05}, 'position': {'enable': enabled, 'weight': .005}}
    value, logs = BiEGPGLGLoss(cfg)(outputs, y, valid, meta if enabled else None)
    original, old_logs = BiEGPGLGLoss({'local': {'weight': .05}})(baseline, y, valid)
    pos, _ = local_frequency_position(outputs['seg'], y, valid, meta)
    expected = original + .005*pos if enabled else original
    assert torch.equal(value, expected)
    assert torch.equal(logs['loss_local'], old_logs['loss_local'])
    assert torch.equal(logs['loss_seg'], old_logs['loss_seg'])
    if not enabled:
        assert logs.keys() == old_logs.keys()
    value.backward(); original.backward()
    assert torch.equal(outputs['local'].grad, baseline['local'].grad)
    if not enabled:
        assert torch.equal(outputs['seg'].grad, baseline['seg'].grad)
    else:
        assert not torch.equal(outputs['seg'].grad, baseline['seg'].grad)
    assert all(torch.isfinite(v.grad).all() for v in outputs.values())


def test_complete_mask_is_shared_and_crop_coordinates_preserved():
    outputs, y, valid, meta = _case((3.3, 8.2), frames=8)
    target = meta[0]['line_tracks'][0]
    target['unknown'][0] = True
    target['boundary'][1] = True
    target['active'][2] = False
    target['true_off'][2] = True
    valid[..., 3, 4] = 0
    meta[0]['line_tracks'][1]['f_emit_hz'][4] = 4.8  # overlapping physical support
    target['f_emit_hz'][5] = .5  # truncated window
    expected = [False]*6+[True, True]
    mask = local_frequency_masks(y, valid, meta)[0]['masks'][0]
    assert mask.tolist() == expected
    moved = copy.deepcopy(meta)
    moved[0]['frequency_origin_hz'] = 50.
    for tr in moved[0]['line_tracks']:
        tr['f_emit_hz'] += 50.
    assert np.array_equal(mask, local_frequency_masks(y, valid, moved)[0]['masks'][0])
    cropped = BiEGTrajLGNet._crop_line_metadata(moved, 4, 4, 12)
    assert np.array_equal(mask[4:], local_frequency_masks(y[:, :, 4:], valid[:, :, 4:], cropped)[0]['masks'][0])


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
def test_off_h0_and_tiny_probabilities(dtype):
    for frequencies, activity in [((), None), ((3.3,), [[False]*4]), ((3.3,), None)]:
        outputs, y, valid, meta = _case(frequencies, active=activity)
        seg = torch.full_like(outputs['seg'], -80., dtype=dtype, requires_grad=True)
        loss, _ = local_frequency_position(seg, y, valid, meta)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(seg.grad).all()
        if not frequencies or activity:
            assert loss == 0 and not seg.grad.any()


def test_mutually_exclusive_objectives_fail_loudly():
    with pytest.raises(ValueError, match='mutually exclusive'):
        BiEGPGLGLoss({'local': {'line_balanced': {'enable': True}}, 'position': {'enable': True}})


@pytest.mark.parametrize('mode', ['train', 'val'])
def test_position_only_task_and_model_metadata_wiring(mode):
    outputs, y, valid, metadata = _case((3.3,))
    cfg = _tiny_config()
    cfg.pglg['experiment_variant'] = 'A2'
    cfg.pglg['trajectory_correlation']['frequency_offsets'] = [0]
    cfg.loss = {'local': {'weight': .05}, 'position': {'enable': True}}
    model = BiEGTrajLGNet(cfg)
    model.forward = lambda x: outputs
    assert model.position_supervision_enabled and not model.line_balanced_supervision_enabled
    if mode == 'train':
        _, loss = model.forward_train(y, y, valid_mask=valid, line_metadata=metadata)
    else:
        loss = model.forward_val(y, y, valid_mask=valid, line_metadata=metadata)[0]
    assert torch.isfinite(loss) and model.last_loss_logs['line_location_frames'] == 4
    def intercept(x, label, **kwargs):
        assert kwargs['line_metadata'] is metadata
        raise RuntimeError('metadata intercepted')
    fake = SimpleNamespace(corr_supervision_enabled=False, line_balanced_supervision_enabled=False,
                           position_supervision_enabled=True, forward_train=intercept, forward_val=intercept)
    task = SimpleNamespace(model=fake, save_flag=False, is_deeplofar=False, is_bi_eg=True,
                           prepare=lambda batch: (y, y, None, None, False, None, valid, None))
    with pytest.raises(RuntimeError, match='metadata intercepted'):
        if mode == 'train':
            LineSpecDetecTask.training_step(task, SimpleNamespace(metadata=metadata), 0)
        else:
            LineSpecDetecTask._validation_step_bi_eg(task, y, y, valid, 0, line_metadata=metadata)
