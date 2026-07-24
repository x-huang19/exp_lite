import torch
import torch.nn.functional as F
import pytest

from src.metrics.freq_line_diagnostics import (
    compute_segmentation_diagnostics,
    prepare_segmentation_target,
)
from src.model.FreqLineNetV3 import FreqLineNetV3Model, FreqLineNetV3ModelConfig
from src.task.LineSpecDetec import LineSpecDetecTask


def _tiny_config(**overrides):
    values = dict(
        channels=(4, 4, 4, 4),
        depths=(1, 1, 1, 1),
        downsample_strides=((1, 1), (2, 1), (2, 2), (2, 2)),
        local={"norm": "group", "activation": "gelu", "dilations": (1,)},
        global_config={"num_heads": (1, 1, 1, 1), "depths": (1, 1, 1, 1), "sequence_chunk_size": 8},
        interaction={"gate_mode": "centered_sigmoid", "use_layerscale": True},
        decoder={"channels": (4, 4, 4, 4)},
        frame_num_max=8,
        freq_num=8,
        use_focal_loss=True,
        use_mask_balance_loss=False,
    )
    values.update(overrides)
    return FreqLineNetV3ModelConfig(**values)


def test_target_preparation_and_diagnostics_cover_empty_masks():
    target = prepare_segmentation_target(torch.tensor([[[[0.1, 0.8]]]]), 0.2)
    assert torch.equal(target, torch.tensor([[[[0.0, 1.0]]]]))
    diagnostics = compute_segmentation_diagnostics(torch.zeros_like(target), target)
    assert torch.isfinite(diagnostics["bce_positive_sum"])
    assert diagnostics["positive_count"].item() == 1


def test_global_f1_counts_handle_fp_fn_cases():
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    logits = torch.tensor([[[[8.0, 8.0], [-8.0, -8.0]]]])
    diagnostics = compute_segmentation_diagnostics(logits, target)
    assert diagnostics["true_positive"].item() == 1
    assert diagnostics["false_positive"].item() == 1
    assert diagnostics["false_negative"].item() == 1


def test_diagnostics_promote_amp_counts_before_epoch_accumulation():
    logits = torch.zeros(4, 1, 256, 256, dtype=torch.float16)
    target = torch.zeros_like(logits)
    target[:, :, 10:20, 10:20] = 1
    diagnostics = compute_segmentation_diagnostics(logits, target)
    assert diagnostics["loss_numel"].dtype == torch.float32
    assert diagnostics["loss_numel"].item() == 4 * 256 * 256
    assert torch.isfinite(diagnostics["positive_count"])
    assert diagnostics["positive_count"].item() == 4 * 100


def test_focal_forward_backward_is_finite_for_zero_and_one_targets():
    model = FreqLineNetV3Model(_tiny_config())
    for value in (0.0, 1.0):
        logits = torch.randn(2, 1, 8, 8, requires_grad=True)
        target = torch.full_like(logits, value)
        loss, _ = model._segmentation_loss(logits, target)
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(logits.grad).all()


def test_focal_gamma_zero_matches_alpha_weighted_bce_primary_term():
    model = FreqLineNetV3Model(
        _tiny_config(focal_gamma=0.0, focal_alpha=0.25, use_ls_loss=False)
    )
    logits = torch.tensor([[[[1.0, -1.0], [0.5, -0.5]]]])
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    model._segmentation_loss(logits, target)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    alpha = 0.25 * target + 0.75 * (1.0 - target)
    expected = (alpha * bce).mean()
    assert torch.allclose(model.last_loss_logs["loss_primary"], expected)


def test_focal_and_mask_balancing_are_mutually_exclusive():
    with pytest.raises(ValueError, match="at most one primary loss"):
        FreqLineNetV3Model(
            _tiny_config(use_focal_loss=True, use_mask_balance_loss=True)
        )


def test_centered_clgi_gate_can_suppress_and_amplify():
    model = FreqLineNetV3Model(_tiny_config())
    local = torch.randn(1, 4, 8, 8)
    global_ = torch.randn_like(local)
    model.network.interactions[0](local, global_)
    stats = model.network.interactions[0].last_stats
    assert stats["gate_min"].item() >= 0.0
    assert stats["gate_max"].item() <= 2.0


def test_validation_and_inference_share_deterministic_target_and_input_path():
    model = FreqLineNetV3Model(_tiny_config())
    model.eval()
    x = torch.randn(1, 1, 8, 8)
    label = torch.rand(1, 1, 8, 8)
    with torch.no_grad():
        _, _, val_prob, val_target, val_logits = model.forward_val(x, label)
        _, inf_prob, inf_target, inf_logits = model.forward_inference(
            x,
            label,
            return_logits=True,
        )
    assert torch.equal(val_target, inf_target)
    assert torch.allclose(val_prob, inf_prob)
    assert torch.allclose(val_logits, inf_logits)


def test_forward_crop_keeps_valid_mask_aligned_with_label():
    model = FreqLineNetV3Model(_tiny_config(frame_num_max=4, freq_num=4))
    x = torch.randn(1, 1, 6, 4)
    label = torch.zeros(1, 1, 6, 4)
    valid = torch.ones_like(label)
    valid[:, :, 2:4] = 0.0
    prepared, cropped_label, cropped_valid, frame_start, _ = model._prepare(
        x, label, valid_mask=valid, frame_start=1, crop=True
    )
    assert prepared.shape[-2:] == cropped_label.shape[-2:] == cropped_valid.shape[-2:] == (4, 4)
    assert torch.equal(cropped_valid, valid[:, :, frame_start:frame_start + 4])


def test_validation_mask_aligns_to_frequency_cropped_output():
    reference = torch.zeros(2, 256, 256)
    source_mask = torch.ones(2, 1, 300, 300)
    aligned = LineSpecDetecTask._align_valid_mask(source_mask, reference)
    assert aligned.shape == (2, 1, 256, 256)
