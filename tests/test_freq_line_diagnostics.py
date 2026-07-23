import torch

from src.metrics.freq_line_diagnostics import compute_segmentation_diagnostics


def _logits(mask):
    probability = torch.tensor(mask, dtype=torch.float32).view(1, 1, 1, -1)
    return torch.logit(probability.clamp(1e-4, 1.0 - 1e-4))


def test_tolerance_recall_counts_targets_not_prediction_points():
    target = torch.tensor([[[[0.0, 0.0, 1.0, 0.0, 0.0]]]])
    logits = _logits([0.0, 1.0, 1.0, 1.0, 0.0])
    stats = compute_segmentation_diagnostics(logits, target)
    assert stats["precision_tolerance_tp_1bin"].item() == 3
    assert stats["recall_tolerance_tp_1bin"].item() == 1


def test_tolerance_recall_is_zero_for_far_prediction_and_empty_sets_are_finite():
    target = torch.tensor([[[[1.0, 0.0, 0.0, 0.0, 0.0]]]])
    logits = _logits([0.0, 0.0, 0.0, 0.0, 1.0])
    stats = compute_segmentation_diagnostics(logits, target)
    assert stats["recall_tolerance_tp_1bin"].item() == 0
    empty = compute_segmentation_diagnostics(torch.full_like(logits, -10.0), torch.zeros_like(target))
    assert torch.isfinite(empty["recall_tolerance_tp_1bin"])


def test_three_dimensional_task_outputs_support_geometry_diagnostics():
    # LineSpecDetec passes logits/labels after removing the singleton output
    # channel: [B, T, F].  T and F are intentionally different to catch the
    # old frame-indexing bug.
    target = torch.zeros(2, 256, 300)
    target[:, 128, 150] = 1.0
    logits = torch.full_like(target, -10.0)
    logits[:, 128, 151] = 10.0
    stats = compute_segmentation_diagnostics(
        logits,
        target,
        include_false_alarm_geometry=True,
    )
    assert stats["true_positive"].item() == 0
    assert torch.isfinite(stats["fp_distance_p95"])
