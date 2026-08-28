import types
import torch
import pytest
from src.metrics.unified_evaluator import UnifiedSegmentationEvaluator
from src.metrics.evaluation_adapters import SegmentationEvaluationAdapter
from scripts.trajlg_threshold_diagnostic import DEFAULT_THRESHOLDS


def test_threshold_diagnostic_multi_evaluator_accumulator():
    thresholds = [0.50, 0.60, 0.70]
    evaluators = {t: UnifiedSegmentationEvaluator(threshold=t, compute_widths=False) for t in thresholds}
    adapters = {t: SegmentationEvaluationAdapter(evaluator=evaluators[t]) for t in thresholds}

    # Create dummy outputs and dummy batch
    logits = torch.randn(2, 1, 256, 256)
    target = (torch.rand(2, 1, 256, 256) > 0.95).float()

    batch = types.SimpleNamespace(
        network_input=torch.zeros(2, 1, 256, 256),
        ground_truth=target,
        is_noise_only=torch.tensor([False, False]),
        batch_size=2,
        valid_mask=None,
    )

    outputs = {"seg": logits}
    for t in thresholds:
        adapters[t].update_from_batch(outputs, batch)

    for t in thresholds:
        metrics = evaluators[t].compute()
        assert "overall" in metrics
        assert metrics["threshold"] == t
        assert "f1" in metrics["overall"]
        assert "f1@2bin" in metrics["overall"]
