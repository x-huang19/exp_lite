"""Adapter + persistence tests for the evaluation harness (E1/E3/E4)."""

import json

import pytest
import torch

from src.metrics.evaluation_adapters import (
    SegmentationEvaluationAdapter,
    load_counts,
    save_counts,
)
from src.metrics.unified_evaluator import UnifiedSegmentationEvaluator


class _FakeBatch:
    """Minimal SpecLineDataBatch stand-in with the fields the adapter reads."""

    def __init__(self, ground_truth, valid_mask=None, is_noise_only=None, metadata=None):
        self.ground_truth = ground_truth
        self.valid_mask = valid_mask
        self.is_noise_only = is_noise_only
        self.metadata = metadata


def _outputs_4d(prob: torch.Tensor) -> dict:
    prob = prob.clamp(1e-6, 1 - 1e-6)
    return {"seg": torch.log(prob / (1 - prob))}


def test_adapter_matches_direct_evaluator_update():
    torch.manual_seed(0)
    logits = torch.randn(2, 1, 8, 16)
    target = (torch.rand(2, 1, 8, 16) > 0.9).float()
    batch = _FakeBatch(target)

    adapter = SegmentationEvaluationAdapter()
    adapter.update_from_batch({"seg": logits}, batch)

    direct = UnifiedSegmentationEvaluator()
    direct.update(logits, target)

    assert adapter.compute()["overall"]["true_positive"] == direct.compute()["overall"]["true_positive"]
    assert adapter.compute()["overall"]["f1@2bin"] == direct.compute()["overall"]["f1@2bin"]


def test_adapter_is_shape_and_family_agnostic():
    """[B,1,T,F] and [B,T,F] logits with identical content give one answer —
    this is the cross-family parity contract for the three model families."""
    torch.manual_seed(1)
    logits = torch.randn(3, 8, 16)  # [B,T,F] style output
    target = (torch.rand(3, 1, 8, 16) > 0.9).float()

    via_dict = SegmentationEvaluationAdapter()
    via_dict.update_from_batch({"seg": logits.unsqueeze(1)}, _FakeBatch(target))

    via_tensor = SegmentationEvaluationAdapter()
    via_tensor.update_from_batch(logits, _FakeBatch(target))

    assert via_dict.compute() == via_tensor.compute()


def test_adapter_buckets_by_sample_metadata():
    prob = torch.full((3, 1, 4, 8), 0.95)
    target = torch.zeros(3, 1, 4, 8)
    target[:, 0, :, 2] = 1.0
    batch = _FakeBatch(
        target,
        metadata=[
            {"snr": -20, "track_type": "smooth_random_walk"},
            {"snr": -20, "track_type": "weak_visible"},
            {"snr": -26, "track_type": "weak_visible"},
        ],
    )

    adapter = SegmentationEvaluationAdapter()
    adapter.update_from_batch(_outputs_4d(prob), batch)
    results = adapter.compute()

    assert results["overall"]["sample_count"] == 3.0
    assert results["snr=-20"]["sample_count"] == 2.0
    assert results["snr=-26"]["sample_count"] == 1.0
    assert "track=weak_visible" in results
    assert results["track=weak_visible"]["sample_count"] == 2.0
    assert results["track=smooth_random_walk"]["sample_count"] == 1.0


def test_missing_seg_key_raises():
    adapter = SegmentationEvaluationAdapter()
    with pytest.raises(KeyError):
        adapter.update_from_batch({"logits": torch.zeros(1, 1, 2, 2)}, _FakeBatch(torch.zeros(1, 1, 2, 2)))


def test_counts_persistence_round_trip(tmp_path):
    torch.manual_seed(2)
    logits = torch.randn(2, 1, 6, 12)
    target = (torch.rand(2, 1, 6, 12) > 0.85).float()
    adapter = SegmentationEvaluationAdapter()
    adapter.update_from_batch({"seg": logits}, _FakeBatch(target))

    path = str(tmp_path / "counts" / "eval_counts.json")
    save_counts(path, adapter.state(), provenance={"run_id": "smoke", "variant": "A2"})
    payload = load_counts(path)

    assert payload["metric_version"] == "unified-eval-v1"
    assert payload["provenance"] == {"run_id": "smoke", "variant": "A2"}
    restored = UnifiedSegmentationEvaluator()
    restored.load_state(payload["counts"])
    # Re-derived metrics must be bit-identical after the JSON round trip.
    original = adapter.compute()["overall"]
    reloaded = restored.compute()["overall"]
    for key in ("true_positive", "positive_count", "pred_positive_count"):
        assert original[key] == reloaded[key]
