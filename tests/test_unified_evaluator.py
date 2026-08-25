"""Tests for the unified count-based evaluator (evaluation-harness E1/E2)."""

import math

import torch

from src.metrics.unified_evaluator import UnifiedSegmentationEvaluator


def _logits_from_prob(prob: torch.Tensor) -> torch.Tensor:
    """Invert sigmoid with a safe clamp so thresholds behave exactly."""
    prob = prob.clamp(1e-6, 1 - 1e-6)
    return torch.log(prob / (1 - prob))


def test_hand_counted_pixel_metrics():
    # One sample [T=1, F=8]: target line at f=3,4; prediction covers f=4,5,7.
    target = torch.zeros(1, 1, 1, 8)
    target[0, 0, 0, 3] = 1.0
    target[0, 0, 0, 4] = 1.0
    prob = torch.zeros(1, 1, 1, 8)
    for f in (4, 5, 7):
        prob[0, 0, 0, f] = 0.9
    ev = UnifiedSegmentationEvaluator(threshold=0.5, compute_widths=True)
    ev.update(_logits_from_prob(prob), target)

    metrics = ev.compute()["overall"]
    assert metrics["true_positive"] == 1.0  # f=4 only
    assert metrics["false_positive"] == 2.0  # f=5 (within 1bin), f=7 (far)
    assert metrics["false_negative"] == 1.0  # f=3 missed
    assert metrics["positive_count"] == 2.0
    assert metrics["pred_positive_count"] == 3.0
    math.isclose(metrics["precision"], 1 / 3)
    math.isclose(metrics["recall"], 0.5)
    # ±1bin tolerant: pred f=5 matches target f=4 -> tp_tol_1 = 2.
    assert metrics["precision@1bin"] == 2.0 / 3.0
    assert metrics["recall@1bin"] == 1.0  # both targets matched within 1 bin
    # Width histogram: predicted runs are {f=4,5} width 2 and {f=7} width 1.
    hist = metrics["predicted_width_histogram"]
    assert hist[0] == 1.0 and hist[1] == 1.0


def test_valid_mask_excludes_pixels_everywhere():
    target = torch.zeros(1, 1, 1, 8)
    target[0, 0, 0, 3] = 1.0  # occluded positive: must NOT count as FN
    prob = torch.zeros(1, 1, 1, 8)
    prob[0, 0, 0, 6] = 0.9  # invalid-region FP: must NOT count
    valid = torch.ones(1, 1, 1, 8)
    valid[0, 0, 0, 3] = 0.0
    valid[0, 0, 0, 6] = 0.0

    ev = UnifiedSegmentationEvaluator()
    ev.update(_logits_from_prob(prob), target, valid_mask=valid)
    metrics = ev.compute()["overall"]
    assert metrics["true_positive"] == 0.0
    assert metrics["false_positive"] == 0.0
    assert metrics["false_negative"] == 0.0
    assert metrics["masked_positive_count"] == 1.0


def test_batch_split_and_merge_are_equivalent():
    torch.manual_seed(0)
    logits = torch.randn(4, 1, 16, 32)
    target = (torch.rand(4, 1, 16, 32) > 0.9).float()
    h0 = torch.tensor([False, True, False, True])

    whole = UnifiedSegmentationEvaluator(compute_widths=True)
    whole.update(logits, target, is_noise_only=h0)

    parts = []
    for chunk in range(2):
        ev = UnifiedSegmentationEvaluator(compute_widths=True)
        sl = slice(chunk * 2, chunk * 2 + 2)
        ev.update(logits[sl], target[sl], is_noise_only=h0[sl])
        parts.append(ev.state())

    merged = UnifiedSegmentationEvaluator(compute_widths=True)
    merged.load_state(UnifiedSegmentationEvaluator.merge(parts))
    left, right = whole.compute(), merged.compute()
    for bucket in ("overall",):
        for key, value in left[bucket].items():
            if isinstance(value, float):
                assert math.isclose(value, right[bucket][key], rel_tol=1e-9, abs_tol=1e-9), key
            elif isinstance(value, list):
                assert all(math.isclose(a, b) for a, b in zip(value, right[bucket][key])), key
            else:
                assert value == right[bucket][key], key
    assert left["overall"]["h0_sample_count"] == 2.0


def test_h0_identity_and_component_counts():
    # Sample 0: two separated blobs -> far + 2 components.
    # Sample 1: silent -> no detection.
    prob = torch.zeros(2, 1, 4, 16)
    prob[0, 0, 1, 2] = 0.95
    prob[0, 0, 1, 3] = 0.95
    prob[0, 0, 3, 10] = 0.95
    h0 = torch.ones(2, dtype=torch.bool)

    ev = UnifiedSegmentationEvaluator()
    ev.update(_logits_from_prob(prob), torch.zeros(2, 1, 4, 16), is_noise_only=h0)
    metrics = ev.compute()["overall"]
    assert metrics["h0_sample_count"] == 2.0
    assert metrics["h0_sample_far"] == 0.5
    assert metrics["h0_false_component_per_hit_sample"] == 2.0


def test_bucket_keys_separate_snr_scenes():
    logits_a = _logits_from_prob(torch.full((1, 1, 4, 8), 0.9))
    target = torch.zeros(1, 1, 4, 8)
    target[0, 0, :, 2] = 1.0

    ev = UnifiedSegmentationEvaluator()
    ev.update(logits_a, target, bucket_keys=["snr=-20"])
    ev.update(logits_a, target, bucket_keys=["snr=-26"])
    results = ev.compute()
    assert results["snr=-20"]["true_positive"] == 4.0
    assert results["snr=-26"]["true_positive"] == 4.0
    assert results["overall"]["true_positive"] == 8.0
    assert "sample_count" in results["snr=-20"]


def test_three_way_consistency_identity():
    """TP/FP/FN must satisfy the identity on random data."""
    torch.manual_seed(1)
    logits = torch.randn(3, 1, 12, 24)
    target = (torch.rand(3, 1, 12, 24) > 0.85).float()
    ev = UnifiedSegmentationEvaluator()
    ev.update(logits, target)
    m = ev.compute()["overall"]
    total = m["true_positive"] + m["false_positive"] + m["false_negative"]
    assert m["pred_positive_count"] == m["true_positive"] + m["false_positive"]
    assert m["positive_count"] == m["true_positive"] + m["false_negative"]
    assert total >= 0
