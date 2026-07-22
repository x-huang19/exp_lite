import torch
import pytest

from src.postprocess.freq_line_postprocess import (
    compute_threshold_metrics,
    frequency_nms,
    threshold_sweep,
)


def test_frequency_nms_suppresses_adjacent_frequency_peaks():
    probability = torch.tensor([[[0.1, 0.9, 0.8, 0.2, 0.7]]])
    result = frequency_nms(probability, radius=1)
    assert result.shape == probability.shape
    assert result[0, 0, 1].item() == pytest.approx(0.9)
    assert result[0, 0, 2].item() == 0.0
    assert result[0, 0, 4].item() == pytest.approx(0.7)


def test_threshold_sweep_is_inclusive_and_returns_best_f1():
    probability = torch.tensor([[[0.1, 0.4, 0.8, 0.95]]])
    target = torch.tensor([[[0.0, 0.0, 1.0, 1.0]]])
    rows, best = threshold_sweep(probability, target)
    assert len(rows) == 15
    assert rows[0]["threshold"] == 0.2
    assert rows[-1]["threshold"] == 0.9
    assert best["f1"] == max(row["f1"] for row in rows)
    assert compute_threshold_metrics(probability, target, 0.5)["recall_tol_1bin"] == 1.0
