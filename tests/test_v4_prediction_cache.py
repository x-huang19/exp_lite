from types import SimpleNamespace
import torch
import pytest
from scripts.v4_mainline_evaluate import cached_segmentation


def test_prediction_cache_reuses_exact_logits_and_checks_input(tmp_path):
    batch = SimpleNamespace(network_input=torch.ones(1, 1, 2, 3),
                            ground_truth=torch.zeros(1, 1, 2, 3),
                            valid_mask=torch.ones(1, 1, 2, 3),
                            metadata=[{'sample_id': 'fixed:0'}])
    calls = []

    def forward(x):
        calls.append(True)
        return {'seg': x * 2}

    path = tmp_path / 'batch.pt'
    first = cached_segmentation(forward, batch, 'cpu', path)
    second = cached_segmentation(forward, batch, 'cpu', path)
    assert len(calls) == 1
    assert torch.equal(first['seg'], second['seg'])
    batch.network_input.zero_()
    with pytest.raises(ValueError, match='identity mismatch'):
        cached_segmentation(forward, batch, 'cpu', path)
    assert len(calls) == 1
