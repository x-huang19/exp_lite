import torch

from src.data.training_batch import SpecLineDataBatch, SpecLineDataSample


def test_noise_only_metadata_collates_and_moves_with_batch():
    samples = [
        SpecLineDataSample("h1", torch.zeros(1, 2, 2), torch.zeros(1, 2, 2), False),
        SpecLineDataSample("h0", torch.zeros(1, 2, 2), torch.zeros(1, 2, 2), True),
    ]
    batch = SpecLineDataBatch.default_collate_fn(samples)
    assert batch.is_noise_only.tolist() == [False, True]
    moved = batch.to(torch.device("cpu"))
    assert moved.is_noise_only.dtype == torch.bool
    assert moved.is_noise_only.tolist() == [False, True]
