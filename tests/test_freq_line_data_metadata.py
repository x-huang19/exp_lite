import torch
import numpy as np

from src.data.training_batch import SpecLineDataBatch, SpecLineDataSample
from src.data.module.simulate_line_dataset import TestDataset as LineTestDataset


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
    assert torch.equal(batch.valid_mask, torch.ones_like(batch.ground_truth))


def test_explicit_valid_mask_collates_and_moves_with_batch():
    mask = torch.tensor([[[1.0, 0.0], [1.0, 1.0]]])
    sample = SpecLineDataSample("masked", torch.zeros_like(mask), torch.zeros_like(mask), False, mask)
    batch = SpecLineDataBatch.default_collate_fn([sample])
    assert torch.equal(batch.valid_mask[0], mask)
    assert torch.equal(batch.to(torch.device("cpu")).valid_mask[0], mask)


def test_test_dataset_reads_optional_h0_manifest_column(tmp_path):
    spec = tmp_path / "spec.npy"
    label = tmp_path / "label.npy"
    np.save(spec, np.zeros((2, 2), dtype=np.float32))
    np.save(label, np.zeros((2, 2), dtype=np.float32))
    manifest = tmp_path / "manifest.txt"
    manifest.write_text(f"{spec} {label} 1\n")
    sample = LineTestDataset(["snr_-20"], [str(manifest)])[0]
    assert sample.is_noise_only is True
    assert torch.equal(sample.valid_mask, torch.ones_like(sample.ground_truth))
