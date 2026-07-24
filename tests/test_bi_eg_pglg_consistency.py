import torch

from src.data.training_batch import SpecLineDataSample


def test_legacy_sample_fields_alias_new_semantics():
    label = torch.zeros(1, 2, 2)
    sample = SpecLineDataSample(spec=label, label=label)
    assert torch.equal(sample.spec, sample.network_input)
    assert torch.equal(sample.label, sample.ground_truth)
    assert torch.equal(sample.mask_latent, label)
