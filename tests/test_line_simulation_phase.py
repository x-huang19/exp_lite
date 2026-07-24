import numpy as np

from src.data.preprocess.spec_augment import generate_spec


def test_generation_returns_contiguous_waveform_and_configured_rate():
    spec, label, wav, sample_rate, metadata = generate_spec(
        n_freq=32, n_frames=4, return_wav=True, return_metadata=True
    )
    assert wav.ndim == 1
    assert sample_rate == metadata["sample_rate"] == 2000
    assert spec.shape == label.shape == (4, 32)

