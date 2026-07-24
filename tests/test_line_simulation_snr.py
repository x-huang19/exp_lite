import numpy as np

from src.data.preprocess.spec_augment import generate_spec


def test_white_noise_measured_snr_is_close_to_requested():
    _, _, metadata = generate_spec(snr=-20, n_freq=32, n_frames=8, return_metadata=True)
    assert abs(metadata["measured_snr_db"] - metadata["requested_snr_db"]) <= 0.2

