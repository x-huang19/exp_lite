import numpy as np

from src.data.module.fixed_scene_online_dataset import FixedSceneOnlineRenderDataset
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate, SimulateConfig


class _Pipeline:
    def process_spec_time_masking(self, tensor, return_valid_mask=False, rng=None):
        valid = tensor.new_ones(tensor.shape)
        return (tensor, valid) if return_valid_mask else tensor


def _cfg():
    return SimulateConfig(
        seed=20260724,
        len_each_epoch=2,
        snr=-20,
        num_lines_type="S",
        group=False,
        strong_weak=False,
        intermittency=False,
        freq_shift=False,
        n_frames=16,
        n_freq=32,
        sample_rate=2000,
        allow_noise_only=False,
        simulation={},
    )


def test_dataset_role_is_explicit_and_fixed_scene_is_epoch_stable():
    pipeline = [_Pipeline()]
    cfg = _cfg()
    fixed = FixedSceneOnlineRenderDataset(cfg, pipeline, dataset_role="train")
    fixed.set_epoch(0)
    first = fixed[0]
    fixed.set_epoch(1)
    second = fixed[0]
    assert np.array_equal(first.metadata["latent_tracks"], second.metadata["latent_tracks"])
    assert not np.array_equal(first.network_input.numpy(), second.network_input.numpy())

    robust = DatasetOnlineGenerate(_cfg(), pipeline, dataset_role="robust")
    assert robust.dataset_role == "robust"
    assert robust[0].is_noise_only is False


def test_dataset_rejects_offline_mode():
    cfg = _cfg()
    cfg.data_mode = "offline_preaugmented"
    dataset = DatasetOnlineGenerate(cfg, [_Pipeline()], dataset_role="train")
    try:
        dataset[0]
    except ValueError as exc:
        assert "does not support" in str(exc)
    else:
        raise AssertionError("offline mode must use the manifest Dataset")
