import numpy as np

from src.data.module.simulate_line_dataset import Dataset, TestDataset as ValidationDataset


def _write_pair(tmp_path):
    spec_path = tmp_path / "spec.npy"
    label_path = tmp_path / "label.npy"
    np.save(spec_path, np.zeros((256, 256), dtype=np.float32))
    np.save(label_path, np.zeros((256, 256), dtype=np.float32))
    return spec_path, label_path


def test_offline_dataset_key_is_independent_of_constructor_loop_name(tmp_path):
    spec_path, label_path = _write_pair(tmp_path)
    manifest = tmp_path / "offline.txt"
    manifest.write_text(f"{spec_path} {label_path}\n", encoding="utf-8")

    sample = Dataset(["snr_-20"], [str(manifest)])[0]

    assert sample.key == "spec_0"


def test_validation_dataset_preserves_snr_name_in_key(tmp_path):
    spec_path, label_path = _write_pair(tmp_path)
    manifest = tmp_path / "validation.txt"
    manifest.write_text(f"{spec_path} {label_path}\n", encoding="utf-8")

    sample = ValidationDataset(["snr_-28_val"], [str(manifest)])[0]

    assert sample.key.startswith("snr_-28_val_spec_0")
