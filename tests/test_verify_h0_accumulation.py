import hashlib
import json

import numpy as np

from scripts.verify_freq_line_new_dataset import verify_dataset


def test_verifier_accumulates_h0_counts_across_snr(tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    rows = {}
    for snr in (20, 22):
        stem = f"train_snr_-{snr}_000000"
        spec = samples / f"{stem}_spec.npy"
        label = samples / f"{stem}_label.npy"
        valid = samples / f"{stem}_valid.npy"
        latent = samples / f"{stem}_latent.npy"
        tracks = samples / f"{stem}_tracks.npz"
        for path in (spec, label, valid, latent):
            np.save(path, np.zeros((4, 4), dtype=np.float32))
        np.savez_compressed(
            tracks,
            latent_tracks=np.empty((0, 4), dtype=np.float32),
            observed_tracks=np.empty((0, 4), dtype=np.float32),
            track_types=np.empty((0,), dtype="U8"),
            actual_latent_excursion=np.empty((0,), dtype=np.float32),
            actual_observed_excursion=np.empty((0,), dtype=np.float32),
            actual_latent_min_gap=np.asarray(np.inf, dtype=np.float32),
            actual_observed_min_gap=np.asarray(np.inf, dtype=np.float32),
            num_lines=np.asarray(0), num_clusters=np.asarray(0),
            cluster_sizes=np.empty((0,), dtype=np.int64), num_clustered_lines=np.asarray(0),
        )
        rows[snr] = f"{spec} {label} 1 {valid} {latent} {tracks}"
    (tmp_path / "train_snr_-20.txt").write_text(rows[20] + "\n")
    (tmp_path / "train_snr_-22.txt").write_text(rows[22] + "\n")
    config = {"simulation": {"scene": {"min_track_gap_hz": 1.0}}}
    encoded = json.dumps({**config, "seed": 1}, sort_keys=True, separators=(",", ":"))
    manifest = {
        "format_version": 3, "generator_version": "line_sim_v3",
        "generator_config": {**config, "seed": 1},
        "generator_config_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
        "seed": 1, "snrs": [20, 22], "counts": {"train": {"20": 1, "22": 1}},
        "h0_ratio_train": 1.0, "shape": [4, 4],
    }
    (tmp_path / "dataset_manifest.json").write_text(json.dumps(manifest))
    report = verify_dataset(tmp_path, sample_limit=0, expected_seed=1, expected_snrs="20,22")
    assert report["h0_counts"]["train"] == 2
