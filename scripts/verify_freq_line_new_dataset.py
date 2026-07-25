#!/usr/bin/env python3
"""Verify semantic-v3 manifests, masks, and complete trajectory audits."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess.line_scene import validate_non_crossing_tracks


def compute_min_gap(tracks: np.ndarray) -> float:
    tracks = np.asarray(tracks, dtype=np.float64)
    if tracks.ndim != 2:
        raise ValueError(f"tracks must be [K,T], got {tracks.shape}")
    if tracks.shape[0] < 2:
        return float("inf")
    order = np.argsort(tracks[:, 0])
    ordered = tracks[order]
    return min(float(np.min(second - first)) for first, second in zip(ordered, ordered[1:]))


def _config_min_gap(config: dict) -> float:
    if "min_track_gap" in config:
        return float(config["min_track_gap"])
    simulation = config.get("simulation", {})
    scene = simulation.get("scene", {}) if isinstance(simulation, dict) else {}
    return float(scene.get("min_track_gap_hz", 1.0))


def _selected_lines(lines, sample_limit: int):
    return lines if sample_limit <= 0 else lines[:sample_limit]


def verify_dataset(root: Path, sample_limit: int = 0, expected_seed=None, expected_snrs=None) -> dict:
    root = Path(root).expanduser().resolve()
    summary = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    if summary.get("format_version") != 3:
        raise RuntimeError("dataset manifest is not semantic-v3 (missing format_version=3)")
    config = summary.get("generator_config")
    config_hash = summary.get("generator_config_sha256")
    if not isinstance(config, dict) or not isinstance(config_hash, str):
        raise RuntimeError("manifest v3 must include generator_config and generator_config_sha256")
    config_text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    expected_hash = hashlib.sha256(config_text.encode("utf-8")).hexdigest()
    if config_hash != expected_hash:
        raise RuntimeError(f"generator config hash mismatch: {config_hash} != {expected_hash}")
    if expected_seed is not None and int(summary.get("seed")) != int(expected_seed):
        raise RuntimeError(f"manifest seed mismatch: {summary.get('seed')} != {expected_seed}")
    if expected_snrs is not None:
        expected = sorted(abs(int(item)) for item in str(expected_snrs).split(",") if item.strip())
        if sorted(int(item) for item in summary.get("snrs", [])) != expected:
            raise RuntimeError(f"manifest SNR mismatch: {summary.get('snrs')} != {expected}")

    expected_shape = tuple(summary["shape"])
    min_gap = _config_min_gap(config)
    # Track audits are persisted as float32.  Allow one quantization ulp at
    # the configured 1 Hz boundary, while still rejecting any material gap
    # violation or crossing.
    audit_min_gap = max(0.0, min_gap - 1e-5)
    h0_counts = {}
    audit_stats = {
        "num_lines": [], "num_clusters": [], "num_clustered_lines": [],
        "latent_excursion": [], "observed_excursion": [],
        "latent_min_gap": [], "observed_min_gap": [],
        "cluster_size_histogram": Counter(), "crossing_failures": 0,
        "checked_samples": 0,
    }

    for split, counts in summary.get("counts", {}).items():
        for snr_text, expected_count in counts.items():
            manifest = root / f"{split}.txt" if split.endswith("_h0") else root / f"{split}_snr_-{snr_text}.txt"
            lines = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(lines) != int(expected_count):
                raise RuntimeError(f"{manifest}: expected {expected_count} lines, got {len(lines)}")
            actual_h0 = sum(int(line.split()[2]) for line in lines)
            h0_counts[split] = h0_counts.get(split, 0) + actual_h0
            if split == "train":
                expected_h0 = int(round(len(lines) * float(summary.get("h0_ratio_train", 0.10))))
                if actual_h0 != expected_h0:
                    raise RuntimeError(f"{manifest}: H0 count mismatch {actual_h0} != {expected_h0}")

            for line in _selected_lines(lines, sample_limit):
                fields = line.split()
                if len(fields) < 6:
                    raise RuntimeError(f"{manifest}: each row must contain six manifest fields")
                spec = np.load(fields[0], mmap_mode="r")
                label = np.load(fields[1], mmap_mode="r")
                valid = np.load(fields[3], mmap_mode="r")
                latent = np.load(fields[4], mmap_mode="r")
                tracks_path = Path(fields[5])
                if not tracks_path.is_file():
                    raise RuntimeError(f"{manifest}: missing track audit {tracks_path}")
                if any(tuple(array.shape) != expected_shape for array in (spec, label, valid, latent)):
                    raise RuntimeError(f"{manifest}: expected [T,F]={expected_shape}, got spec={spec.shape} label={label.shape} valid={valid.shape} latent={latent.shape}")
                for array_name, array in (("spec", spec), ("label", label), ("valid", valid), ("latent", latent)):
                    if not np.isfinite(array).all():
                        raise RuntimeError(f"{manifest}: {array_name} contains NaN/Inf")
                with np.load(tracks_path) as audit:
                    latent_tracks = np.asarray(audit["latent_tracks"], dtype=np.float64)
                    observed_tracks = np.asarray(audit["observed_tracks"], dtype=np.float64)
                    track_types = np.asarray(audit["track_types"]).astype(str)
                    latent_excursion = np.ptp(latent_tracks, axis=1) if latent_tracks.size else np.empty(0)
                    observed_excursion = np.ptp(observed_tracks, axis=1) if observed_tracks.size else np.empty(0)
                    latent_gap = compute_min_gap(latent_tracks)
                    observed_gap = compute_min_gap(observed_tracks)
                    np.testing.assert_allclose(latent_excursion, np.asarray(audit["actual_latent_excursion"]), atol=1e-5)
                    np.testing.assert_allclose(observed_excursion, np.asarray(audit["actual_observed_excursion"]), atol=1e-5)
                    np.testing.assert_allclose(latent_gap, float(np.asarray(audit["actual_latent_min_gap"])), atol=1e-5)
                    np.testing.assert_allclose(observed_gap, float(np.asarray(audit["actual_observed_min_gap"])), atol=1e-5)
                    if track_types.shape[0] != latent_excursion.shape[0] or observed_excursion.shape != latent_excursion.shape:
                        raise RuntimeError(f"{manifest}: inconsistent track audit lengths")
                    for track_type, excursion in zip(track_types, latent_excursion):
                        if track_type == "constant" and float(excursion) > 1e-4:
                            raise RuntimeError(f"{manifest}: constant track excursion={excursion}")
                        if track_type != "constant" and not (1.999 <= float(excursion) <= 5.001):
                            raise RuntimeError(f"{manifest}: nonconstant excursion={excursion}")
                    if latent_gap < min_gap - 1e-5 or observed_gap < min_gap - 1e-5:
                        raise RuntimeError(f"{manifest}: track min gap below {min_gap}")
                    if not validate_non_crossing_tracks(latent_tracks, (0.0, expected_shape[1] - 1.0), audit_min_gap):
                        raise RuntimeError(f"{manifest}: latent tracks cross")
                    if not validate_non_crossing_tracks(observed_tracks, (0.0, expected_shape[1] - 1.0), audit_min_gap):
                        raise RuntimeError(f"{manifest}: observed tracks cross")
                    num_lines = int(np.asarray(audit["num_lines"])) if "num_lines" in audit else int(latent_tracks.shape[0])
                    num_clusters = int(np.asarray(audit["num_clusters"])) if "num_clusters" in audit else 0
                    num_clustered = int(np.asarray(audit["num_clustered_lines"])) if "num_clustered_lines" in audit else 0
                    cluster_sizes = np.asarray(audit["cluster_sizes"], dtype=np.int64) if "cluster_sizes" in audit else np.empty(0, dtype=np.int64)
                    if num_lines != latent_tracks.shape[0] or num_clustered != int(cluster_sizes.sum()) or num_clusters != cluster_sizes.size:
                        raise RuntimeError(f"{manifest}: line/cluster count audit mismatch")
                    audit_stats["num_lines"].append(num_lines)
                    audit_stats["num_clusters"].append(num_clusters)
                    audit_stats["num_clustered_lines"].append(num_clustered)
                    audit_stats["latent_excursion"].extend(latent_excursion.tolist())
                    audit_stats["observed_excursion"].extend(observed_excursion.tolist())
                    audit_stats["latent_min_gap"].append(latent_gap)
                    audit_stats["observed_min_gap"].append(observed_gap)
                    audit_stats["cluster_size_histogram"].update(map(int, cluster_sizes.tolist()))
                    audit_stats["checked_samples"] += 1

    train_total = sum(int(count) for count in summary.get("counts", {}).get("train", {}).values())
    train_h0 = h0_counts.get("train", 0)
    target_ratio = float(summary.get("h0_ratio_train", 0.10))
    if train_total and abs(train_h0 / train_total - target_ratio) > 1.0 / train_total:
        raise RuntimeError(f"train H0 ratio mismatch: {train_h0}/{train_total}")
    report = {
        "root": str(root), "shape": list(expected_shape),
        "h0_counts": h0_counts, "train_total": train_total, "train_h0": train_h0,
        "train_h0_ratio": train_h0 / train_total if train_total else 0.0,
        "audit": {
            "checked_samples": audit_stats["checked_samples"],
            "num_lines": {"min": min(audit_stats["num_lines"]) if audit_stats["num_lines"] else 0, "max": max(audit_stats["num_lines"]) if audit_stats["num_lines"] else 0, "mean": float(np.mean(audit_stats["num_lines"])) if audit_stats["num_lines"] else 0.0},
            "num_clusters": {"min": min(audit_stats["num_clusters"]) if audit_stats["num_clusters"] else 0, "max": max(audit_stats["num_clusters"]) if audit_stats["num_clusters"] else 0, "mean": float(np.mean(audit_stats["num_clusters"])) if audit_stats["num_clusters"] else 0.0},
            "num_clustered_lines": {"min": min(audit_stats["num_clustered_lines"]) if audit_stats["num_clustered_lines"] else 0, "max": max(audit_stats["num_clustered_lines"]) if audit_stats["num_clustered_lines"] else 0, "mean": float(np.mean(audit_stats["num_clustered_lines"])) if audit_stats["num_clustered_lines"] else 0.0},
            "cluster_scene_ratio": float(np.mean(np.asarray(audit_stats["num_clusters"]) > 0)) if audit_stats["num_clusters"] else 0.0,
            "cluster_size_histogram": dict(sorted(audit_stats["cluster_size_histogram"].items())),
            "crossing_failures": audit_stats["crossing_failures"],
            "latent_excursion": {"min": float(np.min(audit_stats["latent_excursion"])) if audit_stats["latent_excursion"] else 0.0, "max": float(np.max(audit_stats["latent_excursion"])) if audit_stats["latent_excursion"] else 0.0},
            "observed_excursion": {"min": float(np.min(audit_stats["observed_excursion"])) if audit_stats["observed_excursion"] else 0.0, "max": float(np.max(audit_stats["observed_excursion"])) if audit_stats["observed_excursion"] else 0.0},
            "latent_min_gap": {"min": float(np.min(audit_stats["latent_min_gap"])) if audit_stats["latent_min_gap"] else float("inf")},
            "observed_min_gap": {"min": float(np.min(audit_stats["observed_min_gap"])) if audit_stats["observed_min_gap"] else float("inf")},
        },
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--sample-limit", type=int, default=0, help="0 checks all samples; positive values check a prefix")
    parser.add_argument("--expected-seed", type=int, default=None)
    parser.add_argument("--expected-snrs", default=None)
    args = parser.parse_args()
    report = verify_dataset(Path(args.root), args.sample_limit, args.expected_seed, args.expected_snrs)
    print(json.dumps(report, sort_keys=True, ensure_ascii=False), flush=True)
    print(f"dataset verified: root={report['root']} shape=[T,F]={tuple(report['shape'])}", flush=True)


if __name__ == "__main__":
    main()
