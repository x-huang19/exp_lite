#!/usr/bin/env python3
"""Verify manifests, sample counts and the time-frequency orientation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--sample-limit", type=int, default=100)
    parser.add_argument("--expected-seed", type=int, default=None)
    parser.add_argument("--expected-snrs", default=None)
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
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
    expected_shape = tuple(summary["shape"])
    if args.expected_seed is not None and int(summary.get("seed")) != int(args.expected_seed):
        raise RuntimeError(f"manifest seed mismatch: {summary.get('seed')} != {args.expected_seed}")
    if args.expected_snrs is not None:
        expected_snrs = sorted(abs(int(item)) for item in str(args.expected_snrs).split(",") if item.strip())
        if sorted(int(item) for item in summary.get("snrs", [])) != expected_snrs:
            raise RuntimeError(f"manifest SNR mismatch: {summary.get('snrs')} != {expected_snrs}")
    h0_counts = {}
    for split, counts in summary["counts"].items():
        for snr_text, expected in counts.items():
            manifest = root / f"{split}.txt" if split.endswith("_h0") else root / f"{split}_snr_-{snr_text}.txt"
            lines = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(lines) != expected:
                raise RuntimeError(f"{manifest}: expected {expected} lines, got {len(lines)}")
            h0_counts[split] = sum(int(line.split()[2]) for line in lines)
            for line in lines[: min(args.sample_limit, len(lines))]:
                fields = line.split()
                if len(fields) < 6:
                    raise RuntimeError(
                        f"{manifest}: each row must contain spec, mask_obs, h0, valid_mask, mask_latent and tracks_npz"
                    )
                spec = np.load(fields[0], mmap_mode="r")
                label = np.load(fields[1], mmap_mode="r")
                valid = np.load(fields[3], mmap_mode="r")
                latent = np.load(fields[4], mmap_mode="r")
                tracks_path = Path(fields[5])
                if not tracks_path.is_file():
                    raise RuntimeError(f"{manifest}: missing track audit {tracks_path}")
                if any(tuple(array.shape) != expected_shape for array in (spec, label, valid, latent)):
                    raise RuntimeError(
                        f"{manifest}: expected [T,F]={expected_shape}, got "
                        f"spec={spec.shape} label={label.shape} valid={valid.shape} latent={latent.shape}"
                    )
                for array_name, array in (("spec", spec), ("label", label), ("valid", valid), ("latent", latent)):
                    if not np.isfinite(array).all():
                        raise RuntimeError(f"{manifest}: {array_name} contains NaN/Inf")
                audit = np.load(tracks_path)
                latent_excursion = np.asarray(audit["actual_latent_excursion"])
                observed_excursion = np.asarray(audit["actual_observed_excursion"])
                track_types = np.asarray(audit["track_types"]).astype(str)
                for track_type, excursion in zip(track_types, latent_excursion):
                    if track_type == "constant" and float(excursion) > 1e-4:
                        raise RuntimeError(f"{manifest}: constant track excursion={excursion}")
                    if track_type != "constant" and not (1.999 <= float(excursion) <= 5.001):
                        raise RuntimeError(f"{manifest}: nonconstant excursion={excursion}")
                if observed_excursion.shape != latent_excursion.shape:
                    raise RuntimeError(f"{manifest}: latent/observed track audit lengths differ")
                min_gap = float(config.get("min_track_gap", 1.0))
                if float(np.asarray(audit["actual_latent_min_gap"])) < min_gap - 1e-5:
                    raise RuntimeError(f"{manifest}: latent tracks violate min gap")
                if float(np.asarray(audit["actual_observed_min_gap"])) < min_gap - 1e-5:
                    raise RuntimeError(f"{manifest}: observed tracks violate min gap")
    train_total = sum(int(count) for count in summary.get("counts", {}).get("train", {}).values())
    train_h0 = h0_counts.get("train", 0)
    if train_total and abs(train_h0 / train_total - float(summary.get("h0_ratio_train", 0.1))) > 1.0 / train_total:
        raise RuntimeError(f"train H0 ratio mismatch: {train_h0}/{train_total}")
    print(f"dataset verified: root={root} shape=[T,F]={expected_shape}", flush=True)


if __name__ == "__main__":
    main()
