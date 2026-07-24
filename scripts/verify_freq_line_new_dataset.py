#!/usr/bin/env python3
"""Verify manifests, sample counts and the time-frequency orientation."""

from __future__ import annotations

import argparse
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
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    summary = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    if summary.get("format_version") != 2:
        raise RuntimeError("dataset manifest is not semantic-v2 (missing format_version=2)")
    expected_shape = tuple(summary["shape"])
    for split, counts in summary["counts"].items():
        for snr_text, expected in counts.items():
            manifest = root / f"{split}_snr_-{snr_text}.txt"
            lines = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(lines) != expected:
                raise RuntimeError(f"{manifest}: expected {expected} lines, got {len(lines)}")
            for line in lines[: min(3, len(lines))]:
                fields = line.split()
                if len(fields) < 5:
                    raise RuntimeError(
                        f"{manifest}: each row must contain spec, mask_obs, h0, valid_mask and mask_latent"
                    )
                spec = np.load(fields[0], mmap_mode="r")
                label = np.load(fields[1], mmap_mode="r")
                valid = np.load(fields[3], mmap_mode="r")
                latent = np.load(fields[4], mmap_mode="r")
                if any(tuple(array.shape) != expected_shape for array in (spec, label, valid, latent)):
                    raise RuntimeError(
                        f"{manifest}: expected [T,F]={expected_shape}, got "
                        f"spec={spec.shape} label={label.shape} valid={valid.shape} latent={latent.shape}"
                    )
    print(f"dataset verified: root={root} shape=[T,F]={expected_shape}", flush=True)


if __name__ == "__main__":
    main()
