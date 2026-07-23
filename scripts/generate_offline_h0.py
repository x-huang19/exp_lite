#!/usr/bin/env python3
"""Generate explicit noise-only manifests for the offline FreqLine dataset."""

import argparse
import math
import random
from pathlib import Path
from typing import Iterable, List

import numpy as np

from src.data.preprocess.spec_augment import generate_noise_only_spec


def _snr_values(value: str) -> List[int]:
    return [abs(int(item.strip())) for item in value.split(",") if item.strip()]


def _normal_count(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"normal offline manifest not found: {path}")
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _write_sample(output_dir: Path, snr: int, index: int, n_frames: int, n_freq: int) -> str:
    spec, label = generate_noise_only_spec(
        n_freq=n_freq,
        n_frames=n_frames,
        res=1,
        noise_type="white",
    )
    spec_path = output_dir / f"spec_h0_-{snr}_{index:06d}.npy"
    label_path = output_dir / f"label_h0_-{snr}_{index:06d}.npy"
    np.save(spec_path, np.asarray(spec, dtype=np.float32))
    np.save(label_path, np.zeros_like(np.asarray(label, dtype=np.float32)))
    return f"{spec_path} {label_path} 1"


def generate(args: argparse.Namespace) -> None:
    snrs = _snr_values(args.snrs)
    if not snrs:
        raise ValueError("--snrs must contain at least one SNR")
    if not 0.0 <= args.h0_ratio < 1.0:
        raise ValueError("--h0-ratio must be in [0, 1)")
    root = Path(args.output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)

    summary = []
    for snr in snrs:
        normal_manifest = root.parent / f"gt_-{snr}.txt"
        normal_count = _normal_count(normal_manifest)
        count = int(args.count_per_snr) if args.count_per_snr is not None else int(
            math.ceil(normal_count * args.h0_ratio / max(1e-12, 1.0 - args.h0_ratio))
        )
        manifest = root / f"h0_gt_-{snr}.txt"
        lines: List[str] = []
        for index in range(count):
            lines.append(_write_sample(root, snr, index, args.n_frames, args.n_freq))
        manifest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        actual = count / max(1, normal_count + count)
        summary.append((snr, normal_count, count, actual, str(manifest)))
        print(
            f"offline_h0 snr=-{snr}: normal={normal_count} h0={count} "
            f"actual_ratio={actual:.6f} manifest={manifest}"
        )

    marker = root / ".complete"
    marker.write_text(
        "\n".join(f"snr=-{snr} normal={normal} h0={count} ratio={ratio:.8f}" for snr, normal, count, ratio, _ in summary)
        + "\n",
        encoding="utf-8",
    )
    print(f"offline H0 generation complete: {marker}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/simulate_offline/h0")
    parser.add_argument("--snrs", default="20,22,24,26,28")
    parser.add_argument("--h0-ratio", type=float, default=0.10)
    parser.add_argument("--count-per-snr", type=int, default=None)
    parser.add_argument("--n-frames", type=int, default=256)
    parser.add_argument("--n-freq", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260723)
    return parser.parse_args()


if __name__ == "__main__":
    generate(parse_args())
