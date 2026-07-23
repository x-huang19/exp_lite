#!/usr/bin/env python3
"""Check offline/online H0 distribution before a FreqLine run."""

import argparse
from pathlib import Path


def count_manifest(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(path)
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal-dir", required=True)
    parser.add_argument("--h0-dir", required=True)
    parser.add_argument("--snrs", default="20,22,24,26,28")
    parser.add_argument("--expected-ratio", type=float, default=0.10)
    parser.add_argument("--tolerance", type=float, default=0.01)
    args = parser.parse_args()
    normal_dir = Path(args.normal_dir)
    h0_dir = Path(args.h0_dir)
    snrs = [abs(int(item.strip())) for item in args.snrs.split(",") if item.strip()]
    normal = sum(count_manifest(normal_dir / f"gt_-{snr}.txt") for snr in snrs)
    h0 = sum(count_manifest(h0_dir / f"h0_gt_-{snr}.txt") for snr in snrs)
    ratio = h0 / max(1, normal + h0)
    print(
        f"branch=offline dataset_type=manifest requested_h0_ratio={args.expected_ratio:.6f} "
        f"actual_h0_count={h0} actual_h0_ratio={ratio:.6f} positive_sample_count={normal}"
    )
    if abs(ratio - args.expected_ratio) > args.tolerance:
        raise SystemExit(
            f"H0 ratio out of tolerance: actual={ratio:.6f} expected={args.expected_ratio:.6f}"
        )


if __name__ == "__main__":
    main()
