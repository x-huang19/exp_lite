#!/usr/bin/env python3
"""Generate deterministic train/validation/test manifests for the v2 line simulator.

The simulator returns a time-major spectrum ``[T, F]``.  This script stores
that array together with observed/latent labels and the observability mask.
The manifest keeps the legacy ``spec label h0`` fields and appends
``valid_mask mask_latent`` so offline training preserves the same supervision
semantics as online generation.
Each split/SNR receives an independent seed stream, so regenerating one split
does not change any other split.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess.spec_augment import (
    generate_spec,
    generate_structured_noise_only_spec,
)


SPLIT_OFFSETS = {"train": 11, "val": 23, "test": 37}


def _snrs(value: str) -> Tuple[int, ...]:
    values = tuple(abs(int(item.strip())) for item in value.split(",") if item.strip())
    if not values:
        raise ValueError("--snrs must contain at least one SNR")
    return values


def _write_sample(
    root: Path,
    split: str,
    snr: int,
    index: int,
    seed: int,
    args: argparse.Namespace,
    is_h0: bool,
) -> str:
    sample_seed = int(seed + SPLIT_OFFSETS[split] * 1_000_000 + snr * 10_000 + index)
    rng = np.random.default_rng(sample_seed)
    if is_h0:
        spec, label, metadata = generate_structured_noise_only_spec(
            n_freq=args.n_freq,
            n_frames=args.n_frames,
            res=args.res,
            noise_type="white",
            structured_ratio=args.structured_h0_ratio,
            sample_rate=args.sample_rate,
            frame_length_ms=args.frame_length_ms,
            frame_shift_ms=args.frame_shift_ms,
            rng=rng,
            return_metadata=True,
        )
    else:
        spec, label, metadata = generate_spec(
            snr=-snr,
            num_lines_type=args.num_lines_type,
            intermittency=args.intermittency,
            freq_shift=args.freq_shift,
            group=args.group,
            strong_weak=args.strong_weak,
            block_size=list(args.block_size),
            intermittency_on_prob=args.intermittency_on_prob,
            intermittency_on_variation=list(args.intermittency_on_variation),
            intermittency_offscale=args.intermittency_offscale,
            jitter_prob=args.jitter_prob,
            jitter_range=args.jitter_range,
            n_freq=args.n_freq,
            n_frames=args.n_frames,
            res=args.res,
            noise_type="white",
            return_metadata=True,
            sample_rate=args.sample_rate,
            frame_length_ms=args.frame_length_ms,
            frame_shift_ms=args.frame_shift_ms,
            variation_ranges={
                "constant": [0.0, 0.0],
                "linear": [2.0, 5.0],
                "smooth_random_walk": [2.0, 5.0],
                "piecewise_linear": [2.0, 5.0],
                "low_rate_modulation": [2.0, 5.0],
            },
            prevent_crossing=True,
            min_track_gap=1.0,
            rng=rng,
        )
    spec = np.asarray(spec, dtype=np.float32)
    label = np.asarray(label, dtype=np.float32)
    valid_mask = np.asarray(metadata.get("valid_mask", np.ones_like(label)), dtype=np.float32)
    mask_latent = np.asarray(metadata.get("mask_latent", label), dtype=np.float32)
    if (spec.ndim != 2 or label.ndim != 2 or valid_mask.ndim != 2 or
            mask_latent.ndim != 2 or spec.shape != label.shape or
            spec.shape != valid_mask.shape or spec.shape != mask_latent.shape):
        raise RuntimeError(
            "generator returned invalid shapes: "
            f"spec={spec.shape} label={label.shape} valid={valid_mask.shape} "
            f"latent={mask_latent.shape}"
        )
    stem = f"{split}_snr_-{snr}_{index:06d}"
    spec_path = root / "samples" / f"{stem}_spec.npy"
    label_path = root / "samples" / f"{stem}_label.npy"
    valid_path = root / "samples" / f"{stem}_valid.npy"
    latent_path = root / "samples" / f"{stem}_latent.npy"
    np.save(spec_path, spec)
    np.save(label_path, label)
    np.save(valid_path, valid_mask)
    np.save(latent_path, mask_latent)
    return f"{spec_path} {label_path} {int(is_h0)} {valid_path} {latent_path}"


def generate(args: argparse.Namespace) -> None:
    root = Path(args.output_dir).expanduser().resolve()
    (root / "samples").mkdir(parents=True, exist_ok=True)
    snrs = _snrs(args.snrs)
    split_counts = {"train": args.train_samples, "val": args.val_samples, "test": args.test_samples}
    manifest_counts: Dict[str, Dict[str, int]] = {}
    for split, total in split_counts.items():
        if total <= 0:
            raise ValueError(f"{split} sample count must be positive")
        for snr in snrs:
            h0_count = int(round(total * args.h0_ratio)) if split == "train" else 0
            h0_indices = set(range(h0_count))
            jobs = [
                (root, split, snr, i, args.seed, args, i in h0_indices)
                for i in range(total)
            ]
            if int(args.workers) > 1:
                with ProcessPoolExecutor(max_workers=int(args.workers)) as executor:
                    lines = list(executor.map(_write_sample_job, jobs, chunksize=16))
            else:
                lines = [_write_sample_job(job) for job in jobs]
            manifest = root / f"{split}_snr_-{snr}.txt"
            manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
            manifest_counts.setdefault(split, {})[str(snr)] = total
            print(
                f"generated split={split} snr=-{snr} total={total} "
                f"h0={h0_count} manifest={manifest}",
                flush=True,
            )
    summary = {
        "format_version": 2,
        "seed": args.seed,
        "snrs": list(snrs),
        "counts": manifest_counts,
        "h0_ratio_train": args.h0_ratio,
        "shape": [args.n_frames, args.n_freq],
        "sample_rate": args.sample_rate,
        "frame_length_ms": args.frame_length_ms,
        "frame_shift_ms": args.frame_shift_ms,
        "variation_ranges_hz": {"constant": [0.0, 0.0], "nonconstant": [2.0, 5.0]},
        "prevent_crossing": True,
        "manifest_fields": ["spec", "mask_obs", "is_noise_only", "valid_mask", "mask_latent"],
    }
    (root / "dataset_manifest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"dataset generation complete: {root}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--snrs", default="20,22,24,26,28")
    parser.add_argument("--train-samples", type=int, default=5400)
    parser.add_argument("--val-samples", type=int, default=600)
    parser.add_argument("--test-samples", type=int, default=600)
    parser.add_argument("--h0-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--sample-rate", type=int, default=2000)
    parser.add_argument("--frame-length-ms", type=int, default=1000)
    parser.add_argument("--frame-shift-ms", type=int, default=1000)
    parser.add_argument("--n-freq", type=int, default=256)
    parser.add_argument("--n-frames", type=int, default=256)
    parser.add_argument("--res", type=int, default=1)
    parser.add_argument("--num-lines-type", choices=["S", "L"], default="L")
    parser.add_argument("--intermittency", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--freq-shift", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--group", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strong-weak", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--block-size", type=int, nargs=2, default=[6, 48])
    parser.add_argument("--intermittency-on-prob", type=float, default=0.8)
    parser.add_argument("--intermittency-on-variation", type=float, nargs=2, default=[0.7, 1.3])
    parser.add_argument("--intermittency-offscale", type=float, default=0.2)
    parser.add_argument("--jitter-prob", type=float, default=0.1)
    parser.add_argument("--jitter-range", type=int, default=2)
    parser.add_argument("--structured-h0-ratio", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=16)
    return parser.parse_args()


def _write_sample_job(job) -> str:
    return _write_sample(*job)


if __name__ == "__main__":
    generate(parse_args())
