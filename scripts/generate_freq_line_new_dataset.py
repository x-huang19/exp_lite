#!/usr/bin/env python3
"""Generate deterministic train/validation/test manifests for the semantic-v3 line simulator.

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
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess.spec_augment import (
    generate_spec,
    generate_structured_noise_only_spec,
)
from src.data.preprocess.line_scene import make_scene_seed, make_render_seed


SPLIT_OFFSETS = {"train": 11, "val": 23, "test": 37, "val_h0": 41, "test_h0": 53}
INDEX_OFFSETS = {"train": 0, "val": 1_000_000, "test": 2_000_000, "val_h0": 3_000_000, "test_h0": 4_000_000}


def _load_simulation_config(path: str) -> dict:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    payload = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    return dict(payload.get("simulation", payload))


def _simulation_args(args: argparse.Namespace) -> dict:
    return dict(getattr(args, "simulation_payload", {}) or {})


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
    simulation = _simulation_args(args)
    scene_cfg = dict(simulation.get("scene", {}))
    render_cfg = dict(simulation.get("render", {}))
    noise_cfg = dict(render_cfg.get("noise", {}))
    semantic_idx = INDEX_OFFSETS[split] + int(index)
    sample_seed = int(seed + SPLIT_OFFSETS[split] * 1_000_000 + snr * 10_000 + index)
    rng = np.random.default_rng(sample_seed)
    sample_rate = int(simulation.get("sample_rate", args.sample_rate))
    frame_length_ms = int(simulation.get("frame_length_ms", args.frame_length_ms))
    frame_shift_ms = int(simulation.get("frame_shift_ms", args.frame_shift_ms))
    n_freq = int(simulation.get("n_freq", args.n_freq))
    n_frames = int(simulation.get("n_frames", args.n_frames))
    if is_h0:
        spec, label, metadata = generate_structured_noise_only_spec(
            n_freq=n_freq,
            n_frames=n_frames,
            res=args.res,
            noise_type=str(noise_cfg.get("type", "white")),
            structured_ratio=float(noise_cfg.get("structured_h0_ratio", args.structured_h0_ratio)),
            sample_rate=sample_rate,
            frame_length_ms=frame_length_ms,
            frame_shift_ms=frame_shift_ms,
            rng=rng,
            return_metadata=True,
        )
    else:
        jitter_cfg = dict(render_cfg.get("jitter", {}))
        visibility_cfg = dict(render_cfg.get("visibility", {}))
        variation_cfg = dict(scene_cfg.get("variation_ranges_hz", {}))
        variation_ranges = {
            "constant": variation_cfg.get("constant", [0.0, 0.0]),
            **{name: variation_cfg.get("nonconstant", [2.0, 5.0]) for name in ("linear", "smooth_random_walk", "piecewise_linear", "low_rate_modulation")},
        }
        scene_rng = np.random.default_rng(make_scene_seed(seed, semantic_idx))
        render_rng = np.random.default_rng(make_render_seed(seed, semantic_idx, -snr, 0))
        last_error = None
        for scene_attempt in range(max(1, int(args.max_scene_attempts))):
            try:
                spec, label, metadata = generate_spec(
                    snr=-snr,
                    num_lines_type=scene_cfg.get("num_lines_type", args.num_lines_type),
                    intermittency=bool(args.intermittency),
                    freq_shift=bool(jitter_cfg.get("enabled", args.freq_shift)),
                    group=bool(scene_cfg.get("cluster", {}).get("enabled", args.group)),
                    strong_weak=bool(args.strong_weak),
                    block_size=list(args.block_size),
                    intermittency_on_prob=float(render_cfg.get("on_probability", args.intermittency_on_prob)),
                    intermittency_on_variation=list(render_cfg.get("on_variation", args.intermittency_on_variation)),
                    intermittency_offscale=args.intermittency_offscale,
                    jitter_prob=float(jitter_cfg.get("probability", args.jitter_prob)),
                    jitter_range=float(jitter_cfg.get("range_hz", args.jitter_range)),
                    n_freq=n_freq,
                    n_frames=n_frames,
                    res=args.res,
                    noise_type=str(noise_cfg.get("type", "white")),
                    return_metadata=True,
                    sample_rate=sample_rate,
                    frame_length_ms=frame_length_ms,
                    frame_shift_ms=frame_shift_ms,
                    track_types=scene_cfg.get("track_type_probabilities"),
                    variation_ranges=variation_ranges,
                    prevent_crossing=bool(scene_cfg.get("prevent_crossing", True)),
                    min_track_gap=float(scene_cfg.get("min_track_gap_hz", 1.0)),
                    cluster_config=scene_cfg.get("cluster"),
                    amplitude_config=scene_cfg.get("amplitude"),
                    visibility_mode=visibility_cfg.get("mode", "markov"),
                    visibility_config=visibility_cfg,
                    scene_rng=scene_rng,
                    render_rng=render_rng,
                    max_scene_attempts=1,
                )
                metadata["scene_attempts"] = scene_attempt + 1
                break
            except (ValueError, RuntimeError) as exc:
                last_error = exc
        else:
            raise RuntimeError(
                f"failed to generate a valid scene for {split}/{index} after "
                f"{args.max_scene_attempts} attempts: {last_error}"
            ) from last_error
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
    tracks_path = root / "samples" / f"{stem}_tracks.npz"
    np.save(spec_path, spec)
    np.save(label_path, label)
    np.save(valid_path, valid_mask)
    np.save(latent_path, mask_latent)
    np.savez_compressed(
        tracks_path,
        latent_tracks=np.asarray(metadata.get("latent_tracks", np.empty((0, n_frames))), dtype=np.float32),
        observed_tracks=np.asarray(metadata.get("observed_tracks", np.empty((0, n_frames))), dtype=np.float32),
        track_types=np.asarray(metadata.get("track_types", [])),
        cluster_ids=np.asarray(metadata.get("cluster_ids", []), dtype=np.int64),
        actual_latent_excursion=np.asarray(metadata.get("latent_excursion", []), dtype=np.float32),
        actual_observed_excursion=np.asarray(metadata.get("observed_excursion", []), dtype=np.float32),
        actual_latent_min_gap=np.asarray(metadata.get("latent_min_gap", np.inf), dtype=np.float32),
        actual_observed_min_gap=np.asarray(metadata.get("observed_min_gap", np.inf), dtype=np.float32),
        num_lines=np.asarray(metadata.get("num_lines", 0), dtype=np.int64),
        num_clusters=np.asarray(metadata.get("num_clusters", 0), dtype=np.int64),
        cluster_sizes=np.asarray(metadata.get("cluster_sizes", []), dtype=np.int64),
        num_clustered_lines=np.asarray(metadata.get("num_clustered_lines", 0), dtype=np.int64),
    )
    return f"{spec_path} {label_path} {int(is_h0)} {valid_path} {latent_path} {tracks_path}"


def _generator_config(args: argparse.Namespace, snrs=None) -> Dict:
    simulation = _simulation_args(args)
    return {
        "simulation": simulation,
        "seed": int(args.seed),
        "snrs": list(snrs if snrs is not None else _snrs(args.snrs)),
        "train_samples_per_snr": int(args.train_samples),
        "val_samples_per_snr": int(args.val_samples),
        "test_samples_per_snr": int(args.test_samples),
        "val_h0_samples": int(args.val_h0_samples),
        "test_h0_samples": int(args.test_h0_samples),
        "h0_ratio": float(args.h0_ratio),
        "max_scene_attempts": int(args.max_scene_attempts),
    }


def generate(args: argparse.Namespace) -> None:
    args.simulation_payload = _load_simulation_config(args.simulation_config)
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
            selection_seed = int(args.seed + SPLIT_OFFSETS[split] * 1000 + snr)
            selection_rng = np.random.default_rng(selection_seed)
            h0_indices = set(selection_rng.choice(total, size=h0_count, replace=False).tolist()) if h0_count else set()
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
    for split, total in (("val_h0", args.val_h0_samples), ("test_h0", args.test_h0_samples)):
        if total <= 0:
            continue
        jobs = [(root, split, 0, i, args.seed, args, True) for i in range(total)]
        lines = list(ProcessPoolExecutor(max_workers=int(args.workers)).map(_write_sample_job, jobs, chunksize=16)) if int(args.workers) > 1 else [_write_sample_job(job) for job in jobs]
        (root / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest_counts[split] = {"0": total}
        print(f"generated split={split} total={total} manifest={root / f'{split}.txt'}", flush=True)
    generator_config = _generator_config(args, snrs)
    config_text = json.dumps(generator_config, sort_keys=True, separators=(",", ":"))
    generator_commit = str(os.environ.get("LINE_SIM_GENERATOR_COMMIT", "unknown"))
    summary = {
        "format_version": 3,
        "generator_version": "line_sim_v3",
        "generator_commit": generator_commit,
        "generator_config": generator_config,
        "generator_config_sha256": hashlib.sha256(config_text.encode("utf-8")).hexdigest(),
        "seed": args.seed,
        "snrs": list(snrs),
        "counts": manifest_counts,
        "h0_ratio_train": args.h0_ratio,
        "shape": [int(args.simulation_payload.get("n_frames", args.n_frames)), int(args.simulation_payload.get("n_freq", args.n_freq))],
        "sample_rate": int(args.simulation_payload.get("sample_rate", args.sample_rate)),
        "frame_length_ms": int(args.simulation_payload.get("frame_length_ms", args.frame_length_ms)),
        "frame_shift_ms": int(args.simulation_payload.get("frame_shift_ms", args.frame_shift_ms)),
        "manifest_fields": ["spec", "mask_obs", "is_noise_only", "valid_mask", "mask_latent", "tracks_npz"],
    }
    (root / "dataset_manifest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"dataset generation complete: {root}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--simulation-config", default="config/data/simulation/line_sim_v3.yaml")
    parser.add_argument("--snrs", default="20,22,24,26,28")
    parser.add_argument("--train-samples", type=int, default=5400)
    parser.add_argument("--val-samples", type=int, default=600)
    parser.add_argument("--test-samples", type=int, default=600)
    parser.add_argument("--val-h0-samples", type=int, default=600)
    parser.add_argument("--test-h0-samples", type=int, default=1000)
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
    parser.add_argument("--strong-weak", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--block-size", type=int, nargs=2, default=[6, 48])
    parser.add_argument("--intermittency-on-prob", type=float, default=0.8)
    parser.add_argument("--intermittency-on-variation", type=float, nargs=2, default=[0.7, 1.3])
    parser.add_argument("--intermittency-offscale", type=float, default=0.0)
    parser.add_argument("--jitter-prob", type=float, default=0.1)
    parser.add_argument("--jitter-range", type=int, default=2)
    parser.add_argument("--structured-h0-ratio", type=float, default=0.5)
    parser.add_argument("--max-scene-attempts", type=int, default=100)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--print-config-hash",
        action="store_true",
        help="print the canonical generator config hash and exit without generating data",
    )
    return parser.parse_args()


def _write_sample_job(job) -> str:
    return _write_sample(*job)


if __name__ == "__main__":
    parsed_args = parse_args()
    parsed_args.simulation_payload = _load_simulation_config(parsed_args.simulation_config)
    if parsed_args.print_config_hash:
        config_text = json.dumps(_generator_config(parsed_args), sort_keys=True, separators=(",", ":"))
        print(hashlib.sha256(config_text.encode("utf-8")).hexdigest())
    else:
        generate(parsed_args)
