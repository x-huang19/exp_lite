#!/usr/bin/env python3
"""Visualize the five stateful line-track types introduced by the simulator.

Each track type produces ``--samples-per-type`` independent figures.  A
figure contains the noisy spectrogram, observed/latent masks, and the exact
frequency tracks used by the renderer.  The script intentionally disables
intermittency and frequency jitter so the trajectory family is easy to
compare; those mechanisms remain available through the simulator itself.

Example:
    python scripts/visualize_line_track_types.py \
        --output-dir runs/line_track_visualizations --samples-per-type 10
"""

import argparse
import json
import random
from pathlib import Path
import sys
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess.spec_augment import (
    DEFAULT_SIMULATION_CONFIG,
    generate_base_spec,
    render_spec_from_base,
)


TRACK_TYPES = [
    "constant",
    "linear",
    "smooth_random_walk",
    "piecewise_linear",
    "low_rate_modulation",
]


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/line_track_visualizations"))
    parser.add_argument("--samples-per-type", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--snr", type=float, default=-20.0)
    parser.add_argument("--n-frames", type=int, default=256)
    parser.add_argument("--n-freq", type=int, default=256)
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SIMULATION_CONFIG.sample_rate)
    parser.add_argument("--dpi", type=int, default=140)
    parser.add_argument("--variation-range", type=float, nargs=2, default=[2.0, 5.0], metavar=("MIN_HZ", "MAX_HZ"),
                        help="Total excursion range for non-constant tracks (default: 2 5 Hz).")
    parser.add_argument(
        "--track-types", nargs="+", choices=TRACK_TYPES, default=TRACK_TYPES,
        help="Track types to render (default: all five types).",
    )
    return parser.parse_args()


def _plot_sample(
    spec: np.ndarray,
    metadata: Dict,
    base: Dict,
    track_type: str,
    sample_index: int,
    output_path: Path,
    dpi: int,
) -> None:
    mask_obs = np.asarray(metadata["mask_obs"])
    mask_latent = np.asarray(metadata["mask_latent"])
    # Log compression makes low-SNR and strong tracks visible together.
    # Arrays are stored as [time, frequency]; plot with time on x and
    # frequency on y to match the track panel below.
    display_spec = np.log1p(np.maximum(spec, 0.0)).T
    frames = np.arange(mask_obs.shape[0])
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)

    image = axes[0, 0].imshow(display_spec, origin="lower", aspect="auto", cmap="viridis")
    axes[0, 0].contour(mask_latent.T, levels=[0.5], colors="white", linewidths=0.8, linestyles="--")
    axes[0, 0].contour(mask_obs.T, levels=[0.5], colors="red", linewidths=0.8)
    axes[0, 0].set_title("Noisy spectrogram (latent -- / observed red)")
    axes[0, 0].set_xlabel("Time frame")
    axes[0, 0].set_ylabel("Frequency bin")
    fig.colorbar(image, ax=axes[0, 0], fraction=0.046, pad=0.04)

    rgb = np.zeros((*mask_obs.shape, 3), dtype=np.float32)
    rgb[..., 0] = mask_obs
    rgb[..., 1] = mask_latent
    axes[0, 1].imshow(rgb, origin="lower", aspect="auto")
    axes[0, 1].set_title("Targets: red=mask_obs, green=mask_latent")
    axes[0, 1].set_xlabel("Frequency bin")
    axes[0, 1].set_ylabel("Time frame")

    for line_id, (latent, observed) in enumerate(base["line_seqs"]):
        color = plt.cm.tab10(line_id % 10)
        axes[1, 0].plot(frames, latent, color=color, linewidth=1.4, label=f"line {line_id} latent")
        axes[1, 0].plot(frames, observed, color=color, linestyle="--", linewidth=1.0, alpha=0.8, label=f"line {line_id} observed")
    axes[1, 0].set_title("Generated frequency tracks")
    axes[1, 0].set_xlabel("Time frame")
    axes[1, 0].set_ylabel("Frequency bin")
    axes[1, 0].set_ylim(0, base["n_freq"])
    axes[1, 0].grid(alpha=0.2)
    axes[1, 0].legend(fontsize=6, ncol=2, loc="best")

    axes[1, 1].axis("off")
    text = {
        "track_type": track_type,
        "sample": sample_index,
        "num_lines": metadata["num_lines"],
        "relation": metadata["relation"],
        "requested_snr_db": metadata["requested_snr_db"],
        "measured_snr_db": metadata["measured_snr_db"],
        "visibility_mean": metadata["visibility_mean"],
        "sample_rate": metadata["sample_rate"],
    }
    axes[1, 1].text(0.02, 0.98, json.dumps(text, indent=2, ensure_ascii=False), va="top", family="monospace", fontsize=10)
    fig.suptitle(f"Line simulation: {track_type} ({sample_index:02d})", fontsize=14)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def generate_visualizations(args: argparse.Namespace) -> List[Dict]:
    if args.samples_per_type <= 0:
        raise ValueError("--samples-per-type must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest: List[Dict] = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = []
    else:
        manifest = []
    for type_index, track_type in enumerate(args.track_types):
        type_dir = args.output_dir / track_type
        type_dir.mkdir(parents=True, exist_ok=True)
        for sample_index in range(args.samples_per_type):
            seed = int(args.seed + type_index * 10000 + sample_index)
            random.seed(seed)
            np.random.seed(seed)
            rng = np.random.default_rng(seed)
            base = generate_base_spec(
                num_lines_type="L",
                group=False,
                strong_weak=False,
                n_freq=args.n_freq,
                n_frames=args.n_frames,
                sample_rate=args.sample_rate,
                track_types={track_type: 1.0},
                variation_ranges={track_type: [0.0, 0.0] if track_type == "constant" else list(args.variation_range)},
                line_relation={"separated": 1.0},
                rng=rng,
            )
            spec, _, metadata = render_spec_from_base(
                base,
                snr=args.snr,
                intermittency=False,
                freq_shift=False,
                noise_type="white",
                return_metadata=True,
                rng=rng,
            )
            output_path = type_dir / f"{track_type}_{sample_index:02d}.png"
            _plot_sample(spec, metadata, base, track_type, sample_index, output_path, args.dpi)
            record = {
                "track_type": track_type,
                "sample_index": sample_index,
                "seed": seed,
                "path": str(output_path),
                "metadata": {
                    key: value for key, value in metadata.items()
                    if not isinstance(value, np.ndarray)
                },
            }
            manifest = [item for item in manifest if not (
                item.get("track_type") == track_type and item.get("sample_index") == sample_index
            )]
            manifest.append(record)
    manifest.sort(key=lambda item: (TRACK_TYPES.index(item["track_type"]), item["sample_index"]))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    args = _args()
    manifest = generate_visualizations(args)
    print(f"Generated {len(manifest)} figures in {args.output_dir}")
    for track_type in args.track_types:
        print(f"  {track_type}: {args.samples_per_type}")


if __name__ == "__main__":
    main()
