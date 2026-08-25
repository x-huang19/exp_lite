#!/usr/bin/env python3
"""Visualize simulator line-track families.

The default ``per_type`` mode keeps the original behavior and writes one
figure per track family.  ``frequency_distribution`` creates one composite
scene per sample.  Its frequency axis is arranged from left to right as:

1. single line with local attenuation;
2. single line with frequency perturbation;
3. linear line;
4. smooth/Markov-like changing line;
5. a cluster of constant-frequency lines.

All simulator arrays are kept as ``[T, F]``.  The figures use frequency on the
x-axis and time on the y-axis, matching ``imagesc`` followed by ``axis xy`` in
MATLAB and making the requested frequency ordering visible from left to right.

Examples:

    python scripts/visualize_line_track_types.py \
        --output-dir runs/line_track_visualizations --samples-per-type 10

    python scripts/visualize_line_track_types.py \
        --mode frequency_distribution --output-dir runs/line_track_visualizations \
        --samples-per-type 10
"""

import argparse
import json
import random
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as font_manager
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess.line_scene import generate_stateful_track
from src.data.preprocess.spec_augment import (
    DEFAULT_SIMULATION_CONFIG,
    extract_spectrogram,
    generate_background_noise,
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
MODES = ("per_type", "frequency_distribution")

# Blue/cyan/green/yellow false colour used by the earlier LOFAR-style view.
# It keeps a dark-blue noise floor while retaining the smooth MATLAB-like
# colour progression and bright yellow line peaks.
MATLAB_BLUE_CMAP = LinearSegmentedColormap.from_list(
    "matlab_blue_cyan_yellow",
    [
        (0.00, "#06145f"),
        (0.20, "#082b9e"),
        (0.40, "#0759c9"),
        (0.58, "#087bd5"),
        (0.72, "#00acd9"),
        (0.84, "#00cfa3"),
        (0.93, "#78d63a"),
        (1.00, "#fff20a"),
    ],
    N=256,
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="per_type")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/line_track_visualizations"))
    parser.add_argument("--samples-per-type", type=int, default=10,
                        help="Samples per type in per_type mode; composite samples in frequency_distribution mode.")
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--snr", type=float, default=-14.0)
    parser.add_argument("--n-frames", type=int, default=256)
    parser.add_argument("--n-freq", type=int, default=256)
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SIMULATION_CONFIG.sample_rate)
    parser.add_argument("--frame-length-ms", type=int, default=DEFAULT_SIMULATION_CONFIG.frame_length_ms)
    parser.add_argument("--frame-shift-ms", type=int, default=DEFAULT_SIMULATION_CONFIG.frame_shift_ms)
    parser.add_argument("--dpi", type=int, default=140)
    parser.add_argument(
        "--variation-range", type=float, nargs=2, default=[2.0, 5.0],
        metavar=("MIN_HZ", "MAX_HZ"),
        help="Total excursion range for non-constant tracks (default: 2 5 Hz).",
    )
    parser.add_argument(
        "--frequency-jitter-prob", type=float, default=0.75,
        help="Per-frame probability of frequency perturbation in composite mode.",
    )
    parser.add_argument(
        "--frequency-jitter-range", type=float, default=2.0,
        help="Frequency perturbation range in Hz for composite mode.",
    )
    parser.add_argument(
        "--track-types", nargs="+", choices=TRACK_TYPES, default=TRACK_TYPES,
        help="Track types to render in per_type mode (default: all five types).",
    )
    return parser.parse_args()


def _configure_matlab_style() -> None:
    """Use a restrained MATLAB-like white canvas and boxed axes."""
    available = {font.name for font in font_manager.fontManager.ttflist}
    chinese_font = next(
        (name for name in ("Noto Sans CJK SC", "Microsoft YaHei", "SimHei") if name in available),
        "DejaVu Sans",
    )
    plt.rcParams.update({
        "font.family": chinese_font,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "black",
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": "black",
        "ytick.color": "black",
        "legend.frameon": False,
        "image.interpolation": "nearest",
    })


def _require_tf(array: np.ndarray, name: str, n_frames: int, n_freq: int) -> np.ndarray:
    """Validate the simulator's canonical ``[T, F]`` representation."""
    result = np.asarray(array)
    expected = (int(n_frames), int(n_freq))
    if result.shape != expected:
        raise ValueError(f"{name} must have shape [T,F]={expected}, got {result.shape}")
    return result


def _image_extent(n_frames: int, n_freq: int) -> Tuple[float, float, float, float]:
    return (-0.5, n_freq - 0.5, -0.5, n_frames - 0.5)


def _to_db(spec: np.ndarray) -> np.ndarray:
    spec = np.asarray(spec, dtype=np.float64)
    # Match visual_method.py exactly: the simulator input is displayed as a
    # power-like quantity with a 10*log10 transform and a 1e-12 floor.
    return 10.0 * np.log10(np.maximum(spec.astype(np.float32, copy=False), 1e-12))


def _draw_visual_method_spectrogram(ax, spec: np.ndarray, title: str):
    """Render a [T,F] map with visual_method.py's pcolormesh settings."""
    display_spec = _to_db(spec)
    mesh = ax.pcolormesh(display_spec, shading="gouraud", cmap=MATLAB_BLUE_CMAP, rasterized=True)
    ax.set_xlim(0, display_spec.shape[1] - 1)
    ax.invert_yaxis()
    ax.set_box_aspect(1)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return mesh


def _track_arrays(metadata: Dict, base: Dict) -> Tuple[np.ndarray, np.ndarray]:
    n_frames, n_freq = int(base["n_frames"]), int(base["n_freq"])
    latent = np.asarray(metadata.get("latent_tracks", []), dtype=np.float64)
    observed = np.asarray(metadata.get("observed_tracks", []), dtype=np.float64)
    if latent.size == 0:
        latent = np.asarray([pair[0] for pair in base["line_seqs"]], dtype=np.float64)
    if observed.size == 0:
        observed = np.asarray([pair[1] for pair in base["line_seqs"]], dtype=np.float64)
    if latent.ndim != 2 or latent.shape[1] != n_frames:
        raise ValueError(f"latent_tracks must be [K,T], got {latent.shape}")
    if observed.shape != latent.shape:
        raise ValueError(f"observed_tracks must match latent_tracks, got {observed.shape} vs {latent.shape}")
    return latent, observed


def _plot_sample(
    spec: np.ndarray,
    metadata: Dict,
    base: Dict,
    track_type: str,
    sample_index: int,
    output_path: Path,
    dpi: int,
) -> None:
    n_frames, n_freq = int(base["n_frames"]), int(base["n_freq"])
    spec = _require_tf(spec, "spec", n_frames, n_freq)
    mask_obs = _require_tf(metadata["mask_obs"], "mask_obs", n_frames, n_freq)
    mask_latent = _require_tf(metadata["mask_latent"], "mask_latent", n_frames, n_freq)
    latent_tracks, observed_tracks = _track_arrays(metadata, base)
    frames = np.arange(n_frames)
    freqs = np.arange(n_freq)
    extent = _image_extent(n_frames, n_freq)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)

    _draw_visual_method_spectrogram(axes[0, 0], spec, "Noisy spectrogram")

    rgb = np.zeros((n_frames, n_freq, 3), dtype=np.float32)
    rgb[..., 0] = mask_obs
    rgb[..., 1] = mask_latent
    axes[0, 1].imshow(rgb, origin="lower", aspect="auto", extent=extent)
    axes[0, 1].set_title("Targets: red=observed, green=latent")
    axes[0, 1].set_xlabel("Frequency bin")
    axes[0, 1].set_ylabel("Time frame")
    axes[0, 1].set_xlim(0, n_freq - 1)
    axes[0, 1].set_ylim(n_frames - 1, 0)
    axes[0, 1].set_box_aspect(1)

    for line_id, (latent, observed) in enumerate(zip(latent_tracks, observed_tracks)):
        color = plt.get_cmap("tab10")(line_id % 10)
        axes[1, 0].plot(latent, frames, color=color, linewidth=1.4, label=f"line {line_id} latent")
        axes[1, 0].plot(observed, frames, color=color, linestyle="--", linewidth=1.0, alpha=0.8,
                         label=f"line {line_id} observed")
    axes[1, 0].set_title("Generated frequency tracks")
    axes[1, 0].set_xlabel("Frequency bin")
    axes[1, 0].set_ylabel("Time frame")
    axes[1, 0].set_xlim(0, n_freq - 1)
    axes[1, 0].set_ylim(n_frames - 1, 0)
    axes[1, 0].set_box_aspect(1)
    axes[1, 0].grid(True, color="0.82", linewidth=0.5)
    axes[1, 0].legend(fontsize=6, ncol=2, loc="best")

    axes[1, 1].axis("off")
    text = {
        "mode": "per_type",
        "track_type": track_type,
        "sample": sample_index,
        "data_shape": [n_frames, n_freq],
        "num_lines": int(metadata["num_lines"]),
        "relation": metadata["relation"],
        "requested_snr_db": metadata["requested_snr_db"],
        "measured_snr_db": metadata["measured_snr_db"],
        "visibility_mean": metadata["visibility_mean"],
        "sample_rate": metadata["sample_rate"],
    }
    axes[1, 1].text(0.02, 0.98, json.dumps(_jsonable(text), indent=2, ensure_ascii=False),
                    va="top", family="monospace", fontsize=10)
    fig.suptitle(f"Line simulation: {track_type} ({sample_index:02d})", fontsize=14)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _manual_base(
    n_frames: int,
    n_freq: int,
    sample_rate: int,
    frame_length_ms: int,
    frame_shift_ms: int,
    tracks: Sequence[np.ndarray],
    track_types: Sequence[str],
    cluster_ids: Sequence[int],
    amplitudes: Sequence[float],
) -> Dict:
    """Build the small base-scene object expected by the v3 renderer."""
    if len(tracks) != len(track_types) or len(tracks) != len(cluster_ids):
        raise ValueError("tracks, track_types, and cluster_ids must have equal length")
    line_seqs = [(np.asarray(track, dtype=np.float64), np.asarray(track, dtype=np.float64).copy()) for track in tracks]
    label_template = np.zeros((n_frames, n_freq), dtype=np.float32)
    for track in tracks:
        for frame, frequency in enumerate(track):
            index = int(np.floor(float(frequency)))
            if 0 <= index < n_freq:
                label_template[frame, index] = 1.0
    cluster_ids = np.asarray(cluster_ids, dtype=np.int64)
    unique_clusters = sorted(int(value) for value in cluster_ids if int(value) >= 0)
    cluster_sizes = np.asarray([int(np.sum(cluster_ids == value)) for value in unique_clusters], dtype=np.int64)
    return {
        "M": int(n_frames),
        "T": int(round(sample_rate * frame_length_ms / 1000.0)),
        "fs": int(sample_rate),
        "n_freq": int(n_freq),
        "n_frames": int(n_frames),
        "line_seqs": line_seqs,
        "base_amps": [float(value) for value in amplitudes],
        "label_template": label_template,
        "track_type_names": list(track_types),
        "cluster_ids": cluster_ids,
        "num_lines": len(line_seqs),
        "num_clusters": len(unique_clusters),
        "cluster_sizes": cluster_sizes,
        "num_clustered_lines": int(cluster_sizes.sum()),
        "sampled_relation": "separated",
        "variation_ranges": {},
        "prevent_crossing": True,
        "min_track_gap": 1.0,
        "frame_length_ms": int(frame_length_ms),
        "frame_shift_ms": int(frame_shift_ms),
    }


def _distribution_layout(n_freq: int) -> Tuple[np.ndarray, float]:
    low = max(3.0, 0.10 * n_freq)
    high = min(float(n_freq - 4), 0.90 * n_freq)
    if high <= low:
        low, high = 3.0, float(max(4, n_freq - 4))
    centers = np.linspace(low, high, 5)
    spacing = float(np.min(np.diff(centers))) if len(centers) > 1 else float(n_freq)
    half_width = max(3.0, min(0.08 * n_freq, 0.35 * spacing))
    return centers, half_width


def _distribution_categories(args: argparse.Namespace) -> List[Dict]:
    centers, half_width = _distribution_layout(int(args.n_freq))
    cluster_spacing = max(1.5, min(3.0, half_width * 0.45))
    return [
        {
            "name": "single_local_attenuation",
            "label": "单频 + 局部衰减",
            "label_plot": "Attenuation",
            "track_type": "constant",
            "center": float(centers[0]),
            "band": (float(centers[0] - half_width), float(centers[0] + half_width)),
            "offsets": (0.0,),
            "intermittency": True,
            "freq_shift": False,
        },
        {
            "name": "single_frequency_perturbation",
            "label": "单频 + 频率扰动",
            "label_plot": "Jitter",
            "track_type": "constant",
            "center": float(centers[1]),
            "band": (float(centers[1] - half_width), float(centers[1] + half_width)),
            "offsets": (0.0,),
            "intermittency": False,
            "freq_shift": True,
        },
        {
            "name": "linear",
            "label": "线性变化线谱",
            "label_plot": "Linear",
            "track_type": "linear",
            "center": float(centers[2]),
            "band": (float(centers[2] - half_width), float(centers[2] + half_width)),
            "offsets": (0.0,),
            "intermittency": False,
            "freq_shift": False,
        },
        {
            "name": "markov_smooth_random_walk",
            "label": "马尔科夫变化线谱",
            "label_plot": "Markov",
            "track_type": "smooth_random_walk",
            "center": float(centers[3]),
            "band": (float(centers[3] - half_width), float(centers[3] + half_width)),
            "offsets": (0.0,),
            "intermittency": True,
            "freq_shift": False,
        },
        {
            "name": "constant_cluster",
            "label": "成簇的多个单频点",
            "label_plot": "Cluster",
            "track_type": "constant",
            "center": float(centers[4]),
            "band": (float(centers[4] - half_width), float(centers[4] + half_width)),
            "offsets": (-cluster_spacing, 0.0, cluster_spacing),
            "intermittency": False,
            "freq_shift": False,
        },
    ]


def _generate_frequency_distribution_sample(
    args: argparse.Namespace,
    sample_index: int,
) -> Tuple[np.ndarray, Dict, List[Dict]]:
    """Generate one composite [T,F] scene with category-specific rendering."""
    n_frames, n_freq = int(args.n_frames), int(args.n_freq)
    bounds = (2.0, float(n_freq - 2))
    master_rng = np.random.default_rng(int(args.seed) + sample_index)
    clean = np.zeros(int(n_frames * round(args.sample_rate * args.frame_length_ms / 1000.0)), dtype=np.float64)
    category_records: List[Dict] = []
    observed_masks: List[np.ndarray] = []
    latent_masks: List[np.ndarray] = []

    for category_index, category in enumerate(_distribution_categories(args)):
        category_rng = np.random.default_rng(int(args.seed) + sample_index * 1000 + category_index)
        tracks = []
        for offset in category["offsets"]:
            track = generate_stateful_track(
                n_frames=n_frames,
                start_frequency=float(category["center"] + offset),
                frequency_bounds=bounds,
                rng=category_rng,
                track_type=category["track_type"],
                variation_range=(0.0, 0.0) if category["track_type"] == "constant" else tuple(args.variation_range),
            )
            tracks.append(track)
        track_types = [category["track_type"]] * len(tracks)
        cluster_ids = [0] * len(tracks) if len(tracks) > 1 else [-1]
        base = _manual_base(
            n_frames=n_frames,
            n_freq=n_freq,
            sample_rate=args.sample_rate,
            frame_length_ms=args.frame_length_ms,
            frame_shift_ms=args.frame_shift_ms,
            tracks=tracks,
            track_types=track_types,
            cluster_ids=cluster_ids,
            amplitudes=category_rng.uniform(0.65, 0.9, size=len(tracks)),
        )
        _, _, raw_wav, _, metadata = render_spec_from_base(
            base,
            snr=args.snr,
            intermittency=bool(category["intermittency"]),
            freq_shift=bool(category["freq_shift"]),
            intermittency_on_prob=0.75,
            intermittency_on_variation=[0.55, 1.15],
            jitter_prob=float(args.frequency_jitter_prob),
            jitter_range=float(args.frequency_jitter_range),
            noise_type="white",
            return_wav=True,
            return_metadata=True,
            rng=category_rng,
            visibility_mode="markov",
        )
        clean += np.asarray(raw_wav, dtype=np.float64)
        observed_masks.append(_require_tf(metadata["mask_obs"], "mask_obs", n_frames, n_freq))
        latent_masks.append(_require_tf(metadata["mask_latent"], "mask_latent", n_frames, n_freq))
        latent_tracks, observed_tracks = _track_arrays(metadata, base)
        category_records.append({
            "name": category["name"],
            "label": category["label"],
            "label_plot": category["label_plot"],
            "track_type": category["track_type"],
            "band": list(category["band"]),
            "latent_tracks": latent_tracks,
            "observed_tracks": observed_tracks,
            "color": list(plt.get_cmap("tab10")(category_index % 10)),
        })

    signal_power = float(np.mean(clean ** 2))
    noise_power = signal_power / max(10.0 ** (float(args.snr) / 10.0), 1e-12)
    noise = generate_background_noise(clean.shape, noise_power, master_rng)
    spec = extract_spectrogram(
        (clean + noise).astype(np.float32),
        args.sample_rate,
        args.frame_length_ms,
        args.frame_shift_ms,
        n_freq,
    )[:n_frames, :n_freq].astype(np.float32)
    spec = _require_tf(spec, "spec", n_frames, n_freq)
    mask_obs = np.maximum.reduce(observed_masks).astype(np.float32)
    mask_latent = np.maximum.reduce(latent_masks).astype(np.float32)
    latent_tracks = np.concatenate([item["latent_tracks"] for item in category_records], axis=0)
    observed_tracks = np.concatenate([item["observed_tracks"] for item in category_records], axis=0)
    metadata = {
        "mask_obs": mask_obs,
        "mask_latent": mask_latent,
        "latent_tracks": latent_tracks,
        "observed_tracks": observed_tracks,
        "num_lines": int(latent_tracks.shape[0]),
        "relation": "frequency_distribution",
        "requested_snr_db": float(args.snr),
        "measured_snr_db": float(10.0 * np.log10(max(signal_power, 1e-12) / max(float(np.mean(noise ** 2)), 1e-12))),
        "sample_rate": int(args.sample_rate),
        "data_shape": [n_frames, n_freq],
    }
    return spec, metadata, category_records


def _plot_frequency_distribution(
    spec: np.ndarray,
    metadata: Dict,
    categories: Sequence[Dict],
    output_path: Path,
    dpi: int,
) -> None:
    n_frames, n_freq = metadata["data_shape"]
    spec = _require_tf(spec, "spec", n_frames, n_freq)
    # Keep the target arrays in the composite metadata for downstream use,
    # but deliberately do not overlay them on the spectrum panel.
    _require_tf(metadata["mask_obs"], "mask_obs", n_frames, n_freq)
    _require_tf(metadata["mask_latent"], "mask_latent", n_frames, n_freq)
    frames = np.arange(n_frames)
    freqs = np.arange(n_freq)
    extent = _image_extent(n_frames, n_freq)
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True, constrained_layout=True)

    # Region shading belongs only to the diagnostic track panel.  The
    # spectrum panel below is intentionally a clean pcolormesh with no
    # truth, boundary, or category annotations.
    for category in categories:
        color = tuple(category["color"])
        axes[1].axvspan(category["band"][0], category["band"][1], color=color, alpha=0.08, linewidth=0)

    _draw_visual_method_spectrogram(
        axes[0], spec, "Composite line families: frequency increases left to right"
    )
    for category in categories:
        color = tuple(category["color"])
        for line_index, (latent, observed) in enumerate(zip(category["latent_tracks"], category["observed_tracks"])):
            axes[1].plot(latent, frames, color=color, linewidth=1.5,
                         label=category["label_plot"] if line_index == 0 else None)
            axes[1].plot(observed, frames, color=color, linestyle="--", linewidth=0.9, alpha=0.85)
        center = 0.5 * (category["band"][0] + category["band"][1])
        axes[1].text(center, n_frames - 1, category["label_plot"], color=color, fontsize=9,
                     ha="center", va="top", rotation=90, clip_on=True)
    axes[1].set_title("Latent tracks (solid) and observed tracks (dashed)")
    axes[1].set_xlabel("Frequency bin")
    axes[1].set_ylabel("Time frame")
    axes[1].set_xlim(0, n_freq - 1)
    axes[1].set_ylim(n_frames - 1, 0)
    axes[1].set_box_aspect(1)
    axes[1].grid(True, color="0.82", linewidth=0.5)
    axes[1].legend(loc="upper left", fontsize=8, ncol=2)
    fig.suptitle(
        f"Frequency-distribution line simulation ({metadata['data_shape'][0]}×{metadata['data_shape'][1]} [T,F])",
        fontsize=14,
    )
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _load_manifest(path: Path) -> List[Dict]:
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else []
    except json.JSONDecodeError:
        return []


def _manifest_sort_key(item: Dict):
    if item.get("mode") == "frequency_distribution":
        return (1, 0, int(item.get("sample_index", 0)))
    track_type = item.get("track_type", "")
    return (0, TRACK_TYPES.index(track_type) if track_type in TRACK_TYPES else len(TRACK_TYPES), int(item.get("sample_index", 0)))


def _generate_per_type(args: argparse.Namespace, manifest: List[Dict]) -> List[Dict]:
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
                frame_length_ms=args.frame_length_ms,
                frame_shift_ms=args.frame_shift_ms,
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
                "mode": "per_type",
                "track_type": track_type,
                "sample_index": sample_index,
                "seed": seed,
                "path": str(output_path),
                "data_shape": [args.n_frames, args.n_freq],
            }
            manifest = [item for item in manifest if not (
                item.get("mode", "per_type") == "per_type"
                and item.get("track_type") == track_type
                and int(item.get("sample_index", -1)) == sample_index
            )]
            manifest.append(record)
    return manifest


def _generate_frequency_distribution(args: argparse.Namespace, manifest: List[Dict]) -> List[Dict]:
    output_dir = args.output_dir / "frequency_distribution"
    output_dir.mkdir(parents=True, exist_ok=True)
    for sample_index in range(args.samples_per_type):
        spec, metadata, categories = _generate_frequency_distribution_sample(args, sample_index)
        output_path = output_dir / f"frequency_distribution_{sample_index:02d}.png"
        _plot_frequency_distribution(spec, metadata, categories, output_path, args.dpi)
        record = {
            "mode": "frequency_distribution",
            "sample_index": sample_index,
            "seed": int(args.seed + sample_index),
            "path": str(output_path),
            "data_shape": list(metadata["data_shape"]),
            "snr_db": float(args.snr),
            "categories": [
                {
                    "name": category["name"],
                    "label": category["label"],
                    "track_type": category["track_type"],
                    "frequency_band": category["band"],
                    "line_count": len(category["latent_tracks"]),
                }
                for category in categories
            ],
        }
        manifest = [item for item in manifest if not (
            item.get("mode") == "frequency_distribution"
            and int(item.get("sample_index", -1)) == sample_index
        )]
        manifest.append(record)
    return manifest


def generate_visualizations(args: argparse.Namespace) -> List[Dict]:
    if args.samples_per_type <= 0:
        raise ValueError("--samples-per-type must be positive")
    if args.n_frames <= 0 or args.n_freq <= 0:
        raise ValueError("--n-frames and --n-freq must be positive")
    if args.variation_range[0] < 0 or args.variation_range[1] < args.variation_range[0]:
        raise ValueError("--variation-range must be non-negative and ordered")
    if not 0.0 <= args.frequency_jitter_prob <= 1.0:
        raise ValueError("--frequency-jitter-prob must be in [0, 1]")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _configure_matlab_style()
    manifest_path = args.output_dir / "manifest.json"
    manifest = _load_manifest(manifest_path)
    if args.mode == "frequency_distribution":
        manifest = _generate_frequency_distribution(args, manifest)
    else:
        manifest = _generate_per_type(args, manifest)
    manifest.sort(key=_manifest_sort_key)
    manifest_path.write_text(json.dumps(_jsonable(manifest), indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    args = _args()
    manifest = generate_visualizations(args)
    print(f"Generated {len(manifest)} figures in {args.output_dir}")
    if args.mode == "frequency_distribution":
        print(f"  frequency_distribution: {args.samples_per_type}")
    else:
        for track_type in args.track_types:
            print(f"  {track_type}: {args.samples_per_type}")


if __name__ == "__main__":
    main()
