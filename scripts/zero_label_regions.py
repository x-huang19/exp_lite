#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np


# Edit these ranges when you want fixed regions baked into the script.
# Slices use numpy semantics: end is exclusive.
ZERO_RANGES = [
    # ship seg0
    # {"time": [0, 256], "freq": [32, 33]},
    # {"time": [0, 256], "freq": [0, 30]},
    # {"time": [0, 256], "freq": [156, 160]},

    # ship2 seg0
    {"time": [0, 256], "freq": [126, 128]},
    {"time": [0, 256], "freq": [255, 256]},
    {"time": [0, 256], "freq": [146, 160]},
    {"time": [0, 256], "freq": [213, 225]},
]

ONE_RANGES = [
    {"time": [0, 256], "freq": 128},
    {"time": [0, 256], "freq": 215},
]


Range2D = Tuple[int, int, int, int]
PointTimeRange = Tuple[int, int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set selected 2D label regions to zero."
    )
    parser.add_argument("--label", required=True, help="Input label .npy path.")
    parser.add_argument(
        "--output",
        default=None,
        help="Output .npy path. Defaults to '<label_stem>_masked.npy'.",
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Overwrite --label instead of writing a separate output file.",
    )
    parser.add_argument(
        "--range",
        dest="ranges",
        action="append",
        nargs=4,
        type=int,
        metavar=("TIME_START", "TIME_END", "FREQ_START", "FREQ_END"),
        help="Region to zero. Can be passed multiple times.",
    )
    parser.add_argument(
        "--one",
        dest="one_ranges",
        action="append",
        nargs=3,
        type=int,
        metavar=("TIME_START", "TIME_END", "FREQ_INDEX"),
        help="Set one frequency point to 1 over a time range. Can be passed multiple times.",
    )
    return parser.parse_args()


def ranges_from_constants() -> List[Range2D]:
    ranges = []
    for item in ZERO_RANGES:
        time_start, time_end = item["time"]
        freq_start, freq_end = item["freq"]
        ranges.append((time_start, time_end, freq_start, freq_end))
    return ranges


def one_ranges_from_constants() -> List[PointTimeRange]:
    ranges = []
    for item in ONE_RANGES:
        time_start, time_end = item["time"]
        freq_idx = item["freq"]
        ranges.append((time_start, time_end, freq_idx))
    return ranges


def validate_ranges(ranges: Sequence[Range2D], shape: Tuple[int, int]) -> None:
    time_size, freq_size = shape
    for time_start, time_end, freq_start, freq_end in ranges:
        if not (0 <= time_start < time_end <= time_size):
            raise ValueError(
                f"time range [{time_start}, {time_end}) out of bounds for size {time_size}."
            )
        if not (0 <= freq_start < freq_end <= freq_size):
            raise ValueError(
                f"freq range [{freq_start}, {freq_end}) out of bounds for size {freq_size}."
            )


def validate_one_ranges(ranges: Sequence[PointTimeRange], shape: Tuple[int, int]) -> None:
    time_size, freq_size = shape
    for time_start, time_end, freq_idx in ranges:
        if not (0 <= time_start < time_end <= time_size):
            raise ValueError(
                f"time range [{time_start}, {time_end}) out of bounds for size {time_size}."
            )
        if not (0 <= freq_idx < freq_size):
            raise ValueError(f"freq index {freq_idx} out of bounds for size {freq_size}.")


def default_output_path(label_path: Path) -> Path:
    return label_path.with_name(f"{label_path.stem}_masked{label_path.suffix}")


def plot_label(label: np.ndarray, out_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
    mesh = ax.imshow(label, cmap="binary", aspect="auto", interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("freq")
    ax.set_ylabel("time")
    fig.colorbar(mesh, ax=ax)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    label_path = Path(args.label).expanduser()
    if not label_path.is_file():
        raise FileNotFoundError(f"label file not found: {label_path}")

    if args.inplace and args.output:
        raise ValueError("--output cannot be used together with --inplace.")

    if args.inplace:
        output_path = label_path
    elif args.output:
        output_path = Path(args.output).expanduser()
    else:
        output_path = default_output_path(label_path)

    ranges = [tuple(item) for item in args.ranges] if args.ranges else ranges_from_constants()
    one_ranges = (
        [tuple(item) for item in args.one_ranges]
        if args.one_ranges
        else one_ranges_from_constants()
    )
    if not ranges and not one_ranges:
        raise ValueError(
            "No edits provided. Edit ZERO_RANGES/ONE_RANGES or pass --range/--one values."
        )

    label = np.load(label_path)
    if label.ndim != 2:
        raise ValueError(f"Expected a 2D label array, got shape {label.shape}.")

    validate_ranges(ranges, label.shape)
    validate_one_ranges(one_ranges, label.shape)
    before_nonzero = int(np.count_nonzero(label))
    edited = np.array(label, copy=True)
    for time_start, time_end, freq_start, freq_end in ranges:
        edited[time_start:time_end, freq_start:freq_end] = 0
    for time_start, time_end, freq_idx in one_ranges:
        edited[time_start:time_end, freq_idx] = 1
    after_nonzero = int(np.count_nonzero(edited))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, edited)
    original_png_path = output_path.with_name(f"{output_path.stem}_original.png")
    updated_png_path = output_path.with_name(f"{output_path.stem}_updated.png")
    plot_label(label, original_png_path, "Original label")
    plot_label(edited, updated_png_path, "Updated label")
    print(f"saved: {output_path}")
    print(f"original png: {original_png_path}")
    print(f"updated png: {updated_png_path}")
    print(f"nonzero: {before_nonzero} -> {after_nonzero}")


if __name__ == "__main__":
    main()
