"""Small, dependency-free building blocks for simulated line scenes.

The simulator deliberately keeps the scene representation separate from
rendering.  This makes the latent track, observed track and visibility state
available to both the renderer and target builder without duplicating jitter
logic.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple, Any

import numpy as np


class InvalidSceneError(ValueError):
    """Raised when a sampled scene cannot satisfy the geometric constraints."""


@dataclass
class SimLine:
    line_id: int
    target_id: int
    latent_frequency: np.ndarray
    observed_frequency: np.ndarray
    source_amplitude: np.ndarray
    observed_amplitude: np.ndarray
    visibility: np.ndarray


@dataclass
class LineScene:
    """Latent scene description shared by online renderings."""

    scene_id: int
    sample_rate: int
    n_frames: int
    n_freq: int
    latent_tracks: list[np.ndarray]
    track_types: list[str]
    base_amplitudes: np.ndarray
    cluster_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    relation: str = "separated"
    target_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    requested_variation_ranges: dict = field(default_factory=dict)
    prevent_crossing: bool = True
    min_track_gap: float = 1.0


@dataclass(frozen=True)
class RenderConfig:
    snr_db: float = -20.0
    intermittency: bool = True
    block_size: tuple[int, int] = (6, 48)
    on_probability: float = 0.7
    visible_range: tuple[float, float] = (0.7, 1.3)
    weak_range: tuple[float, float] = (0.1, 0.3)
    occluded_scale: float = 0.0
    jitter_probability: float = 0.1
    jitter_range_hz: float = 2.0
    time_masking: bool = False
    time_mask_length: int = 0
    noise_type: str = "white"
    structured_h0_ratio: float = 0.5


TRACK_TYPES = ("constant", "linear", "smooth_random_walk", "piecewise_linear", "low_rate_modulation", "local_bump")
DEFAULT_TRACK_TYPES = {
    "constant": 0.30,
    "linear": 0.25,
    "smooth_random_walk": 0.20,
    "piecewise_linear": 0.15,
    "low_rate_modulation": 0.10,
}
DEFAULT_VARIATION_RANGES = {
    "constant": (0.0, 0.0),
    # Total track excursion in Hz/bin over the generated sequence.
    "linear": (2.0, 5.0),
    "smooth_random_walk": (2.0, 5.0),
    "piecewise_linear": (2.0, 5.0),
    "low_rate_modulation": (2.0, 5.0),
    "local_bump": (1.0, 3.0),
}


def make_seed(base_seed: int, idx: int, epoch: int, stream: str) -> int:
    """Stable semantic seed; execution worker identity is intentionally absent."""
    stream_code = {
        "scene": 101,
        "render": 211,
        "noise": 307,
        "time_mask": 401,
        "robust": 503,
    }[str(stream)]
    value = int(base_seed) * 1000003 + int(idx) * 9176 + int(epoch) * 131 + stream_code
    return value & 0xFFFFFFFF


def make_scene_seed(base_seed: int, idx: int) -> int:
    """Seed the latent scene independently of SNR and render epoch."""
    return make_seed(base_seed, idx, 0, "scene")


def make_render_seed(
    base_seed: int,
    idx: int,
    snr_db: int,
    epoch: int,
    stream: str = "render",
) -> int:
    """Seed a rendering stream while keeping fixed/offline scenes pairable."""
    snr_offset = abs(int(snr_db)) * 1009
    return make_seed(int(base_seed) + snr_offset, idx, epoch, stream)


def _reflect(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Reflect a track at the frequency boundaries instead of clipping it."""
    if high <= low:
        return np.full_like(values, low)
    width = high - low
    x = (values - low) % (2.0 * width)
    return low + np.where(x <= width, x, 2.0 * width - x)


def choose_track_type(rng: np.random.Generator, probabilities: Optional[Dict[str, float]] = None) -> str:
    probabilities = probabilities or DEFAULT_TRACK_TYPES
    names = [name for name in probabilities if name in TRACK_TYPES]
    if not names:
        return "constant"
    probs = np.asarray([max(0.0, float(probabilities[name])) for name in names], dtype=np.float64)
    probs /= probs.sum() if probs.sum() else 1.0
    return str(rng.choice(names, p=probs))


def resolve_variation_range(track_type: str, variation_ranges: Optional[Dict[str, Tuple[float, float]]] = None) -> Tuple[float, float]:
    ranges = dict(DEFAULT_VARIATION_RANGES)
    if variation_ranges:
        ranges.update(variation_ranges)
    value = ranges.get(str(track_type).lower(), (0.0, 0.0))
    if isinstance(value, (int, float)):
        value = (0.0, float(value))
    low, high = float(value[0]), float(value[1])
    if low < 0.0 or high < low:
        raise ValueError(f"invalid variation range for {track_type}: {value}")
    return low, high


def generate_stateful_track(
    n_frames: int,
    start_frequency: float,
    frequency_bounds: Tuple[float, float],
    rng: Optional[np.random.Generator] = None,
    track_type: str = "constant",
    max_velocity: float = 1.5,
    max_acceleration: float = 0.25,
    variation_range: Optional[Tuple[float, float]] = None,
    local_bump_version: str = "compact_v1",
) -> np.ndarray:
    """Generate a continuous track with a bounded total frequency excursion."""
    rng = rng or np.random.default_rng()
    n_frames = max(1, int(n_frames))
    low, high = map(float, frequency_bounds)
    start = float(np.clip(start_frequency, low, high))
    track_type = str(track_type).lower()
    t = np.arange(n_frames, dtype=np.float64)
    span_low, span_high = resolve_variation_range(track_type, {track_type: variation_range} if variation_range is not None else None)
    span = float(rng.uniform(span_low, span_high)) if span_high > span_low else span_low
    if track_type == "constant" or span == 0.0:
        track = np.full(n_frames, start)
    elif track_type == "linear":
        direction = -1.0 if rng.random() < 0.5 else 1.0
        if direction > 0:
            start = min(start, high - span)
        else:
            start = max(start, low + span)
        track = start + direction * np.linspace(0.0, span, n_frames)
    elif track_type == "low_rate_modulation":
        amplitude = span / 2.0
        period = float(rng.uniform(max(8.0, n_frames * 0.5), max(9.0, n_frames * 2.0)))
        center = float(np.clip(start, low + amplitude, high - amplitude))
        track = center + amplitude * np.sin(2.0 * np.pi * t / period)
    elif track_type == "piecewise_linear":
        knots = max(2, min(5, int(np.ceil(n_frames / 32))))
        knot_x = np.linspace(0, n_frames - 1, knots)
        knot_y = start + np.cumsum(rng.uniform(-max_velocity, max_velocity, size=knots))
        knot_y[0] = start
        raw = np.interp(t, knot_x, knot_y)
        raw_span = float(np.ptp(raw))
        center = float(np.clip(start, low + span / 2.0, high - span / 2.0))
        track = center + (raw - raw.mean()) * (span / raw_span if raw_span > 1e-8 else 0.0)
    elif track_type == "local_bump":
        if local_bump_version == "legacy_v4":
            # Exact historical RNG/shape for frozen v4 configs/checkpoints.
            ramp = min(max(2, int(rng.integers(8, 17))), max(2, n_frames // 2))
            plateau = max(0, n_frames - 2 * ramp)
            bump = np.concatenate((
                np.linspace(0.0, span, ramp, endpoint=False),
                np.full(plateau, span),
                np.linspace(span, 0.0, n_frames - ramp - plateau),
            ))[:n_frames]
        elif local_bump_version == "compact_v1":
            # Interior raised-cosine excursion, 32–64 s on the v4 1-s grid.
            # Keep the requested 1–3 Hz span, never enlarge it for the reader.
            width = min(int(rng.integers(32, 65)), max(1, n_frames - 2))
            bump = np.zeros(n_frames)
            start_at = int(rng.integers(1, n_frames - width)) if n_frames > width + 1 else 0
            phase = np.linspace(0., 2. * np.pi, width)
            bump[start_at:start_at + width] = span * (1. - np.cos(phase)) / 2.
        else:
            raise ValueError(f"unknown local_bump version: {local_bump_version}")
        direction = -1.0 if rng.random() < 0.5 else 1.0
        center = float(np.clip(start, low + span, high - span))
        track = center + direction * bump
    else:  # smooth_random_walk
        velocity = float(rng.uniform(-max_velocity, max_velocity))
        track = np.empty(n_frames, dtype=np.float64)
        track[0] = start
        for idx in range(1, n_frames):
            velocity = float(np.clip(velocity + rng.normal(0.0, max_acceleration), -max_velocity, max_velocity))
            track[idx] = track[idx - 1] + velocity
        raw_span = float(np.ptp(track))
        center = float(np.clip(start, low + span / 2.0, high - span / 2.0))
        track = center + (track - track.mean()) * (span / raw_span if raw_span > 1e-8 else 0.0)
    if track_type != "constant" and span > 0.0:
        actual_span = float(np.ptp(track))
        if actual_span > 1e-8:
            center = float(np.clip(track.mean(), low + span / 2.0, high - span / 2.0))
            track = center + (track - track.mean()) * (span / actual_span)
    return _reflect(track, low, high)


def enforce_non_crossing_tracks(
    tracks: Sequence[np.ndarray], frequency_bounds: Tuple[float, float], min_gap: float = 1.0
) -> list[np.ndarray]:
    """Order tracks by their initial frequency and guarantee no crossing.

    Tracks are shifted as rigid curves, so their requested excursion is
    preserved whenever the available frequency range is large enough.
    """
    if len(tracks) == 0:
        return []
    low, high = map(float, frequency_bounds)
    ordered = [np.asarray(track, dtype=np.float64).copy() for track in sorted(tracks, key=lambda value: value[0])]
    for index in range(1, len(ordered)):
        ordered[index] += max(0.0, float(np.max(ordered[index - 1] + min_gap - ordered[index])))
    minimum, maximum = min(float(track.min()) for track in ordered), max(float(track.max()) for track in ordered)
    if maximum > high:
        shift = high - maximum
        ordered = [track + shift for track in ordered]
    if minimum < low:
        shift = low - minimum
        ordered = [track + shift for track in ordered]
    clipped = [np.clip(track, low, high) for track in ordered]
    if not validate_non_crossing_tracks(clipped, (low, high), min_gap):
        raise InvalidSceneError("unable to place non-crossing tracks within frequency bounds")
    return clipped


def validate_non_crossing_tracks(
    tracks: Sequence[np.ndarray], frequency_bounds: Tuple[float, float], min_gap: float = 1.0
) -> bool:
    """Check bounds and pairwise separation without modifying the tracks."""
    if len(tracks) == 0:
        return True
    low, high = map(float, frequency_bounds)
    ordered = sorted((np.asarray(track) for track in tracks), key=lambda value: value[0])
    if any(float(track.min()) < low or float(track.max()) > high for track in ordered):
        return False
    for first, second in zip(ordered, ordered[1:]):
        if float(np.min(second - first)) < float(min_gap) - 1e-6:
            return False
    return True


def generate_markov_visibility(
    n_frames: int,
    rng: Optional[np.random.Generator] = None,
    visible_prob: float = 0.72,
    weak_prob: float = 0.18,
    transition: Optional[np.ndarray] = None,
    visible_range: Tuple[float, float] = (0.7, 1.3),
    weak_range: Tuple[float, float] = (0.1, 0.3),
    occluded_scale: float = 0.0,
) -> np.ndarray:
    """Return smooth visibility amplitudes: visible, weak, or occluded."""
    rng = rng or np.random.default_rng()
    states = np.empty(max(1, int(n_frames)), dtype=np.int64)
    occluded_prob = 1.0 - float(visible_prob) - float(weak_prob)
    if min(float(visible_prob), float(weak_prob), occluded_prob) < 0.0:
        raise ValueError("visibility probabilities must be non-negative and sum to <= 1")
    state = int(rng.choice([0, 1, 2], p=[visible_prob, weak_prob, occluded_prob]))
    transition = np.asarray(
        transition if transition is not None else
        [[0.94, 0.05, 0.01], [0.15, 0.75, 0.10], [0.08, 0.17, 0.75]],
        dtype=np.float64,
    )
    if transition.shape != (3, 3) or np.any(transition < 0) or not np.allclose(transition.sum(axis=1), 1.0):
        raise ValueError("visibility transition must be a non-negative 3x3 row-stochastic matrix")
    for idx in range(states.size):
        if idx:
            state = int(rng.choice([0, 1, 2], p=transition[state]))
        states[idx] = state
    return np.select(
        [states == 0, states == 1],
        [rng.uniform(*visible_range, states.size), rng.uniform(*weak_range, states.size)],
        default=float(occluded_scale),
    ).astype(np.float32)


def generate_smooth_log_ar(
    n_frames: int,
    rng: Optional[np.random.Generator] = None,
    rho: float = 0.96,
    sigma: float = 0.08,
    minimum: float = 0.05,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    values = np.empty(max(1, int(n_frames)), dtype=np.float64)
    values[0] = rng.normal(0.0, sigma)
    for idx in range(1, values.size):
        values[idx] = rho * values[idx - 1] + rng.normal(0.0, sigma * np.sqrt(max(1e-6, 1.0 - rho * rho)))
    return np.maximum(minimum, np.exp(values)).astype(np.float32)


def make_relation_config(config: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    config = config or {"separated": 1.0}
    unsupported = set(config) - {"separated"}
    if unsupported:
        raise ValueError(f"relations are not implemented in the non-crossing v1 simulator: {sorted(unsupported)}")
    config = {str(k): max(0.0, float(v)) for k, v in config.items()}
    total = sum(config.values()) or 1.0
    return {key: value / total for key, value in config.items()}
