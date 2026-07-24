"""Small, dependency-free building blocks for simulated line scenes.

The simulator deliberately keeps the scene representation separate from
rendering.  This makes the latent track, observed track and visibility state
available to both the renderer and target builder without duplicating jitter
logic.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass
class SimLine:
    line_id: int
    target_id: int
    latent_frequency: np.ndarray
    observed_frequency: np.ndarray
    source_amplitude: np.ndarray
    observed_amplitude: np.ndarray
    visibility: np.ndarray


TRACK_TYPES = ("constant", "linear", "smooth_random_walk", "piecewise_linear", "low_rate_modulation")
DEFAULT_TRACK_TYPES = {
    "constant": 0.30,
    "linear": 0.25,
    "smooth_random_walk": 0.20,
    "piecewise_linear": 0.15,
    "low_rate_modulation": 0.10,
}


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


def generate_stateful_track(
    n_frames: int,
    start_frequency: float,
    frequency_bounds: Tuple[float, float],
    rng: Optional[np.random.Generator] = None,
    track_type: str = "constant",
    max_velocity: float = 1.5,
    max_acceleration: float = 0.25,
) -> np.ndarray:
    """Generate a continuous, bounded frequency track in frequency bins."""
    rng = rng or np.random.default_rng()
    n_frames = max(1, int(n_frames))
    low, high = map(float, frequency_bounds)
    start = float(np.clip(start_frequency, low, high))
    track_type = str(track_type).lower()
    t = np.arange(n_frames, dtype=np.float64)
    if track_type == "constant":
        track = np.full(n_frames, start)
    elif track_type == "linear":
        slope = float(rng.uniform(-max_velocity, max_velocity))
        track = start + slope * t
    elif track_type == "low_rate_modulation":
        amplitude = float(rng.uniform(0.5, max(0.5, (high - low) * 0.15)))
        period = float(rng.uniform(max(8.0, n_frames * 0.5), max(9.0, n_frames * 2.0)))
        track = start + amplitude * np.sin(2.0 * np.pi * t / period)
    elif track_type == "piecewise_linear":
        knots = max(2, min(5, int(np.ceil(n_frames / 32))))
        knot_x = np.linspace(0, n_frames - 1, knots)
        knot_y = start + np.cumsum(rng.uniform(-max_velocity, max_velocity, size=knots))
        knot_y[0] = start
        track = np.interp(t, knot_x, knot_y)
    else:  # smooth_random_walk
        velocity = float(rng.uniform(-max_velocity, max_velocity))
        track = np.empty(n_frames, dtype=np.float64)
        track[0] = start
        for idx in range(1, n_frames):
            velocity = float(np.clip(velocity + rng.normal(0.0, max_acceleration), -max_velocity, max_velocity))
            track[idx] = track[idx - 1] + velocity
    return _reflect(track, low, high)


def generate_markov_visibility(
    n_frames: int,
    rng: Optional[np.random.Generator] = None,
    visible_prob: float = 0.72,
    weak_prob: float = 0.18,
) -> np.ndarray:
    """Return smooth visibility amplitudes: visible, weak, or occluded."""
    rng = rng or np.random.default_rng()
    states = np.empty(max(1, int(n_frames)), dtype=np.int64)
    state = 0 if rng.random() < visible_prob else (1 if rng.random() < weak_prob else 2)
    for idx in range(states.size):
        if idx and rng.random() < 0.08:
            state = int(rng.choice([0, 1, 2], p=[0.70, 0.20, 0.10]))
        states[idx] = state
    return np.select([states == 0, states == 1], [rng.uniform(0.7, 1.0, states.size), rng.uniform(0.2, 0.7, states.size)], default=0.0).astype(np.float32)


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
    config = {str(k): max(0.0, float(v)) for k, v in config.items()}
    total = sum(config.values()) or 1.0
    return {key: value / total for key, value in config.items()}

