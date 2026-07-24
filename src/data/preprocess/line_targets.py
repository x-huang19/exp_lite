"""Target construction for simulated line scenes."""

from typing import Iterable, Optional, Tuple

import numpy as np

from .line_scene import SimLine


def track_to_mask(track: np.ndarray, n_freq: int, visibility: Optional[np.ndarray] = None) -> np.ndarray:
    mask = np.zeros((len(track), n_freq), dtype=np.float32)
    for frame, frequency in enumerate(track):
        bin_idx = int(np.floor(float(frequency)))
        if 0 <= bin_idx < n_freq and (visibility is None or visibility[frame] > 0.0):
            mask[frame, bin_idx] = 1.0
    return mask


def build_line_targets(lines: Iterable[SimLine], n_frames: int, n_freq: int) -> Tuple[np.ndarray, np.ndarray]:
    mask_obs = np.zeros((n_frames, n_freq), dtype=np.float32)
    mask_latent = np.zeros_like(mask_obs)
    for line in lines:
        mask_obs = np.maximum(mask_obs, track_to_mask(line.observed_frequency, n_freq, line.visibility))
        mask_latent = np.maximum(mask_latent, track_to_mask(line.latent_frequency, n_freq))
    return mask_obs, mask_latent


def build_observability_valid_mask(
    mask_obs: np.ndarray,
    mask_latent: np.ndarray,
    base_valid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Ignore latent-but-unobserved pixels instead of treating them as negatives."""
    valid = (
        np.ones_like(mask_obs, dtype=np.float32)
        if base_valid is None
        else np.asarray(base_valid, dtype=np.float32).copy()
    )
    valid[(np.asarray(mask_latent) > 0.5) & (np.asarray(mask_obs) <= 0.5)] = 0.0
    return valid


def build_valid_mask(
    n_frames: int,
    n_freq: int,
    time_mask: Optional[Tuple[int, int]] = None,
    unobservable: Optional[np.ndarray] = None,
) -> np.ndarray:
    valid = np.ones((n_frames, n_freq), dtype=np.float32)
    if time_mask is not None:
        start, end = time_mask
        valid[max(0, int(start)):min(n_frames, int(end)), :] = 0.0
    if unobservable is not None:
        valid[np.asarray(unobservable, dtype=bool)] = 0.0
    return valid
