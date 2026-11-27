"""Render single-band views from the v3 continuous-waveform mothers."""

import numpy as np

from scripts.audit_measured_tonal_attribution import power_frames
from scripts.trajectory_attribution_v2 import frame_labels, joint_frame_labels
from scripts.weak_line_recovery_data import natural_parameters, rng
from src.data.preprocess.attribution_grid import check_tile
from src.data.preprocess.native_background import apply_native_overlap, background_spectrum, native_overlap, native_support
from src.data.preprocess.spec_augment import hann_noise_power_1hz
from src.data.preprocess.trajectory_attribution import FRAMES, FS, HALF_BAND, mixture_spectrum
from src.data.preprocess.trajectory_attribution_v2 import (
    _amplitude, _wave, event_weight, stream, waveform_family_v2,
)
from src.model.weak_line_single_band import BAND_START_HZ, BAND_STOP_HZ, dense_targets


def single_band_parameters(role, root):
    for p in natural_parameters(role, root, 48):
        draw = rng(root, p["index"], 23)
        p.update(input_protocol="single_30_285_v1", fixed_input_tiles=False,
                 origin=BAND_START_HZ, center_hz=float(draw.uniform(53., 262.)))
        yield p


def _displaced_neighbor(p, waves, frequency, new_spacing):
    """Use the original neighbor amplitude and initial phase at a larger gap."""
    root, index = p["root"], p["index"]
    time = (np.arange(len(waves[1])) + .5) / FS
    event = event_weight(time, p["neighbor_onset_s"], p["neighbor_duration_s"],
                         p["neighbor_fall_s"], p["neighbor_rise_s"])
    amplitude = _amplitude(time, stream(root, index, "neighbor_amplitude"),
                           event, p["neighbor_depth_db"])
    phase = stream(root, index, "phase").uniform(0, 2*np.pi, 2)[1]
    original = _wave(amplitude, frequency[1], phase)
    anchor = (time >= 15) & (time < 45)
    ratio = np.mean(waves[0][anchor]**2) / np.mean(original[anchor]**2)
    scale = np.sqrt(ratio * 10**(p["anchor_contrast_db"] / 10))
    if not np.array_equal(original * scale, waves[1]):
        raise ValueError("far counterfactual did not reproduce the original neighbor envelope")
    moved = frequency[1] + p["side"] * (new_spacing - p["spacing_hz"])
    return _wave(amplitude, moved, phase) * scale, moved


def _power_ratio_db(signal, background):
    return float(10 * np.log10(np.mean(signal) / np.mean(background)))


def _plateau(p):
    starts = p["crop_sample"] + np.arange(FRAMES)*FS
    centers = (starts + FS/2) / FS
    weak = (centers >= p["onset_s"]) & (centers < p["onset_s"] + p["duration_s"])
    return centers, starts[weak, None] + np.arange(FS)


def single_band_family(p, external_wave=None, *, far_spacing_hz=None, extra_centers=(), include_h0=False):
    """Yield each condition on one shared waveform timeline and background."""
    nonstationary = p["recipe"] == "nonstationary"
    recipe = dict(p, recipe="white") if nonstationary else p
    family = waveform_family_v2(recipe, external_wave=external_wave)
    _, waves, frequency, background, _, _ = next(family)
    if nonstationary:
        time = (np.arange(len(background)) + .5) / FS
        draw = rng(p["root"], p["index"], 24)
        modulation = 1. + .65 * np.sin(2*np.pi*time/draw.uniform(24., 72.) + draw.uniform(0, 2*np.pi))
        background = background * modulation
        _, indices = _plateau(p)
        center = np.interp(indices[:, 0] / FS + .5, time, frequency[0])
        measured = _power_ratio_db(waves[0][indices]**2,
                                   hann_noise_power_1hz(background[indices], center, FS))
        background *= 10**((measured - p["weak_snr_1hz_db"]) / 20)
    if extra_centers:
        phase = rng(p["root"], p["index"], 25).uniform(0, 2*np.pi, len(extra_centers))
        extra_f = [np.full_like(frequency[0], center) for center in extra_centers]
        if any(np.min(abs(extra - f)) < 12. for i, extra in enumerate(extra_f)
               for f in [*frequency, *extra_f[:i]]):
            raise ValueError("capacity-check lines must stay separated from the core and each other")
        extras = [_wave(np.full_like(waves[0], .3), f, phase[i]) for i, f in enumerate(extra_f)]
    else:
        extras, extra_f = [], []
    yield "reference", [*waves, *extras], [*frequency, *extra_f], background
    if include_h0:
        yield "background", [], [], background
    if len(waves) == 2:
        yield "isolated", waves[:1], frequency[:1], background
    if far_spacing_hz is not None:
        if len(waves) != 2 or not p["spacing_hz"] < far_spacing_hz <= 12.:
            raise ValueError("far spacing requires a pair and a larger gap at most 12 Hz")
        neighbor, moved = _displaced_neighbor(p, waves, frequency, far_spacing_hz)
        yield "far", [waves[0], neighbor], [frequency[0], moved], background
    for label, changed, shifted, _, _, _ in family:
        yield label, None if changed is None else [*changed, *extras], [*shifted, *extra_f], background


def render_single_band(p, waves, frequency, background, shift=0, *, check_clean=False,
                       native_aware=False, joint=False):
    """Return a single spectrogram plus truth, observability and dense masks."""
    start = p["crop_sample"] + shift
    end = start + FRAMES*FS
    cut = slice(start, end)
    if start < 0 or end > len(background) or len(waves) != len(frequency):
        raise ValueError("view needs complete aligned waveforms")
    time = (np.arange(len(background)) + .5) / FS
    centers = (start + np.arange(FRAMES)*FS + FS/2) / FS
    tracks = np.asarray([np.interp(centers, time, f) for f in frequency]).reshape(-1, FRAMES)
    band = np.rint(tracks)
    if ((band - HALF_BAND < BAND_START_HZ) | (band + HALF_BAND >= BAND_STOP_HZ)).any():
        raise ValueError("an injected line's full native-grid label support leaves the band")
    components = [w[cut] for w in waves]
    bg = background[cut]
    clean = np.sum(np.stack(components), axis=0) if components else np.zeros_like(bg)
    spec = mixture_spectrum(components, bg, BAND_START_HZ)
    check_tile(spec, centers, BAND_START_HZ)
    active = np.stack([np.any(w.reshape(FRAMES, FS) != 0., axis=1)
                       for w in components]) if components else np.empty((0, FRAMES), dtype=bool)
    valid = np.zeros_like(active)
    attribution = np.zeros_like(active)
    bounds = np.empty((*active.shape, 2))
    if components:
        power = power_frames(clean + bg)
        clean_power = power_frames(clean) if check_clean or joint else None
        interval = (p["onset_s"]-p["fall_s"], p["onset_s"]+p["duration_s"]+p["rise_s"])
        if joint:
            labels, clean_valid = joint_frame_labels(components, tracks, power, clean_power, centers, interval, active)
        else:
            # Legacy additions were separated by construction.
            first_count = min(len(components), 2 if p["spacing_hz"] is not None else 1)
            groups = [slice(0, first_count), *(slice(i, i+1) for i in range(first_count, len(components)))]
            labels = []
            clean_valid = np.zeros_like(active)
            for group in groups:
                items, _, _ = frame_labels(components[group], tracks[group], power, centers, interval, None)
                labels.extend(items)
                if check_clean:
                    pure, _, _ = frame_labels(components[group], tracks[group], clean_power, centers, interval, items)
                    clean_valid[group] = [item["position_valid"] for item in pure]
        valid[:] = [item["position_valid"] for item in labels]
        attribution[:] = [item["attribution_valid"] for item in labels]
        bounds[:] = [item["position_interval_hz"] for item in labels]
    target, target_valid = dense_targets(tracks, active, valid, bounds, p["recording"] is not None)
    sample = dict(mixture=spec[None], centers_s=centers, f_hz=tracks, activity=active,
                  position_valid=valid, attribution_valid=attribution, position_interval_hz=bounds,
                  target=target, valid=target_valid, frequency_origin_hz=BAND_START_HZ,
                  physical_id=np.arange(len(waves)), native_background_unknown=p["recording"] is not None)
    if components:
        sample.update({key: np.stack([item[key] for item in labels])
                       for key in ("h", "q", "shape_valid", "band_start_hz", "mixture_peak_hz")})
        if check_clean:
            sample["clean_position_valid"] = clean_valid
    if native_aware:
        overlap = (native_overlap(tracks, native_support(background_spectrum(bg)))
                   if sample["native_background_unknown"] else np.zeros_like(active))
        apply_native_overlap(sample, overlap)
    return sample


def weak_band_powers(p, waves, frequency, background):
    """Measure the reference weak plateau with both legacy and same-band powers."""
    if not waves:
        raise ValueError("there is no target in a background-only view")
    _, indices = _plateau(p)
    time = (np.arange(len(background)) + .5) / FS
    frame_times = indices[:, 0] / FS + .5
    center = np.interp(frame_times, time, frequency[0])
    weak = waves[0][indices]
    bg = hann_noise_power_1hz(background[indices], center, FS)
    line = hann_noise_power_1hz(weak, center, FS)
    other = sum((hann_noise_power_1hz(w[indices], center, FS) for w in waves[1:]),
                start=np.zeros_like(bg))
    stats = dict(frames=len(indices), target_frame_power=float(np.mean(weak**2)),
                 target_1hz_power=float(np.mean(line)), background_1hz_power=float(np.mean(bg)),
                 other_1hz_power=float(np.mean(other)), reference_snr_db=_power_ratio_db(weak**2, bg),
                 same_band_snr_db=_power_ratio_db(line, bg), same_band_sinr_db=_power_ratio_db(line, bg+other))
    if len(waves) >= 2:
        near = np.interp(frame_times, time, frequency[1])
        near_power = hann_noise_power_1hz(waves[1][indices], near, FS)
        gap = abs(near-center)
        contrast = 10*np.log10(np.maximum(near_power, 1e-300)/np.maximum(line, 1e-300))
        stats.update(gap_hz=float(np.median(gap)), contrast_db=_power_ratio_db(near_power, line),
                     frame_gap_hz=gap.tolist(), frame_contrast_db=contrast.tolist())
    return stats
