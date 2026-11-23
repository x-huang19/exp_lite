"""Controlled v4 waveform families for the development-only attribution experiment."""
import numpy as np
from scipy.signal import find_peaks

from src.data.preprocess.spec_augment import extract_spectrogram, generate_spec_v4_mainline


FS = 2000
FRAMES = 256
RAMP = 16
HALF_BAND = 8


def _reshape_envelope(wave, weight, sigma, peak_time):
    """Change AM inside a window, preserving its edge gains and Hann-weighted energy."""
    frames = wave.reshape(-1, FS)
    u = (np.arange(FS) + 0.5) / FS
    # Keep the endpoints smooth without suppressing most of the AM in the Hann main lobe.
    taper = weight[:, None] * (1 - np.cos(np.pi * u) ** 12)
    base = 1 - taper
    bump = taper * np.exp(-0.5 * ((u - peak_time) / sigma) ** 2)
    power = (frames * np.hanning(FS)) ** 2
    # Solve sum(power * (base + gain*bump)^2) == sum(power).
    a = (power * bump ** 2).sum(1)
    b = (power * base * bump).sum(1)
    c = (power * (1 - base ** 2)).sum(1)
    gain = np.divide(c, b + np.sqrt(b * b + a * c), out=np.zeros_like(c), where=a > 0)
    return (frames * (base + gain[:, None] * bump)).ravel()


def waveform_family(seed, center_hz, snr_db, sigma=0.14, background=None):
    """Yield intervention, component waves, background, frame frequencies and plateau.

    Same seed/center/SNR/sigma and external 2000 Hz samples replay one mother.
    Component 0 is the target; component 1, when present, is the neighbor.
    """
    if not np.isfinite(center_hz) or not 40 <= center_hz <= 489:
        raise ValueError("center needs a margin inside the 30–499 Hz development band")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("AM pulse scale must be positive and finite")
    origin = int(np.clip(np.floor(center_hz) - 128, 30, 244))
    target_f = np.full(FRAMES, center_hz)
    output = {}
    _, _, meta = generate_spec_v4_mainline(
        variant="C",
        seed=seed,
        split="development",
        n_frames=FRAMES,
        controlled_tracks=[target_f],
        external_background=background,
        frequency_origin_hz=origin,
        weak_line_snr_1hz_db=snr_db,
        continuous_profile=dict(event_bounds=(80, 176), ramp_frames=RAMP, local_snr=True),
        fade_frames=(32,),
        fade_db=(12.0,),
        neighbor_spacing_hz=(2.0,),
        neighbor_delta_db=8.0,
        motion_evidence=dict(neighbor_side="balanced"),
        background_boost_db=0.0,
        component_output=output,
    )
    target, neighbor = output["waves"]
    noise = output["background"]
    neighbor_f = np.asarray(meta["line_tracks"][1]["f_emit_hz"], dtype=float)
    start, end = meta["fade_start_frame"], meta["fade_end_frame"]
    t = np.arange(FRAMES) + 0.5

    def event_weight(time):
        progress = np.clip(np.minimum(time - start + RAMP, end + RAMP - time) / RAMP, 0, 1)
        return progress ** 2 * (3 - 2 * progress)

    weight = event_weight(t)
    samples = (np.arange(FRAMES * FS) + 0.5) / FS
    sample_weight = event_weight(samples)
    delta = -np.sign(neighbor_f[0] - center_hz) * 2.0
    # Integrate the actual sample-rate frequency, using v4's phase convention.
    freq = center_hz + delta * sample_weight
    phase = output["initial_phases"][0] + 2 * np.pi * np.cumsum(np.r_[0.0, freq[:-1]] / FS)
    moved = output["envelopes"][0] * np.cos(phase)
    peak_time = np.random.default_rng(seed + 2011).uniform(0.4, 0.6)
    shaped = _reshape_envelope(target, weight, sigma, peak_time)
    quiet = neighbor * 0.1
    for name, waves, frequencies in (
        ("isolated", [target], [target_f]),
        ("reference", [target, quiet], [target_f, neighbor_f]),
        ("move", [moved, quiet], [target_f + delta * weight, neighbor_f]),
        ("shape", [shaped, quiet], [target_f, neighbor_f]),
        ("swap", [target, neighbor * (0.1 + 0.9 * sample_weight)], [target_f, neighbor_f]),
    ):
        yield name, waves, noise, np.stack(frequencies), (start, end), origin


def _width(power, step):
    """Width of a single connected half-power lobe with two observable crossings."""
    peak = int(np.argmax(power))
    half = power[peak] / 2
    left = np.flatnonzero(power[:peak] < half)
    right = np.flatnonzero(power[peak + 1 :] < half)
    if not len(left) or not len(right):
        return np.nan
    lo, hi = left[-1], peak + 1 + right[0]
    if len(find_peaks(power[lo : hi + 1])[0]) != 1:
        return np.nan
    a = lo + (half - power[lo]) / (power[lo + 1] - power[lo])
    b = hi - (half - power[hi]) / (power[hi - 1] - power[hi])
    return (b - a) * step


def component_reference(wave, frequency):
    """Native-grid Q and stationary H on identical absolute bins; W uses a denser grid."""
    frames = wave.reshape(-1, FS)
    window = np.hanning(FS)
    bins = np.rint(frequency).astype(int)[:, None] + np.arange(-HALF_BAND, HALF_BAND + 1)
    power = abs(np.fft.rfft(frames * window)) ** 2
    q = np.take_along_axis(power, bins, axis=1)
    sample_time = (np.arange(FS) - (FS - 1) / 2) / FS
    steady = np.cos(2 * np.pi * frequency[:, None] * sample_time)
    h = np.take_along_axis(abs(np.fft.rfft(steady * window)) ** 2, bins, axis=1)
    energy = ((frames * window) ** 2).sum(1)
    valid = (q.sum(1) > 0) & (energy > 0)
    q = np.divide(q, q.sum(1)[:, None], out=np.zeros_like(q), where=valid[:, None])
    widths = []
    for start in range(0, len(frames), 16):
        block = slice(start, start + 16)
        dense = abs(np.fft.rfft(frames[block] * window, n=FS * 16)) ** 2
        indices = bins[block, :1] * 16 + np.arange(2 * HALF_BAND * 16 + 1)
        widths.extend(_width(row, 1 / 16) for row in np.take_along_axis(dense, indices, axis=1))
    return dict(
        f_hz=frequency,
        band_start_hz=bins[:, 0],
        q=q.astype("float32"),
        h=(h / h.sum(1)[:, None]).astype("float32"),
        energy=energy,
        shape_valid=valid,
        width_hz=np.asarray(widths),
    )


def mixture_spectrum(waves, background, origin):
    mixture = (np.sum(waves, axis=0) + background).astype(np.float32)
    return extract_spectrogram(mixture, FS, n_freq=origin + 256)[:, origin : origin + 256]
