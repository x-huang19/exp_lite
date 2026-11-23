"""Versioned development waveform families using the v4 noise and STFT primitives."""
from functools import lru_cache

import numpy as np
from scipy.signal import lfilter

from src.data.preprocess.spec_augment import generate_background_noise, hann_noise_power_1hz
from src.data.preprocess.trajectory_attribution import FS, FRAMES


VERSION = 2
ROOTS = (19111901, 19111902)
LAYERS = ("isolated", "extreme", "boundary", "near", "middle", "far")
GAPS = (None, (.5, .75), (.75, 1.5), (1.5, 3), (3, 6), (6, 12))
BANDS = ((53, 100), (100, 286), (286, 477))
RECORDINGS = ("boat1", "boat2", "ship1", "ship2", "ship3")
STREAMS = dict(layout=0, target_frequency=1, target_amplitude=2, modulation=3, neighbor_design=4,
               neighbor_frequency=5, neighbor_amplitude=6, phase=7, noise=8, timing=9, crop=10)
DEVELOPMENT = 101
LENGTH = FRAMES + 16


def stream(root, index, name, background_id=0):
    seed = np.random.SeedSequence([VERSION, DEVELOPMENT, root, index, STREAMS[name], background_id])
    return np.random.default_rng(seed)


@lru_cache(maxsize=4)
def layout(root):
    return tuple(stream(root, 0, "layout").permutation(48))


def parameters(root, index):
    slot = int(layout(root)[index])
    layer, replicate = divmod(slot, 8)
    band = (layer + replicate + int(root == ROOTS[1])) % len(BANDS)
    frequency = stream(root, index, "target_frequency")
    neighbor = stream(root, index, "neighbor_design")
    center = float(frequency.uniform(*BANDS[band]))
    side = -1 if replicate < 4 else 1
    spacing = float(neighbor.uniform(*GAPS[layer])) if layer else None
    # Keep fixed engineering anchors alongside the continuous main-group draws.
    if layer == 3 and replicate in (0, 4):
        spacing = 2. if replicate == 0 else 2.25
    timing = stream(root, index, "timing")
    onset = float(timing.uniform(48, 210))
    duration = float(timing.uniform(1, 10))
    move_onset = onset + float(timing.uniform(-2., 2.))
    target_amp = stream(root, index, "target_amplitude")
    neighbor_amp = stream(root, index, "neighbor_amplitude")
    crop = stream(root, index, "crop")
    profile = stream(root, index, "modulation")
    grade = ("steady", "moderate", "strong_pressure")[replicate % 3]
    recipe = ("white", "colored", "dalian", "white")[replicate % 4]
    background_rng = stream(root, index, "noise")
    recording = RECORDINGS[int(background_rng.integers(len(RECORDINGS)))] if recipe == "dalian" else None
    contrast_band = ((0, 3), (3, 9), (9, 15))[0 if replicate == 1 else 2 if replicate == 6 else 1]
    return dict(version=VERSION, split="development", root=root, index=index, slot=slot, layer=LAYERS[layer], band=band,
                center_hz=center, origin=int(np.clip(np.floor(center)-128, 30, 244)), spacing_hz=spacing,
                side=side if layer else None, direction=side, frequency_mode=("steady", "light", "drift")[replicate % 3],
                anchor_contrast_db=float(neighbor.uniform(*contrast_band)) * (-1 if replicate in (1, 5) else 1),
                weak_snr_1hz_db=float(target_amp.uniform(-7., 6.)),  # engineering coverage at the receiver
                onset_s=onset, duration_s=duration, fall_s=float(target_amp.uniform(1., 12.)),
                rise_s=float(target_amp.uniform(1., 10.)), depth_db=float(target_amp.uniform(6., 14.)),
                neighbor_onset_s=onset+float(neighbor_amp.uniform(-12, 12)),
                neighbor_duration_s=float(neighbor_amp.uniform(1., 12.)),
                neighbor_fall_s=float(neighbor_amp.uniform(1., 10.)), neighbor_rise_s=float(neighbor_amp.uniform(1., 10.)),
                neighbor_depth_db=float(neighbor_amp.uniform(0., 12.)),
                move_onset_s=move_onset, move_duration_s=float(timing.uniform(2., 10.)),
                move_delta_hz=side * float(timing.uniform(.30, 1.0)) * (min(1.8, .40*spacing) if spacing else 1.8),
                swap_onset_s=onset+float(timing.uniform(-3., 3.)), swap_db=float(neighbor.uniform(6., 16.)),
                am_grade=grade, am_log_depth=float(profile.uniform(.10, .30) if grade == "steady" else
                    profile.uniform(.55, 1.3) if grade == "moderate" else profile.uniform(1.6, 2.4)),
                am_rate_hz=float(profile.uniform(.65, 2.4)),
                am_offset_s=float(profile.uniform(-3., 3.)), recipe=recipe, recording=recording,
                crop_sample=int(crop.integers(FS, 15*FS)), off_example=replicate == 0)


def _smoothstep(value):
    x = np.clip(value, 0, 1)
    return x*x*(3-2*x)


def event_weight(time, onset, duration, fall, rise):
    return _smoothstep((time-onset+fall)/fall) * _smoothstep((onset+duration+rise-time)/rise)


def _frequency(time, rng, mode, bound):
    if mode == "steady":
        return np.zeros_like(time)
    knots = np.arange(0, LENGTH+1., .25)
    decay = np.exp(-.25/rng.uniform(1., 4.))
    residual = lfilter([np.sqrt(1-decay**2)], [1., -decay], rng.standard_normal(len(knots)))
    jitter = rng.uniform(.04, .36 if mode == "drift" else .18)
    smooth = rng.uniform(.15, .75) * np.sin(2*np.pi*knots/rng.uniform(45, 160)+rng.uniform(0, 2*np.pi)) if mode == "drift" else 0
    return np.interp(time, knots, bound*np.tanh((smooth+jitter*residual)/bound))


def _amplitude(time, rng, event, depth):
    rate = rng.uniform(40, 180)
    varying = rng.uniform(.05, .18) * np.sin(2*np.pi*time/rate+rng.uniform(0, 2*np.pi))
    return .3 * np.exp(varying) * 10**(-depth*event/20)


def _wave(amplitude, frequency, phase):
    radians = phase + 2*np.pi*np.cumsum(np.r_[0., frequency[:-1]] / FS)
    return amplitude * np.cos(radians)


def _energy_matched_shape(wave, gain, start):
    """Use smooth endpoint-zero boosts to match each native Hann frame's energy."""
    shaped = wave * gain
    stop = start + FRAMES*FS
    base = wave[start:stop].reshape(FRAMES, FS)
    tapered = shaped[start:stop].reshape(FRAMES, FS)
    u = np.arange(FS) / (FS-1)
    bump = np.sin(np.pi*u)**2
    power = (tapered*np.hanning(FS))**2
    a = np.sum(power*bump**2, axis=1)
    b = np.sum(power*bump, axis=1)
    c = np.sum(power-(base*np.hanning(FS))**2, axis=1)
    solution = -c/(b + np.sqrt(np.maximum(0, b*b-a*c)))
    correction = 1 + solution[:, None]*bump
    if correction.min() <= 0 or not np.allclose(np.sum(power*correction**2, axis=1),
                                                np.sum((base*np.hanning(FS))**2, axis=1), rtol=1e-10, atol=1e-12):
        raise ValueError("AM compensation did not preserve native Hann-weighted energy")
    shaped[start:stop] *= correction.ravel()
    return shaped


def waveform_family_v2(p, external_wave=None):
    root, index = p["root"], p["index"]
    time = (np.arange(LENGTH*FS) + .5)/FS
    gap = p["spacing_hz"]
    bound = min(.9, .17*gap) if gap else .9
    target_rng = stream(root, index, "target_frequency")
    target_f = p["center_hz"] + _frequency(time, target_rng, p["frequency_mode"], bound)
    target_event = event_weight(time, p["onset_s"], p["duration_s"], p["fall_s"], p["rise_s"])
    target_amp = _amplitude(time, stream(root, index, "target_amplitude"), target_event, p["depth_db"])
    phase = stream(root, index, "phase").uniform(0, 2*np.pi, 2)
    target = _wave(target_amp, target_f, phase[0])
    if gap is not None:
        # The baseline jitter has zero median on the declared clear anchor interval.
        anchor = (time >= 15) & (time < 45)
        neighbor_f = _frequency(time, stream(root, index, "neighbor_frequency"), p["frequency_mode"], bound)
        signed_gap = p["side"] * gap
        neighbor_f += p["center_hz"] + signed_gap - np.median(neighbor_f[anchor] - (target_f[anchor]-p["center_hz"]))
        neighbor_event = event_weight(time, p["neighbor_onset_s"], p["neighbor_duration_s"],
                                      p["neighbor_fall_s"], p["neighbor_rise_s"])
        neighbor_amp = _amplitude(time, stream(root, index, "neighbor_amplitude"), neighbor_event, p["neighbor_depth_db"])
        neighbor = _wave(neighbor_amp, neighbor_f, phase[1])
        power_ratio = np.mean(target[anchor]**2) / np.mean(neighbor[anchor]**2)
        neighbor *= np.sqrt(power_ratio * 10**(p["anchor_contrast_db"]/10))
        assert np.all(p["side"]*(neighbor_f-target_f) > 0)
    else:
        neighbor = neighbor_f = None
    rec = p["recording"]
    noise_seed = RECORDINGS.index(rec)+1 if rec else 0
    noise_rng = stream(root, index, "noise", noise_seed)
    if rec:
        assert external_wave is not None and len(external_wave) >= len(time)
        offset = int(noise_rng.integers(len(external_wave)-len(time)+1))
        noise = external_wave[offset:offset+len(time)].astype(np.float64)
    else:
        offset = None
        noise = generate_background_noise(len(time), rng=noise_rng)
        if p["recipe"] == "colored":
            noise = lfilter([1.], [1., -.85], noise)
    native = p["crop_sample"] + np.arange(FRAMES)*FS
    centers = (native + FS/2)/FS
    plateau = native[(centers >= p["onset_s"]) & (centers < p["onset_s"]+p["duration_s"])]
    assert len(plateau)
    indices = plateau[:, None] + np.arange(FS)
    spectral_noise = hann_noise_power_1hz(noise[indices], np.interp((plateau+FS/2)/FS, time, target_f), FS)
    gain = float(np.sqrt(np.mean(target[indices]**2) / (spectral_noise.mean()*10**(p["weak_snr_1hz_db"]/10))))
    noise *= gain
    base_waves = [target] if neighbor is None else [target, neighbor]
    base_f = [target_f] if neighbor_f is None else [target_f, neighbor_f]
    yield "reference", base_waves, base_f, noise, offset, gain
    moving = event_weight(time, p["move_onset_s"], p["move_duration_s"], p["fall_s"], p["rise_s"])
    shifted_f = target_f + p["move_delta_hz"]*moving
    shifted = [shifted_f, *base_f[1:]]
    if gap and not np.all(p["side"]*(neighbor_f-shifted_f) > 0):
        if p["version"] != 3:
            raise AssertionError("the requested move crosses the neighbor")
        yield "move", None, shifted, noise, offset, gain
    else:
        yield "move", [_wave(target_amp, shifted_f, phase[0]), *base_waves[1:]], shifted, noise, offset, gain
    modulation = stream(root, index, "modulation")
    am_event = event_weight(time, p["onset_s"]+p["am_offset_s"], p["duration_s"]+2, 2., 2.)
    gain_curve = np.exp(p["am_log_depth"]*am_event*np.sin(2*np.pi*p["am_rate_hz"]*time+modulation.uniform(0, 2*np.pi)))
    try:
        shaped = _energy_matched_shape(target, gain_curve, p["crop_sample"])
    except ValueError:
        yield "shape", None, base_f, noise, offset, gain
    else:
        yield "shape", [shaped, *base_waves[1:]], base_f, noise, offset, gain
    if gap:
        weight = event_weight(time, p["swap_onset_s"], p["duration_s"]+2, p["neighbor_fall_s"], p["neighbor_rise_s"])
        yield "swap", [target, neighbor*10**(p["swap_db"]*weight/20)], base_f, noise, offset, gain
    if p["off_example"]:
        yield "off", [target*(1-target_event), *base_waves[1:]], base_f, noise, offset, gain
