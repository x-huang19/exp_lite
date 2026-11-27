"""Build the two-block development corpus and audit the v2 label contract."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

from scripts.audit_measured_tonal_attribution import GRID, STEP, db, event_summary, measure_peak, power_frames, quantiles
from scripts.audit_dalian_neighbor_spacing import peak_pairs, persistent_events
from src.data.preprocess.attribution_grid import fixed_tiles
from src.data.preprocess.spec_augment import hann_noise_power_1hz
from src.data.preprocess.trajectory_attribution import FS, FRAMES, component_reference, mixture_spectrum
from src.data.preprocess.trajectory_attribution_v2 import LAYERS, RECORDINGS, ROOTS, STREAMS, parameters, waveform_family_v2


WAVES = {}
OUTPUT = None


def signature(*values):
    digest = sha256()
    for value in values:
        a = np.ascontiguousarray(value)
        digest.update(str((a.shape, a.dtype)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def initializer(data, output):
    global WAVES, OUTPUT
    torch.set_num_threads(1)
    OUTPUT = output
    for recording in RECORDINGS:
        rate, wave = wavfile.read(data / (recording+".wav"), mmap=True)
        assert rate == 31250 and wave.ndim == 1
        WAVES[recording] = resample_poly(wave.astype(np.float32), 8, 125)


def frame_labels(waves, frequency, power, centers, interval, reference):
    at = []
    visible_peaks = []
    observed = []
    for f in frequency:
        center = float(np.median(f))
        measure = measure_peak(power, center, radius=3 if len(waves) == 1 else
                               max(.16, min(.75, .45*abs(float(np.median(frequency[1]-frequency[0]))))))
        visible_peaks.append(measure["peak_hz"])
        observed.append(measure)
    valid_observed = [np.isfinite(peak) & (abs(peak-f) <= .75) for peak, f in zip(visible_peaks, frequency)]
    both = np.array(valid_observed).all(axis=0)
    if len(waves) == 2:
        for t in np.flatnonzero(both):
            lo, hi = sorted(int(round(p[t]/STEP)) for p in visible_peaks)
            both[t] = hi-lo >= 2 and min(power[t, lo], power[t, hi]) >= 10**(.3)*power[t, lo+1:hi].min()
    # A separable local peak has limited value for ID unless both flanks also support it.
    stable = int(both[centers < interval[0]].sum()) >= 2 and int(both[centers >= interval[1]].sum()) >= 2
    for i, samples in enumerate(waves):
        f = frequency[i]
        item = reference[i] if reference is not None and reference[i] is not None else component_reference(samples, f)
        active = np.any(samples.reshape(FRAMES, FS) != 0, axis=1)
        valid_shape = item["shape_valid"] & active
        localizable = active & both & valid_observed[i]
        unknown = active & ~localizable
        bounds = np.where(active[:, None], f[:, None] + np.array([-.5, .5]), np.nan)
        # In a merged two-line band the interval contains both source centers.
        if len(waves) == 2:
            union = np.column_stack((frequency.min(0)-.5, frequency.max(0)+.5))
            bounds[unknown] = union[unknown]
        at.append(dict(item, activity=active, center_known=active, position_valid=localizable,
                       attribution_valid=localizable & stable, width_valid=np.isfinite(item["width_hz"]) & valid_shape,
                       shape_valid=valid_shape, hard_position_unknown=unknown, position_interval_hz=bounds,
                       mixture_peak_hz=visible_peaks[i], mixture_width_hz=observed[i]["width_hz"]))
    return at, both, observed


def joint_peaks(power, components, tracks, active):
    """Find distinct Hann lobes with one dominant injected source per peak."""
    first, stop = round(30 / STEP), round(285 / STEP) + 1
    bins = np.arange(first, stop)
    t, j = np.nonzero((power[:, bins] > power[:, bins - 1])
                      & (power[:, bins] >= power[:, bins + 1]))
    hz = bins[j] * STEP
    close = (active[:, t] & (abs(tracks[:, t] - hz) <= 2)).any(axis=0)
    t, j = t[close], j[close]
    k = j + first
    floor = np.median(power[t[:, None], k[:, None] + np.r_[-128:-63, 64:129]], axis=1)
    bright = power[t, k] >= 10 * np.maximum(floor, np.finfo(float).tiny)
    t, j, k, floor = t[bright], j[bright], k[bright], floor[bright]
    contributions = components[:, t, j]
    owners = contributions.argmax(axis=0)
    owned_power = contributions[owners, np.arange(len(t))]
    dominates = (owned_power > contributions.sum(axis=0) / 2) & (owned_power >= floor)
    peaks = np.full_like(tracks, np.nan)
    bounds = tracks[..., None] + np.array([-.75, .75])
    span = round(4 / STEP)
    for row, column, noise, owner, dominant in zip(t, k, floor, owners, dominates):
        half = (power[row, column] + noise) / 2
        lo = np.flatnonzero(power[row, column-span:column] < half)
        hi = np.flatnonzero(power[row, column+1:column+span+1] < half)
        if not len(lo) or not len(hi):
            continue
        left, right = column - span + lo[-1], column + 1 + hi[0]
        # Preserve the connected lobe as unknown for any unresolved source
        # whose matching interval touches it.
        low, high = (left + 1) * STEP, (right - 1) * STEP
        touch = active[:, row] & (tracks[:, row] + .75 >= low) & (tracks[:, row] - .75 <= high)
        bounds[touch, row, 0] = np.minimum(bounds[touch, row, 0], low)
        bounds[touch, row, 1] = np.maximum(bounds[touch, row, 1], high)
        if not dominant or not active[owner, row]:
            continue
        f = tracks[owner, row]
        hz = column * STEP
        if abs(hz - f) > .75:
            continue
        interior = power[row, left+1:right]
        if np.count_nonzero((interior > power[row, left:right-1])
                            & (interior >= power[row, left+2:right+1])) != 1:
            continue
        prior = peaks[owner, row]
        if not np.isfinite(prior) or abs(hz - f) < abs(prior - f):
            peaks[owner, row] = hz
    return peaks, bounds


def joint_frame_labels(waves, tracks, power, clean_power, centers, interval, active):
    """Require a resolvable clean lobe and its witness in the noisy mixture."""
    bins = slice(round(30 / STEP), round(285 / STEP) + 1)
    components = np.stack([power_frames(w)[:, bins].astype(np.float32) for w in waves])
    observed, bounds = joint_peaks(power, components, tracks, active)
    clean, _ = joint_peaks(clean_power, components, tracks, active)
    valid = np.isfinite(observed) & np.isfinite(clean)
    stable = ((valid[:, centers < interval[0]].sum(axis=1) >= 2)
              & (valid[:, centers >= interval[1]].sum(axis=1) >= 2))
    labels = []
    for i, wave in enumerate(waves):
        item = component_reference(wave, tracks[i])
        labels.append(dict(item, position_valid=valid[i], attribution_valid=valid[i] & stable[i],
                           position_interval_hz=np.where(active[i, :, None], bounds[i], np.nan),
                           mixture_peak_hz=np.where(valid[i], observed[i], np.nan)))
    return labels, np.isfinite(clean)


def potential_peak(power, frequency, direction):
    target = np.rint(frequency[0]/STEP).astype(int)
    radius = 3 if len(frequency) == 1 else min(8, int(np.ceil(np.max(abs(frequency[0]-frequency[1]))+1)))
    offsets = np.arange(-radius*16, radius*16+1)
    cols = target[:, None] + offsets
    peaks = cols[np.arange(len(power)), np.argmax(np.take_along_axis(power, cols, axis=1), axis=1)]
    return (peaks * STEP - frequency[0]) * direction


def observed_source_events(wave, frequency):
    """Apply the frozen Dalian observation rule, then mark which pairs overlap the injected lanes."""
    four = peak_pairs(wave, 4)
    one = peak_pairs(wave, 1)
    events = []
    for event in persistent_events(four):
        contrast = np.median([abs(d) for _, _, _, d in event])
        if contrast < 3:
            continue
        overlaps = 0
        short_hits = 0
        for t, a, b, _ in event:
            fa, fb = np.sort(frequency[:, 4*t+2])
            overlaps += max(abs(a-fa), abs(b-fb)) <= .75
            short_hits += sum(any(max(abs(a-c), abs(b-d)) <= .75 for c,d,_ in pairs)
                              for pairs in one[4*t:4*t+4])
        if overlaps*2 >= len(event):
            events.append(dict(duration_s=4*len(event), contrast_db=float(contrast),
                               gap_hz=float(np.median([b-a for _,a,b,_ in event])),
                               short_support_frames=int(short_hits)))
    return events


def evaluate_view(p, waves, freq, noise, shift, cached, *, diagnostics=True):
    start = p["crop_sample"]+shift
    cut = slice(start, start+FRAMES*FS)
    frames = (start + np.arange(FRAMES)*FS + FS/2)/FS
    time = (np.arange(len(noise))+.5)/FS
    frequency = np.stack([np.interp(frames, time, f) for f in freq])
    components = [wave[cut] for wave in waves]
    mixed = np.sum(components, axis=0) + noise[cut]
    if p.get("fixed_input_tiles"):
        tiles = list(fixed_tiles(np.sum(waves, axis=0) + noise, start))
        spec = np.stack([magnitude for _, magnitude, _, _ in tiles])
        origins = np.array([origin for origin, _, _, _ in tiles])
    else:
        spec = mixture_spectrum(components, noise[cut], p["origin"])
        origins = p["origin"]
    power = power_frames(mixed)
    interval = (p["onset_s"]-p["fall_s"], p["onset_s"]+p["duration_s"]+p["rise_s"])
    labels, double, observed = frame_labels(components, frequency, power, frames, interval, cached)
    arrays = dict(mixture=spec, centers_s=frames, physical_id=np.arange(len(waves)),
                  frequency_origin_hz=origins, native_background_unknown=p["recording"] is not None)
    for key in labels[0]:
        arrays[key] = np.stack([label[key] for label in labels])
    assert np.all(np.isfinite(arrays["mixture"]))
    assert np.allclose(arrays["q"][arrays["shape_valid"]].sum(-1), 1, atol=1e-6)
    assert not (arrays["width_valid"] & ~arrays["shape_valid"]).any()
    assert not (arrays["position_valid"] & ~arrays["activity"]).any()
    if not diagnostics:
        return arrays, None, labels, None, None
    plateau = (frames >= p["onset_s"]) & (frames < p["onset_s"]+p["duration_s"])
    anchor = (frames >= 15) & (frames < 45)
    signal = components[0].reshape(FRAMES, FS)
    bg = noise[cut].reshape(FRAMES, FS)
    npow = hann_noise_power_1hz(bg[plateau], frequency[0, plateau], FS).mean()
    reference = labels[0]
    visible = observed[0]["visible"]
    widths = observed[0]["width_hz"]
    stats = dict(snr_1hz_db=float(db(np.mean(signal[plateau]**2)/npow)),
                 amplitude_bands_visible_frames=int(visible.sum()), measured_width_hz=quantiles(widths),
                 intrinsic_width_hz=quantiles(reference["width_hz"][plateau]),
                 q_h_l1=quantiles(abs(reference["q"][plateau]-reference["h"][plateau]).sum(axis=1)),
                 position_valid_frames=int(reference["position_valid"].sum()),
                 shape_valid_frames=int(reference["shape_valid"].sum()), width_valid_frames=int(reference["width_valid"].sum()),
                 unknown_active_frames=int(reference["hard_position_unknown"].sum()),
                 localizable_invalid_width_frames=int((reference["position_valid"] & ~reference["width_valid"]).sum()),
                 inactive_frames=int((~reference["activity"]).sum()),
                 plausible_peak_offset_hz=quantiles(abs(reference["mixture_peak_hz"]-frequency[0])),
                 frequency_step_hz=quantiles(abs(np.diff(frequency[0]))),
                 observed_target_low_band_db=quantiles(observed[0]["band_db"][plateau]),
                 target_power_db=quantiles(db((signal**2).mean(axis=1)[plateau])),
                 target_f_hz=quantiles(frequency[0]), plateau_frames=int(plateau.sum()))
    if len(components) == 2:
        a, b = np.sort(np.median(frequency[:, anchor], axis=1))
        event = dict(start_s=int(np.flatnonzero(anchor)[0]), end_s=int(np.flatnonzero(anchor)[-1])+1,
                     low_hz=a, high_hz=b, gap_hz=b-a,
                     contrast_db=abs(p["anchor_contrast_db"]), one_s_double_frames=0)
        measured = event_summary(power, event)
        stats.update(realized_anchor_gap_hz=float(np.median(abs(frequency[1, anchor]-frequency[0, anchor]))),
                     signed_gap_hz=quantiles(frequency[1]-frequency[0]),
                     min_plateau_gap_hz=float(np.min(abs(frequency[1, plateau]-frequency[0, plateau]))),
                     anchor_double_frames=measured["double_dense_frames"], anchor_total_frames=measured["frames"],
                     plateau_double_frames=int(double[plateau].sum()), full_double_frames=int(double.sum()),
                     anchor_mixture_signed_peak_db=measured["signed_double_contrast_db"],
                     isolated_anchor_power_contrast_db=float(db(np.mean(components[1].reshape(FRAMES,FS)[anchor]**2) /
                                                                 np.mean(signal[anchor]**2))))
    return arrays, stats, labels, potential_peak(power, frequency, p["direction"]), plateau


def one_scene(p, emit=True):
    rec = p["recording"]
    family = waveform_family_v2(p, WAVES[rec] if rec else None)
    output = {}
    ref_views = {}
    saved = {}
    ref_peak = None
    base_waves = base_f = bg_hash = None
    for name, waves, freq, noise, background_sample, background_gain in family:
        if waves is None:
            reason = ("requested_move_crosses_neighbor" if name == "move"
                      else "native_Hann_energy_compensation_unavailable")
            output[name] = dict(accepted=False, reason=reason)
            continue
        if name == "reference":
            base_waves, base_f, bg_hash = waves, freq, signature(noise)
        assert signature(noise) == bg_hash
        if name == "swap":
            assert waves[0] is base_waves[0] and freq[0] is base_f[0] and freq[1] is base_f[1]
        if name in ("move", "shape", "off"):
            assert all(a is b for a,b in zip(waves[1:], base_waves[1:]))
        if name in ("shape", "off"):
            assert all(a is b for a,b in zip(freq, base_f))
        if name == "move":
            moved = (freq[0]-base_f[0])*p["direction"]
            assert moved.min() >= -1e-12 and np.isclose(moved.max(), abs(p["move_delta_hz"]))
        if len(freq) == 2:
            assert (p["side"]*(freq[1]-freq[0]) > 0).all()
        views = {}
        for shift in (0, FS//2):
            ref = ref_views.get(shift)
            keep = None if ref is None else [label if wave is original else None
                                             for label,wave,original in zip(ref, waves, base_waves)]
            arrays, stats, labels, peaks, plateau = evaluate_view(p, waves, freq, noise, shift, keep)
            if name == "reference":
                ref_views[shift] = labels
            if name == "shape" and shift == 0:
                assert np.allclose(labels[0]["energy"], ref[0]["energy"], rtol=1e-10, atol=1e-12)
            if name == "swap":
                assert np.array_equal(labels[0]["q"], ref[0]["q"]) and np.array_equal(labels[0]["f_hz"], ref[0]["f_hz"])
            if shift == 0:
                if name == "reference":
                    ref_peak = peaks
                    assert abs(stats["snr_1hz_db"]-p["weak_snr_1hz_db"]) <= 1e-6
                    if len(waves) == 2:
                        start = p["crop_sample"]
                        cut = slice(start, start+FRAMES*FS)
                        stats["events_4s_same_reader"] = observed_source_events(
                            sum(wave[cut] for wave in waves)+noise[cut], arrays["f_hz"])
                else:
                    stats["observed_directional_peak_shift_hz"] = quantiles((peaks-ref_peak)[plateau])
                    if name == "swap":
                        stats["false_shift_toward_neighbor_frames"] = int(((peaks-ref_peak)[plateau] >= .5).sum())
            views[str(shift)] = stats
            saved.update({f"{name}_{shift}_{key}": value for key,value in arrays.items()})
        output[name] = dict(accepted=True, views=views, source_hashes=[signature(w, f) for w,f in zip(waves,freq)])
    certificate = signature(*saved.values())
    basename = f'{p["root"]}_{p["index"]:02d}.npz'
    if emit:
        with (OUTPUT/basename).open("xb") as stream:
            np.savez_compressed(stream, **saved)
    return dict(parameters=p, conditions=output, background_sample=background_sample, background_scale=background_gain,
                background_sha256=bg_hash, arrays_sha256=certificate, file=basename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir()
    items = [parameters(root, i) for root in ROOTS for i in range(48)]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initializer, initargs=(args.data,args.output)) as pool:
        first = pool.submit(one_scene, items[0]).result()
        records.append(first)
        print("first mother passed original/half-shift label gates", flush=True)
        for result in pool.map(one_scene, items[1:]):
            records.append(result)
            if len(records) % 12 == 0:
                print(f"generated {len(records)}/96 mothers", flush=True)
    indices = [95, 48, 0]
    with ProcessPoolExecutor(max_workers=2, initializer=initializer, initargs=(args.data,args.output)) as pool:
        replay = [f.result() for f in (pool.submit(one_scene, items[i], False) for i in indices)]
    assert all(new["arrays_sha256"]==records[i]["arrays_sha256"] and new["conditions"]==records[i]["conditions"]
               for new,i in zip(replay, indices))
    assert len({r["arrays_sha256"] for r in records}) == 96
    for r in records:
        r["file_sha256"] = sha256((args.output/r["file"]).read_bytes()).hexdigest()
    with (args.output/"manifest.json").open("x") as stream:
        json.dump(dict(roots=ROOTS, streams=STREAMS, mothers=records, numpy=np.__version__,
                       bitwise_replay_rows=indices, scope="development"),stream,indent=2,allow_nan=False)


if __name__ == "__main__":
    main()
