"""Read visible tonal structure in the frozen Dalian development recordings."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, resample_poly

from scripts.audit_dalian_neighbor_spacing import FILES


FS = 2000
STEP = 1 / 16
GRID = np.arange(510 * 16 + 1) * STEP
HISTORICAL = {"ship1": (61, 135), "ship2": (105, 158)}
LAYERS = ("extreme", "boundary", "near", "middle", "far")


def db(power):
    return 10 * np.log10(np.maximum(power, np.finfo(float).tiny))


def quantiles(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    return np.quantile(x, [.1, .5, .9]).tolist() if len(x) else None


def power_frames(wave, offset=0):
    frames = wave[offset:][: (len(wave)-offset)//FS*FS].reshape(-1, FS)
    out = []
    for start in range(0, len(frames), 64):
        block = frames[start:start+64]
        tapered = (block - block.mean(axis=1, keepdims=True)) * np.hanning(FS)
        out.append(abs(np.fft.rfft(tapered, n=16*FS)[:, :len(GRID)])**2)
    return np.concatenate(out)


def runs(flags):
    return np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2)


def side_floor(power, center):
    distance = abs(GRID - center)
    return np.maximum(np.median(power[:, (distance >= 4) & (distance <= 8)], axis=1), np.finfo(float).tiny)


def measure_peak(power, center, radius=3.):
    columns = np.flatnonzero(abs(GRID-center) <= radius)
    assert len(columns) >= 3
    floor = side_floor(power, center)
    peaks = columns[np.argmax(power[:, columns], axis=1)]
    peak_power = power[np.arange(len(power)), peaks]
    contrast = db(peak_power / floor)
    bright = contrast >= 10
    at_edge = (peaks == columns[0]) | (peaks == columns[-1])
    widths = np.full(len(power), np.nan)
    missing = {"low_peak_to_floor": int((~bright).sum()), "search_edge": int((bright & at_edge).sum()),
               "half_power_crossing_missing": 0, "multiple_maxima_above_half_power": 0}
    for t in np.flatnonzero(bright & ~at_edge):
        peak, span = peaks[t], 4 * 16
        y = power[t, peak-span:peak+span+1]
        half = (peak_power[t] + floor[t]) / 2
        left = np.flatnonzero(y[:span] < half)
        right = np.flatnonzero(y[span+1:] < half)
        if not len(left) or not len(right):
            missing["half_power_crossing_missing"] += 1
            continue
        lo, hi = left[-1], span + 1 + right[0]
        if len(find_peaks(y[lo:hi+1])[0]) != 1:
            missing["multiple_maxima_above_half_power"] += 1
            continue
        widths[t] = STEP * (hi-lo - (half-y[lo])/(y[lo+1]-y[lo]) - (half-y[hi])/(y[hi-1]-y[hi]))
    visible = np.isfinite(widths)
    local = abs(GRID-center) <= 1.5
    return dict(peak_hz=np.where(visible, GRID[peaks], np.nan), width_hz=widths, contrast_db=contrast,
                visible=visible, band_db=db(power[:, local].mean(axis=1) / floor), missing=missing)


def peak_changes(hz):
    valid = np.isfinite(hz)
    paired = valid[1:] & valid[:-1]
    if not valid.any():
        return dict(adjacent_pairs=0, raw_delta_hz=None, detrended_delta_hz=None,
                    offset_run_s=None, correlation_e_folding_s=None)
    time = np.arange(len(hz))
    trend = median_filter(np.interp(time, time[valid], hz[valid]), size=21, mode="nearest")
    residual = hz - trend
    offset_runs = runs(valid & (abs(residual) >= .125))
    ac = None
    for lag in range(1, min(31, len(hz))):
        contiguous = np.convolve(valid.astype(int), np.ones(lag+1, dtype=int), mode="valid") == lag+1
        a, b = residual[:-lag][contiguous], residual[lag:][contiguous]
        if len(a) >= 25 and np.std(a) > 0 and np.std(b) > 0 and np.corrcoef(a, b)[0, 1] <= np.exp(-1):
            ac = lag
            break
    return dict(adjacent_pairs=int(paired.sum()), raw_delta_hz=quantiles(abs(np.diff(hz)[paired])),
                detrended_delta_hz=quantiles(abs(np.diff(residual)[paired])), trend_span_hz=float(np.ptp(trend[valid])),
                offset_run_s=quantiles(np.diff(offset_runs).ravel()), correlation_e_folding_s=ac)


def valleys(level, visible):
    """Anchor-relative low band energy, with usable anchors on both sides."""
    if len(level) < 12:
        return []
    flank = max(3, len(level) // 4)
    first, last = visible[:flank], visible[-flank:]
    if first.sum() < 2 or last.sum() < 2:
        return []
    baseline = min(np.median(level[:flank][first]), np.median(level[-flank:][last]))
    deviation = median_filter(level, size=3, mode="nearest") - baseline
    result = []
    for lo, hi in runs(deviation <= -6):
        before = np.flatnonzero(visible[:lo] & (deviation[:lo] >= -3))
        after = np.flatnonzero(visible[hi:] & (deviation[hi:] >= -3))
        if len(before) and len(after):
            result.append(dict(start=int(lo), end=int(hi), duration_s=int(hi-lo), descent_s=int(lo-before[-1]),
                               recovery_s=int(after[0]+1), depth_db=float(-deviation[lo:hi].min()),
                               visible_frames=int(visible[lo:hi].sum())))
    return result


def anchor_summary(power, shifted, center):
    a, b = (measure_peak(x, center) for x in (power, shifted))
    width = a["width_hz"]
    present = a["visible"]
    paired = present[1:] & present[:-1]
    common = present[:len(shifted)] & b["visible"]
    low = []
    for start in range(0, len(power)-11, 64):
        block = slice(start, start+64)
        low.extend(dict(row, block_start_s=start) for row in valleys(a["band_db"][block], present[block]))
    return dict(center_hz=center, complete_frames=len(power), visible_frames=int(present.sum()),
                apparent_center_hz=quantiles(a["peak_hz"]), width_hz=quantiles(width),
                width_ge_2_frames=int((width >= 2).sum()), width_abs_frame_delta_hz=quantiles(abs(np.diff(width)[paired])),
                width_run_s=quantiles(np.diff(runs(present)).ravel()), width_ge_2_run_s=quantiles(np.diff(runs(width >= 2)).ravel()),
                half_shift_visible_frames=int(b["visible"].sum()), half_shift_total_frames=len(shifted),
                half_shift_common_frames=int(common.sum()),
                half_shift_abs_width_difference_hz=quantiles(abs(b["width_hz"][common]-width[:len(shifted)][common])),
                visible_peak_contrast_db=quantiles(a["contrast_db"][present]), band_contrast_db=quantiles(a["band_db"]),
                missing=a["missing"], frequency=peak_changes(a["peak_hz"]), band_valleys=low)


def automatic_anchors(power):
    median = np.median(power, axis=0)
    candidates = sorted(find_peaks(median, distance=32)[0], key=lambda j: median[j], reverse=True)
    anchors = []
    for lower, upper in ((30, 100), (100, 286), (286, 499)):
        for j in candidates:
            frequency = GRID[j]
            if not lower <= frequency < upper:
                continue
            side = (abs(GRID-frequency) >= 4) & (abs(GRID-frequency) <= 8)
            neighbors = [k for k in candidates if k != j and abs(GRID[k]-frequency) <= 4]
            if median[j] > 10 * np.median(median[side]) and all(median[k] < .25*median[j] for k in neighbors):
                anchors.append(float(frequency))
                break
    return anchors


def event_summary(power, event):
    begin, end = (int(event[k]) for k in ("start_s", "end_s"))
    low, high = (float(event[k]) for k in ("low_hz", "high_hz"))
    radius = min(.75, .45*(high-low))
    trace = power[begin:end]
    a, b = (measure_peak(trace, center, radius=radius) for center in (low, high))
    contrast = []
    double = np.zeros(len(trace), dtype=bool)
    for t in np.flatnonzero(a["visible"] & b["visible"]):
        i, j = (int(round(x["peak_hz"][t]/STEP)) for x in (a, b))
        if j-i >= 2 and min(trace[t, i], trace[t, j]) >= 10**(.3)*trace[t, i+1:j].min():
            double[t] = True
            contrast.append(float(db(trace[t, j])-db(trace[t, i])))
    signs = np.zeros(len(trace), dtype=int)
    if contrast:
        signs[double] = np.where(np.abs(contrast) >= .5, np.sign(contrast), 0).astype(int)
    sign_frames = np.flatnonzero(signs)
    changes = np.diff(sign_frames)[signs[sign_frames][1:] != signs[sign_frames][:-1]]
    band = (GRID >= low-1.5) & (GRID <= high+1.5)
    union = db(trace[:, band].mean(axis=1)/side_floor(trace, (low+high)/2))
    return dict(begin=begin, end=end, gap_hz=float(event["gap_hz"]), anchor_high_hz=high, anchor_low_hz=low,
                contrast_4s_db=float(event["contrast_db"]), expected_1s_support=int(event["one_s_double_frames"]),
                frames=len(trace), double_dense_frames=int(double.sum()), low_visible=int(a["visible"].sum()),
                high_visible=int(b["visible"].sum()), signed_double_contrast_db=quantiles(contrast),
                low_peak_stronger_frames=int((signs < 0).sum()), high_peak_stronger_frames=int((signs > 0).sum()),
                reversal_span_s=changes.tolist(), neither_visible_runs_s=np.diff(runs(~a["visible"] & ~b["visible"])).ravel().tolist(),
                band_valleys=valleys(union, double), union_band_db=quantiles(union))


def noise_control():
    output = {}
    samples = np.arange(180*FS) / FS
    tone = np.cos(2*np.pi*61.8*samples)
    tone_peak = np.median(power_frames(tone)[:, int(round(61.8/STEP))])
    for strength in (10, 15, 20):
        noise = np.random.default_rng(191103 + strength).standard_normal(len(samples))
        floor = np.median(side_floor(power_frames(noise), 61.8))
        noise *= np.sqrt(tone_peak / (floor * 10**(strength/10)))
        measured = measure_peak(power_frames(tone + noise), 61.8)
        output[strength] = dict(visible_frames=int(measured["visible"].sum()), checked_frames=180,
                                peak_contrast_db=quantiles(measured["contrast_db"][measured["visible"]]),
                                fixed_tone_peak_abs_error_hz=quantiles(abs(measured["peak_hz"]-61.8)),
                                observed_changes=peak_changes(measured["peak_hz"]))
    return output


def summarize_events(rows):
    strata = {}
    for i, name in enumerate(LAYERS):
        group = [r for r in rows if np.searchsorted([.75, 1.5, 3, 6], r["gap_hz"], side="right") == i]
        strata[name] = dict(events=len(group), frames=sum(r["frames"] for r in group),
                            gap_hz=quantiles([r["gap_hz"] for r in group]),
                            contrast_4s_db=quantiles([r["contrast_4s_db"] for r in group]),
                            event_duration_s=quantiles([r["frames"] for r in group]),
                            double_dense_frames=sum(r["double_dense_frames"] for r in group),
                            double_dense_event_fraction=quantiles([r["double_dense_frames"]/r["frames"] for r in group]),
                            old_1s_double_frames=sum(r["expected_1s_support"] for r in group),
                            reversal_intervals=sum(len(r["reversal_span_s"]) for r in group),
                            both_unreadable_run_s=quantiles([d for r in group for d in r["neither_visible_runs_s"]]))
    return strata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with (args.data / "events.csv").open() as stream:
        events = list(csv.DictReader(stream))
    assert len(events) == 241
    output = {}
    for name in FILES:
        path = args.data / f"{name}.wav"
        rate, raw = wavfile.read(path, mmap=True)
        assert rate == 31250 and raw.ndim == 1
        wave = resample_poly(raw.astype(np.float32), 8, 125)
        power, shifted = power_frames(wave), power_frames(wave, FS//2)
        anchors = sorted(set(automatic_anchors(power)) | set(HISTORICAL.get(name, ())))
        measured = [event_summary(power, e) for e in events if e["recording"] == name]
        output[name] = dict(frames=len(power), input_sha256=sha256(path.read_bytes()).hexdigest(),
                            anchors=[anchor_summary(power, shifted, center) for center in anchors],
                            events=measured, strata=summarize_events(measured))
        print(f"{name}: {len(power)} windows, {len(anchors)} anchors, {len(measured)} archived events", flush=True)
    result = dict(recordings=output, constant_tone_controls=noise_control(),
                  input_events_sha256=sha256((args.data/"events.csv").read_bytes()).hexdigest(),
                  observation=dict(sample_rate=FS, fft_window_s=1., analysis_hop_s=1., readout_step_hz=STEP,
                                   off_grid_shift_s=.5, peak_to_floor_min_db=10, event_valley_min_db=3))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
