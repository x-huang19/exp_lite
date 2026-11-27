"""Offline ownership masks for injections into incompletely labelled recordings."""
import json
from hashlib import sha256

import numpy as np

from src.data.preprocess.spec_augment import extract_spectrogram
from src.data.preprocess.trajectory_attribution import FRAMES, FS
from src.model.weak_line_single_band import BAND_START_HZ, BAND_STOP_HZ, dense_targets


VERSION = "native-background-ownership-v1"
# Same one-to-one frequency tolerance as the single-band frame scorer.
MATCH_HZ = .75


def background_spectrum(wave):
    if wave.shape != (FRAMES * FS,):
        raise ValueError("native witness needs the exact 256 one-second frames of the input")
    # Keep the side bands outside the displayed crop for a two-sided floor.
    return extract_spectrogram(wave.astype(np.float32), FS, n_freq=BAND_STOP_HZ + 16)


def native_support(magnitude):
    """One-second local peaks and their contiguous half-power intervals in Hz."""
    if magnitude.ndim != 2 or magnitude.shape[1] < BAND_STOP_HZ + 16 or not np.isfinite(magnitude).all():
        raise ValueError("expected finite native-grid magnitude with side bands")
    power = magnitude.astype(np.float64)**2
    bins = np.arange(BAND_START_HZ - 8, BAND_STOP_HZ + 8)
    local = power[:, bins]
    # Include flat-topped peaks once (their full half-power extent is retained).
    t, j = np.nonzero((local > power[:, bins - 1]) & (local >= power[:, bins + 1]))
    f = bins[j]
    plateau = np.flatnonzero(power[t, f] == power[t, f + 1])
    if len(plateau):
        end = f[plateau] + 1
        height = power[t[plateau], end]
        while True:
            following = np.minimum(end + 1, power.shape[1] - 1)
            tied = (following != end) & (power[t[plateau], following] == height)
            if not tied.any():
                break
            end[tied] = following[tied]
        is_peak = np.ones(len(t), dtype=bool)
        is_peak[plateau] = power[t[plateau], following] < height
        t, f = t[is_peak], f[is_peak]
    floor = np.median(power[t[:, None], f[:, None] + np.r_[-8:-3, 4:9]], axis=1)
    keep = power[t, f] >= 10 * floor
    t, f, floor = t[keep], f[keep], floor[keep]
    half = (power[t, f] + floor) / 2

    def crossing(direction):
        edge = f.copy()
        while True:
            adjacent = np.clip(edge + direction, 0, power.shape[1] - 1)
            advance = (edge != adjacent) & (power[t, adjacent] >= half)
            if not advance.any():
                break
            edge[advance] = adjacent[advance]
        inner, outer = power[t, edge], power[t, adjacent]
        fraction = np.divide(inner - half, inner - outer, out=np.zeros_like(inner), where=adjacent != edge)
        return edge + direction * fraction

    return t, f, crossing(-1), crossing(1)


def persistent_peaks(support):
    """Prior crowding audit's adjacent-second, ±1-bin support, for stratification only."""
    t, f, _, _ = support
    peaks = np.zeros((FRAMES, BAND_STOP_HZ + 16), dtype=bool)
    peaks[t, f] = True
    nearby = peaks.copy()
    nearby[:, 1:] |= peaks[:, :-1]
    nearby[:, :-1] |= peaks[:, 1:]
    stable = np.zeros_like(peaks)
    stable[1:-1] = peaks[1:-1] & nearby[:-2] & nearby[2:]
    return stable[t, f]


def native_overlap(tracks, support):
    """Can a native peak's half-power band supply a report in this source's scoring lane?"""
    if tracks.ndim != 2 or tracks.shape[1] != FRAMES or not np.isfinite(tracks).all():
        raise ValueError("expected finite physical tracks [sources, 256]")
    times, _, low, high = support
    overlap = np.zeros(tracks.shape, dtype=bool)
    for i, track in enumerate(tracks):
        f = track[times]
        overlap[i, times[(f + MATCH_HZ >= low) & (f - MATCH_HZ <= high)]] = True
    return overlap


def apply_native_overlap(sample, overlap):
    """Modify observation labels only. Isolated component spectra and activity stay physical truth."""
    if overlap.dtype != bool or overlap.shape != sample["activity"].shape:
        raise ValueError("native ownership and physical component axes differ")
    sample["native_overlap"] = overlap
    for field in ("position_valid", "attribution_valid"):
        if field in sample:
            sample[field] = sample[field] & ~overlap
    if "mixture_peak_hz" in sample:
        # Per-source association used for supervision. The original mixed input is retained.
        sample["mixture_peak_hz"] = np.where(overlap, np.nan, sample["mixture_peak_hz"])
    if "target" in sample or "valid" in sample:
        sample["target"], sample["valid"] = dense_targets(sample["f_hz"], sample["activity"],
            sample["position_valid"], sample["position_interval_hz"], bool(sample["native_background_unknown"]))
    return sample


def eligible_pair(on, off, original, before):
    """Keep the existing physical/on/off witnesses and two independent pre-event anchors."""
    if (on["native_overlap"].shape != off["native_overlap"].shape or
            on["native_overlap"].shape[0] < 2):
        raise ValueError("paired supervision needs the same weak and strong sources")
    clear = ~(on["native_overlap"][:2] | off["native_overlap"][:2]).any(0)
    pre = np.flatnonzero(before & on["attribution_valid"][0] & off["attribution_valid"][0] & clear)
    original = np.asarray(original, dtype=int)
    times = original[clear[original]] if len(pre) >= 2 else original[:0]
    return dict(frames=times.tolist(), anchors_before=pre[-2:].tolist())


class NativeLabels:
    """A versioned overlay bound to an immutable manifest and each original view digest."""

    def __init__(self, directory, role, manifest_sha):
        summary = json.loads((directory / "summary.json").read_text())
        data = (directory / (role + ".json")).read_bytes()
        if sha256(data).hexdigest() != summary["roles"][role]["labels_sha256"]:
            raise ValueError("native ownership labels differ from their receipt")
        bundle = json.loads(data)
        if (bundle["version"], bundle["role"], bundle["manifest_sha256"]) != (VERSION, role, manifest_sha):
            raise ValueError("native ownership labels do not match this split and source manifest")
        self.rows = bundle["rows"]
        self.audit_sha256 = bundle.get("off_audit_sha256")

    def apply(self, key, view, sample):
        real = bool(sample["native_background_unknown"])
        if not real:
            if key in self.rows:
                raise ValueError("synthetic sample unexpectedly has recorded-background labels")
            sample["native_overlap"] = np.zeros_like(sample["activity"], dtype=bool)
            return sample
        row = self.rows[key]
        stamp = row["views"][view["kind"]]
        if stamp["sha256"] != view["sha256"]:
            raise ValueError(f"native ownership was built for a different view of {key}")
        shape = sample["activity"].shape
        packed = np.frombuffer(bytes.fromhex(stamp["overlap"]), dtype=np.uint8)
        if len(shape) != 2 or shape[1] != FRAMES or packed.size != shape[0] * (FRAMES // 8):
            raise ValueError(f"native ownership source dimensions differ for {key}")
        overlap = np.unpackbits(packed).astype(bool).reshape(shape)
        apply_native_overlap(sample, overlap)
        # An audited absence is a statement about an observable contrast on BOTH views.
        pair = row.get("pair")
        if pair is not None and view["kind"] in ("reference", "off"):
            times = np.zeros(FRAMES, dtype=bool)
            times[pair["frames"]] = True
            for name in ("audited_ref", "audited_off", "e_valid"):
                if name in sample:
                    sample[name] = sample[name] & times
            if "e_frame_label" in sample:
                sample["e_frame_label"] = np.where(times, sample["e_frame_label"], -1)
            if "common_anchors" in sample:
                anchors = np.zeros_like(sample["common_anchors"])
                anchors[0, pair["anchors_before"]] = True
                sample["common_anchors"] = anchors
        return sample
