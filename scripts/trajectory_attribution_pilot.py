"""Build the paired development set and record the frozen B + midpoint baseline."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from scripts.motion_calibrated_train import sha
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.weak_line_lag_selection import FROZEN_THRESHOLD_SHA
from src.data.preprocess.spec_augment import hann_noise_power_1hz
from src.data.preprocess.trajectory_attribution import (
    FRAMES,
    FS,
    RAMP,
    component_reference,
    mixture_spectrum,
    waveform_family,
)
from src.metrics.paired_scene_evaluator import _runs


def link_candidates(peaks):
    """Greedy distance linking on observed candidates only; allow at most 3 missing frames."""
    tracks, last = [], {}
    for t, frame in enumerate(peaks):
        edges = sorted(
            (abs(freq - old), i, j)
            for i, (time, old) in last.items()
            for j, freq in enumerate(frame)
            if t - time <= 4 and abs(freq - old) <= 2.0
        )
        assignment = {}
        used = set()
        for _, i, j in edges:
            if i not in used and j not in assignment:
                used.add(i)
                assignment[j] = i
        for j, freq in enumerate(frame):
            if j not in assignment:
                assignment[j] = len(tracks)
                tracks.append(np.full(len(peaks), np.nan))
            i = assignment[j]
            tracks[i][t] = freq
            last[i] = (t, freq)
        last = {i: v for i, v in last.items() if t - v[0] <= 3}
    return np.asarray(tracks).reshape(-1, len(peaks))


def near_component(values, truth, index):
    distance = abs(values - truth[index])
    valid = distance <= 1.0
    for k in range(len(truth)):
        if k != index:
            valid &= distance < abs(values - truth[k])
    return valid


def anchored_readout(peaks, truth, start, end):
    paths = link_candidates(peaks)
    before = slice(start - RAMP - 8, start - RAMP)
    after = slice(end + RAMP, end + RAMP + 8)
    counts = near_component(paths[:, before], truth[:, before], 0).sum(axis=1)
    chosen = np.flatnonzero(counts >= 5)
    path = paths[chosen[0]] if len(chosen) == 1 else np.full(FRAMES, np.nan)
    if len(chosen) != 1:
        outcome = "no_unique_anchor"
    elif near_component(path[after], truth[:, after], 0).sum() >= 5:
        outcome = "target"
    elif len(truth) > 1 and near_component(path[after], truth[:, after], 1).sum() >= 5:
        outcome = "neighbor"
    elif np.isfinite(path[after]).sum() < 5:
        outcome = "lost"
    else:
        outcome = "ambiguous"
    event = path[start:end]
    valid = np.isfinite(event)
    delta = (
        float(np.nanmedian(event) - np.nanmedian(path[before]))
        if valid.sum() >= (end - start) / 2
        else None
    )
    available = sum(
        near_component(np.asarray(peaks[t]), truth[:, t], 0).any() for t in range(start, end)
    )
    stats = dict(
        recovery_id=outcome,
        b_shift_hz=delta,
        linked_plateau_frames=int(valid.sum()),
        target_candidate_frames=int(available),
        plateau_frames=end - start,
    )
    for stage, span in (
        ("descent", slice(start - RAMP, start)),
        ("plateau", slice(start, end)),
        ("recovery", slice(end, end + RAMP)),
    ):
        values = path[span]
        ok = np.isfinite(values)
        stats[stage + "_reads"] = int(ok.sum())
        stats[stage + "_mae_hz"] = (
            float(np.mean(abs(values[ok] - truth[0, span][ok]))) if ok.any() else None
        )
        stats[stage + "_on_neighbor"] = (
            int(near_component(values, truth[:, span], 1).sum()) if len(truth) > 1 else 0
        )
    return stats, paths


def plateau_contrast(waves, noise, target_frequency, bounds):
    """Realized power in the same moving 1 Hz band for each source separately."""
    span = slice(*bounds)

    def mean_power(wave):
        frames = wave.reshape(-1, FS)[span]
        return hann_noise_power_1hz(frames, target_frequency[span], FS).mean()

    target = mean_power(waves[0])
    background = mean_power(noise)
    return dict(
        target_over_bg_1hz_db=float(10 * np.log10(target / background)),
        target_over_neighbor_1hz_db=float(10 * np.log10(target / mean_power(waves[1])))
        if len(waves) > 1 else None,
    )


def save_event(output, model, threshold, mother, condition, waves, noise, f, bounds, origin):
    start, end = bounds
    spectrum = mixture_spectrum(waves, noise, origin)
    refs = [component_reference(wave, track) for wave, track in zip(waves, f)]
    labels = {key: np.stack([ref[key] for ref in refs]) for key in refs[0]}
    plateau = slice(start, end)
    before = slice(start - RAMP - 8, start - RAMP)
    anchor = int(np.rint(f[0, 0]))
    band = np.arange(anchor - 5, anchor + 6)
    peak_hz = band[spectrum[:, band - origin].argmax(axis=1)]
    inputs = torch.from_numpy(spectrum[None, None]).cuda()
    logits = model(inputs)["seg"][0, 0].float().cpu()
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite frozen B output")
    peaks = [[p["center"] + 0.5 + origin for p in _runs(row, threshold)] for row in logits.sigmoid()]
    result, paths = anchored_readout(peaks, f, start, end)
    # A mixed-spectrum visibility diagnostic, distinct from known generated centers.
    visible = np.zeros_like(f, dtype=bool)
    times = np.arange(FRAMES)
    for k, freq in enumerate(f):
        nearest = np.rint(freq).astype(int) - origin
        neighbors = nearest[:, None] + np.r_[-8:-3, 4:9]
        floor = np.median(spectrum[times[:, None], neighbors] ** 2, axis=1)
        for offset in (-1, 0, 1):
            ix = nearest + offset
            peak = spectrum[times, ix]
            visible[k] |= (
                near_component(ix + origin, f, k)
                & (peak > spectrum[times, ix - 1])
                & (peak >= spectrum[times, ix + 1])
                & (peak ** 2 >= 10 * floor)
            )
    widths = labels["width_hz"]
    key = f"{mother}_{condition}"
    np.savez_compressed(
        output / (key + ".npz"),
        spectrum=spectrum,
        origin_hz=origin,
        plateau=bounds,
        component_id=np.arange(len(f)),
        active=np.ones_like(f, dtype=bool),
        mixed_visible=visible,
        width_valid=np.isfinite(widths),
        observable_peak_hz=peak_hz,
        b_paths_hz=paths,
        **labels,
    )
    result.update(
        **plateau_contrast(waves, noise, f[0], bounds),
        true_shift_hz=float(np.median(f[0, plateau]) - np.median(f[0, before])),
        mixed_peak_shift_hz=float(np.median(peak_hz[plateau]) - np.median(peak_hz[before])),
        width_hz=float(np.nanmedian(widths[0, plateau])),
        q_h_tv=float(np.abs(labels["q"][0, plateau] - labels["h"][0, plateau]).sum(1).mean() / 2),
    )
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("training_b", type=Path)
    p.add_argument("thresholds", type=Path)
    p.add_argument(
        "--real-background",
        type=Path,
        action="append",
        default=[],
        help="Audited 256 s, 2000 Hz waveform NPZ; used only for development injection",
    )
    p.add_argument(
        "--condition",
        choices=("isolated", "reference", "move", "shape", "swap"),
        help="Rebuild only a changed intervention in a new output directory",
    )
    args = p.parse_args()
    cfg_path = args.training_b / "resolved_config.yaml"
    ckpt = args.training_b / "checkpoints/epoch53.ckpt"
    if sha(args.thresholds) != FROZEN_THRESHOLD_SHA:
        raise ValueError("unexpected frozen threshold file")
    identity = json.loads(args.thresholds.read_text())["arms"]["B"]
    config_sha = sha(cfg_path)
    if (
        sha(ckpt) != identity["checkpoint_sha256"]
        or config_sha != json.loads((args.training_b / "protocol.json").read_text())["config_sha256"]
    ):
        raise ValueError("training artifact identity mismatch")
    install_vectorized_ota()
    model = load_model(OmegaConf.load(cfg_path), str(ckpt), "cuda:0").eval()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    cases = [
        (26111900 + 2 * k + j, center, snr, (0.12, 0.22)[(k + j) % 2], None)
        for k, center in enumerate((61.8125, 193.125, 315.6875, 458.5))
        for j, snr in enumerate((0.0, 6.0))
    ]
    # Identical injection and seed for distinct real backgrounds; retain recording in sample keys.
    sources = {}
    for path in args.real_background:
        if path.stem in sources or path.stem == "white":
            raise ValueError(f"duplicate recording key {path.stem}")
        sources[path.stem] = dict(path=str(path), sha256=sha(path))
        cases.append((26111908, 188.5, 0.0, 0.14, path))
    for seed, center, snr, sigma, path in cases:
        recording = path.stem if path else "white"
        background = None
        if path:
            with np.load(path, allow_pickle=False) as data:
                if data["sample_rate_hz"].item() != 2000:
                    raise ValueError(f"incorrect sample rate for {path}")
                background = data["waveform"]
        mother = f"{recording}_{seed}"
        for name, waves, noise, f, bounds, origin in waveform_family(
            seed, center, snr, sigma, background
        ):
            if args.condition and name != args.condition:
                continue
            result = save_event(
                args.output, model, identity["threshold"], mother, name, waves, noise, f, bounds, origin
            )
            rows.append(
                dict(
                    mother=mother,
                    seed=seed,
                    background=recording,
                    condition=name,
                    center_hz=center,
                    mother_weak_snr_db=snr,
                    sigma_seconds=sigma,
                    **result,
                )
            )
    with (args.output / "events.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for name in dict.fromkeys(row["condition"] for row in rows):
        group = [row for row in rows if row["condition"] == name]
        summary[name] = dict(
            recovery=dict(Counter(r["recovery_id"] for r in group)),
            b_shift_measurable=sum(r["b_shift_hz"] is not None for r in group),
            n=len(group),
        )
    (args.output / "summary.json").write_text(
        json.dumps(
            dict(
                frozen_b=identity,
                config_sha256=config_sha,
                real_sources=sources,
                gpu=torch.cuda.get_device_name(),
                conditions=summary,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
