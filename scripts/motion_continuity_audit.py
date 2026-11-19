"""CPU audit of the recorded v4 data and a paired, continuous v4 pilot."""
import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.module.simulate_line_dataset import DatasetOnlineGenerate
from src.data.preprocess.line_scene import make_seed
from src.data.preprocess.spec_augment import extract_spectrogram, hann_noise_power_1hz

FS = 2000
STARTS = (0, 128)
WINDOW = 256
MASTER = 384
PILOT_SEED = 28111831
EXAMPLES = (0, 12, 23)
CONFIG = ROOT / "runs/motion_correspondence_20261104/weak1hz_resume_a100_20261117/B/resolved_config.yaml"


def db(power):
    return 10 * np.log10(np.maximum(power, 1e-30))


def amplitude_db(amplitude):
    return db(amplitude**2)


def maximum_difference(left, right):
    return float(np.max(np.abs(left.astype(np.float64) - right)))


def mainlobe():
    hann = np.hanning(FS)
    frequency = np.fft.rfftfreq(FS * 128, 1 / FS)
    spectrum = abs(np.fft.rfft(hann, n=FS * 128))
    minimum = np.flatnonzero((spectrum[1:-1] < spectrum[:-2]) & (spectrum[1:-1] < spectrum[2:]))[0] + 1
    return dict(fft_grid_hz=1, hann_null_to_null_hz=2 * frequency[minimum],
                hann_enbw_hz=FS * np.sum(hann**2) / np.sum(hann)**2)


def weak_line(meta):
    return meta["line_tracks"][meta["target_component_id"]]


def render(dataset, descriptor, **overrides):
    raw = {}
    spec, label, meta = dataset.render_v4_scene(descriptor, component_output=raw, **overrides)
    return spec, label, meta, raw


def export_envelopes(writer, name, meta):
    for track in meta["line_tracks"]:
        amplitudes = track["amplitude"]
        freq = track["f_emit_hz"]
        values = zip(amplitudes, track["base_amplitude"], freq, track["fade_gain"],
                     track["weak"], track["active"])
        changes = np.diff(amplitude_db(amplitudes), prepend=np.nan)
        for frame, ((amp, base, hz, gain, weak, active), change) in enumerate(zip(values, changes)):
            writer.writerow((name, track["component_id"], track["role"], frame, amp, base,
                             hz, gain, int(weak), int(active), change))


def spectrum(wave, bins=256):
    return extract_spectrogram(wave.astype(np.float32), FS, n_freq=bins)


def save_example(out, name, rendered, starts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    spec, label, meta, raw = rendered
    target = weak_line(meta)
    index = meta["target_component_id"]
    np.savez_compressed(out / f"{name}_envelopes.npz",
                        envelopes=np.stack(raw["envelopes"]), sample_rate=FS,
                        frequencies=np.stack([x["f_emit_hz"] for x in meta["line_tracks"]]),
                        label=label, valid=meta["valid_mask"])
    fig, (amp_ax, mix_ax, clean_ax) = plt.subplots(1, 3, figsize=(15, 5))
    for line in meta["line_tracks"]:
        amp_ax.plot(np.arange(len(spec)) + .5, amplitude_db(line["amplitude"]), alpha=.9 if line is target else .35)
    for start in starts:
        amp_ax.axvline(start, color="black", linestyle=":")
        amp_ax.axvline(start + WINDOW, color="black", linestyle=":")
    amp_ax.axvspan(meta["fade_start_frame"], meta["fade_end_frame"], alpha=.14, color="#D95319")
    amp_ax.set(xlabel="Time (s)", ylabel="Envelope (dB re 1 amplitude unit)")
    weak = target["weak"]
    left = max(1, int(min(target["f_emit_hz"][weak]) - 8))
    right = min(256, int(max(target["f_emit_hz"][weak]) + 9))
    begin, end = max(0, meta["fade_start_frame"] - 16), min(len(spec), meta["fade_end_frame"] + 16)
    others = np.sum([wave for channel, wave in enumerate(raw["waves"]) if channel != index], axis=0)
    clean = spectrum(raw["waves"][index] + others)
    for ax, array, title in ((mix_ax, spec, "Mixture and labels"), (clean_ax, clean, "Clean mixture and source trajectories")):
        values = amplitude_db(array[begin:end, left:right])
        ax.imshow(values, aspect="auto", origin="lower", interpolation="nearest", cmap="jet",
                  extent=(left-.5, right-.5, begin, end), vmin=np.percentile(values, 10), vmax=np.percentile(values, 99))
        ax.set(xlabel="Frequency (Hz)", ylabel="Time (s)", title=title)
    y, x = np.where(label[begin:end, left:right] > 0)
    mix_ax.scatter(x + left, y + begin + .5, s=3, facecolors="none", edgecolors="white", linewidths=.35)
    for line in meta["line_tracks"]:
        clean_ax.plot(line["f_emit_hz"][begin:end], np.arange(begin, end) + .5,
                      color="white" if line is target else "black", lw=.7)
    clean_ax.set_xlim(left-.5, right-.5)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)


def overlap_checks(rendered):
    spec, label, meta, raw = rendered
    left, right = STARTS
    overlap = WINDOW - right
    crops = [raw["mixture"][t*FS:(t+WINDOW)*FS] for t in STARTS]
    errors = {
        "waveform": maximum_difference(crops[0][-overlap*FS:], crops[1][:overlap*FS]),
        "independent_stft": max(maximum_difference(spectrum(wave), spec[t:t+WINDOW])
                                for t, wave in zip(STARTS, crops)),
    }
    for name, values in {
        "spectrum": spec, "label": label, "valid": meta["valid_mask"],
        "frequency": np.stack([x["f_emit_hz"] for x in meta["line_tracks"]]).T,
        "amplitude": np.stack([x["amplitude"] for x in meta["line_tracks"]]).T,
    }.items():
        errors[name] = maximum_difference(values[left:left+WINDOW][-overlap:], values[right:right+WINDOW][:overlap])
    errors["sample_envelope"] = max(maximum_difference(
        amp[left*FS:(left+WINDOW)*FS][-overlap*FS:], amp[right*FS:(right+WINDOW)*FS][:overlap*FS])
        for amp in raw["envelopes"])
    return errors


def measure(rendered, with_peaks):
    spec, label, meta, raw = rendered
    target = weak_line(meta)
    target_index = meta["target_component_id"]
    target_wave = raw["waves"][target_index].reshape(-1, FS)
    noise = raw["background"].reshape(-1, FS)
    frequency = target["f_emit_hz"]
    weak = target["weak"]
    frames = np.flatnonzero(weak)
    weak_frequency = frequency[weak]
    power = (target_wave**2).mean(axis=-1)
    white_reference = (noise[weak]**2).mean() / (FS / 2)
    local = hann_noise_power_1hz(noise[weak], weak_frequency, FS)
    envelope = raw["envelopes"][target_index]
    amp = target["amplitude"]
    transitions = set()
    if with_peaks:
        transitions.update((128, 256))
    frame_boundary = amplitude_db(envelope[FS::FS]) - amplitude_db(envelope[FS-1:-1:FS])
    sample_jumps = np.abs(np.diff(amplitude_db(envelope)))
    track_freq = np.stack([line["f_emit_hz"] for line in meta["line_tracks"]])
    reconstructed = np.zeros_like(label)
    for track in meta["line_tracks"]:
        active = track["active"] & ~track["unknown"] & ~track["boundary"]
        reconstructed[np.flatnonzero(active), np.floor(track["f_emit_hz"][active]).astype(int)] = 1
    max_32 = float(np.max(abs(frequency[32:] - frequency[:-32])))
    output = dict(
        reference_snr_db=float(db(power[weak].mean() / white_reference)),
        local_snr_db=float(db(power[weak].mean() / local.mean())),
        local_noise_units2=float(local.mean()), target_weak_power_units2=float(power[weak].mean()),
        label_exact=bool(np.array_equal(label, reconstructed)),
        weak_positive=bool(np.all(label[frames, np.floor(weak_frequency).astype(int)] == 1)
                           and np.all(meta["valid_mask"][frames, np.floor(weak_frequency).astype(int)] == 1)),
        weak_active=bool(target["active"][weak].all() and np.all(power[weak] > 0)),
        weak_duration_s=int(weak.sum()), max_32s_displacement_hz=max_32,
        peak_speed_hz_per_s=float(np.max(abs(np.diff(frequency)))),
        max_frame_rms_jump_db=float(np.max(abs(np.diff(amplitude_db(amp))))),
        max_sample_jump_db=float(sample_jumps.max()),
        max_integer_frame_boundary_jump_db=float(abs(frame_boundary).max()),
        window_deltas=[dict(start=t, end=t+WINDOW, end_minus_start_db=float(
            amplitude_db(amp[t+WINDOW-1]) - amplitude_db(amp[t])))
            for t in (STARTS if with_peaks else (0,))],
        window_boundary_max_sample_jump_db=max((float(sample_jumps[t*FS-1]) for t in transitions), default=None),
        scene_attempts=meta["scene_attempts"],
    )
    neighbor_index = next((i for i, track in enumerate(meta["line_tracks"])
                           if track["role"] == "background_neighbor"), None)
    if neighbor_index is not None:
        delta = track_freq[neighbor_index, weak] - weak_frequency
        neighbor_wave = raw["waves"][neighbor_index].reshape(-1, FS)
        neighbor_power = float((neighbor_wave[weak]**2).mean())
        output.update(spacing_hz_quantiles=np.quantile(abs(delta), [0, .5, 1]).tolist(),
                      spacing_bins_quantiles=np.quantile(abs(delta) / 1., [0, .5, 1]).tolist(),
                      crosses=bool(np.any(delta < 0) and np.any(delta > 0)),
                      neighbor_weak_power_units2=neighbor_power,
                      weak_neighbor_delta_db=float(db(neighbor_power / power[weak].mean())))
    if with_peaks:
        output.update(separation(rendered, frames, target_index, neighbor_index))
    return output


def separation(rendered, frames, target_index, neighbor_index, *, return_frame_masks=False):
    spec, _, meta, raw = rendered
    waves = np.stack([wave.reshape(-1, FS)[frames] for wave in raw["waves"]])
    target_wave = waves[target_index]
    other_wave = np.delete(waves, target_index, axis=0).sum(axis=0)
    target = spectrum(target_wave.ravel())
    other = spectrum(other_wave.ravel())
    clean = spectrum((target_wave + other_wave).ravel())
    rows = np.arange(len(frames))
    target_peak = target[:, 1:].argmax(axis=-1) + 1
    target_hz = weak_line(meta)["f_emit_hz"][frames]
    leak_contrast = db(target[rows, target_peak]**2) - db(other[rows, target_peak]**2)
    good_leak = leak_contrast >= 3

    def local_peak(values, bins):
        in_band = (bins > 0) & (bins < values.shape[1] - 1)
        safe = np.clip(bins, 1, values.shape[1] - 2)
        middle = values[rows, safe]
        return in_band & (middle >= values[rows, safe-1]) & (middle >= values[rows, safe+1])

    if neighbor_index is None:
        other_hz = np.stack([t["f_emit_hz"][frames] for k, t in enumerate(meta["line_tracks"]) if k != target_index])
        clearance = abs(other_hz - target_hz).min(axis=0)
        valid = good_leak & (clearance >= 6) & local_peak(clean, target_peak)
        noisy = local_peak(spec[frames], target_peak)
        result = dict(min_other_line_gap_hz=float(clearance.min()))
    else:
        neighbor = spectrum(waves[neighbor_index].ravel())
        neighbor_peak = neighbor[:, 1:].argmax(axis=-1) + 1
        neighbor_hz = meta["line_tracks"][neighbor_index]["f_emit_hz"][frames]
        distinct_labels = np.floor(target_hz) != np.floor(neighbor_hz)
        distinct_peaks = abs(target_peak - neighbor_peak) >= 2

        def two_peaks(values):
            valley_db = np.full(len(frames), -np.inf)
            for i, (lo, hi) in enumerate(zip(np.minimum(target_peak, neighbor_peak), np.maximum(target_peak, neighbor_peak))):
                if hi - lo >= 2:
                    valley_db[i] = amplitude_db(min(values[i, lo], values[i, hi])) - amplitude_db(values[i, lo+1:hi].min())
            return (valley_db >= 1) & local_peak(values, target_peak) & local_peak(values, neighbor_peak)

        clean_double = good_leak & distinct_peaks & two_peaks(clean)
        valid = distinct_labels & clean_double
        noisy = distinct_peaks & two_peaks(spec[frames])
        result = dict(label_collision_frames=int((~distinct_labels).sum()))
    if return_frame_masks:
        if neighbor_index is None:
            raise ValueError("double-peak masks require the designated second line")
        result.update(clean_double_mask=clean_double.tolist(), distinct_labels_mask=distinct_labels.tolist())
    return dict(result, clean_resolvable_frames=int(valid.sum()), clean_resolvable_fraction=float(valid.mean()),
                noisy_two_peak_or_isolated_peak_fraction=float(noisy.mean()),
                target_over_other_lines_db_quantiles=np.quantile(leak_contrast, [0, .1, .5, 1]).tolist(),
                target_peak_offset_from_label_hz_quantiles=np.quantile(target_peak-np.floor(target_hz), [0, .5, 1]).tolist())


def previous(dataset, output, writer):
    records = []
    for epoch, pair in product((0, 26, 53), range(4)):
        a = dataset.v4_sample_descriptor(pair * 10 + 3, epoch=epoch)
        b = dataset.v4_sample_descriptor(pair * 10 + 5, epoch=epoch)
        isolated, neighboring = render(dataset, a), render(dataset, b)
        assert np.array_equal(isolated[3]["background"], neighboring[3]["background"])
        assert np.array_equal(isolated[3]["waves"][isolated[2]["target_component_id"]],
                              neighboring[3]["waves"][neighboring[2]["target_component_id"]])
        for descriptor, item in ((a, isolated), (b, neighboring)):
            row = measure(item, False)
            export_envelopes(writer, descriptor["sample_id"], item[2])
            records.append(dict(row, descriptor=descriptor, overlap="no production overlap"))
        if pair == 0:
            save_example(output, f"previous_epoch{epoch}_C", neighboring, (0,))
    return records


def pilot_rows(screened=False):
    for i, (snr, delta, band, replicate) in enumerate(product((-2, 1, 4), (12, 18), (0, 1), (0, 1))):
        design_rng = np.random.default_rng(make_seed(PILOT_SEED, i, 0, "render"))
        base = PILOT_SEED if not screened else PILOT_SEED + 1
        candidates = [make_seed(base, 12*i + attempt, 0, "scene") for attempt in range(12)] if screened else [
            make_seed(base, i, 0, "scene")]
        yield dict(case=i, candidates=candidates, snr=snr, delta=delta, band=band,
                   replicate=replicate, near=float(design_rng.uniform(*((3.5, 4.5), (4.5, 6))[band])),
                   far=float(design_rng.uniform(10, 14)), edge=float(design_rng.uniform(.8, 2)),
                   crossing=float(design_rng.uniform(2, 3)), ramp=int(design_rng.integers(3, 9)),
                   duration=int(design_rng.integers(24, 41)), fade=float(design_rng.uniform(4, 8)))


CONDITIONS = ("isolated", "near", "far", "edge", "crossing")


def render_condition(dataset, row, seed, condition):
    i = row["case"]
    split = row.get("split", "continuity_pilot")
    variant = "H0" if condition == "H0" else "B" if condition == "isolated" else "C"
    descriptor = dict(dataset.v4_sample_descriptor(3), seed=seed, scene_seed=seed,
                      scene_id=f"{split}:{i}:{seed}", split=split, variant=variant)
    overrides = dict(n_frames=MASTER, fade_frames=[row["duration"]], fade_db=[row["fade"]],
                     neighbor_delta_db=row["delta"], weak_line_snr_1hz_db=row["snr"])
    if row["screened"]:
        overrides["motion_evidence"] = dict(dataset.simulation["motion_evidence"], neighbor_independent_probability=0.)
        if "background_type" in row:
            overrides["motion_evidence"]["background_type"] = row["background_type"]
    profile = dict(ramp_frames=row["ramp"], event_bounds=row.get("event_bounds", (144, 240)),
                   crossing=condition == "crossing",
                   abrupt=condition == "abrupt", local_snr=row["screened"])
    return render(dataset, descriptor, continuous_profile=profile,
                  neighbor_spacing_hz=[row.get(condition, row["near"])], **overrides)


def candidate(dataset, row, seed, output=None, writer=None):
    i = row["case"]
    records = {}
    reference = None
    for condition in CONDITIONS:
        try:
            rendered = render_condition(dataset, row, seed, condition)
            meta, raw = rendered[2:]
            target_id = meta["target_component_id"]
            signatures = [hashlib.sha256(value.tobytes()).hexdigest()
                          for value in (raw["background"], raw["waves"][target_id], raw["envelopes"][target_id])]
            if condition == "isolated":
                reference = signatures
            checks = measure(rendered, True)
            checks["overlap"] = overlap_checks(rendered)
            checks["matched_background_target"] = signatures == reference
            records[condition] = checks
            if writer is not None:
                export_envelopes(writer, f"pilot:{i}:{condition}", meta)
                if i in EXAMPLES and condition == "near":
                    save_example(output, f"pilot_{i:02d}_near", rendered, STARTS)
            if (row["screened"] and writer is None and condition in CONDITIONS[:3]
                    and (checks["clean_resolvable_fraction"] < .9 or checks.get("crosses", False))):
                break
        except (RuntimeError, ValueError) as error:
            records[condition] = {"error": str(error)}
            if row["screened"]:
                break
    snr_key = "local_snr_db" if row["screened"] else "reference_snr_db"
    source_ok = len(records) == len(CONDITIONS) and all(
            "error" not in check and check["label_exact"] and check["weak_positive"] and check["weak_active"]
            and check["matched_background_target"] and abs(check[snr_key]-row["snr"]) <= .001
            and (condition == "isolated" or abs(check["weak_neighbor_delta_db"]-row["delta"]) <= .001)
            and check["window_boundary_max_sample_jump_db"] <= .001
            and all(value == 0 for name, value in check["overlap"].items() if name != "independent_stft")
            and check["overlap"]["independent_stft"] <= .0001
            for condition, check in records.items()
    )
    core = (source_ok and records["crossing"]["crosses"]
            and all(records[c]["clean_resolvable_fraction"] >= .9 and not records[c].get("crosses", False)
                    for c in CONDITIONS[:3]))
    return dict(scene_seed=seed, noise_seed=seed+503, source_ok=source_ok, core=core, renders=records)


def pilot(dataset, output, writer, manifest):
    results = []
    for row in manifest:
        attempts = []
        for seed in row["candidates"]:
            attempt = candidate(dataset, row, seed, output if not row["screened"] else None,
                                writer if not row["screened"] else None)
            attempts.append(attempt)
            if attempt["core"]:
                if row["screened"]:
                    replay = candidate(dataset, row, seed, output, writer)
                    if replay != attempt:
                        raise RuntimeError(f"pilot {row['case']} source replay changed")
                break
        results.append(dict(row, **attempt, attempts=attempts))
        print(f"pilot {row['case']:02d} physical={attempt['source_ok']} core={attempt['core']} "
              f"attempts={len(attempts)}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("previous", "pilot", "screened"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = instantiate(OmegaConf.load(CONFIG).data.dataset)
    dataset = DatasetOnlineGenerate(cfg, [], dataset_role="train")
    output = args.output
    manifest = None if args.phase == "previous" else [
        dict(row, screened=args.phase == "screened") for row in pilot_rows(args.phase == "screened")]
    if manifest is not None:
        (output / "pilot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (output / "frame_envelopes.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("example", "component", "role", "frame_s", "amplitude_rms", "base_amplitude_rms",
                         "frequency_hz", "fade_gain", "weak", "active", "adjacent_frame_change_db"))
        rows = previous(dataset, output, writer) if manifest is None else pilot(dataset, output, writer, manifest)
    result = dict(phase=args.phase, baseline_config=str(CONFIG), baseline_config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                  hann=mainlobe(), rows=rows)
    if manifest is not None:
        groups = {}
        for row in rows:
            key = f"{row['snr']}dB/{row['delta']}dB/band{row['band']}"
            groups[key] = groups.get(key, 0) + int(row["core"])
        result.update(source_pass=sum(r["source_ok"] for r in rows), core_pass=sum(r["core"] for r in rows),
                      core_by_stratum=groups, accepted=(all(r["source_ok"] for r in rows)
                          and sum(r["core"] for r in rows) >= 18 and min(groups.values()) >= 1))
    (output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
