"""Audit long recordings and a fixed batch of natural v2 near-neighbor pairs."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from scripts import trajectory_attribution_v2 as runner
from scripts.attribution_training_gate_probe import (
    direction_counts, load_pair, read_peaks, target_interval, view_geometry,
)
from scripts.audit_dalian_neighbor_spacing import event_rows
from scripts.calibrate_attribution_visibility import stats
from scripts.motion_calibrated_train import sha
from src.data.preprocess.attribution_grid import SAMPLE_RATE_HZ, TIME_FRAMES, fixed_tiles
from src.data.preprocess.spec_augment import hann_noise_power_1hz
from src.data.preprocess.trajectory_attribution_v2 import parameters


CLASSES = ("cargo", "passengership", "tanker", "tug")
FOLDS = ("development", "validation_candidate", "test_candidate")
ROOTS = tuple(range(19111905, 19111913))
RECORDING_MIN_SECONDS = 272


def write_json(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def recording_inventory(source):
    metadata = defaultdict(list)
    metadata_hashes = {}
    for cls in CLASSES:
        path = source / f"{cls}-metafile"
        metadata_hashes[path.name] = sha(path)
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as handle:
            for row in csv.reader(handle):
                if len(row) >= 6 and row[0].strip().isdigit():
                    metadata[cls, int(row[0])].append(row)

    eligible, rejected = [], []
    counts = Counter()
    for path in sorted(source.glob("*/*.wav")):
        relative = path.relative_to(source).as_posix()
        counts["wav_files"] += 1
        try:
            rate, raw = wavfile.read(path, mmap=True)
        except (ValueError, OSError) as error:
            rejected.append(dict(path=relative, reason="wav_header", detail=str(error)))
            continue
        if rate != 32000 or raw.ndim != 1:
            rejected.append(dict(path=relative, reason="format", sample_rate=rate, shape=raw.shape))
            continue
        duration = len(raw) / rate
        counts["readable_mono_32000_hz"] += 1
        counts["at_least_256_s"] += duration >= TIME_FRAMES
        counts["at_least_272_s"] += duration >= RECORDING_MIN_SECONDS
        m = re.fullmatch(r"(?P<cls>[a-z]+)_(?P<id>\d+)", path.stem.lower())
        records = metadata.get((m["cls"], int(m["id"])), ()) if m else ()
        if len(records) != 1:
            rejected.append(dict(path=relative, reason="metadata_match_count", matches=len(records)))
            continue
        counts["metadata_unique"] += 1
        row = records[0]
        try:
            date, clock = row[3].strip(), row[4].strip()
            if not re.fullmatch(r"\d{8}", date) or not re.fullmatch(r"\d{1,6}", clock):
                raise ValueError("invalid timestamp")
            start = datetime.strptime(date + clock.zfill(6), "%Y%m%d%H%M%S")
            registered_duration = float(row[5])
            vessel = re.sub(r"[^A-Z0-9]", "", row[2].upper())
        except ValueError:
            rejected.append(dict(path=relative, reason="invalid_metadata"))
            continue
        if not vessel or not vessel.isascii() or not re.search(r"[A-Z]", vessel):
            rejected.append(dict(path=relative, reason="invalid_vessel_name"))
            continue
        if not abs(registered_duration - duration) <= 1.0:
            rejected.append(dict(path=relative, reason="duration_mismatch", wav_s=duration,
                                 metadata_s=registered_duration))
            continue
        if duration < RECORDING_MIN_SECONDS:
            rejected.append(dict(path=relative, reason="too_short", wav_s=duration))
            continue
        end = start + timedelta(seconds=max(duration, registered_duration))
        key = f"{m['cls']}/{int(m['id'])}"
        eligible.append(dict(path=relative, encounter=key, category=m["cls"], vessel=vessel,
                             metadata_vessel=row[2].strip(), dataset_clock=start.isoformat(),
                             dates=sorted({start.date().isoformat(), end.date().isoformat()}),
                             duration_s=duration, registered_duration_s=registered_duration,
                             sample_rate_hz=rate, samples=len(raw)))
    return eligible, rejected, counts, metadata_hashes


def select_recordings(source, eligible):
    encounter_count = Counter(row["encounter"] for row in eligible)
    ranked = sorted(eligible, key=lambda r: sha256(f"attribution-voyage-v1/{r['encounter']}".encode()).hexdigest())
    selected, vessels, dates, digests = [], set(), set(), set()
    for fold in FOLDS:
        for category in CLASSES:
            count = 0
            for row in ranked:
                if row["category"] != category or encounter_count[row["encounter"]] != 1:
                    continue
                if row["vessel"] in vessels or dates.intersection(row["dates"]):
                    continue
                path = source / row["path"]
                rate, raw = wavfile.read(path, mmap=True)
                prefix = np.asarray(raw[: RECORDING_MIN_SECONDS * rate])
                digest = sha256(prefix.tobytes()).hexdigest()
                if digest in digests:
                    continue
                vessels.add(row["vessel"])
                dates.update(row["dates"])
                digests.add(digest)
                selected.append(dict(row, fold=fold, audio_prefix_sha256=digest, file_sha256=sha(path),
                                     interval_s=[0, TIME_FRAMES]))
                count += 1
                if count == 2:
                    break
    return selected


def near_event(event):
    return 1.5 <= event["gap_hz"] < 3.0


def real_recordings(source, staged, output):
    eligible, rejected, counts, metadata_hashes = recording_inventory(source)
    selection = select_recordings(source, eligible)
    fold_counts = Counter(r["fold"] for r in selection)
    category_counts = {fold: dict(Counter(r["category"] for r in selection if r["fold"] == fold)) for fold in FOLDS}
    assert len(selection) == len({r["vessel"] for r in selection}) == len({r["file_sha256"] for r in selection})
    assert sum(len(r["dates"]) for r in selection) == len({day for r in selection for day in r["dates"]})
    # Write the candidate split before opening any waveform for observation.
    write_json(output / "recording_candidates.json", dict(
        source=str(source), counts=dict(counts), metadata_sha256=metadata_hashes, candidates=selection,
        duration_metadata_eligible=eligible, rejected=rejected, fold_counts=dict(fold_counts),
        category_counts=category_counts, passes_all_quotas=all(
            category_counts[fold].get(cls) == 2 for fold in FOLDS for cls in CLASSES),
        provenance="DeepShip class/number, vessel name and dataset clock; no independently confirmed voyage ID",
    ))
    rows = []
    for r in selection:
        if r["fold"] != "development":
            continue
        path = staged / Path(r["path"]).name
        shutil.copyfile(source / r["path"], path)
        assert sha(path) == r["file_sha256"]
        rate, raw = wavfile.read(path, mmap=True)
        assert rate == 16 * SAMPLE_RATE_HZ
        wave = resample_poly(raw[:rate * TIME_FRAMES].astype(np.float32), 1, 16)
        events, blocks = event_rows(wave, r["encounter"])
        assert blocks * 4 == TIME_FRAMES
        near = [dict(event, duration_s=event["one_s_frames"],
                     short_support_frames=event["one_s_double_frames"]) for event in events if near_event(event)]
        rows.append(dict(encounter=r["encounter"], four_second_blocks=blocks,
                         all_visible_peak_events=len(events), events=near))
    write_json(output / "recordings.json", dict(fold_counts=dict(fold_counts), rows=rows,
                                               near_visibility=stats([r["events"] for r in rows])))


def strict_counts(p, peaks, truth, frames):
    reference, moved, neighbor = truth
    ref, move, swap = (peaks[c] for c in ("reference", "move", "swap"))
    direction = p["direction"]
    plateau = target_interval(p, frames)
    ref_valid = (abs(ref - reference) <= .75) & (abs(ref - reference) < abs(ref - neighbor))
    real = (plateau & ref_valid & (direction * (move - ref) >= 1)
            & (direction * (moved - reference) > 0)
            & (abs(move - moved) <= .75) & (abs(move - moved) < abs(move - neighbor)))
    fake = (plateau & ref_valid & (direction * (swap - ref) >= 1)
            & (direction * (neighbor - reference) > 0)
            & (abs(swap - neighbor) <= .75) & (abs(swap - neighbor) < abs(swap - reference)))
    return real, fake


def pair_observations(p, cases):
    waves, frequency, noise = cases["reference"]
    cut, frames, t = view_geometry(p, noise)
    target, neighbor = (np.interp(frames, t, f) for f in frequency)
    moved = np.interp(frames, t, cases["move"][1][0])
    peaks, archive = {}, {}
    for kind, (inputs, _, bg) in cases.items():
        tiles = list(fixed_tiles(inputs[0] + inputs[1] + bg, p["crop_sample"]))
        assert len(tiles) == 2
        for origin, magnitude, centers, _ in tiles:
            assert magnitude.shape == (TIME_FRAMES, 256)
            np.testing.assert_array_equal(centers, frames)
            archive[f"{kind}_{origin}_mixture"] = magnitude
        grid = np.concatenate([origin + np.flatnonzero(own) for origin, _, _, own in tiles])
        spectrum = np.concatenate([mag[:, own] for _, mag, _, own in tiles], axis=1)
        np.testing.assert_array_equal(grid, np.arange(30, 500))
        peaks[kind] = read_peaks(spectrum, grid, target)
    real, fake = strict_counts(p, peaks, (target, moved, neighbor), frames)
    archive.update(centers_s=frames, reference_target_hz=target, moved_target_hz=moved,
                   neighbor_hz=neighbor, real_supported=real, fake_supported=fake)
    archive.update({f"{kind}_peak_hz": peak for kind, peak in peaks.items()})
    return archive, peaks, cut


def natural_scene(p):
    cases = load_pair(p)
    archive, peaks, cut = pair_observations(p, cases)
    waves, _, noise = cases["reference"]
    frames = archive["centers_s"]
    target = archive["reference_target_hz"]
    moved = archive["moved_target_hz"]
    neighbor = archive["neighbor_hz"]
    real, fake = archive["real_supported"], archive["fake_supported"]
    path = runner.OUTPUT / f"{p['root']}_{p['index']:02d}.npz"
    with path.open("xb") as handle:
        np.savez_compressed(handle, **archive)
    events = runner.observed_source_events(waves[0][cut] + waves[1][cut] + noise[cut], np.stack((target, neighbor)))
    plateau = target_interval(p, frames)
    samples = waves[0][cut].reshape(TIME_FRAMES, SAMPLE_RATE_HZ)[plateau]
    background = noise[cut].reshape(TIME_FRAMES, SAMPLE_RATE_HZ)[plateau]
    snr = 10 * np.log10(np.mean(samples**2) / hann_noise_power_1hz(
        background, target[plateau], SAMPLE_RATE_HZ).mean())
    return dict(parameters=p, root=p["root"], index=p["index"], direction=p["direction"],
                file=path.name, sha256=sha(path), background_sha256=runner.signature(noise),
                source_sha256={kind: [runner.signature(w, f) for w, f in zip(wav, freq)]
                               for kind, (wav, freq, _) in cases.items()},
                snr_1hz_db=float(snr), actual_anchor_spacing_hz=float(np.median(abs(target-neighbor)[
                    (frames >= 15) & (frames < 45)])),
                baseline=direction_counts(p, peaks, (target, moved, neighbor), frames),
                real_supported=int(real.sum()), fake_supported=int(fake.sum()),
                simultaneous_supported=int((real & fake).sum()), events=[e for e in events if near_event(e)])


def natural_pairs(data, output, workers):
    params = [p for root in ROOTS for index in range(48)
              if (p := parameters(root, index))["layer"] == "near"]
    assert Counter((p["root"], p["direction"]) for p in params) == {
        (root, sign): 4 for root in ROOTS for sign in (-1, 1)}
    write_json(output / "input_manifest.json", params)
    with ProcessPoolExecutor(workers, initializer=runner.initializer, initargs=(data, output)) as pool:
        rows = list(pool.map(natural_scene, params))
    row_by_cell = defaultdict(list)
    for r in rows:
        assert r["source_sha256"]["reference"][0] == r["source_sha256"]["swap"][0]
        assert r["source_sha256"]["reference"][1] == r["source_sha256"]["move"][1]
        assert abs(r["snr_1hz_db"] - r["parameters"]["weak_snr_1hz_db"]) <= 1e-6
        assert sha(output / r["file"]) == r["sha256"]
        row_by_cell[r["root"], r["direction"]].append(r)
    joint = [r for r in rows if r["real_supported"] and r["fake_supported"]]
    coverage = dict(roots=sorted({r["root"] for r in joint}), directions=sorted({r["direction"] for r in joint}))
    groups = [dict(root=root, direction=sign, total=len(group),
                   real=sum(r["real_supported"] > 0 for r in group),
                   fake=sum(r["fake_supported"] > 0 for r in group),
                   previous_joint=sum(r["baseline"]["validated_joint"] for r in group),
                   strict_joint=sum(r["real_supported"] > 0 and r["fake_supported"] > 0 for r in group),
                   simultaneous_frames=sum(r["simultaneous_supported"] for r in group))
              for (root, sign), group in sorted(row_by_cell.items())]
    visibility = stats([r["events"] for r in rows])
    write_json(output / "summary.json", dict(
        mothers=len(rows), strict_joint=len(joint), coverage=coverage, groups=groups, rows=rows,
        natural_direction_gate=len(coverage["roots"]) >= 2 and coverage["directions"] == [-1, 1],
        near_visibility=visibility, visibility_gate=(
            visibility["events"] >= 12 and visibility["mothers_with_events"] >= len(rows) // 2
            and visibility["duration_s"][2] <= 20 and visibility["short_support_fraction"][2] <= .17),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("dalian", type=Path)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = args.workspace / "results"
    staged = args.workspace / "data"
    natural = output / "natural"
    staged.mkdir()
    natural.mkdir(parents=True)
    real_recordings(args.recordings, staged, output)
    print("recording inventory and development observations written", flush=True)
    natural_pairs(args.dalian, natural, args.workers)
    print("64 frozen natural mothers audited", flush=True)


if __name__ == "__main__":
    main()
