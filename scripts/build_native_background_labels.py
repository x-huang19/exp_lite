"""Build training/validation ownership labels from the exact recorded PCM, without re-mixing."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_single_band_scale_development import publish, recording_wave, sha
from scripts.single_band_scale_train import verified_manifest
from src.data.preprocess.native_background import (
    BAND_START_HZ, BAND_STOP_HZ, FRAMES, FS, MATCH_HZ, VERSION, apply_native_overlap,
    background_spectrum, eligible_pair, native_overlap, native_support, persistent_peaks,
)


def one_block(work):
    directory, recording, rows = work
    wave = recording_wave(recording["path"], recording["start_sample"], recording["stop_sample"],
                          recording["audio_sha256"])
    wave_hash = sha256(wave.tobytes()).hexdigest()
    results = []
    for row, old_pair in rows:
        key = row["key"]
        p = row["p"] if "p" in row else row["request"]["p"]
        start = p["crop_sample"]
        expected = row.get("background_wave_sha256") or (row.get("event") or {}).get("background_sha256")
        if expected and expected != wave_hash:
            raise ValueError(f"{key}: recorded waveform differs from the original render")
        native = background_spectrum(wave[start:start + FRAMES * FS])
        support = native_support(native)
        t, bins, lo, hi = support
        stable = persistent_peaks(support)
        sustained = tuple(values[stable] for values in support)
        in_band = (bins >= BAND_START_HZ) & (bins < BAND_STOP_HZ)
        peak_counts = np.bincount(t[in_band], minlength=FRAMES)
        stats = Counter(mothers=1, background_frames=FRAMES,
                        background_frames_with_peak=int(np.count_nonzero(peak_counts)),
                        interior_frames=(FRAMES - 2), frames_with_persistent_peak=len(np.unique(t[stable & in_band])),
                        mothers_with_peak=int(peak_counts.any()))
        stamp = dict(recording=recording, crop_sample=start, views={})
        samples = {}
        example = None
        for view in row["views"]:
            kind = view["kind"]
            path = directory / view["file"]
            if sha(path) != view["sha256"]:
                raise ValueError(f"{key}: frozen {kind} view changed")
            with np.load(path, allow_pickle=False) as z:
                if (not z["native_background_unknown"] or int(z["frequency_origin_hz"]) != BAND_START_HZ or
                        not np.allclose(z["centers_s"], start / FS + np.arange(FRAMES) + .5, rtol=0, atol=1e-10)):
                    raise ValueError(f"{key}: background, crop or frequency origin mismatch")
                s = {k: z[k] for k in ("f_hz", "activity", "position_valid", "attribution_valid", "physical_id")}
                if not len(s["physical_id"]):
                    np.testing.assert_array_equal(native[:, BAND_START_HZ:BAND_STOP_HZ], z["mixture"][0])
                    stats["empty_views_verified"] += 1
                if "e_valid" in z and (old_pair is None or np.flatnonzero(z["e_valid"]).tolist() != old_pair):
                    raise ValueError(f"{key}: switch view and original paired denominator disagree")
            conflict = native_overlap(s["f_hz"], support)
            lasting = native_overlap(s["f_hz"], sustained)
            stamp["views"][kind] = dict(sha256=view["sha256"], overlap=np.packbits(conflict).tobytes().hex(),
                                        persistent_overlap=np.packbits(lasting).tobytes().hex())
            old = s["position_valid"] & s["activity"]
            lost = old & conflict
            stats.update(views=1, positive_source_frames=int(old.sum()),
                         contested_positive_source_frames=int(lost.sum()))
            if kind == "reference":
                stats.update(reference_positives=int(old.sum()), reference_contested=int(lost.sum()),
                             reference_contested_persistent=int((old & lasting).sum()),
                             reference_mothers_with_contested=int(lost.any()))
                visible = (row.get("event") or {}).get("visible", [])
                if row.get("request", {}).get("group") == "natural" and visible:
                    if len(conflict) != 2 or not old[:, visible].all():
                        raise ValueError(f"{key}: old natural weak-frame denominator changed")
                    # near_visible_kept is the two-source cohort. Weak-only eligibility loses only near_weak_overlap.
                    stats.update(near_visible=len(visible), near_visible_kept=int((~conflict[:, visible].any(0)).sum()),
                                 near_weak_overlap=int(conflict[0, visible].sum()),
                                 near_strong_overlap=int(conflict[1, visible].sum()))
                if (old & lasting).any():
                    source, time = np.argwhere(old & lasting)[0]
                    hz = float(s["f_hz"][source, time])
                    ix = np.flatnonzero(stable & (t == time) & (lo <= hz + MATCH_HZ) & (hi >= hz - MATCH_HZ))[0]
                    example = dict(key=key, recording=recording["path"], source=int(source), frame=int(time),
                                   injected_hz=hz, native_peak_hz=int(bins[ix]), native_half_power=[lo[ix], hi[ix]])
            samples[kind] = apply_native_overlap(s, conflict)
        if old_pair is not None:
            on, off = samples["reference"], samples["off"]
            if (not np.array_equal(on["f_hz"], off["f_hz"]) or
                    not np.array_equal(on["physical_id"], off["physical_id"]) or
                    list(on["physical_id"][:2]) != [0, 1]):
                raise ValueError(f"{key}: switch sources or tracks differ")
            before = start / FS + np.arange(FRAMES) + 1 <= p["onset_s"] - p["fall_s"]
            pair = eligible_pair(on, off, old_pair, before)
            stamp["pair"] = pair
            stats.update(pair_frames=len(old_pair), kept_pair_frames=len(pair["frames"]),
                         pair_mothers=int(bool(old_pair)), kept_pair_mothers=int(bool(pair["frames"])))
        results.append((key, stamp, stats, example))
    return results


def run(data, switch, audit, destination, workers):
    train_pairs = json.loads(audit.read_text())["train_pairs"]
    pairs = {r["key"]: r["supervisable_frames"] for r in train_pairs if r["supervisable_frames"]}
    supplement = switch / "supplement-manifest.json"
    switch_receipt = json.loads((switch / "supplement-result.json").read_text())
    if not switch_receipt["passed"] or switch_receipt["manifest_sha256"] != sha(supplement):
        raise ValueError("switch manifest differs from its generation receipt")
    sources = {role: (data / role, *verified_manifest(data / role)) for role in ("train", "validation")}
    sources["switch"] = switch, json.loads(supplement.read_text())["rows"], sha(supplement)
    # Supplement uses the validation recording pool. Check its isolation from training.
    def recording_ids(rows):
        return {(k, r["recording"][k]) for r in rows if r.get("recording")
                for k in ("encounter", "path", "audio_sha256")}
    if recording_ids(sources["train"][1]) & (recording_ids(sources["validation"][1]) | recording_ids(sources["switch"][1])):
        raise ValueError("recording, encounter or PCM block crosses the training/validation split")
    destination.mkdir(parents=True, exist_ok=True)
    summary = dict(version=VERSION, roles={}, off_audit_sha256=sha(audit), workers=workers)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for role, (directory, rows, digest) in sources.items():
            groups = defaultdict(list)
            for row in rows:
                rec = row.get("recording")
                if not rec:
                    continue
                pair = None
                if role == "switch":
                    pair = row["observable_frames"]
                elif role == "train":
                    pair = pairs.get(row["key"])
                block = (rec["path"], rec["encounter"], rec["start_sample"], rec["stop_sample"], rec["audio_sha256"])
                groups[block].append((row, pair))
            work = [(directory, g[0][0]["recording"], g) for g in groups.values()]
            entries, totals, examples = {}, Counter(), []
            for group in pool.map(one_block, work):
                for key, entry, stats, example in group:
                    if key in entries:
                        raise ValueError(f"duplicate mother {key}")
                    entries[key] = entry
                    totals.update(stats)
                    if example and len(examples) < 3:
                        examples.append(example)
            path = destination / (role + ".json")
            publish(path, dict(version=VERSION, role=role, manifest_sha256=digest, rows=entries,
                               off_audit_sha256=summary["off_audit_sha256"] if role == "train" else None))
            summary["roles"][role] = dict(**totals, pcm_blocks=len({block[-1] for block in groups}),
                encounters=len({e["recording"]["encounter"] for e in entries.values()}),
                source_mothers=len(rows), labels_sha256=sha(path), manifest_sha256=digest, examples=examples)
            print(role, dict(totals), flush=True)
    publish(destination / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "switch", "audit", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.data, args.switch, args.audit, args.out, args.workers)
