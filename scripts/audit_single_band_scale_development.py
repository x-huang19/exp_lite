"""Bounded, resumable CPU development audit for the single-band data scale."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

from scripts import audit_single_band_recovery_recipe as observer
from scripts.attribution_training_gate_probe import read_peaks
from scripts.audit_attribution_training_inputs import strict_counts
from scripts.single_band_recovery_recipe import near_requests, recovery_family
from scripts.weak_line_recovery_data import challenge_parameters
from scripts.weak_line_single_band import render_single_band, weak_band_powers
from src.data.preprocess.trajectory_attribution import FS, FRAMES, mixture_spectrum
from src.data.preprocess.trajectory_attribution_v2 import waveform_family_v2


ROOTS = range(26120800, 26120864)
METHOD = "same-bin-v2-neighbor-valley"
SOURCE = Path("/huangxian/cds/data/deepship")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def publish(path, value):
    payload = (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"refusing to replace a different artifact: {path}")
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def make_plan(manifest):
    if not manifest.get("passed"):
        raise ValueError("recording isolation must pass before a development plan is generated")
    records = manifest["recordings"]["train"]
    blocks = [(r, b) for r in records for b in r["blocks"]]
    if not blocks:
        raise ValueError("no verified 272 s training-side recording blocks")
    plan = []
    for block, root in enumerate(ROOTS):
        near = list(near_requests("scale_development", [root], block_offset=block))
        groups = {name: [r for r in near if r["group"] == name]
                  for name in ("natural", "visible", "merged")}
        ordered = [(r, "natural", 0) for r in groups["natural"]]
        ordered += [(groups["visible"][0], "visible", 0), (groups["merged"][0], "merged", 0)]
        ordered += [(r, "challenge", d) for r, d in zip(groups["visible"][1:] + groups["merged"][1:],
                                                         (1, -1, 1, -1))]
        assert len(ordered) == 8
        for ordinal, (request, group, direction) in enumerate(ordered):
            is_real = (block + ordinal) % 2 == 1
            if group == "challenge":
                is_real = (block + ordinal // 2) % 2 == 1
                old = request["p"]
                p = challenge_parameters("scale_development", root, old["index"], direction, METHOD)
                center_offset = p["center_hz"] - np.rint(p["center_hz"])
                p.update(center_hz=float(np.rint(old["center_hz"]) + center_offset),
                         origin=30, fixed_input_tiles=False)
                request = dict(group="challenge", original=p.copy(), p=p)
            request["line_count"] = 2
            request["extra_lines"] = []
            rec = None
            if is_real:
                record, wave_block = blocks[(block * 4 + ordinal) % len(blocks)]
                rec = dict(path=record["path"], encounter=record["encounter"],
                           start_sample=wave_block["start_sample"], stop_sample=wave_block["stop_sample"],
                           audio_sha256=wave_block["audio_sha256"])
            plan.append(dict(key=f'{root}_{request["p"]["index"]:02d}', group=group, direction=direction,
                             background="real" if is_real else "synthetic", recording=rec, request=request))
    assert len(plan) == 512 and len({row["key"] for row in plan}) == len(plan)
    totals = Counter((r["group"], r["direction"], r["background"]) for r in plan)
    expected = {("natural", 0, "real"): 64, ("natural", 0, "synthetic"): 64,
                ("visible", 0, "real"): 32, ("visible", 0, "synthetic"): 32,
                ("merged", 0, "real"): 32, ("merged", 0, "synthetic"): 32}
    for direction in (-1, 1):
        for background in ("real", "synthetic"):
            expected["challenge", direction, background] = 64
    assert totals == expected, (totals, expected)
    return plan


@lru_cache(maxsize=8)
def recording_wave(path, start, stop, expected):
    rate, audio = wavfile.read(SOURCE / path, mmap=True)
    if rate != 32000 or audio.ndim != 1 or stop-start != 272*rate:
        raise ValueError(f"invalid 272 s recording block: {path} [{start},{stop})")
    segment = np.asarray(audio[start:stop])
    if hashlib.sha256(segment.tobytes()).hexdigest() != expected:
        raise ValueError(f"recording segment digest changed: {path} [{start},{stop})")
    output = resample_poly(segment.astype(np.float32), 1, 16).astype(np.float64)
    assert len(output) == 272 * FS
    output.setflags(write=False)
    return output


def family(row):
    request = row["request"]
    p = request["p"]
    if row["group"] == "challenge":
        generator = ((kind, waves, freq, bg)
                     for kind, waves, freq, bg, _, _ in waveform_family_v2(p))
    else:
        generator = recovery_family(request)
    label, waves, tracks, original_bg = next(generator)
    assert label == "reference" and len(waves) == 2
    bg = original_bg
    gains = [1., 1.]
    if row["recording"]:
        r = row["recording"]
        bg = recording_wave(r["path"], r["start_sample"], r["stop_sample"], r["audio_sha256"])
        measured = weak_band_powers(p, waves, tracks, bg)
        if row["group"] in ("visible", "merged"):
            gains[0] = 10**((p["target_band_snr_db"] - measured["same_band_snr_db"]) / 20)
            gains[1] = gains[0] * 10**((p["neighbor_band_delta_db"] - measured["contrast_db"]) / 20)
        else:
            gain = 10**((p["weak_snr_1hz_db"] - measured["reference_snr_db"]) / 20)
            gains = [gain, gain]
    def scale(values):
        return None if values is None else [wave * gain for wave, gain in zip(values, gains)]
    result = {"reference": (scale(waves), tracks, bg)}
    measured = weak_band_powers(p, *result["reference"])
    if row["group"] in ("visible", "merged"):
        np.testing.assert_allclose([measured["same_band_snr_db"], measured["contrast_db"]],
                                   [p["target_band_snr_db"], p["neighbor_band_delta_db"]], atol=1e-8)
    else:
        np.testing.assert_allclose(measured["reference_snr_db"], p["weak_snr_1hz_db"], atol=1e-8)
    if row["group"] == "challenge":
        for name, changed, frequency, _ in generator:
            if name in ("move", "swap"):
                result[name] = (scale(changed), frequency, bg)
        if set(result) != {"reference", "move", "swap"}:
            raise ValueError("challenge family did not supply its three conditions")
    return result, gains


def observe(row, cases, output):
    request = row["request"]
    # The established observer generates a reference internally. Supplying
    # the frozen reference here leaves all visibility and event rules intact.
    old_family, old_background = observer.recovery_family, observer.single_band_family
    try:
        observer.recovery_family = lambda unused: iter([("reference", *cases["reference"])])
        observer.single_band_family = lambda unused: iter([("reference", *cases["reference"])])
        return observer.audit(request, output, None)
    finally:
        observer.recovery_family, observer.single_band_family = old_family, old_background


def challenge(row, cases, sample):
    p = row["request"]["p"]
    if cases["move"][0] is None:
        return dict(passed=False, reason="move_crosses_neighbor", matched_frames=[], common_before=[], common_after=[])
    ref, move, swap = (cases[name] for name in ("reference", "move", "swap"))
    assert ref[2] is move[2] is swap[2]
    np.testing.assert_array_equal(ref[0][0], swap[0][0])
    np.testing.assert_array_equal(ref[0][1], move[0][1])
    np.testing.assert_array_equal(ref[1][0], swap[1][0])
    np.testing.assert_array_equal(ref[1][1], move[1][1])
    views = {name: render_single_band(p, *case) for name, case in cases.items()}
    frames, truth = views["reference"]["centers_s"], views["reference"]["f_hz"]
    peaks = {name: read_peaks(view["mixture"][0], np.arange(30, 286), truth[0])
             for name, view in views.items()}
    supported = strict_counts(p, peaks, (truth[0], views["move"]["f_hz"][0], truth[1]), frames)
    real, fake = supported
    delta = p["direction"]
    equal = (peaks["move"] - peaks["reference"] == delta) & (peaks["swap"] - peaks["reference"] == delta)
    plateau = (frames >= p["onset_s"]) & (frames < p["onset_s"] + p["duration_s"])
    powers = weak_band_powers(p, *ref)
    eligible = (np.asarray(powers["frame_gap_hz"]) >= 1.5) & (np.asarray(powers["frame_gap_hz"]) < 3.)
    eligible &= np.asarray(powers["frame_contrast_db"]) > 0
    allowed = np.zeros(FRAMES, dtype=bool)
    allowed[plateau] = eligible
    hits = np.flatnonzero(real & fake & equal)
    strict_hits = np.flatnonzero(real & fake & equal & allowed)
    common = np.logical_and.reduce([view["attribution_valid"][:2].all(axis=0) for view in views.values()])
    start = min(p["onset_s"], p["move_onset_s"]) - p["fall_s"]
    end = max(p["onset_s"], p["move_onset_s"], p["swap_onset_s"]) + max(
        p["duration_s"] + 2, p["move_duration_s"]) + max(p["rise_s"], p["neighbor_rise_s"])
    before, after = np.flatnonzero(common & (frames < start)), np.flatnonzero(common & (frames >= end))
    anchor_ok = len(before) >= 2 and len(after) >= 2
    reason = "accepted" if hits.size and anchor_ok else ("no_same_bin_frame" if not hits.size else "missing_common_anchors")
    return dict(passed=bool(hits.size and anchor_ok), reason=reason, matched_frames=hits.tolist(),
                gap_and_stronger_neighbor_frames=strict_hits.tolist(),
                common_before=before[-2:].tolist(), common_after=after[:2].tolist(),
                true_supported=int(real.sum()), false_supported=int(fake.sum()),
                eligible_plateau_frames=int(eligible.sum()))


def one(row, out):
    path = out / "rows" / (row["key"] + ".json")
    if path.exists():
        result = json.loads(path.read_text())
        if result["plan_row"] != row:
            raise ValueError(f"saved result does not match frozen request: {path}")
        sample = out / result["sample_file"]
        if not sample.is_file() or sha(sample) != result["sample_sha256"]:
            raise ValueError(f"saved sample does not match completed result: {sample}")
        return result
    frozen_row = deepcopy(row)
    cases, gains = family(row)
    p = row["request"]["p"]
    if row["recording"]:
        p["recording"] = row["recording"]["encounter"]
    sample_root = out / "samples" / row["key"]
    sample_root.mkdir(exist_ok=True)
    attempt = 0
    while True:
        sample_dir = sample_root / f"attempt-{attempt:03d}"
        try:
            sample_dir.mkdir()
            break
        except FileExistsError:
            attempt += 1
    actual = observe(row, cases, sample_dir)
    sample_path = sample_dir / (row["key"] + ".npz")
    with np.load(sample_path, allow_pickle=False) as sample:
        if row["recording"]:
            assert sample["native_background_unknown"] and not sample["valid"].all()
    status = dict(visible=bool(actual.get("visible")), recovered=bool(actual.get("recovered_eligible")))
    if row["group"] == "challenge":
        status["challenge"] = challenge(row, cases, actual)
    result = dict(plan_row=frozen_row, calibration_gains=gains, observation=actual, status=status,
                  sample_file=str(sample_path.relative_to(out)), sample_sha256=sha(sample_path))
    publish(path, result)
    return result


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["plan_row"]["group"], row["plan_row"]["direction"], row["plan_row"]["background"])
        groups[key].append(row)
    out = {}
    for key, group in sorted(groups.items()):
        reasons = Counter(r["status"]["challenge"]["reason"] for r in group if "challenge" in r["status"])
        reasons.update(no_visible=int(sum(not r["status"]["visible"] for r in group)),
                       no_recovered=int(sum(not r["status"]["recovered"] for r in group)))
        recordings = {r["plan_row"]["recording"]["encounter"] for r in group if r["plan_row"]["recording"]}
        blocks = {(r["plan_row"]["recording"]["path"], r["plan_row"]["recording"]["start_sample"])
                  for r in group if r["plan_row"]["recording"]}
        out["/".join(map(str, key))] = dict(requested=len(group),
             visible_mothers=sum(r["status"]["visible"] for r in group),
             recovered_mothers=sum(r["status"]["recovered"] for r in group),
             challenge_mothers=sum(r["status"].get("challenge", {}).get("passed", False) for r in group),
             visible_frames=sum(len(r["observation"].get("visible", [])) for r in group),
             eligible_frames=sum(len(r["observation"].get("eligible", [])) for r in group),
             failure_reasons=dict(reasons), recordings=len(recordings),
             nonoverlap_272s_blocks=len(blocks), distinct_recording_seconds=272*len(blocks))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    plan = make_plan(manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rows").mkdir(exist_ok=True)
    (args.out / "samples").mkdir(exist_ok=True)
    publish(args.out / "plan.json", dict(manifest_sha256=sha(args.manifest), requests=plan))
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        futures = {pool.submit(one, row, args.out): row["key"] for row in plan}
        for index, future in enumerate(as_completed(futures), start=1):
            future.result()
            if index % 16 == 0:
                print(f"{index}/{len(plan)} complete", flush=True)
    rows = [json.loads((args.out / "rows" / (row["key"] + ".json")).read_text()) for row in plan]
    publish(args.out / "summary.json", dict(plan_sha256=sha(args.out / "plan.json"), groups=summarize(rows)))
    print(json.dumps(summarize(rows), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
