"""Freeze and audit a paired crowding challenge on the existing single-band generator."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from scripts.audit_single_band_scale_development import publish, sha
from scripts.single_band_recovery_recipe import near_requests
from scripts.trajectory_attribution_v2 import signature
from scripts.weak_line_recovery_data import rng
from scripts.weak_line_single_band import (
    _plateau, render_single_band, single_band_family, weak_band_powers,
)
from src.data.preprocess.spec_augment import hann_noise_power_1hz
from src.data.preprocess.trajectory_attribution import FRAMES, FS
from src.data.preprocess.trajectory_attribution_v2 import _amplitude, _frequency, _wave, event_weight


VERSION = "single-band-joint-crowding-v1"
VIEWS = ("sparse", "far", "near")
MIN_FRAMES = 24
MIN_MOTHERS = 8
TOLERANCE_HZ = .75


def read(path):
    return json.loads(path.read_text())


def far_offsets(draw, line_count):
    return [(-1 if i % 2 else 1) * (24 + 12 * (i // 2) + draw.uniform(-1, 1))
            for i in range(line_count - 2)]


def make_plan():
    rows = []
    counts = rng(26137000, 0, 70)
    sizes = [
        *counts.permutation(np.resize(np.arange(5, 10), 48)),
        *counts.permutation(np.tile(np.arange(10, 18), 2)),
    ]
    for index, root in enumerate(range(26137000, 26137064)):
        group = ("natural", "visible")[index % 2]
        options = [r for r in near_requests(VERSION, [root], block_offset=index)
                   if r["group"] == group]
        draw = rng(root, 0, 71)
        p = dict(options[int(draw.integers(len(options)))]["p"], off_example=True,
                 recipe=("white", "colored", "nonstationary")[index % 3])
        high = index >= 48
        line_count = int(sizes[index])
        # Alternate flanks with ample room for each source's label support.
        offsets = far_offsets(draw, line_count)
        close = (index // 2) % 2 == 0
        near = float(-p["side"] * (draw.uniform(1.25, 2.3) if close else draw.uniform(2.5, 5.0)))
        extent = [0, p["side"] * p["spacing_hz"], near, *offsets]
        p["center_hz"] = float(draw.uniform(40 - min(extent), 275 - max(extent)))
        # A common desired scale using the actual line power and background
        # power inside the same Hann-analysed, target-centred 1 Hz band.
        snr = p.get("target_band_snr_db", p["weak_snr_1hz_db"])
        contrast = (p["neighbor_band_delta_db"] if group == "visible" else float(draw.uniform(3, 12)))
        rows.append(dict(key=f'{root}_{p["index"]:02d}', p=p, core=group,
                         tier="10-17" if high else "5-9", near_gap="tight" if close else "moderate",
                         line_count=line_count, offsets_hz=offsets, near_offset_hz=near,
                         target_snr_db=snr, target_contrast_db=contrast))
    return dict(version=VERSION, frequency_hz=[30, 285], shape=[256, 256], step_s=1,
                grid_hz=1, max_sources=32, views=VIEWS, total_mothers=len(rows),
                minimum_joint_frames=MIN_FRAMES, minimum_joint_mothers=MIN_MOTHERS,
                source_split="synthetic paired development challenge", rows=rows)


def paired_core(row, paired_kind):
    p = row["p"]
    family = single_band_family(p)
    _, waves, tracks, bg = next(family)
    changed, shifted, background = next((w, f, b) for kind, w, f, b in family if kind == paired_kind)
    assert len(waves) == 2 and background is bg and all(a is b for a, b in zip(tracks, shifted))
    powers = weak_band_powers(p, waves, tracks, bg)
    gain = 10**((row["target_snr_db"] - powers["same_band_snr_db"]) / 20)
    strong_gain = gain * 10**((row["target_contrast_db"] - powers["contrast_db"]) / 20)
    reference = [waves[0] * gain, waves[1] * strong_gain]
    pair = [ref if old is new else new * scale
            for ref, old, new, scale in zip(reference, waves, changed, (gain, strong_gain))]
    return reference, pair, tracks, bg


def companion_waveforms(row, bg):
    p = row["p"]
    time = (np.arange(len(bg)) + .5) / FS
    _, plateau = _plateau(p)
    frame_times = plateau[:, 0] / FS + .5
    event = event_weight(time, p["onset_s"], p["duration_s"], p["fall_s"], p["rise_s"])
    far_wave, far_hz = [], []
    for i, offset in enumerate(row["offsets_hz"]):
        draw = rng(p["root"], p["index"], 72+i)
        drift = _frequency(time, draw, "steady" if i % 3 == 0 else p["frequency_mode"], .65)
        track = p["center_hz"] + offset + drift
        amp = _amplitude(time, draw, event, draw.uniform(0, 4))
        phase = draw.uniform(0, 2*np.pi)
        component = _wave(amp, track, phase)
        centers = np.interp(frame_times, time, track)
        noise = hann_noise_power_1hz(bg[plateau], centers, FS).mean()
        power = hann_noise_power_1hz(component[plateau], centers, FS).mean()
        db = draw.uniform(6, 13) if i == 0 else draw.uniform(10, 18)
        scale = np.sqrt(noise / power * 10**(db / 10))
        far_wave.append(component * scale)
        far_hz.append(track)
        if i == 0 and "near_offset_hz" in row:
            near_hz = p["center_hz"] + row["near_offset_hz"] + drift
            near_wave = _wave(amp, near_hz, phase) * scale
            moved_amplitude_sha = signature(amp * scale)
    near = (near_wave, near_hz, moved_amplitude_sha) if "near_offset_hz" in row else None
    return far_wave, far_hz, near


def waveform_views(row):
    sparse, off, tracks, bg = paired_core(row, "off")
    assert off[1] is sparse[1]
    far_wave, far_hz, (near_wave, near_hz, moved_amplitude_sha) = companion_waveforms(row, bg)
    versions = dict(sparse=(sparse, tracks), far=(sparse + far_wave, tracks + far_hz),
                    near=(sparse + [near_wave] + far_wave[1:], tracks + [near_hz] + far_hz[1:]))
    return versions, off[0], bg, moved_amplitude_sha


def audit_views(samples, p):
    """Fix denominators before evaluating any model outputs."""
    on, off = zip(*samples)
    centers = on[0]["centers_s"]
    active = [s["activity"] & s["position_valid"] for s in on]
    closed = [s["activity"] & s["position_valid"] for s in off]
    physical = on[0]["activity"][0] & ~off[0]["activity"][0]
    weak_hz = on[0]["f_hz"][0]
    for a, b in samples:
        np.testing.assert_array_equal(a["activity"][1:], b["activity"][1:])
        np.testing.assert_array_equal(a["f_hz"], b["f_hz"])
        np.testing.assert_array_equal(a["activity"][0] & ~b["activity"][0], physical)
    def weak_lane_clear(sample):
        low, high = sample["position_interval_hz"].transpose(2, 0, 1)
        unresolved = (sample["activity"] & ~sample["position_valid"])[1:]
        return ~((low[1:] <= weak_hz + TOLERANCE_HZ)
                 & (high[1:] >= weak_hz - TOLERANCE_HZ) & unresolved).any(axis=0)
    present = [a[:2].all(axis=0) for a in active]
    observable = [physical & a & b[1] & weak_lane_clear(s)
                  for a, b, s in zip(present, closed, off)]
    ref = np.logical_and.reduce(present)
    before = ref & (centers < p["onset_s"]-p["fall_s"])
    after = ref & (centers >= p["onset_s"]+p["duration_s"]+p["rise_s"])
    common = np.logical_and.reduce(observable)
    if before.sum() < 2 or after.sum() < 2:
        common[:] = False
    return dict(physical=np.flatnonzero(physical).tolist(),
                available={name: np.flatnonzero(mask).tolist() for name, mask in zip(VIEWS, observable)},
                common=np.flatnonzero(common).tolist(),
                anchors=[int(before.sum()), int(after.sum())],
                active_hist={name: dict(Counter(s["activity"].sum(axis=0).tolist())) for name, s in zip(VIEWS, on)},
                localizable_hist={name: dict(Counter(mask.sum(axis=0).tolist())) for name, mask in zip(VIEWS, active)},
                third_gap_hz={name: np.min(abs(s["f_hz"][2:] - weak_hz), axis=0)[physical].tolist()
                              for name, s in zip(VIEWS[1:], on[1:])})


def produce(job):
    directory, row = job
    p, key = row["p"], row["key"]
    versions, closed, bg, moved_amplitude = waveform_views(row)
    sparse, far, near = [versions[name] for name in VIEWS]
    assert len(far[0]) == len(near[0]) == row["line_count"] <= 32
    for i in [0, 1, *range(3, row["line_count"])]:
        assert far[0][i] is near[0][i] and far[1][i] is near[1][i]
    assert all(a is b for a, b in zip(sparse[0], far[0]))
    powers, samples, views = {}, [], []
    for name, (waves, hz) in versions.items():
        powers[name] = weak_band_powers(p, waves, hz, bg)
        sample_pair = []
        for state, signal in (("on", waves), ("off", [closed, *waves[1:]])):
            sample = render_single_band(p, signal, hz, bg, check_clean=True, joint=True)
            assert sample["mixture"].shape == (1, FRAMES, 256) and np.isfinite(sample["mixture"]).all()
            peaks = sample["mixture_peak_hz"]
            for col in peaks.T:
                exact = col[np.isfinite(col)]
                assert len(exact) == len(np.unique(exact))
            assert np.array_equal(np.isfinite(peaks), sample["position_valid"])
            assert not (sample["position_valid"] & ~sample["activity"]).any()
            path = directory / f"{key}_{name}_{state}.npz"
            with path.open("xb") as handle:
                np.savez_compressed(handle, **sample)
            sample_pair.append(sample)
            views.append(dict(kind=name, state=state, file=path.name, sha256=sha(path)))
        samples.append(sample_pair)
    for value in powers.values():
        np.testing.assert_allclose([value["same_band_snr_db"], value["contrast_db"]],
                                   [row["target_snr_db"], row["target_contrast_db"]], atol=1e-8, rtol=0)
    audit = audit_views(samples, p)
    _, plateau = _plateau(p)
    assert np.array_equal(closed[plateau][np.all(closed[plateau] == 0, axis=1)],
                          np.zeros((len(audit["physical"]), FS)))
    identity = dict(background=signature(bg), sparse_on=signature(*sparse[0]), weak_off=signature(closed),
                    moved_amplitude=moved_amplitude, far_tracks=signature(*far[1]), near_tracks=signature(*near[1]))
    return dict(**{k: row[k] for k in ("key", "core", "tier", "near_gap", "line_count")},
                background=p["recipe"], identity=identity, powers=powers, views=views, **audit)


def generate(out, workers):
    plan_path = out / "plan.json"
    plan = read(plan_path)
    if plan != read_contract():
        raise ValueError("frozen crowding plan differs from the registered recipe")
    directory = out / "data"
    directory.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for row in pool.map(produce, ((directory, row) for row in plan["rows"])):
            rows.append(row)
            print(row["key"], row["line_count"], len(row["physical"]), len(row["common"]), flush=True)
    gates = {}
    for name in ("5-9", "10-17"):
        group = [row for row in rows if row["tier"] == name]
        frames = sum(len(r["common"]) for r in group)
        mothers = sum(bool(r["common"]) for r in group)
        gates[name] = dict(mothers=mothers, frames=frames, passed=frames >= MIN_FRAMES and mothers >= MIN_MOTHERS)
    publish(out / "manifest.json", dict(version=VERSION, plan_sha256=sha(plan_path), rows=rows,
                                        gates=gates, passed=gates["5-9"]["passed"]))
    print("data gate", gates, flush=True)


def read_contract():
    plan = make_plan()
    plan["views"] = list(VIEWS)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "generate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "plan":
        publish(args.out / "plan.json", read_contract())
    else:
        generate(args.out, args.workers)


if __name__ == "__main__":
    main()
