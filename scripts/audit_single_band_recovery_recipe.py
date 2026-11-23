"""Count visible weak frames and anchored merged events on the original background."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
import torch

from scripts.audit_measured_tonal_attribution import GRID, power_frames, side_floor
from scripts.single_band_recovery_recipe import near_requests, recovery_family, render_condition, scene_requests
from scripts.weak_line_single_band import single_band_family, weak_band_powers
from src.data.preprocess.trajectory_attribution import FRAMES, FS


def peak_groups(row, pair):
    """Count bright local peaks separated by a 3 dB valley in the truth interval."""
    low, high = sorted(pair)
    peaks = find_peaks(row)[0]
    peaks = peaks[(GRID[peaks] >= low - .75) & (GRID[peaks] <= high + .75)]
    floor = side_floor(row[None], (low + high) / 2)[0]
    bright = peaks[row[peaks] >= 10 * floor]
    if not len(bright):
        return 0
    return 1 + sum(min(row[a], row[b]) >= 10 ** .3 * row[a:b+1].min()
                   for a, b in zip(bright, bright[1:]))


def audit(request, out, old_dir):
    p = request["p"]
    key = f'{p["root"]}_{p["index"]:02d}'
    cached = old_dir / (key + ".npz") if old_dir else None
    if cached and cached.exists():
        with np.load(cached) as a:
            waves, tracks, bg = (a[name] for name in
                                 ("component_waveforms", "source_trajectories_hz", "background_waveform"))
            sample = {k: a[k] for k in ("f_hz", "centers_s", "activity", "position_valid",
                                         "attribution_valid", "clean_position_valid")}
    else:
        _, waves, tracks, bg = next(recovery_family(request))
        sample = render_condition(request, "reference", waves, tracks, bg, check_clean=True)
    if not old_dir:
        original_bg = next(single_band_family(request["original"]))[-1]
        np.testing.assert_array_equal(bg, original_bg)
        assert len(waves) == request.get("line_count", 2)
        assert sample["h"].shape == sample["q"].shape == (len(waves), FRAMES, 17)
        np.testing.assert_array_equal(sample["physical_id"], np.arange(len(waves)))
        np.savez_compressed(out / (key + ".npz"), **sample)
    metadata = dict(key=key, group=request.get("request_group", request["group"]), background=p["recipe"],
                    line_count=len(waves), background_sha256=hashlib.sha256(bg.tobytes()).hexdigest())
    if len(waves) < 2:
        return dict(metadata, visible_frames=int(sample["position_valid"].sum()))
    stats = weak_band_powers(p, list(waves), tracks, bg)
    if request["group"] in ("visible", "merged"):
        np.testing.assert_allclose([stats["same_band_snr_db"], stats["contrast_db"]],
                                   [p["target_band_snr_db"], p["neighbor_band_delta_db"]], atol=1e-8)
    time = sample["centers_s"]
    plateau = np.flatnonzero((time >= p["onset_s"]) & (time < p["onset_s"] + p["duration_s"]))
    active = sample["activity"][:2].all(axis=0)
    gap = np.asarray(stats["frame_gap_hz"])
    eligible = active[plateau] & (gap >= 1.5) & (gap < 3.) & (np.asarray(stats["frame_contrast_db"]) > 0)
    mixture_valid = sample["position_valid"][:2].all(axis=0)
    visible = eligible & mixture_valid[plateau] & sample["clean_position_valid"][:2, plateau].all(axis=0)
    mixed_wave = np.sum(waves, axis=0) + bg
    cut = mixed_wave[p["crop_sample"]:p["crop_sample"] + FRAMES * FS].reshape(FRAMES, FS)
    power = power_frames(cut[plateau].ravel())
    groups = np.array([peak_groups(row, sample["f_hz"][:2, i]) for row, i in zip(power, plateau)])
    merged = eligible & ~mixture_valid[plateau] & (groups == 1)
    # Save localizable flank counts separately so a missing flank remains identifiable.
    before = np.flatnonzero(mixture_valid & (time < p["onset_s"] - p["fall_s"]))[-2:]
    end = p["onset_s"] + p["duration_s"] + p["rise_s"]
    after = np.flatnonzero(mixture_valid & (time >= end))[:2]
    anchored = len(before) == 2 and len(after) == 2
    if anchored:
        assert sample["attribution_valid"][:2, np.r_[before, after]].all()
    return dict(metadata, stats=stats,
                background_rms=float(np.sqrt(np.mean(bg**2))), cached_wave=bool(cached and cached.exists()),
                plateau=plateau.tolist(), eligible=plateau[eligible].tolist(), visible=plateau[visible].tolist(),
                merged=plateau[merged].tolist(), below_floor=plateau[eligible & (groups == 0)].tolist(),
                multiple_peaks_invalid=plateau[eligible & (groups >= 2) & ~mixture_valid[plateau]].tolist(),
                before=before.tolist(), after=after.tolist(), recovered_eligible=bool(merged.any() and anchored))


def counts(rows):
    return dict(mothers=len(rows), F=sum(len(r["eligible"]) for r in rows),
                V=sum(len(r["visible"]) for r in rows), E=sum(bool(r["eligible"]) for r in rows),
                V_mothers=sum(bool(r["visible"]) for r in rows), R=sum(r["recovered_eligible"] for r in rows),
                overlap_mothers=sum(bool(r["visible"]) and r["recovered_eligible"] for r in rows))


def summarize(rows, plan, old_dir=None):
    all_rows = rows
    rows = [r for r in all_rows if r.get("line_count", 2) >= 2]
    report = counts(rows)
    report["all_mothers"] = len(all_rows)
    report["source_counts"] = dict(Counter(r.get("line_count", 2) for r in all_rows))
    report["near_by_line_count"] = {n: counts([r for r in rows if r.get("line_count", 2) == n])
                                    for n in sorted({r.get("line_count", 2) for r in rows})}
    if old_dir:
        original = json.loads((old_dir / "control-audit-by-realized-gap.json").read_text())["rows"]
        expected = {r["key"]: (r["actual_near_frames"], r["actual_near_before"]) for r in original}
        assert expected == {r["key"]: (len(r["eligible"]), len(r["visible"])) for r in rows}
    report["by_group"] = {g: counts([r for r in rows if r["group"] == g]) for g in sorted({r["group"] for r in rows})}
    report["by_background"] = {g: counts([r for r in rows if r["background"] == g])
                               for g in sorted({r["background"] for r in rows})}
    report["mode_am_cells"] = dict(Counter(r["p"]["frequency_mode"] + "/" + r["p"]["am_grade"] for r in plan
                                          if r.get("line_count", 2) >= 2))
    report["passed"] = len(rows) == 32 and report["V"] >= 24 and report["V_mothers"] >= 8 and report["R"] >= 8
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("baseline", "development", "preflight", "variable-count"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--old-dir", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if (args.stage == "baseline") != bool(args.old_dir):
        parser.error("supply the historical preflight directory only for baseline")
    if args.old_dir:
        old = json.loads((args.old_dir / "preflight-plan.json").read_text())
        plan = [dict(p=r["p"], original=r["p"], group="natural", request_group=r["group"]) for r in old
                if r["group"] in ("natural", "coverage")]
    elif args.stage == "variable-count":
        plan = list(scene_requests("count_preflight", range(26112311, 26112315)))
    else:
        first = 26112101 if args.stage == "development" else 26112111
        plan = list(near_requests(args.stage + "_synthetic", range(first, first + 4)))
    args.out.mkdir(exist_ok=False)
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2))
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = list(pool.map(partial(audit, out=args.out, old_dir=args.old_dir), plan))
    (args.out / "events.json").write_text(json.dumps(rows, allow_nan=False))
    report = summarize(rows, plan, args.old_dir)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    if args.stage != "baseline" and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
