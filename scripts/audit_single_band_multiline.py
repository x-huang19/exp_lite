"""Audit paired 2–6 line scenes and replay the frozen frame scores on CPU."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from scripts import single_band_frame_detection as scoring
from scripts.audit_single_band_scale_development import publish, sha
from scripts.single_band_paper_evaluate import read
from scripts.single_band_recovery_recipe import near_requests, recovery_family, render_condition, secondary_lines
from scripts.trajectory_attribution_v2 import signature
from scripts.weak_line_single_band import BAND_START_HZ, BAND_STOP_HZ, weak_band_powers
from src.data.preprocess.spec_augment import hann_noise_power_1hz
from src.data.preprocess.trajectory_attribution import FRAMES, FS


ROOTS = range(26126001, 26126017)
LINE_COUNTS = (2, 3, 4, 5, 6)
BACKGROUNDS = ("white", "colored", "nonstationary")
PER_BACKGROUND = 8
MIN_COMMON_WEAK_FRAMES = 24
MIN_COMMON_WEAK_MOTHERS = 8


def make_plan(run, roots=ROOTS):
    frozen = {split: sha(run / "data" / split / "manifest.json")
              for split in ("train", "validation", "test")}
    for split in frozen:
        records = read(run / "data" / split / "manifest.json")
        if any(r["request"]["p"]["root"] in roots for r in records):
            raise ValueError(f"multiline seed range overlaps {split}")
    counts = Counter()
    requests = []
    for request in near_requests("multiline_development", roots):
        p = request["p"]
        recipe = p["recipe"]
        if request["group"] != "visible" or counts[recipe] >= PER_BACKGROUND:
            continue
        counts[recipe] += 1
        extras = secondary_lines(p, LINE_COUNTS[-1] - 2)
        for extra in extras:
            # Map the original ±6 dB amplitude draw to a 12–16 dB SNR
            # range for the separated, deliberately observable additions.
            extra["target_1hz_snr_db"] = float(14. + 20 * np.log10(extra["amplitude"] / .3) / 3)
        requests.append(dict(request, line_count=LINE_COUNTS[-1], extra_lines=extras))
    if counts != {name: PER_BACKGROUND for name in BACKGROUNDS}:
        raise ValueError(f"incomplete background quota: {counts}")
    return dict(roots=list(roots), line_counts=list(LINE_COUNTS), requests=requests,
                frozen_manifest_sha256=frozen, min_common_weak_frames=MIN_COMMON_WEAK_FRAMES,
                min_common_weak_mothers=MIN_COMMON_WEAK_MOTHERS,
                band_hz=[BAND_START_HZ, BAND_STOP_HZ-1])


def audit_mother(request, out):
    p = request["p"]
    key = f'{p["root"]}_{p["index"]:02d}'
    kind, waves, tracks, bg = next(recovery_family(request))
    if kind != "reference" or len(waves) != LINE_COUNTS[-1]:
        raise ValueError("expected a six-component reference family")
    cut = slice(p["crop_sample"], p["crop_sample"] + FRAMES * FS)
    extras = []
    for i, extra in enumerate(request["extra_lines"], start=2):
        center = np.full(FRAMES, extra["hz"])
        noise = hann_noise_power_1hz(bg[cut].reshape(FRAMES, FS), center, FS).mean()
        clean = hann_noise_power_1hz(waves[i][cut].reshape(FRAMES, FS), center, FS).mean()
        original_db = float(10 * np.log10(clean / noise))
        target_db = extra["target_1hz_snr_db"]
        gain = float(10 ** ((target_db - original_db) / 20))
        waves[i] = waves[i] * gain
        measured = hann_noise_power_1hz(waves[i][cut].reshape(FRAMES, FS), center, FS).mean()
        actual_db = float(10 * np.log10(measured / noise))
        np.testing.assert_allclose(actual_db, target_db, rtol=0, atol=1e-8)
        extras.append(dict(hz=extra["hz"], original_1hz_snr_db=original_db,
                           target_1hz_snr_db=target_db, actual_1hz_snr_db=actual_db, gain=gain))
    extra_min_gap = min(float(np.min(abs(tracks[i] - tracks[j])))
                        for i, j in combinations(range(len(tracks)), 2) if j >= 2)
    if extra_min_gap < 12.:
        raise ValueError(f"added lines enter an existing line's local band: {key}")
    background_sha = signature(bg)
    component_sha = [signature(w, f) for w, f in zip(waves, tracks)]
    baseline = None
    views = []
    common = np.ones(FRAMES, dtype=bool)
    for count in LINE_COUNTS:
        components, frequency = waves[:count], tracks[:count]
        request_view = dict(request, line_count=count, extra_lines=request["extra_lines"][:count-2])
        sample = render_condition(request_view, kind, components, frequency, bg, check_clean=True)
        if (sample["mixture"].shape != (1, FRAMES, 256)
                or not np.isfinite(sample["mixture"]).all()
                or sample["frequency_origin_hz"] != BAND_START_HZ):
            raise ValueError(f"wrong input grid at {key}/{count}")
        np.testing.assert_allclose(np.diff(sample["centers_s"]), 1., rtol=0, atol=1e-12)
        np.testing.assert_array_equal(sample["physical_id"], np.arange(count))
        np.testing.assert_array_equal(sample["h"].shape, (count, FRAMES, 17))
        if signature(bg) != background_sha or [signature(w, f) for w, f in zip(components, frequency)] != component_sha[:count]:
            raise ValueError(f"waveform changed after adding lines at {key}/{count}")
        stats = weak_band_powers(p, components, frequency, bg)
        np.testing.assert_allclose([stats["same_band_snr_db"], stats["contrast_db"]],
                                   [p["target_band_snr_db"], p["neighbor_band_delta_db"]], rtol=0, atol=1e-8)
        invariant = ("target_frame_power", "target_1hz_power", "background_1hz_power",
                     "same_band_snr_db", "contrast_db", "frame_gap_hz", "frame_contrast_db")
        source_keys = ("f_hz", "activity", "h", "q", "band_start_hz", "shape_valid")
        if baseline is None:
            baseline = (stats, sample)
        else:
            if any(stats[k] != baseline[0][k] for k in invariant):
                raise ValueError(f"weak/neighbor/background measurement changed at {key}/{count}")
            for field in source_keys:
                np.testing.assert_array_equal(sample[field][:count-1], baseline[1][field])
            baseline = (baseline[0], sample)
        plateau = np.flatnonzero((sample["centers_s"] >= p["onset_s"])
                                 & (sample["centers_s"] < p["onset_s"] + p["duration_s"]))
        gap = np.asarray(stats["frame_gap_hz"])
        eligible = plateau[(gap >= 1.5) & (gap < 3.) & (np.asarray(stats["frame_contrast_db"]) > 0)
                           & sample["activity"][:2, plateau].all(axis=0)]
        mixed = sample["activity"] & sample["position_valid"]
        clean = sample["activity"] & sample["clean_position_valid"]
        weak = eligible[(mixed[:2] & clean[:2]).all(axis=0)[eligible]]
        all_individually_resolved = (mixed & clean).all(axis=0)
        weak_all = weak[all_individually_resolved[weak]]
        keep = np.zeros(FRAMES, dtype=bool)
        keep[weak_all] = True
        common &= keep
        occupied = [np.unique(np.rint(frame), return_counts=True)[1]
                    for frame in (sample["f_hz"][mixed[:, t], t] for t in range(FRAMES))]
        collisions = sum(bool((bins > 1).any()) for bins in occupied)

        # Truth-centred candidates test only scoring and the four-output ceiling.
        hz = np.where(mixed, sample["f_hz"], np.nan)
        record = dict(key=key, background="synthetic", request=request_view)
        oracle = scoring.score_scene(scoring.prepare(record, sample, hz, np.ones_like(hz)), .5)
        capped = scoring.score_scene(scoring.prepare(record, sample, hz[:4], np.ones_like(hz[:4])), .5)
        if (oracle["hit"] != int(mixed.sum()) or oracle["fp"] or oracle["duplicates"]
                or capped["hit"] != int(mixed[:4].sum()) or capped["fp"] or capped["duplicates"]):
            raise ValueError(f"truth-centred candidate check failed at {key}/{count}")
        path = out / "views" / f"{key}_{count}.npz"
        with path.open("xb") as handle:
            np.savez_compressed(handle, **sample)
        views.append(dict(count=count, file=str(path.relative_to(out)), sha256=sha(path),
                          eligible_weak_frames=eligible.tolist(), weak_visible_frames=weak.tolist(),
                          all_lines_visible_weak_frames=weak_all.tolist(),
                          all_lines_visible_frames=int(all_individually_resolved.sum()),
                          gt_count_histogram=np.bincount(mixed.sum(axis=0), minlength=count+1).tolist(),
                          above_four_frames=int(((mixed & clean).sum(axis=0) > 4).sum()),
                          same_grid_collision_frames=collisions,
                          max_peak_error_hz=float(abs(sample["mixture_peak_hz"][mixed] -
                                                      sample["f_hz"][mixed]).max(initial=0.)),
                          same_band_snr_db=stats["same_band_snr_db"],
                          same_band_sinr_db=stats["same_band_sinr_db"],
                          gap_hz=stats["gap_hz"], contrast_db=stats["contrast_db"],
                          truth_oracle=oracle, first_four_oracle=capped))
    return dict(key=key, recipe=p["recipe"], background_sha256=background_sha,
                component_sha256=component_sha, extra_min_gap_hz=extra_min_gap, additions=extras,
                common_all_lines_visible_weak_frames=np.flatnonzero(common).tolist(), views=views)


def audit_data(base, out, workers, roots=ROOTS):
    started = monotonic()
    run = base / "weak-line-data-scale-formal-20261120a"
    plan = make_plan(run, roots)
    (out / "views").mkdir()
    publish(out / "plan.json", plan)
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = list(pool.map(partial(audit_mother, out=out), plan["requests"]))
    if len({row["background_sha256"] for row in rows}) != len(rows):
        raise ValueError("different mothers reuse one background waveform")
    summary = {}
    for name in ("all", *BACKGROUNDS):
        group = [r for r in rows if name in ("all", r["recipe"])]
        common = [r["common_all_lines_visible_weak_frames"] for r in group]
        tiers = {}
        for i, count in enumerate(LINE_COUNTS):
            views = [r["views"][i] for r in group]
            tiers[str(count)] = dict(
                eligible_weak_frames=sum(len(v["eligible_weak_frames"]) for v in views),
                visible_weak_frames=sum(len(v["weak_visible_frames"]) for v in views),
                all_lines_visible_weak_frames=sum(len(v["all_lines_visible_weak_frames"]) for v in views),
                all_lines_visible_frames=sum(v["all_lines_visible_frames"] for v in views),
                above_four_frames=sum(v["above_four_frames"] for v in views),
                above_four_mothers=sum(v["above_four_frames"] > 0 for v in views),
                same_grid_collision_frames=sum(v["same_grid_collision_frames"] for v in views),
                truth_oracle_hit=sum(v["truth_oracle"]["hit"] for v in views),
                first_four_oracle_hit=sum(v["first_four_oracle"]["hit"] for v in views))
        summary[name] = dict(mothers=len(group), frames_per_tier=len(group)*FRAMES, tiers=tiers,
                             common_weak_frames=sum(map(len, common)),
                             common_weak_mothers=sum(bool(f) for f in common))
    overall = summary["all"]
    passed = (overall["common_weak_frames"] >= MIN_COMMON_WEAK_FRAMES
              and overall["common_weak_mothers"] >= MIN_COMMON_WEAK_MOTHERS
              and all(overall["tiers"][str(n)]["above_four_mothers"] == len(rows) for n in (5, 6)))
    publish(out / "data-audit.json", dict(passed=passed, plan_sha256=sha(out/"plan.json"),
                                         seconds=monotonic()-started, summary=summary, rows=rows))
    if not passed:
        raise ValueError("paired multiline data did not pass the predeclared coverage gate")


def replay(base, out, split):
    started = monotonic()
    run = base / "weak-line-data-scale-formal-20261120a"
    old = base / "isolated-line-detection-20261121a"
    fld = base / "weak-line-paper-fldnet-20261121a" / "arm"
    hann = run / "arms" / "f+h"
    records, samples, digest = scoring.read_labels(run, split)
    locks = read(old / "validation.json")
    expected_path = old / f"{split}.json"
    expected = read(expected_path)
    if expected["manifest_sha256"] != digest:
        raise ValueError("frozen labels differ from the archived score")
    paths = dict(fldnet=fld / "test-candidates", fh=hann / "test-candidates")
    evidence = {name: read(arm / "test.json") for name, arm in (("fldnet", fld), ("fh", hann))}
    if split == "validation":
        replay_dir = base / "weak-line-paper-mdl-full-20261121a/comparison-fh-activity-20261121a"
        paths = dict(fldnet=old / "fldnet-validation", fh=replay_dir / "validation-candidates.npz")
        fld_receipt, fh_receipt = read(old / "replay.json"), read(replay_dir / "validation-replay.json")
        if not fh_receipt["exact_archive_aggregate_reproduced"]:
            raise ValueError("frozen f+H candidate replay lacks an exact receipt")
        evidence = dict(fldnet=dict(best=fld_receipt, validation_manifest_sha256=fld_receipt["validation_manifest_sha256"]),
                        fh=dict(best=dict(checkpoint_sha256=fh_receipt["weight_sha256"]),
                                validation_manifest_sha256=fh_receipt["validation_manifest_sha256"]))
    result, per_mother = {}, {}
    for name in paths:
        if (evidence[name][f"{split}_manifest_sha256"] != digest
                or evidence[name]["best"]["checkpoint_sha256"] != locks["weights_sha256"][name]):
            raise ValueError(f"candidate identity mismatch for {name}/{split}")
        threshold = locks[name]["threshold"]
        result[name], per_mother[name] = scoring.evaluate(
            records, samples, scoring.read_candidates(paths[name], records), threshold=threshold)
        archive = {k: v for k, v in expected[name].items() if k != "breakpoint_count"}
        if result[name] != archive:
            raise ValueError(f"frozen aggregate changed for {name}/{split}")
    paired = scoring.paired(records, per_mother["fldnet"], per_mother["fh"])
    if paired != expected["fh_minus_fldnet"]:
        raise ValueError(f"frozen mother-paired intervals changed for {split}")
    if split == "validation" and per_mother["fh"] != expected["fh_per_mother"]:
        raise ValueError("frozen f+H validation per-mother scores changed")
    publish(out / f"replay-{split}.json", dict(passed=True, mothers=len(records), manifest_sha256=digest,
                                              score_sha256=sha(expected_path), results=result,
                                              paired=paired, seconds=monotonic()-started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=("data", "validation", "test"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--root-start", type=int, default=ROOTS.start)
    args = parser.parse_args()
    if args.stage == "data":
        audit_data(args.base, args.out, args.workers, range(args.root_start, args.root_start + len(ROOTS)))
    else:
        replay(args.base, args.out, args.stage)


if __name__ == "__main__":
    main()
