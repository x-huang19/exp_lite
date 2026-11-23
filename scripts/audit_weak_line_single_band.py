"""Node-local single-band preflight. No optimization or threshold selection."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from scripts.trajectory_attribution_pilot import link_candidates
from scripts.weak_line_single_band import (
    render_single_band, single_band_family, single_band_parameters, weak_band_powers,
)
from scripts.weak_line_recovery_data import rng
from src.data.preprocess.attribution_grid import fixed_tiles
from src.data.preprocess.trajectory_attribution import FRAMES, FS, mixture_spectrum
from src.model.weak_line_single_band import SingleBandRecovery, decode_dense


BACKGROUNDS = ("white", "colored", "nonstationary")
ROOTS = (26112001, 26112002, 26112003, 26112004)
CONTROL_REPORT = "control-audit-by-realized-gap.json"


def _write(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _realized_near(stats):
    gap = np.asarray(stats["frame_gap_hz"])
    return (gap >= 1.5) & (gap < 3.) & (np.asarray(stats["frame_contrast_db"]) > 0.)


def audit_plan():
    requests = []
    near_ordinal = 0
    for root in ROOTS:
        near_in_root = 0
        for p in single_band_parameters("preflight", root):
            draw = rng(root, p["index"], 26)
            if p["layer"] == "near":
                coverage = near_in_root % 2 == 0
                recipe = BACKGROUNDS[near_ordinal % 3]
                near_ordinal += 1
                near_in_root += 1
                if coverage:
                    # Reserve a clear, modest-contrast stratum before rendering.
                    # Other mothers keep the original random severity and SNR.
                    p.update(spacing_hz=float(draw.uniform(2.5, 3.)), neighbor_depth_db=0.,
                             duration_s=float(draw.uniform(8., 10.)),
                             anchor_contrast_db=float(draw.uniform(1., 2.5) - p["depth_db"]),
                             weak_snr_1hz_db=float(draw.uniform(3., 6.)))
                requests.append(dict(p=dict(p, recipe=recipe), group="coverage" if coverage else "natural",
                                     far=float(draw.uniform(7., 11.)), extras=[]))
            elif p["layer"] == "extreme" and sum(r["group"] == "boundary" and r["p"]["root"] == root
                                                 for r in requests) < 2:
                requests.append(dict(p=p, group="boundary", far=None, extras=[]))
    for root, nlines in ((26112005, 3), (26112006, 4)):
        p = next(p for p in single_band_parameters("preflight", root)
                 if p["layer"] == "near" and (root != 26112005 or p["index"] > 0))
        p.update(center_hz=120., side=1, frequency_mode="steady", spacing_hz=2.95,
                 anchor_contrast_db=0., neighbor_depth_db=0., depth_db=6., weak_snr_1hz_db=6.,
                 recipe="white", off_example=True)
        requests.append(dict(p=p, group=f"capacity{nlines}", far=None, extras=[171., 223.][:nlines-2]))
    keep = set()
    for r in requests:
        key = (r["group"], r["p"]["recipe"])
        r["save"] = key not in keep
        keep.add(key)
    keys = [(r["p"]["root"], r["p"]["index"]) for r in requests]
    assert len(keys) == len(set(keys))
    return requests


def audit_scene(r, out):
    p = r["p"]
    identifier = f'{p["root"]}_{p["index"]:02d}'
    counterfactuals = r["group"].startswith("capacity")
    family = single_band_family(p, far_spacing_hz=r["far"], extra_centers=r["extras"],
                                include_h0=counterfactuals)
    name, waves, frequency, noise = next(family)
    assert name == "reference"
    sample = render_single_band(p, waves, frequency, noise, check_clean=True)
    mixture = np.sum(waves, axis=0) + noise
    origin, legacy, _, _ = next(fixed_tiles(mixture, p["crop_sample"]))
    assert origin == 30 and np.array_equal(legacy, sample["mixture"][0])
    shifted = render_single_band(p, waves, frequency, noise, shift=FS)
    for key in ("f_hz", "activity"):
        assert np.array_equal(sample[key][:, 1:], shifted[key][:, :-1])
    for key in ("mixture", "h", "q", "shape_valid"):
        assert np.array_equal(sample[key][..., 1:, :] if key != "shape_valid" else sample[key][:, 1:],
                              shifted[key][..., :-1, :] if key != "shape_valid" else shifted[key][:, :-1])
    assert np.allclose(sample["q"][sample["shape_valid"]].sum(axis=-1), 1., atol=1e-6)
    assert not (sample["position_valid"] & ~sample["activity"]).any()
    positions_differ = np.count_nonzero(sample["position_valid"][:, 1:] != shifted["position_valid"][:, :-1])
    centers = sample["centers_s"]
    plateau = (centers >= p["onset_s"]) & (centers < p["onset_s"]+p["duration_s"])
    clean = sample["clean_position_valid"][:, plateau].all(axis=0)
    observed = sample["position_valid"][:, plateau].all(axis=0)
    stats = weak_band_powers(p, waves, frequency, noise)
    assert abs(stats["reference_snr_db"] - p["weak_snr_1hz_db"]) < 1e-6
    assert stats["same_band_sinr_db"] <= stats["same_band_snr_db"]
    report = dict(key=identifier, group=r["group"], background=p["recipe"], stats=stats,
                  clean_resolved=int(clean.sum()), mixture_resolved=int(observed.sum()),
                  jointly_resolved=int((clean & observed).sum()), overlap_position_mask_differences=int(positions_differ))
    actual_near = _realized_near(stats)
    report.update(actual_near_frames=int(actual_near.sum()),
                  actual_near_resolved=int((actual_near & clean & observed).sum()))
    if r["save"]:
        np.savez_compressed(out / f"{identifier}.npz", **sample, component_waveforms=waves,
                            background_waveform=noise, source_trajectories_hz=frequency, crop_sample=p["crop_sample"])
    for kind, w, f, bg in family:
        if kind == "off" and counterfactuals:
            off = render_single_band(p, w, f, bg)
            assert not off["activity"][0, plateau].all()
            assert not (off["position_valid"] & ~off["activity"]).any()
            assert sample["activity"][0, plateau].all()
            report["off_frames"] = int((~off["activity"][0, plateau]).sum())
        elif kind in ("isolated", "far"):
            assert bg is noise and w[0] is waves[0] and f[0] is frequency[0]
            if r["far"] is not None:
                option = render_single_band(p, w, f, bg)
                info = weak_band_powers(p, w, f, bg)
                for key in ("background_1hz_power", "target_1hz_power", "reference_snr_db"):
                    assert info[key] == stats[key]
                report[kind] = dict(stats=info, localized=int(option["position_valid"][0, plateau].sum()))
        elif kind == "background":
            assert bg is noise and not w and not f
            null = render_single_band(p, w, f, bg)
            assert null["activity"].shape == (0, FRAMES)
            assert not null["target"].any() and null["valid"].all()
            report["h0_check"] = True
    return report


def audit_data(out, workers):
    out.mkdir(parents=False, exist_ok=False)
    plan = audit_plan()
    _write(out / "preflight-plan.json", plan)
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as executor:
        results = list(executor.map(audit_scene, plan, [out]*len(plan)))
    near = [r for r in results if r["group"] in ("natural", "coverage")]
    frames = sum(r["jointly_resolved"] for r in near)
    mothers = sum(r["jointly_resolved"] > 0 for r in near)
    strict_frames = sum(r["actual_near_resolved"] for r in near)
    strict_mothers = sum(r["actual_near_resolved"] > 0 for r in near)
    max_error = max(abs(r["stats"]["reference_snr_db"] - p["p"]["weak_snr_1hz_db"])
                    for r, p in zip(results, plan))
    summary = dict(rows=results, mothers=len(results), n_by_group=dict(Counter(r["group"] for r in results)),
                   near_mothers=len(near), near_frames=sum(r["stats"]["frames"] for r in near),
                   near_resolved_frames=frames, near_resolved_mothers=mothers, max_reference_snr_error_db=max_error,
                   actual_near_frames=sum(r["actual_near_frames"] for r in near),
                   actual_near_resolved_frames=strict_frames, actual_near_resolved_mothers=strict_mothers,
                   plan_sha256=hashlib.sha256((out / "preflight-plan.json").read_bytes()).hexdigest(),
                   passed=(len(near) == 32 and strict_frames >= 24 and strict_mothers >= 8))
    _write(out / "data-audit.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}), flush=True)
    if not summary["passed"]:
        raise SystemExit("near-line coverage gate failed")


def _observe_control(request):
    p = request["p"]
    _, waves, frequency, background = next(single_band_family(p))
    baseline = render_single_band(p, waves, frequency, background, check_clean=True)
    control_background = background * 10**(-6./20)
    lowered = render_single_band(p, waves, frequency, control_background)
    for key in ("centers_s", "f_hz", "activity", "h", "q", "band_start_hz"):
        assert np.array_equal(baseline[key], lowered[key])
    base_power = weak_band_powers(p, waves, frequency, background)
    new_power = weak_band_powers(p, waves, frequency, control_background)
    delta = new_power["reference_snr_db"] - base_power["reference_snr_db"]
    assert abs(delta - 6.) < 1e-9
    centers = baseline["centers_s"]
    plateau = (centers >= p["onset_s"]) & (centers < p["onset_s"]+p["duration_s"])
    clean = baseline["clean_position_valid"][:, plateau].all(axis=0)
    before = clean & baseline["position_valid"][:, plateau].all(axis=0)
    after = clean & lowered["position_valid"][:, plateau].all(axis=0)
    actual_near = _realized_near(base_power)
    return dict(key=f'{p["root"]}_{p["index"]:02d}', group=request["group"], background=p["recipe"],
                frames=int(plateau.sum()), before=int(before.sum()), after=int(after.sum()),
                newly_resolved=int((after & ~before).sum()), newly_unresolved=int((before & ~after).sum()),
                actual_near_frames=int(actual_near.sum()), actual_near_before=int((before & actual_near).sum()),
                actual_near_after=int((after & actual_near).sum()),
                stats=new_power)


def audit_control(out, workers):
    plan = json.loads((out / "preflight-plan.json").read_text())
    audit = json.loads((out / "data-audit.json").read_text())
    plan = [r for r in plan if r["group"] in ("natural", "coverage")]
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        result = list(pool.map(_observe_control, plan))
    initial = {r["key"]: r["jointly_resolved"] for r in audit["rows"]}
    assert all(r["before"] == initial[r["key"]] for r in result)
    frames = sum(r["actual_near_after"] for r in result)
    mothers = sum(r["actual_near_after"] > 0 for r in result)
    summary = dict(rows=result, background_power_delta_db=-6., mothers=len(result),
                   before=sum(r["before"] for r in result), after=sum(r["after"] for r in result),
                   after_mothers=sum(r["after"] > 0 for r in result),
                   actual_near_frames=sum(r["actual_near_frames"] for r in result),
                   actual_near_before=sum(r["actual_near_before"] for r in result),
                   actual_near_after=frames, actual_near_after_mothers=mothers,
                   passed=(len(result) == 32 and frames >= 24 and mothers >= 8))
    _write(out / CONTROL_REPORT, summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}), flush=True)
    if not summary["passed"]:
        raise SystemExit("controlled near-line coverage gate failed")


def _matched_count(tracks, frequency):
    counts = []
    for centers, pred in zip(frequency.T, tracks.T):
        distance = abs(centers[:, None] - pred[np.isfinite(pred)][None, :])
        i, j = linear_sum_assignment(np.where(distance <= .75, distance, 1000.))
        counts.append(int((distance[i, j] <= .75).sum()))
    return np.asarray(counts)


def audit_readout(out, device):
    audit = json.loads((out / "data-audit.json").read_text())
    controlled = out / CONTROL_REPORT
    if not audit["passed"] and not (controlled.is_file() and json.loads(controlled.read_text())["passed"]):
        raise ValueError("data or a controlled observability pass is required before readout checks")
    from omegaconf import OmegaConf
    from src.model.BiEGTrajLGNet import BiEGTrajLGNet

    torch.manual_seed(42)
    cfg = OmegaConf.load("config/model/bi_eg_traj_lg.yaml")
    cfg.pglg.experiment_variant = "A2"
    net = SingleBandRecovery(BiEGTrajLGNet(cfg)).eval().to(device)
    results = []
    for request in json.loads((out / "preflight-plan.json").read_text()):
        if not request["group"].startswith("capacity"):
            continue
        p = request["p"]
        with np.load(out / f'{p["root"]}_{p["index"]:02d}.npz') as sample:
            mixture = torch.from_numpy(sample["mixture"].copy())
            truth = sample["f_hz"]
            start = p["crop_sample"]
            cut = slice(start, start+FRAMES*FS)
            waves = sample["component_waveforms"][:, cut]
            background = sample["background_waveform"][cut]
        with torch.inference_mode():
            logits = net(mixture[None].to(device))["pixel_logits"]
        assert logits.shape == (1, 1, 256, 256) and bool(logits.isfinite().all())
        # A prospective detector has no trained weights. Feed the exact same
        # decoder a fixed raw-spectrum contrast score as a physical positive control.
        native = {}
        for key, mag in (("original", mixture[0].numpy()),
                         ("background_minus6db", mixture_spectrum(waves, background * 10**(-6./20), 30)),
                         ("clean", mixture_spectrum(waves, np.zeros_like(background), 30))):
            floor = np.maximum(np.median(mag, axis=-1, keepdims=True), 1e-12)
            contrast = 20*np.log10(np.maximum(mag, 1e-12)/floor)
            # Limit the range on nearly noiseless spectra so the sigmoid
            # retains a visible valley between the two Hann peaks.
            midpoint = np.maximum(15., contrast.max(axis=-1, keepdims=True)-8.)
            tracks = decode_dense(torch.from_numpy((contrast-midpoint)/2.), .5, link_candidates)
            matches = _matched_count(tracks, truth)
            native[key] = dict(lines=len(truth), matched_full_frames=int((matches == len(truth)).sum()),
                               simultaneous_matches=int(matches.max()), frames=FRAMES, rows=len(tracks))
        assert native["clean"]["matched_full_frames"] >= 24
        # Separate the representation check from imperfections of the raw spectrum.
        test = torch.full((256, 256), -8.)
        test[:, [50, 52, 130, 200][:len(truth)]] = 5.
        test[:, 51] = 1.  # the adjacent pair shares an above-threshold region
        test[20, 130] = -8.
        decoded = decode_dense(test, .5, link_candidates)
        assert decoded.shape == (len(truth), 256)
        assert np.isfinite(decoded[:, 0]).sum() == len(truth)
        assert np.isfinite(decoded[:, 20]).sum() == len(truth) - 1
        results.append(dict(group=request["group"], random_model_forward_shape=list(logits.shape),
                            synthetic_logit_rows=len(decoded), fixed_spectrum_readout=native))
    null = decode_dense(torch.full((256, 256), 5.), .5, link_candidates)
    assert null.shape == (0, 256)
    _write(out / "readout-audit.json", results)
    print(json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("data", "control", "readout"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.stage == "data":
        audit_data(args.out, args.workers)
    elif args.stage == "control":
        audit_control(args.out, args.workers)
    else:
        audit_readout(args.out, args.device)


if __name__ == "__main__":
    main()
