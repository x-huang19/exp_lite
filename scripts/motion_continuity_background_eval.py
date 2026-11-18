"""Paired background evaluation of the frozen continuity B/C models."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

import scripts.motion_continuity_freeze as freeze
from scripts.motion_continuity_audit import FS, render_condition, spectrum, weak_line
from scripts.motion_continuity_evaluate import compare, infer, matched_training
from scripts.motion_continuity_mixture_pilot import BACKGROUNDS, noise_summary, sha as array_sha
from scripts.motion_calibrated_train import sha, write
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajlg_evaluate_checkpoint import load_model
from src.data.module.continuity_master_dataset import ContinuityMasterDataset


COUNTS = dict(near=360, H0=360)
THRESHOLDS_SHA = "d4446678eadf8e029ec36151b52b905201d1960ed035dc1a41047ca6b384ff10"


def dataset_for_condition(root):
    dataset = ContinuityMasterDataset(root, "test")
    dataset.rows = [(row, condition, start) for row, condition, start in dataset.rows if condition in COUNTS]
    assert len(dataset) == 2 * sum(COUNTS.values())
    return dataset


def frozen_inputs(root, row):
    inputs = {}
    for condition in COUNTS:
        record = row["master_files"][condition]
        path = root / record["path"]
        assert sha(path) == record["sha256"], path
        with np.load(path, allow_pickle=False) as archive:
            inputs[condition] = dict(archive)
    return inputs


def source_signature(meta, raw):
    waveform = [array_sha(array) for array in (*raw["waves"], *raw["envelopes"])]
    tracks = [
        (track["role"], [array_sha(track[key]) for key in
                         ("f_emit_hz", "amplitude", "active", "weak", "true_off", "unknown", "boundary")])
        for track in meta["line_tracks"]
    ]
    return dict(components=waveform, tracks=tracks)


def check_and_render(item):
    root, output, row = item
    seed = row["selected_scene_seed"]
    assert row["selected_noise_seed"] == seed + 503
    frozen = frozen_inputs(root, row)
    near, background_only = (frozen[key] for key in COUNTS)
    assert not background_only["label"].any() and background_only["valid"].all()
    assert background_only["frequencies"].size == 0 and int(background_only["target_id"]) == -1
    assert str(near["scene_id"]) == str(background_only["scene_id"]) == row["scene_id"]
    families = {}
    for family in BACKGROUNDS:
        spec, label, meta, raw = render_condition(freeze.DS, dict(row, background_type=family), seed, "near")
        target = meta["target_component_id"]
        weak = weak_line(meta)["weak"]
        assert weak.any() and weak_line(meta)["active"][weak].all()
        assert meta["scene_id"] == row["scene_id"] and target == int(near["target_id"])
        assert np.array_equal([meta["fade_start_frame"], meta["fade_end_frame"]], near["event"])
        assert np.array_equal(label, near["label"]) and np.array_equal(meta["valid_mask"], near["valid"])
        for name, key in (("frequencies", "f_emit_hz"), ("amplitudes", "amplitude"), ("roles", "role")):
            assert np.array_equal([track[key] for track in meta["line_tracks"]], near[name])
        signature = source_signature(meta, raw)
        background = raw["background"]
        h0 = spectrum(background)
        if family == "white":
            reference = signature
            assert np.array_equal(spec, near["spectrum"]), row["scene_id"]
            assert np.array_equal(h0, background_only["spectrum"]), row["scene_id"]
        else:
            assert signature == reference, (row["scene_id"], family)
        stats = noise_summary(background, meta)
        wave = raw["waves"][target].reshape(-1, FS)[weak]
        target_power = float(np.mean(wave**2))
        actual_snr = float(10 * np.log10(target_power / stats["local_plateau_noise_power"]))
        assert abs(actual_snr - row["snr"]) <= .001, (row["scene_id"], family)
        for name, value in stats.items():
            assert np.isfinite(value), (row["scene_id"], family, name)
        families[family] = dict(stats, target_power=target_power, local_snr_db=actual_snr,
                                 background_sha256=array_sha(background))
        if family != "white":
            for condition, replacement in (("near", spec), ("H0", h0)):
                path = output / family / row["master_files"][condition]["path"]
                with path.open("xb") as stream:
                    np.savez(stream, **dict(frozen[condition], spectrum=replacement))
    assert len({value["background_sha256"] for value in families.values()}) == len(BACKGROUNDS)
    return dict(scene_id=row["scene_id"], scene_seed=seed, noise_seed=seed + 503,
                requested_snr_db=row["snr"], source_signature=reference, backgrounds=families)


def prepare(root, output, workers):
    dataset = dataset_for_condition(root)
    rows = [row for row, condition, start in dataset.rows if condition == "near" and start == 0]
    assert len(rows) == len({row["scene_id"] for row in rows}) == COUNTS["near"]
    for family in BACKGROUNDS[1:]:
        (output / family / "masters/test").mkdir(parents=True)
    items = [(root, output, row) for row in rows]
    audit = []
    with ProcessPoolExecutor(max_workers=workers, initializer=freeze.start_worker, initargs=(output,)) as pool:
        audit.append(pool.submit(check_and_render, items[0]).result())
        print("first frozen mother scene replayed exactly; all three backgrounds passed", flush=True)
        for record in pool.map(check_and_render, items[1:]):
            audit.append(record)
            if len(audit) % 60 == 0:
                print(f"audited {len(audit)}/{len(rows)} mother scenes", flush=True)
    write(output / "source_noise_audit.json", dict(mothers=audit, condition_counts=COUNTS,
                                                   manifest_sha256=sha(root / "qualification.jsonl")))


def scoring(args):
    configs, manifest = matched_training(args.training)
    threshold_path = args.white / "thresholds.json"
    assert sha(threshold_path) == THRESHOLDS_SHA
    frozen = json.loads(threshold_path.read_text())
    audit_path = args.output / "source_noise_audit.json"
    audited = json.loads(audit_path.read_text())
    assert manifest == frozen["realized_manifest_sha256"] == audited["manifest_sha256"]
    assert manifest == sha(args.root / "qualification.jsonl") and len(audited["mothers"]) == COUNTS["near"]
    install_vectorized_ota()
    arm = args.arm
    config, checkpoint = configs[arm]
    threshold = frozen["arms"][arm]
    assert sha(checkpoint) == threshold["checkpoint_sha256"]
    model = load_model(config, str(checkpoint), "cuda:0")
    for family in BACKGROUNDS[1:]:
        scores = args.output / f"{family}_{arm}.json"
        if scores.exists():
            raise FileExistsError(scores)
        print(f"scoring {arm} {family} at {threshold['threshold']}", flush=True)
        dataset = dataset_for_condition(args.root)
        dataset.root = args.output / family
        rows, fingerprint = infer(model, dataset, threshold["threshold"], args.workers, condition_counts=COUNTS)
        write(scores, dict(rows=rows, fingerprint=fingerprint, threshold=threshold,
                           source_noise_audit_sha256=sha(audit_path)))


def quantiles(values):
    return np.quantile(values, [0, .05, .5, .95, 1]).tolist()


def summarize(args):
    audit_path = args.output / "source_noise_audit.json"
    mothers = json.loads(audit_path.read_text())["mothers"]
    assert sha(args.white / "thresholds.json") == THRESHOLDS_SHA
    frozen = json.loads((args.white / "thresholds.json").read_text())
    scores = {}
    for arm in ("B", "C"):
        path = args.white / f"{arm}_per_master.json"
        identity = json.loads((args.white / f"{arm}_input_identity.json").read_text())
        assert identity["results_sha256"] == sha(path) and identity["thresholds_sha256"] == THRESHOLDS_SHA
        scores[arm] = {"white": [r for r in json.loads(path.read_text()) if r["condition"] in COUNTS]}
    signatures = {}
    for family in BACKGROUNDS[1:]:
        for arm in scores:
            data = json.loads((args.output / f"{family}_{arm}.json").read_text())
            assert data["threshold"] == frozen["arms"][arm] and data["source_noise_audit_sha256"] == sha(audit_path)
            scores[arm][family] = data["rows"]
            signatures[arm] = data["fingerprint"]
        assert signatures["B"] == signatures["C"], family
    ids = {row["scene_id"] for row in mothers}
    assert len(ids) == COUNTS["near"]
    for families in scores.values():
        for rows in families.values():
            assert {(row["master_scene_id"], row["condition"]) for row in rows} == {
                (identifier, condition) for identifier in ids for condition in COUNTS}
            assert len(rows) == sum(COUNTS.values())
    comparisons = {k: compare({a: groups[k] for a, groups in scores.items()}) for k in BACKGROUNDS}
    versus_white = {a: {bg: compare(dict(B=groups["white"], C=groups[bg])) for bg in BACKGROUNDS[1:]}
                    for a, groups in scores.items()}
    observed = {}
    for family in BACKGROUNDS:
        stats = [row["backgrounds"][family] for row in mothers]
        observed[family] = {key: quantiles([row[key] for row in stats]) for key in (
            "wideband_noise_power", "local_plateau_noise_power", "local_snr_db",
            "low_to_high_psd_db", "time_power_p90_p10_db", "target_power")}
        observed[family]["snr_delta_vs_white_db"] = quantiles([
            row["backgrounds"][family]["local_snr_db"] - row["backgrounds"]["white"]["local_snr_db"] for row in mothers])
        observed[family]["wideband_delta_vs_white_db"] = quantiles([
            10 * np.log10(row["backgrounds"][family]["wideband_noise_power"] /
                          row["backgrounds"]["white"]["wideband_noise_power"]) for row in mothers])
        observed[family]["max_abs_snr_request_error_db"] = max(
            abs(row["backgrounds"][family]["local_snr_db"] - row["requested_snr_db"]) for row in mothers)
    counts = {bg: {arm: {c: {metric: sum(row[metric] for row in scores[arm][bg] if row["condition"] == c)
                              for metric in ("false_pixels", "negative_pixels")}
                         for c in COUNTS} for arm in scores} for bg in BACKGROUNDS}
    for bg in BACKGROUNDS:
        for arm in scores:
            counts[bg][arm]["H0"]["scene_alarms"] = sum(
                row["background_alarm"] for row in scores[arm][bg] if row["condition"] == "H0")
    write(args.output / "paired_summary.json", dict(mothers=len(ids), backgrounds=observed,
          C_minus_B=comparisons, background_minus_white=versus_white, counts=counts,
          threshold_sha256=THRESHOLDS_SHA, source_noise_audit_sha256=sha(audit_path)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "score", "summary"))
    parser.add_argument("root", type=Path)
    parser.add_argument("training", type=Path)
    parser.add_argument("white", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=("B", "C"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.root, args.output, args.workers)
    elif args.phase == "score":
        if args.arm is None:
            parser.error("--arm is required for scoring")
        torch.set_num_threads(1)
        multiprocessing.set_start_method("spawn", force=True)
        scoring(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
