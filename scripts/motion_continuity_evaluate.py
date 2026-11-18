"""Freeze validation thresholds and score accepted v4 masters once per frame."""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from scripts.motion_calibrated_train import sha, write
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.v4_mainline_evaluate import calibrate
from src.data.module.continuity_master_dataset import ContinuityMasterDataset
from src.data.training_batch import SpecLineDataBatch
from src.metrics.paired_scene_evaluator import PairedSceneEvaluator, _match, _runs


def matched_training(durable):
    configs = {}
    orders = {}
    fingerprints = {}
    plans = {}
    for arm in ("B", "C"):
        directory = durable/arm
        status = json.loads((directory/"status.json").read_text())
        assert status["state"] == "training_complete"
        checkpoint = directory/"checkpoints/epoch53.ckpt"
        assert sha(checkpoint) == status["checkpoint_sha256"]
        protocol = json.loads((directory/"protocol.json").read_text())
        config = directory/"resolved_config.yaml"
        assert sha(config) == protocol["config_sha256"]
        configs[arm] = (OmegaConf.load(config), checkpoint)
        fingerprints[arm] = protocol["realized_manifest_sha256"]
        plans[arm] = protocol.get("online_plan_sha256")
        order = directory/"data_order"
        orders[arm] = [json.loads((order/f"epoch{epoch:02d}.json").read_text()) for epoch in range(54)]
    assert orders["B"] == orders["C"] and all(x["samples"] == 5400 for x in orders["B"])
    assert fingerprints["B"] == fingerprints["C"]
    assert plans["B"] == plans["C"]
    return configs, fingerprints["B"]


def parent_metrics(logits, label, valid, metadata, threshold):
    evaluator = PairedSceneEvaluator(threshold)
    evaluator.update(logits[None], [metadata])
    track = metadata["line_tracks"]
    rows = evaluator.compute()["scenes"]
    result = {key: rows[0][key] for key in (
        "weak_hits", "weak_frames", "frequency_error_sum_hz", "frequency_matched_line_frames",
        "weak_neighbor_conflicts", "weak_neighbor_frames", "weak_neighbor_merge_frames",
        "strong_neighbor_hits", "strong_neighbor_frames", "line_frames", "unmatched_line_frames",
    )} if rows else {}
    probability = logits.sigmoid()
    negative = (label == 0) & valid
    exceeds = probability > threshold
    result.update(false_pixels=int((exceeds & negative).sum()), negative_pixels=int(negative.sum()),
                  background_alarm=bool((exceeds & negative).any()) if not track else None)
    if not track:
        return result
    target = metadata["target_component_id"]
    neighbor = next((i for i, value in enumerate(track) if value["role"] == "background_neighbor"), None)
    attributed = duplicate = hidden = local_fp = local_n = 0
    errors = []
    for t in np.flatnonzero(track[target]["weak"]):
        truth = [float(component["f_emit_hz"][t]) for component in track]
        runs = _runs(probability[t], threshold)
        matches = _match(truth, runs, 2.)
        matched = runs[matches[target]] if target in matches else None
        errors.append(abs(matched["center"] - truth[target]) if matched is not None else None)
        if matched is not None:
            target_distance = abs(matched["center"] - truth[target])
            attributed += int(all(target_distance + 1e-6 < abs(matched["center"] - hz)
                                  for i, hz in enumerate(truth) if i != target))
        if neighbor is not None:
            hidden += int(target not in matches and neighbor in matches)
            duplicate += int(neighbor in matches and any(
                j not in matches.values() and abs(r["center"] - truth[neighbor]) <= 2
                and abs(r["center"] - truth[neighbor]) < min(abs(r["center"] - hz) for i, hz in enumerate(truth) if i != neighbor)
                for j, r in enumerate(runs)))
        region = (abs(torch.arange(label.shape[-1]) - truth[target]) <= 6) & negative[t]
        local_fp += int((region & exceeds[t]).sum())
        local_n += int(region.sum())
    assert sum(error is not None for error in errors) == result["weak_hits"]
    displacement = float(np.max(np.abs(track[target]["f_emit_hz"][32:]-track[target]["f_emit_hz"][:-32])))
    return dict(result, attributable_weak_hits=attributed, weak_frequency_error_hz=errors,
                matched_line_frames=result["line_frames"]-result["unmatched_line_frames"],
                max_displacement_32s_hz=displacement, movement=("stable" if displacement < .25 else
                    "small" if displacement < 1. else "more_motion"),
                strong_repeated_while_weak_frames=duplicate if neighbor is not None else None,
                weak_hidden_despite_strong_frames=hidden if neighbor is not None else None,
                weak_local_false_pixels=local_fp, weak_local_negative_pixels=local_n)


def joined(windows):
    """Join two context windows along their preassigned scoring ownership."""
    arrays = []
    for index in range(3):
        arrays.append(torch.cat([part[index][part[3]["owned"]] for part in windows]))
    first = windows[0][3]
    tracks = []
    for i, component in enumerate(first["line_tracks"]):
        combined = dict(component)
        for key, value in component.items():
            if isinstance(value, np.ndarray):
                combined[key] = np.concatenate([m["line_tracks"][i][key][m["owned"]] for *_, m in windows])
        tracks.append(combined)
    metadata = dict(first, line_tracks=tracks, scene_id=first["master_scene_id"], pair_id=first["master_scene_id"])
    return (*arrays, metadata)


@torch.inference_mode()
def infer(model, test, threshold, workers=6, *, condition_counts=None):
    pending = []
    results = []
    enqueued = deque()
    fingerprint = hashlib.sha256()
    loader = DataLoader(test, batch_size=4, num_workers=4, collate_fn=SpecLineDataBatch.default_collate_fn)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=metric_threads) as pool:
        for batch in loader:
            for value in (batch.network_input, batch.ground_truth, batch.valid_mask):
                fingerprint.update(value.contiguous().numpy())
            fingerprint.update(json.dumps(list(batch.keys)).encode())
            outputs = model(batch.network_input.cuda())["seg"].float().cpu()[:, 0]
            if not torch.isfinite(outputs).all():
                raise ValueError("nonfinite independent logits")
            for logits, label, valid, meta in zip(outputs, batch.ground_truth[:, 0], batch.valid_mask[:, 0], batch.metadata):
                pending.append((logits, label, valid.bool(), meta))
                if len(pending) == 2:
                    assert pending[0][3]["start"] == 0 and meta["start"] == 128
                    assert all(pending[0][3][key] == meta[key] for key in ("master_scene_id", "condition"))
                    arrays = joined(pending)
                    assert arrays[0].shape == (384, 256)
                    enqueued.append(pool.submit(scoring_row, *(a.numpy() for a in arrays[:3]), arrays[3], threshold))
                    pending = []
                if len(enqueued) >= workers*3:
                    results.append(enqueued.popleft().result())
                    if len(results) % 360 == 0:
                        print(f"scored {len(results)}/{len(test)//2} mother conditions", flush=True)
        while enqueued:
            results.append(enqueued.popleft().result())
    assert not pending
    if condition_counts is None:
        condition_counts = dict(isolated=360, near=360, far=360, H0=360, edge=360, crossing=360, abrupt=12)
    assert Counter(r["condition"] for r in results) == condition_counts
    return results, fingerprint.hexdigest()


def metric_threads():
    torch.set_num_threads(1)


def scoring_row(logits, label, valid, meta, threshold):
    info = parent_metrics(*(torch.from_numpy(a) for a in (logits, label, valid)), meta, threshold)
    return dict(info, **{k: meta[k] for k in (
        "master_scene_id", "condition", "cell", "gap_band", "snr_band", "target_neighbor_delta_db")})


RATIOS = {
    "weak_recall": ("weak_hits", "weak_frames"),
    "attributable_recall": ("attributable_weak_hits", "weak_frames"),
    "strong_repeat": ("strong_repeated_while_weak_frames", "weak_frames"),
    "weak_hidden": ("weak_hidden_despite_strong_frames", "weak_frames"),
    "neighbor_mismatch_proxy": ("weak_neighbor_conflicts", "weak_neighbor_frames"),
    "neighbor_merge": ("weak_neighbor_merge_frames", "weak_neighbor_frames"),
    "local_far": ("weak_local_false_pixels", "weak_local_negative_pixels"),
    "negative_pixel_far": ("false_pixels", "negative_pixels"),
    "all_active_line_recall": ("matched_line_frames", "line_frames"),
}


def bootstrap_pairs(left, right, rng):
    differences = np.asarray(right) - left
    draws = rng.integers(0, len(differences), size=(10000, len(differences)))
    return dict(n=len(differences), left=float(np.mean(left)), right=float(np.mean(right)),
                delta=float(differences.mean()), ci=np.quantile(differences[draws].mean(1), [.025, .975]).tolist())


def compare(arms):
    indexed = {a: {(r["master_scene_id"], r["condition"]): r for r in rows} for a, rows in arms.items()}
    assert set(indexed["B"]) == set(indexed["C"])
    rng = np.random.default_rng(28111899)
    groups = defaultdict(list)
    for key, ref in indexed["B"].items():
        c = ref["condition"]
        groups[c].append(key)
        for axis in ("cell", "gap_band", "snr_band", "target_neighbor_delta_db", "movement"):
            if axis in ref:
                groups[f"{c}/{axis}/{ref[axis]}"].append(key)
    result = {}
    for name, keys in groups.items():
        entry = {}
        common_b, common_c = [], []
        for key in keys:
            b, c = (indexed[a][key] for a in ("B", "C"))
            xb, xc = (a.get("weak_frequency_error_hz", []) for a in (b, c))
            assert len(xb) == len(xc)
            common = [(l, r) for l, r in zip(xb, xc) if l is not None and r is not None]
            if common:
                a, b = np.asarray(common).mean(axis=0)
                common_b.append(a)
                common_c.append(b)
        if common_b:
            entry["weak_location_mae_on_common_hits_hz"] = bootstrap_pairs(common_b, common_c, rng)
        for metric, (num, den) in RATIOS.items():
            left = []
            right = []
            for key in keys:
                b, c = (indexed[a][key] for a in ("B", "C"))
                assert b.get(den) == c.get(den)
                if b.get(num) is not None and c.get(num) is not None and b[den]:
                    left.append(b[num]/b[den])
                    right.append(c[num]/c[den])
            if left:
                entry[metric] = bootstrap_pairs(left, right, rng)
        if name == "H0" or name.startswith("H0/"):
            entry["scene_alarm"] = bootstrap_pairs(
                [float(indexed["B"][k]["background_alarm"]) for k in keys],
                [float(indexed["C"][k]["background_alarm"]) for k in keys], rng)
        result[name] = entry
    for arm, data in indexed.items():
        for comparison in ("isolated", "far"):
            if comparison not in groups:
                continue
            for metric in ("weak_recall", "attributable_recall", "local_far"):
                num, den = RATIOS[metric]
                left, right = [], []
                for mother, cond in groups["near"]:
                    a, b = data[mother, comparison], data[mother, cond]
                    if a.get(den) and b.get(den):
                        left.append(a[num]/a[den])
                        right.append(b[num]/b[den])
                result.setdefault(f"{arm}/near_minus_{comparison}", {})[metric] = bootstrap_pairs(left, right, rng)
    return result


@torch.inference_mode()
def mechanism(model, dataset):
    """Read the same offset weights and V actually used during the forward."""
    records = []
    selected = set()
    mixer = model.trajectory_mixer
    for index, (row, condition, start) in enumerate(dataset.rows):
        if condition != "near" or not row["abrupt_stress"] or row["cell"] in selected:
            continue
        sample = dataset[index]
        meta = sample.metadata
        tracks = meta["line_tracks"]
        target = tracks[meta["target_component_id"]]
        neighbor = next(track for track in tracks if track["role"] == "background_neighbor")
        center = (meta["fade_start_frame"] + meta["fade_end_frame"]) // 2
        if not 0 <= center < len(meta["owned"]) or not meta["owned"][center]:
            continue
        selected.add(row["cell"])
        captured = {}

        def capture_weights(_module, _inputs, outputs):
            captured["weights"] = outputs["offset_probabilities"][0].cpu()

        def capture_values(_module, _inputs, output):
            captured["values"] = output[0].cpu()

        def request_weights(_module, args, kwargs):
            return args, dict(kwargs, capture_alignment_weights=True)

        hooks = [
            mixer.register_forward_pre_hook(request_weights, with_kwargs=True),
            mixer.register_forward_hook(capture_weights),
            mixer.value_proj.register_forward_hook(capture_values),
        ]
        try:
            inputs = sample.network_input[None].cuda()
            output = model(inputs)["seg"][0, 0].cpu()
            adapted = model.input_adapter(inputs)[0].cpu()
        finally:
            for hook in hooks:
                hook.remove()
        weights, values = captured["weights"], captured["values"]
        qt = center // 4
        qframe = qt*4 + 2
        qf = int(target["f_emit_hz"][qframe] // 2)
        query = []
        for lag_i, lag in enumerate(mixer.temporal_lags):
            st = qt + lag
            if not 0 <= st < weights.shape[-2]:
                continue
            source_frame = min(st*4 + 2, len(meta["owned"])-1)
            same = int(target["f_emit_hz"][source_frame] // 2) - qf
            strong = int(neighbor["f_emit_hz"][source_frame] // 2) - qf
            candidates = list(mixer.frequency_offsets)
            query.append(dict(
                lag_frames=4*lag, same_offset=same, neighbor_offset=strong,
                same_covered=same in candidates, zero_covers_same=same == 0, candidates=candidates,
                overlap_geometry=same == strong, weights=weights[lag_i, :, qt, qf].tolist(),
                value_l2=[float(values[:, st, qf+offset].norm()) if 0 <= qf+offset < values.shape[-1] else None
                          for offset in candidates],
                input_raw_equalized=adapted[:, source_frame, max(0, 2*qf-6):2*qf+7].tolist(),
            ))
        records.append(dict(scene=meta["master_scene_id"], cell=row["cell"], query_frame=qframe+start,
                            qf=qf, target_logit=float(output[qframe, int(target["f_emit_hz"][qframe])]),
                            reading=query))
    assert len(records) == 12
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", choices=("all", "validate", "score", "mechanism", "summary"), default="all")
    parser.add_argument("--arm", choices=("B", "C"))
    parser.add_argument("--metric-workers", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.multiprocessing.set_start_method("spawn", force=True)
    configs, fingerprint = matched_training(args.training)
    roots = {cfg.data.dataset.simulation.continuity_master_root for cfg, _ in configs.values()}
    assert len(roots) == 1
    data = Path(roots.pop())
    assert sha(data/"qualification.jsonl") == fingerprint
    install_vectorized_ota()
    frozen_path = args.output/"thresholds.json"
    if args.phase in ("all", "validate"):
        args.output.mkdir(exist_ok=True)
        if frozen_path.exists():
            raise FileExistsError("validation thresholds are already frozen")
        thresholds = {}
        val = ContinuityMasterDataset(data, "validation")
        assert len(val) == 960
        for arm, (cfg, checkpoint) in configs.items():
            model = load_model(cfg, str(checkpoint), "cuda:0")
            threshold, detail = calibrate(model, val, "cuda:0")
            thresholds[arm] = dict(detail, threshold=threshold, checkpoint_sha256=sha(checkpoint))
            del model
        assert thresholds["B"]["negative_pixels"] == thresholds["C"]["negative_pixels"]
        write(frozen_path, dict(arms=thresholds, realized_manifest_sha256=fingerprint, validation_windows=len(val)))
        print(json.dumps(thresholds), flush=True)
    if args.phase == "validate":
        return
    frozen = json.loads(frozen_path.read_text())
    assert frozen["realized_manifest_sha256"] == fingerprint
    thresholds = frozen["arms"]
    for arm, (_, checkpoint) in configs.items():
        assert thresholds[arm]["checkpoint_sha256"] == sha(checkpoint)
    if args.phase in ("all", "score", "mechanism"):
        test = ContinuityMasterDataset(data, "test", pressure=True)
        assert len(test) == 4344
        for arm in (args.arm,) if args.arm else configs:
            cfg, checkpoint = configs[arm]
            model = load_model(cfg, str(checkpoint), "cuda:0")
            if args.phase in ("all", "score"):
                path = args.output/f"{arm}_per_master.json"
                identity_path = args.output/f"{arm}_input_identity.json"
                if path.exists() or identity_path.exists():
                    raise FileExistsError(f"{arm} independent score already exists")
                rows, input_sha = infer(model, test, thresholds[arm]["threshold"], args.metric_workers)
                write(path, rows)
                write(identity_path, dict(input_sha256=input_sha, windows=len(test), conditions=len(rows),
                                          thresholds_sha256=sha(frozen_path), results_sha256=sha(path)))
            if args.phase in ("all", "mechanism"):
                path = args.output/f"{arm}_mechanism.json"
                if path.exists():
                    raise FileExistsError(f"{arm} mechanism already exists")
                write(path, mechanism(model, test))
            del model
    if args.phase in ("all", "summary"):
        arms, identities = {}, {}
        for arm in configs:
            path = args.output/f"{arm}_per_master.json"
            identities[arm] = json.loads((args.output/f"{arm}_input_identity.json").read_text())
            assert identities[arm]["thresholds_sha256"] == sha(frozen_path)
            assert identities[arm]["results_sha256"] == sha(path)
            arms[arm] = json.loads(path.read_text())
        assert identities["B"]["input_sha256"] == identities["C"]["input_sha256"]
        write(args.output/"paired_summary.json", dict(groups=compare(arms), thresholds=thresholds,
              realized_manifest_sha256=fingerprint, input_sha256=identities["B"]["input_sha256"]))


if __name__ == "__main__":
    main()
