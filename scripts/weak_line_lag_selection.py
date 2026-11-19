"""Diagnostic-only replay of fixed-frequency B with one weighted lag removed."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.motion_calibrated_train import sha, write
from scripts.motion_continuity_evaluate import bootstrap_pairs, matched_training
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajlg_evaluate_checkpoint import load_model
from src.data.module.continuity_master_dataset import ContinuityMasterDataset
from src.data.training_batch import SpecLineDataBatch
from src.metrics.paired_scene_evaluator import _match, _runs


CONDITIONS = ("isolated", "near", "far")
PHASES = ("descent", "plateau", "recovery")
SECONDS = (0, 4, 8, 16, 32)
FROZEN_THRESHOLD_SHA = "d4446678eadf8e029ec36151b52b905201d1960ed035dc1a41047ca6b384ff10"
BIN = np.arange(256)


def lag_hook(mixer, index):
    original = mixer._soft_align

    def soft_align(x, alignment_logits, valid_mask, lag_weights, return_weights=False):
        if index is not None:
            lag_weights = lag_weights.clone()
            lag_weights[:, index] = 0
        return original(x, alignment_logits, valid_mask, lag_weights, return_weights=return_weights)

    return patch.object(mixer, "_soft_align", soft_align)


def frozen_dataset(path, manifest_sha):
    dataset = ContinuityMasterDataset(path, "validation")
    dataset.rows = [r for r in dataset.rows if r[1] in CONDITIONS]
    assert len(dataset) == 720 and sha(path / "qualification.jsonl") == manifest_sha
    assert Counter(condition for _, condition, _ in dataset.rows) == {cond: 240 for cond in CONDITIONS}
    files = [row["master_files"][condition] for row, condition, start in dataset.rows if start == 0]
    assert len({record["path"] for record in files}) == 360
    for record in files:
        assert sha(path / record["path"]) == record["sha256"], record["path"]
    return dataset


@torch.inference_mode()
def replay(args, dataset, config, checkpoint, threshold):
    install_vectorized_ota()
    model = load_model(config, str(checkpoint), "cuda:0")
    mixer = model.trajectory_mixer
    assert mixer.enable and mixer.enable_alignment and not mixer.null_enabled
    assert tuple(mixer.frequency_offsets) == (0,) and tuple(mixer.temporal_lags) == (1, 2, 4, 8)
    partial = args.output / "owned_logits.part.npy"
    saved = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32,
                                     shape=(len(dataset), len(SECONDS), 192, len(BIN)))
    digest = hashlib.sha256()
    loader = DataLoader(dataset, batch_size=4, num_workers=2, collate_fn=SpecLineDataBatch.default_collate_fn)
    seen = 0
    baseline_check = None
    for batch in loader:
        for value in (batch.network_input, batch.ground_truth, batch.valid_mask):
            digest.update(value.contiguous().numpy())
        digest.update(json.dumps(list(batch.keys)).encode())
        x = batch.network_input.cuda()
        for column in range(len(SECONDS)):
            with nullcontext() if column == 0 else lag_hook(mixer, column - 1):
                logits = model(x)["seg"].float().cpu()[:, 0]
            assert torch.isfinite(logits).all()
            if seen == 0 and column == 0:
                with lag_hook(mixer, None):
                    control = model(x)["seg"].float().cpu()[:, 0]
                assert torch.equal(control, logits), "no-op hook changed frozen B logits"
                baseline_check = {"max_abs_difference": 0.0, "matched_windows": len(x)}
                print("Frozen B and the no-op hook gave bitwise-identical logits", flush=True)
            for i, (score, metadata) in enumerate(zip(logits, batch.metadata)):
                saved[seen + i, column] = score[metadata["owned"]].numpy()
        seen += len(x)
        if seen % 120 == 0:
            print(f"scored {seen}/{len(dataset)} windows in five conditions", flush=True)
    assert seen == len(dataset) and baseline_check
    saved.flush()
    del saved
    scores = args.output / "owned_logits.npy"
    os.replace(partial, scores)
    write(args.output / "replay_identity.json", dict(input_sha256=digest.hexdigest(), scores_sha256=sha(scores),
          validation_windows=seen, threshold=threshold, lag_seconds=list(SECONDS), noop_check=baseline_check,
          checkpoint_sha256=sha(checkpoint), manifest_sha256=sha(args.data / "qualification.jsonl")))


def frequency_side_counts(predicted, negative, center, direction):
    distance = BIN - center
    selected = negative & (abs(distance) <= 6)
    index = np.rint(distance[selected] * direction).astype(int) + 6
    return (np.bincount(index, minlength=13),
            np.bincount(index[predicted[selected]], minlength=13))


def score_phase(probabilities, negative, frequency, target, neighbor, indices, threshold):
    frames = []
    for i in indices:
        truth = frequency[:, i].tolist()
        target_hz, neighbor_hz = truth[target], truth[neighbor] if neighbor is not None else None
        facing = int(np.sign(neighbor_hz - target_hz)) if neighbor is not None else 1
        assert facing != 0
        records = []
        for row in probabilities[:, i]:
            pred = row.numpy() > threshold
            runs = _runs(row, threshold)
            assignment = _match(truth, runs, 2.0)
            hit = target in assignment
            strong_hit = neighbor in assignment if neighbor is not None else None
            error = abs(runs[assignment[target]]["center"] - target_hz) if hit else None
            weak_n, weak_fp = frequency_side_counts(pred, negative[i], target_hz, facing)
            result = dict(hit=hit, strong_hit=strong_hit, error_hz=error,
                          weak_neg=weak_n.tolist(), weak_fp=weak_fp.tolist(),
                          center_peak=float(row[abs(BIN - target_hz) <= 2].max()),
                          weak_fp_bins=np.flatnonzero(pred & negative[i] & (abs(BIN - target_hz) <= 6)).tolist())
            if neighbor is not None:
                n, fp = frequency_side_counts(pred, negative[i], neighbor_hz, -facing)
                result.update(strong_neg=n.tolist(), strong_fp=fp.tolist(), neighbor_hz=neighbor_hz)
            records.append(result)
        frames.append(dict(frame=int(i), target_hz=target_hz, settings=records))
    return frames


def collect_rows(dataset, scores, threshold):
    rows = {}
    for index in range(0, len(dataset), 2):
        row, condition, _ = dataset.rows[index]
        assert [item[2] for item in dataset.rows[index:index+2]] == [0, 128]
        windows = [dataset[i] for i in (index, index + 1)]
        assert windows[0].metadata["master_scene_id"] == windows[1].metadata["master_scene_id"]
        probability = torch.from_numpy(np.concatenate([scores[index], scores[index + 1]], axis=1)).sigmoid()
        metadata = [item.metadata for item in windows]
        frequencies = np.asarray([np.concatenate([m["line_tracks"][k]["f_emit_hz"][m["owned"]] for m in metadata])
                                  for k in range(len(metadata[0]["line_tracks"]))])
        negative = np.concatenate([((item.ground_truth[0] == 0) & item.valid_mask[0].bool()).numpy()[m["owned"]]
                                   for item, m in zip(windows, metadata)])
        positive = np.concatenate([((item.ground_truth[0] > 0) & item.valid_mask[0].bool()).numpy()[m["owned"]]
                                   for item, m in zip(windows, metadata)])
        first = metadata[0]
        target = first["target_component_id"]
        neighbor = next((i for i, track in enumerate(first["line_tracks"]) if track["role"] == "background_neighbor"), None)
        start, end, ramp = first["fade_start_frame"], first["fade_end_frame"], row["ramp"]
        assert 0 <= start-ramp < start < end < end+ramp <= 384
        assert (neighbor is None) == (condition == "isolated")
        spans = (range(start-ramp, start), range(start, end), range(end, end+ramp))
        checked_frames = np.arange(start-ramp, end+ramp)
        for line in (target, neighbor) if neighbor is not None else (target,):
            assert positive[checked_frames, frequencies[line, checked_frames].astype(int)].all()
        rows.setdefault(row["scene_id"], {})[condition] = {
            phase: score_phase(probability, negative, frequencies, target, neighbor, span, threshold)
            for phase, span in zip(PHASES, spans)}
    assert len(rows) == 120 and all(set(record) == set(CONDITIONS) for record in rows.values())
    return rows


def summary(rows):
    rng = np.random.default_rng(191119)
    results = {}
    for condition in CONDITIONS:
        results[condition] = {}
        for phase in PHASES:
            scenes = [row[condition][phase] for row in rows.values()]
            result = {}
            for index, seconds in enumerate(SECONDS):
                data = [[f["settings"][index] for f in scene] for scene in scenes]
                origin = [[f["settings"][0] for f in scene] for scene in scenes]
                flat = [x for scene in data for x in scene]
                stats = dict(mothers=len(scenes), frames=len(flat), hits=sum(f["hit"] for f in flat))
                if condition != "isolated":
                    stats.update(strong_hits=sum(f["strong_hit"] for f in flat),
                                 joint_hits=sum(f["hit"] and f["strong_hit"] for f in flat))
                errors = [x["error_hz"] for x in flat if x["hit"]]
                stats["mean_hit_error_hz"] = float(np.mean(errors)) if errors else None
                for anchor in ("weak", "strong") if condition != "isolated" else ("weak",):
                    for term in ("neg", "fp"):
                        stats[f"{anchor}_{term}"] = np.sum([x[f"{anchor}_{term}"] for x in flat], axis=0).tolist()
                if index:
                    weak_add = [sum(b["hit"] and not a["hit"] for a, b in zip(before, after))
                                for before, after in zip(origin, data)]
                    weak_remove = [sum(a["hit"] and not b["hit"] for a, b in zip(before, after))
                                   for before, after in zip(origin, data)]
                    fp_add = [sum(len(set(b["weak_fp_bins"])-set(a["weak_fp_bins"])) for a, b in zip(before, after))
                              for before, after in zip(origin, data)]
                    fp_remove = [sum(len(set(a["weak_fp_bins"])-set(b["weak_fp_bins"])) for a, b in zip(before, after))
                                 for before, after in zip(origin, data)]
                    for name, counts in zip(("weak_recovered", "weak_lost", "fp_added", "fp_removed"),
                                            (weak_add, weak_remove, fp_add, fp_remove)):
                        stats[name] = dict(count=sum(counts), mothers=sum(x > 0 for x in counts))
                    stats["mothers_recover_and_remove_fp"] = sum(w > 0 and f > 0 for w, f in zip(weak_add, fp_remove))
                    stats["mothers_recover_without_fp_added"] = sum(w > 0 and f == 0 for w, f in zip(weak_add, fp_add))
                    stats["mothers_remove_fp_without_hit_loss"] = sum(w == 0 and f > 0 for w, f in zip(weak_remove, fp_remove))
                    stats["recall_pair"] = bootstrap_pairs(
                        [np.mean([x["hit"] for x in scene]) for scene in origin],
                        [np.mean([x["hit"] for x in scene]) for scene in data], rng)
                    stats["local_far_pair"] = bootstrap_pairs(
                        [sum(sum(f["weak_fp"]) for f in scene) / sum(sum(f["weak_neg"]) for f in scene) for scene in origin],
                        [sum(sum(f["weak_fp"]) for f in scene) / sum(sum(f["weak_neg"]) for f in scene) for scene in data], rng)
                    peaks = np.asarray([b["center_peak"] - a["center_peak"] for before, after in zip(origin, data)
                                        for a, b in zip(before, after)])
                    stats["center_peak_delta"] = dict(mean=float(peaks.mean()),
                                                      increases=int((peaks > 0).sum()), decreases=int((peaks < 0).sum()))
                result[str(seconds)] = stats
            results[condition][phase] = result

    pairing = {}
    for other in ("isolated", "far"):
        pairing[other] = {}
        for phase in PHASES:
            counts = Counter()
            for scene in rows.values():
                near, control = scene["near"][phase], scene[other][phase]
                assert [x["frame"] for x in near] == [x["frame"] for x in control]
                assert [x["target_hz"] for x in near] == [x["target_hz"] for x in control]
                a = [x["settings"][0]["hit"] for x in near]
                b = [x["settings"][0]["hit"] for x in control]
                recover = sum(not i and j for i, j in zip(a, b))
                loss = sum(i and not j for i, j in zip(a, b))
                counts.update(frames=len(a), near_misses=sum(not hit for hit in a),
                              near_miss_mothers=int(not all(a)), removed_neighbor_recovers=recover,
                              removed_neighbor_recovers_mothers=int(recover > 0),
                              reverse_frames=loss, reverse_mothers=int(loss > 0))
            pairing[other][phase] = dict(counts)
    return dict(strata=results, control_pairing=pairing)


def plot_relative(results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey="row")
    for axis, phase in zip(axes.T, PHASES):
        for ax, anchor in zip(axis, ("weak", "strong")):
            for seconds in SECONDS:
                item = results["strata"]["near"][phase][str(seconds)]
                neg = np.asarray(item[f"{anchor}_neg"])
                fp = np.asarray(item[f"{anchor}_fp"])
                far = np.divide(100 * fp, neg, out=np.full(13, np.nan), where=neg > 0)
                ax.plot(range(-6, 7), far, marker=".", label="B" if seconds == 0 else f"omit {seconds} s")
            ax.axvline(0, color="0.7")
            ax.grid(alpha=.2)
            ax.set_title(f"{phase} / {anchor}")
            ax.set_ylabel("False alarms / negative pixels (%)")
            ax.set_xlabel("Offset from line (Hz), positive toward paired line")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "relative_frequency.png", dpi=160)
    plt.close(fig)


@torch.inference_mode()
def strong_only(args, dataset, config, checkpoint, threshold):
    """Keep the original strong component and noise at their original amplitudes."""
    from scripts import motion_continuity_freeze as freeze
    from scripts.motion_continuity_audit import render_condition, spectrum

    previous = args.reference
    identity = json.loads((previous / "replay_identity.json").read_text())
    assert identity["checkpoint_sha256"] == sha(checkpoint) and identity["threshold"] == threshold
    reference = np.load(previous / "owned_logits.npy", mmap_mode="r")
    assert sha(previous / "owned_logits.npy") == identity["scores_sha256"]
    freeze.start_worker(args.output)
    install_vectorized_ota()
    model = load_model(config, str(checkpoint), "cuda:0")
    rows = []
    for index in range(0, len(dataset), 2):
        row, condition, start = dataset.rows[index]
        if condition != "near":
            continue
        assert start == 0
        mixed, labels, meta, raw = render_condition(freeze.DS, row, row["selected_scene_seed"], "near")
        path = args.data / row["master_files"]["near"]["path"]
        with np.load(path, allow_pickle=False) as archived:
            assert np.array_equal(mixed, archived["spectrum"]) and np.array_equal(labels, archived["label"])
            valid = archived["valid"]
        neighbor = next(i for i, track in enumerate(meta["line_tracks"]) if track["role"] == "background_neighbor")
        strong_freq = meta["line_tracks"][neighbor]["f_emit_hz"]
        weak_freq = meta["line_tracks"][meta["target_component_id"]]["f_emit_hz"]
        strong_labels = np.zeros_like(labels, dtype=bool)
        strong_labels[np.arange(len(strong_freq)), strong_freq.astype(int)] = True
        assert np.all(labels[strong_labels] == 1) and valid[strong_labels].all()
        strong_spec = spectrum(raw["waves"][neighbor] + raw["background"])
        windows = torch.from_numpy(np.stack([strong_spec[:256], strong_spec[128:]])[:, None]).cuda()
        logits = model(windows)["seg"].float().cpu()[:, 0]
        assert torch.isfinite(logits).all()
        probabilities = torch.cat([logits[0, :192], logits[1, 64:]]).sigmoid()
        original = torch.from_numpy(np.concatenate([reference[index, 0], reference[index+1, 0]])).sigmoid()
        begin, end = meta["fade_start_frame"], meta["fade_end_frame"]
        counts = Counter(frames=end-begin)
        for t in range(begin, end):
            # Compare identical negative coordinates, excluding all original positives.
            relative = (BIN - strong_freq[t]) * np.sign(weak_freq[t] - strong_freq[t])
            common_negative = valid[t] & (labels[t] == 0) & ~strong_labels[t]
            inward = common_negative & (np.rint(relative) >= 3) & (relative <= 6)
            outward = common_negative & (np.rint(relative) <= -3) & (relative >= -6)
            estimate = probabilities[t].numpy() > threshold
            baseline = original[t].numpy() > threshold
            for name, mask in (("inward", inward), ("outward", outward)):
                counts[f"{name}_negative"] += int(mask.sum())
                counts[f"{name}_original_fp"] += int((mask & baseline).sum())
                counts[f"{name}_strong_only_fp"] += int((mask & estimate).sum())
                counts[f"{name}_overlap_fp"] += int((mask & baseline & estimate).sum())
            runs = _runs(probabilities[t], threshold)
            assignments = _match([strong_freq[t]], runs, 2.0)
            counts["strong_hits"] += int(0 in assignments)
            counts["unmatched_peak_near_weak"] += int(any(
                i not in assignments.values() and abs(run["center"] - weak_freq[t]) <= 2
                for i, run in enumerate(runs)))
        rows.append(dict(counts, scene_id=row["scene_id"]))
        if len(rows) % 30 == 0:
            print(f"checked strong-only counterfactual for {len(rows)}/120 mothers", flush=True)
    assert len(rows) == 120
    totals = Counter()
    for row in rows:
        totals.update({key: value for key, value in row.items() if key != "scene_id"})
    write(args.output / "strong_only.json", dict(rows=rows, totals=dict(totals),
          mothers_with_inward_fp_overlap=sum(row["inward_overlap_fp"] > 0 for row in rows),
          mothers_with_new_weak_peak=sum(row["unmatched_peak_near_weak"] > 0 for row in rows),
          source_replays_identical=len(rows), reference_scores_sha256=identity["scores_sha256"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("replay", "summarize", "strong_only"))
    ap.add_argument("data", type=Path)
    ap.add_argument("training", type=Path)
    ap.add_argument("thresholds", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--reference", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    assert sha(args.thresholds) == FROZEN_THRESHOLD_SHA
    frozen = json.loads(args.thresholds.read_text())
    threshold = frozen["arms"]["B"]["threshold"]
    manifest = frozen["realized_manifest_sha256"]
    dataset = frozen_dataset(args.data, manifest)
    if args.phase in ("replay", "strong_only"):
        configs, training_manifest = matched_training(args.training)
        config, checkpoint = configs["B"]
        assert manifest == training_manifest and sha(checkpoint) == frozen["arms"]["B"]["checkpoint_sha256"]
        if args.phase == "replay":
            replay(args, dataset, config, checkpoint, threshold)
        else:
            if args.reference is None:
                ap.error("--reference is required for the strong-only diagnostic")
            strong_only(args, dataset, config, checkpoint, threshold)
    else:
        identity = json.loads((args.output / "replay_identity.json").read_text())
        scores = args.output / "owned_logits.npy"
        assert identity["scores_sha256"] == sha(scores) and identity["manifest_sha256"] == manifest
        rows = collect_rows(dataset, np.load(scores, mmap_mode="r"), threshold)
        result = summary(rows)
        write(args.output / "summary.json", result)
        plot_relative(result, args.output)


if __name__ == "__main__":
    main()
