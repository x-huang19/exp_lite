"""Resolve and score local one-line and two-line cases from frozen B."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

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


CONDITIONS = ("isolated", "near", "edge")
IDENTITY_SHA = "2cde6df2557dce0032d0c429d1f6da90944819990f2e240ae1c63540a00dd943"
FRAME_CANDIDATES_SHA = "f5f6f97ae0efa69726e494de029678c92cc22970af7e147ad34c6296a82c7a86"
THRESHOLDS_SHA = "d4446678eadf8e029ec36151b52b905201d1960ed035dc1a41047ca6b384ff10"
RULES = (("continuous_2", False, 2.), ("continuous_1", False, 1.),
         ("label_2", True, 2.), ("label_1", True, 1.))


def checked_masters(root, conditions, identity):
    dataset = ContinuityMasterDataset(root, "validation", pressure=True)
    dataset.rows = [(row, c, start) for row, c, start in dataset.rows if c in conditions]
    assert sha(root / "qualification.jsonl") == identity["manifest_sha256"]
    assert Counter(c for _, c, _ in dataset.rows) == {c: 240 for c in conditions}
    for row, c, start in dataset.rows:
        if start == 0:
            record = row["master_files"][c]
            assert sha(root / record["path"]) == record["sha256"], record["path"]
    return dataset


@torch.inference_mode()
def score_edge(study, reference, output):
    identity = json.loads((reference / "replay_identity.json").read_text())
    assert identity["threshold"] == .6703 and identity["scores_sha256"] == IDENTITY_SHA
    threshold_path = study / "continuity_online_a40_eval_20261118/thresholds.json"
    assert sha(threshold_path) == THRESHOLDS_SHA
    cfg, manifest = matched_training(study / "continuity_online_a40_formal_retry_20261118")
    config, checkpoint = cfg["B"]
    assert manifest == identity["manifest_sha256"] and sha(checkpoint) == identity["checkpoint_sha256"]
    dataset = checked_masters(output / "frozen_edge", ("edge",), identity)
    install_vectorized_ota()
    model = load_model(config, str(checkpoint), "cuda:0")
    loader = DataLoader(dataset, batch_size=4, num_workers=2, collate_fn=SpecLineDataBatch.default_collate_fn)
    result, keys = [], []
    fingerprint = hashlib.sha256()
    for batch in loader:
        for value in (batch.network_input, batch.ground_truth, batch.valid_mask):
            fingerprint.update(value.contiguous().numpy())
        fingerprint.update(json.dumps(list(batch.keys)).encode())
        logits = model(batch.network_input.cuda())["seg"].float().cpu()[:, 0]
        assert torch.isfinite(logits).all()
        result.extend(score[meta["owned"]].numpy() for score, meta in zip(logits, batch.metadata))
        keys.extend(batch.keys)
        if len(result) == 4:
            print("first four frozen edge windows gave finite scores", flush=True)
    assert len(result) == 240 and len(set(keys)) == 240
    path = output / "edge_owned_logits.npy"
    with path.open("xb") as stream:
        np.save(stream, np.asarray(result))
    write(output / "edge_identity.json", dict(keys=keys, input_sha256=fingerprint.hexdigest(),
          scores_sha256=sha(path), checkpoint_sha256=identity["checkpoint_sha256"],
          manifest_sha256=manifest, threshold=identity["threshold"], windows=len(keys),
          gpu=torch.cuda.get_device_name()))


def audit_master(item):
    from scripts import motion_continuity_freeze as freeze
    from scripts.motion_continuity_audit import render_condition, separation
    from scripts.motion_continuity_mixture_pilot import sha as array_sha

    row, roots = item
    records = {}
    seed = row["selected_scene_seed"]
    assert row["selected_noise_seed"] == seed + 503
    for condition in CONDITIONS:
        rendered = render_condition(freeze.DS, row, seed, condition)
        spec, label, meta, raw = rendered
        tracks = meta["line_tracks"]
        target = meta["target_component_id"]
        neighbor = next((i for i, line in enumerate(tracks) if line["role"] == "background_neighbor"), None)
        assert (neighbor is None) == (condition == "isolated")
        assert meta["scene_id"] == row["scene_id"]
        event = (meta["fade_start_frame"], meta["fade_end_frame"])
        path = roots[condition] / row["master_files"][condition]["path"]
        with np.load(path, allow_pickle=False) as old:
            for name, value in dict(spectrum=spec, label=label, valid=meta["valid_mask"], event=event,
                                    frequencies=[line["f_emit_hz"] for line in tracks],
                                    amplitudes=[line["amplitude"] for line in tracks]).items():
                if not np.array_equal(old[name], value):
                    raise ValueError(f"{row['scene_id']} {condition}: frozen {name} differs")
        signature = [array_sha(x) for x in (raw["waves"][target], raw["envelopes"][target], raw["background"],
                                             tracks[target]["f_emit_hz"], tracks[target]["weak"])]
        if condition == "isolated":
            baseline = signature
        elif signature != baseline:
            raise ValueError(f"{row['scene_id']}: source or background changed")
        frames = np.arange(*event)
        assert np.array_equal(frames, np.flatnonzero(tracks[target]["weak"]))
        clean = separation(rendered, frames, target, neighbor, return_frame_masks=True) if neighbor is not None else None
        chosen = [target] if neighbor is None else [target, neighbor]
        band = 8.
        details = []
        for i, t in enumerate(frames):
            truth = [float(tracks[k]["f_emit_hz"][t]) for k in chosen]
            center = truth[0]
            flags = []
            if center-band < 0 or center+band > spec.shape[1]:
                flags.append("band_outside_spectrum")
            if any(abs(f-center) > band for f in truth):
                flags.append("designated_line_outside_band")
            if any(abs(line["f_emit_hz"][t]-center) <= band and line["active"][t]
                   for k, line in enumerate(tracks) if k not in chosen):
                flags.append("extra_active_line_in_band")
            if any(not tracks[k]["active"][t] or tracks[k]["unknown"][t] or tracks[k]["boundary"][t]
                   or not (label[t, int(f)] and meta["valid_mask"][t, int(f)]) for k, f in zip(chosen, truth)):
                flags.append("designated_line_invalid")
            bins = [int(f) for f in truth]
            if clean is not None:
                assert clean["distinct_labels_mask"][i] == (bins[0] != bins[1])
            details.append(dict(frame=int(t), truth_hz=truth, flags=flags,
                                clean_double=clean["clean_double_mask"][i] if clean is not None else None))
        records[condition] = details
    assert all([f["frame"] for f in records[c]] == [f["frame"] for f in records["isolated"]] for c in CONDITIONS)
    return dict(scene_id=row["scene_id"], source_signature=baseline, conditions=records)


def source_audit(reference, output):
    from scripts import motion_continuity_freeze as freeze

    identity = json.loads((reference / "replay_identity.json").read_text())
    roots = {c: reference / "frozen_val" for c in CONDITIONS}
    roots["edge"] = output / "frozen_edge"
    checked_masters(roots["edge"], ("edge",), identity)
    dataset = checked_masters(reference / "frozen_val", ("isolated", "near"), identity)
    items = [(row, roots) for row, c, start in dataset.rows if c == "isolated" and start == 0]
    assert len(items) == 120
    records = []
    with ProcessPoolExecutor(max_workers=10, initializer=freeze.start_worker, initargs=(output,)) as pool:
        records.append(pool.submit(audit_master, items[0]).result())
        print("first frozen master replays identically in all three conditions", flush=True)
        for row in pool.map(audit_master, items[1:]):
            records.append(row)
            if len(records) % 30 == 0:
                print(f"verified source identity in {len(records)}/120 mothers", flush=True)
    write(output / "source_audit.json", dict(manifest_sha256=identity["manifest_sha256"], mothers=records))


def double_match(truth, peaks, tolerance):
    """Wide one-to-one match and its unambiguous, nearest-component counterpart."""
    candidates = [{"center": p} for p in peaks]
    assignment = _match(truth, candidates, tolerance)
    errors = abs(np.asarray(truth)[:, None] - np.asarray(peaks)[None, :])
    ties = (abs(errors[0] - errors[1]) <= 1e-6) & (errors.min(axis=0) <= tolerance)
    allowed = (errors + 1e-6 < errors[::-1]) & (errors <= tolerance)
    wide = len(assignment) == 2
    strict = bool(allowed.any(axis=1).all())
    original_strict = wide and all(allowed[k, j] for k, j in assignment.items())
    assert not strict or wide
    failure = None
    if not strict:
        if len(peaks) < 2:
            failure = "too_few_candidates"
        elif wide:
            failure = "ambiguous_attribution"
        elif not (errors <= tolerance).any(axis=1).all():
            failure = "outside_tolerance"
        else:
            failure = "shared_only_candidate"
    return dict(wide=wide, strict=strict, original_assignment_strict=bool(original_strict), tied=bool(ties.any()),
                failure=failure)


def judge_count(peaks, amplitude, region):
    count = len(peaks)
    direct = {0: "miss", 1: "one", 2: "two"}.get(count, "multiple")
    if count != 2:
        return direct, direct
    shape = "uncertain"
    maxima = np.flatnonzero((amplitude[1:-1] > amplitude[:-2]) & (amplitude[1:-1] > amplitude[2:])) + 1
    lower, upper = region
    maxima = maxima[(maxima-1 >= lower) & (maxima+1 <= upper)]
    located = []
    for candidate in peaks:
        distance = abs(maxima - candidate)
        indices = maxima[distance <= 1]
        if not len(indices):
            return direct, shape
        distances = abs(indices - candidate)
        closest = indices[distances == distances.min()]
        if len(closest) != 1:
            return direct, shape
        located.append(int(closest[0]))
    left, right = sorted(located)
    if right - left >= 2:
        valley = amplitude[left+1:right].min()
        weaker_peak = min(amplitude[left], amplitude[right])
        if weaker_peak > 0 and (valley == 0 or (valley > 0 and 20*np.log10(weaker_peak / valley) >= 1)):
            shape = "two"
    return direct, shape


def row_metrics(source, peaks, amplitude, label):
    center = source["truth_hz"][0]
    midpoints = [k+.5 for k in peaks if abs(k+.5-center) <= 8]
    ideal = [r["center"]+.5 for r in _runs(torch.from_numpy(label.astype(np.float32)), .6703)
             if abs(r["center"]+.5-center) <= 8]
    truth = source["truth_hz"]
    bins = [int(f) for f in truth]
    row = dict(source, peaks_hz=midpoints, ideal_candidates_hz=ideal, ideal_positive_bins=int(sum(
        flag and abs(k+.5-center) <= 8 for k, flag in enumerate(label))))
    if len(truth) == 2:
        delta = abs(truth[0] - truth[1])
        grouping = np.searchsorted([1, 2, 3.5, 4.5, 6], delta, side="right")
        row.update(spacing_hz=delta, spacing_band=("<1", "1–<2", "2–<3.5", "3.5–<4.5", "4.5–<6", "≥6")[grouping],
                   label_gap=min(abs(bins[0]-bins[1]), 2), overlap_2=delta <= 4, overlap_1=delta <= 2,
                   scores={name: double_match([k+.5 for k in bins] if label_reference else truth, midpoints, tolerance)
                           for name, label_reference, tolerance in RULES})
        assert row["label_gap"] != 0 or not row["scores"]["label_2"]["strict"]
        point_correct = row["scores"]["continuous_2"]["strict"]
    else:
        point_correct = any(abs(x - center) <= 2 for x in midpoints)
    row["judgments"] = {}
    for name, status in zip(("count", "shape"), judge_count(midpoints, amplitude, (center-8, center+8))):
        row["judgments"][name] = dict(status=status, correct=(
            (status == "one" if len(truth) == 1 else status == "two") and point_correct
        ))
    return row


def read_frame_rows(reference, readout, output):
    assert (readout / "terminal.txt").read_text() == "exit=0\n"
    assert (output / "edge_terminal.txt").read_text() == (output / "audit_terminal.txt").read_text() == "exit=0\n"
    identity = json.loads((reference / "replay_identity.json").read_text())
    assert (reference / "terminal.txt").read_text() == "phase=complete\nexit=0\n"
    assert sha(reference / "owned_logits.npy") == identity["scores_sha256"] == IDENTITY_SHA
    readout_summary = json.loads((readout / "summary.json").read_text())
    candidates_path = readout / "frame_candidates.jsonl"
    assert readout_summary["identity"] == identity
    assert sha(candidates_path) == readout_summary["candidates_sha256"] == FRAME_CANDIDATES_SHA
    edge = json.loads((output / "edge_identity.json").read_text())
    assert all(edge[k] == identity[k] for k in ("manifest_sha256", "threshold", "checkpoint_sha256"))
    edge_path = output / "edge_owned_logits.npy"
    assert sha(edge_path) == edge["scores_sha256"]
    edge_logits = np.load(edge_path, mmap_mode="r")
    assert edge_logits.shape == (240, 192, 256)
    edge_dataset = checked_masters(output / "frozen_edge", ("edge",), identity)
    expected_keys = [f"{row['scene_id']}:{c}:{start}" for row, c, start in edge_dataset.rows]
    assert edge["keys"] == expected_keys and edge["windows"] == 240
    old_paths = reference / "frozen_val"
    old_dataset = checked_masters(old_paths, ("isolated", "near"), identity)
    sources = json.loads((output / "source_audit.json").read_text())
    assert sources["manifest_sha256"] == identity["manifest_sha256"]
    sources = {r["scene_id"]: r["conditions"] for r in sources["mothers"]}
    descriptors = {r["scene_id"]: r for r, _, _ in old_dataset.rows}
    assert set(sources) == set(descriptors) and len(sources) == 120
    edge_index = {r["scene_id"]: i for i, (r, _, start) in enumerate(edge_dataset.rows) if start == 0}
    candidates = {}
    with candidates_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["phase"] == "plateau" and row["condition"] in ("isolated", "near"):
                candidates[row["scene_id"], row["condition"], row["frame"]] = row
    assert len(candidates) == 2 * 3871
    near = [r for r in candidates.values() if r["condition"] == "near"]
    weak = sum(r["assigned_candidate"] is not None for r in near)
    joint = sum(r["assigned_candidate"] is not None and r["strong_hit"] for r in near)
    assert (len(near), weak, joint) == (3871, 3829, 3792)
    print("old full-band near counts verified: 3829/3871 weak, 3792 joint", flush=True)
    excluded = Counter()
    exclusions_by_condition = {c: Counter() for c in CONDITIONS}
    rows = []
    for scene, group in sources.items():
        scores = torch.from_numpy(np.concatenate(edge_logits[edge_index[scene]:edge_index[scene]+2])).sigmoid()
        inputs = {}
        for condition in CONDITIONS:
            root = output / "frozen_edge" if condition == "edge" else old_paths
            with np.load(root / descriptors[scene]["master_files"][condition]["path"], allow_pickle=False) as archive:
                inputs[condition] = (archive["spectrum"], archive["label"])
        good = []
        for triple in zip(*(group[c] for c in CONDITIONS)):
            t = triple[0]["frame"]
            assert all(r["frame"] == t and r["truth_hz"][0] == triple[0]["truth_hz"][0] for r in triple)
            flags = {flag for r in triple for flag in r["flags"]}
            if flags:
                excluded.update(flags)
                excluded["any"] += 1
                for condition, row in zip(CONDITIONS, triple):
                    exclusions_by_condition[condition].update(row["flags"])
                continue
            current = {}
            for condition, row in zip(CONDITIONS, triple):
                if condition == "edge":
                    peaks = [int(x["center"]) for x in _runs(scores[t], identity["threshold"])]
                else:
                    cache = candidates[scene, condition, t]
                    assert cache["truth_hz"] == row["truth_hz"][0]
                    peaks = cache["candidate_peaks_hz"]
                matrix, label = inputs[condition]
                current[condition] = row_metrics(row, peaks, matrix[t], label[t])
            good.append(dict(frame=t, conditions=current))
        rows.append(dict(scene_id=scene, frames=good))
    assert sum(len(r["frames"]) for r in rows) + excluded["any"] == 3871
    return rows, dict(exclusions=dict(excluded), by_condition={k: dict(v) for k, v in exclusions_by_condition.items()},
                      old_baseline=dict(weak_hits=weak, joint_hits=joint, frames=len(near)),
                      audit_sha256=sha(output / "source_audit.json"), edge_scores_sha256=edge["scores_sha256"])


def mother_rate(group, outcome, eligible=lambda row: True):
    ratios = []
    total = positives = 0
    for frames in group.values():
        values = [outcome(row) for row in frames if eligible(row)]
        if values:
            ratios.append(float(np.mean(values)))
            total += len(values)
            positives += sum(values)
    return dict(rate=float(np.mean(ratios)) if ratios else None, mothers=len(ratios), frames=total, count=positives)


def paired(left, right, rng):
    if not left:
        return dict(n=0, delta=None, ci=None, delta_without_mother=None)
    scenes = list(left)
    first, second = ([m[scene] for scene in scenes] for m in (left, right))
    info = bootstrap_pairs(first, second, rng)
    differences = np.subtract(second, first)
    idx = int(np.argmax(abs(differences - differences.mean())))
    info.update(delta_without_mother=float(np.delete(differences, idx).mean()) if len(scenes) > 1 else None,
                most_influential_mother=scenes[idx], positive_mothers=int((differences > 0).sum()),
                negative_mothers=int((differences < 0).sum()))
    return info


def group_summary(group, rng):
    rows = [r for frames in group.values() for r in frames]
    counts = dict(mothers=len(group), frames=len(rows), candidate_counts=dict(Counter(len(r["peaks_hz"]) for r in rows)),
                  ideal_candidate_counts=dict(Counter(len(r["ideal_candidates_hz"]) for r in rows)),
                  ideal_positive_bins=dict(Counter(r["ideal_positive_bins"] for r in rows)),
                  at_least_two_candidates=mother_rate(group, lambda r: len(r["peaks_hz"]) >= 2))
    decided = {"one", "two"}
    judgments = {}
    for method in ("count", "shape"):
        def status(row):
            return row["judgments"][method]["status"]

        def correct(row):
            return row["judgments"][method]["correct"]

        judgments[method] = dict(
            statuses=dict(Counter(status(r) for r in rows)),
            coverage=mother_rate(group, lambda r: status(r) in decided),
            correct_all=mother_rate(group, correct),
            correct_among_decided=mother_rate(group, correct, lambda r: status(r) in decided),
            declares_two=mother_rate(group, lambda r: status(r) == "two"),
            correct_two_all=mother_rate(group, lambda r: status(r) == "two" and correct(r)),
            correct_among_declared_two=mother_rate(group, correct, lambda r: status(r) == "two"),
        )
    judgments["shape_minus_count"] = {}
    for metric, concept in (("coverage", "coverage"), ("correct_all", "correct")):
        by_method = {}
        for method in ("count", "shape"):
            by_method[method] = {s: float(np.mean([
                f["judgments"][method]["status"] in decided if concept == "coverage" else f["judgments"][method]["correct"]
                for f in frames])) for s, frames in group.items()}
        judgments["shape_minus_count"][metric] = paired(by_method["count"], by_method["shape"], rng)
    counts["judgments"] = judgments
    if rows and "scores" in rows[0]:
        counts["rules"] = {
            key: dict(
                wide=mother_rate(group, lambda r: r["scores"][key]["wide"]),
                strict=mother_rate(group, lambda r: r["scores"][key]["strict"]),
                distance_tie=mother_rate(group, lambda r: r["scores"][key]["tied"]),
                failures=dict(Counter(r["scores"][key]["failure"] for r in rows if r["scores"][key]["failure"])),
                strict_pair_found_after_wide_assignment=sum(
                    r["scores"][key]["strict"] and not r["scores"][key]["original_assignment_strict"] for r in rows),
            ) for key, _, _ in RULES}
        counts["spacing_hz"] = np.quantile([r["spacing_hz"] for r in rows], [0, .5, 1]).tolist()
    return counts


def gap_comparison(group, rng):
    """Score the edge deficit on identical mother-scene frames under each rule."""
    results = {}
    for outcome in ("wide", "strict"):
        def scores(condition, key):
            return {s: float(np.mean([f[condition]["scores"][key][outcome] for f in frames]))
                    for s, frames in group.items()}

        gaps = {}
        reports = {}
        for key, _, _ in RULES:
            edge, near = scores("edge", key), scores("near", key)
            gaps[key] = {s: near[s] - edge[s] for s in group}
            info = paired(edge, near, rng)
            if key != "continuous_2" and group:
                info["gap_change_vs_primary"] = paired(gaps["continuous_2"], gaps[key], rng)
                info["frame_flips_vs_primary"] = {}
                for condition in ("near", "edge"):
                    transitions = [(f[condition]["scores"]["continuous_2"][outcome],
                                    f[condition]["scores"][key][outcome])
                                   for frames in group.values() for f in frames]
                    info["frame_flips_vs_primary"][condition] = dict(
                        correct_to_wrong=sum(a and not b for a, b in transitions),
                        wrong_to_correct=sum(b and not a for a, b in transitions))
            reports[key] = info
        if group:
            interaction = {s: (gaps["label_1"][s]-gaps["label_2"][s])
                           -(gaps["continuous_1"][s]-gaps["continuous_2"][s]) for s in group}
            reports["rule_interaction"] = paired({s: 0 for s in group}, interaction, rng)
        results[outcome] = reports
    results["frames"] = sum(map(len, group.values()))
    return results


def summarize(rows, provenance):
    groups = {k: {} for k in ("isolated", "near_all", "near_clear", "edge_all", "edge_clear", "edge_not_clear")}
    strata = {}
    paired_groups = {k: {} for k in ("all", "near_clear", "both_clear_label_separated")}
    for mother in rows:
        scene = mother["scene_id"]
        for data in mother["frames"]:
            by_condition = data["conditions"]
            near, edge = (by_condition[c] for c in ("near", "edge"))
            key_rows = [("isolated", by_condition["isolated"]), ("near_all", near), ("edge_all", edge)]
            if near["clean_double"]:
                key_rows.append(("near_clear", near))
                paired_groups["near_clear"].setdefault(scene, []).append(by_condition)
            key_rows.append(("edge_clear" if edge["clean_double"] else "edge_not_clear", edge))
            paired_groups["all"].setdefault(scene, []).append(by_condition)
            if all(r["clean_double"] and r["label_gap"] == 2 for r in (near, edge)):
                paired_groups["both_clear_label_separated"].setdefault(scene, []).append(by_condition)
            for name, result in key_rows:
                groups[name].setdefault(scene, []).append(result)
            for condition, result in (("near", near), ("edge", edge)):
                key = (condition, result["spacing_band"], result["label_gap"], result["overlap_1"], result["overlap_2"])
                strata.setdefault(key, {}).setdefault(scene, []).append(result)
    rng = np.random.default_rng(191119)
    table = {key: group_summary(group, rng) for key, group in groups.items()}
    gaps = {key: gap_comparison(group, rng) for key, group in paired_groups.items()}
    gate = gaps["both_clear_label_separated"]["strict"]
    passes = (gate["continuous_2"]["n"] > 1 and gate["continuous_2"]["ci"][0] > 0
              and gate["continuous_2"]["delta_without_mother"] > 0 and gate["continuous_1"]["delta"] > 0)
    stratified = [{"condition": k[0], "spacing_band_hz": k[1], "label_gap": k[2],
                   "tolerance_overlap_1_hz": k[3], "tolerance_overlap_2_hz": k[4],
                   "mothers": len(g), "frames": sum(map(len, g.values())),
                   "ideal_candidate_counts": dict(Counter(len(r["ideal_candidates_hz"]) for f in g.values() for r in f)),
                   "rules": {rule: {o: mother_rate(g, lambda r: r["scores"][rule][o]) for o in ("wide", "strict")}
                             for rule, _, _ in RULES}}
                  for k, g in strata.items()]
    return dict(table=table, rule_gaps=gaps, strata=stratified, provenance=provenance,
                reproducible_gap_before_spectral_judge=passes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("edge", "audit", "summary"))
    parser.add_argument("study", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--readout", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.phase == "edge":
        score_edge(args.study, args.reference, args.output)
    elif args.phase == "audit":
        source_audit(args.reference, args.output)
    else:
        if args.readout is None:
            parser.error("--readout is required for summary")
        rows, provenance = read_frame_rows(args.reference, args.readout, args.output)
        write(args.output / "frame_scores.json", rows)
        result = summarize(rows, provenance)
        write(args.output / "summary.json", result)


if __name__ == "__main__":
    main()
