"""Compare frequency readouts on the same archived B candidates."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.motion_calibrated_train import sha, write
from scripts.motion_continuity_evaluate import bootstrap_pairs, joined
from scripts.weak_line_lag_selection import CONDITIONS, PHASES, frozen_dataset
from src.data.training_batch import SpecLineDataBatch
from src.metrics.paired_scene_evaluator import _match, _runs


METHODS = ("integer", "midpoint", "interpolated")


def interpolate(amplitude, peaks, assigned):
    k = peaks[assigned]
    midpoint = k + .5
    if k + 1 >= len(amplitude):
        return midpoint, "spectrum_edge"
    a, b = amplitude[k:k+2]
    if not np.isfinite([a, b]).all() or min(a, b) <= 0:
        return midpoint, "invalid_amplitude"
    if a == b:
        return midpoint, "endpoint_tie"
    j = k if a > b else k + 1
    if j == 0 or j + 1 >= len(amplitude):
        return midpoint, "spectrum_edge"
    triple = amplitude[j-1:j+2].astype(np.float64)
    if not np.isfinite(triple).all() or (triple <= 0).any():
        return midpoint, "invalid_amplitude"
    left, center, right = np.log(triple)
    if center <= max(left, right):
        return midpoint, "no_strict_peak"
    displacement = .5 * (left - right) / (left - 2*center + right)
    result = float(j + displacement)
    if not np.isfinite(result) or abs(displacement) > .5:
        return midpoint, "invalid_displacement"
    if ((assigned > 0 and result <= (peaks[assigned-1] + k + 1) / 2)
            or (assigned + 1 < len(peaks) and result >= (k + peaks[assigned+1] + 1) / 2)):
        return midpoint, "candidate_boundary"
    return result, None


def lock_frames(dataset, logits, identity):
    """Recover the original batch fingerprint and assign each peak exactly once."""
    fingerprint = hashlib.sha256()
    rows = []
    for offset in range(0, len(dataset), 4):
        samples = [dataset[i] for i in range(offset, offset + 4)]
        batch = SpecLineDataBatch.default_collate_fn(samples)
        for value in (batch.network_input, batch.ground_truth, batch.valid_mask):
            fingerprint.update(value.contiguous().numpy())
        fingerprint.update(json.dumps(list(batch.keys)).encode())
        for local in (0, 2):
            index = offset + local
            descriptor = dataset.rows[index][0]
            windows = [(s.network_input[0], s.ground_truth[0], s.valid_mask[0], s.metadata)
                       for s in samples[local:local+2]]
            m1, m2 = (part[3] for part in windows)
            assert (m1["start"], m2["start"]) == (0, 128)
            assert all(m1[k] == m2[k] for k in ("master_scene_id", "condition"))
            amplitude, label, valid, meta = joined(windows)
            score = torch.from_numpy(np.concatenate(logits[index:index+2, 0], axis=0)).sigmoid()
            tracks = meta["line_tracks"]
            target = meta["target_component_id"]
            neighbor = next((i for i, t in enumerate(tracks) if t["role"] == "background_neighbor"), None)
            assert (neighbor is None) == (m1["condition"] == "isolated")
            begin, end = m1["fade_start_frame"], m1["fade_end_frame"]
            ramp = descriptor["ramp"]
            assert 0 <= begin-ramp < begin < end < end+ramp <= len(score)
            spans = (range(begin-ramp, begin), range(begin, end), range(end, end+ramp))
            for phase, span in zip(PHASES, spans):
                for t in span:
                    truth = [float(track["f_emit_hz"][t]) for track in tracks]
                    assert all(valid[t, int(hz)] and label[t, int(hz)] for hz in truth)
                    candidates = _runs(score[t], identity["threshold"])
                    assignment = _match(truth, candidates, 2.0)
                    rows.append(dict(scene_id=m1["master_scene_id"], condition=m1["condition"], phase=phase,
                                     frame=t, target_component=target, neighbor_component=neighbor,
                                     strong_hit=neighbor in assignment if neighbor is not None else None,
                                     truth_hz=truth[target], candidate_peaks_hz=[int(x["center"]) for x in candidates],
                                     assigned_candidate=assignment.get(target), assignment=assignment,
                                     amplitude=amplitude[t].numpy().copy() if target in assignment else None))
    assert fingerprint.hexdigest() == identity["input_sha256"], "baseline input/order fingerprint changed"
    return rows


def verify_anchors(rows):
    near = {p: [r for r in rows if r["condition"] == "near" and r["phase"] == p] for p in PHASES}
    hits = {p: [r for r in group if r["assigned_candidate"] is not None] for p, group in near.items()}
    observed = [(len(hits[p]), len(near[p])) for p in PHASES]
    joint = [r for r in hits["plateau"] if r["strong_hit"]]
    error = {}
    for name, pool in (("all_weak_hits", hits["plateau"]), ("joint_hits", joint)):
        offsets = np.array([r["candidate_peaks_hz"][r["assigned_candidate"]] - r["truth_hz"] for r in pool])
        error[name] = [float(np.abs(offsets).mean()), float(np.abs(offsets + .5).mean())]
    print(f"baseline near hits={observed}, joint plateau={len(joint)}, frame MAE={error}", flush=True)
    assert observed == [(655, 655), (3829, 3871), (652, 655)] and len(joint) == 3792
    assert tuple(round(x, 3) for x in error["all_weak_hits"]) == (.504, .275)
    return dict(near_phase_hits=dict(zip(PHASES, observed)), near_plateau_joint=len(joint), near_plateau_frame_mae=error)


def apply_readout(rows):
    for row in rows:
        amplitude = row.pop("amplitude")
        assigned = row["assigned_candidate"]
        row["error_hz"] = row["readout_hz"] = row["fallback"] = None
        if assigned is not None:
            peaks = row["candidate_peaks_hz"]
            interpolated, fallback = interpolate(amplitude, peaks, assigned)
            values = [peaks[assigned], peaks[assigned] + .5, interpolated]
            row.update(readout_hz=values, error_hz=[x - row["truth_hz"] for x in values], fallback=fallback)


def pair(left, right, scenes, rng):
    left, right = np.array(left), np.array(right)
    result = bootstrap_pairs(left, right, rng)
    differences = right - left
    most_influential = int(np.argmax(abs(differences - differences.mean())))
    result.update(most_influential_mother=scenes[most_influential],
                  delta_without_mother=float(np.delete(differences, most_influential).mean()),
                  positive_mothers=int((differences > 0).sum()),
                  negative_mothers=int((differences < 0).sum()))
    return result


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["condition"], row["phase"]), {}).setdefault(row["scene_id"], []).append(row)

    def errors(frames):
        return np.array([r["error_hz"] for r in frames if r["error_hz"] is not None], dtype=float).reshape(-1, len(METHODS))

    rng = np.random.default_rng(191119)
    table = {}
    means = {}
    for condition in CONDITIONS:
        table[condition] = {}
        for phase in PHASES:
            group = groups[condition, phase]
            samples = [r for frames in group.values() for r in frames]
            scene_errors = {s: errors(f) for s, f in group.items() if any(r["error_hz"] is not None for r in f)}
            means[condition, phase] = {s: abs(value).mean(axis=0) for s, value in scene_errors.items()}
            absolute = np.array(list(means[condition, phase].values()))
            signed = np.array([value.mean(axis=0) for value in scene_errors.values()])
            frame_errors = np.concatenate(list(scene_errors.values()))
            fallback = Counter(r["fallback"] for r in samples if r["fallback"])
            table[condition][phase] = dict(
                valid_mothers=len(group), matched_mothers=len(scene_errors), weak_hits=len(frame_errors),
                valid_weak_frames=len(samples),
                strong_hits=sum(r["strong_hit"] for r in samples) if condition != "isolated" else None,
                joint_hits=sum(r["strong_hit"] and r["error_hz"] is not None for r in samples)
                if condition != "isolated" else None,
                fallback_reasons=dict(fallback), fallback_frames=sum(fallback.values()),
                mae_hz=dict(zip(METHODS, absolute.mean(axis=0).tolist())),
                bias_hz=dict(zip(METHODS, signed.mean(axis=0).tolist())),
                frame_p90_hz=dict(zip(METHODS, np.quantile(abs(frame_errors), .90, axis=0).tolist())),
                interpolation_minus_midpoint_hz=pair(absolute[:, 1], absolute[:, 2], list(scene_errors), rng),
            )
    near = {p: means["near", p] for p in PHASES}
    common = sorted(set.intersection(*(set(x) for x in near.values())))
    transition = [(np.mean([near[p][s] for p in ("descent", "recovery")], axis=0), near["plateau"][s]) for s in common]
    near_group, iso_group = (groups[c, "plateau"] for c in ("near", "isolated"))
    common_scenes, scene_pairs = [], []
    common_frames = 0
    for scene, near_rows in near_group.items():
        iso_rows = iso_group[scene]
        assert [(r["frame"], r["truth_hz"]) for r in near_rows] == [(r["frame"], r["truth_hz"]) for r in iso_rows]
        hits = [(a["error_hz"], b["error_hz"]) for a, b in zip(iso_rows, near_rows)
                if a["error_hz"] is not None and b["error_hz"] is not None]
        if hits:
            common_frames += len(hits)
            common_scenes.append(scene)
            scene_pairs.append(np.abs(hits).mean(axis=0))
    contrasts = {}
    for key, values, scenes in (("plateau_minus_mean_descent_recovery", transition, common),
                                ("near_minus_isolated_common_plateau_hits", scene_pairs, common_scenes)):
        array = np.asarray(values)
        contrasts[key] = {method: pair(array[:, 0, i], array[:, 1, i], scenes, rng)
                          for i, method in enumerate(METHODS)}
        if key.startswith("near_minus"):
            contrasts[key]["matched_frames"] = common_frames
        contrasts[key]["passes_model_gate"] = all(
            contrasts[key][m]["delta"] >= .10 and contrasts[key][m]["ci"][0] > 0
            and contrasts[key][m]["delta_without_mother"] > 0 for m in METHODS[1:])
    plateau = [r for frames in near_group.values() for r in frames if r["error_hz"] is not None]
    by_fallback = {}
    for name, selection in (("fallback", [r for r in plateau if r["fallback"]]),
                            ("successful", [r for r in plateau if r["fallback"] is None])):
        abs_errors = np.abs(errors(selection))
        by_fallback[name] = dict(frames=len(selection), mothers=len({r["scene_id"] for r in selection}),
                                 frame_mae_hz=dict(zip(METHODS, abs_errors.mean(axis=0).tolist())) if len(selection) else None)
    return dict(table=table, contrasts=contrasts, near_plateau_by_fallback=by_fallback)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert (args.reference / "terminal.txt").read_text() == "phase=complete\nexit=0\n"
    identity_path = args.reference / "replay_identity.json"
    identity = json.loads(identity_path.read_text())
    assert identity["threshold"] == .6703 and identity["validation_windows"] == 720
    assert identity["lag_seconds"][0] == 0
    logits_path = args.reference / "owned_logits.npy"
    assert sha(logits_path) == identity["scores_sha256"]
    dataset = frozen_dataset(args.reference / "frozen_val", identity["manifest_sha256"])
    logits = np.load(logits_path, mmap_mode="r")
    assert logits.shape == (720, len(identity["lag_seconds"]), 192, 256) and logits.dtype == np.float32
    rows = lock_frames(dataset, logits, identity)
    anchors = verify_anchors(rows)
    apply_readout(rows)
    result = summarize(rows)
    with (args.output / "frame_candidates.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    write(args.output / "summary.json", dict(result, identity=identity, anchors=anchors,
          identity_sha256=sha(identity_path), candidates_sha256=sha(args.output / "frame_candidates.jsonl")))


if __name__ == "__main__":
    main()
