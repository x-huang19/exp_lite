"""Audit a single frozen direct-query validation readout and official per-mother results."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def hit(eligible, distance):
    """Maximize cardinality, breaking one-candidate conflicts on distance then source index."""
    assigned = eligible.any(axis=1)
    if len(assigned) == 2:
        conflict = assigned.all(axis=0) & (eligible.any(axis=0).sum(axis=0) == 1)
        closest = np.where(eligible, distance, np.inf).min(axis=1)
        keep_second = closest[1] < closest[0]
        assigned[0, conflict & keep_second] = False
        assigned[1, conflict & ~keep_second] = False
    return assigned


def summarize(group, mask, fields):
    for name, values in fields.items():
        group[name] += int((values & mask).sum())


def main(root, archive):
    run = root / "direct-line-query-32-20261123a"
    validation = root / "weak-line-data-scale-formal-20261120a/data/validation"
    records = read(validation / "manifest.json")
    scored = read(run / "direct-rows.json")
    official = read(archive / run.name / "validation/result.json")
    receipt = read(run / "readout.json")
    threshold = official["threshold"]
    assert [r["key"] for r in records] == [s["key"] for s in scored] == receipt["keys"]
    assert digest(validation / "manifest.json") == receipt["manifest"]
    assert digest(run / "readout.npz") == receipt["sha256"] == official["readout_sha256"]
    with np.load(run / "readout.npz", allow_pickle=False) as cache:
        hz, joint, state, existence, probabilities = (
            cache[k] for k in ("hz", "prob", "state", "instance", "state_probability")
        )
    assert hz.shape == (len(records), 32, 256)
    groups = defaultdict(Counter)
    scenes = Counter()
    frame_counts = Counter()
    misses = Counter()
    competing_states = Counter()
    double_labels = Counter()
    sample = None
    score_values = defaultdict(list)
    for i, (r, row) in enumerate(zip(records, scored)):
        if r["background"] == "real":
            continue
        view, = r["views"]
        path = validation / view["file"]
        assert digest(path) == view["sha256"]
        with np.load(path, allow_pickle=False) as labels:
            assert not bool(labels["native_background_unknown"])
            active, position, attribution, frequency = (
                labels[k] for k in ("activity", "position_valid", "attribution_valid", "f_hz")
            )
            observed_peaks = labels["mixture_peak_hz"]
        valid = active & position
        n, frames = valid.shape
        assert n == r["request"]["line_count"] and n <= 2
        e = existence[i, :, None]
        p = probabilities[i, :, :, 0]
        s = joint[i]
        np.testing.assert_allclose(s, e * p, rtol=1e-6, atol=0)
        assert np.array_equal(state[i], probabilities[i].argmax(axis=-1))
        in_band = np.isfinite(hz[i]) & (hz[i] >= 30) & (hz[i] <= 285)
        locatable = (state[i] == 0) & (s > 0) & in_band
        report = locatable & (s > threshold)
        d = np.abs(frequency[:, None, :] - hz[i][None, :, :])
        near = valid[:, None, :] & in_band & (d <= 0.75)
        raw = near & locatable
        pass_e = raw & (e > threshold)
        pass_p = raw & (p > threshold)
        pass_both = pass_e & pass_p
        final = raw & report
        geom_hit, raw_hit, e_hit, p_hit, both_hit, final_hit = (
            hit(candidates, d) for candidates in (near, raw, pass_e, pass_p, pass_both, final)
        )
        points = row["scores"]["points"]
        assert (int(valid.sum()), int(raw_hit.sum()), int(final_hit.sum())) == (
            points, row["scores"]["raw_hit"], row["scores"]["hit"]
        ), r["key"]
        scenes["known_mothers"] += 1
        scenes["with_truth"] += int(points > 0)
        scenes["with_truth_entirely_silent"] += int(points > 0 and not report.any())
        scenes["truth_in_entirely_silent_mothers"] += points * (not report.any())
        matrix = np.stack([valid.sum(0), final_hit.sum(0)])
        pairs, pair_counts = np.unique(matrix, axis=1, return_counts=True)
        for answers, count in zip(pairs.T, pair_counts):
            frame_counts["%d_truth_%d_matched" % tuple(answers)] += int(count)
        if not n:
            continue
        silent = ~report.any(axis=0)
        training_frequency = frequency.astype(np.float32)
        cells = (np.rint(training_frequency).astype(int) - 30).clip(0, 255)
        same = (cells[:, None, :] == cells[None, :, :]) & active[None, :, :]
        trusted = valid & (same.sum(axis=1) == 1) & attribution
        if n == 2:
            # Replay the matched-source state-label rule on validation labels, independently of scores.
            distances_to_sources = np.abs(observed_peaks[:, None, :] - training_frequency[None, :, :])
            own_peak = (np.abs(observed_peaks - training_frequency) <= .75) & (
                ((distances_to_sources <= .75) & active[None, :, :]).sum(axis=1) == 1
            )
            outside = active & ~position & own_peak
            bracketed = (np.cumsum(trusted, axis=-1) > 0) & (
                np.cumsum(trusted[:, ::-1], axis=-1)[:, ::-1] > 0
            )
            double_labels["active_own_peak_fails_position_label"] += int(outside.sum())
            double_labels["of_which_would_be_unresolved_if_matched"] += int((outside & bracketed).sum())
        can_assign = (trusted.sum(axis=1) >= 2)[:, None]
        train_eligible = trusted & can_assign
        loss = valid & ~final_hit
        fields = dict(truth=valid, geometry_hit=geom_hit, locatable_raw_hit=raw_hit,
                      e_alone_hit=e_hit, p_alone_hit=p_hit, both_separately_hit=both_hit,
                      final_hit=final_hit, missed=loss, misses_on_silent_frames=loss & silent,
                      misses_with_no_slot_e_above_threshold=loss & ~(e > threshold).any(),
                      trusted_but_too_few_anchors=trusted & ~can_assign)
        group_masks = {"overall": valid, ("isolated" if n == 1 else "double"): valid,
                       "training_center_positive_if_assigned": train_eligible,
                       "outside_training_center_positive": valid & ~train_eligible,
                       "group_" + r["request"]["group"]: valid}
        if n == 2:
            group_masks["double_one_truth_this_frame"] = valid & (valid.sum(axis=0) == 1)
            group_masks["double_two_truths_this_frame"] = valid & (valid.sum(axis=0) == 2)
        for group, mask in group_masks.items():
            summarize(groups[group], mask, fields)
        a, b = pass_e.any(axis=1), pass_p.any(axis=1)
        co = pass_both.any(axis=1)
        has_center, has_raw, has_final = (x.any(axis=1) for x in (near, raw, final))
        gates = loss & has_raw & ~has_final
        reasons = dict(no_geometric_candidate=loss & ~has_center,
                       no_locatable_winner_near=loss & has_center & ~has_raw,
                       one_candidate_assigned_to_other=loss & has_final,
                       both_factors_low=gates & ~a & ~b,
                       only_existence_low=gates & ~a & b,
                       only_locatable_low=gates & a & ~b,
                       factors_pass_on_different_slots_only=gates & a & b & ~co,
                       individually_pass_joint_too_low=gates & co)
        assert np.array_equal(sum(x.astype(int) for x in reasons.values()), loss)
        for key, mask in reasons.items():
            misses[key] += int(mask.sum())
        best = np.where(raw, s, -1).argmax(axis=1)
        ranks = np.arange(frames)
        unresolved = probabilities[i, best, ranks, 1]
        off = probabilities[i, best, ranks, 2]
        best_factors = {"e": existence[i][best], "p": p[best, ranks], "joint": s[best, ranks],
                        "unresolved": unresolved, "off": off}
        competing_states["unresolved_larger_than_off_at_best_score_blocked"] += int((gates & (unresolved > off)).sum())
        competing_states["off_larger_or_equal_at_best_score_blocked"] += int((gates & (off >= unresolved)).sum())
        for kind, mask in (("score_blocked", gates), ("reported", final_hit)):
            for name, val in best_factors.items():
                score_values[kind + "_" + name].append(val[mask])
        if n == 2 and sample is None:
            separated = np.abs(frequency[0] - frequency[1]) > 1.5
            condition = valid.all(axis=0) & raw_hit.all(axis=0) & silent & separated
            if condition.any():
                t = int(np.flatnonzero(condition)[0])
                details = []
                for source in np.flatnonzero(valid[:, t]):
                    slot = int(best[source, t])
                    details.append(dict(source=int(source), slot=slot, truth_hz=float(frequency[source, t]),
                                        predicted_hz=float(hz[i, slot, t]), existence=float(e[slot, 0]),
                                        locatable=float(p[slot, t]), joint=float(s[slot, t])))
                sample = dict(key=r["key"], frame=t, total_reported=int(report[:, t].sum()), lines=details)
    assert scenes["known_mothers"] == 2160
    for key in ("overall", "double", "isolated"):
        row = official["b"]["scores"][key]
        for ours, theirs in (("truth","points"),("locatable_raw_hit","raw_hit"),("final_hit","hit")):
            assert groups[key][ours] == row[theirs]
    assert sum(misses.values()) == groups["overall"]["missed"]
    quantiles = {k:np.quantile(np.concatenate(v), [.25,.5,.75]).tolist() for k,v in score_values.items()}
    out = dict(working_point=dict(threshold=threshold, fp_cap=official["budget"], tolerance_hz=.75),
               cohort="Synthetic, fully labelled validation mothers only. One truth is one eligible source-frame.",
               manifest_sha256=receipt["manifest"], head_sha256=receipt["head"], readout_sha256=receipt["sha256"],
               groups=groups, per_truth_first_failure=misses, scenes=scenes, frames=frame_counts,
               runner_up_state_of_best_score_blocked_candidate=competing_states,
               replay_of_label_rule_on_fully_annotated_double_scenes=double_labels,
               quantiles_q25_median_q75_among_best_joint_locatable_candidates=quantiles,
               first_frame_with_two_distinct_correct_candidates_but_no_report=sample)
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
