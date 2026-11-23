"""Frozen validation point trade-off for strict thresholds on the saved 32-query scores."""
import contextlib
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

with contextlib.redirect_stdout(sys.stderr):
    from scripts import single_band_frame_detection as frame


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def above(sorted_scores, threshold):
    return len(sorted_scores) - np.searchsorted(sorted_scores, threshold, side="right")


def score_events(scene, hz, probability, frozen):
    """First and second matched truth enter at these exact report scores (at most two truths)."""
    truth, _, times, scores, distance, known, _ = scene
    close = distance <= frame.TOLERANCE_HZ
    near = close.any(axis=0)
    # On this frozen synthetic cohort, ambiguous bands never contain a scorable truth hit.
    # Consequently FP = known reports - TP, and duplicate FP = known near reports - TP.
    assert known[near].all()
    known_scores = scores[known]
    near_scores = scores[near]
    empty = np.empty(0, dtype=scores.dtype)
    if len(truth) == 0:
        return dict(known=known_scores, near=near_scores, first=empty, second=empty)
    ti, slot = np.nonzero(np.isfinite(hz.T) & (hz.T >= 30.) & (hz.T <= 285.) & (probability.T > 0.))
    assert np.array_equal(ti, times)
    # A positive entry is both a state-winning report and within the official truth tolerance.
    by_source = np.zeros((len(truth), 256, hz.shape[0]), dtype=scores.dtype)
    by_source[:, times, slot] = np.where(close, scores, 0)
    best = by_source.max(axis=-1)
    first = best.max(axis=0)
    second = np.zeros(256, dtype=scores.dtype)
    if len(truth) == 2:
        winners = by_source.argmax(axis=-1)
        runner_up = np.partition(by_source, -2, axis=-1)[:, :, -2]
        distinct = np.minimum(best[0], best[1])
        shared = np.maximum(np.minimum(runner_up[0], best[1]),np.minimum(best[0], runner_up[1]))
        second = np.where(winners[0] != winners[1], distinct, shared)
    else:
        assert len(truth) == 1
    # Every frozen baseline hit remains matchable at a lower threshold. In a frame
    # with one original hit, the original candidate was exclusive to that source.
    assert np.array_equal((best > frozen).sum(axis=0),
                          (first > frozen).astype(int) + (second > frozen))
    return dict(known=known_scores, near=near_scores, first=first[first > 0], second=second[second > 0])


def sorted_fields(chunks):
    return {key:np.sort(np.concatenate(values)) for key,values in chunks.items()}


def counts(fields, threshold):
    first = above(fields["first"],threshold)
    double = above(fields["second"],threshold)
    hit = first + double
    return dict(tp=int(hit), fp=int(above(fields["known"],threshold) - hit),
                duplicate=int(above(fields["near"],threshold) - hit), both=int(double))


def weak_hits(items, threshold):
    return sum(int(frame.match_frame(np.where(s > threshold, d, np.inf))[0] >= 0) for d,s in items)


def main(work, archive):
    job = work / "direct-line-query-32-20261123a"
    split = work / "weak-line-data-scale-formal-20261120a/data/validation"
    published = archive / job.name / "validation"
    official = read(published / "result.json")
    baselines = read(archive / "dense-fldnet-budget-switch-validation-20261123a/main-table.json")
    reference = baselines["groups"]["validation"]["groups"]["overall"]
    receipt = read(job / "readout.json")
    records = read(split / "manifest.json")
    rows = read(job / "direct-rows.json")
    assert receipt["keys"] == [r["key"] for r in records] == [r["key"] for r in rows]
    assert sha(split / "manifest.json") == receipt["manifest"]
    assert sha(job / "readout.npz") == official["readout_sha256"] == receipt["sha256"]
    assert sha(Path(frame.__file__)) == sha(published / "source/scripts/single_band_frame_detection.py")
    base = official["b"]["scores"]
    locked = official["threshold"]
    with np.load(job / "readout.npz") as data:
        hz, prob, state = (data[k] for k in ("hz", "prob", "state"))
    assert hz.shape == prob.shape == state.shape == (len(records),32,256)
    chunks = defaultdict(lambda: defaultdict(list))
    weak_scenes = defaultdict(list)
    scenes = []
    for i,(r, row) in enumerate(zip(records, rows)):
        real = frame.trial_is_unknown(r)
        protected = r["event"].get("visible",[]) if r["request"]["group"] == "natural" else []
        if real and not protected:
            continue
        view, = r["views"]
        path = split / view["file"]
        assert sha(path) == view["sha256"]
        labels = dict(zip(frame.LABELS, frame.load_arrays(path,frame.LABELS)))
        winning = np.where(state[i] == 0, prob[i], 0.)
        scene = frame.prepare(r, labels, hz[i], winning, floor=0.)
        _,weak,times,scores,distance,_,hit_groups = scene
        if protected:
            seen = set()
            group = "near_real" if real else "near_synthetic"
            for indices in hit_groups:
                t = int(times[indices[0]])
                if weak[t]:
                    weak_scenes[group].append((distance[:, indices].copy(),scores[indices].copy()))
                    seen.add(t)
            for t in set(protected) - seen:
                weak_scenes[group].append((np.empty((len(labels["f_hz"]),0)),np.empty(0)))
        if real:
            continue
        n = r["request"]["line_count"]
        group = ["empty","isolated","double"][n]
        vals = score_events(scene, hz[i], winning, locked)
        hits = sum(int((vals[key] > locked).sum()) for key in ("first","second"))
        expected = row["scores"]
        assert (len(vals["first"])+len(vals["second"]), hits, int((vals["known"]>locked).sum())-hits,
                int((vals["near"]>locked).sum())-hits) == (
                    expected["raw_hit"],expected["hit"],expected["fp"],expected["duplicates"]), r["key"]
        for key,v in vals.items():
            chunks[group][key].append(v)
        scenes.append(scene)
    assert len(scenes) == base["overall"]["mothers"] == 2160
    by_group = {g:sorted_fields(x) for g,x in chunks.items()}
    del chunks
    fields = {k:np.sort(np.concatenate([g[k] for g in by_group.values()])) for k in by_group["double"]}
    all_tp = np.sort(np.concatenate([fields["first"],fields["second"]]))
    # Just below each distinct positive TP score admits its entire tie group.
    # This is the highest representable float32 threshold admitting these TPs.
    tau = np.nextafter(np.unique(all_tp), np.float32(0.))
    tp = above(all_tp, tau)
    fp = above(fields["known"], tau) - tp
    assert np.all(np.diff(tp)<0) and np.all(np.diff(fp)<=0)
    eligible = lambda cap: float(tau[np.flatnonzero(fp<=cap)[0]])
    reach = lambda target: float(np.nextafter(all_tp[-target],np.float32(0.)))
    budget = official["budget"]
    base_tp = base["overall"]["hit"]
    assert counts(fields,eligible(budget)) == counts(fields,locked)
    assert base["overall"]["raw_hit"] == len(all_tp)
    quota = base_tp + (len(all_tp)-base_tp+1)//2
    fld_target = reference["fldnet"]["hit"]
    milestones = {"frozen":locked, "budget_plus_10_percent":eligible(int(budget*1.1)),
        "threshold_0.70":0.70, "double_fp_budget":eligible(2*budget),
        "half_of_score_blocked":reach(quota), "fldnet_tp":reach(fld_target),
        "all_recoverable_min_fp":reach(len(all_tp)), "threshold_zero":0.}
    output = {}
    for key, level in milestones.items():
        metrics = counts(fields,level)
        metrics.update(threshold=level, added_tp=metrics["tp"]-base_tp, added_fp=metrics["fp"]-budget,
                       false_per_1000=metrics["fp"]*1000/base["overall"]["frames"],
                       recall=metrics["tp"]/base["overall"]["points"], groups={})
        for group, vals in by_group.items():
            metrics["groups"][group] = counts(vals,level)
        for group, items in weak_scenes.items():
            assert len(items) == base[group]["points"]
            metrics[group] = weak_hits(items,level)
        output[key] = metrics
    for g in weak_scenes:
        assert output["frozen"][g] == base[g]["hit"] and output["threshold_zero"][g] == base[g]["raw_hit"]
    assert output["frozen"]["tp"] == base_tp and output["frozen"]["fp"] == budget
    assert output["frozen"]["duplicate"] == base["overall"]["duplicates"]
    assert output["frozen"]["both"] == 32472
    # Directly validate the most consequential non-original threshold with the unmodified scorer.
    target_row = output["fldnet_tp"]
    direct = Counter()
    for scene in scenes:
        direct.update(frame.score_scene(scene,target_row["threshold"]))
    assert (direct["hit"],direct["fp"],direct["duplicates"],direct["points"]) == (
        target_row["tp"],target_row["fp"],target_row["duplicate"],base["overall"]["points"])
    # If the last score tie is excluded, the target is not met.
    next_level = float(np.nextafter(np.float32(target_row["threshold"]),np.float32(np.inf)))
    just_above = counts(fields,next_level)
    assert just_above["tp"] < fld_target <= target_row["tp"]
    assert target_row["fp"] == int(fp[tp >= fld_target].min())
    # Sample the full exact staircase at specified FP budgets for visualization only.
    caps = np.geomspace(budget,output["threshold_zero"]["fp"],360)
    curve_indices = np.unique([np.searchsorted(-fp,-c,side="left") for c in caps]).astype(int)
    curve = [dict(fp=int(fp[j]), tp=int(tp[j])) for j in curve_indices[::-1]]
    result=dict(official_threshold=locked, fp_budget=budget, truth_points=base["overall"]["points"],
        known_frames=base["overall"]["frames"], official_peak_state="LOCATABLE must win throughout",
        comparison="strict joint score > threshold; validation only; complete synthetic cohort for false alarms",
        thresholds_for_required_tp="float32 nextafter(pivotal retained score, 0), ties retained together",
        known_candidates_near_any_scorable_truth_are_known=True,
        baseline_truth_identities_preserved_when_lowering=True,
        input_hash=dict(readout=receipt["sha256"],manifest=receipt["manifest"],head=receipt["head"],
                        official_scorer=sha(Path(frame.__file__))),
        original_reference={k:reference[k] for k in ("fldnet","dense_h")},
        diagnostic_rows=output, just_excluding_last_group_at_fldnet_target=just_above,
        official_direct_confirmation_at_fldnet=dict(hit=direct["hit"],fp=direct["fp"],duplicates=direct["duplicates"]),
        curve=curve)
    print(json.dumps(result,indent=2,sort_keys=True))


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
