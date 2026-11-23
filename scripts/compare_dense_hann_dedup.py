"""One fixed adjacent-cell suppression check on validation and multiline development."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts import single_band_frame_detection as frame
from scripts.audit_single_band_scale_development import sha
from scripts.single_band_dense_evaluate import checked_weights, predict_once
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_train import publish_json
from src.model.single_band_dense_hann import DENSE_HANN
from src.model.weak_line_single_band import GRID_HZ


RADIUS = frame.TOLERANCE_HZ


def suppress(hz, prob, threshold, *, rank=None):
    """Keep the highest score within an adjacent-cell conflict, preserving coordinates."""
    active = prob > threshold
    if rank is None:
        rank = prob
    conflict = active[:-1] & active[1:] & (abs(hz[1:] - hz[:-1]) <= RADIUS)
    removed = np.zeros_like(active)
    for t in np.flatnonzero(conflict.any(axis=0)):
        cells = np.flatnonzero(active[:, t])
        for cell in cells[np.argsort(-rank[cells, t], kind="stable")]:
            if removed[cell, t]:
                continue
            if cell > 0 and conflict[cell-1, t] and rank[cell-1, t] < rank[cell, t]:
                removed[cell-1, t] = True
            if cell < len(hz)-1 and conflict[cell, t] and rank[cell+1, t] <= rank[cell, t]:
                removed[cell+1, t] = True
    return removed


def matched_cells(scene):
    target, _, time, _, distance, _, groups = scene
    result = np.full(target.shape, -1, dtype=int)
    for ids in groups:
        assigned = frame.match_frame(distance[:, ids])
        valid = assigned >= 0
        result[valid, time[ids[0]]] = ids[assigned[valid]]
    return result


def describe(pairs):
    array = np.asarray(pairs, dtype=float).reshape(-1, 5)
    raw_gap, final_gap, anchors_in_truth, score_gap, truth_gap = array.T
    return dict(count=len(array),
                grid_gap_counts=dict(Counter(str(int(x)) for x in raw_gap)),
                refined_gap_quantiles_hz=np.quantile(final_gap, [.05,.5,.95,1.]).tolist() if len(array) else [],
                score_gap_quantiles=np.quantile(score_gap, [.05,.5,.95,1.]).tolist() if len(array) else [],
                truth_gap_quantiles_hz=np.quantile(truth_gap, [.05,.5,.95,1.]).tolist() if len(array) else [],
                original_anchors_in_truth_window=dict(Counter(str(int(x)) for x in anchors_in_truth)),
                refined_distance_at_most_radius=int((final_gap <= RADIUS).sum()),
                pair_triggers_rule=int(((raw_gap == 1) & (final_gap <= RADIUS)).sum()))


def inspect_pairs(record, sample, scene, hz, prob, threshold, matched, pairs):
    _, weak, time, scores, distance, known, groups = scene
    _, cell = np.nonzero((prob > threshold).T)
    if len(cell) != len(time):
        raise ValueError("dense candidates are missing an original grid coordinate")
    frequencies = hz[cell, time]
    truth = sample["f_hz"]
    for ids in groups:
        t = time[ids[0]]
        assigned = np.flatnonzero(matched[:, t] >= 0)
        winners = matched[assigned, t]
        if len(winners) == 2 and record["request"]["group"] == "natural":
            true_gap = abs(truth[0,t] - truth[1,t])
            if 1.5 <= true_gap < 3.:
                a,b = winners
                entry = (abs(cell[a]-cell[b]), abs(frequencies[a]-frequencies[b]),
                         sum(abs(GRID_HZ[cell[winners]]-truth[assigned,t]) <= RADIUS),
                         abs(scores[a]-scores[b]), true_gap)
                key = "double_" + record["background"]
                pairs[key].append(entry)
                if weak[t]:
                    pairs[key+"_weak"].append(entry)
        if not known[ids].any():
            continue
        for candidate in np.setdiff1d(ids[known[ids]], winners, assume_unique=True):
            supports = distance[assigned, candidate]
            if not (supports <= RADIUS).any():
                continue
            which = int(supports.argmin())
            winner, source = winners[which], assigned[which]
            cells = cell[[candidate, winner]]
            anchor_hits = sum(abs(GRID_HZ[cells]-truth[source,t]) <= RADIUS)
            pairs["duplicates"].append((abs(cells[0]-cells[1]),
                                        abs(frequencies[candidate]-frequencies[winner]), anchor_hits,
                                        abs(scores[candidate]-scores[winner]), 0.))


def compare(record, sample, hz, prob, threshold, include=None):
    if (hz.shape != (len(GRID_HZ), 256) or not np.isfinite(hz).all()
            or (abs(hz - GRID_HZ[:,None]) > .5).any()):
        raise ValueError("candidate frequency differs from its native ±.5 Hz cell")
    removed = suppress(hz, prob, threshold)
    if include is not None:
        sample = dict(sample, position_valid=sample["position_valid"] & include)
        record = dict(record, event=dict(visible=[t for t in record["event"]["visible"] if include[t]]))
        hz = np.where(include, hz, np.nan)
    before = frame.prepare(record, sample, hz, prob, floor=threshold)
    after = frame.prepare(record, sample, np.where(removed, np.nan, hz), prob, floor=threshold)
    base, changed = (frame.score_scene(scene, threshold) for scene in (before, after))
    return before, after, base, changed, int(removed[:, include].sum() if include is not None else removed.sum())


def validation(data, job, lock, validation_sha):
    records, samples, digest = frame.read_labels(data, "validation")
    if digest != lock["manifest_sha256"]:
        raise ValueError("validation labels differ from the lock")
    archive = lock["arms"][DENSE_HANN]
    threshold = archive["threshold"]
    cache = job/"candidates"/"validation"/DENSE_HANN
    receipt = read(cache/"receipt.json")
    if (receipt["keys"] != [r["key"] for r in records] or receipt["manifest_sha256"] != digest
            or receipt["checkpoint_sha256"] != archive["checkpoint_sha256"]
            or sha(cache/"predictions.npy") != receipt["candidates_sha256"]):
        raise ValueError("validation candidate provenance differs")
    predictions = np.load(cache/"predictions.npy", mmap_mode="r", allow_pickle=False)
    if predictions.shape != (len(records), 2, len(GRID_HZ), 256):
        raise ValueError("unexpected validation cache shape")
    names = ["duplicates", *(f"double_{bg}{suffix}" for bg in ("synthetic","real") for suffix in ("","_weak"))]
    pairs = {key: [] for key in names}
    a,b,transitions = [],[],[]
    dual = Counter()
    suppressed = 0
    for r,s,(hz,prob) in zip(records,samples,predictions):
        before,after,base,changed,dropped = compare(r,s,hz,prob,threshold)
        raw = matched_cells(before)
        inspect_pairs(r,s,before,hz,prob,threshold,raw,pairs)
        a.append(base)
        b.append(changed)
        suppressed += dropped
        if r["request"]["group"] != "natural":
            continue
        new = matched_cells(after)
        truth_gap = abs(s["f_hz"][0] - s["f_hz"][1])
        close = (truth_gap >= 1.5) & (truth_gap < 3.)
        both = (raw >= 0).all(axis=0) & close
        lost_dual = both & (new < 0).any(axis=0)
        label = r["background"]
        dual[label+"_before"] += int(both.sum())
        dual[label+"_lost"] += int(lost_dual.sum())
        weak = before[1]
        changes = weak & ((raw[0] >= 0) != (new[0] >= 0))
        for t in np.flatnonzero(changes):
            transitions.append(dict(key=r["key"],frame=int(t),background=label,
                                    before=bool(raw[0,t]>=0),after=bool(new[0,t]>=0),
                                    truth_hz=s["f_hz"][:,t].tolist()))
    figures = [frame.summarize(records, rows) for rows in (a,b)]
    for name in frame.COHORTS:
        for f in figures:
            f[name].pop("raw_hit")
        if figures[0][name] != archive[name]:
            raise ValueError(f"baseline did not reproduce the locked {name} metrics")
    if len(pairs["duplicates"]) != figures[0]["overall"]["duplicates"]:
        raise ValueError("duplicate pair ledger disagrees with official scoring")
    for name,count in dual.items():
        if name.endswith("_before") and count != len(pairs["double_"+name[:-7]]):
            raise ValueError("distinct-line pair count differs")
    return dict(validation_sha256=validation_sha, candidate_sha256=receipt["candidates_sha256"],
                threshold=threshold, radius_hz=RADIUS, suppressed_candidates=suppressed,
                baseline=figures[0],dedup=figures[1], geometry={k:describe(v) for k,v in pairs.items()},
                paired=frame.paired(records,a,b), true_near_pairs=dict(dual), weak_transitions=transitions)


def development(job, dev, out, lock, validation_sha):
    summary_path = dev/"data-audit.json"
    summary = read(summary_path)
    plan = read(dev/"plan.json")
    if (not summary["passed"] or sha(dev/"plan.json") != summary["plan_sha256"]
            or plan["roots"] != list(range(26126001, 26126017))):
        raise ValueError("expected the earlier independent-of-training multiline development cohort")
    archive = lock["arms"][DENSE_HANN]
    threshold = archive["threshold"]
    training = read(job/"arms"/DENSE_HANN/"training.json")
    ckpt, weights = checked_weights(job, DENSE_HANN, training)
    if ckpt != archive["checkpoint_sha256"]:
        raise ValueError("development must use the frozen validation weights")
    files, records = [],[]
    fields = (*frame.LABELS,"clean_position_valid")
    for mother in summary["rows"]:
        for view in mother["views"]:
            if view["count"] not in (5,6):
                continue
            path = dev/view["file"]
            if sha(path) != view["sha256"]:
                raise ValueError(f"development file checksum mismatch: {path}")
            files.append(path)
            records.append(dict(key=path.stem, background="synthetic",recipe=mother["recipe"],
                                family=mother["key"],request=dict(group="natural",line_count=view["count"]),
                                event=dict(visible=mother["common_all_lines_visible_weak_frames"])))
    predictions = predict_once(out/"development-candidates"/DENSE_HANN, weights, DENSE_HANN,
        files,[r["key"] for r in records],dict(checkpoint_sha256=ckpt,development_sha256=sha(summary_path)))
    results = {name: {k:Counter() for k in ("all","5","6")} for name in ("baseline","dedup")}
    for r,path,(hz,prob) in zip(records,files,predictions):
        sample = dict(zip(fields,frame.load_arrays(path,fields)))
        include = (sample["activity"] & sample["position_valid"] & sample["clean_position_valid"]).sum(0)>4
        before,after,base,changed,_ = compare(r,sample,hz,prob,threshold,include)
        for name,scene,row in (("baseline",before,base),("dedup",after,changed)):
            tp = (matched_cells(scene) >= 0).sum(axis=0)
            count = sum(include)
            stats = Counter({k:row[k] for k in ("points","hit","duplicates","fp","weak_points","weak_hit")})
            stats.update(frames=int(count), exactly_five=int((tp==5).sum()), exactly_six=int((tp==6).sum()))
            for key in ("all",str(r["request"]["line_count"])):
                results[name][key].update(stats)
    return dict(cohort="multiline_development_r2", mothers=len(summary["rows"]),views=len(records),
                validation_sha256=validation_sha, development_sha256=sha(summary_path),threshold=threshold,
                checkpoint_sha256=ckpt, scores=results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("validation","development"))
    parser.add_argument("--job",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    path=args.job/"validation.json"
    lock=read(path)
    validation_sha=sha(path)
    if args.stage == "validation":
        report=validation(args.data,args.job,lock,validation_sha)
    else:
        if read(args.out/"validation.json")["validation_sha256"] != validation_sha:
            raise ValueError("complete frozen validation before the development check")
        report=development(args.job,args.data,args.out,lock,validation_sha)
    publish_json(args.out/f"{args.stage}.json",report)


if __name__ == "__main__":
    main()
