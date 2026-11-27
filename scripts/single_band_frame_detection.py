"""Score frozen single-band candidates without trajectory IDs."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from scripts import single_band_fldnet_baseline as fldnet
from scripts import single_band_paper_evaluate as paper
from scripts import single_band_scale_evaluate as formal
from scripts.single_band_scale_evaluate_fast import ParallelRows
from scripts.single_band_scale_train import publish_json


TOLERANCE_HZ = .75
LABELS = ("f_hz", "activity", "position_valid", "position_interval_hz", "native_background_unknown")
COHORTS = ("overall", "empty", "isolated", "double", "near_synthetic", "near_real")


def match_frame(distance):
    """Match as many truths as possible, then minimize their total frequency error."""
    lines, count = distance.shape
    if lines == 0 or count == 0:
        return np.full(lines, -1, dtype=int)
    if lines == 1:
        best = int(distance[0].argmin())
        return np.array([best if distance[0, best] <= TOLERANCE_HZ else -1])
    if lines > 2:
        eligible = np.where(distance <= TOLERANCE_HZ, distance, np.inf)
        # Each truth has an unmatched option. Its cost exceeds every possible
        # difference in summed localization error, so cardinality comes first.
        unmatched = np.full((lines, lines), (lines + 1) * TOLERANCE_HZ)
        _, columns = linear_sum_assignment(np.concatenate((eligible, unmatched), axis=1))
        return np.where(columns < count, columns, -1)
    first, second = distance.argmin(axis=1)
    eligible = distance[[0,1], [first,second]] <= TOLERANCE_HZ
    if not eligible.all() or first != second:
        return np.where(eligible, [first, second], -1)
    # With two truths, one of the two closest candidates per truth suffices.
    # Stable ordering gives priority to truth row, then original candidate order.
    choices = [list(i[row[i] <= TOLERANCE_HZ]) + [-1] for row in distance
               for i in [np.argsort(row, kind="stable")[:2]]]
    def rank(pair):
        matched = [(line,j) for line,j in enumerate(pair) if j >= 0]
        return (-len(matched), sum(distance[i,j] for i,j in matched),
                tuple(j if j >= 0 else count for j in pair))
    return np.array(min((x for x in product(*choices) if x[0] < 0 or x[0] != x[1]), key=rank))


def assign_reports(truth, eligible, reports):
    """Return per-source hits and reports remaining after one-to-one matching."""
    reports = reports[np.isfinite(reports)]
    sources = np.flatnonzero(eligible)
    assignment = match_frame(abs(truth[sources, None] - reports))
    found = assignment >= 0
    hits = np.zeros(len(truth), dtype=bool)
    hits[sources[found]] = True
    unmatched = np.ones(len(reports), dtype=bool)
    unmatched[assignment[found]] = False
    return hits, reports[unmatched]


def prepare(record, sample, hz, probability, *, floor=None):
    if hz.shape != probability.shape or hz.ndim != 2 or hz.shape[1] != 256:
        raise ValueError("expected candidate rows on the frozen 256-frame grid")
    finite = np.isfinite(hz)
    if not np.isfinite(probability[finite]).all() or np.any((probability[finite] < 0) | (probability[finite] > 1)):
        raise ValueError("invalid candidate activity probability")
    if floor is not None:
        finite &= probability > floor
    frame, slot = np.nonzero(finite.T & (hz.T >= 30.) & (hz.T <= 285.))
    freq, scores = hz[slot, frame], probability[slot, frame]
    active, valid = sample["activity"], sample["position_valid"]
    truth = sample["f_hz"]
    if (len(truth) != record["request"]["line_count"]
            or truth.shape != (len(truth), 256) or trial_is_unknown(record) != bool(sample["native_background_unknown"])):
        raise ValueError(f"unexpected source count, grid, or background identity: {record['key']}")
    target = active & valid
    distance = np.abs(truth[:,frame].astype(np.float64) - freq)
    distance[~target[:,frame]] = np.inf
    left, right = sample["position_interval_hz"][:,frame].transpose(2,0,1)
    unknown = ((active & ~valid)[:,frame] & (left <= freq) & (freq <= right)).any(axis=0)
    known = ~unknown if not trial_is_unknown(record) else np.zeros_like(unknown)
    hits = (distance <= TOLERANCE_HZ).any(axis=0).nonzero()[0]
    breaks = np.flatnonzero(np.diff(frame[hits])) + 1
    frames = np.split(hits, breaks) if hits.size else []
    weak = np.zeros(256, dtype=bool)
    if record["request"]["group"] == "natural":
        weak[record["event"].get("visible", [])] = True
        if "native_overlap" in sample and len(truth):
            # A contested neighbor can invalidate a double hit while leaving the weak line scorable.
            weak &= ~sample["native_overlap"][0]
        if weak.any() and (not len(truth) or not target[0,weak].all()):
            raise ValueError(f"weak-frame mask lacks an eligible truth: {record['key']}")
    return target, weak, frame, scores, distance, known, frames


def trial_is_unknown(record):
    return record["background"] == "real"


def add_breakpoints(scene, grid, tp_changes, fp_changes):
    """Accumulate changes from score groups, including matches that replace old matches."""
    _, _, _, scores, distance, known, frames = scene
    np.add.at(fp_changes, np.searchsorted(grid,scores[known]), 1)
    for inds in frames:
        fscore, gap, available = scores[inds], distance[:,inds], known[inds]
        previous_tp = previous_known_matches = 0
        for score in np.unique(fscore)[::-1]:
            keep = fscore >= score
            assignment = match_frame(np.where(keep, gap, np.inf))
            targets = assignment[assignment >= 0]
            now_tp, now_known = len(targets), int(available[targets].sum())
            k = np.searchsorted(grid,score)
            tp_changes[k] += now_tp - previous_tp
            fp_changes[k] -= now_known - previous_known_matches
            previous_tp, previous_known_matches = now_tp, now_known


def cumulative_above(changes):
    # Strict > gate: all candidates with the exact threshold score stay out.
    return np.cumsum(changes[::-1])[::-1] - changes


def score_scene(scene, threshold):
    target, weak, frame, score, distance, known, frames = scene
    keep = score > threshold
    result = dict(points=int(target.sum()), raw_hit=0, hit=0, fp=int((keep & known).sum()), duplicates=0,
                  weak_points=int(weak.sum()), weak_raw_hit=0, weak_hit=0)
    for inds in frames:
        gap = distance[:,inds]
        raw = match_frame(gap)
        matched = match_frame(np.where(keep[inds], gap, np.inf))
        taken = matched[matched >= 0]
        result["raw_hit"] += int((raw >= 0).sum())
        result["hit"] += len(taken)
        result["fp"] -= int(known[inds[taken]].sum())
        unused = keep[inds] & known[inds]
        unused[taken] = False
        result["duplicates"] += int((unused & (gap[matched >= 0] <= TOLERANCE_HZ).any(axis=0)).sum())
        if weak[frame[inds[0]]]:
            result["weak_raw_hit"] += int(raw[0] >= 0)
            result["weak_hit"] += int(matched[0] >= 0)
    return result


def pick_threshold(grid, tp, fp, cap):
    feasible = (fp <= cap).nonzero()[0]
    if not len(feasible):
        raise ValueError("threshold grid does not contain a zero-output point")
    return max(feasible.tolist(), key=lambda i: (int(tp[i]), -int(fp[i]), float(grid[i])))


def _candidate_files(directory, records):
    if {p.stem for p in directory.glob("*.npz")} != {r["key"] for r in records}:
        raise ValueError(f"candidate files and manifest differ: {directory}")
    return [directory / (r["key"] + ".npz") for r in records]


def read_candidates(path, records):
    if path.is_dir():
        return [load_arrays(p, ("hz","prob")) for p in _candidate_files(path,records)]
    with np.load(path, allow_pickle=False) as data:
        if data["keys"].tolist() != [r["key"] for r in records]:
            raise ValueError(f"candidate order differs from the manifest: {path}")
        return list(zip(data["hz"],data["prob"]))


def load_arrays(path, keys):
    with np.load(path, allow_pickle=False) as data:
        return tuple(data[k] for k in keys)


def read_labels(run, role):
    directory = run / "data" / role
    summary = formal.data_summary(run, role)
    records = paper.read(directory/"manifest.json")
    samples = []
    for r in records:
        view, = r["views"]
        path = directory / view["file"]
        if paper.sha(path) != view["sha256"]:
            raise ValueError(f"frozen view checksum mismatch: {path}")
        samples.append(dict(zip(LABELS,load_arrays(path,LABELS))))
    if len(records) != 4640 or sum(not trial_is_unknown(r) for r in records) != 2160:
        raise ValueError("unexpected frozen cohort size")
    return records, samples, summary["model_manifest_sha256"]


def cohort_rows(records, scores):
    groups = defaultdict(list)
    for r, score in zip(records,scores):
        unknown = trial_is_unknown(r)
        if not unknown:
            groups["overall"].append((r,score,False))
            count = r["request"]["line_count"]
            group = ("empty", "isolated", "double", "multiple")[min(count, 3)]
            groups[group].append((r,score,False))
        if r["request"]["group"] == "natural":
            groups["near_" + r["background"]].append((r,score,True))
    return groups


def summarize(records, scores):
    groups = cohort_rows(records,scores)
    result = {}
    for group in (*COHORTS, "multiple"):
        if group not in groups:
            continue
        items = groups[group]
        known = not trial_is_unknown(items[0][0])
        prefix = "weak_" if items[0][2] else ""
        row = {k:sum(s[prefix+k] for _,s,_ in items) for k in ("points","raw_hit","hit")}
        fp = sum(s["fp"] for _,s,_ in items) if known else None
        frames = len(items)*256
        row.update(mothers=len(items),frames=frames,fn=row["points"]-row["hit"],fp=fp,
                   fp_per_1000=1000*fp/frames if known else None,
                   recall=row["hit"]/row["points"] if row["points"] else None,
                   contributing_mothers=sum(s[prefix+"points"]>0 for _,s,_ in items),
                   duplicates=sum(s["duplicates"] for _,s,_ in items) if known else None)
        result[group]=row
    return result


def paired(records, left, right):
    before, after = cohort_rows(records,left),cohort_rows(records,right)
    return {g:formal.paired_interval([
        ((r["recording"]["encounter"] if r["recording"] else r["key"]),
         b[("weak_" if weak else "")+"hit"] - a[("weak_" if weak else "")+"hit"],
         a[("weak_" if weak else "")+"points"])
        for (r,a,weak),(_,b,_) in zip(before[g],after[g])
    ]) for g in (*COHORTS, "multiple") if g in before}


def evaluate(records,samples,candidates,cap=None,threshold=None,reference=None,*,floor=None,native_labels=None):
    if len(candidates) != len(records):
        raise ValueError("candidate corpus length mismatch")
    if floor is not None and any(level is not None and level < floor for level in (threshold,reference)):
        raise ValueError("a requested threshold is outside the retained candidate range")
    if native_labels is not None:
        samples = [native_labels.apply(r["key"], r["views"][0], dict(s)) for r, s in zip(records, samples)]
    corpus = [prepare(r,s,hz,p,floor=floor) for r,s,(hz,p) in zip(records,samples,candidates)]
    baseline = summarize(records,[score_scene(s,reference) for s in corpus]) if reference is not None else None
    if threshold is None:
        if cap is None:
            cap = baseline["overall"]["fp"]
        grid = np.unique(np.concatenate([
            np.array([0. if floor is None else floor,1.],dtype=np.float32),*[x[3] for x in corpus]]))
        tp_changes = np.zeros(len(grid), dtype=np.int64)
        fp_changes = np.zeros(len(grid), dtype=np.int64)
        for r, scene in zip(records,corpus):
            if not trial_is_unknown(r):
                add_breakpoints(scene, grid, tp_changes, fp_changes)
        tp, fp = cumulative_above(tp_changes), cumulative_above(fp_changes)
        index = pick_threshold(grid,tp,fp,cap)
        threshold = float(grid[index])
    scores = [score_scene(s,threshold) for s in corpus]
    summary = summarize(records,scores)
    if cap is not None:
        if (summary["overall"]["hit"],summary["overall"]["fp"]) != (tp[index],fp[index]):
            raise ValueError("incremental and direct validation scores disagree")
        summary["breakpoint_count"] = len(grid)
    if baseline is not None:
        summary["reference"] = baseline
        baseline["threshold"] = reference
    summary["threshold"] = threshold
    return summary, scores


def predict_variant(run, out, role, validation, records, expected=None):
    arm = out / "arms/f+h"
    training = paper.read(arm/"training.json")
    original = paper.read(run/"arms/f+h/training.json")
    identity = training["identity"]
    same_fields = ("train","validation","test","plans","seed","batch","updates")
    if (training["updates"] != 2400 or training["stream"] != original["stream"]
            or any(identity[k] != original["identity"][k] for k in same_fields)
            or identity["activity_loss"] != "isolated_known_class_average"
            or identity["validation_decision"] != paper.sha(out/"validation.json")
            or any(paper.sha(Path(path))!=identity[key] for path,key in (
                ("src/model/single_band_tracks.py","activity_source"),
                ("scripts/single_band_four_arms.py","step_source"),
                ("scripts/single_band_scale_train.py","code"),
            ))):
        raise ValueError("balanced run differs from the fixed training protocol")
    if validation["manifest_sha256"] != identity["validation"]:
        raise ValueError("training and validation are not paired")
    checkpoint = arm/"step-2400.pt"
    weight_sha = paper.sha(checkpoint)
    if expected is not None and weight_sha != expected:
        raise ValueError("test checkpoint differs from the variant validation lock")
    manifest_sha = identity[role]
    receipt = dict(checkpoint_sha256=weight_sha, manifest_sha256=manifest_sha, role=role, stream=training["stream"])
    cache = out/f"balanced-{role}.npz"
    metadata = cache.with_suffix(".json")
    if cache.exists():
        if paper.read(metadata) != receipt:
            raise ValueError("existing balanced candidate cache differs from the frozen checkpoint")
        return read_candidates(cache,records),weight_sha
    data_directory = run/"data"/role
    if paper.sha(data_directory/"manifest.json") != manifest_sha:
        raise ValueError("candidate input manifest differs from the frozen training protocol")
    model = formal.build("f+h")
    paper.load_weights(model,arm,2400,identity,weight_sha)
    candidates = []
    for start in range(0,len(records),256):
        batch = [{"mixture":load_arrays(data_directory/r["views"][0]["file"],("mixture",))[0]}
                 for r in records[start:start+256]]
        candidates.extend((hz,score) for hz,score,_ in formal.predict(model,batch))
        print("balanced",role,"candidates",len(candidates),flush=True)
    tmp = cache.with_suffix(".tmp")
    with tmp.open("xb") as f:
        np.savez_compressed(f,keys=[r["key"] for r in records],
                            hz=np.stack([h for h,_ in candidates]),prob=np.stack([p for _,p in candidates]))
    publish_json(metadata,receipt)
    tmp.rename(cache)
    return candidates,weight_sha


def meets_balance_gate(old, new, cap):
    return (new["overall"]["fp"] <= cap
            and new["isolated"]["hit"] > old["isolated"]["hit"]
            and new["overall"]["hit"] > old["overall"]["hit"]
            and new["near_real"]["hit"] >= old["near_real"]["hit"])


def experiment(data_root,out,role):
    run = data_root / "weak-line-data-scale-formal-20261120a"
    fld = data_root / "weak-line-paper-fldnet-20261121a/arm"
    hann = run / "arms/f+h"
    replay = paper.read(out/"replay.json")
    validation_lock = paper.read(hann/"best.json")
    fld_lock = paper.read(fld/"best.json")
    if role != "validation":
        validation = paper.read(out/"validation.json")
        if role == "test" and validation["should_train"]:
            decision = paper.read(out/"variant-decision.json")
            if decision["manifest_sha256"] != validation["manifest_sha256"]:
                raise ValueError("variant validation decision must precede test")
    partition = "test" if role == "test" else "validation"
    records,samples,digest = read_labels(run,partition)
    if role == "validation":
        if any(x["validation_manifest_sha256"] != digest or x["update"] != 2400
               for x in (validation_lock,fld_lock)) or replay["validation_manifest_sha256"] != digest:
            raise ValueError("validation identity mismatch")
        if replay["checkpoint_sha256"] != fld_lock["checkpoint_sha256"] or replay["total"] != fld_lock["total"]:
            raise ValueError("FLDNet replay did not reproduce the archived validation")
        hdir = data_root / ("weak-line-paper-mdl-full-20261121a/comparison-fh-activity-20261121a")
        hreceipt = paper.read(hdir/"validation-replay.json")
        if (not hreceipt["exact_archive_aggregate_reproduced"] or hreceipt["weight_sha256"] != validation_lock["checkpoint_sha256"]
                or hreceipt["validation_manifest_sha256"] != digest or hreceipt["val_total"] != validation_lock["total"]):
            raise ValueError("f+H replay did not reproduce the archived validation")
        fld_predictions = read_candidates(out/"fldnet-validation",records)
        fld_result,fld_scores = evaluate(records,samples,fld_predictions,reference=fld_lock["threshold"])
        baseline = fld_result.pop("reference")
        cap = baseline["overall"]["fp"]
        del fld_predictions
        h_result,h_scores = evaluate(records,samples,read_candidates(hdir/"validation-candidates.npz",records),cap=cap)
        should_train = h_result["near_real"]["hit"] > fld_result["near_real"]["hit"] and (
            h_result["isolated"]["hit"] < fld_result["isolated"]["hit"])
        result = dict(role=role,manifest_sha256=digest,fp_budget_count=cap,
                      fp_budget_per_1000=baseline["overall"]["fp_per_1000"],
                      validation_reference_fldnet=baseline, fldnet=fld_result, fh=h_result,
                      matched_checkpoint_update=2400,
                      weights_sha256={"fldnet":fld_lock["checkpoint_sha256"],"fh":validation_lock["checkpoint_sha256"]},
                      fh_minus_fldnet=paired(records,fld_scores,h_scores),should_train=should_train,
                      fh_per_mother=h_scores)
    elif role == "variant-validation":
        if not validation["should_train"] or validation["manifest_sha256"] != digest:
            raise ValueError("the locked validation did not authorize training")
        candidates, sha = predict_variant(run,out,"validation",validation,records)
        cap = validation["fp_budget_count"]
        variant, scores = evaluate(records,samples,candidates,cap=cap)
        result = dict(role="validation",manifest_sha256=digest,checkpoint_sha256=sha,
                      fp_budget_count=cap, balanced=variant,
                      balanced_minus_fh=paired(records,validation["fh_per_mother"],scores),
                      passes=meets_balance_gate(validation["fh"],variant,cap))
        publish_json(out/"variant-decision.json",result)
        return
    else:
        result = dict(role=role,manifest_sha256=digest,fp_budget_count=validation["fp_budget_count"],
                      fp_budget_per_1000=validation["fp_budget_per_1000"])
        scored = {}
        for name,arm in (("fldnet",fld),("fh",hann)):
            original_test = paper.read(arm/"test.json")
            if original_test["test_manifest_sha256"] != digest or original_test["best"]["checkpoint_sha256"] != validation["weights_sha256"][name]:
                raise ValueError("prior frozen test output does not match the manifest and validation weights")
            result[name],scored[name] = evaluate(records,samples,read_candidates(arm/"test-candidates",records),
                                                 threshold=validation[name]["threshold"])
        result["fh_minus_fldnet"] = paired(records,scored["fldnet"],scored["fh"])
        if validation["should_train"]:
            result["variant_passed_validation"] = decision["passes"]
            if decision["passes"]:
                candidates, _ = predict_variant(run,out,"test",validation,records,
                                                expected=decision["checkpoint_sha256"])
                variant, scores = evaluate(records,samples,candidates,threshold=decision["balanced"]["threshold"])
                result.update(balanced=variant, balanced_minus_fh=paired(records,scored["fh"],scores),
                              recommend_variant=meets_balance_gate(result["fh"],variant,validation["fp_budget_count"]))
    publish_json(out/(role+".json"), result)


def replay_fldnet(data_root, out):
    run = data_root / "weak-line-data-scale-formal-20261120a"
    arm = data_root / "weak-line-paper-fldnet-20261121a/arm"
    tracker = data_root / "paper-gap-link-20261121a/tracker-lock.json"
    directory = out / "fldnet-validation"
    if directory.exists() or (out / "replay.json").exists():
        raise FileExistsError("validation replay already exists")
    start = monotonic()
    best = paper.read(arm / "best.json")
    identity, training_identity = paper.freeze_identity(run, arm, fldnet, tracker)
    if any(best[key] != value for key, value in identity.items()) or best["update"] != 2400:
        raise ValueError("FLDNet validation lock differs from the frozen run")
    records, samples = formal.corpus(run / "data/validation")
    print("validated input views", len(records), flush=True)
    model = fldnet.build()
    paper.load_weights(model, arm, best["update"], training_identity, best["checkpoint_sha256"])
    candidates = []
    for offset in range(0, len(samples), 512):
        candidates.extend(paper.predict(fldnet, model, samples[offset:offset + 512]))
        print("FLDNet validation candidates", len(candidates), flush=True)
    paper.save_candidates(directory, records, candidates)
    with_pool = ParallelRows(6)
    try:
        rows = with_pool(candidates, best["threshold"], samples, records)
    finally:
        with_pool.close()
    total = formal.totals(rows)
    reference = formal.totals([row for row in rows if row["group"] != "challenge"])
    if total != best["total"] or reference != best["reference"]:
        raise ValueError("FLDNet validation replay differs from the archived aggregates")
    publish_json(out / "replay.json", dict(
        checkpoint_sha256=best["checkpoint_sha256"],
        validation_manifest_sha256=best["validation_manifest_sha256"],
        threshold=best["threshold"], total=total, reference=reference, seconds=monotonic() - start,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay","validation","variant-validation","test"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "replay":
        replay_fldnet(args.data_root, args.out)
    else:
        experiment(args.data_root, args.out, args.stage)


if __name__ == "__main__":
    main()
