"""Trace lost dual matches and compare one protection using only frozen caches."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import compare_dense_hann_dedup as dedup
from scripts import single_band_frame_detection as frame
from scripts.audit_single_band_scale_development import sha
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_train import publish_json
from src.model.single_band_dense_hann import DENSE_HANN
from src.model.weak_line_single_band import GRID_HZ


def checked_cache(path, keys, identity):
    receipt = read(path/"receipt.json")
    if (receipt["keys"] != keys or any(receipt[k] != v for k,v in identity.items())
            or sha(path/"predictions.npy") != receipt["candidates_sha256"]):
        raise ValueError(f"cache provenance mismatch: {path}")
    predictions = np.load(path/"predictions.npy", mmap_mode="r", allow_pickle=False)
    if predictions.shape != (len(keys),2,len(GRID_HZ),256):
        raise ValueError(f"unexpected dense grid cache: {path}")
    return predictions, receipt["candidates_sha256"]


def validation_inputs(data, job, previous):
    lock_path = job/"validation.json"
    lock = read(lock_path)
    reference = read(previous/"validation.json")
    archive = lock["arms"][DENSE_HANN]
    if (sha(lock_path) != reference["validation_sha256"] or archive["threshold"] != reference["threshold"]
            or archive["overall"] != reference["baseline"]["overall"]):
        raise ValueError("prior dedup result differs from the frozen validation lock")
    records,samples,digest = frame.read_labels(data,"validation")
    if digest != lock["manifest_sha256"]:
        raise ValueError("unexpected frozen validation manifest")
    pred, cache_sha = checked_cache(job/"candidates"/"validation"/DENSE_HANN,
        [r["key"] for r in records],dict(manifest_sha256=digest,checkpoint_sha256=archive["checkpoint_sha256"]))
    if cache_sha != reference["candidate_sha256"]:
        raise ValueError("validation cache differs from previous dedup")
    return records,samples,pred,reference,archive["threshold"]


def support(hz, truth):
    return np.isfinite(hz) & (abs(truth[:,None]-hz) <= frame.TOLERANCE_HZ)


def trace_frame(record, t, truth, hz, prob, threshold, removed, original, reduced):
    active = np.flatnonzero(prob > threshold)
    original_ids = {int(x) for x in original if x >= 0}
    eligible = support(hz,truth)
    rows = []
    for cell in active:
        cell = int(cell)
        blockers = [
            int(other) for other in active
            if removed[cell] and not removed[other] and abs(other-cell) == 1
            and abs(float(hz[other])-float(hz[cell])) <= dedup.RADIUS
            and (-prob[other],other) < (-prob[cell],cell)
        ]
        if removed[cell] and not blockers:
            raise ValueError("removed cell has no retained higher-ranked blocker")
        blockers.sort(key=lambda x:(-prob[x],x))
        rows.append(dict(cell=cell, grid_hz=int(GRID_HZ[cell]), hz=float(hz[cell]),
                         offset_hz=float(hz[cell]-GRID_HZ[cell]), score=float(prob[cell]),
                         error_by_source_hz=abs(truth-hz[cell]).tolist(),
                         support=np.flatnonzero(eligible[:,cell]).tolist(),
                         removed=bool(removed[cell]), blocker_cells=blockers))
    lost = np.flatnonzero(reduced<0)
    possible = [np.flatnonzero(eligible[source] & (prob>threshold)).tolist() for source in lost]
    by_cell = {row["cell"]:row for row in rows}
    removed_hits = sorted({cell for cells in possible for cell in cells if removed[cell]})
    actual_blockers = sorted({b for c in removed_hits for b in by_cell[c]["blocker_cells"]})
    a,b = original
    direct = abs(a-b)==1 and abs(float(hz[a])-float(hz[b]))<=dedup.RADIUS
    return dict(key=record["key"],frame=t,background=record["background"],
                truth_hz=truth.tolist(),original_match_cells=original.tolist(),
                dedup_match_cells=reduced.tolist(),lost_sources=lost.tolist(),
                eligible_cells_by_lost_source=possible,
                any_eligible_lost_source_cell_survives=any(not removed[cell] for cells in possible for cell in cells),
                blocker_cells=actual_blockers,
                third_blocker_cells=[c for c in actual_blockers if c not in original_ids],
                original_pair_direct_conflict=bool(direct),candidates=rows)


def trace(data,job,previous):
    records,samples,pred,reference,threshold = validation_inputs(data,job,previous)
    frames, counts = [],Counter()
    for r,s,(hz,p) in zip(records,samples,pred):
        if r["request"]["group"]!="natural":
            continue
        truth = s["f_hz"]
        close = (s["activity"] & s["position_valid"]).all(axis=0)
        gap = abs(truth[0]-truth[1])
        close &= (gap>=1.5)&(gap<3.)
        if not close.any():
            continue
        removed = dedup.suppress(hz,p,threshold)
        for t in np.flatnonzero(close):
            cells = np.flatnonzero(p[:,t]>threshold)
            dist = abs(truth[:,t,None]-hz[cells,t])
            raw = frame.match_frame(dist)
            if (raw<0).any():
                continue
            counts[r["background"]+"_before"] += 1
            kept = frame.match_frame(np.where(removed[cells,t],np.inf,dist))
            if (kept>=0).all():
                continue
            counts[r["background"]+"_lost"] += 1
            frames.append(trace_frame(r,int(t),truth[:,t],hz[:,t],p[:,t],threshold,removed[:,t],
                                      cells[raw],np.where(kept>=0,cells[kept],-1)))
    if dict(counts)!=reference["true_near_pairs"]:
        raise ValueError("lost dual matches differ from prior validation")
    return dict(threshold=threshold,validation_sha256=reference["validation_sha256"],
                candidate_sha256=reference["candidate_sha256"],previous_report_sha256=sha(previous/"validation.json"),
                counts=dict(counts),frames=frames)


def midpoint_protection(hz,prob,threshold):
    """Move only the retained center of an isolated suppression pair."""
    removed = dedup.suppress(hz,prob,threshold)
    old = np.where(removed,np.nan,hz)
    new = old.copy()
    active = prob>threshold
    conflict = active[:-1] & active[1:] & (abs(hz[1:]-hz[:-1])<=dedup.RADIUS)
    isolated = conflict.copy()
    isolated[1:] &= ~conflict[:-1]
    isolated[:-1] &= ~conflict[1:]
    left,t = np.nonzero(isolated)
    if not (removed[left,t] ^ removed[left+1,t]).all():
        raise ValueError("isolated edge must contain one retained candidate")
    keeper = left+removed[left,t]
    new[keeper,t] = (hz[left,t]+hz[left+1,t])*.5
    return old,new,len(left)


def scored_pair(record,sample,hz,prob,threshold,include=None):
    old,new,moved = midpoint_protection(hz,prob,threshold)
    if include is not None:
        sample = dict(sample,position_valid=sample["position_valid"] & include)
        record = dict(record,event=dict(visible=[t for t in record["event"]["visible"] if include[t]]))
        old,new = (np.where(include,f,np.nan) for f in (old,new))
    scenes = [frame.prepare(record,sample,f,prob,floor=threshold) for f in (old,new)]
    return scenes,[frame.score_scene(s,threshold) for s in scenes],moved


def validation_comparison(data,job,previous,trace_report):
    records,samples,pred,reference,threshold = validation_inputs(data,job,previous)
    if any(trace_report[k]!=reference[k] for k in ("validation_sha256","candidate_sha256","threshold")):
        raise ValueError("trace does not refer to this validation cache")
    old_rows,new_rows = [],[]
    frame_changes,weak_transitions = [],[]
    changed_centers = 0
    for r,s,(hz,p) in zip(records,samples,pred):
        (old_scene,new_scene),(old,new),moved = scored_pair(r,s,hz,p,threshold)
        old_rows.append(old)
        new_rows.append(new)
        changed_centers += moved
        if r["request"]["group"]!="natural":
            continue
        old_dual,new_dual = [dedup.matched_cells(scene)>=0 for scene in (old_scene,new_scene)]
        close = abs(s["f_hz"][0]-s["f_hz"][1])
        eligible = (close>=1.5)&(close<3.)
        before,after = old_dual.all(axis=0),new_dual.all(axis=0)
        for t in np.flatnonzero(eligible & (before!=after)):
            frame_changes.append(dict(key=r["key"],frame=int(t),background=r["background"],
                                      old=bool(before[t]),new=bool(after[t])))
        for t in np.flatnonzero(old_scene[1] & (old_dual[0]!=new_dual[0])):
            weak_transitions.append(dict(key=r["key"],frame=int(t),background=r["background"],
                                         old=bool(old_dual[0,t]),new=bool(new_dual[0,t])))
    summaries = [frame.summarize(records,rows) for rows in (old_rows,new_rows)]
    for result in summaries:
        for group in frame.COHORTS:
            result[group].pop("raw_hit")
    if summaries[0]!=reference["dedup"]:
        raise ValueError("prior suppression statistics were not reproduced")
    lost = {(r["key"],r["frame"]) for r in trace_report["frames"]}
    recovered = sum(r["new"] and (r["key"],r["frame"]) in lost for r in frame_changes)
    return dict(threshold=threshold,validation_sha256=reference["validation_sha256"],
                candidate_sha256=reference["candidate_sha256"],old_suppression=summaries[0],
                midpoint=summaries[1],paired=frame.paired(records,old_rows,new_rows),
                originally_lost=len(lost),originally_lost_recovered=recovered,
                isolated_centers_changed=changed_centers,
                dual_frame_changes=frame_changes,weak_transitions=weak_transitions)


def development_comparison(data,job,previous,reference):
    report_path = data/"data-audit.json"
    report = read(report_path)
    archive = read(previous/"development.json")
    if (sha(report_path)!=archive["development_sha256"] or not report["passed"]
            or archive["validation_sha256"]!=reference["validation_sha256"]
            or archive["threshold"]!=reference["threshold"]
            or read(job/"validation.json")["arms"][DENSE_HANN]["checkpoint_sha256"]!=archive["checkpoint_sha256"]):
        raise ValueError("development cohort differs from the prior comparison")
    views = [(m,v) for m in report["rows"] for v in m["views"] if v["count"] in (5,6)]
    files = [data/v["file"] for _,v in views]
    predictions,cache_sha = checked_cache(previous/"development-candidates"/DENSE_HANN,[p.stem for p in files],
        dict(checkpoint_sha256=archive["checkpoint_sha256"],development_sha256=archive["development_sha256"]))
    scores = [{key:Counter() for key in ("all","5","6")} for _ in range(2)]
    fields = (*frame.LABELS,"clean_position_valid")
    for (mother,v),path,(hz,p) in zip(views,files,predictions):
        if sha(path)!=v["sha256"]:
            raise ValueError(f"development view checksum differs: {path}")
        sample = dict(zip(fields,frame.load_arrays(path,fields)))
        include = (sample["activity"] & sample["position_valid"] & sample["clean_position_valid"]).sum(0)>4
        record = dict(key=path.stem,background="synthetic",request=dict(group="natural",line_count=v["count"]),
                      event=dict(visible=mother["common_all_lines_visible_weak_frames"]))
        scenes,rows,_ = scored_pair(record,sample,hz,p,reference["threshold"],include)
        for bins,scene,row in zip(scores,scenes,rows):
            tp = (dedup.matched_cells(scene)>=0).sum(0)
            counts = {k:row[k] for k in ("points","hit","duplicates","fp","weak_points","weak_hit")}
            counts.update(frames=int(include.sum()),exactly_five=int((tp==5).sum()),exactly_six=int((tp==6).sum()))
            bins["all"].update(counts)
            bins[str(v["count"])].update(counts)
    if scores[0]!=archive["scores"]["dedup"]:
        raise ValueError("prior five/six-line development suppression was not reproduced")
    return dict(candidate_sha256=cache_sha,development_sha256=archive["development_sha256"],
                threshold=reference["threshold"],old_suppression=scores[0],midpoint=scores[1])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("trace","protection"))
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--development",type=Path)
    parser.add_argument("--job",type=Path,required=True)
    parser.add_argument("--previous",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.stage=="trace":
        publish_json(args.out/"trace.json",trace(args.data,args.job,args.previous))
        return
    if args.development is None:
        parser.error("protection requires the frozen --development cohort")
    report = read(args.out/"trace.json")
    validation = validation_comparison(args.data,args.job,args.previous,report)
    development = development_comparison(args.development,args.job,args.previous,validation)
    publish_json(args.out/"protection.json",dict(validation=validation,development=development))


if __name__ == "__main__":
    main()
