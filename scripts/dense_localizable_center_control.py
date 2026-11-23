"""One fixed-gate localizable-center control on the frozen dense f+H detector."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from scripts import single_band_frame_detection as frame
from scripts.audit_dense_dedup_protection import checked_cache
from scripts.audit_single_band_scale_development import sha
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_train import BATCH, UPDATES, prefix_stream, publish_json, schedule, verified_manifest
from scripts.train_dense_hann_quality import load_detector, train
from src.model.dense_hann_localizable_center import center_targets
from src.model.single_band_dense_hann import DENSE_HANN, dense_hann_candidates


THRESHOLD = .90
PROTECTION_SHA = "bdef803cd0f48143d26fffb3da788ad77326bcbcbf3f74834b04d73ef70feab5"
TOLERANCE = .75


def inputs(args):
    protection = read(args.protection)
    if sha(args.protection) != PROTECTION_SHA:
        raise ValueError("protection list differs from the preregistration")
    records, samples, manifest = frame.read_labels(args.data, "validation")
    ref = dict(checkpoint_sha256=protection["checkpoint"], manifest_sha256=manifest)
    if manifest != protection["manifest"] or frame.TOLERANCE_HZ != TOLERANCE:
        raise ValueError("validation manifest or original matching contract differs")
    original, cache_sha = checked_cache(args.job/"candidates"/"validation"/DENSE_HANN,
                                        [r["key"] for r in records], ref)
    original_info = read(args.job/"validation.json")
    training = read(args.job/"arms"/DENSE_HANN/"training.json")
    if (original.shape != (4640, 2, 256, 256)
            or sha(args.job/"arms"/DENSE_HANN/"step-2400.pt") != protection["checkpoint"]
            or ref != dict(checkpoint_sha256=original_info["arms"][DENSE_HANN]["checkpoint_sha256"],
                           manifest_sha256=original_info["manifest_sha256"])
            or training["identity"]["validation"] != manifest
            or training["stream"] != original_info["training_stream"]):
        raise ValueError("frozen detector or cache identity differs")
    identity = dict(ref, cache_sha256=cache_sha, train_stream=training["stream"], protection_sha256=PROTECTION_SHA,
                    scorer_sha256=sha(Path(frame.__file__)), threshold=THRESHOLD,
                    target_sha256=sha(Path(__file__).resolve().parents[1]/"src/model/dense_hann_localizable_center.py"))
    return records, samples, original, protection, identity


def match_single(sample, hz, admitted):
    error = abs(hz.astype(np.float64) - sample["f_hz"][0])
    error = np.where(admitted & np.isfinite(hz) & (hz >= 30.) & (hz <= 285.), error, np.inf)
    eligible = sample["activity"][0] & sample["position_valid"][0]
    return eligible & (error.min(axis=0) <= TOLERANCE)


def memberships(record, sample, hz, prob, admitted, checks, logits):
    """Check each protected identity and expose the unchanged raw candidate fields."""
    key = record["key"]
    result = {"weak": [], "isolated": [], "distinct": []}
    for item in checks["weak"].get(key, []):
        time, cell = item
        truth_cell = int(np.rint(sample["f_hz"][0, time] - 30))
        if (not sample["activity"][0,time] or not sample["position_valid"][0,time]
                or time not in record["event"]["visible"] or cell != truth_cell):
            raise ValueError(f"weak protected identity differs: {key}/{time}/{cell}")
        result["weak"].append(dict(key=key, frame=time, cell=cell, kept=bool(admitted[cell,time]),
                                   prob=float(prob[cell,time]), hz=float(hz[cell,time]),
                                   c_logit=float(logits[cell,time]) if logits is not None else None))
    if key in checks["isolated"]:
        hit = match_single(sample, hz, admitted)
        for item in checks["isolated"][key]:
            time, source = item["frame"], item["source"]
            if (source != 0 or item["truth_hz"] != sample["f_hz"][source,time]
                    or record["request"]["line_count"] != 1):
                raise ValueError(f"single-line protected identity differs: {key}/{time}")
            cell = item["original_peak_cell"]
            if hz[cell,time] != item["original_peak_hz"]:
                raise ValueError(f"single-line frozen peak differs: {key}/{time}")
            result["isolated"].append(dict(key=key, frame=time, source=source, kept=bool(hit[time]),
                                           truth_hz=item["truth_hz"], original_cell=cell,
                                           original_hz=float(hz[cell,time]), prob=float(prob[cell,time]),
                                           c_logit=float(logits[cell,time]) if logits is not None else None))
    for item in checks["distinct"].get(key, []):
        time, cell = item["frame"], item["cell"]
        cells = np.arange(cell, cell+2)
        active = sample["activity"][:,time]
        loc = sample["position_valid"][:,time]
        distances = abs(sample["f_hz"][:,time,None] - hz[cells,time])
        support = active[:,None] & loc[:,None] & (distances <= TOLERANCE)
        if ((active & ~loc).any() or not (support.sum(axis=0) == 1).all()
                or support[:,0].argmax() == support[:,1].argmax()):
            raise ValueError(f"distinct-source protected identity differs: {key}/{time}/{cell}")
        gated = admitted[cells,time]
        # Both frozen points must survive and identify different localizable sources.
        # The full scorer checks the frame with all retained candidates as well.
        kept = bool(gated.all())
        if kept:
            take = np.flatnonzero(admitted[:,time])
            gaps = abs(sample["f_hz"][:,time,None] - hz[take,time])
            gaps[~(active & loc)] = np.inf
            matched = frame.match_frame(gaps)
            sources = support.argmax(axis=0)
            kept = bool((matched[sources] >= 0).all())
        result["distinct"].append(dict(key=key, frame=time, cells=cells.tolist(), kept=kept,
                                       candidates_kept=gated.tolist(), hz=hz[cells,time].tolist(),
                                       prob=prob[cells,time].tolist(),
                                       c_logits=logits[cells,time].tolist() if logits is not None else None))
    return result


def index_checks(protection):
    checks = {k:defaultdict(list) for k in ("weak","isolated","distinct")}
    for key, time, cell in protection["protect_weak"]:
        checks["weak"][key].append((time,cell))
    for dest, source in (("isolated","protect_isolated"), ("distinct","protect_distinct")):
        for item in protection[source]:
            checks[dest][item["key"]].append(item)
    return checks


def topology(record, sample, hz, admitted):
    if record["request"]["group"] != "natural":
        return {}
    active, loc = sample["activity"], sample["position_valid"]
    bounds = sample["position_interval_hz"]
    common = active.all(axis=0) & ~loc.any(axis=0) & (bounds[:,:,0].max(axis=0) <= bounds[:,:,1].min(axis=0))
    plateau = record["event"]["plateau"]
    lower, upper = bounds[:,:,0].min(axis=0), bounds[:,:,1].max(axis=0)
    reports = ((hz >= lower) & (hz <= upper) & admitted).sum(axis=0)
    unresolved_frames = int(common[plateau].sum())
    multiple = int((common[plateau] & (reports[plateau] >= 2)).sum())
    p = record["request"]["p"]
    time = p["crop_sample"]/2000 + np.arange(256) + .5
    raw_cell = np.rint(sample["f_hz"]).astype(int)-30
    separately_localizable = (active & loc).all(axis=0) & (raw_cell[0] != raw_cell[1])
    after = np.flatnonzero(separately_localizable & (time >= p["onset_s"]+p["duration_s"]+p["rise_s"]))
    result = dict(unresolved_frames=unresolved_frames, unresolved_multiple=multiple,
                  first_eligible=0, first_dual_physical=0, first_dual_grid=0)
    if unresolved_frames and len(after):
        first = int(after[0])
        frequencies = hz[admitted[:,first],first]
        d = abs(sample["f_hz"][:,first,None] - frequencies)
        result.update(first_eligible=1, first_dual_physical=int((frame.match_frame(d)>=0).all()),
                      first_dual_grid=int(admitted[raw_cell[:,first],first].all()))
    return result


def score_inputs(records, samples, original, protection, logits=None):
    checks = index_checks(protection)
    details = {"weak": [], "isolated": [], "distinct": []}
    summaries, rows = {}, []
    for index, (record,sample,(hz,prob)) in enumerate(zip(records,samples,original)):
        if frame.trial_is_unknown(record):
            continue
        c = next(logits) if logits is not None else None
        admitted = prob > THRESHOLD if c is None else (prob > THRESHOLD) & (c > 0)
        scene = frame.prepare(record,sample,np.where(admitted,hz,np.nan),prob,floor=THRESHOLD)
        score = frame.score_scene(scene,THRESHOLD)
        score.update(topology(record,sample,hz,admitted))
        rows.append((record,score))
        for kind, checks_seen in memberships(record,sample,hz,prob,admitted,checks,c).items():
            details[kind].extend(checks_seen)
        if (index+1)%512==0:
            print("scored",len(rows),"complete-annotation mothers",flush=True)
    if logits is not None and next(logits,None) is not None:
        raise ValueError("extra validation responses outside the frozen complete-label cohort")
    summaries=frame.summarize([r for r,s in rows],[s for r,s in rows])
    topo_fields=("unresolved_frames","unresolved_multiple","first_eligible","first_dual_physical","first_dual_grid")
    summaries["topology"]={name:sum(s.get(name,0) for r,s in rows) for name in topo_fields}
    for kind, expected in (("weak",83),("isolated",8099),("distinct",20)):
        if len(details[kind]) != expected:
            raise ValueError(f"wrong protected cohort size: {kind}")
    summaries["protected_kept"] = {kind:sum(e["kept"] for e in rows) for kind,rows in details.items()}
    return summaries, details


def preflight(args):
    records,samples,original,protection,identity = inputs(args)
    train_rows,digest = verified_manifest(args.data/"data/train")
    order = schedule(train_rows)
    if len(order)!=UPDATES*BATCH or prefix_stream(train_rows,order,UPDATES)!=identity["train_stream"]:
        raise ValueError("different original 2,400-batch training stream")
    training = read(args.job/"arms"/DENSE_HANN/"training.json")
    if digest != training["identity"]["train"]:
        raise ValueError("unexpected training manifest")
    baseline,_=score_inputs(records,samples,original,protection)
    overall,solo,weak= (baseline[g] for g in ("overall","isolated","near_synthetic"))
    if ((overall["points"],overall["hit"],overall["fp"],overall["frames"])!=(235004,234731,54684,552960)
            or (solo["mothers"],solo["points"],solo["hit"],solo["duplicates"])!=(64,8114,8099,1530)
            or weak["points"]!=84 or baseline["protected_kept"]!={"weak":83,"isolated":8099,"distinct":20}):
        raise ValueError("original detector failed to reproduce the preregistered baseline")
    topo=baseline["topology"]
    if (topo["unresolved_frames"],topo["unresolved_multiple"],topo["first_eligible"],
            topo["first_dual_physical"],topo["first_dual_grid"]) != (5646,4598,899,844,810):
        raise ValueError(f"original topology differs from the frozen denominators: {topo}")
    publish_json(args.out/"preflight.json",dict(identity=identity,train_manifest_sha256=digest,baseline=baseline))


def validation_logits(args, records, original, identity):
    detector,_,_,digest=load_detector(args.job)
    checkpoint=args.out/"step-2400.pt"
    if sha(checkpoint)!=checkpoint.with_suffix(".pt.sha256").read_text().strip():
        raise ValueError("invalid C checkpoint digest")
    saved=torch.load(checkpoint,map_location="cpu")
    training=read(args.out/"training.json")
    if (digest!=identity["checkpoint_sha256"] or saved["identity"]!=training["identity"]
            or saved["update"]!=UPDATES or saved["stream"]!=identity["train_stream"]
            or saved["counters"]!=training["counts"] or not training["p_and_centers_bitwise_equal"]
            or saved["identity"]["train_manifest_sha256"]!=read(args.out/"preflight.json")["train_manifest_sha256"]
            or saved["identity"]["threshold"]!=THRESHOLD or saved["identity"]["objective"]!="center_targets"):
        raise ValueError("C checkpoint does not match the trained final step")
    head=nn.Conv2d(detector.backbone.decoder.out_channels,1,1).cuda().eval()
    head.load_state_dict(saved["weights"])
    split=args.data/"data/validation"
    complete=np.flatnonzero([not frame.trial_is_unknown(r) for r in records])
    for start in range(0,len(complete),BATCH):
        indices=complete[start:start+BATCH]
        mixture=[frame.load_arrays(split/records[i]["views"][0]["file"],("mixture",))[0] for i in indices]
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
            output=detector(torch.from_numpy(np.stack(mixture)).cuda(),return_features=True)
            c=head(output["decoder_features"])[:,0].float().transpose(1,2).cpu().numpy()
        hz,p=(x.cpu().numpy() for x in dense_hann_candidates(output))
        if (not np.array_equal(hz,original[indices,0]) or not np.array_equal(p,original[indices,1])
                or not np.isfinite(c).all()):
            raise ValueError(f"changed base candidates or invalid C response at batch {start}")
        yield from c
        if start%512==0:
            print("validated unchanged candidates",start+len(indices),"/",len(complete),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("preflight","train","validate"))
    for name in ("data","job","out","protection"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.stage=="preflight":
        preflight(args)
        return
    frozen=read(args.out/"preflight.json")
    if args.stage=="train":
        if (frozen["identity"]["protection_sha256"]!=sha(args.protection)
                or sha(Path(__file__).resolve().parents[1]/"src/model/dense_hann_localizable_center.py")
                !=frozen["identity"]["target_sha256"]):
            raise ValueError("changed supervision or protection after the preflight")
        train(args.data,args.job,args.out,args.workers,threshold=THRESHOLD,target_fn=center_targets)
        return
    records,samples,original,protection,identity=inputs(args)
    if identity!=frozen["identity"] or (args.out/"result.json").exists():
        raise ValueError("frozen input drift or validation has already finished")
    start=monotonic()
    revised,marks=score_inputs(records,samples,original,protection,validation_logits(args,records,original,identity))
    base=frozen["baseline"]
    decisions=dict(budget=revised["overall"]["fp"]<=54684, weak=revised["protected_kept"]["weak"]==83,
                   isolated=revised["protected_kept"]["isolated"]==8099,
                   distinct=revised["protected_kept"]["distinct"]==20, duplicates=revised["isolated"]["duplicates"]<1530)
    publish_json(args.out/"protection-results.json",marks)
    publish_json(args.out/"result.json",dict(identity=identity,baseline=base,revised=revised,
                 gates=decisions,passed=all(decisions.values()),checkpoint=sha(args.out/"step-2400.pt"),
                 marks_sha256=sha(args.out/"protection-results.json"),seconds=monotonic()-start))


if __name__=="__main__":
    main()
