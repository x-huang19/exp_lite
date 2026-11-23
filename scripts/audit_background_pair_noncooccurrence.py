"""Replay frozen development views and trace why a risk pair has no counterpart."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts.audit_dense_hann_quality_failure import risk_pairs
from scripts.audit_single_band_scale_development import sha
from scripts.paired_dense_hann_background import MOTHERS, TOL_DB
from scripts.single_band_frame_detection import TOLERANCE_HZ
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_train import BATCH, publish_json
from scripts.train_dense_hann_quality import load_detector
from src.model.single_band_dense_hann import dense_hann_candidates
from src.model.weak_line_single_band import BAND_START_HZ


NAMES=("real","colored")
TOL=TOLERANCE_HZ


def pool(sample,hz,p,threshold,eligible):
    return {(r["frame"],r["source"],*r["cells"]):r
            for r in risk_pairs(0,sample,hz,p,np.zeros_like(p),threshold) if r["frame"] in eligible}


def candidate(c,t,truth,hz,p,threshold):
    f=float(hz[c,t])
    return dict(cell_hz=c+BAND_START_HZ,hz=f,activity=float(p[c,t]),
                passed=bool(p[c,t]>threshold),errors_hz=abs(truth-f).tolist())


def trace_pair(name,event,other,hz,p,threshold):
    t,source=event["frame"],event["source"]
    victim,blocker=event["cells"]
    truth=np.asarray(event["truth_hz"])
    same=[candidate(c,t,truth,hz,p,threshold) for c in (victim,blocker)]
    hits=(abs(truth[:,None]-hz[:,t])<=TOL)&(p[:,t]>threshold)[None,:]
    supports=[np.flatnonzero(b).tolist() for b in hits]
    counterpart=[dict(cells_hz=[c+BAND_START_HZ for c in r["cells"]],hz=r["hz"],p=r["p"])
                 for r in other.values() if r["frame"]==t and r["source"]==source]
    gap=abs(same[0]["hz"]-same[1]["hz"])
    checks=dict(victim_passed=same[0]["passed"],blocker_passed=same[1]["passed"],
                victim_in_tolerance=same[0]["errors_hz"][source]<=TOL,
                blocker_outside_tolerance=same[1]["errors_hz"][source]>TOL,
                centers_conflict=gap<=TOL,victim_unique=bool(supports[source]==[victim]),
                separate_other_line_candidate=any(c!=victim for c in supports[1-source]))
    if counterpart:
        reason="risk_pair_shifted"
    elif not all(s["passed"] for s in same):
        reason="same_cell_gate_failure"
    else:
        reason="conflict_requirements_failed"
    if all(checks.values()):
        raise ValueError("same-grid risk pair unexpectedly still present")
    neighborhood=[candidate(c,t,truth,hz,p,threshold)
                  for c in range(max(0,min(victim,blocker)-2),min(len(hz),max(victim,blocker)+3))]
    return dict(origin=name,frame=t,source=source,truth_hz=event["truth_hz"],
                origin_cells_hz=[c+BAND_START_HZ for c in event["cells"]],
                origin_hz=event["hz"],origin_activity=event["p"],
                origin_gap_hz=abs(event["hz"][0]-event["hz"][1]),counterpart_gap_hz=gap,
                same_cell_candidates=same,counterpart_checks=checks,reason=reason,
                any_other_risk_at_frame=any(r["frame"]==t for r in other.values()),
                same_source_counterpart_risk_pairs=counterpart,
                supports_hz=[[c+BAND_START_HZ for c in s] for s in supports],
                victim_shifted=bool(supports[source] and victim not in supports[source]),
                neighborhood=neighborhood)


def audit(job,data,out):
    plan=read(data/"plan.json")
    receipt=read(data/"data-audit.json")
    old=read(data/"result.json")
    if (not receipt["accepted"] or len(receipt["rows"])!=MOTHERS
            or sha(data/"plan.json")!=old["plan_sha256"]
            or sha(data/"data-audit.json")!=old["data_audit_sha256"]
            or sha(job/"validation.json")!=plan["lock_sha256"]
            or plan["conflict_hz"]!=TOL):
        raise ValueError("frozen comparison provenance differs")
    detector,_,_,digest=load_detector(job)
    if digest!=plan["detector_sha256"]:
        raise ValueError("detector differs from the paired background lock")
    trace=[]
    old_by_key={r["key"]:r for r in old["rows"]}
    rows=receipt["rows"]
    with torch.inference_mode():
        for start in range(0,len(rows),BATCH//2):
            block=rows[start:start+BATCH//2]
            batch=[]
            for r in block:
                for name in NAMES:
                    file=r["paths"][name]
                    path=data/file["file"]
                    if sha(path)!=file["sha256"]:
                        raise ValueError("paired input differs from the frozen view")
                    with np.load(path) as view:
                        batch.append({k:view[k] for k in view.files})
            with torch.autocast("cuda",dtype=torch.float16):
                y=detector(torch.from_numpy(np.stack([x["mixture"] for x in batch])).cuda())
            hz,p=(u.cpu().numpy() for u in dense_hann_candidates(y))
            for i,row in enumerate(block):
                key=row["key"]
                same=set(row["included"])
                if same and np.max(abs(np.asarray(row["power_error_db"])[:,row["included"]]))>TOL_DB:
                    raise ValueError("included frame fails the frozen power gate")
                a,b=2*i,2*i+1
                np.testing.assert_array_equal(batch[a]["f_hz"],batch[b]["f_hz"])
                both=[pool(batch[j],hz[j],p[j],plan["threshold"],same) for j in (a,b)]
                original=old_by_key[key]
                if len(both[0].keys() & both[1].keys())!=original["cooccurring"] or len(same)!=original["exposure"]:
                    raise ValueError(f"replayed intersection or denominator differs: {key}")
                for side,name in enumerate(NAMES):
                    pairs,other=both[side],both[1-side]
                    if (len(pairs)!=original[f"risk_pairs_{name}"]
                            or len({k[0] for k in pairs})!=original[f"risk_{name}"]):
                        raise ValueError(f"replayed risk ledger differs: {key}/{name}")
                    index=b if side==0 else a
                    for event in pairs.values():
                        t=event["frame"]
                        line=trace_pair(name,event,other,hz[index],p[index],plan["threshold"])
                        trace.append(dict(line,key=key,recording=row["recording"],
                                          power_error_db=np.asarray(row["power_error_db"])[:,t].tolist()))
    counts={name:dict(Counter(r["reason"] for r in trace if r["origin"]==name)) for name in NAMES}
    distinct={name:len({(r["key"],r["frame"]) for r in trace if r["origin"]==name}) for name in NAMES}
    if distinct!={name:old["risk_frames"][f"risk_{name}"] for name in NAMES}:
        raise ValueError("risk frames did not reproduce the archived totals")
    exposure={name:len({r["key"] for r in trace if r["origin"]==name}) for name in NAMES}
    publish_json(out/"trace.json",dict(result_sha256=sha(data/"result.json"),plan_sha256=old["plan_sha256"],
            threshold=plan["threshold"],risk_frames=distinct,risk_mothers=exposure,counts=counts,
            cross_background_same_frame=len(
                {(r["key"],r["frame"]) for r in trace if r["origin"]=="real"}
                & {(r["key"],r["frame"]) for r in trace if r["origin"]=="colored"}),
            cooccurring_pairs=old["cooccurring_pairs"],traces=trace))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("job","data","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    audit(args.job,args.data,args.out)
