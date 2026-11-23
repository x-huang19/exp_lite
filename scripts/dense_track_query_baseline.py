"""Lock the dense candidate set and evaluate the existing gap tracker once."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import single_band_frame_detection as frame, single_band_gap_tracking as gap
from scripts.audit_dense_dedup_protection import checked_cache
from scripts.audit_single_band_scale_development import sha
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_evaluate_fast import bounded_link
from scripts.single_band_scale_train import publish_json, prefix_stream, schedule, verified_manifest, UPDATES
from src.metrics.single_band_stages import false_count, target_support
from src.metrics.weak_line_recovery import recovery_outcome

THRESHOLD = 0.9601374864578247
DENSE = "dense+h"
LABELS = frame.LABELS + ("attribution_valid", "centers_s")


def inputs(data, job, tracker):
    split = data/"data/validation"
    validation = read(job/"validation.json")
    source = read(job/"arms"/DENSE/"training.json")
    manifest = sha(split/"manifest.json")
    records = read(split/"manifest.json")
    assert manifest == (split/"manifest.sha256").read_text().strip() == validation["manifest_sha256"]
    assert len(records) == len({r["key"] for r in records}) == 4640
    workpoint = validation["arms"][DENSE]
    assert (workpoint["threshold"],validation["budget"],workpoint["overall"]["fp"]) == (THRESHOLD,28002,27985)
    weights = sha(job/"arms"/DENSE/"step-2400.pt")
    assert weights == workpoint["checkpoint_sha256"]
    assert source["updates"]==2400 and source["identity"]["validation"]==manifest
    assert source["stream"]==validation["training_stream"]
    lock = read(tracker)
    assert lock["method"]=="gap" and lock["validation_manifest_sha256"]==manifest
    assert lock["false_limit"]==540 and sha(Path(gap.__file__))==lock["source_sha256"]
    cache,cache_sha=checked_cache(job/"candidates/validation"/DENSE,[r["key"] for r in records],
                                dict(checkpoint_sha256=weights,manifest_sha256=manifest))
    assert cache.shape==(4640,2,256,256)
    identity=dict(weights=weights,manifest=manifest,tracker=sha(tracker),candidates=cache_sha,
                  data_stream=source["stream"],train_manifest=source["identity"]["train"],
                  score_source=sha(Path(frame.__file__)),threshold=THRESHOLD)
    return records,cache,lock,identity


def label(split,record):
    view,=record["views"]
    path=split/view["file"]
    if sha(path)!=view["sha256"]:
        raise ValueError(f"sample checksum differs: {path}")
    sample=dict(zip(LABELS,frame.load_arrays(path,LABELS)))
    assert bool(sample["native_background_unknown"])==frame.trial_is_unknown(record)
    return sample


def scene_points(record,sample,hz,p,keep):
    return frame.score_scene(frame.prepare(record,sample,np.where(keep,hz,np.nan),p,floor=THRESHOLD),THRESHOLD)


def found_sources(record,sample,hz,keep):
    """Return the per-frame source identities needed by the preregistered protections."""
    n=record["request"]["line_count"]
    wanted=range(256) if n==1 and not frame.trial_is_unknown(record) else (
        record["event"]["visible"] if record["request"]["group"]=="natural" else [])
    result=[]
    for t in wanted:
        present=sample["activity"][:,t] & sample["position_valid"][:,t]
        take=keep[:,t] & np.isfinite(hz[:,t]) & (hz[:,t]>=30.) & (hz[:,t]<=285.)
        distance=abs(sample["f_hz"][:,t,None]-hz[take,t])
        distance[~present]=np.inf
        indices=frame.match_frame(distance)
        if indices[0]>=0:
            result.append(int(t))
    return result


def recovery(record,sample,tracks,hz,gate):
    if not (frame.trial_is_unknown(record) and record["request"]["group"]=="natural"
            and record["event"].get("recovered_eligible",False)):
        return None
    p=record["request"]["p"]
    event=record["event"]
    identity=recovery_outcome(sample["f_hz"],sample["attribution_valid"],sample["centers_s"],
                              p["onset_s"]-p["fall_s"],p["onset_s"]+p["duration_s"]+p["rise_s"],tracks)
    assert identity["before"]==event["before"] and identity["after"]==event["after"]
    assert identity["outcome"] in {"correct","lost","abstain","wrong_neighbor"}
    times=identity["before"]+identity["after"]
    anchored=target_support(np.where(gate,hz,np.nan),sample["f_hz"],times).any(axis=0)
    identity["candidate_at_anchors"]=anchored.tolist()
    identity["shared_four_anchor_subset"]=bool(anchored.all())
    a=identity["prediction_row"]
    identity["predicted_at_anchors"]=[float(tracks[a,t]) if a is not None and np.isfinite(tracks[a,t]) else None
                                      for t in times]
    identity["recording"]=record["recording"]["encounter"]
    return identity


def unresolved_reports(record,sample,hz,keep):
    if record["request"]["group"]!="natural":
        return (0,0)
    a,b=sample["position_interval_hz"].transpose(2,0,1)
    times=record["event"]["plateau"]
    shared=(sample["activity"].all(0) & ~sample["position_valid"].any(0) & (a.max(0)<=b.min(0)))
    n=(keep & (hz>=a.min(0)) & (hz<=b.max(0))).sum(0)
    return int(shared[times].sum()),int((shared & (n>=2))[times].sum())


def readout_a(hz,p,config):
    gate=p>THRESHOLD
    candidates=[h[k] for h,k in zip(hz.T,gate.T)]
    tracks=reconnect_checked(candidates,config)
    return tracks,gate


def reconnect_checked(candidates,config):
    tracks=gap.reconnect(bounded_link(candidates),config)
    for expected,column in zip(candidates,tracks.T):
        if not np.array_equal(np.sort(expected),np.sort(column[np.isfinite(column)])):
            raise ValueError("gap linker changed the gated per-frame candidate multiset")
    return tracks


_INPUTS=None


def a_case(i):
    records,candidates,split,config=_INPUTS
    r=records[i]
    s=label(split,r)
    hz,p=candidates[i]
    tracks,keep=readout_a(hz,p,config)
    known=not frame.trial_is_unknown(r)
    values=scene_points(r,s,hz,p,keep)
    protection=found_sources(r,s,hz,keep)
    return dict(key=r["key"],scores=values,protected_frames=protection,
                recovery=recovery(r,s,tracks,hz,keep),false_tracks=false_count(tracks,s) if known else None,
                unresolved=unresolved_reports(r,s,hz,keep))


def summary(records, rows):
    scores=frame.summarize(records,[r["scores"] for r in rows])
    ev=[r["recovery"] for r in rows if r["recovery"] is not None]
    outcomes=Counter(r["outcome"] for r in ev)
    pair=[r for r in ev if r["shared_four_anchor_subset"]]
    subset=Counter(r["outcome"] for r in pair)
    return dict(scores=scores,events=len(ev),outcomes=outcomes,subset_events=len(pair),subset_outcomes=subset,
                false_tracks=sum(r["false_tracks"] for r in rows if r["false_tracks"] is not None),
                unresolved_frames=sum(r["unresolved"][0] for r in rows),
                unresolved_multiple=sum(r["unresolved"][1] for r in rows))


def preflight(args):
    global _INPUTS
    records,cache,lock,identity=inputs(args.data,args.job,args.tracker)
    train,digest=verified_manifest(args.data/"data/train")
    assert len(train)==9600 and max(r["request"]["line_count"] for r in train)==4
    assert digest==identity["train_manifest"] and prefix_stream(train,schedule(train),UPDATES)==identity["data_stream"]
    _INPUTS=(records,cache,args.data/"data/validation",lock["config"])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(a_case,range(len(records)),chunksize=8))
    assert [r["key"] for r in rows]==[r["key"] for r in records]
    result=summary(records,rows)
    g=result["scores"]
    assert (g["overall"]["fp"],g["overall"]["frames"])==(27985,552960)
    assert (g["isolated"]["mothers"],g["isolated"]["hit"],g["isolated"]["points"],g["isolated"]["duplicates"])==(64,8090,8114,881)
    assert (g["near_synthetic"]["hit"],g["near_synthetic"]["points"])==(83,84)
    assert (g["near_real"]["hit"],g["near_real"]["points"])==(134,140)
    protected={"isolated":[],"near_synthetic":[],"near_real":[]}
    for r,s in zip(records,rows):
        cohort=("near_"+r["background"] if r["request"]["group"]=="natural" else
                "isolated" if r["request"]["line_count"]==1 and not frame.trial_is_unknown(r) else None)
        if cohort is not None:
            protected[cohort].extend((r["key"],t,0) for t in s["protected_frames"])
    assert [len(protected[k]) for k in ("isolated","near_synthetic","near_real")]==[8090,83,134]
    publish_json(args.out/"a-rows.json",rows)
    publish_json(args.out/"a-lock.json",dict(identity=identity,baseline=result,protected=protected,
                    rows_sha256=sha(args.out/"a-rows.json"),query_capacity=4,
                    event_keys=[r["key"] for r in rows if r["recovery"] is not None],
                    subset_keys=[r["key"] for r in rows if r["recovery"] and r["recovery"]["shared_four_anchor_subset"]]))
    print("A locked",result,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("data","job","tracker","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=6)
    preflight(parser.parse_args())


if __name__=="__main__":
    main()
