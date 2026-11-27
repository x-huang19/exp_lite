"""Export each matched terminal detector once and score it on the frozen sets."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from scripts import dense_track_query_baseline as geometry
from scripts import direct_line_query_switch as switch
from scripts import single_band_crowding_replay as crowd
from scripts import single_band_gap_tracking as gap
from scripts.audit_single_band_scale_development import publish, sha
from scripts.near_weak_fair_inputs import (
    ARMS, CAP, BATCH, TOTAL_UPDATES, VALIDATION, a_arm, formal, holdout_root, read,
    self_state, switch_root,
)
from scripts.near_weak_fair_score import (
    checked_predictions, compare_points, near_detection, pinned_frame, summarize_near, validation_data,
)
from scripts.near_weak_fair_train import build


HOLDOUT = "2d364d1ef49b1ade12ce1ca6ea2cea54a974692d901381cd4a55733c4fccb270"


def dataset(node, role):
    if role=="validation":
        root = formal(node)/"data/validation"
        manifest = root/"manifest.json"
        assert sha(manifest)==VALIDATION
        rows = read(manifest)
        return [(r["key"],root/r["views"][0]["file"],r["views"][0]["sha256"]) for r in rows],rows
    if role=="switch":
        root = switch_root(node)
        inputs = switch.switch_inputs(root)
        return [(f"{r['key']}_{v['kind']}",root/v["file"],v["sha256"])
                 for r,_ in inputs for v in r["views"]],inputs
    root = holdout_root(node)
    manifest = root/"manifest.json"
    assert sha(manifest)==HOLDOUT
    rows = read(manifest)["rows"]
    return [(Path(v["file"]).stem,root/"data"/v["file"],v["sha256"])
             for r in rows for v in r["views"]],rows


def recovery_counts(rows):
    events = [r for r in rows if r is not None]
    assert len(events)==601
    result = {}
    for k,r in (("all",events),("four_anchors",[x for x in events if x["shared_four_anchor_subset"]])):
        counts = Counter(x["outcome"] for x in r)
        result[k] = dict(events=len(r),**{key:counts[key] for key in ("correct","wrong_neighbor","lost","abstain")})
    return result


def switch_counts(rows):
    result = {}
    for group, expected in (("synthetic",83),("real",98)):
        items = [f for r in rows if r["background"]==group for f in r["frames"]]
        assert len(items)==expected
        result[group] = dict(frames=len(items),
            on_both=sum(not f["on_weak_miss"] and not f["on_strong_miss"] for f in items),
            off_extra=sum(f["off_weak_extra"] for f in items),success=sum(f["success"] for f in items))
    return result


def holdout_groups(rows):
    result = {}
    for tier in ("5-9","10-17"):
        group = [r for r in rows if r["tier"]==tier]
        report = dict(mothers=len(group),joint_mothers=sum(bool(r["common"]) for r in group),
                      joint_frames=sum(len(r["common"]) for r in group),views={})
        for v in crowd.VIEWS:
            items = [r["scores"][v] for r in group]
            report["views"][v] = {k:sum(m[k] for m in items) for k in crowd.PAIR_METRICS}
            report["views"][v]["on"] = {k:sum(m["on"][k] for m in items) for k in items[0]["on"]}
        result[tier] = report
    main = result["5-9"]
    assert (main["mothers"],main["joint_frames"],main["joint_mothers"])==(48,38,18)
    assert main["views"]["far"]["on"]["frames"]==12288
    return result


def reference_boundaries(node, archive, out):
    root = a_arm(node)
    comparison = read(root.parent/"comparison.json")
    direct = read(root/"direct-rows.json")
    switch_rows = comparison["switch_rows"]["A"]["rows"]
    _, sw = dataset(node,"switch")
    assert [row["key"] for row,_ in sw]==[row["key"] for row in switch_rows]
    assert all(row["observable_frames"]==[f["frame"] for f in cached["frames"]]
               for (row,_),cached in zip(sw,switch_rows))
    hold = holdout_root(node)
    metric_file = hold/"evaluation.json"
    assert sha(metric_file)==sha(archive/hold.name/"evaluation.json")
    _, manifest = dataset(node,"holdout")
    existing = read(metric_file)["rows"]
    assert [(r["key"],r["common"]) for r in manifest]==[(r["key"],r["common"]) for r in existing]
    rows = [dict(key=r["key"],tier=r["tier"],common=r["common"],scores=r["metrics"]["A"]) for r in existing]
    publish(out/"A-boundaries.json",dict(head=read(root/"result.json")["head"],
        switch=dict(counts=switch_counts(switch_rows),rows=switch_rows),
        holdout=holdout_groups(rows),holdout_source=sha(metric_file),
        recovery=recovery_counts([r["recovery"] for r in direct])))


def expected_end(out, arm, lock):
    base = out/arm
    assert (out/f"{arm}.exit").read_text().strip()=="0"
    training = read(base/"training.json")
    assert training["totals"]==lock["totals"] and training["identity"]["control"]==sha(out/"input-lock.json")
    file = base/f"step-{TOTAL_UPDATES}.pt"
    assert file.with_suffix(".pt.sha256").read_text().strip()==training["head"]
    return base, file, training


def inference(node, out, lock, arm, role, fraction):
    base, weight, training = expected_end(out,arm,lock)
    if role!="validation":
        point = read(base/"point-result.json")
        assert point["head"]==training["head"] and point["input_lock"]==sha(out/"input-lock.json")
    torch.cuda.set_per_process_memory_fraction(fraction)
    model = build(arm,lock)
    check = self_state(weight,training["head"])
    assert check["identity"]==training["identity"] and check["update"]==TOTAL_UPDATES
    model.load_state_dict(check["weights"])
    model.eval().requires_grad_(False)
    values,_ = dataset(node,role)
    folder = base/"predictions"/role
    folder.mkdir(parents=True,exist_ok=True)
    identity = dict(head=training["head"],role=role,keys=[k for k,_,_ in values],
                    sources=[digest for _,_,digest in values],scorer=lock["score_sha256"])
    publish(folder/"identity.json",identity)
    from scripts import single_band_fldnet_baseline as fld
    if arm=="mdl":
        from scripts.single_band_mdl_evaluate import predict_one
    pending = [r for r in values if not (folder/(r[0]+".npz")).is_file()]
    size = 1 if arm=="mdl" else BATCH
    for i in range(0,len(pending),size):
        selected = pending[i:i+size]
        xs = []
        for _,path,digest in selected:
            if sha(path)!=digest:
                raise ValueError(f"evaluation view changed: {path}")
            with np.load(path,allow_pickle=False) as sample:
                xs.append(dict(mixture=sample["mixture"]))
        pred = [predict_one(model,x) for x in xs] if arm=="mdl" else [(p,[]) for p in fld.predict(model,xs)]
        for (key,_,_), ((hz,prob,_),boxes) in zip(selected,pred):
            assert hz.shape==prob.shape==(256,256) and np.isfinite(prob).all()
            with NamedTemporaryFile(dir=folder,suffix=".npz",delete=False) as tmp:
                stage = Path(tmp.name)
                np.savez_compressed(tmp,hz=hz,prob=prob,
                    boxes=np.asarray([r["box"] for r in boxes],dtype=np.float32).reshape(-1,4),
                    bounds=np.asarray([r["bounds"] for r in boxes],dtype=np.int16).reshape(-1,4),
                    box_scores=np.asarray([r["score"] for r in boxes],dtype=np.float32))
            stage.chmod(0o644)
            stage.replace(folder/(key+".npz"))
        if i==0 or i%128==0:
            print(arm,role,"new views",i+len(selected),"/",len(pending),
                  "reserve_MiB",round(torch.cuda.max_memory_reserved()/2**20),flush=True)
    assert {p.stem for p in folder.glob("*.npz")}==set(identity["keys"])
    publish(base/f"export-{role}.json",dict(identity=sha(folder/"identity.json"),views=len(values),
                                             model=training["head"],peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))


def from_cache(folder, name):
    with np.load(folder/(name+".npz"),allow_pickle=False) as result:
        return result["hz"],result["prob"]


def point_and_recovery(node, out, lock, arm):
    base,_,training = expected_end(out,arm,lock)
    frame = pinned_frame(lock)
    records,samples = validation_data(node,lock)
    folder = base/"predictions/validation"
    assert read(folder/"identity.json")["head"]==training["head"]
    candidates, receipt = checked_predictions(folder,records,frame,mdl=arm=="mdl")
    point, _ = frame.evaluate(records,samples,candidates,cap=CAP,floor=0.)
    cut = point["threshold"]
    rows = near_detection(records,samples,candidates,cut,frame,lock)
    a = read(out/"A-primary.json")
    assert a["input_lock"]==sha(out/"input-lock.json")
    publish(base/"point-result.json",dict(arm=arm,head=training["head"],updates=TOTAL_UPDATES,threshold=cut,
        input_lock=sha(out/"input-lock.json"),scores=point,near=summarize_near(rows),frames=rows,
        A_minus=compare_points(a["frames"],rows),cache=receipt))
    tracker = read(node/"paper-gap-link-20261121a/tracker-lock.json")
    assert tracker["method"]=="gap" and tracker["validation_manifest_sha256"]==VALIDATION
    assert sha(Path(gap.__file__))==tracker["source_sha256"]
    events = []
    for r,sample,(hz,p) in zip(records,samples,candidates):
        if r["background"]!="real" or r["request"]["group"]!="natural" or not r["event"].get("recovered_eligible",False):
            continue
        keep = (p>cut) & np.isfinite(hz)
        tracks = geometry.reconnect_checked([x[m] for x,m in zip(hz.T,keep.T)],tracker["config"])
        events.append(geometry.recovery(r,sample,tracks,hz,keep))
    a_rows = [r["recovery"] for r in read(a_arm(node)/"direct-rows.json") if r["recovery"] is not None]
    assert [(e["before"],e["after"],e["recording"]) for e in events]==[
        (e["before"],e["after"],e["recording"]) for e in a_rows]
    publish(base/"recovery-result.json",dict(tracker=tracker["source_sha256"],threshold=cut,
                                              counts=recovery_counts(events),events=events))


def score_boundaries(node, out, lock, arm):
    base,_,training = expected_end(out,arm,lock)
    point = read(base/"point-result.json")
    cut = point["threshold"]
    assert point["head"]==training["head"]
    sw = base/"predictions/switch"
    assert read(sw/"identity.json")["head"]==training["head"]
    switch_rows = []
    _,inputs = dataset(node,"switch")
    for row, truth in inputs:
        gated = [crowd.reports(*from_cache(sw,f"{row['key']}_{v['kind']}"),cut) for v in row["views"]]
        graded = switch.grade_pair(*gated,truth,row["observable_frames"])
        switch_rows.append(dict(key=row["key"],background=row["background"],frames=graded))
    publish(base/"switch-result.json",dict(threshold=cut,counts=switch_counts(switch_rows),rows=switch_rows))
    hold = base/"predictions/holdout"
    assert read(hold/"identity.json")["head"]==training["head"]
    _, rows = dataset(node,"holdout")
    scored = []
    for row in rows:
        samples, candidates = [], []
        for v in row["views"]:
            p = holdout_root(node)/"data"/v["file"]
            assert sha(p)==v["sha256"]
            samples.append(crowd.sample_arrays(p))
            candidates.append(from_cache(hold,p.stem))
        s = crowd.score_family(row,samples,{arm:candidates},{arm:cut})[arm]
        scored.append(dict(key=row["key"],tier=row["tier"],common=row["common"],scores=s))
    publish(base/"holdout-result.json",dict(manifest=HOLDOUT,threshold=cut,groups=holdout_groups(scored),rows=scored))


def table(out):
    lock = read(out/"input-lock.json")
    a = read(out/"A-primary.json")
    bounds = read(out/"A-boundaries.json")
    methods = {"A":dict(threshold=a["threshold"],overall=a["score"]["overall"],near=a["near"],
                       paired_rows=a["frames"],switch=bounds["switch"]["counts"],
                       holdout=bounds["holdout"],recovery=bounds["recovery"])}
    for arm in ARMS:
        root = out/arm
        train = read(root/"training.json")
        point = read(root/"point-result.json")
        assert train["totals"]==lock["totals"] and point["head"]==train["head"]
        methods[arm] = dict(threshold=point["threshold"],overall=point["scores"]["overall"],near=point["near"],
            A_minus=point["A_minus"],paired_rows=point["frames"],switch=read(root/"switch-result.json")["counts"],
            holdout=read(root/"holdout-result.json")["groups"],recovery=read(root/"recovery-result.json")["counts"])
    publish(out/"main-table.json",dict(training=lock["totals"],validation=VALIDATION,cap=CAP,
        scope="frozen development validation; point detections before gap linking",methods=methods,
        short_budget={arm:read(out/f"short-{arm}.json")["near"] for arm in ARMS}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("reference","validation","score","switch","holdout","boundaries","table"))
    for name in ("node","archive","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--memory-fraction",type=float,default=.65)
    args = parser.parse_args()
    torch.set_num_threads(1)
    lock = read(args.out/"input-lock.json")
    if args.stage=="reference":
        reference_boundaries(args.node,args.archive,args.out)
    elif args.stage=="table":
        table(args.out)
    elif args.arm is None:
        parser.error("--arm is required for this stage")
    elif args.stage=="score":
        point_and_recovery(args.node,args.out,lock,args.arm)
    elif args.stage=="boundaries":
        score_boundaries(args.node,args.out,lock,args.arm)
    else:
        inference(args.node,args.out,lock,args.arm,args.stage,args.memory_fraction)


if __name__=="__main__":
    main()
