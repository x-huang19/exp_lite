"""Audit location-quality ranking failures on frozen validation only."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts import single_band_frame_detection as frame
from scripts.audit_single_band_scale_development import sha
from scripts.evaluate_dense_hann_quality import locked_validation
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_train import BATCH, publish_json
from scripts.train_dense_hann_quality import load_detector
from src.model.dense_hann_location_quality import quality_targets
from src.model.single_band_dense_hann import dense_hann_candidates
from src.model.weak_line_single_band import BAND_START_HZ


TOL = frame.TOLERANCE_HZ
# Truth gap, conflict gap, two errors to victim's truth, signed activity margin.
CALIPERS = np.array([.25,.15,.15,.15,.01])


def pair(i,t,source,victim,blocker,truth,hz,p,q):
    cells=[victim,blocker]
    f = hz[cells,t].astype(float)
    activity,quality=p[cells,t],q[cells,t]
    errors = abs(truth[:,t,None]-f)
    return dict(index=i,frame=t,source=source,cells=cells,hz=f.tolist(),
                errors_hz=errors.tolist(),p=activity.tolist(),q=quality.tolist(),
                product=(activity*quality).tolist(),
                truth_hz=truth[:,t].tolist(),blocker_supports_other=bool(errors[1-source,1]<=TOL))


def geometry(row):
    return (abs(np.diff(row["truth_hz"])[0]),abs(np.diff(row["hz"])[0]),
            *row["errors_hz"][row["source"]],row["p"][1]-row["p"][0])


def wrong(row,score):
    a,b = row[score]
    return b>a or (b==a and row["cells"][1]<row["cells"][0])


def audited_labels(sample,row,hz,p,threshold):
    t=row["frame"]
    active=sample["activity"][:,t]
    valid=sample["position_valid"][:,t]
    unknown=bool(sample["native_background_unknown"])
    batch=dict(f_hz=sample["f_hz"][None,:,t:t+1],activity=active[None,:,None],
               position_valid=valid[None,:,None],
               position_interval_hz=sample["position_interval_hz"][None,:,t:t+1],
               native_background_unknown=np.array([unknown]))
    batch={k:torch.from_numpy(v) for k,v in batch.items()}
    candidates=[torch.from_numpy(x[:,t].copy())[None,None] for x in (hz,p)]
    target,mask=quality_targets(*candidates,batch,threshold)
    # Only tests the label rule relative to the annotated injected centers.
    batch["native_background_unknown"]=torch.tensor([False])
    _,without_domain=quality_targets(*candidates,batch,threshold)
    return dict(values=target[0,0,row["cells"]].tolist(),used=mask[0,0,row["cells"]].tolist(),
                mask_if_complete=without_domain[0,0,row["cells"]].tolist(),native_background_unknown=unknown)


def risk_pairs(i,sample,hz,p,q,threshold):
    truth=sample["f_hz"]
    gap=abs(truth[0]-truth[1])
    eligible=(gap>=1.5)&(gap<3.)&(sample["activity"]&sample["position_valid"]).all(0)
    if not eligible.any():
        return
    support=(abs(truth[:,None,:]-hz)<=TOL)&(p>threshold)[None,:,:]
    for source in (0,1):
        for t in np.flatnonzero(eligible & (support[source].sum(0)==1) & support[1-source].any(0)):
            victim=int(support[source,:,t].argmax())
            if not support[1-source,np.arange(len(hz))!=victim,t].any():
                continue
            for blocker in (victim-1,victim+1):
                if (0<=blocker<len(hz) and p[blocker,t]>threshold and not support[source,blocker,t]
                        and abs(hz[blocker,t]-hz[victim,t])<=TOL):
                    yield pair(i,int(t),source,victim,blocker,truth,hz,p,q)


def matched_panel(focus,by_domain,records):
    excluded={r["index"] for r in focus}
    pairs={}
    for label,rows in by_domain.items():
        candidates=[r for r in rows if r["index"] not in excluded]
        pairs[label]=(candidates,np.asarray([geometry(r) for r in candidates]).reshape(-1,5))
    result=[]
    for j,subject in enumerate(focus):
        for background,(rows,x) in pairs.items():
            dif=abs(x-geometry(subject))
            sign=(np.sign(x[:,4])==np.sign(geometry(subject)[4]))
            kind=np.asarray([r["blocker_supports_other"]==subject["blocker_supports_other"] for r in rows],dtype=bool)
            ids=np.flatnonzero((dif<=CALIPERS).all(1)&sign&kind)
            if not len(ids):
                continue
            best=int(ids[((dif[ids]/CALIPERS)**2).sum(1).argmin()])
            chosen=rows[best]
            result.append(dict(chosen,group="control_"+background,focus_id=j,
                               match_distance=dif[best].tolist(),key=records[chosen["index"]]["key"]))
    return result


def audit(data,job,quality,out):
    records,labels,pred,reference=locked_validation(data,job,quality)
    threshold=reference["threshold"]
    cache=quality/"candidates/validation"
    receipt=read(cache/"receipt.json")
    for k,v in reference.items():
        if receipt[k]!=v:
            raise ValueError("quality receipt differs from the locked validation")
    sort=read(quality/"sorting-validation.json")
    diag=read(quality/"sorting-diagnosis.json")
    trace=read(job/"dedup-protection-20261122a/trace.json")
    keys={r["key"]:i for i,r in enumerate(records)}
    if (receipt["keys"]!=list(keys) or receipt["quality_sha256"]!=sha(cache/"quality.npy")
            or diag["sorting_sha256"]!=sha(quality/"sorting-validation.json")
            or reference!=sort["reference"] or receipt["quality_sha256"]!=sort["quality_sha256"]):
        raise ValueError("candidate or diagnosis receipt mismatch")
    q=np.load(cache/"quality.npy",mmap_mode="r")
    if q.shape!=pred[:,0].shape:
        raise ValueError("quality cache shape differs")
    first={(r["key"],r["frame"]):r for r in trace["frames"]}
    focus=[]

    def add(key,t,source,cv,cb,group):
        i=keys[key]
        hz,p=pred[i]
        labels1=labels[i]
        item=pair(i,t,source,cv,cb,labels1["f_hz"],hz,p,q[i])
        focus.append(dict(item,key=key,background=records[i]["background"],group=group,
                          labels=audited_labels(labels1,item,hz,p,threshold)))

    for r in diag["original_losses"]:
        source=first[r["key"],r["frame"]]
        for c in r["conflicts"]:
            if c["third"]:
                add(r["key"],r["frame"],c["target"],c["victim_grid"]-BAND_START_HZ,
                    c["blocker_grid"]-BAND_START_HZ,"previous_third")
    for r in diag["new_losses"]:
        for lost in r["losses"]:
            for b in lost["blockers"]:
                add(r["key"],r["frame"],lost["source"],lost["victim"]["grid_hz"]-BAND_START_HZ,
                    b["grid_hz"]-BAND_START_HZ,"new_loss")
    if Counter(r["group"] for r in focus)!=dict(previous_third=27,new_loss=8):
        raise ValueError("expected one pair per affected frame")
    if sum(r["q"][1]>r["q"][0] for r in focus if r["group"]=="previous_third")!=25:
        raise ValueError("the 25 incorrect quality orders were not reproduced")
    by_domain=defaultdict(list)
    for i,(r,s,(hz,p),q1) in enumerate(zip(records,labels,pred,q)):
        if r["request"]["group"]=="natural":
            by_domain[r["background"]].extend(risk_pairs(i,s,hz,p,q1,threshold))
    controls=matched_panel(focus,by_domain,records)
    totals={}
    for background,rows in by_domain.items():
        recipe=Counter()
        for r in rows:
            name=records[r["index"]]["request"]["p"]["recipe"] if background=="synthetic" else "real"
            for k in ("all","wrong_p","wrong_q","wrong_product"):
                recipe[name,k]+=int(k=="all" or wrong(r,k.split("_")[-1]))
        totals[background]=dict(pairs=len(rows),mothers=len({x["index"] for x in rows}),
                       wrong_p=sum(wrong(r,"p") for r in rows),wrong_q=sum(wrong(r,"q") for r in rows),
                       wrong_product=sum(wrong(r,"product") for r in rows),
                       by_recipe={name:{k:recipe[name,k] for k in ("all","wrong_p","wrong_q","wrong_product")}
                                  for name in sorted({name for name,_ in recipe})})
    matched=[]
    for j,subject in enumerate(focus):
        peers={r["group"]:r for r in controls if r["focus_id"]==j}
        if len(peers)==2:
            matched.append(dict(focus_id=j,real_wrong=wrong(peers["control_real"],"q"),
                                synthetic_wrong=wrong(peers["control_synthetic"],"q")))
    return dict(reference=reference,quality_cache_sha256=receipt["quality_sha256"],
                diagnosis_sha256=sha(quality/"sorting-diagnosis.json"),
                calipers=CALIPERS.tolist(),risk_totals=totals,focus=focus,controls=controls,
                matched_control_orders=matched)


def features(data,job,quality,out):
    panel=read(out/"labels-and-background.json")
    receipt=read(quality/"candidates/validation/receipt.json")
    weights=quality/"step-2400.pt"
    if sha(weights)!=receipt["quality_checkpoint_sha256"] or receipt["quality_sha256"]!=panel["quality_cache_sha256"]:
        raise ValueError("feature readout weights/cache mismatch")
    detector,_,_,det_sha=load_detector(job)
    if det_sha!=panel["reference"]["checkpoint_sha256"]:
        raise ValueError("detector mismatch")
    head=nn.Conv2d(detector.backbone.decoder.out_channels,1,1).cuda().eval()
    head.load_state_dict(torch.load(weights,map_location="cpu")["weights"])
    directory=data/"data/validation"
    manifest=directory/"manifest.json"
    if sha(manifest)!=panel["reference"]["manifest_sha256"]:
        raise ValueError("validation feature manifest changed")
    records=read(manifest)
    requests=defaultdict(list)
    for row in panel["focus"]+panel["controls"]:
        requests[row["index"]//BATCH*BATCH].append(row)
    p0=np.load(job/"candidates/validation/dense+h/predictions.npy",mmap_mode="r")
    q0=np.load(quality/"candidates/validation/quality.npy",mmap_mode="r")
    entries=[]
    w_p=detector.readout.weight[0].detach().cpu().numpy().ravel()
    w_q=head.weight[0].detach().cpu().numpy().ravel()
    def cosine(a,b):
        denom=np.linalg.norm(a)*np.linalg.norm(b)
        return float(a@b/denom) if denom else 0.
    with torch.inference_mode():
        for start,rows in sorted(requests.items()):
            signals=[]
            for rec in records[start:start+BATCH]:
                view=rec["views"][0]
                path=directory/view["file"]
                if sha(path)!=view["sha256"]:
                    raise ValueError("validation feature source view changed")
                signals.append(frame.load_arrays(path,("mixture",))[0])
            x=np.stack(signals)
            with torch.autocast("cuda",dtype=torch.float16):
                y=detector(torch.from_numpy(x).cuda(),return_features=True)
                q=head(y["decoder_features"])[:,0].float().sigmoid().transpose(1,2)
            hz,p=(a.cpu().numpy() for a in dense_hann_candidates(y))
            match=p0[start:start+len(x)]
            if (not np.array_equal(hz,match[:,0]) or not np.array_equal(p,match[:,1])
                    or not np.array_equal(q.cpu().numpy(),q0[start:start+len(x)])):
                raise ValueError(f"frozen p/f/q differ in validation batch {start}")
            for row in rows:
                i,t,c=row["index"]-start,row["frame"],row["cells"]
                a,b=y["decoder_features"][i,:,t][:,c].T.float().cpu().numpy()
                signal=x[i,0,t]
                amp=signal[c]
                entries.append(dict(group=row["group"],key=records[row["index"]]["key"],frame=t,cells=c,
                                    decoder_cosine=cosine(a,b),decoder_l2=float(np.linalg.norm(b-a)),
                                    activity_projection=float(w_p@(b-a)),quality_projection=float(w_q@(b-a)),
                                    spectrum_blocker_minus_victim_db=float(20*np.log10(max(amp[1],1e-20)/max(amp[0],1e-20))),
                                    p=row["p"],q=row["q"]))
    return dict(panel_sha256=sha(out/"labels-and-background.json"),read_only=True,
                batched_views=sum(min(BATCH,len(records)-i) for i in requests),pairs=entries,
                global_q_p_weight_cosine=cosine(w_q,w_p),candidate_replay_bitwise_equal=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("labels","features"))
    for name in ("data","job","quality","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.stage=="labels":
        publish_json(args.out/"labels-and-background.json",audit(args.data,args.job,args.quality,args.out))
    else:
        publish_json(args.out/"decoder-features.json",features(args.data,args.job,args.quality,args.out))


if __name__=="__main__":
    main()
