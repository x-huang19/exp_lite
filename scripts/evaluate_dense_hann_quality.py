"""Validate the new quality ranking without changing actual candidate admission."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from scripts import compare_dense_hann_dedup as dedup
from scripts import single_band_frame_detection as frame
from scripts.audit_dense_dedup_protection import checked_cache
from scripts.audit_single_band_scale_development import sha
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_train import BATCH, UPDATES, publish_json
from scripts.train_dense_hann_quality import load_detector
from src.model.single_band_dense_hann import DENSE_HANN, dense_hann_candidates


def locked_validation(data,job,out):
    records,labels,manifest = frame.read_labels(data,"validation")
    lock_path=job/"validation.json"
    lock=read(lock_path)
    archived=lock["arms"][DENSE_HANN]
    if manifest!=lock["manifest_sha256"]:
        raise ValueError("validation labels disagree with the frozen manifest")
    original,cache_sha=checked_cache(job/"candidates"/"validation"/DENSE_HANN,[r["key"] for r in records],
                  dict(checkpoint_sha256=archived["checkpoint_sha256"],manifest_sha256=manifest))
    training=read(out/"training.json")
    if (not training["p_and_centers_bitwise_equal"] or training["counts"]["batches"]!=UPDATES
            or training["identity"]["base_checkpoint_sha256"]!=archived["checkpoint_sha256"]
            or training["identity"]["validation_sha256"]!=sha(lock_path) or training["stream"]!=lock["training_stream"]):
        raise ValueError("quality training does not match its frozen detector")
    return records,labels,original,dict(checkpoint_sha256=archived["checkpoint_sha256"],manifest_sha256=manifest,
                     detector_cache_sha256=cache_sha,detector_lock_sha256=sha(lock_path),threshold=archived["threshold"])


def quality_cache(job,out,files,keys,reference,original,role):
    weights=out/"step-2400.pt"
    quality_sha=sha(weights)
    if quality_sha!=weights.with_suffix(".pt.sha256").read_text().strip():
        raise ValueError("quality head checkpoint digest mismatch")
    dirpath=out/"candidates"/role
    receipt_path=dirpath/"receipt.json"
    expected=dict(reference,quality_checkpoint_sha256=quality_sha,keys=keys)
    if not receipt_path.is_file():
        started=monotonic()
        dirpath.mkdir(parents=True)
        detector,_,_,digest=load_detector(job)
        state=torch.load(weights,map_location="cpu")
        training=read(out/"training.json")
        if (digest!=reference["checkpoint_sha256"] or state["identity"]!=training["identity"]
                or state["stream"]!=training["stream"] or state["update"]!=UPDATES
                or state["counters"]!=training["counts"]):
            raise ValueError("quality checkpoint does not match the terminal receipt")
        head=nn.Conv2d(detector.backbone.decoder.out_channels,1,1).cuda().eval()
        head.load_state_dict(state["weights"])
        qualities=np.lib.format.open_memmap(dirpath/"quality.npy",mode="w+",dtype=np.float32,
                                            shape=(len(files),*original.shape[2:]))
        with torch.inference_mode():
            for start in range(0,len(files),BATCH):
                mixture=np.stack([frame.load_arrays(f,("mixture",))[0] for f in files[start:start+BATCH]])
                with torch.autocast("cuda",dtype=torch.float16):
                    output=detector(torch.from_numpy(mixture).cuda(),return_features=True)
                    q=head(output["decoder_features"])[:,0].float().sigmoid().transpose(1,2)
                f,p=(x.cpu().numpy() for x in dense_hann_candidates(output))
                expected_f,expected_p=original[start:start+len(mixture)].transpose(1,0,2,3)
                if not np.array_equal(f,expected_f) or not np.array_equal(p,expected_p):
                    raise ValueError(f"frozen detector candidate changed in {role} batch starting at {start}")
                if not torch.isfinite(q).all():
                    raise ValueError(f"nonfinite quality in {role} batch {start}")
                qualities[start:start+len(mixture)]=q.cpu().numpy()
                if start%512==0:
                    print(role,start+len(mixture),"/",len(files),flush=True)
        qualities.flush()
        del qualities
        publish_json(receipt_path,dict(expected,base_detector_bitwise_equal=True,
                                    seconds=monotonic()-started,quality_sha256=sha(dirpath/"quality.npy")))
    receipt=read(receipt_path)
    if (any(receipt[k]!=v for k,v in expected.items()) or not receipt["base_detector_bitwise_equal"]
            or receipt["quality_sha256"]!=sha(dirpath/"quality.npy")):
        raise ValueError("quality cache provenance mismatch")
    return np.load(dirpath/"quality.npy",mmap_mode="r",allow_pickle=False),receipt["quality_sha256"]


def sorting_comparison(data,job,out):
    records,samples,original,reference=locked_validation(data,job,out)
    files=[data/"data/validation"/r["views"][0]["file"] for r in records]
    qualities,quality_sha=quality_cache(job,out,files,[r["key"] for r in records],reference,original,"validation")
    threshold=reference["threshold"]
    previous=job/"adjacent-dedup-20261122a/validation.json"
    reference_results=read(previous)
    trace=read(job/"dedup-protection-20261122a/trace.json")
    if trace["previous_report_sha256"]!=sha(previous) or trace["candidate_sha256"]!=reference["detector_cache_sha256"]:
        raise ValueError("the 29-frame trace differs from the frozen candidates")
    recovered,new_losses,observed = [],[],set()
    weak=Counter()
    rows=[[],[]]
    for r,s,(hz,p),q in zip(records,samples,original,qualities):
        masks=[dedup.suppress(hz,p,threshold,rank=rank) for rank in (p,p*q)]
        scenes=[frame.prepare(r,s,np.where(drop,np.nan,hz),p,floor=threshold) for drop in masks]
        for dest,scene in zip(rows,scenes):
            dest.append(frame.score_scene(scene,threshold))
        if r["request"]["group"]!="natural":
            continue
        gap=abs(s["f_hz"][0]-s["f_hz"][1])
        old,new=[dedup.matched_cells(scene)>=0 for scene in scenes]
        for i,(a,b) in enumerate(((old,new),(new,old))):
            weak[(r["background"],i)]+=int((scenes[0][1]&a[0]&~b[0]).sum())
        close=(gap>=1.5)&(gap<3.)
        raw=(dedup.matched_cells(frame.prepare(r,s,hz,p,floor=threshold))>=0).all(axis=0)&close
        lost=raw & ~old.all(axis=0)
        observed.update((r["key"],int(t)) for t in np.flatnonzero(lost))
        for pick,into in ((lost & new.all(axis=0),recovered),(raw & old.all(axis=0) & ~new.all(axis=0),new_losses)):
            into.extend(dict(key=r["key"],frame=int(t),background=r["background"]) for t in np.flatnonzero(pick))
    trace_map={(r["key"],r["frame"]):r for r in trace["frames"]}
    if observed!=set(trace_map) or len(observed)!=29:
        raise ValueError("old ranking did not reproduce the exact 29 lost pairs")
    result=[frame.summarize(records,x) for x in rows]
    for arm in result:
        for group in arm:
            arm[group].pop("raw_hit")
    if result[0]!=reference_results["dedup"]:
        raise ValueError("old ranking did not reproduce the archived validation profile")
    fixes=len(recovered)
    regressions=len(new_losses)
    new=result[1]
    conditions=dict(net_positive=fixes>regressions,duplicates=new["overall"]["duplicates"]<=6,
                    near_synthetic=new["near_synthetic"]["hit"]>=83,near_real=new["near_real"]["hit"]>=134)
    third_recovered=sum(bool(trace_map[r["key"],r["frame"]]["third_blocker_cells"]) for r in recovered)
    return dict(reference=reference,quality_sha256=quality_sha,original=result[0],quality_rank=new,
                conditions=conditions,passes=all(conditions.values()),recovered=recovered,
                new_losses=new_losses,third_recovered=third_recovered,direct_recovered=fixes-third_recovered,
                net_dual=fixes-regressions,dual_hits=99944+fixes-regressions,dual_exposure=99973,
                weak_discordant={b:dict(original_only=weak[b,0],quality_only=weak[b,1]) for b in ("synthetic","real")},
                paired=frame.paired(records,*rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","job","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    publish_json(args.out/"sorting-validation.json",sorting_comparison(args.data,args.job,args.out))


if __name__=="__main__":
    main()
