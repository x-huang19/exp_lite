"""Fit one candidate-only track-query decoder and compare it to the locked gap readout."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts import dense_track_query_baseline as baseline
from scripts import single_band_frame_detection as frame
from scripts.audit_single_band_scale_development import sha
from scripts.single_band_four_arms import optimizer
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_train import (
    BATCH, SEED, UPDATES, FrozenViews, checkpoint, extend_stream, gpu_batch, gpu_utilization,
    publish_json, schedule, verified_manifest,
)
from scripts.train_dense_hann_quality import load_detector
from src.model.dense_track_query import DenseTrackQuery, QUERY_COUNT, THRESHOLD, decode, objective, pack_candidates
from src.model.single_band_dense_hann import dense_hann_candidates

COUNTERS=("candidate_frames","state_frames","assigned_queries","coverage_missed","ambiguous_matches",
          "unresolved_state_frames","observed_off_frames","known_empty_queries")
OFF_AUDIT="02068cd703adabf752581af6a2e634135d9a7cc971acf4f9654c5b8929b4d628"


class QueryViews(FrozenViews):
    def __init__(self,directory,rows,references,off_cases):
        super().__init__(directory,rows,references,dense=True)
        self.off_cases=off_cases

    def __getitem__(self,index):
        item=super().__getitem__(index)
        mother,selected=self.references[index]
        row=self.rows[mother]
        view=row["views"][selected]
        path=self.directory/view["file"]
        if item["present"].any():
            attribution,centers,peak=frame.load_arrays(path,("attribution_valid","centers_s","mixture_peak_hz"))
        else:
            attribution,centers=frame.load_arrays(path,("attribution_valid","centers_s"))
            peak=np.empty((0,256))
        n=len(item["present"])-len(attribution)
        item["attribution_valid"]=torch.from_numpy(np.pad(attribution,((0,n),(0,0))))
        item["mixture_peak_hz"]=torch.from_numpy(np.pad(peak,((0,n),(0,0)),constant_values=np.nan)).float()
        p=row["request"]["p"]
        item["before"]=torch.from_numpy(centers < p["onset_s"]-p["fall_s"])
        confirmed=torch.zeros_like(item["activity"])
        off_frames=self.off_cases.get((row["key"],view["file"]))
        if off_frames:
            assert view["kind"]=="off" and not item["activity"][0,off_frames].any()
            confirmed[0,off_frames]=True
        item["audited_off"]=confirmed
        return item


def audited_off(args, records):
    if sha(args.off_audit)!=OFF_AUDIT:
        raise ValueError("audited train off views changed")
    old=read(args.off_audit)["train_pairs"]
    wanted={(r["key"],r["views"][1]):r["supervisable_frames"] for r in old if r["supervisable_frames"]}
    allowed={(r["key"],v["file"]) for r in records for v in r["views"] if v["kind"]=="off"}
    if len(wanted)!=94 or not wanted.keys()<=allowed or sum(map(len,wanted.values()))!=234:
        raise ValueError("audited off labels do not correspond to training only")
    return wanted


def train(args):
    lock=read(args.out/"a-lock.json")
    assert sha(args.out/"a-rows.json")==lock["rows_sha256"] and lock["query_capacity"]==QUERY_COUNT
    assert lock["identity"]["threshold"]==THRESHOLD
    if list(args.out.glob("step-*.pt")) or (args.out/"training.json").exists():
        raise FileExistsError("query decoder training already started")
    detector,_,orig,base_sha=load_detector(args.job)
    split=args.data/"data/train"
    rows,digest=verified_manifest(split)
    ordered=schedule(rows)
    assert digest==lock["identity"]["train_manifest"] and base_sha==lock["identity"]["weights"]
    assert len(ordered)==BATCH*UPDATES and max(r["request"]["line_count"] for r in rows)==QUERY_COUNT
    off=audited_off(args,rows)
    loader=DataLoader(QueryViews(split,rows,ordered,off),batch_size=BATCH,shuffle=False,
                      num_workers=args.workers,pin_memory=True,prefetch_factor=2,
                      generator=torch.Generator().manual_seed(SEED))
    torch.manual_seed(SEED)
    model=DenseTrackQuery().cuda()
    optim,scaler=optimizer(model)
    training_id=dict(a_lock=sha(args.out/"a-lock.json"),off_audit=OFF_AUDIT,train=digest,base=base_sha,
                     seed=SEED,batch=BATCH,updates=UPDATES,threshold=THRESHOLD,capacity=QUERY_COUNT)
    trace=[]
    totals=np.zeros(len(COUNTERS),dtype=np.int64)
    samples=[]
    stream=bytes(32).hex()
    start=monotonic()
    waiting=0.
    updated=0
    iterator=iter(loader)
    torch.cuda.reset_peak_memory_stats()
    for step in range(1,UPDATES+1):
        then=monotonic()
        batch=gpu_batch(next(iterator))
        waiting+=monotonic()-then
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
            frozen=detector(batch["mixture"])
        hz,p=(x.transpose(1,2) for x in dense_hann_candidates(frozen))
        packed=pack_candidates(hz,p)
        if step==1:
            probe=batch["mixture"].clone()
            original=(hz.clone(),p.clone())
        for _ in range(8):
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                logits,states=model(*packed)
            loss,counts=objective(logits,states,packed,batch)
            count=counts.cpu().numpy()
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite query loss at step {step}")
            if not count[:2].any():
                break
            scale=scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            if scaler.get_scale()>=scale:
                updated+=1
                break
        else:
            raise RuntimeError("repeated non-finite AMP gradients")
        totals+=count
        trace.append(float(loss.detach()))
        stream=extend_stream(stream,rows,ordered[(step-1)*BATCH:step*BATCH])
        if step==1 or step%100==0:
            util=gpu_utilization()
            if util is not None:
                samples.append(util)
            print(step,"loss",trace[-1],"last100",float(np.mean(trace[-100:])),
                  dict(zip(COUNTERS,map(int,totals))),"elapsed",round(monotonic()-start,1),flush=True)
        if step in (1200,UPDATES):
            checkpoint(args.out,dict(update=step,identity=training_id,stream=stream,weights=model.state_dict(),
                                     optimizer=optim.state_dict(),scaler=scaler.state_dict(),counters=totals.tolist()))
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
        probe_output=detector(probe)
    if not all(torch.equal(old,new.transpose(1,2))
               for old,new in zip(original,dense_hann_candidates(probe_output))):
        raise ValueError("base detector changed during training")
    if stream!=orig["stream"] or stream!=lock["identity"]["data_stream"] or not updated:
        raise ValueError("training stream or updates differ from the prescribed run")
    elapsed=monotonic()-start
    publish_json(args.out/"training.json",dict(identity=training_id,stream=stream,updates=updated,batches=UPDATES,
                 counts=dict(zip(COUNTERS,map(int,totals))),probe_bitwise_equal=True,elapsed_s=elapsed,
                 mean_loss=float(np.mean(trace)),last_100_loss=float(np.mean(trace[-100:])),data_wait_s=waiting,
                 views_per_s=len(ordered)/elapsed,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                 trainable_parameters=sum(p.numel() for p in model.parameters()),gpu_samples=samples))


def readout_b(args,records,cache,model,detector):
    split=args.data/"data/validation"
    for start in range(0,len(records),BATCH):
        chunk=records[start:start+BATCH]
        mixture=np.stack([frame.load_arrays(split/r["views"][0]["file"],("mixture",))[0] for r in chunk])
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
            output=detector(torch.from_numpy(mixture).cuda())
            h,p=dense_hann_candidates(output)
            packed=pack_candidates(h.transpose(1,2),p.transpose(1,2))
            logits,states=model(*packed)
        expected_h,expected_p=cache[start:start+len(chunk)].transpose(1,0,2,3)
        if not (np.array_equal(h.cpu().numpy(),expected_h) and np.array_equal(p.cpu().numpy(),expected_p)):
            raise ValueError(f"frozen candidates drifted in batch {start}")
        cell,valid,logit,state=[x.cpu().numpy() for x in (packed[0],packed[3],logits,states)]
        assert np.isfinite(logit).all() and np.isfinite(state).all()
        for j,r in enumerate(chunk):
            sample=baseline.label(split,r)
            hz,prob=cache[start+j]
            tracks,keep=decode(cell[j],valid[j],logit[j],state[j],hz)
            gate=prob>THRESHOLD
            assert not (keep & ~gate).any() and np.isfinite(tracks).sum()==keep.sum()
            yield dict(key=r["key"],scores=baseline.scene_points(r,sample,hz,prob,keep),
                       protected_frames=baseline.found_sources(r,sample,hz,keep),
                       recovery=baseline.recovery(r,sample,tracks,hz,gate),
                       false_tracks=baseline.false_count(tracks,sample) if not frame.trial_is_unknown(r) else None,
                       unresolved=baseline.unresolved_reports(r,sample,hz,keep))
        if start%512==0:
            print("locked validation rows",start+len(chunk),"/",len(records),flush=True)


def validate(args):
    lock=read(args.out/"a-lock.json")
    if (args.out/"result.json").exists():
        raise FileExistsError("the fixed query comparison already finished")
    a_rows=read(args.out/"a-rows.json")
    assert sha(args.out/"a-rows.json")==lock["rows_sha256"]
    records,cache,_,identity=baseline.inputs(args.data,args.job,args.tracker)
    assert identity==lock["identity"] and [x["key"] for x in a_rows]==[r["key"] for r in records]
    d,_,_,base_sha=load_detector(args.job)
    assert base_sha==identity["weights"]
    receipt=read(args.out/"training.json")
    path=args.out/"step-2400.pt"
    digest=sha(path)
    assert digest==path.with_suffix(".pt.sha256").read_text().strip()
    state=torch.load(path,map_location="cpu")
    assert state["update"]==UPDATES and state["identity"]==receipt["identity"]
    assert receipt["identity"]["a_lock"]==sha(args.out/"a-lock.json") and receipt["probe_bitwise_equal"]
    assert state["stream"]==receipt["stream"]==identity["data_stream"]
    q=DenseTrackQuery().cuda().eval()
    q.load_state_dict(state["weights"])
    start=monotonic()
    b_rows=list(readout_b(args,records,cache,q,d))
    b=baseline.summary(records,b_rows)
    a=lock["baseline"]
    b_by_key={r["key"]:r for r in b_rows}
    assert list(b_by_key)==[r["key"] for r in records]
    lost={g:[p for p in expected if p[1] not in b_by_key[p[0]]["protected_frames"]]
          for g,expected in lock["protected"].items()}
    events=[]
    for ar,br in zip(a_rows,b_rows):
        ra,rb=ar["recovery"],br["recovery"]
        assert (ra is None)==(rb is None)
        if ra is not None:
            assert all(ra[k]==rb[k] for k in ("before","after","candidate_at_anchors","shared_four_anchor_subset"))
            events.append(dict(key=ar["key"],a=ra,b=rb))
    assert [r["key"] for r in events]==lock["event_keys"]
    assert [r["key"] for r in events if r["a"]["shared_four_anchor_subset"]]==lock["subset_keys"]
    changes=Counter(row["a"]["outcome"]+" -> "+row["b"]["outcome"] for row in events)
    gates=dict(a_point_budget=a["scores"]["overall"]["fp"]<=28002,b_point_budget=b["scores"]["overall"]["fp"]<=28002,
               near_synthetic=not lost["near_synthetic"],near_real=not lost["near_real"],
               isolated=not lost["isolated"],duplicates=b["scores"]["isolated"]["duplicates"]<881,
               correct_recovery=b["outcomes"].get("correct",0)>a["outcomes"].get("correct",0),
               wrong_neighbor=b["outcomes"].get("wrong_neighbor",0)<=a["outcomes"].get("wrong_neighbor",0),
               false_tracks=b["false_tracks"]<=540)
    publish_json(args.out/"b-rows.json",b_rows)
    publish_json(args.out/"recovery-identity.json",events)
    publish_json(args.out/"result.json",dict(a=a,b=b,identity=identity,head=digest,transitions=changes,
                 lost=lost,gates=gates,passed=all(gates.values()),validation_seconds=monotonic()-start,
                 recovery_sha256=sha(args.out/"recovery-identity.json")))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","validate"))
    for flag in ("data","job","out","tracker","off-audit"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    torch.set_num_threads(1)
    (train if args.stage=="train" else validate)(args)


if __name__=="__main__":
    main()
