"""Fit the direct line-query readout and score its locked validation split."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts import dense_track_query_baseline as baseline
from scripts.audit_single_band_scale_development import sha
from scripts.observed_tracklet_control import TrackletViews
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_train import BATCH, SEED, UPDATES, checkpoint, publish_json, verified_manifest
from scripts.train_dense_hann_quality import load_detector
from src.data.preprocess.native_background import NativeLabels
from src.model.direct_line_query import DirectLineQuery, LOCATABLE, SLOTS, objective, readout

MANIFESTS = ["bd14bbf072fbda4d7d93d82a5f9c894b2a00dea65937b2d94c1f19a586879670",
             "ee57385936eded7b5c0546403676a1434f6129bf40cb80782e20d6066623dc2f"]
A_LOCK = "713b665d16fef1a9b8175caea3c4f26d87211c2eaf109d308a776d2716b67299"
OFF_AUDIT = "02068cd703adabf752581af6a2e634135d9a7cc971acf4f9654c5b8929b4d628"
MAIN = "3feb4d04452d5ec320046fccfe01d69521a517ce62a35a6a214f6b5240dcdc99"
COUNTS = ("views","instance_slots","matched_sources","state_frames","center_frames",
          "unresolved_frames","off_frames","unanchored_sources")
EXPANDED_COUNTS = COUNTS + ("empty_slots", "ignored_slots", "local_slots", "local_frames",
                            "local_views", "instance_views", "state_views", "center_views",
                            "state_sources", "center_sources")
SOURCE_REPORT_COUNTS = EXPANDED_COUNTS + tuple(
    f"{reason}_{unit}" for reason in ("report_positive","report_off","report_duplicate","report_wrong","report_background")
    for unit in ("slots","frames","views"))
PREFIX = "f2092a95ac60ef43b812952f08bde52c8b6d7279b600d5b545c0af797ba7317b"
FULL_ORDER = "83b36b12524165a68cc8270288ca88668dfc8a76fa0bc607030af7bbe2feb4c9"
EXPANDED_UPDATES = 10176
frame = baseline.frame


class DirectViews(TrackletViews):
    def __init__(self, directories, off_audit, num_queries=SLOTS, epochs=2, source_report=False, *, native_labels=None):
        super().__init__(directories, epochs=epochs)
        self.num_queries = num_queries
        self.source_report = source_report
        assert self.manifests == MANIFESTS
        self.params = {(directory,view["file"]): (row["key"],row["request"]["p"])
                       for directory in directories for row in read(directory/"manifest.json")
                       for view in row["views"]}
        assert sha(off_audit)==OFF_AUDIT
        self.native_labels = None
        if native_labels is not None:
            self.native_labels = NativeLabels(native_labels, "train", self.manifests[0])
            if self.native_labels.audit_sha256 != OFF_AUDIT:
                raise ValueError("native training labels require the same original weak-off audit")
        pairs = [r for r in read(off_audit)["train_pairs"] if r["supervisable_frames"]]
        self.off = {(r["key"],r["views"][1]):r["supervisable_frames"] for r in pairs}
        self.ref = {(r["key"],r["views"][0]):r["supervisable_frames"] for r in pairs}
        self.common = {(r["key"],v):r["anchors_before"] for r in pairs for v in r["views"]}
        assert len(self.off)==94 and sum(map(len,self.off.values()))==234
        assert (set(self.off) | set(self.ref)) <= {(k,file) for (_,file),(k,_) in self.params.items()}

    def __getitem__(self,index):
        return self.fetch(*self.views[index])

    def fetch(self, directory, view):
        item = self.load_view(directory, view)
        key,p=self.params[directory,view["file"]]
        n=len(item["physical_id"])
        if n>self.num_queries or len(set(item["physical_id"]))!=n:
            raise ValueError(f"{key}: {n} sources with invalid identities or capacity {self.num_queries}")
        with np.load(directory/view["file"],allow_pickle=False) as f:
            centers=f["centers_s"]
            item["before"]=centers < p["onset_s"]-p["fall_s"]
            item["after"]=centers >= p["onset_s"]+p["duration_s"]+p["rise_s"]
            item["native_background_unknown"]=f["native_background_unknown"]
            item["mixture_peak_hz"]=f["mixture_peak_hz"] if n else np.empty((0,256),dtype=np.float32)
            if self.source_report:
                item["shape_valid"] = f["shape_valid"] if n else np.empty((0,256),dtype=bool)
        audited=np.zeros_like(item["activity"])
        indices=self.off.get((key,view["file"]),[])
        if indices:
            assert view["kind"]=="off" and not item["activity"][0,indices].any()
            audited[0,indices]=True
        item["audited_off"]=audited
        item["order_key"]=[key,view["kind"],view["sha256"]]
        if self.num_queries != SLOTS:
            ref = self.ref.get((key,view["file"]),[])
            audited_ref = np.zeros_like(item["activity"])
            if ref:
                assert view["kind"] == "reference" and item["activity"][0,ref].all()
                assert item["position_valid"][0,ref].all()
                audited_ref[0,ref] = True
            item["audited_ref"] = audited_ref
        if self.source_report:
            common = np.zeros_like(item["activity"])
            if anchors := self.common.get((key,view["file"])):
                assert item["physical_id"][:2].tolist()==[0,1] and len(anchors)==2
                common[0,anchors] = True
            item["common_anchors"] = common
        if self.native_labels is not None:
            self.native_labels.apply(key, view, item)
        return item


def gpu_batch(items, *, include_mixture=True, device="cuda"):
    counts = [len(s["physical_id"]) for s in items]
    slots = max(1,max(counts))
    result = {"present": torch.as_tensor(np.arange(slots)<np.asarray(counts)[:,None],device=device)}
    scene_fields = ("before", "native_background_unknown")
    if include_mixture:
        scene_fields += ("mixture",)
    for name in scene_fields:
        result[name] = torch.from_numpy(np.stack([s[name] for s in items])).to(device)
    fields = ("activity","position_valid","attribution_valid","f_hz","audited_off","mixture_peak_hz")
    if "audited_ref" in items[0]:
        fields += ("audited_ref","position_interval_hz")
    if "common_anchors" in items[0]:
        result["after"] = torch.from_numpy(np.stack([s["after"] for s in items])).to(device)
        fields += ("common_anchors","shape_valid")
    if "owner_sources" in items[0]:
        fields += ("owner_sources",)
    if "native_overlap" in items[0]:
        fields += ("native_overlap",)
    for name in fields:
        arrays = [np.pad(s[name],((0,slots-n),)+((0,0),)*(s[name].ndim-1))
                  for s,n in zip(items,counts)]
        result[name] = torch.from_numpy(np.stack(arrays)).to(device)
    return result


def view_stream(ds,count):
    result=hashlib.sha256()
    for directory,view in ds.views[:count]:
        key=ds.params[directory,view["file"]][0]
        result.update((json.dumps([key,view["kind"],view["sha256"]],separators=(",",":"))+"\n").encode())
    return result.hexdigest()


def freeze(args):
    assert sha(args.lock)==A_LOCK and sha(args.main_table)==MAIN
    lock=read(args.lock)
    table=read(args.main_table)["groups"]["validation"]
    records,_,_,identity=baseline.inputs(args.data,args.job,args.tracker)
    assert identity==lock["identity"] and table["manifest"]==identity["manifest"]
    assert len(lock["event_keys"])==601 and len(lock["subset_keys"])==578
    for k,n in (("near_synthetic",83),("near_real",134),("isolated",8090)):
        assert len(lock["protected"][k])==table["groups"][k]["dense_h"]["hit"]==n
    assert {r["key"] for r in records} >= {key for k in lock["protected"] for key,_,_ in lock["protected"][k]}
    assert sha(args.a_rows)==lock["rows_sha256"] and len(read(args.a_rows))==4640
    ds = dataset(args)
    old,ext=(verified_manifest(folder)[0] for folder in (args.data/"data/train",args.wide))
    assert len(old)==9600 and len(ext)==576 and max(r["request"]["line_count"] for r in ext)==SLOTS
    validation_mothers={r["key"] for r in records}
    assert validation_mothers.isdisjoint(r["key"] for r in old+ext)
    held={r["recording"]["path"] for r in records if r["recording"]}
    assert held.isdisjoint(r["recording"]["path"] for r in old if r["recording"])
    assert all(not r["request"]["p"]["recording"] for r in ext)
    first = view_stream(ds,BATCH*UPDATES)
    assert first==PREFIX
    payload = dict(a_lock=A_LOCK,baseline=identity,main=MAIN,manifests=MANIFESTS,
                   stream=view_stream(ds,BATCH*args.updates),view_count=BATCH*args.updates,
                   seed=SEED,batch=BATCH,slots=args.num_queries)
    if args.expanded:
        assert len(ds)==payload["view_count"]==81408 and payload["stream"]==FULL_ORDER
        distinct = len({(directory,view["file"]) for directory,view in ds.views})
        assert distinct==17932
        from scripts.direct_line_query_replay import lock_replays
        payload.update(epochs=args.epochs,prefix=first,unique_views=distinct,
                       replays=lock_replays(args,old,ext))
    if args.source_report:
        from scripts.direct_line_query_switch import PRIOR_HEAD, SWITCH_MANIFEST
        payload.update(source_report=True,prior_head=PRIOR_HEAD,switch_manifest=SWITCH_MANIFEST)
    publish_json(args.out/"frozen.json",payload)


def dataset(args):
    return DirectViews([args.data/"data/train",args.wide],args.off_audit,args.num_queries,args.epochs,args.source_report)


def dry_run(args,detector,model):
    ds = dataset(args)
    pools=[0,1,SLOTS]
    selected=[]
    saw_valley=False
    for i in range(len(ds)):
        directory,view=ds.views[i]
        case=ds[i] if view.get("source_count") in pools or i<80 else None
        if case is None:
            continue
        n=len(case["physical_id"])
        if n in pools and not bool(case["native_background_unknown"]):
            selected.append(case)
            pools.remove(n)
        if len(selected)<8 and bool(case["native_background_unknown"]) and not any(bool(x["native_background_unknown"]) for x in selected):
            selected.append(case)
        if not saw_valley and n>=2 and not bool(case["native_background_unknown"]):
            valid=case["attribution_valid"][0]
            middle=~(case["before"] | case["after"])
            if ((valid & case["before"]).sum()>=2 and (valid & case["after"]).sum()>=2
                    and (middle & case["activity"][0] & ~case["position_valid"][0]).any()):
                selected.append(case)
                saw_valley=True
        if not pools and saw_valley and any(bool(x["native_background_unknown"]) for x in selected):
            break
    assert not pools and saw_valley
    assert any(bool(x["native_background_unknown"]) for x in selected)
    if args.expanded:
        for directory,view in ds.views:
            key,_ = ds.params[directory,view["file"]]
            if (key,view["file"]) in ds.off:
                selected.append(ds.fetch(directory,view))
                break
        assert selected[-1]["audited_off"].any()
        for directory,view in ds.views:
            if view["kind"]=="shape":
                case=ds.fetch(directory,view)
                if len(case["physical_id"])==1:
                    selected.append(case)
                    break
        assert selected[-1]["order_key"][1]=="shape"
        if not any(len(x["physical_id"])==2 for x in selected):
            for item in ds.views[:100]:
                case=ds.fetch(*item)
                if len(case["physical_id"])==2:
                    selected.append(case)
                    break
        assert any(len(x["physical_id"])==2 for x in selected)
    batch=gpu_batch(selected)
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
        prediction=detector(batch["mixture"],return_features=True)
    with torch.autocast("cuda",dtype=torch.float16):
        out=model(prediction["decoder_features"])
    loss,_,counts=objective(out,batch,args.expanded)
    assert loss.isfinite()
    hz,prob,state=readout(out)
    assert hz.shape==prob.shape==state.shape==(len(selected),args.num_queries,256)
    assert torch.isfinite(hz).all()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    print("dry run",batch["present"].sum(1).tolist(),"counts",counts.tolist(),
          "shapes",{k:list(v.shape) for k,v in out.items()},"loss",float(loss.detach()),
          "trainable",sum(p.numel() for p in model.parameters()),
          "peak_bytes",torch.cuda.max_memory_reserved(),flush=True)


def train(args,detector,model):
    assert not list(args.out.glob("step-*.pt")) and not (args.out/"training.json").exists()
    locked=read(args.out/"frozen.json")
    ds = dataset(args)
    assert view_stream(ds,BATCH*args.updates)==locked["stream"]
    loader=DataLoader(ds,batch_size=BATCH,collate_fn=list,num_workers=args.workers,
                      prefetch_factor=2,pin_memory=False,generator=torch.Generator().manual_seed(SEED))
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    scaler=torch.cuda.amp.GradScaler(init_scale=256.)
    names = SOURCE_REPORT_COUNTS if args.source_report else EXPANDED_COUNTS if args.expanded else COUNTS
    stats=np.zeros((2,len(names)),dtype=np.int64)
    epoch_stats=np.zeros_like(stats)
    epochs=[]
    losses=[]
    stream=hashlib.sha256()
    started=monotonic()
    data_wait=0.
    iterator=iter(loader)
    torch.cuda.reset_peak_memory_stats()
    identity=dict(lock=sha(args.out/"frozen.json"),off_audit=OFF_AUDIT,base=locked["baseline"]["weights"])
    if args.expanded:
        identity.update(num_queries=args.num_queries,epochs=args.epochs)
        from scripts.direct_line_query_replay import capture_replays
    if args.source_report:
        identity["source_report"] = True
        ref = read(args.out/"switch-a.json")
        assert ref["head"]==locked["prior_head"] and ref["switch_manifest"]==locked["switch_manifest"]
        assert sha(args.out/"switch-a.npz")==ref["raw"]
        identity["switch_reference_sha256"] = sha(args.out/"switch-a.json")
    steps_per_epoch = len(ds)//args.epochs//BATCH
    for step in range(1,args.updates+1):
        t0=monotonic()
        items=next(iterator)
        batch=gpu_batch(items)
        data_wait+=monotonic()-t0
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
            features=detector(batch["mixture"],return_features=True)["decoder_features"]
        if step==1:
            probe=batch["mixture"].clone()
            initial=features.clone()
        for _ in range(8):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                output=model(features)
            loss,parts,counts=objective(output,batch,args.expanded)
            if not torch.isfinite(loss):
                raise ValueError(f"nonfinite query loss at {step}")
            scale=scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale()>=scale:
                break
        else:
            raise RuntimeError("repeated AMP overflow")
        losses.append([float(v.detach()) for v in parts])
        contribution = counts.cpu().numpy()
        stats += contribution
        epoch_stats += contribution
        for item in items:
            stream.update((json.dumps(item["order_key"],separators=(",",":"))+"\n").encode())
        if step==1 or step%100==0:
            print(step,"loss",losses[-1],"mean100",np.mean(losses[-100:],axis=0).tolist(),
                 "counts",stats.tolist(),"seconds",round(monotonic()-started,1),flush=True)
        if args.expanded and step % steps_per_epoch == 0:
            epochs.append(dict(epoch=len(epochs)+1, update=step, prefix=stream.hexdigest(),
                 counts={g:dict(zip(names,map(int,data))) for g,data in zip(("synthetic","real"),epoch_stats)}))
            publish_json(args.out/f"epoch-{len(epochs)}.json",epochs[-1])
            epoch_stats.fill(0)
        checkpoints = (step % steps_per_epoch == 0 or step==UPDATES) if args.expanded else step in (1200,UPDATES)
        if checkpoints:
            checkpoint(args.out,dict(update=step,weights=model.state_dict(),identity=identity,
                optimizer=opt.state_dict(),scaler=scaler.state_dict(),stream=stream.hexdigest()))
        if args.expanded and step in (UPDATES,args.updates):
            assert stream.hexdigest() == (PREFIX if step==UPDATES else FULL_ORDER)
            if not args.source_report:
                capture_replays(args,detector,model,ds,locked,step,gpu_batch)
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
        if not torch.equal(initial,detector(probe,return_features=True)["decoder_features"]):
            raise ValueError("frozen detector changed during training")
    elapsed=monotonic()-started
    assert stream.hexdigest()==locked["stream"]
    payload = dict(identity=identity,manifests=ds.manifests,
         stream=stream.hexdigest(),updates=args.updates,views=BATCH*args.updates,
         counts={g:dict(zip(names,map(int,data))) for g,data in zip(("synthetic","real"),stats)},
         mean_losses=np.mean(losses,axis=0).tolist(),last100_losses=np.mean(losses[-100:],axis=0).tolist(),
         elapsed_s=elapsed,views_per_s=BATCH*args.updates/elapsed,data_wait_s=data_wait,
         peak_reserved_bytes=torch.cuda.max_memory_reserved(),
         trainable_parameters=sum(p.numel() for p in model.parameters()),frozen_features_bitwise_equal=True)
    if args.expanded:
        payload["epochs"]=epochs
    publish_json(args.out/"training.json",payload)


def readout_arrays(output, expanded):
    hz,prob,winner = readout(output)
    result = dict(hz=hz,prob=prob,state=winner.to(torch.uint8))
    if expanded:
        result.update(instance=output["instance"].sigmoid(),state_probability=output["state"].softmax(-1))
    return {k:v.cpu().numpy() for k,v in result.items()}


@torch.inference_mode()
def export(args,detector,model):
    stored=read(args.out/"training.json")
    path=args.out/f"step-{args.updates}.pt"
    digest=sha(path)
    assert digest==path.with_suffix(".pt.sha256").read_text().strip()
    head=torch.load(path,map_location="cpu")
    assert head["update"]==args.updates and head["identity"]==stored["identity"] and head["stream"]==stored["stream"]
    model.load_state_dict(head["weights"])
    model.eval()
    split=args.data/"data/validation"
    records=read(split/"manifest.json")
    assert sha(split/"manifest.json")==read(args.lock)["identity"]["manifest"]
    arrays = {}
    for start in range(0,len(records),BATCH):
        rows=records[start:start+BATCH]
        files=[split/r["views"][0]["file"] for r in rows]
        if not all(sha(p)==r["views"][0]["sha256"] for p,r in zip(files,rows)):
            raise ValueError("changed validation input")
        batch=np.stack([frame.load_arrays(p,("mixture",))[0] for p in files])
        with torch.autocast("cuda",dtype=torch.float16):
            out=model(detector(torch.from_numpy(batch).cuda(),return_features=True)["decoder_features"])
        batch_out = readout_arrays(out,args.expanded)
        assert all(np.isfinite(v).all() for v in batch_out.values())
        if not arrays:
            arrays = {k:np.empty((len(records),*v.shape[1:]),v.dtype) for k,v in batch_out.items()}
        end=start+len(rows)
        for k,v in batch_out.items():
            arrays[k][start:end] = v
        if start%512==0:
            print("direct validation export",end,"/",len(records),flush=True)
    dest=args.out/"readout.npz"
    with dest.open("xb") as file:
        np.savez(file,**arrays)
    publish_json(args.out/"readout.json",dict(sha256=sha(dest),head=digest,
                 manifest=sha(split/"manifest.json"),keys=[r["key"] for r in records]))


def score(args):
    assert not (args.out/"result.json").exists()
    lock=read(args.lock)
    a_rows=read(args.a_rows)
    assert sha(args.a_rows)==lock["rows_sha256"]
    records,cache,_,identity=baseline.inputs(args.data,args.job,args.tracker)
    assert identity==lock["identity"] and sha(args.lock)==A_LOCK
    split=args.data/"data/validation"
    receipt=read(args.out/"readout.json")
    file=args.out/"readout.npz"
    assert sha(file)==receipt["sha256"] and receipt["manifest"]==identity["manifest"]
    assert receipt["keys"]==[r["key"] for r in records]
    with np.load(file,allow_pickle=False) as z:
        hz,prob,win=(z[k] for k in ("hz","prob","state"))
    p=prob if args.source_report else np.where(win==LOCATABLE,prob,0.)
    assert p.shape==(len(records),args.num_queries,256)
    samples=[baseline.label(split,r) for r in records]
    summary,scores=frame.evaluate(records,samples,list(zip(hz,p)),cap=28002,floor=0.)
    threshold=summary["threshold"]
    keep=p>threshold
    tracked=np.where(keep,hz,np.nan)
    rows=[]
    for i,(r,s,g) in enumerate(zip(records,samples,scores)):
        base_hz,base_p=cache[i]
        rows.append(dict(key=r["key"],scores=g,protected_frames=baseline.found_sources(r,s,hz[i],keep[i]),
                         recovery=baseline.recovery(r,s,tracked[i],base_hz,base_p>baseline.THRESHOLD),
                         false_tracks=baseline.false_count(tracked[i],s) if not frame.trial_is_unknown(r) else None,
                         unresolved=baseline.unresolved_reports(r,s,hz[i],keep[i])))
    b=baseline.summary(records,rows)
    assert b["scores"]=={k:summary[k] for k in frame.COHORTS}
    assert b["scores"]["overall"]["points"]==235004 and b["events"]==601 and b["subset_events"]==578
    a_both={g:set(tuple(x) for x in lock["protected"][g]) for g in lock["protected"]}
    b_both={g:set() for g in a_both}
    for record,r in zip(records,rows):
        group=record["request"]["group"]
        name=("near_"+record["background"] if group=="natural" else
              "isolated" if record["request"]["line_count"]==1 and not frame.trial_is_unknown(record) else None)
        if name:
            b_both[name].update((r["key"],t,0) for t in r["protected_frames"])
    lost={k:sorted(v-b_both[k]) for k,v in a_both.items()}
    new={k:sorted(v-a_both[k]) for k,v in b_both.items()}
    events=[]
    for ar,br in zip(a_rows,rows):
        assert ar["key"]==br["key"]
        a,r=ar["recovery"],br["recovery"]
        assert (a is None)==(r is None)
        if a is not None:
            assert all(a[k]==r[k] for k in ("before","after","candidate_at_anchors","shared_four_anchor_subset"))
            events.append(dict(key=ar["key"],a=a,b=r))
    assert [e["key"] for e in events]==lock["event_keys"]
    assert [e["key"] for e in events if e["a"]["shared_four_anchor_subset"]]==lock["subset_keys"]
    transitions=Counter(e["a"]["outcome"]+" -> "+e["b"]["outcome"] for e in events)
    flags=dict(budget=b["scores"]["overall"]["fp"]<=28002, protected=not any(lost.values()),
               duplicates=b["scores"]["isolated"]["duplicates"]<881, new_weak=bool(new["near_real"] or new["near_synthetic"]))
    if args.expanded and not args.source_report:
        from scripts.direct_line_query_replay import score_replays, validation_activation
        validation_activation(args,records,samples,hz,prob,win,keep,rows,threshold)
        score_replays(args,threshold)
    publish_json(args.out/"direct-rows.json",rows)
    publish_json(args.out/"recovery-identity.json",events)
    publish_json(args.out/"result.json",dict(a=lock["baseline"],b=b,threshold=threshold,
        breakpoints=summary["breakpoint_count"],budget=28002,head=receipt["head"],lost=lost,new=new,
        gates=flags,detector_pass=all(flags.values()),transitions=transitions,
        false_tracks_within_budget=b["false_tracks"]<=540,readout_sha256=receipt["sha256"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","dry-run","train","export","score"))
    for name in ("data","job","wide","out","tracker","lock","a-rows","main-table","off-audit"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--num-queries",type=int,choices=(SLOTS,32),default=SLOTS)
    parser.add_argument("--source-report",action="store_true")
    parser.add_argument("--probe",type=Path)
    args=parser.parse_args()
    args.expanded = args.num_queries != SLOTS
    args.epochs = 8 if args.expanded else 2
    args.updates = EXPANDED_UPDATES if args.expanded else UPDATES
    if args.expanded and args.probe is None:
        parser.error("--probe is required for the 32-query protocol")
    if args.source_report and not args.expanded:
        parser.error("source report requires the expanded 32-query protocol")
    torch.set_num_threads(1)
    if args.mode=="freeze":
        freeze(args)
    elif args.mode=="score":
        score(args)
    else:
        detector,_,_,digest=load_detector(args.job)
        assert digest==read(args.out/"frozen.json")["baseline"]["weights"]
        torch.manual_seed(SEED)
        model=DirectLineQuery(detector.backbone.decoder.out_channels,args.num_queries,args.source_report).cuda()
        {"dry-run":dry_run,"train":train,"export":export}[args.mode](args,detector,model)


if __name__=="__main__":
    main()
