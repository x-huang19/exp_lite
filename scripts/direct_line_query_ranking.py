"""One frozen feature stream for the point and switch-ranking report heads."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from scripts import direct_line_query_control as control
from scripts import direct_line_query_switch as switch
from scripts.audit_single_band_scale_development import sha
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_evaluate import paired_interval
from scripts.single_band_scale_train import BATCH, checkpoint, publish_json
from scripts.train_dense_hann_quality import load_detector
from src.model.direct_line_query import DirectLineQuery, matched_sources, readout, report_bce_by_view, report_labels

B_HEAD = "99e42d21273d1b3782dcad71126b56e8ce9424c97bdfc6bf250695591ea7b363"
B_CUT = 0.986151397228241
ARMS = ("point","ranking")
PAIR_SKIP = ("active_missing","strong_missing","off_empty","supported")


def datasets(args):
    return control.DirectViews([args.data/"data/train",args.wide],args.off_audit,32,8,True)


def schedule(ds):
    unique,order = {}, []
    for directory,view in ds.views:
        key = ds.params[directory,view["file"]][0]
        k = key,view["file"]
        if k not in unique:
            unique[k] = len(unique),directory,view
        order.append(unique[k][0])
    off_by_key = {key:unique[key,file][0] for key,file in ds.off}
    ref_by_id = {unique[key,file][0]:off_by_key[key] for key,file in ds.ref}
    pairs = [(i,ref_by_id.get(i,-1)) for i in order]
    views = [dict(key=key,directory=str(d),view=v) for (key,_),(_,d,v) in unique.items()]
    return views,pairs,ref_by_id


def locked_schedule(args, ds):
    lock = read(args.out/"protocol.json")
    views,order,ref = schedule(ds)
    assert lock["unique"]==views and lock["order"]==[list(x) for x in order]
    assert lock["primary_stream"]==control.view_stream(ds,len(ds))==control.FULL_ORDER
    return lock,views,order,ref


def freeze(args):
    ds = datasets(args)
    views,order,ref = schedule(ds)
    hashes = control.view_stream(ds,len(ds)), control.view_stream(ds,19200)
    assert hashes==(control.FULL_ORDER,control.PREFIX)
    assert len(views)==17932 and len(order)==81408 and len(ref)==94
    selected = [views[j] for _,j in order if j>=0]
    assert len(selected)==376 and len({v["key"] for v in selected})==94
    result = read(args.prior/"result.json")
    train = read(args.prior/"training.json")
    assert train["stream"]==hashes[0] and train["manifests"]==control.MANIFESTS
    assert sha(args.prior/"step-10176.pt")==result["head"]==B_HEAD and result["threshold"]==B_CUT
    archived = read(args.prior/"frozen.json")
    assert archived["stream"]==hashes[0] and archived["view_count"]==len(order)
    assert archived["switch_manifest"]==sha(args.switch/"supplement-manifest.json")==switch.SWITCH_MANIFEST
    assert sha(args.data/"data/validation/manifest.json")==archived["baseline"]["manifest"]
    publish_json(args.out/"protocol.json",dict(head=B_HEAD,threshold=B_CUT,shared_base=train["identity"]["base"],
        prior_lock=sha(args.prior/"frozen.json"),report_parameters=97,validation=archived["baseline"]["manifest"],
        primary_stream=hashes[0],primary_prefix=hashes[1],auxiliary=selected,
        unique=views,order=order,switch_manifest=switch.SWITCH_MANIFEST,manifests=control.MANIFESTS))


def load_model(args, lock):
    detector,_,_,base = load_detector(args.job)
    assert base==lock["shared_base"]
    path = args.prior/"step-10176.pt"
    assert sha(path)==B_HEAD
    prior = torch.load(path,map_location="cpu")
    assert prior["stream"]==lock["primary_stream"] and prior["update"]==10176
    net = DirectLineQuery(detector.backbone.decoder.out_channels,32,source_report=True).cuda()
    net.load_state_dict(prior["weights"])
    return detector,net.eval().requires_grad_(False)


def get_view(ds, row):
    return ds.fetch(Path(row["directory"]),row["view"])


def infer(detector, model, mixture):
    with torch.autocast("cuda",dtype=torch.float16):
        out = model(detector(mixture,return_features=True)["decoder_features"],return_report_features=True)
        separate = model.report(out["report_features"]).squeeze(-1).float()
    assert torch.equal(out["report"],separate)
    return out


def mask_geometry(out,batch):
    assignment,_,_,trusted,_,active = matched_sources(out,batch,expanded=True)
    j,k,s = assignment
    pos,reasons = report_labels(out,batch,trusted,active,assignment)
    match = torch.full((len(pos),batch["f_hz"].shape[1],pos.shape[-1]),-1,device=pos.device,dtype=torch.long)
    match[j,s] = torch.where(pos[j,k],k[:,None],-1)
    return pos,torch.stack(reasons).any(0),match,reasons[0]


def pair_masks(on, off, residue, audit):
    """Select a frozen matched weak representative and its candidate off negatives."""
    seen_weak = on[:,0]>=0
    seen_strong = (on[:,1]>=0)&(off[:,1]>=0)
    candidates = residue.clone()
    slots = torch.arange(candidates.shape[1],device=on.device)[None,:,None]
    candidates &= slots!=off[:,1:2]
    reasons = (audit & ~seen_weak, audit & seen_weak & ~seen_strong,
               audit & seen_weak & seen_strong & ~candidates.any(1),
               audit & seen_weak & seen_strong & candidates.any(1))
    return torch.where(reasons[-1],on[:,0],-1),candidates,reasons


def ranking_loss(on_logits, off_logits, weak_slots, off_mask):
    valid = (weak_slots>=0) & off_mask.any(1)
    on = on_logits.gather(1,weak_slots.clamp_min(0)[:,None]).squeeze(1)
    selected = off_logits.detach().masked_fill(~off_mask,-torch.inf).argmax(1)
    off = off_logits.gather(1,selected[:,None]).squeeze(1)
    errors = F.softplus(off-on)*valid
    per_mother = errors.sum(1)/valid.sum(1).clamp_min(1)
    return per_mother.sum()/valid.any(1).sum().clamp_min(1)


@torch.inference_mode()
def gain_diagnostic(args, ds, views, refs, detector, model):
    medians = defaultdict(list)
    rows = []
    for first,last in refs.items():
        a,b = (get_view(ds,views[i]) for i in (first,last))
        group = "real" if a["native_background_unknown"] else "synthetic"
        medians[group].append(float(np.median(a["mixture"])))
        if group=="real":
            rows.append((a,b))
    scale = {g:float(np.median(v)) for g,v in medians.items()}
    gain = scale["synthetic"]/scale["real"]
    assert len(rows)==23 and len(medians["synthetic"])==71 and 0<gain<1e6
    results = []
    for start in range(0,len(rows),BATCH//2):
        pairs = rows[start:start+BATCH//2]
        items = [x for pair in pairs for x in pair]
        batch = control.gpu_batch(items)
        output = []
        for value in (1.,gain):
            out = infer(detector,model,batch["mixture"]*value)
            hz,p,_ = (x.cpu().numpy() for x in readout(out))
            k = p>B_CUT
            stage = []
            for i,(a,b) in enumerate(pairs):
                t = np.flatnonzero(a["audited_ref"][0]).tolist()
                assert t==np.flatnonzero(b["audited_off"][0]).tolist()
                f = a["f_hz"]
                scores = switch_details(hz[2*i:2*i+2],p[2*i:2*i+2],f,t)
                grade = switch.grade_pair(np.where(k[2*i],hz[2*i],np.nan),
                                         np.where(k[2*i+1],hz[2*i+1],np.nan),f,t)
                stage.append(dict(scores=scores,confusions=grade))
            output.append(stage)
        for i,(a,b) in enumerate(pairs):
            results.append(dict(key=a["order_key"][0],original=output[0][i],scaled=output[1][i]))
    assert sum(len(x["original"]["scores"]) for x in results)==63
    publish_json(args.out/"gain.json",dict(medians=scale,gain=gain,threshold=B_CUT,rows=results))


@torch.inference_mode()
def cache_features(args, ds, views, refs, detector, model):
    root = args.out/"features"
    root.mkdir()
    features = masks = None
    pair_entries = {}
    paired_indices = set(refs)|set(refs.values())
    for start in range(0,len(views),BATCH):
        rows = views[start:start+BATCH]
        items = [get_view(ds,row) for row in rows]
        batch = control.gpu_batch(items)
        out = infer(detector,model,batch["mixture"])
        latents = out["report_features"].cpu().numpy()
        pos,neg,match,off = mask_geometry(out,batch)
        if features is None:
            features = np.lib.format.open_memmap(root/"feature.npy",mode="w+",dtype=latents.dtype,
                                                shape=(len(views),32,256,96))
            masks = np.lib.format.open_memmap(root/"masks.npy",mode="w+",dtype=np.uint8,
                                             shape=(len(views),2,32,32))
        features[start:start+len(items)] = latents
        packed = np.packbits(torch.stack((pos,neg),1).cpu().numpy(),axis=-1)
        masks[start:start+len(items)] = packed
        for j,row in enumerate(rows):
            i = start+j
            if i in paired_indices:
                assert items[j]["physical_id"][:2].tolist()==[0,1]
                pair_entries[i] = (match[j,:2],off[j],batch["audited_ref"][j,0],bool(items[j]["native_background_unknown"]))
        if start%2048==0:
            print("frozen unique inputs",start+len(items),"/",len(views),flush=True)
    features.flush()
    masks.flush()
    counts = defaultdict(Counter)
    arrays = {}
    for first,last in refs.items():
        on,_,audit,real = pair_entries[first]
        off,residue,_,_ = pair_entries[last]
        weak,neg,reasons = pair_masks(on[None],off[None],residue[None],audit[None])
        group = counts["real" if real else "synthetic"]
        group.update({key:int(reason.sum()) for key,reason in zip(PAIR_SKIP,reasons)})
        group.update(mothers=1,eligible_mothers=int(reasons[-1].any()))
        arrays[f"weak_{first}"] = weak[0].cpu().numpy().astype(np.int8)
        arrays[f"off_{first}"] = np.packbits(neg[0].cpu().numpy(),axis=-1)
    assert sum(sum(g[k] for k in PAIR_SKIP) for g in counts.values())==234
    publish_json(args.out/"pair-support.json",counts)
    assert sum(g["supported"] for g in counts.values()),"no valid switch pairs in training"
    with (root/"pairs.npz").open("xb") as f:
        np.savez(f,**arrays)
    identity = {name:sha(root/name) for name in ("feature.npy","masks.npy","pairs.npz")}
    publish_json(root/"receipt.json",dict(source=B_HEAD,protocol=sha(args.out/"protocol.json"),files=identity))


def arm_logits(head,features):
    with torch.autocast("cuda",dtype=torch.float16):
        return head(features).squeeze(-1).float()


def heads_from(model):
    heads = {}
    for arm in ARMS:
        head = torch.nn.Linear(96,1).cuda()
        head.load_state_dict(model.report.state_dict())
        heads[arm] = head
    assert all(torch.equal(a,b) for a,b in zip(heads["point"].parameters(),heads["ranking"].parameters()))
    return heads


def fit(args, order, model):
    root = args.out/"features"
    receipt = read(root/"receipt.json")
    assert receipt["source"]==B_HEAD and receipt["protocol"]==sha(args.out/"protocol.json")
    assert all(sha(root/f)==digest for f,digest in receipt["files"].items())
    features = np.load(root/"feature.npy",mmap_mode="r")
    masks = np.load(root/"masks.npy",mmap_mode="r")
    with np.load(root/"pairs.npz",allow_pickle=False) as table:
        pairs = {k:table[k] for k in table.files}
    heads = heads_from(model)
    optim = {arm:torch.optim.AdamW(head.parameters(),lr=1e-4) for arm,head in heads.items()}
    exposure = hashlib.sha256()
    auxiliary = 0
    losses = []
    identity = dict(protocol=receipt["protocol"],base=B_HEAD,optimizer="AdamW 1e-4",features=receipt["files"])
    start = monotonic()
    per_epoch = len(order)//(8*BATCH)
    for offset in range(0,len(order),BATCH):
        planned = order[offset:offset+BATCH]
        primary,extra = zip(*planned)
        mothers = [i for i,v in enumerate(extra) if v>=0]
        indices = list(primary)+[extra[i] for i in mothers]
        latents = torch.from_numpy(features[indices]).cuda()
        pos,neg = torch.from_numpy(np.unpackbits(masks[indices],axis=-1).astype(bool)).cuda().unbind(1)
        if mothers:
            weak = torch.from_numpy(np.stack([pairs[f"weak_{primary[i]}"] for i in mothers])).cuda().long()
            off = torch.from_numpy(np.unpackbits(np.stack([pairs[f"off_{primary[i]}"] for i in mothers]),axis=-1).astype(bool)).cuda()
        batch_loss = []
        for arm,head in heads.items():
            logits = arm_logits(head,latents)
            by_view = sum(report_bce_by_view(logits,pos,neg))
            pooled = by_view[:BATCH].clone()
            ranking = logits.sum()*0.
            if mothers:
                pooled[mothers] = (pooled[mothers]+by_view[BATCH:])/2
                if arm=="ranking":
                    ranking = ranking_loss(logits[mothers],logits[BATCH:],weak,off)
            point = pooled.mean()
            loss = point+ranking
            assert torch.isfinite(loss)
            optim[arm].zero_grad(set_to_none=True)
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in head.parameters())
            optim[arm].step()
            batch_loss.extend(float(x.detach()) for x in (point,ranking))
        exposure.update(np.asarray(planned,dtype="<i4").tobytes())
        auxiliary += len(mothers)
        losses.append(batch_loss)
        step = offset//BATCH+1
        if step==1 or step%200==0:
            print(step,"mean200",np.mean(losses[-200:],axis=0).tolist(),"aux",auxiliary,
                  "seconds",round(monotonic()-start,1),flush=True)
        if step%per_epoch==0:
            for arm in ARMS:
                checkpoint(args.out/arm,dict(update=step,weights=heads[arm].state_dict(),
                    optimizer=optim[arm].state_dict(),identity=identity,stream=exposure.hexdigest()))
    assert step==10176 and auxiliary==376
    expected = hashlib.sha256(np.asarray(order,dtype="<i4").tobytes()).hexdigest()
    assert exposure.hexdigest()==expected
    publish_json(args.out/"training.json",dict(identity=identity,updates=step,main_views=len(order),
        auxiliary_views=auxiliary,actual_order=expected,primary_stream=control.FULL_ORDER,
        per_arm={arm:dict(main_views=len(order),auxiliary_views=auxiliary,actual_order=expected) for arm in ARMS},
        seconds=monotonic()-start,mean_losses=np.mean(losses,axis=0).tolist(),
        last200=np.mean(losses[-200:],axis=0).tolist()))


def switch_details(hz,p,f,times):
    """Score ordering in a common, frequency-defined set of candidate lanes."""
    result = []
    for t in times:
        on = abs(f[:,t,None]-hz[0,:,t])<=.75
        on &= on.sum(0)==1
        strong = abs(f[1,t]-hz[1,:,t])<=.75
        residue = (abs(f[0,t]-hz[1,:,t])<=.75) & ~strong
        masks = (on[0],on[1],strong,residue)
        values = [float(scores[mask].max()) if mask.any() else None
                  for scores,mask in zip((p[0,:,t],p[0,:,t],p[1,:,t],p[1,:,t]),masks)]
        row = dict(zip(("on_weak","on_strong","off_strong","off_weak_residue"),values))
        covered = all(x is not None for x in values[:3])
        ordered = covered and (values[3] is None or min(values[:3])>values[3])
        row.update(frame=t,center_covered=covered,residue_free=covered and values[3] is None,ordered=ordered)
        result.append(row)
    return result


def predict_set(files, detector, model, heads, frozen_hz, frozen_p, frozen_state=None):
    scores = {arm:np.empty_like(frozen_p) for arm in heads}
    for start in range(0,len(files),BATCH):
        batch = files[start:start+BATCH]
        mixture = np.stack([control.frame.load_arrays(path,("mixture",))[0] for path in batch])
        out = infer(detector,model,torch.from_numpy(mixture).cuda())
        sl = slice(start,start+len(batch))
        hz,p,state = readout(out)
        # Both evaluations use the exact frozen slot rows and sub-bin centers.
        assert np.array_equal(hz.cpu().numpy(),frozen_hz[sl]),f"changed frozen centers at {start}"
        assert np.array_equal(p.cpu().numpy(),frozen_p[sl]),f"changed B scores at {start}"
        if frozen_state is not None:
            assert np.array_equal(state.cpu().numpy(),frozen_state[sl])
        for arm,head in heads.items():
            prob = arm_logits(head,out["report_features"]).sigmoid()
            assert torch.isfinite(prob).all()
            scores[arm][sl] = prob.cpu().numpy()
        if start%512==0:
            print("locked evaluation views",start+len(batch),"/",len(files),flush=True)
    return scores


@torch.inference_mode()
def verify_initial(args,lock,detector,model):
    directory = args.data/"data/validation"
    records = read(directory/"manifest.json")[:BATCH]
    receipt = read(args.prior/"readout.json")
    assert receipt["head"]==B_HEAD and receipt["manifest"]==lock["validation"]
    assert [r["key"] for r in records]==receipt["keys"][:BATCH]
    files = [directory/r["views"][0]["file"] for r in records]
    assert all(sha(f)==r["views"][0]["sha256"] for f,r in zip(files,records))
    with np.load(args.prior/"readout.npz",allow_pickle=False) as z:
        hz,p,state = (z[k][:BATCH].copy() for k in ("hz","prob","state"))
    scores = predict_set(files,detector,model,heads_from(model),hz,p,state)
    assert all(np.array_equal(q,p) and np.array_equal(q>B_CUT,p>B_CUT) for q in scores.values())
    publish_json(args.out/"initial-check.json",dict(head=B_HEAD,keys=receipt["keys"][:BATCH],
        shape=list(hz.shape),centers_bitwise=True,scores_bitwise=True,reports_equal=True))


@torch.inference_mode()
def export(args,lock,detector,model):
    training = read(args.out/"training.json")
    heads = heads_from(model)
    weights = {}
    for arm,head in heads.items():
        path = args.out/arm/"step-10176.pt"
        weights[arm] = sha(path)
        assert weights[arm]==path.with_suffix(".pt.sha256").read_text().strip()
        ckpt = torch.load(path,map_location="cpu")
        assert ckpt["identity"]==training["identity"] and ckpt["stream"]==training["actual_order"]
        head.load_state_dict(ckpt["weights"])
        head.eval()
    split = args.data/"data/validation"
    manifest = split/"manifest.json"
    records = read(manifest)
    prior = read(args.prior/"readout.json")
    assert sha(manifest)==lock["validation"]==prior["manifest"] and prior["head"]==B_HEAD
    keys = [r["key"] for r in records]
    assert keys==prior["keys"] and len(keys)==4640
    path = args.prior/"readout.npz"
    assert sha(path)==prior["sha256"]==read(args.prior/"result.json")["readout_sha256"]
    with np.load(path,allow_pickle=False) as z:
        hz,p,state = (z[k] for k in ("hz","prob","state"))
    files = [split/r["views"][0]["file"] for r in records]
    assert all(sha(f)==r["views"][0]["sha256"] for f,r in zip(files,records))
    for arm,prob in predict_set(files,detector,model,heads,hz,p,state).items():
        path = args.out/arm/"readout.npz"
        with path.open("xb") as f:
            np.savez(f,hz=hz,prob=prob,state=state)
        publish_json(path.with_suffix(".json"),dict(sha256=sha(path),head=weights[arm],manifest=lock["validation"],keys=keys))

    inputs = switch.switch_inputs(args.switch)
    keys = [r["key"] for r,_ in inputs]
    files = [args.switch/v["file"] for row,_ in inputs for v in row["views"]]
    path = args.prior/"switch-b.npz"
    assert sha(path)==read(args.prior/"switch-b.json")["raw"]
    with np.load(path,allow_pickle=False) as cache:
        f,p,ordered = (cache[k] for k in ("hz","prob","keys"))
    assert ordered.tolist()==keys
    results = predict_set(files,detector,model,heads,f,p)
    for arm,prob in results.items():
        path = args.out/arm/"switch.npz"
        with path.open("xb") as dest:
            np.savez(dest,hz=f,prob=prob,keys=ordered)
        publish_json(path.with_suffix(".json"),dict(sha256=sha(path),head=weights[arm],
                     manifest=lock["switch_manifest"],keys=keys))


def switch_score(args,arm,results,inputs):
    root = args.out/arm
    path = root/"switch.npz"
    receipt = read(path.with_suffix(".json"))
    assert sha(path)==receipt["sha256"] and receipt["head"]==results["head"]
    assert receipt["manifest"]==switch.SWITCH_MANIFEST
    keys = [r["key"] for r,_ in inputs]
    assert receipt["keys"]==keys
    with np.load(path,allow_pickle=False) as z:
        hz,p = z["hz"],z["prob"]
        assert z["keys"].tolist()==keys
    rows = []
    counts = defaultdict(Counter)
    for i,(row,f) in enumerate(inputs):
        sl = slice(2*i,2*i+2)
        tracks = np.where(p[sl]>results["threshold"],hz[sl],np.nan)
        t = row["observable_frames"]
        grades = switch.grade_pair(*tracks,f,t)
        ranks = switch_details(hz[sl],p[sl],f,t)
        counts[row["background"]].update(
            mothers=int(bool(t)),pairs=len(t),**{k:sum(g[k] for g in grades) for k in switch.OUTCOMES})
        counts[row["background"]].update(
            **{k:sum(x[k] for x in ranks) for k in ("center_covered","residue_free","ordered")})
        rows.append(dict(key=row["key"],background=row["background"],
                         recording=row["recording"]["path"] if row["recording"] else None,
                         frames=grades,ranks=ranks))
    return dict(rows=rows,counts=counts)


def paired_switch(before,after):
    assert [r["key"] for r in before]==[r["key"] for r in after]
    groups = defaultdict(list)
    for a,b in zip(before,after):
        assert a["background"]==b["background"] and a["recording"]==b["recording"]
        assert [x["frame"] for x in a["frames"]]==[x["frame"] for x in b["frames"]]
        groups[b["background"]].extend((b["recording"] or b["key"],
            int(f["success"])-int(e["success"]),1) for e,f in zip(a["frames"],b["frames"]))
    return {k:dict(paired_interval(g),gains=sum(x[1]==1 for x in g),losses=sum(x[1]==-1 for x in g))
            for k,g in groups.items()}


def evaluate(args):
    lock = read(args.out/"protocol.json")
    split = args.data/"data/validation"
    records = read(split/"manifest.json")
    keys = [r["key"] for r in records]
    inputs = switch.switch_inputs(args.switch)
    b = read(args.prior/"result.json")
    b_rows = read(args.prior/"direct-rows.json")
    bs = read(args.prior/"switch-b.json")
    assert bs["head"]==b["head"]==B_HEAD and [r["key"] for r in b_rows]==keys
    rows,head_scores,switches,paired = {},{},{},{}
    for arm in ARMS:
        arm_root = args.out/arm
        arm_args = SimpleNamespace(**dict(vars(args),out=arm_root,source_report=True,num_queries=32,
                                          expanded=True))
        if not (arm_root/"result.json").exists():
            control.score(arm_args)
        result,hz,keep,scored = switch.checked_query(arm_root,keys,lock["validation"])
        rows[arm] = scored
        head_scores[arm] = (result,hz,keep)
        switches[arm] = switch_score(args,arm,result,inputs)
        paired[arm] = paired_switch(bs["rows"],switches[arm]["rows"])
    paired["ranking_minus_point"] = paired_switch(switches["point"]["rows"],switches["ranking"]["rows"])
    for point,rank in zip(switches["point"]["rows"],switches["ranking"]["rows"]):
        for a,c in zip(point["ranks"],rank["ranks"]):
            assert a["center_covered"]==c["center_covered"] and a["residue_free"]==c["residue_free"]
    doubles = Counter()
    protected = {arm:defaultdict(lambda:dict(lost=[],new=[])) for arm in ARMS}
    for i,record in enumerate(records):
        known = not control.frame.trial_is_unknown(record)
        n = record["request"]["line_count"]
        if known and n==2:
            sample = control.baseline.label(split,record)
            for arm,(_,hz,keep) in head_scores.items():
                total,success = switch.two_hits(sample,hz[i],keep[i])
                doubles[arm] += success
            doubles["denominator"] += total
        group = ("near_"+record["background"] if record["request"]["group"]=="natural" else
                 "isolated" if known and n==1 else None)
        if group:
            left = set(b_rows[i]["protected_frames"])
            for arm in ARMS:
                right = set(rows[arm][i]["protected_frames"])
                for change,values in (("lost",left-right),("new",right-left)):
                    protected[arm][group][change].extend((keys[i],t,0) for t in sorted(values))
    assert doubles["denominator"]==113445
    p,c = [head_scores[arm][0]["b"]["scores"]["overall"] for arm in ARMS]
    before,after = (switches[arm]["counts"] for arm in ARMS)
    switch_win = (after["real"]["success"]>max(before["real"]["success"],bs["groups"]["real"]["success"])
                  and sum(x["success"] for x in after.values())>max(
                      sum(x["success"] for x in before.values()),sum(x["success"] for x in bs["groups"].values())))
    recovered = head_scores["ranking"][0]["b"]["scores"]["near_real"]["hit"]>0
    preserves = all(not protected["ranking"][g]["lost"] for g in ("near_synthetic","isolated"))
    publish_json(args.out/"comparison.json",dict(doubles=doubles,protected=protected,switches=switches,
                 paired=paired,gates=dict(switch_win=switch_win,real_recovered=recovered,protected=preserves,
                    overall_preserved=c["hit"]>=p["hit"],doubles_preserved=doubles["ranking"]>=doubles["point"],
                    duplicates_not_increased=c["duplicates"]<=p["duplicates"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","prepare","fit","export","evaluate"))
    for arg in ("data","wide","switch","prior","out","job","tracker","lock","a-rows","off-audit"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode=="freeze":
        freeze(args)
        return
    if args.mode=="evaluate":
        evaluate(args)
        return
    ds = datasets(args)
    lock,views,order,refs = locked_schedule(args,ds)
    detector,model = load_model(args,lock)
    if args.mode=="prepare":
        if not (args.out/"initial-check.json").exists():
            verify_initial(args,lock,detector,model)
        if not (args.out/"gain.json").exists():
            gain_diagnostic(args,ds,views,refs,detector,model)
        cache_features(args,ds,views,refs,detector,model)
    elif args.mode=="fit":
        for arm in ARMS:
            (args.out/arm).mkdir()
        fit(args,order,model)
    else:
        export(args,lock,detector,model)


if __name__=="__main__":
    main()
