"""Frozen training replays and activation diagnostics for the expanded query head."""

from collections import Counter, defaultdict

import numpy as np
import torch

from scripts import single_band_frame_detection as frame
from scripts.audit_single_band_scale_development import sha
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_train import BATCH, UPDATES, publish_json
from src.model.direct_line_query import LOCATABLE, SLOTS, assign, center_targets, readout, report_mask


def lock_replays(args, old, wide):
    prior = read(args.probe)
    result = {}
    for group in ("synthetic", "real"):
        keys = prior["groups"][group]["mother_keys"]
        indexed = {r["key"]:r for r in old if r["background"]==group and r["request"]["line_count"]==1}
        assert len(keys)==len(set(keys))==16 and set(keys)<=indexed.keys()
        result[group] = [dict(key=key,view=indexed[key]["views"][0]) for key in keys]
    for count in (7,8,9):
        rows = [r for r in wide if r["request"]["line_count"]==count]
        assert len(rows)==48 and all(not r["request"]["p"]["recording"] for r in rows)
        result[str(count)] = [dict(key=r["key"],view=r["views"][0]) for r in rows]
    assert all(r["view"]["kind"]=="reference" for group in result.values() for r in group)
    return dict(probe_sha256=sha(args.probe),groups=result)


def replay_path(args, group):
    return args.data/"data/train" if group in ("synthetic","real") else args.wide


@torch.inference_mode()
def capture_replays(args, detector, model, ds, frozen, step, gpu_batch):
    was_training = model.training
    model.eval()
    path = args.out/f"replay-{step}.npz"
    data = {}
    for group,rows in frozen["replays"]["groups"].items():
        if step==UPDATES and group not in ("synthetic","real"):
            continue
        collected = defaultdict(list)
        for start in range(0,len(rows),BATCH):
            items = [ds.fetch(replay_path(args,group),r["view"]) for r in rows[start:start+BATCH]]
            batch = gpu_batch(items)
            with torch.autocast("cuda",dtype=torch.float16):
                out = model(detector(batch["mixture"],return_features=True)["decoder_features"])
            centers,prob,winner = readout(out)
            cost,_,_,_,anchors,_ = center_targets(out,batch)
            scene,slot,source = assign(cost,anchors.sum(-1)>=2).T
            matching = torch.full((len(items),SLOTS),-1,dtype=torch.long,device=centers.device)
            matching[scene,source] = slot
            fields = dict(hz=centers,prob=prob,state=winner.to(torch.uint8),geometry_slot=matching,
                          instance=out["instance"].sigmoid(),state_probability=out["state"].softmax(-1))
            for name,value in fields.items():
                collected[name].append(value.cpu().numpy())
        data.update({f"{group}_{name}":np.concatenate(values) for name,values in collected.items()})
    with path.open("xb") as dest:
        np.savez(dest,**data)
    checkpoint = args.out/f"step-{step}.pt"
    publish_json(path.with_suffix(".json"),dict(step=step,sha256=sha(path),head=sha(checkpoint)))
    model.train(was_training)


def _hist(values, slots):
    return np.bincount(np.asarray(values,dtype=np.int64).ravel(),minlength=slots+1).tolist()


def _quantiles(values):
    return np.quantile(values,[0,.1,.5,.9,1]).tolist() if len(values) else []


def score_replays(args, threshold):
    groups = read(args.out/"frozen.json")["replays"]["groups"]
    result = {}
    for step in (UPDATES,args.updates):
        path = args.out/f"replay-{step}.npz"
        receipt = read(path.with_suffix(".json"))
        assert sha(path)==receipt["sha256"] and receipt["head"]==sha(args.out/f"step-{step}.pt")
        step_result = {}
        with np.load(path,allow_pickle=False) as archive:
            for group,rows in groups.items():
                if f"{group}_hz" not in archive:
                    continue
                hz,prob,state,geometry,instance,state_prob = (
                    archive[f"{group}_{name}"] for name in ("hz","prob","state","geometry_slot","instance","state_probability"))
                keep = report_mask(prob,state,threshold)
                point_counts = keep.sum(1)
                counts = Counter()
                joint = np.zeros((SLOTS+1,args.num_queries+1),dtype=np.int64)
                distributions = defaultdict(list)
                for i,r in enumerate(rows):
                    file = replay_path(args,group)/r["view"]["file"]
                    truth,active,position,attribution = frame.load_arrays(file,("f_hz","activity","position_valid","attribution_valid"))
                    valid = active & position
                    if group.isdigit():
                        valid &= attribution
                    counts["truth"] += int(valid.sum())
                    np.add.at(joint,(valid.sum(0),point_counts[i]),1)
                    for t in np.flatnonzero(valid.any(0)):
                        lines = truth[valid[:,t],t].astype(np.float64)
                        distance = abs(lines[:,None]-hz[i,:,t])
                        geometric = (distance<=frame.TOLERANCE_HZ)
                        raw = geometric & (state[i,:,t]==LOCATABLE)
                        gated = distance[:,keep[i,:,t]]
                        hit = int((frame.match_frame(gated)>=0).sum())
                        counts["hit"] += hit
                        counts["single_report_hit"] += int(len(lines)==1 and point_counts[i,t]==1 and hit==1)
                        counts["silent_truth_frames"] += int(point_counts[i,t]==0)
                        counts["repeated_truth_frames"] += int((gated<=frame.TOLERANCE_HZ).sum(1).max()>1)
                        counts["center_available"] += int(geometric.any(1).sum())
                        counts["locatable_available"] += int(raw.any(1).sum())
                    known = set(geometry[i,:len(truth)])-{-1}
                    alternatives = np.asarray([q for q in range(args.num_queries) if q not in known])
                    for source,q in enumerate(geometry[i,:len(truth)]):
                        if q<0:
                            continue
                        mask = valid[source]
                        counts["geometry_sources"] += 1
                        counts["geometry_slot_has_highest_instance"] += int(q==instance[i].argmax())
                        distributions["paired_instance"].append(float(instance[i,q]))
                        distributions["other_max_instance"].append(float(instance[i,alternatives].max()))
                        for name,values in (("locatable",state_prob[i,...,LOCATABLE]),("joint",prob[i])):
                            distributions[f"paired_{name}"].extend(values[q,mask].tolist())
                            distributions[f"other_max_{name}"].extend(values[alternatives][:,mask].max(0).tolist())
                counts["miss"] = counts["truth"]-counts["hit"]
                if group in ("synthetic","real"):
                    assert counts["truth"]=={"synthetic":1637,"real":1449}[group]
                if group.isdigit():
                    assert len(rows)==48
                step_result[group] = dict(counts=dict(counts),mother_keys=[r["key"] for r in rows],
                    points_per_frame=_hist(point_counts,args.num_queries),
                    active_slots_per_scene=keep.any(2).sum(1).tolist(),
                    full_slot_fraction=float((point_counts==args.num_queries).mean()),
                    truth_by_report_counts=joint.tolist(),
                    score_quantiles={k:_quantiles(v) for k,v in distributions.items()})
        result[str(step)] = step_result
    publish_json(args.out/"replay-summary.json",dict(threshold=threshold,quantiles=[0,.1,.5,.9,1],steps=result))


def validation_activation(args, records, samples, hz, probability, state, keep, rows, threshold):
    real = defaultdict(list)
    failures = defaultdict(Counter)
    for i,(record,sample,row) in enumerate(zip(records,samples,rows)):
        count = record["request"]["line_count"]
        if frame.trial_is_unknown(record):
            real[count].append(i)
        near = record["request"]["group"]=="natural"
        isolated = count==1 and not frame.trial_is_unknown(record)
        if near or isolated:
            group = "near_"+record["background"] if near else "isolated"
            times = np.asarray(record["event"]["visible"] if near else range(256),dtype=int)
            times = times[(sample["activity"][0] & sample["position_valid"][0])[times]]
            close = abs(hz[i][:,times].astype(np.float64)-sample["f_hz"][0,times])<=frame.TOLERANCE_HZ
            geometric = close.any(0)
            loc = (close & (state[i][:,times]==LOCATABLE)).any(0)
            passes = (close & keep[i][:,times]).any(0)
            found = len(row["protected_frames"])
            failures[group].update(dict(hit=found,no_center=int((~geometric).sum()),
                state_reject=int((geometric & ~loc).sum()),score_reject=int((loc & ~passes).sum()),
                one_to_one_reject=int(passes.sum())-found))
    hist = {}
    for count,ix in sorted(real.items()):
        active = keep[ix].sum(1)
        used = keep[ix].any(2).sum(1)
        hist[str(count)] = dict(mothers=len(ix),frames=int(active.size),points_per_frame=_hist(active,args.num_queries),
            full_slot_fraction=float((active==args.num_queries).mean()),active_slots_hist=_hist(used,args.num_queries),
            active_slots_by_mother=[[records[i]["key"],int(n)] for i,n in zip(ix,used)])
    assert sum(g["mothers"] for g in hist.values())==2480
    assert {k:sum(v.values()) for k,v in failures.items()}==dict(near_real=140,near_synthetic=84,isolated=8114)
    publish_json(args.out/"validation-activation.json",dict(threshold=threshold,real=hist,protected_frame_stages=failures))
