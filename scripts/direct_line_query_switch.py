"""Evaluate the frozen switch views and compare the two direct-query readouts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts import dense_track_query_baseline as baseline
from scripts import single_band_fldnet_baseline as fldnet
from scripts.audit_direct_query_misses import hit
from scripts.audit_single_band_scale_development import sha
from scripts.single_band_paper_evaluate import load_weights, read
from scripts.single_band_scale_evaluate import paired_interval
from scripts.single_band_scale_train import BATCH, publish_json
from scripts.train_dense_hann_quality import load_detector
from src.data.preprocess.native_background import NativeLabels
from src.metrics import single_band_stages as stages
from src.model.direct_line_query import DirectLineQuery, LOCATABLE, readout
from src.model.single_band_dense_hann import dense_hann_candidates

frame = baseline.frame
PRIOR_HEAD = "ddce63391c52f13f0b6b0f473d824ef1a4aff9b5a5d2b08d9ef942c90ce7d3ad"
SWITCH_MANIFEST = "9046759502c3824d69e11e2fd128b6aef983c321e4ad649dfabbc10759508dd0"
SWITCH_AUDIT = "9ec6d0e41f76d6dcbc18105d32570cce74d7f1de538186e7639229915bcff0b1"
OUTCOMES = ("success", "on_weak_miss", "off_weak_extra", "on_strong_miss", "off_strong_miss")


def switch_inputs(root, *, native_labels=None):
    manifest = root/"supplement-manifest.json"
    audit = root/"supplement-result.json"
    assert sha(manifest)==SWITCH_MANIFEST and sha(audit)==SWITCH_AUDIT
    data, receipt = read(manifest), read(audit)
    plan = root/"switch-plan.json"
    assert data["plan_sha256"]==receipt["plan_sha256"]==sha(plan)
    assert receipt["passed"] and len(data["rows"])==128
    observed = defaultdict(list)
    for row in data["rows"]:
        times = row["observable_frames"]
        assert times==row["e1_frames"]==row["e0_frames"]
        left, right = row["views"]
        assert (left["kind"],right["kind"])==("reference","off")
        scene_labels = []
        for view, expected in ((left,1),(right,0)):
            path = root/view["file"]
            assert sha(path)==view["sha256"]
            truth, active, valid, ids, e, label = frame.load_arrays(
                path,("f_hz","activity","position_valid","physical_id","e_valid","e_frame_label"))
            assert ids.tolist()==[row["weak_source"],row["neighbor_source"]]==[0,1]
            assert np.flatnonzero(e).tolist()==times and (label[times]==expected).all()
            assert (label[~e]==-1).all() and (active[0,times]==bool(expected)).all()
            assert active[1,times].all()
            if expected:
                assert valid[:,times].all()
            scene_labels.append(truth)
        assert np.array_equal(*scene_labels)
        if times:
            observed[row["background"]].append((row,scene_labels[0]))
    assert {k:(len(v),sum(len(r["observable_frames"]) for r,_ in v)) for k,v in observed.items()}=={
        "synthetic":(41,83),"real":(39,98)}
    if native_labels is not None:
        labels = NativeLabels(native_labels, "switch", SWITCH_MANIFEST)
        updated = []
        for row, truth in observed["real"]:
            entry = labels.rows[row["key"]]
            if any(entry["views"][v["kind"]]["sha256"] != v["sha256"] for v in row["views"]):
                raise ValueError("native ownership evidence refers to different paired inputs")
            pair = entry["pair"]
            times = pair["frames"]
            if not set(times) <= set(row["observable_frames"]):
                raise ValueError("a native ownership mask added an unobserved switch frame")
            clear = np.ones(truth.shape[1], dtype=bool)
            for view in entry["views"].values():
                packed = np.frombuffer(bytes.fromhex(view["overlap"]), dtype=np.uint8)
                clear &= ~np.unpackbits(packed).reshape(truth.shape).astype(bool).any(0)
            post = [t for t in row["anchors_after"] if clear[t]]
            physical = np.array(row["physical_frames"], dtype=int)
            events = np.split(physical, np.flatnonzero(np.diff(physical) > 1) + 1)
            # Keep even zero-support pairs in their frozen positions for cached predictions.
            updated.append((dict(row, observable_frames=times, e1_frames=times, e0_frames=times,
                                 ignore_e_frames=sorted(set(row["physical_frames"]) - set(times)),
                                 observable_events=sum(bool(np.isin(event, times).any()) for event in events),
                                 reason=row["reason"] if times else "native_ownership_unknown",
                                 anchors_before=pair["anchors_before"], anchors_after=post), truth))
        observed["real"] = updated
    return [item for group in ("synthetic","real") for item in observed[group]]


def grade_pair(on, off, truth, times, *, on_valid=None, off_valid=None):
    """Grade the core pair after crediting every visible companion in each view."""
    if on_valid is None and off_valid is None:
        if len(truth) != 2:
            raise ValueError("multiline switch scoring requires both visibility masks")
        on_valid = np.ones_like(truth, dtype=bool)
        off_valid = on_valid.copy()
        off_valid[0] = False
    if (on_valid is None or off_valid is None or on_valid.shape != truth.shape
            or off_valid.shape != truth.shape):
        raise ValueError("switch masks must align to the source and time axes")
    frames = []
    for t in times:
        a, _ = frame.assign_reports(truth[:, t], on_valid[:, t], on[:, t])
        b, remainder = frame.assign_reports(truth[:, t], off_valid[:, t], off[:, t])
        extra = abs(remainder - truth[0, t]) <= frame.TOLERANCE_HZ
        misses = (not a[0], extra.any(), not a[1], not b[1])
        flags = (not any(misses),*misses)
        frames.append(dict(frame=t,**dict(zip(OUTCOMES,map(bool,flags)))))
    return frames


@torch.inference_mode()
def switch_inference(args, mode, detector, model, path, threshold, inputs):
    files = [args.switch/v["file"] for row,_ in inputs for v in row["views"]]
    predictions = []
    for start in range(0,len(files),BATCH):
        mixture = torch.from_numpy(np.stack([frame.load_arrays(p,("mixture",))[0] for p in files[start:start+BATCH]])).cuda()
        with torch.autocast("cuda",dtype=torch.float16):
            if mode=="fldnet":
                output = model(mixture)
            else:
                features = detector(mixture,return_features=True)
                if mode=="dense_h":
                    hz,p = dense_hann_candidates(features)
                else:
                    hz,p,winner = readout(model(features["decoder_features"]))
                    if mode=="a":
                        p = torch.where(winner==LOCATABLE,p,0.)
        if mode=="fldnet":
            predictions.extend(stages.candidates(output,i)[:2] for i in range(len(mixture)))
        else:
            predictions.extend(zip(hz.cpu().numpy(),p.cpu().numpy()))
    hz,p = (np.stack(x) for x in zip(*predictions))
    with path.open("xb") as dest:
        np.savez(dest,hz=hz,prob=p,keys=np.array([r["key"] for r,_ in inputs]))
    accepted = (p>threshold) & (hz>=30.) & (hz<=285.)
    tracks = np.where(accepted,hz,np.nan)
    rows = []
    for i,(row,truth) in enumerate(inputs):
        frames = grade_pair(tracks[2*i],tracks[2*i+1],truth,row["observable_frames"])
        rows.append(dict(key=row["key"],background=row["background"],
                         recording=row["recording"]["path"] if row["recording"] else None,frames=frames))
    groups = {}
    for group in ("synthetic","real"):
        members = [row for row in rows if row["background"]==group]
        values = [f for row in members for f in row["frames"]]
        groups[group] = dict(mothers=sum(bool(row["frames"]) for row in members),pairs=len(values),
                             **{k:sum(f[k] for f in values) for k in OUTCOMES})
    return dict(threshold=threshold,rows=rows,groups=groups,switch_manifest=SWITCH_MANIFEST,raw=sha(path))


def switch_arm(args):
    inputs = switch_inputs(args.switch)
    job = args.data.parent/"single-band-dense-hann-20261122a"
    detector,_,_,digest = load_detector(job)
    table = read(args.switch/"main-table.json")
    assert table["weights"]["dense_h"]==digest
    if args.mode=="reference":
        path = args.prior/"step-10176.pt"
        prior = read(args.prior/"result.json")
        assert sha(path)==prior["head"]==PRIOR_HEAD
        assert prior["threshold"]==0.7325382828712463
        q = DirectLineQuery(detector.backbone.decoder.out_channels,32).cuda().eval()
        q.load_state_dict(torch.load(path,map_location="cpu")["weights"])
        a = switch_inference(args,"a",detector,q,args.out/"switch-a.npz",prior["threshold"],inputs)
        publish_json(args.out/"switch-a.json",dict(a,head=PRIOR_HEAD))
        dense = switch_inference(args,"dense_h",detector,None,args.out/"switch-dense.npz",
                                 table["thresholds"]["dense_h"],inputs)
        arm = args.data.parent/"weak-line-paper-fldnet-20261121a/arm"
        best = read(arm/"best.json")
        net = fldnet.build().eval()
        assert best["update"]==2400 and best["checkpoint_sha256"]==table["weights"]["fldnet"]
        digest = load_weights(net,arm,2400,read(arm/"training.json")["identity"],table["weights"]["fldnet"])
        f = switch_inference(args,"fldnet",None,net,args.out/"switch-fldnet.npz",table["thresholds"]["fldnet"],inputs)
        publish_json(args.out/"switch-references.json",dict(fldnet=dict(f,head=digest),dense_h=dict(dense,head=table["weights"]["dense_h"])))
    else:
        assert read(args.out/"switch-a.json")["head"]==PRIOR_HEAD
        a = read(args.out/"switch-a.json")
        result = read(args.out/"result.json")
        path = args.out/"step-10176.pt"
        assert sha(path)==result["head"]
        q = DirectLineQuery(detector.backbone.decoder.out_channels,32,source_report=True).cuda().eval()
        q.load_state_dict(torch.load(path,map_location="cpu")["weights"])
        b = switch_inference(args,"b",detector,q,args.out/"switch-b.npz",result["threshold"],inputs)
        assert [r["key"] for r in a["rows"]]==[r["key"] for r in b["rows"]]
        deltas, units = {}, defaultdict(Counter)
        for group in ("synthetic","real"):
            compared = []
            for left,right in zip(a["rows"],b["rows"]):
                if left["background"]!=group:
                    continue
                unit = left["recording"] or left["key"]
                assert left["recording"]==right["recording"]
                for l,r in zip(left["frames"],right["frames"]):
                    assert l["frame"]==r["frame"]
                    delta = r["success"]-l["success"]
                    compared.append((unit,delta,1))
                    units[unit].update(pairs=1,gains=int(delta==1),losses=int(delta==-1))
            deltas[group] = dict(paired_interval(compared),
                                 gains=sum(x[1]==1 for x in compared),losses=sum(x[1]==-1 for x in compared))
        publish_json(args.out/"switch-b.json",dict(b,head=result["head"],paired=deltas,units=units))


def double_hit_frames(sample, hz, accepted):
    valid = sample["activity"] & sample["position_valid"]
    both = valid.sum(axis=0)==2
    if not both.any():
        return both, np.empty(0, dtype=np.int64)
    assert len(valid)==2
    distance = abs(sample["f_hz"][:,None,both].astype(np.float64)-hz[None,:,both])
    eligible = (distance<=frame.TOLERANCE_HZ) & accepted[:,both] & (hz[:,both]>=30.) & (hz[:,both]<=285.)
    return both, np.flatnonzero(both)[hit(eligible,distance).all(axis=0)]


def two_hits(sample, hz, accepted):
    both, matched = double_hit_frames(sample, hz, accepted)
    return int(both.sum()), len(matched)


def checked_query(path,keys,manifest,legacy=False):
    result = read(path/"result.json")
    receipt = read(path/"readout.json")
    assert receipt["head"]==result["head"] and receipt["manifest"]==manifest
    assert receipt["sha256"]==result["readout_sha256"]==sha(path/"readout.npz")
    assert receipt["keys"]==keys
    with np.load(path/"readout.npz",allow_pickle=False) as raw:
        hz,score = raw["hz"],raw["prob"]
        if legacy:
            score = np.where(raw["state"]==LOCATABLE,score,0.)
    rows = read(path/"direct-rows.json")
    assert [r["key"] for r in rows]==keys
    return result,hz,score>result["threshold"],rows


def main_reference(args):
    root = args.data.parent
    table = read(args.switch/"main-table.json")
    job = root/"single-band-dense-hann-20261122a"
    records,dense,track,identity = baseline.inputs(args.data,job,root/"paper-gap-link-20261121a/tracker-lock.json")
    split = args.data/"data/validation"
    fld_paths = frame._candidate_files(root/"isolated-line-detection-20261121a/fldnet-validation",records)
    a,ah,ak,arows = checked_query(args.prior,[r["key"] for r in records],identity["manifest"],legacy=True)
    assert a["head"]==PRIOR_HEAD
    doubles = Counter()
    recoveries = defaultdict(Counter)
    false_tracks = 0
    shared = read(root/"dense-track-query-20261123a/a-lock.json")["subset_keys"]
    for i,r in enumerate(records):
        sample = baseline.label(split,r)
        known = not frame.trial_is_unknown(r)
        fh,fp = frame.load_arrays(fld_paths[i],("hz","prob"))
        fk = (fp>table["thresholds"]["fldnet"]) & (fh>=30.) & (fh<=285.)
        if known or arows[i]["recovery"] is not None:
            tracks = baseline.readout_a(fh,np.where(fk,1.,0.),track["config"])[0]
            if known:
                false_tracks += stages.false_count(tracks,sample)
            if arows[i]["recovery"] is not None:
                dh,dp = dense[i]
                f = baseline.recovery(r,sample,tracks,dh,dp>baseline.THRESHOLD)
                recoveries["all"][f["outcome"]] += 1
                if r["key"] in shared:
                    recoveries["subset"][f["outcome"]] += 1
        if known and len(sample["activity"])==2:
            dh,dp = dense[i]
            for name,(h,k) in zip(("fldnet","dense_h","a"),((fh,fk),(dh,dp>baseline.THRESHOLD),(ah[i],ak[i]))):
                points,matched = two_hits(sample,h,k)
                doubles[name] += matched
            doubles["denominator"] += points
    assert doubles["denominator"]==113445 and doubles["a"]==32472
    assert sum(recoveries["all"].values())==601 and sum(recoveries["subset"].values())==578
    publish_json(args.out/"main-references.json",dict(double_hits=doubles,identity=identity,head=PRIOR_HEAD,
        fldnet_recovery=recoveries,fldnet_false_tracks=false_tracks))


def compare(args):
    reference = read(args.out/"main-references.json")
    split = args.data/"data/validation"
    manifest = sha(split/"manifest.json")
    records = read(split/"manifest.json")
    keys = [r["key"] for r in records]
    assert reference["identity"]["manifest"]==manifest and reference["head"]==PRIOR_HEAD
    a = read(args.prior/"result.json")
    arows = read(args.prior/"direct-rows.json")
    assert a["head"]==PRIOR_HEAD and [r["key"] for r in arows]==keys
    b,h,k,brows = checked_query(args.out,keys,manifest)
    doubles = reference["double_hits"]
    protected = defaultdict(lambda: dict(lost=[],new=[]))
    denominator = matches = 0
    real = defaultdict(Counter)
    for i,r in enumerate(records):
        known = not frame.trial_is_unknown(r)
        n = r["request"]["line_count"]
        if known and n==2:
            sample = baseline.label(split,r)
            total,both = two_hits(sample,h[i],k[i])
            denominator += total
            matches += both
        if not known:
            reports = k[i].sum(0)
            real[n].update(frames=len(reports),mothers=1,full_slot_frames=int((reports==32).sum()))
        g = ("near_"+r["background"] if r["request"]["group"]=="natural" else
             "isolated" if known and n==1 else None)
        if g:
            left,right = (set(arm[i]["protected_frames"]) for arm in (arows,brows))
            for key,values in (("lost",left-right),("new",right-left)):
                protected[g][key].extend((r["key"],t,0) for t in sorted(values))
    assert doubles["denominator"]==denominator==113445
    doubles["b"] = matches
    sa,sb = (read(args.out/f"switch-{c}.json") for c in "ab")
    a_all,b_all = (sum(g["success"] for g in s["groups"].values()) for s in (sa,sb))
    aa,bb = (v["b"]["scores"]["overall"] for v in (a,b))
    gates = dict(pair=b_all>a_all,double=doubles["b"]>doubles["a"],overall=bb["hit"]>aa["hit"],
                 duplicates=bb["duplicates"]<aa["duplicates"],budget=bb["fp"]<=28002)
    publish_json(args.out/"ab-comparison.json",dict(double_hits=doubles,protected=protected,
        gates=gates,main_hypothesis=all(gates.values()),recall_preserved=not any(g["lost"] for g in protected.values()),
        real_activation=real))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("reference","treatment","main-reference","compare"))
    for arg in ("data","switch","prior","out"):
        parser.add_argument("--"+arg,required=True,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    {"compare":compare,"main-reference":main_reference,"reference":switch_arm,"treatment":switch_arm}[args.mode](args)


if __name__=="__main__":
    main()
