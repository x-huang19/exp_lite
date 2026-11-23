"""Freeze one independent validation supplement and render the agreed requests."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from scripts.audit_single_band_scale_development import publish, sha
from scripts.audit_single_band_scale_recordings import keys as recording_keys
from scripts.single_band_recovery_recipe import near_requests, render_condition
from src.data.preprocess.trajectory_attribution import FS, FRAMES


out = Path(sys.argv[2])
base = out.parent
formal = base / "weak-line-data-scale-formal-20261120a"
producer_path = formal / "locked-source/single_band_scale_train_data.py"
recording_path = base / "weak-line-data-scale-20261120a/recordings.json"
read = lambda p: json.loads(p.read_text())
lock_file = out / "switch-plan.json"
assets = dict(producer=sha(producer_path), source=sha(Path(__file__)),
              recordings=sha(recording_path), existing_main_table=sha(out/"main-table.json"))
assert assets["producer"] == (formal/"train-data-source.sha256").read_text().split()[0]
spec = importlib.util.spec_from_file_location("locked_producer", producer_path)
producer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(producer)


def lock_plan():
    inventory = read(recording_path)
    assert inventory["passed"] and not inventory["errors"]
    records = inventory["recordings"]
    hold = sorted(records["validation"], key=lambda row: row["path"])
    assert len(hold) == 23 and sum(len(r["blocks"]) for r in hold) == 43
    train_test_ids = {key for role in ("train","test") for r in records[role] for key in recording_keys(r)}
    assert not ({key for r in hold for key in recording_keys(r)} & train_test_ids)
    used_roots = set()
    folds = {}
    for role in ("train","validation","test"):
        path = formal/"data"/role/"manifest.json"
        folds[role] = sha(path)
        assert folds[role] == (path.parent/"manifest.sha256").read_text().strip()
        used_roots.update(r["request"]["p"]["root"] for r in read(path))
    roots = range(26134000,26134128)
    assert used_roots.isdisjoint(roots)
    rows = []
    for i, root in enumerate(roots):
        group = "natural" if i%4 == 3 else "visible"
        pool = [r for r in near_requests("validation",[root],block_offset=root%3) if r["group"] == group]
        req = deepcopy(pool[(i//4)%len(pool)])
        req.update(line_count=2,extra_lines=[])
        for part in ("p","original"):
            req[part]["off_example"] = True
        background, rec = "synthetic", None
        if i >= 64:
            background = "real"
            ordinal = i-64
            item = hold[ordinal%len(hold)]
            block = item["blocks"][(ordinal//len(hold))%len(item["blocks"])]
            rec = {k:item[k] for k in ("path","encounter")}
            rec.update({k:block[k] for k in ("start_sample","stop_sample","audio_sha256")})
            assert ("272s_audio",rec["audio_sha256"]) not in train_test_ids
        rows.append(dict(key=f'{root}_{req["p"]["index"]:02d}',request=req,desired="off",
                         recording=rec,background=background))
    assert Counter((r["background"],r["request"]["group"]) for r in rows) == {
        ("synthetic","natural"):16,("synthetic","visible"):48,("real","natural"):16,("real","visible"):48}
    publish(lock_file,dict(assets=assets,folds=folds,requests=rows,
                          design=dict(roots=[26134000,26134127],synthetic=64,real=64,grid=[256,256],band=[30,285],
                                      minimum_mothers_per_background=15,minimum_independent_recordings=2,
                                      witness_hz=.75,seed_rule="one unsampled natural-parameter root per request",
                                      first_shape="48 visible and 16 natural per background, fixed before rendering",
                                      real_source="existing validation-side recordings; independent injections",
                                      mask="E reference=1 and off=0 only on paired observable frames; others=-1")))
    print("plan frozen",sha(lock_file),"128 requests",flush=True)


def arrhash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def frames(mask):
    return np.flatnonzero(mask).tolist()


def render(row):
    key = row["key"]
    receipt = out/"rows"/(key+".json")
    if receipt.exists():
        saved=read(receipt)
        assert saved["key"] == key and saved["request_sha256"] == request_hash(row)
        assert all(sha(out/v["file"]) == v["sha256"] for v in saved["views"])
        return saved
    request,conditions,gains,stats,rejected = producer._views(row)
    assert rejected is None and [x[0] for x in conditions] == ["reference","off"]
    (_,waves,tracks,bg),(_,off,off_tracks,off_bg)=conditions
    assert len(waves)==len(off)==2 and all(np.array_equal(a,b) for a,b in zip(tracks,off_tracks))
    assert np.array_equal(bg,off_bg) and np.array_equal(waves[1],off[1])
    p=request["p"]
    onset=p["onset_s"]
    begin,end=onset-p["fall_s"],onset+p["duration_s"]+p["rise_s"]
    t=(np.arange(len(bg))+.5)/FS
    assert np.array_equal(waves[0][(t<=begin)|(t>=end)],off[0][(t<=begin)|(t>=end)])
    a,b=(render_condition(request,kind,values,frequency,background) for kind,values,frequency,background in conditions)
    assert np.array_equal(a["centers_s"],b["centers_s"]) and np.array_equal(a["physical_id"],[0,1])
    assert np.array_equal(a["physical_id"],b["physical_id"]) and np.array_equal(a["f_hz"],b["f_hz"])
    assert np.array_equal(a["activity"][1],b["activity"][1])
    for view in (a,b):
        assert view["mixture"].shape==(1,FRAMES,256) and np.isfinite(view["mixture"]).all()
        assert int(view["frequency_origin_hz"])==30
        assert bool(view["native_background_unknown"])==bool(row["recording"])
    centers=a["centers_s"]
    outside=(centers+.5<=begin)|(centers-.5>=end)
    assert np.array_equal(a["mixture"][0,outside],b["mixture"][0,outside])
    cut=slice(p["crop_sample"],p["crop_sample"]+FS*FRAMES)
    for sample, raw in ((a,waves),(b,off)):
        assert np.array_equal(sample["activity"],[np.any(w[cut].reshape(FRAMES,FS)!=0,axis=1) for w in raw])
    pre=frames((centers+.5<=begin)&a["attribution_valid"][0]&b["attribution_valid"][0])
    post=frames((centers-.5>=end)&a["attribution_valid"][0]&b["attribution_valid"][0])
    both_neighbor=a["activity"][1]&b["activity"][1]
    physical=a["activity"][0]&~b["activity"][0]&both_neighbor
    plateau=(centers>=onset)&(centers<onset+p["duration_s"])
    assert not (physical&~plateau).any()
    db=np.full(FRAMES,np.nan)
    db[plateau]=stats["frame_contrast_db"]
    stronger_physical=physical&(db>0)
    right_peaks=np.isfinite(b["mixture_peak_hz"])&(abs(b["mixture_peak_hz"]-b["f_hz"])<=.75)
    witnessed=stronger_physical&a["position_valid"].all(axis=0)&right_peaks[1]&~right_peaks[0]
    if len(pre)<2:
        stronger_physical[:]=False
        witnessed[:]=False
    valid_frames=frames(witnessed)
    e=np.full(FRAMES,-1,dtype=np.int8)
    views=[]
    for name,sample,value in (("reference",a,1),("off",b,0)):
        lab=e.copy()
        lab[witnessed]=value
        assert np.all(sample["activity"][0,witnessed]==bool(value))
        relative=Path("data")/f"{key}_{name}.npz"
        producer._save_npz(out/relative,dict(**sample,e_source_index=np.int64(0),e_frame_label=lab,e_valid=witnessed))
        views.append(dict(kind=name,file=str(relative),sha256=sha(out/relative)))
    cuts=np.flatnonzero(stronger_physical)
    event_count=(int((np.diff(cuts)>1).sum())+1) if len(cuts) else 0
    sup_events=0
    if event_count:
        valid_set=set(valid_frames)
        sup_events=sum(any(int(t) in valid_set for t in block)
                       for block in np.split(cuts,np.flatnonzero(np.diff(cuts)>1)+1))
    ignored=frames(stronger_physical&~witnessed)
    reason=("fewer_than_two_shared_pre_anchors" if len(pre)<2
            else "no_stronger_neighbor_full_off_frame" if not len(cuts)
            else "no_observable_peak_contrast" if not valid_frames else "observable")
    info=dict(key=key,request_sha256=request_hash(row),background=row["background"],recording=row["recording"],
              case=request["group"],p=p,views=views,weak_source=0,neighbor_source=1,
              anchors_before=pre[-2:],anchors_after=post[:2],actual_off_frames=frames(physical),
              physical_frames=cuts.tolist(),observable_frames=valid_frames,ignore_e_frames=ignored,
              e1_frames=valid_frames,e0_frames=valid_frames,physical_events=event_count,observable_events=sup_events,
              background_wave_sha256=arrhash(bg),neighbor_wave_sha256=arrhash(waves[1]),
              target_reference_sha256=arrhash(waves[0]),target_off_sha256=arrhash(off[0]),
              track_sha256=arrhash(np.stack(tracks)),unchanged_spectrogram_frames=int(outside.sum()),
              reference_stats=stats,calibration_gains=gains,reason=reason)
    publish(receipt,info)
    return info


def request_hash(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()


def group_counts(rows):
    physical=[r for r in rows if r["physical_frames"]]
    accepted=[r for r in rows if r["observable_frames"]]
    return dict(requests=len(rows), physical_mothers=len(physical),observable_mothers=len(accepted),
                physical_events=sum(r["physical_events"] for r in rows),observable_events=sum(r["observable_events"] for r in rows),
                physical_frames=sum(len(r["physical_frames"]) for r in rows),
                observable_frames=sum(len(r["observable_frames"]) for r in rows),
                ignored_physical_frames=sum(len(r["ignore_e_frames"]) for r in rows),
                physical_recordings=len({r["recording"]["path"] for r in physical if r["recording"]}),
                physical_blocks=len({(r["recording"]["path"],r["recording"]["start_sample"])
                                    for r in physical if r["recording"]}),
                observable_recordings=len({r["recording"]["path"] for r in accepted if r["recording"]}),
                observable_blocks=len({(r["recording"]["path"],r["recording"]["start_sample"])
                                      for r in accepted if r["recording"]}),
                observable_synthetic_seeds=len({r["p"]["root"] for r in accepted if not r["recording"]}),
                reasons=dict(Counter(r["reason"] for r in rows)))


def render_plan():
    lock = read(lock_file)
    assert lock["assets"]==assets and len(lock["requests"])==128
    paths=out/"data",out/"rows"
    for path in paths:
        path.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=[]
        for value in pool.map(render,lock["requests"]):
            rows.append(value)
            if len(rows)%16==0:
                print("paired views verified",len(rows),"/128",flush=True)
    assert len({r["key"] for r in rows})==128
    summary={name:group_counts([r for r in rows if r["background"]==name]) for name in ("synthetic","real")}
    strata={name+"/"+case:group_counts([r for r in rows if r["background"]==name and r["case"]==case])
            for name in ("synthetic","real") for case in ("visible","natural")}
    design=lock["design"]
    passed=all(summary[g]["observable_mothers"]>=design["minimum_mothers_per_background"] for g in summary)
    passed=passed and summary["real"]["observable_recordings"]>=design["minimum_independent_recordings"]
    publish(out/"supplement-manifest.json",dict(plan_sha256=sha(lock_file),rows=rows))
    n=sum(x["observable_frames"] for x in summary.values())
    publish(out/"supplement-result.json",dict(passed=passed,split="supplement-validation",
                plan_sha256=sha(lock_file),manifest_sha256=sha(out/"supplement-manifest.json"),
                background=summary,strata=strata,
                fixed_e_denominators=dict(active_mistaken_off=n,off_mistaken_active=n),models_scored=False))
    print(json.dumps(read(out/"supplement-result.json"),ensure_ascii=False),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="plan":
        lock_plan()
    elif sys.argv[1]=="render":
        render_plan()
    else:
        raise ValueError("expected plan or render")
