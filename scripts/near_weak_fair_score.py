"""Use the locked point rule for the short and equal-budget baseline tables."""

import argparse
from collections import Counter
import importlib.util
from pathlib import Path

import numpy as np
import torch

from scripts import dense_track_query_baseline as geometry
from scripts import direct_line_query_switch as switch
from scripts.audit_single_band_scale_development import publish, sha
from scripts.near_weak_fair_inputs import (
    ARMS, A_CUT, CAP, PREFIX, START_HEADS, VALIDATION, a_arm, formal, read,
)
from scripts.single_band_scale_evaluate import paired_interval


def pinned_frame(lock):
    path = Path(lock["score_source"])
    assert sha(path)==lock["score_sha256"]
    spec = importlib.util.spec_from_file_location("fair_round7_frame",path)
    frame = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frame)
    return frame


def validation_data(node, lock):
    split = formal(node)/"data/validation"
    assert sha(split/"manifest.json")==VALIDATION==lock["validation_mask"]
    records = read(split/"manifest.json")
    assert len(records)==4640 and sum(r["background"]=="synthetic" for r in records)==2160
    return records, [geometry.label(split,r) for r in records]


def near_detection(records, samples, predictions, cut, frame, lock):
    result = []
    for row, sample, (hz, p) in zip(records, samples, predictions):
        if row["request"]["group"]!="natural":
            continue
        for t in row["event"].get("visible",[]):
            assert len(sample["f_hz"])==2 and (sample["activity"][:,t] & sample["position_valid"][:,t]).all()
            finite = np.isfinite(hz[:,t]) & (hz[:,t]>=30) & (hz[:,t]<=285)
            distance = abs(sample["f_hz"][:,t,None] - hz[:,t])
            before = frame.match_frame(np.where(finite,distance,np.inf))>=0
            hit = frame.match_frame(np.where(finite & (p[:,t]>cut),distance,np.inf))>=0
            result.append(dict(key=row["key"],t=int(t),background=row["background"],
                recording=(row["recording"] or {}).get("path"), weak=bool(hit[0]), both=bool(hit.all()),
                raw_weak=bool(before[0]), raw_both=bool(before.all())))
    assert [[r["key"],r["t"],r["background"],r["recording"]] for r in result]==lock["main_points"]
    return result


def summarize_near(rows):
    result = {}
    for group in ("synthetic","real"):
        values = [r for r in rows if r["background"]==group]
        fields = ("weak","both","raw_weak","raw_both")
        result[group] = dict(frames=len(values),mothers=len({r["key"] for r in values}),
            recordings=len({r["recording"] for r in values if r["recording"]}),
            **{k:sum(r[k] for r in values) for k in fields})
        result[group].update({k+"_rate":result[group][k]/len(values) for k in ("weak","both")})
    return result


def control_points(node, out, lock, frame, records, samples):
    path = out/"A-primary.json"
    if path.is_file():
        a = read(path)
        assert a["head"]==lock["chain"][-1]["head"] and a["readout"]==lock["A_readout"]
        assert a["input_lock"]==sha(out/"input-lock.json")
        return a
    root = a_arm(node)
    f = root/"readout.npz"
    assert sha(f)==lock["A_readout"]
    with np.load(f,allow_pickle=False) as file:
        pred = list(zip(file["hz"],file["prob"]))
    assert read(root/"readout.json")["keys"]==[r["key"] for r in records]
    score, _ = frame.evaluate(records,samples,pred,threshold=A_CUT,floor=0.)
    assert (score["overall"]["fp"],score["overall"]["hit"])==(27801,233067)
    rows = near_detection(records,samples,pred,A_CUT,frame,lock)
    groups = summarize_near(rows)
    assert (groups["synthetic"]["weak"],groups["synthetic"]["both"],
            groups["real"]["weak"],groups["real"]["both"])==(82,82,102,96)
    a = dict(head=lock["chain"][-1]["head"],readout=lock["A_readout"],input_lock=sha(out/"input-lock.json"),
             threshold=A_CUT,score=score,near=groups,frames=rows)
    publish(path,a)
    return a


def compare_points(before, after):
    assert len(before)==len(after)
    result = {}
    for group in ("synthetic","real"):
        rows = [(a,b) for a,b in zip(before,after) if a["background"]==group]
        assert all((a["key"],a["t"],a["background"],a["recording"])==
                   (b["key"],b["t"],b["background"],b["recording"]) for a,b in rows)
        result[group] = {k:paired_interval((a["recording"] or a["key"],int(a[k])-int(b[k]),1)
                           for a,b in rows) for k in ("weak","both")}
    return result


def checked_predictions(folder, records, frame, *, mdl=False):
    contents = tuple(frame._candidate_files(folder,records))
    candidates = []
    empty, boxed, predictions = 0, 0, 0
    for path in contents:
        with np.load(path,allow_pickle=False) as sample:
            hz,p = sample["hz"],sample["prob"]
            valid = np.isfinite(hz)
            assert (hz.shape==p.shape==(256,256) and np.isfinite(p).all()
                    and ((0<=p) & (p<=1)).all() and not np.isinf(hz).any())
            assert ((hz[valid]>=30) & (hz[valid]<=285)).all()
            empty += int(not valid.any())
            predictions += int(valid.sum())
            if mdl:
                boxes,bounds,scores = sample["boxes"],sample["bounds"],sample["box_scores"]
                assert boxes.shape==bounds.shape==(len(scores),4) and np.isfinite(boxes).all()
                assert len(scores)<=100 and np.isfinite(scores).all()
                assert ((bounds>=0)&(bounds<=256)).all() and (bounds[:,2:]>bounds[:,:2]).all()
                assert (p[valid]>0).all() and np.isin(p[valid],scores).all()
                boxed += len(scores)
            candidates.append((hz,p))
    return candidates, dict(mothers=len(candidates),empty=empty,boxes=boxed,points=predictions,
                            frequency_hz=[30,285],shape=[256,256])


def short_arm(node, out, lock, frame, records, samples, arm):
    if arm=="mdl":
        from scripts import single_band_mdl_baseline as adapter, single_band_mdl_evaluate as evaluate
        from scripts import single_band_mdl_train as train

        cache = node/"weak-line-paper-mdl-full-20261121a/evaluation-20261121a/candidates/validation/step-2400"
        proof = read(cache/"identity.json")
        identity = proof["identity"]
        training = lock["controls"][arm]["identity"]
        assert proof["checkpoint_sha256"]==START_HEADS[arm]
        assert identity["validation_manifest_sha256"]==VALIDATION and identity["stream"]==PREFIX
        assert identity["evaluation_sha256"]==sha(Path(evaluate.__file__))
        assert training["code"]==identity["adapter_sha256"]==sha(Path(adapter.__file__))
        assert training["training_source"]==sha(Path(train.__file__))
        for name,digest in training["mdl_source"].items():
            assert sha(adapter.QUERY_ROOT/"src/query3d/baselines/multiple_deeplofargram"/name)==digest
        assert sha(adapter.CONFIG)==training["mdl_config"]
    else:
        root = node/"isolated-line-detection-20261121a"
        cache = root/"fldnet-validation"
        proof = read(root/"replay.json")
        assert proof["checkpoint_sha256"]==START_HEADS[arm] and proof["validation_manifest_sha256"]==VALIDATION
    candidates, probe = checked_predictions(cache,records,frame,mdl=arm=="mdl")
    result, _ = frame.evaluate(records,samples,candidates,cap=CAP,floor=0.)
    rows = near_detection(records,samples,candidates,result["threshold"],frame,lock)
    report = dict(arm=arm,head=START_HEADS[arm],updates=2400,primary=19200,order=PREFIX,threshold=result["threshold"],
                  score=result,near=summarize_near(rows),frames=rows,cache=str(cache),cache_check=probe,provenance=proof)
    publish(out/f"short-{arm}.json",report)
    print("short budget",arm,report["threshold"],report["near"],"FP",result["overall"]["fp"],flush=True)


def short(node, out):
    lock = read(out/"input-lock.json")
    frame = pinned_frame(lock)
    records,samples = validation_data(node,lock)
    a = control_points(node,out,lock,frame,records,samples)
    print("A cache re-scored at its frozen threshold",a["near"],flush=True)
    for arm in ARMS:
        if not (out/f"short-{arm}.json").exists():
            short_arm(node,out,lock,frame,records,samples,arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    short(args.node,args.out)


if __name__=="__main__":
    main()
