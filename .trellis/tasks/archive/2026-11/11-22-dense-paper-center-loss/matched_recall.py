"""Exact, tie-inclusive validation-only score ranking at two simultaneous recall constraints."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import single_band_fldnet_paper_metrics as paper
from scripts.single_band_four_arms import build, load_npz
from src.model.single_band_dense_hann import DENSE_HANN


def export_scores(base, job, shape, out):
    cohort = paper.read(shape/"cohort.json")
    assert len(cohort["items"]) == 2160 and cohort["mixtures"] == paper.sha(shape/"mixture.npy")
    images = np.load(shape/"mixture.npy", mmap_mode="r")
    trained = paper.read(job/"validation/result.json")
    weights = job/"arms/dense+h/step-2400.pt"
    assert paper.sha(weights) == trained["weights_sha256"]
    payload = torch.load(weights, map_location="cpu")
    assert payload["update"] == 2400 and payload["identity"]["center_loss"] == "paper_grid_adjacent_negative_average"
    model = build(DENSE_HANN).eval()
    model.load_state_dict(payload["weights"])
    path = out/"scores.npy"
    scores = np.lib.format.open_memmap(path, "w+", dtype=np.float32, shape=(2160,256,256))
    with torch.inference_mode(), torch.autocast("cuda",dtype=torch.float16):
        for i in range(0,len(images),8):
            batch = torch.from_numpy(images[i:i+8].copy()).cuda()
            scores[i:i+len(batch)] = model(batch)["center_logits"].float().sigmoid().cpu().numpy()
    scores.flush()
    del scores
    paper.publish_json(out/"export.json",dict(cohort=paper.sha(shape/"cohort.json"), weights=trained["weights_sha256"],
                                             scores=paper.sha(path), hardware=torch.cuda.get_device_name()))


def boundary(positive, required, target_tp):
    cut_total = np.partition(positive, len(positive)-target_tp)[len(positive)-target_tp]
    return float(cut_total), min(float(cut_total), min(required))


def score(base, job, shape, out):
    frozen = paper.read(job/"validation/result.json")
    counts = paper.read(job/"validation/mother-counts.json")
    shape_cohort = paper.read(shape/"cohort.json")
    export = paper.read(out/"export.json")
    assert export["cohort"] == paper.sha(shape/"cohort.json") and export["weights"] == frozen["weights_sha256"]
    assert export["scores"] == paper.sha(out/"scores.npy")
    data = base/"weak-line-data-scale-formal-20261120a/data/validation"
    assert paper.sha(data/"manifest.json") == frozen["manifest_sha256"]
    records = paper.read(data/"manifest.json")
    scores = np.load(out/"scores.npy", mmap_mode="r")
    trace = paper.read(job/"fit-audit/weak-trace.json")
    weak = {(q["key"],q["original"]["time"],q["original"]["cell"]):q for q in trace}
    assert len(weak)==len(trace)==84 and len(counts)==len(scores)==2160
    ref_tp = sum(e["original"]["tp"] for e in counts)
    ref_fp = sum(e["original"]["fp"] for e in counts)
    assert (ref_tp,ref_fp)==(232033,137519)
    pos_list, neg_masks, weak_scores = [], [], []
    old_point = dict(tp=0,fp=0,weak_hit=0)
    mismatch = 0
    for p, e, item in zip(scores, counts, shape_cohort["items"]):
        r = records[e["index"]]
        assert item == dict(index=e["index"],key=e["key"]) and r["key"]==e["key"]
        path = data/e["file"]
        assert paper.sha(path)==r["views"][0]["sha256"]
        truth, known, coords = paper.targets(r,load_npz(path))
        c = paper.pixel_counts(p,truth,known,coords)
        assert truth.sum()==e["positive"] and known.sum()==e["known"]
        mismatch += int(any(c[k]!=e["revised"][k] for k in old_point))
        for k in old_point:
            old_point[k] += c[k]
        pos_list.append(p[truth])
        neg_masks.append(np.packbits(known & ~truth))
        for t, f in coords:
            q = weak[r["key"],int(t),int(f)]
            weak_scores.append(dict(key=r["key"],time=int(t),cell=int(f),required=q["original"]["p"]>.90,
                                    score=float(p[t,f]),archived=q["final"]["p"]))
    assert len({(r["key"],r["time"],r["cell"]) for r in weak_scores})==84
    required = [r["score"] for r in weak_scores if r["required"]]
    pos = np.concatenate(pos_list)
    assert len(required)==83 and len(pos)==235003
    total_cut, joint_cut = boundary(pos, required, ref_tp)
    results = {}
    mother_rows = []
    for label,cut in (("overall_only",total_cut),("joint",joint_cut)):
        tp, fp, tied_fp = 0, 0, 0
        for i,(p,pv,mask,e) in enumerate(zip(scores,pos_list,neg_masks,counts)):
            neg = np.unpackbits(mask,count=p.size).reshape(p.shape).view(np.bool_)
            n = int((pv>=cut).sum())
            m = int(np.count_nonzero((p>=cut)&neg))
            tied_fp += int(np.count_nonzero((p==cut)&neg))
            tp += n
            fp += m
            if label=="joint":
                mother_rows.append(dict(key=e["key"],tp=n,fp=m,ref_fp=e["original"]["fp"]))
        hits = sum(float(v)>=float(cut) for v in required)
        results[label] = dict(inclusive=float(cut),tp=tp,fp=fp,pd=tp/len(pos),far=fp/(tp+fp),
                              required_weak=hits,visible=sum(r["score"]>=cut for r in weak_scores),
                              fp_saved=ref_fp-fp,tied_positive=int(np.count_nonzero(pos==cut)),tied_fp=tied_fp,
                              strictly_above_tp=int(np.count_nonzero(pos>cut)),
                              strictly_above_required=sum(v>float(cut) for v in required))
    joint=results["joint"]
    assert joint["tp"]>=ref_tp and joint["required_weak"]==83
    assert joint["strictly_above_tp"]<ref_tp or joint["strictly_above_required"]<83
    result=dict(results=results, original=dict(tp=ref_tp,fp=ref_fp), mothers=len(counts), positive=len(pos),
                old_point=old_point, mothers_different_at_old_point=mismatch, export=export,
                lowest_required=min(required), max_weak_score_difference=max(abs(r["score"]-r["archived"]) for r in weak_scores))
    for name,v in (("mothers",mother_rows),("weak",weak_scores),("result",result)):
        paper.publish_json(out/(name+".json"),v)
    print(result,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("export","score"))
    for arg in ("base","job","shape","out"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    (export_scores if a.stage=="export" else score)(a.base,a.job,a.shape,a.out)
