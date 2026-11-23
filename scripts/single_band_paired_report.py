"""Compare the four locked operating points and replay the in-band matched challenge."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from scripts.single_band_formal_data import digest
from scripts.single_band_four_arms import ARMS, aggregate, build, predict, save_json
from scripts.weak_line_recovery_score_challenge import prepare_challenge, score_one, summarize
from src.metrics.single_band_stages import decode


def single_line_splits(out, arm, records, threshold):
    """Count mothers where two decoded IDs follow one known tone together for >=2 frames."""
    mothers = split_mothers = 0
    for row in records:
        if row["request"]["line_count"] != 1:
            continue
        mothers += 1
        with np.load(out/arm/"test-candidates"/(row["key"]+".npz")) as pred:
            tracks = decode((pred["hz"], pred["prob"], arm == "pixel"), threshold)
        if len(tracks) < 2:
            continue
        with np.load(out/"data/test"/row["views"][0]["file"]) as sample:
            known = sample["activity"][0] & sample["position_valid"][0]
            hits = (np.abs(tracks - sample["f_hz"][0]) <= .75) & known
        hits = hits[hits.sum(axis=1) >= 2].astype(np.int32)
        if len(hits) >= 2 and np.triu(hits @ hits.T, k=1).max() >= 2:
            split_mothers += 1
    return dict(mothers=mothers, split_mothers=split_mothers)


def comparison(left, right):
    if [r["key"] for r in left] != [r["key"] for r in right]:
        raise ValueError("unequal mother keys")
    rng = np.random.default_rng(20261120)
    idx = rng.integers(0, len(left), (5000,len(left)))
    def interval(field, denominator, event=False):
        diff = np.array([int(b["outcome"] == field)-int(a["outcome"] == field) if event else b[field]-a[field]
                         for a,b in zip(left,right)])
        den = np.array([int(r["outcome"] is not None) if event else r[denominator] for r in left])
        if den.sum()==0:
            return None
        ds = den[idx].sum(1)
        samples = diff[idx].sum(1)[ds>0] / ds[ds>0]
        return dict(delta=float(diff.sum()/den.sum()),ci95=np.quantile(samples,[.025,.975]).tolist())
    return dict(candidate=interval("C","V"),kept=interval("G","V"),
                recovery=interval("correct",None,True), wrong_neighbor=interval("wrong_neighbor",None,True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("challenge",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    raw={a:json.loads((args.out/a/"test.json").read_text()) for a in ARMS}
    paired={}
    for a,b in (("pixel","f"),("f","f+h"),("f","f+q"),("f+h","f+q")):
        paired[b+" minus "+a]={}
        for group in ("all","natural","visible","merged"):
            first=[r for r in raw[a]["rows"] if group=="all" or r["group"]==group]
            second=[r for r in raw[b]["rows"] if group=="all" or r["group"]==group]
            paired[b+" minus "+a][group]=comparison(first,second)
    parts={}
    records = json.loads((args.out/"data/test/manifest.json").read_text())
    for arm,data in raw.items():
        rows=data["rows"]
        parts[arm]=dict(single_line_splits=single_line_splits(args.out, arm, records, data["best"]["threshold"]),
                        by_count={n:aggregate([r for r in rows if r["count"]==n]) for n in range(5)},
                        by_group={g:aggregate([r for r in rows if r["group"]==g])
                                  for g in sorted({r["group"] for r in rows})})
    save_json(args.out/"paired-test.json",dict(parts=parts,paired=paired))
    manifest=args.challenge/"manifest.json"
    assert digest(manifest)=="5218155e31efd95aef40c60c4c609af1af3e364b029b06aad36295d08c4bbd06"
    matched=[r for r in json.loads(manifest.read_text())["rows"] if r["same_bin_frames"]]
    rows=[r for r in matched if 53<=r["parameters"]["center_hz"]<=262]
    with ProcessPoolExecutor(4) as pool:
        cases=list(pool.map(prepare_challenge,[args.challenge]*len(rows),rows))
    samples=[dict(mixture=v["mixture"][:1]) for c in cases for v in c["conditions"]]
    arms={}
    for arm, data in raw.items():
        model=build(arm)
        best=data["best"]
        path=args.out/arm/f'step-{best["step"]}.pt'
        assert digest(path)==best["checkpoint_sha256"]
        model.load_state_dict(torch.load(path,map_location="cpu")["weights"])
        evaluated=[decode(p,best["threshold"]) for p in predict(model,samples)]
        arms[arm]=dict(rows=[score_one(c,evaluated[i*3:i*3+3]) for i,c in enumerate(cases)])
    save_json(args.out/"matched-challenge.json",dict(all_matched=len(matched),in_band=len(rows),
              directions=dict(Counter(c["direction"] for c in cases)),arms=arms,paired_hq=summarize(arms)))


if __name__=="__main__":
    main()
