"""Matched smoke, training, validation selection and locked test for 0–4 tones."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import default_collate

from scripts.single_band_formal_data import digest
from src.metrics.single_band_stages import candidates, score
from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from src.model.single_band_dense_hann import DENSE_HANN, DenseHannReadout, dense_hann_loss
from src.model.single_band_tracks import ARMS, SingleBandTracks, single_band_loss, training_item


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(path)


def build(arm, device="cuda"):
    torch.manual_seed(42)
    cfg = OmegaConf.merge(
        OmegaConf.load("config/model/bi_eg_traj_lg.yaml"),
        OmegaConf.load("config/model/bi_eg_traj_lg_four_module_a2.yaml"),
    )
    assert cfg.pglg.input.input_mode == "raw_plus_equalized" and cfg.pglg.input.enable_ota_preprocess
    assert not cfg.pglg.input.raw_minmax
    backbone = BiEGTrajLGNet(cfg)
    if arm == DENSE_HANN:
        return DenseHannReadout(backbone).to(device)
    return SingleBandTracks(backbone, arm).to(device)


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def corpus(directory, training=False):
    manifest = directory / "manifest.json"
    assert digest(manifest) == (directory / "manifest.sha256").read_text()
    records = json.loads(manifest.read_text())
    data = []
    for row in records:
        items = []
        for view in row["views"]:
            path = directory / view["file"]
            assert digest(path) == view["sha256"]
            sample = load_npz(path)
            items.append(training_item(sample, row["request"]["p"]) if training else sample)
        data.append(items if training else items[0])
    return records, data


def batch(items):
    return {key: value.cuda() for key,value in default_collate(items).items()}


def step(model, opt, scaler, items, *, balance_isolated=False, paper_centers=False):
    model.train()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(items["mixture"])
    loss = (dense_hann_loss(out, items, paper_centers=paper_centers) if model.arm == DENSE_HANN
            else single_band_loss(out, items, model.arm, balance_isolated=balance_isolated))
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite loss")
    scaler.scale(loss).backward()
    previous = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    return float(loss.detach()), scaler.get_scale() >= previous


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True), torch.cuda.amp.GradScaler(init_scale=256.)


def smoke(out, source):
    plan = json.loads((source/"plan.json").read_text())
    events = {e["key"]:e for e in json.loads((source/"events.json").read_text())}
    rows, samples, items = [], [], []
    for count in (0,1,2,3,4,2,3,4):
        eligible = []
        for r in plan:
            p = r["p"]
            key = f'{p["root"]}_{p["index"]:02d}'
            if r["line_count"] == count and key not in [x["key"] for x in rows]:
                e = events[key]
                eligible.append((len(e.get("visible",[])),int(e.get("recovered_eligible",False)),key,r))
        _,_,key,r = max(eligible, key=lambda x:x[:3])
        rows.append(dict(key=key, request=r, event=events[key]))
        sample = load_npz(source/(key+".npz"))
        samples.append(sample)
        items.append(training_item(sample,r["p"]))
    minibatch = batch(items)
    result = {}
    for arm in ARMS:
        model = build(arm)
        opt,scaler = optimizer(model)
        loss, updated = step(model,opt,scaler,minibatch)
        assert updated
        model.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            outputs = model(minibatch["mixture"])
        result[arm] = dict(loss=loss, rows=[score(candidates(outputs,i),.5,s,r)
                                            for i,(s,r) in enumerate(zip(samples,rows))])
        del model,opt,scaler,outputs
    for s,r in zip(samples,rows):
        truth = s["f_hz"]
        if not r["event"].get("recovered_eligible") or not r["event"]["visible"]:
            continue
        confidence = np.ones_like(truth)
        def check(hz,prob):
            return score((hz,prob,False),.5,s,r)
        correct = check(truth,confidence)
        assert correct["C"] == correct["G"] == correct["V"] and correct["outcome"] == "correct"
        assert correct["false_tracks"] == 0
        rejected = check(truth,confidence*0)
        assert rejected["C"] == correct["V"] and rejected["G"] == 0 and rejected["outcome"] == "lost"
        absent = check(truth[:0],confidence[:0])
        assert absent["C"] == absent["G"] == 0
        swapped = truth.copy()
        swapped[:2, r["event"]["after"]] = truth[[1,0]][:,r["event"]["after"]]
        assert check(swapped,confidence)["outcome"] == "wrong_neighbor"
        result["oracle"] = dict(key=r["key"], correct=correct, gated=rejected)
        break
    assert "oracle" in result
    save_json(out/"smoke.json",result)


def train(out, arm):
    assert (out/"smoke.json").is_file()
    directory = out/arm
    directory.mkdir()
    rows, data = corpus(out/"data/train", training=True)
    model = build(arm)
    opt,scaler = optimizer(model)
    draw = np.random.default_rng(42)
    order = []
    visits = Counter()
    stream = hashlib.sha256()
    losses = []
    start = time.monotonic()
    for update in range(1,1201):
        if not order:
            order = draw.permutation(len(rows)).tolist()
        indices,order = order[:8],order[8:]
        assert len(indices)==8
        items=[]
        for i in indices:
            view = visits[i] % len(data[i])
            visits[i] += 1
            items.append(data[i][view])
            stream.update(rows[i]["views"][view]["sha256"].encode())
        mb = batch(items)
        for retry in range(8):
            loss,updated = step(model,opt,scaler,mb)
            if updated:
                break
        else:
            raise RuntimeError("AMP repeatedly skipped an update")
        losses.append(loss)
        if update==1 or update%50==0:
            print(arm,update,round(np.mean(losses[-50:]),4),round(time.monotonic()-start,1),flush=True)
        if update%300==0:
            tmp=directory/"checkpoint.tmp"
            torch.save(dict(arm=arm,update=update,weights=model.state_dict(),optimizer=opt.state_dict(),
                            scaler=scaler.state_dict(),stream=stream.hexdigest()),tmp)
            tmp.replace(directory/f"step-{update}.pt")
            save_json(directory/"training.json",dict(steps=update,stream=stream.hexdigest(),loss=losses,
                                                     seconds=time.monotonic()-start))


@torch.inference_mode()
def predict(model, samples):
    model.eval()
    result = []
    for start in range(0,len(samples),8):
        x=torch.as_tensor(np.stack([s["mixture"] for s in samples[start:start+8]])).cuda()
        with torch.autocast("cuda",dtype=torch.float16):
            outputs=model(x)
        result.extend(candidates(outputs,i) for i in range(len(x)))
    return result


def aggregate(rows):
    totals = {k:sum(r[k] for r in rows) for k in ("V","C","G","false_tracks","candidates",
                                                   "visible_candidates","duplicate_neighbor_frames")}
    totals["events"]=dict(Counter(r["outcome"] for r in rows if r["outcome"] is not None))
    totals["mothers"]=len(rows)
    return totals


def select(out, arm):
    records,samples=corpus(out/"data/validation")
    model=build(arm)
    best_key=None
    history=[]
    for update in (300,600,900,1200):
        ckpt=out/arm/f"step-{update}.pt"
        model.load_state_dict(torch.load(ckpt,map_location="cpu")["weights"])
        predictions=predict(model,samples)
        for threshold in np.arange(1,21)/20:
            rows=[]
            false=0
            for pred,sample,rec in zip(predictions,samples,records):
                row=score(pred,float(threshold),sample,rec)
                rows.append(row)
                false+=row["false_tracks"]
                if false>len(records)*.25:
                    break
            totals=aggregate(rows)
            history.append(dict(step=update,threshold=float(threshold),**totals))
            if false>len(records)*.25:
                continue
            key=(totals["G"],totals["events"].get("correct",0),-false,float(threshold),-update)
            if best_key is None or key>best_key:
                best_key=key
                best=dict(step=update,threshold=float(threshold),summary=totals,checkpoint_sha256=digest(ckpt))
        print(arm,"validation",update,flush=True)
    save_json(out/arm/"validation.json",history)
    save_json(out/arm/"best.json",best)


def test(out):
    bests={arm:json.loads((out/arm/"best.json").read_text()) for arm in ARMS}
    streams=[json.loads((out/arm/"training.json").read_text())["stream"] for arm in ARMS]
    assert len(set(streams))==1
    records,samples=corpus(out/"data/test")
    for arm,best in bests.items():
        model=build(arm)
        path=out/arm/f'step-{best["step"]}.pt'
        assert digest(path)==best["checkpoint_sha256"]
        model.load_state_dict(torch.load(path,map_location="cpu")["weights"])
        predictions=predict(model,samples)
        rows=[score(pred,best["threshold"],sample,rec) for pred,sample,rec in zip(predictions,samples,records)]
        directory=out/arm/"test-candidates"
        directory.mkdir(exist_ok=True)
        for rec,(hz,prob,_) in zip(records,predictions):
            np.savez_compressed(directory/(rec["key"]+".npz"),hz=hz,prob=prob)
        save_json(out/arm/"test.json",dict(best=best,summary=aggregate(rows),rows=rows))
        print(arm,aggregate(rows),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("smoke","train","select","test"))
    parser.add_argument("out",type=Path)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--smoke-source",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.stage=="smoke":
        smoke(args.out,args.smoke_source)
    elif args.stage=="train":
        train(args.out,args.arm)
    elif args.stage=="select":
        select(args.out,args.arm)
    else:
        test(args.out)


if __name__=="__main__":
    main()
