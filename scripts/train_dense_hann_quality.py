"""Run the original 2,400 batches through a detached location-quality head."""

import argparse
from pathlib import Path
from time import monotonic

import torch
from torch import nn
from torch.utils.data import DataLoader

from scripts.audit_single_band_scale_development import sha
from scripts.single_band_dense_evaluate import checked_weights
from scripts.single_band_four_arms import build, optimizer
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_train import (
    BATCH, SEED, UPDATES, FrozenViews, checkpoint, extend_stream, gpu_batch, gpu_utilization,
    publish_json, schedule, verified_manifest,
)
from src.model.dense_hann_location_quality import quality_loss, quality_targets
from src.model.single_band_dense_hann import DENSE_HANN, dense_hann_candidates


def load_detector(job):
    lock_path = job/"validation.json"
    lock = read(lock_path)
    receipt = read(job/"arms"/DENSE_HANN/"training.json")
    weights_sha,weights = checked_weights(job,DENSE_HANN,receipt)
    if (lock["arms"][DENSE_HANN]["checkpoint_sha256"]!=weights_sha
            or lock["training_stream"]!=receipt["stream"]
            or lock["manifest_sha256"]!=receipt["identity"]["validation"]):
        raise ValueError("base checkpoint differs from its frozen operating point")
    model = build(DENSE_HANN).eval().requires_grad_(False)
    model.load_state_dict(weights)
    return model,lock,receipt,weights_sha


def train(data,job,out,workers,*,threshold=None,target_fn=quality_targets):
    if (out/"training.json").exists() or list(out.glob("step-*.pt")):
        raise FileExistsError("quality experiment already started")
    model,lock,source,weights_sha = load_detector(job)
    if threshold is None:
        threshold = lock["arms"][DENSE_HANN]["threshold"]
    split = data/"data/train"
    rows,manifest = verified_manifest(split)
    ordered = schedule(rows)
    if (manifest!=source["identity"]["train"] or len(ordered)!=BATCH*UPDATES
            or (source["seed"],source["batch"],source["updates"])!=(SEED,BATCH,UPDATES)):
        raise ValueError("quality training inputs differ from the original schedule")
    loader = DataLoader(FrozenViews(split,rows,ordered,dense=True),batch_size=BATCH,shuffle=False,
                        num_workers=workers,pin_memory=True,prefetch_factor=2 if workers else None,
                        generator=torch.Generator().manual_seed(SEED))
    torch.manual_seed(SEED)
    head=nn.Conv2d(model.backbone.decoder.out_channels,1,1).cuda()
    optim,scaler=optimizer(head)
    start=monotonic()
    stream=bytes(32).hex()
    counters=dict(batches=0,updates=0,positive=0,zero=0,empty=0)
    mothers=set()
    samples=[]
    losses=[]
    identity=dict(base_checkpoint_sha256=weights_sha,validation_sha256=sha(job/"validation.json"),
                  train_manifest_sha256=manifest,seed=SEED,batch=BATCH,planned_batches=UPDATES,threshold=threshold)
    if target_fn is not quality_targets:
        identity["objective"] = target_fn.__name__
    waiting=0.
    iterator=iter(loader)
    torch.cuda.reset_peak_memory_stats()
    for step in range(1,UPDATES+1):
        t=monotonic()
        batch=gpu_batch(next(iterator))
        waiting+=monotonic()-t
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
            detector=model(batch["mixture"],return_features=True)
        hz,p=dense_hann_candidates(detector)
        if step==1:
            probe=batch["mixture"].clone()
            probe_outputs=(hz.clone(),p.clone())
        target,valid,*audit=target_fn(hz.transpose(1,2),p.transpose(1,2),batch,threshold)
        extra=audit[0] if audit else {}
        counts=torch.stack(((valid & (target>0)).sum(),(valid & (target==0)).sum(),*extra.values())).cpu()
        npos,nzero,*values=map(int,counts)
        for key,value in zip(extra,values):
            counters[key]=counters.get(key,0)+value
        counters["batches"]+=1
        counters["positive"]+=npos
        counters["zero"]+=nzero
        view_refs=ordered[(step-1)*BATCH:step*BATCH]
        stream=extend_stream(stream,rows,view_refs)
        if npos+nzero:
            for (index,_),used in zip(view_refs,valid.flatten(1).any(1).cpu().tolist()):
                if used:
                    mothers.add(rows[index]["key"])
            for _ in range(8):
                optim.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.float16):
                    logits=head(detector["decoder_features"].detach())[:,0].float()
                loss=quality_loss(logits,target,valid)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite quality loss")
                scale=scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
                if scaler.get_scale()>=scale:
                    break
            else:
                raise RuntimeError("mixed precision repeatedly skipped a quality update")
            counters["updates"]+=1
            losses.append(float(loss.detach()))
        else:
            counters["empty"]+=1
        if step==1 or step%100==0:
            gpu=gpu_utilization()
            if gpu is not None:
                samples.append(gpu)
            print(step,counters,"loss",losses[-1] if losses else None,"elapsed",round(monotonic()-start,2),flush=True)
        if step in (1200,UPDATES):
            checkpoint(out,dict(update=step,identity=identity,stream=stream,weights=head.state_dict(),
                                optimizer=optim.state_dict(),scaler=scaler.state_dict(),counters=counters))
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
        after=dense_hann_candidates(model(probe))
    if not all(torch.equal(a,b) for a,b in zip(probe_outputs,after)):
        raise ValueError("frozen detector center/score changed during quality training")
    if stream!=source["stream"] or not counters["updates"]:
        raise ValueError("consumed training stream differs from the original run")
    elapsed=monotonic()-start
    publish_json(out/"training.json",dict(identity=identity,stream=stream,counts=counters,
            contributing_mothers=len(mothers),detector_probe_elements=probe_outputs[0].numel(),
            p_and_centers_bitwise_equal=True,trainable_parameters=sum(p.numel() for p in head.parameters()),
            mean_loss=sum(losses)/len(losses),elapsed_s=elapsed,data_wait_s=waiting,
            views_per_s=len(ordered)/elapsed,peak_reserved_bytes=torch.cuda.max_memory_reserved(),gpu_samples=samples))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","job","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    torch.set_num_threads(1)
    train(args.data,args.job,args.out,args.workers)


if __name__=="__main__":
    main()
