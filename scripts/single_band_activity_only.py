"""Fit and validate only the activity rows of the original f+H readout."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from scripts import single_band_frame_detection as frames
from scripts import single_band_scale_evaluate as formal
from scripts import single_band_scale_train as train
from scripts.single_band_four_arms import optimizer
from src.model.weak_line_single_band import BAND_START_HZ


def activity_supervision(hz, batch):
    truth = batch["f_hz"].float()
    anchors = batch["anchor"]
    anchored = anchors.any(-1)
    cost = ((hz[:, :, None] - truth[:, None]).abs() * anchors[:, None]).sum(-1)
    orders = []
    for distances, present in zip(cost.cpu().numpy(), anchored.cpu().numpy()):
        sources = np.flatnonzero(present)
        slots, columns = linear_sum_assignment(distances[:, sources])
        order = np.empty(hz.shape[1], dtype=int)
        order[sources[columns]] = slots
        order[~present] = np.setdiff1d(np.arange(hz.shape[1]), slots)
        orders.append(order)
    order = torch.as_tensor(np.stack(orders), device=hz.device)
    complete = (anchored == batch["present"]).all(-1) & ~batch["native_background_unknown"]
    activity = batch["activity"]
    mask = (anchored | complete[:, None]).unsqueeze(-1).expand_as(activity)
    isolated = complete & (batch["present"].sum(-1) == 1)
    extra_positive = isolated[:, None, None] & mask & activity
    return order, activity, mask, extra_positive


def activity_loss(logits, order, activity, mask, extra_positive):
    by_source = logits[torch.arange(len(order), device=logits.device)[:, None], order]
    loss = F.binary_cross_entropy_with_logits(by_source, activity.float(), reduction="none")
    return ((loss * mask).sum() + (loss * extra_positive).sum()) / mask.sum().clamp_min(1)


def activity_head(readout):
    if readout.out_channels != 12 or readout.kernel_size != (1,1):
        raise ValueError("expected the original four-slot f+H readout")
    head = nn.Conv2d(readout.in_channels, 4, 1, device=readout.weight.device)
    with torch.no_grad():
        head.weight.copy_(readout.weight[4:8])
        head.bias.copy_(readout.bias[4:8])
    return head


def merged_readout(readout, head):
    weight = torch.cat((readout.weight[:4],head.weight,readout.weight[8:]))
    bias = torch.cat((readout.bias[:4],head.bias,readout.bias[8:]))
    return weight,bias


def forward_activity(model,head,mixture):
    with torch.no_grad():
        x = model.backbone(mixture, return_decoder_features=True)["decoder_features"]
        location = model.readout(x).float()[:, :4]
        distribution = location.softmax(-1)
        grid = torch.arange(256, device=x.device) + BAND_START_HZ
        hz = (distribution * grid).sum(-1)
    weight,bias = merged_readout(model.readout,head)
    local_activity = F.conv2d(x,weight,bias).float()[:,4:8]
    return hz,(distribution * local_activity).sum(-1)


def frozen_parameters_equal(original, fitted):
    if original.keys() != fitted.keys():
        return False
    for name, value in original.items():
        other = fitted[name]
        if name in ("readout.weight","readout.bias"):
            if not torch.equal(value[:4],other[:4]) or not torch.equal(value[8:],other[8:]):
                return False
        elif not torch.equal(value,other):
            return False
    return True


def fit(run,out):
    root = out.parent
    validation = frames.paper.read(root/"validation.json")
    if not validation["should_train"] or frames.paper.read(root/"variant-decision.json")["passes"]:
        raise ValueError("the original comparison and failed full-model variant must precede this test")
    directory = out/"arm"
    directory.mkdir(exist_ok=False)
    records, identity = train.checked_data(run)
    ordered = train.schedule(records)
    original_training = frames.paper.read(run/"arms/f+h/training.json")
    assert len(ordered) == train.UPDATES * train.BATCH and validation["manifest_sha256"] == identity["validation"]
    weights, base_sha = formal.checked_checkpoint(run,"f+h",2400)
    assert base_sha == validation["weights_sha256"]["fh"]
    model = formal.build("f+h").requires_grad_(False).eval()
    model.load_state_dict(weights)
    head = activity_head(model.readout)
    opt,scaler = optimizer(head)
    loader = DataLoader(train.FrozenViews(run/"data/train",records,ordered),batch_size=train.BATCH,
                        shuffle=False,num_workers=4,pin_memory=True,prefetch_factor=2,
                        generator=torch.Generator().manual_seed(train.SEED))
    losses, waits = [], []
    stream = bytes(32).hex()
    start = monotonic()
    unique_extra = 0
    torch.cuda.reset_peak_memory_stats()
    iterator = iter(loader)
    for update in range(1,train.UPDATES+1):
        waiting = monotonic()
        batch = train.gpu_batch(next(iterator))
        waits.append(monotonic()-waiting)
        for _ in range(8):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                hz, logits = forward_activity(model,head,batch["mixture"])
                if update == 1:
                    with torch.no_grad():
                        original = model(batch["mixture"])
                    if not torch.equal(hz,original["f_hz"]) or not torch.equal(logits,original["activity_logits"]):
                        raise ValueError("activity-only initialization differs from original f+H")
            order,activity,mask,extra = activity_supervision(hz,batch)
            loss = activity_loss(logits,order,activity,mask,extra)
            if not torch.isfinite(loss):
                raise ValueError("non-finite activity loss")
            scaler.scale(loss).backward()
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= before:
                break
        else:
            raise ValueError("activity AMP repeatedly skipped the same update")
        losses.append(float(loss.detach()))
        unique_extra += int(extra.sum())
        offset = (update-1)*train.BATCH
        stream = train.extend_stream(stream,records,ordered[offset:offset+train.BATCH])
        if update == 1 or update % 100 == 0:
            print("update",update,"loss",losses[-1],"extra_positive",int(extra.sum()),
                  "seconds",round(monotonic()-start,2),flush=True)
        if update % train.CHECKPOINT_EVERY == 0:
            train.checkpoint(directory,dict(update=update,stream=stream,base_checkpoint_sha256=base_sha,
                weights=head.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),losses=losses))
    assert stream == original_training["stream"]
    state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
    weight,bias = merged_readout(model.readout,head)
    state["readout.weight"],state["readout.bias"] = weight.detach().cpu(),bias.detach().cpu()
    assert frozen_parameters_equal(weights,state)
    changed = [k for k in state if not torch.equal(weights[k],state[k])]
    if not changed or set(changed) - {"readout.weight","readout.bias"}:
        raise ValueError("unexpected set of changed parameters")
    model_path = directory/"fitted.pt"
    temporary = model_path.with_suffix(".tmp")
    torch.save({"weights":state,"base_checkpoint_sha256":base_sha,"stream":stream,"update":train.UPDATES},temporary)
    temporary.rename(model_path)
    elapsed = monotonic()-start
    train.publish_json(out/"training.json",dict(update=train.UPDATES,stream=stream,
        base_checkpoint_sha256=base_sha,fitted_sha256=frames.paper.sha(model_path),
        source_sha256=frames.paper.sha(Path(__file__)),validation_sha256=frames.paper.sha(root/"validation.json"),
        identity=identity,extra_positive_frames=unique_extra,trainable_parameters=sum(x.numel() for x in head.parameters()),
        changed_state_arrays=changed,frozen_tensors_equal=True,seconds=elapsed,views_per_s=len(ordered)/elapsed,
        data_wait_s=sum(waits),peak_reserved_bytes=torch.cuda.max_memory_reserved()))


def score(run,out,role):
    root = out.parent
    validation = frames.paper.read(root/"validation.json")
    training = frames.paper.read(out/"training.json")
    model_path = out/"arm/fitted.pt"
    if (frames.paper.sha(model_path) != training["fitted_sha256"]
           or frames.paper.sha(root/"validation.json") != training["validation_sha256"]):
        raise ValueError("the activity-only weight or paired validation lock changed")
    if role == "test":
        decision = frames.paper.read(out/"validation.json")
        if not decision["passes"] or decision["weights_sha256"] != training["fitted_sha256"]:
            raise ValueError("test requires an approved validation result")
    records,samples,digest = frames.read_labels(run,role)
    if digest != training["identity"][role]:
        raise ValueError("data differs from the frozen training protocol")
    if role == "validation":
        old_path = (run.parent/"weak-line-paper-mdl-full-20261121a"
                    /"comparison-fh-activity-20261121a/validation-candidates.npz")
        original = validation["fh"]
        original_scores = validation["fh_per_mother"]
    else:
        old_path = run/"arms/f+h/test-candidates"
    old = frames.read_candidates(old_path,records)
    cache = out/(role+"-candidates.npz")
    receipt = out/(role+"-cache.json")
    cache_identity = dict(weights_sha256=training["fitted_sha256"],manifest_sha256=digest)
    if cache.is_file():
        if frames.paper.read(receipt) != dict(cache_identity,cache_sha256=frames.paper.sha(cache)):
            raise ValueError("existing activity cache differs from the locked model or inputs")
        predictions = frames.read_candidates(cache,records)
    else:
        model = formal.build("f+h")
        payload = torch.load(model_path,map_location="cpu")
        assert payload["base_checkpoint_sha256"] == validation["weights_sha256"]["fh"] and payload["stream"] == training["stream"]
        model.load_state_dict(payload["weights"])
        data = run/"data"/role
        predictions = []
        for i in range(0,len(records),256):
            inputs = [{"mixture":frames.load_arrays(data/r["views"][0]["file"],("mixture",))[0]}
                      for r in records[i:i+256]]
            predictions.extend((hz,p) for hz,p,_ in formal.predict(model,inputs))
            print(role,"candidate views",len(predictions),flush=True)
    before = np.stack([f for f,_ in old])
    after = np.stack([f for f,_ in predictions])
    exact = dict(values=before.size,mismatches=int(np.count_nonzero(before!=after)),
                 max_absolute_error_hz=float(np.abs(before-after).max()),manifest_sha256=digest)
    train.publish_json(out/(role+"-frequency.json"),exact)
    if exact["mismatches"]:
        raise ValueError("activity-only model changed a frozen frequency candidate")
    if not cache.exists():
        temporary = cache.with_suffix(".tmp")
        with temporary.open("xb") as f:
            np.savez_compressed(f, keys=[r["key"] for r in records],hz=after,
                                prob=np.stack([p for _,p in predictions]))
        train.publish_json(receipt,dict(cache_identity,cache_sha256=frames.paper.sha(temporary)))
        temporary.rename(cache)
    cap = validation["fp_budget_count"]
    if role == "validation":
        candidate,scores = frames.evaluate(records,samples,predictions,cap=cap)
    else:
        original,original_scores = frames.evaluate(records,samples,old,threshold=validation["fh"]["threshold"])
        candidate,scores = frames.evaluate(records,samples,predictions,threshold=decision["candidate"]["threshold"])
    checks = dict(budget=candidate["overall"]["fp"]<=cap,
                  isolated=candidate["isolated"]["hit"]>original["isolated"]["hit"],
                  isolated_duplicates=candidate["isolated"]["duplicates"]<=original["isolated"]["duplicates"],
                  overall_duplicates=candidate["overall"]["duplicates"]<=original["overall"]["duplicates"],
                  overall=candidate["overall"]["hit"]>=original["overall"]["hit"],
                  near_synthetic=candidate["near_synthetic"]["hit"]>=original["near_synthetic"]["hit"],
                  near_real=candidate["near_real"]["hit"]>=original["near_real"]["hit"])
    train.publish_json(out/(role+".json"),dict(weights_sha256=training["fitted_sha256"],frequency=exact,
        fp_budget_count=cap,fp_budget_per_1000=validation["fp_budget_per_1000"],original=original,
        candidate=candidate,delta=frames.paired(records,original_scores,scores),checks=checks,passes=all(checks.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","validation","test"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "train":
        fit(args.run,args.out)
    else:
        score(args.run,args.out,args.stage)


if __name__ == "__main__":
    main()
