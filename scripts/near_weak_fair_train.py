"""Continue the two native detectors on the audited A batches and phase boundaries."""

import argparse
from collections import defaultdict
import fcntl
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate

from scripts import single_band_fldnet_baseline as fld
from scripts.audit_single_band_scale_development import publish, sha
from scripts.near_weak_fair_inputs import (
    ARMS, BATCH, INDEX_ORDER, INITIAL_UPDATES, PHASES, PHASE_UPDATES, PRIMARY, PROTOCOL, SEED,
    START_HEADS, TOTAL_UPDATES, original_arm, original_protocol, phase_order, read,
    reference_batches, row_bytes, self_state,
)
from scripts.single_band_scale_train import checkpoint, gpu_batch, gpu_utilization


FIELDS = ("mixture", "activity", "f_hz", "position_valid", "native_background_unknown")
EPOCH_STEPS = 1272


def fldnet_item(sample):
    keep = np.asarray(sample["activity"])
    n = len(keep)
    if not 0<=n<=9 or keep.shape!=(n,256):
        raise ValueError("expected 0–9 sources on 256 frames")
    item = {k:torch.as_tensor(sample[k]) for k in ("mixture","valid","native_background_unknown")}
    item["present"] = torch.from_numpy(np.arange(9)<n)
    for name in ("activity","f_hz","position_valid"):
        item[name] = torch.from_numpy(np.pad(sample[name],((0,9-n),(0,0))))
    return item


class MatchedViews(Dataset):
    def __init__(self, rows, arm):
        self.rows, self.arm = rows, arm

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        view = row["view"]
        path = Path(row["directory"])/view["file"]
        payload = path.read_bytes()
        if sha256(payload).hexdigest()!=view["sha256"]:
            raise ValueError(f"frozen view changed: {path}")
        names = (*FIELDS,"valid") if self.arm=="fldnet" else FIELDS
        with np.load(BytesIO(payload),allow_pickle=False) as z:
            sample = {k:z[k] for k in names}
        n = len(sample["activity"])
        if (not 0<=n<=9 or sample["mixture"].shape!=(1,256,256)
                or any(sample[k].shape!=(n,256) for k in ("activity","f_hz","position_valid"))):
            raise ValueError(f"unexpected frozen source or spectrum shape: {path}")
        if self.arm=="mdl":
            from scripts import single_band_mdl_baseline as mdl

            item = torch.from_numpy(mdl.image(sample)), mdl.targets(sample,"cpu")
        else:
            item = fldnet_item(sample)
        return i, row_bytes(row["key"],view), item


def collate(samples):
    ids, evidence, views = zip(*samples)
    if isinstance(views[0],tuple):
        x, labels = zip(*views)
        value = torch.stack(x), labels
    else:
        value = default_collate(views)
    return list(ids), evidence, value


def mother_weights(pairs):
    selected = [j>=0 for _,j in pairs]
    if not any(selected):
        return None
    return [(.5 if p else 1.) for p in selected] + [.5 for p in selected if p]


def weighted_fld_parts(logits, target, known, weights):
    raw = F.binary_cross_entropy_with_logits(logits.float(),target.float(),reduction="none")
    masked = known * weights[:,None,None]
    bce = (raw*masked).sum()/masked.sum().clamp_min(1.)
    has_structure = (target & known).flatten(1).any(1)
    terms = [fld.local_structure_loss(l[None],t[None],k[None]) if ok else l.float().sum()*0
             for l,t,k,ok in zip(logits,target,known,has_structure.tolist())]
    struct = (torch.stack(terms)*weights).sum()/(weights*has_structure).sum().clamp_min(.5)
    return bce, struct


def fld_update(model, optim, scaler, batch, weights):
    model.train()
    if weights is None:
        loss, ok, bce, local, positive, known = fld.step(model,optim,scaler,batch)
    else:
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            logits = model(batch["mixture"])["pixel_logits"][:,0]
        target, mask = fld.binary_targets(batch)
        b, l = weighted_fld_parts(logits,target,mask,logits.new_tensor(weights,dtype=torch.float32))
        value = b + .3*l
        if not torch.isfinite(value):
            raise ValueError("nonfinite weighted FLDNet loss")
        scaler.scale(value).backward()
        before = scaler.get_scale()
        scaler.step(optim)
        scaler.update()
        loss, ok, bce, local = float(value.detach()), scaler.get_scale()>=before, float(b.detach()), float(l.detach())
        positive, known = int(target.sum()), int(mask.sum())
    return dict(loss=loss,bce=bce,local=local,positive=positive,known=known),ok


def build(arm, lock):
    if arm=="fldnet":
        model = fld.build()
    else:
        from scripts import single_band_mdl_baseline as mdl

        identity = lock["controls"][arm]["identity"]
        assert sha(Path(mdl.__file__))==identity["code"] and sha(mdl.CONFIG)==identity["mdl_config"]
        for name, expected in identity["mdl_source"].items():
            assert sha(mdl.QUERY_ROOT/"src/query3d/baselines/multiple_deeplofargram"/name)==expected
        model = mdl.build()
    return model


def optimizer(arm, model):
    if arm=="fldnet":
        return fld.optimizer(model)
    return torch.optim.Adam(model.parameters(),lr=1.e-5), None


def read_checkpoint(path, identity, protocol):
    c = self_state(path,path.with_suffix(".pt.sha256").read_text().strip())
    update = int(path.stem.split("-")[-1])
    assert c["identity"]==identity and c["update"]==update and INITIAL_UPDATES<update<=TOTAL_UPDATES
    count = (update-INITIAL_UPDATES-1)%PHASE_UPDATES+1
    phase = (update-INITIAL_UPDATES-1)//PHASE_UPDATES+1
    _, _, integer = digests(protocol["unique"],phase_order(protocol,phase),count)
    assert c["stream"]==integer.hexdigest() and len(c["history"])==count
    return c


def latest(directory, identity, protocol, predecessor=None):
    files = sorted(directory.glob("step-*.pt"),key=lambda p:int(p.stem.split("-")[-1]))
    if not files:
        return None
    path = files[-1]
    accepted = predecessor[1] if predecessor is not None and path==predecessor[0] else identity
    return read_checkpoint(path,accepted,protocol)


def digests(unique, order, checkpoint_steps):
    n = checkpoint_steps*BATCH
    primary, secondary, integer = sha256(), sha256(), sha256()
    for i,j in order[:n]:
        view = unique[i]
        primary.update(row_bytes(view["key"],view["view"]))
        if j>=0:
            auxiliary = unique[j]
            secondary.update(row_bytes(auxiliary["key"],auxiliary["view"]))
    integer.update(np.asarray(order[:n],dtype="<i4").tobytes())
    return primary,secondary,integer


def train_phase(node, directory, protocol, identity, arm, phase, model, saved, workers):
    order = phase_order(protocol,phase)
    begin = INITIAL_UPDATES+(phase-1)*PHASE_UPDATES
    torch.manual_seed(SEED)
    optim, scaler = optimizer(arm,model)
    offset, past, waits, history, retries = 0, 0., 0., [], 0
    if saved is not None:
        offset = saved["update"]-begin
        assert 0<offset<PHASE_UPDATES
        optim.load_state_dict(saved["optimizer"])
        if scaler is not None:
            scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        offset, past, waits, history, retries = (offset,saved["seconds"],saved["waits"],saved["history"],saved["retries"])
    primary, secondary, integer = digests(protocol["unique"],order,offset)
    batches = list(reference_batches(order[offset*BATCH:]))
    data = MatchedViews(protocol["unique"],arm)
    loader = iter(DataLoader(data,batch_sampler=batches,collate_fn=collate,num_workers=workers,
                            pin_memory=True,prefetch_factor=2 if workers else None,
                            generator=torch.Generator().manual_seed(SEED+offset)))
    if arm=="mdl":
        from scripts import single_band_mdl_train as mdl
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    phase_receipt = None
    for local, expected in enumerate(batches,offset+1):
        wait = time.monotonic()
        consumed, evidence, batch = next(loader)
        waits += time.monotonic()-wait
        assert consumed==expected and len(consumed)==len(evidence)
        pairs = order[(local-1)*BATCH:local*BATCH]
        weights = mother_weights(pairs)
        if arm=="mdl":
            values = mdl.step(model,optim,*batch,view_weights=weights)
        else:
            moved = gpu_batch(batch)
            for _ in range(8):
                values,ok = fld_update(model,optim,scaler,moved,weights)
                if ok:
                    break
                retries += 1
            else:
                raise ValueError("persistent FLDNet AMP overflow")
        for digest, lines in ((primary,evidence[:BATCH]),(secondary,evidence[BATCH:])):
            for line in lines:
                digest.update(line)
        integer.update(np.asarray(pairs,dtype="<i4").tobytes())
        history.append(values["loss"])
        if local in (offset+1,8) or local % 100==0:
            elapsed = time.monotonic()-t0
            print(arm,"phase",phase,"update",begin+local,"seconds",round(elapsed+past,2),
                  "updates_per_s",round((local-offset)/elapsed,3),"waits",round(waits,2),
                  "peak_MiB",round(torch.cuda.max_memory_reserved()/2**20,1),values,gpu_utilization(),flush=True)
        if (phase==1 and local==8) or local % EPOCH_STEPS==0:
            elapsed = time.monotonic()-t0+past
            aux = sum(j>=0 for _,j in order[:local*BATCH])
            if local==PHASE_UPDATES:
                assert primary.hexdigest()==PRIMARY
                assert aux==(0 if phase==1 else 376)
                if phase>1:
                    assert integer.hexdigest()==INDEX_ORDER
                phase_receipt = dict(phase=phase,updates=local,terminal_update=begin+local,main_views=local*BATCH,
                     additional_views=aux,primary_stream=primary.hexdigest(),auxiliary_stream=secondary.hexdigest(),
                     index_sha256=integer.hexdigest(),seconds=elapsed,data_wait_seconds=waits,
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(),amp_retries=retries,
                     loss_first100=float(np.mean(history[:100])),loss_last100=float(np.mean(history[-100:])))
            checkpoint(directory,dict(update=begin+local,identity=identity,stream=integer.hexdigest(),
                weights=model.state_dict(),optimizer=optim.state_dict(),scaler=scaler.state_dict() if scaler else None,
                history=history,retries=retries,seconds=elapsed,waits=waits,phase_receipt=phase_receipt,
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
    assert phase_receipt is not None
    publish(directory/f"phase-{phase}.json",phase_receipt)


def train(node, out, arm, workers, memory_fraction, *, resume_from=None):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    lock_path = out/"input-lock.json"
    lock = read(lock_path)
    short = read(out/f"short-{arm}.json")
    assert short["head"]==START_HEADS[arm] and short["updates"]==2400
    assert lock["protocol"]==sha(original_protocol(node))==PROTOCOL
    protocol = read(original_protocol(node))
    directory = (out/arm).resolve()
    directory.mkdir(exist_ok=True)
    with (directory/".lock").open("a") as exclusive:
        fcntl.flock(exclusive,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory/"training.json").exists():
            raise FileExistsError("matched training already finished")
        model = build(arm,lock)
        opt = dict(name="AdamW",lr=1e-4,mixed_precision="fp16") if arm=="fldnet" else dict(name="Adam",lr=1e-5,microbatch=2)
        identity = dict(arm=arm,control=sha(lock_path),start=START_HEADS[arm],prefix=lock["controls"][arm]["order"],
            protocol=PROTOCOL,seed=SEED,batch=BATCH,optimizer=opt,params=sum(p.numel() for p in model.parameters() if p.requires_grad),
            source=sha(Path(__file__)),torch=torch.__version__,cuda=torch.version.cuda)
        identity_path = directory/"identity.json"
        predecessor = None
        if resume_from is not None:
            resume_from = resume_from.resolve()
            previous = read(identity_path)
            assert resume_from.parent==directory and previous["source"]!=identity["source"]
            assert previous=={**identity,"source":previous["source"]}
            boundary = read_checkpoint(resume_from,previous,protocol)
            assert (boundary["update"]-INITIAL_UPDATES)%PHASE_UPDATES==0
            receipt = boundary["phase_receipt"]
            assert receipt is not None and receipt["terminal_update"]==boundary["update"]
            identity["resumed_from"] = dict(update=boundary["update"],source=previous["source"],
                checkpoint=resume_from.with_suffix(".pt.sha256").read_text().strip())
            identity_path = directory/"identity-resumed.json"
            predecessor = (resume_from,previous)
        publish(identity_path,identity)
        state = latest(directory,identity,protocol,predecessor)
        # A checkpoint is also the transaction receipt for a completed phase.
        done = (state["update"]-INITIAL_UPDATES) if state else 0
        if state and state["phase_receipt"] is not None:
            receipt = state["phase_receipt"]
            publish(directory/f"phase-{receipt['phase']}.json",receipt)
        if state is None:
            state = self_state(original_arm(node,arm)/"step-2400.pt",START_HEADS[arm])
        model.load_state_dict(state["weights"])
        print("locked continuation",arm,"start update",INITIAL_UPDATES+done,"parameters",identity["params"],flush=True)
        for phase in range(done//PHASE_UPDATES+1,PHASES+1):
            saved = state if done%PHASE_UPDATES and phase==done//PHASE_UPDATES+1 else None
            train_phase(node,directory,protocol,identity,arm,phase,model,saved,workers)
        phases = [read(directory/f"phase-{phase}.json") for phase in range(1,PHASES+1)]
        totals = dict(steps=INITIAL_UPDATES+sum(p["updates"] for p in phases),
                      primary=INITIAL_UPDATES*BATCH+sum(p["main_views"] for p in phases),
                      auxiliary=sum(p["additional_views"] for p in phases))
        assert totals==lock["totals"]
        final = directory/f"step-{TOTAL_UPDATES}.pt"
        head = final.with_suffix(".pt.sha256").read_text().strip()
        assert sha(final)==head
        publish(directory/"training.json",dict(identity=identity,stages=phases,totals=totals,
            head=head,continuation_seconds=sum(p["seconds"] for p in phases)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("arm",choices=ARMS)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--memory-fraction",type=float,default=.65)
    parser.add_argument("--resume-from",type=Path,help="Accept this verified phase boundary from the previous source version")
    args = parser.parse_args()
    train(args.node,args.out,args.arm,args.workers,args.memory_fraction,resume_from=args.resume_from)


if __name__=="__main__":
    main()
