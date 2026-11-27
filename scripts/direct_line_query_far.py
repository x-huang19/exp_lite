"""Train and evaluate the ninth-round data substitution using the original A loop."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from scripts import direct_line_query_owner as owner
from scripts import single_band_crowding_replay as replay
from scripts.direct_line_query_far_data import ARM, CHALLENGE, COUNTS, CUT, VIEWS, paths, read
from scripts.audit_single_band_scale_development import publish, sha
from scripts.direct_line_query_owner_io import FrozenInputReader, bitwise_equal
from scripts.single_band_scale_evaluate import paired_interval
from src.model.direct_line_query_owner import losses_by_view


BATCH = owner.BATCH
CACHE_FILES = ("decoded.npy", "bands.npy")


class ReplacedBank:
    """Index original read-only feature rows and their in-order replacements."""

    def __init__(self, base, new, rows):
        if (base.shape[1:] != new.shape[1:] or base.dtype != new.dtype
                or len(new) != len(rows) or len(set(rows)) != len(rows)):
            raise ValueError("replacement bank must align to unique original rows")
        self.base, self.new = base, new
        self.new_index = np.full(len(base), -1, dtype=np.int32)
        self.new_index[rows] = np.arange(len(rows))

    def __getitem__(self, rows):
        indices = self.new_index[rows]
        if np.ndim(indices) == 0:
            return self.base[rows] if indices < 0 else self.new[indices]
        replaced = indices >= 0
        if not replaced.any():
            return self.base[rows]
        result = np.empty((len(indices), *self.base.shape[1:]), dtype=self.base.dtype)
        if (~replaced).any():
            result[~replaced] = self.base[np.asarray(rows)[~replaced]]
        result[replaced] = self.new[indices[replaced]]
        return result


def content_order(order, labels):
    result = hashlib.sha256()
    for start in range(0,len(order),BATCH):
        rows = order[start:start+BATCH]
        ids = [i for i,_ in rows] + [j for _,j in rows if j>=0]
        for i in ids:
            result.update((json.dumps(labels[i]["order_key"],separators=(",",":"))+"\n").encode())
    return result.hexdigest()


def file_id(path):
    st = path.stat()
    return dict(device=st.st_dev, inode=st.st_ino, size=st.st_size, modified_ns=st.st_mtime_ns)


def replacement_views(args):
    plan = read(args.out/"replacement-plan.json")
    accepted = read(args.out/"data-receipt.json")
    data = args.out/"data/train"
    assert accepted["passed"] and accepted["plan"]==sha(args.out/"replacement-plan.json")
    assert accepted["manifest"]==sha(data/"manifest.json")
    rows = read(data/"manifest.json")
    items = []
    assert len(rows)==len(plan["swaps"])==960
    for row, swap in zip(rows,plan["swaps"]):
        assert row["key"]==swap["new"]["key"] and row["request"]["p"]==swap["new"]["p"]
        for kind, view in zip(VIEWS,row["views"]):
            assert view["kind"]==kind
            items.append((swap["indices"][kind], dict(key=row["key"],directory=str(data),view=view),row["request"]))
    assert len({i for i,_,_ in items})==1920
    return items


def prepare(args, protocol, detector, model):
    original, labels = owner.training_data(SimpleNamespace(out=args.control_run))
    plan = read(args.out/"replacement-plan.json")
    assert plan["protocol"]==sha(args.ranking/"protocol.json")
    base = {name:file_id(args.control_run/name) for name in (*CACHE_FILES,"labels.pt")}
    before = owner.initial_validation(args,protocol,detector,model)
    ds = owner.ranking.datasets(args)
    items = replacement_views(args)
    recipe = {}
    for _, view, request in items:
        directory, key = view["directory"], view["key"]
        ds.params[Path(directory),view["view"]["file"]] = key, request["p"]
        recipe[directory,key] = request["group"]
    row_indices = [i for i,_,_ in items]
    retained = set(range(len(labels))).difference(row_indices)
    # A contiguous original batch preserves its original AMP feature extraction shape.
    assert len(retained)==16012
    reference = next(i for i in range(0,len(labels)-BATCH,BATCH)
                     if all(j in retained for j in range(i,i+BATCH)))
    reference_ids = list(range(reference,reference+BATCH))
    originals = [owner.ranking.get_view(ds,protocol["unique"][i])["mixture"] for i in reference_ids]
    got = owner.feature_pair(detector,torch.from_numpy(np.stack(originals)).cuda())
    for observed, bank in zip(got,original):
        np.testing.assert_array_equal(observed.cpu().numpy(), bank[reference_ids])
    work = args.out/"cache"
    work.mkdir(exist_ok=True)
    for name in (*CACHE_FILES,"labels.pt"):
        if (work/name).exists():
            raise FileExistsError(work/name)

    def load(batch):
        selected = [owner.labels_and_mixture(ds,recipe,v) for _,v,_ in batch]
        return selected, torch.from_numpy(np.stack([x["mixture"] for x in selected])).pin_memory()

    arrays = [np.lib.format.open_memmap(work/name,mode="w+",dtype=x.dtype,
              shape=(len(items),*x.shape[1:])) for name,x in zip(CACHE_FILES,original)]
    samples = []
    start = monotonic()
    groups = [items[j:j+BATCH] for j in range(0,len(items),BATCH)]
    for selected, host in owner.buffered(load,groups,workers=3,capacity=5):
        features = owner.feature_pair(detector,host.cuda(non_blocking=True))
        begin = len(samples)
        for bank, feature in zip(arrays,features):
            assert torch.isfinite(feature).all()
            value = feature.cpu().numpy()
            assert bank.dtype==value.dtype
            bank[begin:begin+len(selected)] = value
        for row in selected:
            del row["mixture"]
            samples.append(row)
        if len(samples) % 320==0:
            print("frozen replacement features",len(samples),"/",len(items),flush=True)
    assert len(samples)==1920
    for array in arrays:
        array.flush()
    torch.save(samples,work/"labels.pt")
    new_keys = set()
    for (i, view, _), sample in zip(items,samples):
        assert sample["order_key"] == [view["key"],view["view"]["kind"],view["view"]["sha256"]]
        assert not sample["audited_ref"].any() and not sample["audited_off"].any()
        assert not sample["common_anchors"].any()
        labels[i] = sample
        new_keys.add(view["key"])
    order = protocol["order"]
    assert len(new_keys)==960 and len({s["order_key"][0] for s in labels})==10176
    assert sum(labels[i]["order_key"][0] in new_keys for i,_ in order)==7680
    assert not any(labels[j]["order_key"][0] in new_keys for _,j in order if j>=0)
    assert base=={k:file_id(args.control_run/k) for k in base}
    publish(args.out/"input-receipt.json",dict(
        views=len(labels), replacement_indices=row_indices, new_files={k:sha(work/k) for k in (*CACHE_FILES,"labels.pt")},
        original_receipt=sha(args.control_run/"input-receipt.json"), original_files=base,
        plan=sha(args.out/"replacement-plan.json"), data=sha(args.out/"data-receipt.json"),
        original_reference_rows=reference_ids, initial_validation_keys=before,
        content_order=content_order(order,labels), selected_mothers=len(new_keys),
        extraction_seconds=monotonic()-start))


def cached_inputs(args, protocol):
    receipt = read(args.out/"input-receipt.json")
    assert receipt["original_receipt"]==sha(args.control_run/"input-receipt.json")
    assert receipt["data"]==sha(args.out/"data-receipt.json")
    assert receipt["plan"]==sha(args.out/"replacement-plan.json")
    assert receipt["original_files"]=={name:file_id(args.control_run/name) for name in (*CACHE_FILES,"labels.pt")}
    original_arrays, labels = owner.training_data(SimpleNamespace(out=args.control_run))
    cache = args.out/"cache"
    assert all(sha(cache/name)==value for name,value in receipt["new_files"].items())
    later = torch.load(cache/"labels.pt",map_location="cpu")
    indices = receipt["replacement_indices"]
    items = replacement_views(args)
    assert indices==[i for i,_,_ in items] and len(later)==len(indices)==1920
    unique = list(protocol["unique"])
    for (i, view, _), label in zip(items,later):
        assert label["order_key"]==[view["key"],view["view"]["kind"],view["view"]["sha256"]]
        unique[i] = view
        labels[i] = label
    mixed = [ReplacedBank(a,np.load(cache/name,mmap_mode="r"),indices)
             for a,name in zip(original_arrays,CACHE_FILES)]
    assert content_order(protocol["order"],labels)==receipt["content_order"]
    return dict(protocol,unique=unique), (mixed,labels)


def preflight(args, protocol, model, inputs):
    banks, labels = inputs
    order = protocol["order"]
    new = set(read(args.out/"input-receipt.json")["replacement_indices"])
    planned = next(order[i:i+BATCH] for i in range(0,len(order),BATCH)
                   if any(j>=0 for _,j in order[i:i+BATCH])
                   and any(j in new for j,_ in order[i:i+BATCH]))
    speed = read(args.control_run/"throughput.json")
    assert speed["comparison_bitwise"] and speed["selection"]=={"prefetch_workers":2,"cache_gib":0}
    publish(args.out/"throughput.json",speed)
    reader = FrozenInputReader(banks,labels,order)
    a = reader.synchronous(planned)
    b = next(reader.queued([planned],owner.buffered,workers=2))
    assert a[:2]==b[:2] and a[3].keys()==b[3].keys()
    assert all(bitwise_equal(a[3][k],b[3][k]) for k in a[3])
    assert all(bitwise_equal(x,y) for x,y in zip(a[4],b[4]))
    clock = monotonic()
    output = owner.forward(model,*b[4])
    basic, extra, frames = losses_by_view(output,b[3],False,score_aligned=False)
    assert extra is None and frames is None and len(basic)==5
    parts = owner.reduce_parts(basic,b[0])
    loss = sum(parts)
    assert torch.isfinite(loss)
    loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert sum(x.numel() for x in trainable)==530311
    assert all(p.grad is not None and p.grad.isfinite().all() for p in trainable)
    assert model.refine.weight.grad.count_nonzero()>0
    assert model.query.center.weight.grad.count_nonzero()>0
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    publish(args.out/"preflight.json",dict(gradient_finite=True,prefetch_bitwise=True,
            batch=planned,replaced=sum(i in new for i,_ in planned),auxiliary=len(b[0]),
            losses=[float(x.detach()) for x in parts],initial=owner.START,
            elapsed_ms=(monotonic()-clock)*1000,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
    print("preflight passed",b[1],"main/attached, finite parts",[float(x.detach()) for x in parts],flush=True)


def pinned_score(args):
    path = args.out/"source/round7_single_band_frame_detection.py"
    assert sha(path)==read(args.lock)["identity"]["score_source"]
    spec = importlib.util.spec_from_file_location("round7_frame_detection",path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    control = owner.control
    frame = control.frame
    try:
        control.frame = control.baseline.frame = evaluator
        control.score(SimpleNamespace(**dict(vars(args),out=args.out/ARM,
                                              source_report=True,num_queries=32,expanded=True)))
    finally:
        control.frame = control.baseline.frame = frame


def validation(args, protocol):
    root = args.out/ARM
    if not (root/"result.json").exists():
        pinned_score(args)
    split, records, keys = owner.context.lock_validation(args,protocol)
    result, hz, keep, rows = owner.switch.checked_query(root,keys,protocol["validation"])
    assert result["budget"]==28002 and result["head"]==sha(root/"step-10176.pt")
    assert sum(not owner.control.frame.trial_is_unknown(r) for r in records)==2160
    near = owner.near_visible(split,records,hz,keep)
    old = read(args.out/"A-protected.json")
    assert old["threshold"]==CUT
    protected = {k:set(map(tuple,v)) for k,v in old["protected"].items()}
    found = {
        "near_synthetic": {(k,t,0) for (k,t),v in near["synthetic"].items() if v["weak"]},
        "near_real": {(k,t,0) for (k,t),v in near["real"].items() if v["weak"]},
        "double_real": {(k,t,s) for (k,t),v in near["real"].items() if v["both"] for s in (0,1)},
        "isolated": {(r["key"],t,0) for rec,r in zip(records,rows)
                     if rec["background"]=="synthetic" and rec["request"]["line_count"]==1
                     for t in r["protected_frames"]},
    }
    diffs = {}
    for name, initial in protected.items():
        n = 2 if name=="double_real" else 1
        assert len(initial)//n==COUNTS[name]
        diff = owner.changes(initial,found[name])
        diffs[name] = dict(diff,reference=len(initial)//n,after=len(found[name])//n,
                           retained=diff["retained"]//n,lost_frames=len(diff["lost"])//n,new_frames=len(diff["new"])//n)
    published = dict(threshold=result["threshold"], budget=28002, frames=552960, head=result["head"],
                     manifest=protocol["validation"],
                     readout=result["readout_sha256"], protected=diffs,
                     A_scores=old["score"], far_scores=result["b"]["scores"],
                     recovery=owner.prior_round.recovery_counts(rows),
                     original_recovery=owner.prior_round.recovery_counts(read(args.control_run/"A/direct-rows.json")))
    publish(args.out/"validation-summary.json",published)
    print("frozen validation cutoff",result["threshold"],"known FP",result["b"]["scores"]["overall"]["fp"],
          "lost protected frames",{k:v["lost_frames"] for k,v in diffs.items()},flush=True)


@torch.inference_mode()
def held_challenge(args, protocol, detector, model):
    lock = read(args.out/"validation-summary.json")
    root = args.out/ARM
    final = root/"step-10176.pt"
    assert sha(final)==lock["head"] and lock["manifest"]==protocol["validation"]
    assert not (args.out/"challenge-result.json").exists()
    model.load_state_dict(torch.load(final,map_location="cpu")["weights"])
    model.eval()
    path = args.challenge/"manifest.json"
    manifest = read(path)
    archive = args.archive/args.challenge.name
    assert sha(path)==CHALLENGE
    a_path = args.challenge/"evaluation.json"
    assert sha(a_path)==sha(archive/"evaluation.json")
    a_rows = read(a_path)["rows"]
    assert len(a_rows)==len(manifest["rows"])==64
    output = args.out/"challenge"
    output.mkdir(exist_ok=True)
    scored = []
    for i in range(0,len(a_rows),4):
        group = manifest["rows"][i:i+4]
        entries = [v for r in group for v in r["views"]]
        data = []
        for v in entries:
            p = args.challenge/"data"/v["file"]
            assert sha(p)==v["sha256"]
            data.append(replay.sample_arrays(p))
        preds = []
        for j in range(0,len(data),BATCH):
            block = np.stack([s["mixture"] for s in data[j:j+BATCH]])
            pair = replay.query_predictions(detector,{ARM:model},block)[ARM]
            preds.extend(zip(*pair))
        for j, (row, ref) in enumerate(zip(group,a_rows[i:i+4])):
            assert row["key"]==ref["key"] and row["common"]==ref["common"]
            take = slice(j*6,(j+1)*6)
            pred = preds[take]
            with (output/(row["key"]+".npz")).open("xb") as f:
                np.savez_compressed(f,hz=np.stack([h for h,_ in pred]),prob=np.stack([p for _,p in pred]))
            scores = replay.score_family(row,data[take],{ARM:pred},{ARM:lock["threshold"]})[ARM]
            scored.append(dict(key=row["key"],tier=row["tier"],common=row["common"],A=ref["metrics"]["A"],far960=scores))
        if len(scored) % 16==0:
            print("held challenge mothers",len(scored),"/64",flush=True)
    result = compare_challenge(scored,lock)
    publish(args.out/"challenge-result.json",dict(result,rows=scored,baseline=sha(a_path),
            frozen_validation=sha(args.out/"validation-summary.json")))
    print("ninth-round gates",result["gates"],"adopt",result["adopt"],flush=True)


def compare_challenge(rows, validation):
    groups = {}
    for tier in ("5-9","10-17"):
        selected = [r for r in rows if r["tier"]==tier]
        total = sum(len(r["common"]) for r in selected)
        mothers = sum(bool(r["common"]) for r in selected)
        report = dict(mothers=len(selected),common=total,contributing_mothers=mothers,views={})
        for view in replay.VIEWS:
            values = {}
            for method in ("A",ARM):
                metrics = [r[method][view] for r in selected]
                values[method] = {k:sum(v[k] for v in metrics) for k in replay.PAIR_METRICS}
                for state in ("on","off"):
                    values[method][state] = {k:sum(v[state][k] for v in metrics) for k in metrics[0][state]}
            changes = {}
            for metric in replay.PAIR_METRICS:
                a,b = ({(r["key"],t) for r in selected for t in r[m][view]["common_frames"][metric]}
                       for m in ("A",ARM))
                changes[metric] = owner.changes(a,b)
                if tier=="5-9":
                    changes[metric]["interval"] = paired_interval((r["key"],
                         r[ARM][view][metric]-r["A"][view][metric],len(r["common"])) for r in selected)
            if tier=="5-9":
                for k in ("duplicates","known_fp"):
                    changes[k] = paired_interval((r["key"],r[ARM][view]["on"][k]-r["A"][view]["on"][k],
                                                  r["A"][view]["on"]["frames"]) for r in selected)
            report["views"][view] = dict(values=values,changes=changes)
        groups[tier] = report
    main = groups["5-9"]
    assert (main["common"],main["contributing_mothers"])==(38,18)
    a,b = (main["views"]["far"]["values"][m] for m in ("A",ARM))
    assert (a["raw_both"],a["both"],a["on"]["duplicates"],a["on"]["known_fp"],a["on"]["frames"])==(27,22,46581,48889,12288)
    gates = dict(raw_both=b["raw_both"]>=28,
                 fewer_duplicates_and_both=b["on"]["duplicates"]<46581 and b["both"]>=22,
                 budget_and_protection=validation["far_scores"]["overall"]["fp"]<=28002
                     and not any(v["lost_frames"] for v in validation["protected"].values()))
    return dict(groups=groups,gates=gates,adopt=all(gates.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","fit","export","validate","challenge"))
    for name in ("node","archive","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--memory-fraction",type=float,default=.65)
    ns = parser.parse_args()
    args = paths(ns.node,ns.archive,ns.out)
    torch.set_num_threads(1)
    protocol = read(args.ranking/"protocol.json")
    if ns.stage=="validate":
        validation(args,protocol)
        return
    torch.cuda.set_per_process_memory_fraction(ns.memory_fraction)
    detector, model = owner.model_setup(args,protocol)
    if ns.stage=="prepare":
        prepare(args,protocol,detector,model)
    elif ns.stage=="fit":
        protocol, inputs = cached_inputs(args,protocol)
        preflight(args,protocol,model,inputs)
        owner.fit(args,protocol,model,ARM,prepared=inputs)
    elif ns.stage=="export":
        owner.export(args,protocol,detector,model,ARM)
    else:
        held_challenge(args,protocol,detector,model)


if __name__ == "__main__":
    main()
