"""Lock the ninth-round substitution and render two far-companion views per mother."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import direct_line_query_owner as owner
from scripts import direct_line_query_observability as previous
from scripts.audit_single_band_scale_development import publish, sha
from scripts.single_band_crowding import companion_waveforms, far_offsets, paired_core, read
from scripts.single_band_recovery_recipe import near_requests
from scripts.trajectory_attribution_v2 import signature
from scripts.weak_line_recovery_data import rng
from scripts.weak_line_single_band import render_single_band, weak_band_powers


ARM = "far960"
VERSION = "direct-query-far960-v1"
CUT = 0.2278100550174713
COUNTS = {"near_synthetic": 82, "near_real": 102, "double_real": 96, "isolated": 8106}
ORDER = "384d65e4"
CHALLENGE = "2d364d1ef49b1ade12ce1ca6ea2cea54a974692d901381cd4a55733c4fccb270"
VIEWS = ("reference", "swap")


def paths(node, archive, out):
    return SimpleNamespace(
        out=out, archive=archive,
        data=node/"weak-line-data-scale-formal-20261120a",
        wide=node/"direct-line-query-20261123a/wide/train",
        switch=node/"dense-fldnet-budget-switch-validation-20261123a",
        prior=node/"direct-line-query-switch-20261123a",
        job=node/"single-band-dense-hann-20261122a",
        tracker=node/"paper-gap-link-20261121a/tracker-lock.json",
        lock=node/"dense-track-query-20261123a/a-lock.json",
        a_rows=node/"dense-track-query-20261123a/a-rows.json",
        off_audit=node/"weak-presence-localizable-center-20261123a/trace.json",
        ranking=node/"direct-line-query-ranking-20261123a",
        previous=node/"direct-line-query-exactly-one-20261124a",
        control_run=node/"direct-line-query-owner-20261124a",
        challenge=node/"single-band-joint-crowding-20261125a",
    )


def strata(main, excluded):
    candidates = defaultdict(list)
    for i, row in enumerate(main):
        request = row["request"]
        group, bg = request["group"], request["p"]["recipe"]
        if (row["background"] == "synthetic" and request["line_count"] in (2, 3, 4)
                and group in ("natural", "visible") and len(row["views"]) == 2
                and {v["kind"] for v in row["views"]} == set(VIEWS) and row["key"] not in excluded):
            candidates[group, bg].append(i)
    total = sum(map(len, candidates.values()))
    assert total == 1210
    count, remainder = {}, {}
    for key, rows in candidates.items():
        count[key], remainder[key] = divmod(960 * len(rows), total)
    for key in sorted(count, key=lambda k: (-remainder[k], k))[:960-sum(count.values())]:
        count[key] += 1
    selected = [i for key, rows in candidates.items()
                for i in sorted(rows, key=lambda j: sha256(f"far960/{main[j]['key']}".encode()).hexdigest())[:count[key]]]
    distribution = {"/".join(k): {"eligible": len(candidates[k]), "replacement": count[k]} for k in sorted(count)}
    assert len(set(selected)) == 960
    return sorted(selected), distribution


def request_for(ordinal, group, bg, line_count):
    root = 26138000 + ordinal
    options = [request["p"] for request in near_requests(VERSION, [root], block_offset=ordinal)
               if request["group"] == group]
    draw = rng(root, 0, 71)
    p = dict(options[int(draw.integers(len(options)))], recipe=bg, off_example=False)
    offsets = far_offsets(draw, line_count)
    extent = [0, p["side"] * p["spacing_hz"], *offsets]
    p["center_hz"] = float(draw.uniform(40-min(extent), 275-max(extent)))
    contrast = p["neighbor_band_delta_db"] if group == "visible" else float(draw.uniform(3, 12))
    return dict(key=f'{root}_{p["index"]:02d}', p=p, core=group, line_count=line_count,
                offsets_hz=offsets, target_snr_db=p.get("target_band_snr_db", p["weak_snr_1hz_db"]),
                target_contrast_db=contrast)


def split_receipt(args, challenge):
    dataset = args.data / "data"
    role_plan = read(dataset/"plans.json")
    old = {name: [r["key"] for r in rows] for name, rows in role_plan["requests"].items()}
    old["train"] = [r["key"] for r in read(dataset/"train/manifest.json")]
    old["wide"] = [r["key"] for r in read(args.wide/"manifest.json")]
    old["switch"] = [r["key"] for r in read(args.switch/"supplement-manifest.json")["rows"]]
    old["challenge"] = [r["key"] for r in challenge["rows"]]
    roots = set(range(26138000, 26138960))
    assert set(int(k.split("_")[0]) for k in old["challenge"]) == set(range(26137000, 26137064))
    result = {}
    for role, keys in old.items():
        previous_roots = {int(key.split("_")[0]) for key in keys}
        assert roots.isdisjoint(previous_roots), role
        result[role] = dict(mothers=len(keys), number_of_roots=len(previous_roots), overlaps=0)
    return result


def lock_protection(args, protocol):
    split, records, keys = owner.context.lock_validation(args, protocol)
    folder = args.control_run/"A"
    archived = args.archive/args.control_run.name/"validation/A"
    for name in ("result.json", "readout.json", "training.json"):
        assert sha(folder/name) == sha(archived/name)
    result, hz, keep, rows = owner.switch.checked_query(folder, keys, protocol["validation"])
    assert result["threshold"] == CUT and result["b"]["scores"]["overall"]["fp"] == 27801
    near = owner.near_visible(split, records, hz, keep)
    protected = {
        "near_synthetic": [(k,t,0) for (k,t), v in near["synthetic"].items() if v["weak"]],
        "near_real": [(k,t,0) for (k,t), v in near["real"].items() if v["weak"]],
        "double_real": [(k,t,s) for (k,t), v in near["real"].items() if v["both"] for s in (0,1)],
        "isolated": [(r["key"], t, 0) for rec, r in zip(records, rows)
                     if rec["background"] == "synthetic" and rec["request"]["line_count"] == 1
                     for t in r["protected_frames"]],
    }
    assert {k:len(v)//(2 if k=="double_real" else 1) for k,v in protected.items()} == COUNTS
    publish(args.out/"A-protected.json", dict(protected={k:sorted(v) for k,v in protected.items()},
            threshold=CUT, head=result["head"], readout=result["readout_sha256"], rows=sha(folder/"direct-rows.json"),
            validation=protocol["validation"], score=result["b"]["scores"]))
    print("A protection keys locked", COUNTS, flush=True)


def lock(args, protocol):
    previous.check_control(args, protocol)
    primary = args.data/"data/train"
    main = read(primary/"manifest.json")
    assert len(main)==9600 and sha(primary/"manifest.json")==protocol["manifests"][0]
    assert sha(args.wide/"manifest.json")==protocol["manifests"][1]
    assert sha(args.off_audit)==owner.control.OFF_AUDIT
    excluded = {row["key"] for row in read(args.off_audit)["train_pairs"]}
    indices, groups = strata(main, excluded)
    sizes = np.random.default_rng(42).permutation(np.repeat(np.arange(5,10),192))
    lookup = {(r["key"], r["view"]["kind"]): i for i, r in enumerate(protocol["unique"])
              if Path(r["directory"]) == primary}
    exposure = Counter(i for i,_ in protocol["order"])
    attached = {j for _,j in protocol["order"] if j>=0} | {i for i,j in protocol["order"] if j>=0}
    swaps, slots = [], set()
    for ordinal,j in enumerate(indices):
        old = main[j]
        group, bg = old["request"]["group"], old["request"]["p"]["recipe"]
        new = request_for(ordinal, group, bg, int(sizes[ordinal]))
        placement = {kind:lookup[old["key"],kind] for kind in VIEWS}
        keep_views = {v["kind"]:v for v in old["views"]}
        for kind, i in placement.items():
            assert protocol["unique"][i]["view"] == keep_views[kind]
            assert exposure[i] == 4 and i not in attached and i not in slots
            slots.add(i)
        swaps.append(dict(main_index=j, old_key=old["key"], old_views=keep_views,
                          indices=placement, new=new, background=bg))
    order = np.asarray(protocol["order"], dtype="<i4")
    actual = sha256(order.tobytes()).hexdigest()
    a_train = read(args.control_run/"A/training.json")
    assert actual == a_train["actual_order"] and actual.startswith(ORDER) and order.shape == (81408,2)
    assert sum(order[:,1]>=0)==376 and len(slots)==1920 and sum(exposure[i] for i in slots)==7680
    assert all(len({protocol["unique"][i]["key"] for i in e[:,0]})==10176 for e in np.split(order,8))
    challenge_path = args.challenge/"manifest.json"
    challenge = read(challenge_path)
    assert sha(challenge_path)==CHALLENGE==sha(args.archive/args.challenge.name/"manifest.json")
    assert sum(len(r["views"]) for r in challenge["rows"])==384
    isolation = split_receipt(args, challenge)
    lock_protection(args, protocol)
    publish(args.out/"replacement-plan.json", dict(
        version=VERSION, changed_mothers=960, primary_original=8640, extra_original=576,
        ordered_primary=81408, attached=376, changed_exposures=7680, schedule=actual,
        protocol=sha(args.ranking/"protocol.json"), challenge=CHALLENGE, initial=owner.START,
        groups=groups, split_roots=isolation, swaps=swaps,
        challenge_keys=[r["key"] for r in challenge["rows"]],
    ))
    print("replacement positions, counts, seeds and held mothers locked", groups, flush=True)


def generate_one(job):
    directory, row = job
    p, key = row["p"], row["key"]
    receipt = directory/f"{key}.json"
    if receipt.exists():
        found = read(receipt)
        assert all(sha(directory/v["file"])==v["sha256"] for v in found["views"])
        return found
    core, swap, tracks, bg = paired_core(row,"swap")
    extras, f, _ = companion_waveforms(row,bg)
    assert swap[0] is core[0] and not np.array_equal(swap[1], core[1])
    frequency = tracks + f
    views, counts, powers, samples = [], {}, {}, []
    for kind, pair in zip(VIEWS, (core,swap)):
        waves = pair + extras
        sample = render_single_band(p,waves,frequency,bg,check_clean=True,joint=True)
        assert sample["mixture"].shape == (1,256,256) and np.isfinite(sample["mixture"]).all()
        np.testing.assert_array_equal(sample["physical_id"],np.arange(row["line_count"]))
        valid = sample["position_valid"]
        active = sample["activity"]
        peaks = sample["mixture_peak_hz"]
        assert not (valid & ~active).any() and np.array_equal(np.isfinite(peaks),valid)
        for col in peaks.T:
            exact = col[np.isfinite(col)]
            assert len(exact) == len(np.unique(exact))
        assert not sample["native_background_unknown"]
        sums = (valid & active).sum(0)
        path = directory/f"{key}_{kind}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as existing:
                assert set(existing.files)==set(sample)
                for field, value in sample.items():
                    np.testing.assert_array_equal(existing[field],value)
        else:
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle,**sample)
            temporary.replace(path)
        views.append(dict(kind=kind,file=path.name,sha256=sha(path),mixture=signature(sample["mixture"])))
        counts[kind] = int((sums>=5).sum())
        powers[kind] = weak_band_powers(p,waves,frequency,bg)["same_band_snr_db"]
        samples.append(sample)
    for k in ("centers_s","f_hz","physical_id","activity"):
        np.testing.assert_array_equal(samples[0][k],samples[1][k])
    np.testing.assert_allclose(list(powers.values()), row["target_snr_db"], atol=1e-8, rtol=0)
    result = dict(key=key,request=dict(p=p,line_count=row["line_count"],group=row["core"]),
                  views=views,frames_at_least_five=counts,weak_snr_1hz_db=powers,
                  stable_components=signature(bg,core[0],*extras))
    publish(receipt,result)
    return result


def existing_mixture(item):
    path, changed = item
    with np.load(path,allow_pickle=False) as f:
        return signature(f["mixture"]) in changed


def generate(args, workers):
    path = args.out/"replacement-plan.json"
    plan = read(path)
    assert plan["version"]==VERSION and len(plan["swaps"])==960
    directory = args.out/"data/train"
    directory.mkdir(parents=True,exist_ok=True)
    first = generate_one((directory,plan["swaps"][0]["new"]))
    print("first paired rendering checked",first["key"],first["frames_at_least_five"],flush=True)
    existing = (("train",args.data/"data/train","manifest.json"),
                ("wide",args.wide,"manifest.json"),
                ("validation",args.data/"data/validation","manifest.json"),
                ("switch",args.switch,"supplement-manifest.json"),
                ("challenge",args.challenge,"manifest.json"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for row in pool.map(generate_one, ((directory,w["new"]) for w in plan["swaps"])):
            rows.append(row)
            if len(rows) % 80 == 0:
                print("generated",len(rows),"/ 960 replacement mothers",flush=True)
        new = {v["mixture"] for r in rows for v in r["views"]}
        assert len(new)==1920
        mixture_counts = {}
        for role, root, filename in existing:
            metadata = read(root/filename)
            old = metadata["rows"] if isinstance(metadata,dict) else metadata
            parent = root/"data" if role=="challenge" else root
            files = [parent/v["file"] for r in old for v in r["views"]]
            assert not any(pool.map(existing_mixture,((file,new) for file in files),chunksize=48)),role
            mixture_counts[role] = len(files)
            print("mixture isolation",role,len(files),flush=True)
    coverage = {}
    for n in range(5,10):
        group = [r for r in rows if r["request"]["line_count"]==n]
        assert len(group)==192
        coverage[n] = dict(mothers=len(group),
            views={view:dict(frames=sum(r["frames_at_least_five"][view] for r in group),
                             mothers=sum(r["frames_at_least_five"][view]>0 for r in group)) for view in VIEWS})
        assert all(d["mothers"]>0 for d in coverage[n]["views"].values())
    publish(directory/"manifest.json",rows)
    publish(args.out/"data-receipt.json",dict(passed=True,plan=sha(path),manifest=sha(directory/"manifest.json"),
            checked_existing_mixtures=mixture_counts,coverage=coverage,views=1920,mothers=960))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("lock","generate"))
    for name in ("node","archive","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--workers",type=int,default=16)
    ns = parser.parse_args()
    args = paths(ns.node,ns.archive,ns.out)
    if ns.stage=="lock":
        lock(args,read(args.ranking/"protocol.json"))
    else:
        generate(args,ns.workers)


if __name__ == "__main__":
    main()
