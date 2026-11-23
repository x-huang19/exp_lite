"""Frozen H/Q recovery under a same-energy change of target lineshape."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_single_band_recovery_recipe import peak_groups, power_frames
from scripts.audit_single_band_scale_development import publish, sha
from scripts.single_band_four_arms import build, predict
from scripts.single_band_recovery_recipe import near_requests, render_condition
from scripts.weak_line_single_band import weak_band_powers
from src.data.preprocess.trajectory_attribution import FRAMES, FS
from src.metrics.single_band_stages import decode
from src.metrics.weak_line_recovery import recovery_outcome


ROOTS = range(26126000, 26126128)
ARMS = ("f+h", "f+q")


def plan(inventory):
    if not inventory["passed"]:
        raise ValueError("unverified recordings")
    blocks = [dict(path=r["path"], encounter=r["encounter"], **b)
              for r in inventory["recordings"]["validation"] for b in r["blocks"]]
    rows = []
    for root in ROOTS:
        for request in near_requests("shape_recovery_pair", [root], block_offset=root % 3):
            if request["group"] == "merged":
                request.update(line_count=2, extra_lines=[])
                rows.append(dict(key=f'{root}_{request["p"]["index"]:02d}', request=request,
                                 recording=blocks[len(rows) % len(blocks)], desired="shape"))
    assert len(rows) == len({r["key"] for r in rows}) == 256
    return rows


def merge_mask(p, waves, tracks, bg, sample):
    times = sample["centers_s"]
    idx = np.flatnonzero((times >= p["onset_s"]) & (times < p["onset_s"] + p["duration_s"]))
    stats = weak_band_powers(p, waves, tracks, bg)
    gap = np.asarray(stats["frame_gap_hz"])
    eligible = (gap >= 1.5) & (gap < 3) & (np.asarray(stats["frame_contrast_db"]) > 0)
    mixed = waves[0] + waves[1] + bg
    frames = mixed[p["crop_sample"]:p["crop_sample"] + FRAMES*FS].reshape(FRAMES, FS)
    peaks = [peak_groups(power, sample["f_hz"][:, i])
             for power, i in zip(power_frames(frames[idx].ravel()), idx)]
    mask = np.zeros(FRAMES, dtype=bool)
    mask[idx] = eligible & (np.asarray(peaks) == 1) & sample["activity"][:, idx].all(0)
    return mask & ~sample["position_valid"].all(0) & sample["shape_valid"][0]


def prepare(row, *, out, renderer):
    # Load the exact generator that made the completed experiment's training views.
    spec = importlib.util.spec_from_file_location("formal_shape_renderer", renderer)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    request, views, _, _, rejected = module._views(row)
    result = dict(key=row["key"], recording=row["recording"]["encounter"])
    if rejected:
        return dict(result, status=rejected)
    p = request["p"]
    assert [v[0] for v in views] == ["reference", "shape"]
    _, ref, freq, noise = views[0]
    _, changed, freq2, noise2 = views[1]
    np.testing.assert_array_equal(freq, freq2)
    np.testing.assert_array_equal(ref[1], changed[1])
    np.testing.assert_array_equal(noise, noise2)
    cut = slice(p["crop_sample"], p["crop_sample"] + FRAMES*FS)
    def energy(x):
        return np.sum((x[cut].reshape(FRAMES, FS) * np.hanning(FS))**2, axis=1)
    np.testing.assert_allclose(energy(ref[0]), energy(changed[0]), rtol=1e-8, atol=1e-15)
    data = [render_condition(request, name, waves, tracks, bg) for name,waves,tracks,bg in views]
    ref_sample, shaped = data
    np.testing.assert_array_equal(ref_sample["f_hz"], shaped["f_hz"])
    common = np.logical_and.reduce([merge_mask(p, *view[1:], sample) for view,sample in zip(views,data)])
    if not common.any():
        return dict(result, status="no_common_merge")
    tv = [float(np.median(np.abs(s["q"][0, common] - s["h"][0, common]).sum(-1)/2)) for s in data]
    result.update(tv=tv, merge_frames=np.flatnonzero(common).tolist())
    if not (tv[0] < .05 <= tv[1]):
        return dict(result, status="outside_shape_contrast")
    anchors = ref_sample["attribution_valid"] & shaped["attribution_valid"]
    times = ref_sample["centers_s"]
    start, end = p["onset_s"]-p["fall_s"], p["onset_s"]+p["duration_s"]+p["rise_s"]
    anchors[:] = anchors.all(0)
    if (anchors[0] & (times < start)).sum() < 2 or (anchors[0] & (times >= end)).sum() < 2:
        return dict(result, status="missing_common_anchors")
    path = out / (row["key"] + ".npz")
    np.savez_compressed(path, mixture=np.stack([s["mixture"] for s in data]), f=shaped["f_hz"],
                        anchors=anchors, times=times, start=start, end=end)
    return dict(result, status="eligible", sha256=sha(path))


def evaluate(arm, formal, rows, out, lock):
    checkpoint = formal/"arms"/arm/f'step-{lock["update"]}.pt'
    assert sha(checkpoint) == lock["checkpoint_sha256"]
    model = build(arm)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu")["weights"])
    for r in rows:
        path = out/(r["key"] + ".npz")
        assert sha(path) == r["sha256"]
        with np.load(path) as d:
            predictions = predict(model, [dict(mixture=x) for x in d["mixture"]])
            outcomes = [recovery_outcome(d["f"], d["anchors"], d["times"], d["start"], d["end"],
                                         decode(pred, lock["threshold"])) for pred in predictions]
        r[arm] = [x["outcome"] for x in outcomes]
        assert outcomes[0]["before"] == outcomes[1]["before"] and outcomes[0]["after"] == outcomes[1]["after"]
        r["before"], r["after"] = outcomes[0]["before"], outcomes[0]["after"]


def summarize(ledger):
    rows = [r for r in ledger if r["status"] == "eligible"]
    result = dict(requests=len(ledger), counts=dict(Counter(r["status"] for r in ledger)),
                  eligible=len(rows), recordings=len({r["recording"] for r in rows}))
    if not rows:
        return result
    result["outcomes_reference_shape"] = {a: [dict(Counter(r[a][i] for r in rows)) for i in (0,1)] for a in ARMS}
    groups = defaultdict(list)
    for r in rows:
        diff = [int(q == "correct")-int(h == "correct") for q,h in zip(r["f+q"],r["f+h"])]
        groups[r["recording"]].append([*diff, diff[1]-diff[0]])
    sums = np.array([np.sum(values, axis=0) for values in groups.values()])
    sizes = np.array([len(v) for v in groups.values()])
    draws = np.random.default_rng(42).integers(len(sizes), size=(5000, len(sizes)))
    distribution = sums[draws].sum(1) / sizes[draws].sum(1)[:, None]
    result.update(q_minus_h=(sums.sum(0) / sizes.sum()).tolist(),
                  ci95=np.quantile(distribution,[.025,.975],axis=0).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal", type=Path)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    renderer = args.formal/"locked-source/single_band_scale_train_data.py"
    assert sha(renderer) == "37131798e072b7a08f3becc87cd798acbc251eba7dd2eacbbea800ed8b7aff83"
    assert sha(args.inventory) == "59e39c741b16c77f63941b6054e3e6d4b04b2c1520a92fa168b4c0fea70c207f"
    rows = plan(json.loads(args.inventory.read_text()))
    locks = json.loads((args.formal/"operating-points.json").read_text())
    publish(args.out/"plan.json", dict(requests=rows, locks={a:locks[a] for a in ARMS}, seed=42))
    with ProcessPoolExecutor(4) as pool:
        ledger = list(pool.map(partial(prepare,out=args.out,renderer=renderer),rows))
    publish(args.out/"eligibility.json",ledger)
    selected = [r for r in ledger if r["status"] == "eligible"]
    print(len(selected), "eligible of", len(rows), flush=True)
    if selected:
        for arm in ARMS:
            evaluate(arm,args.formal,selected,args.out,locks[arm])
    publish(args.out/"scores.json",selected)
    publish(args.out/"summary.json",summarize(ledger))


if __name__ == "__main__":
    main()
