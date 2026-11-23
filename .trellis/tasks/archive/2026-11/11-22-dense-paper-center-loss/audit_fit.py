"""Frozen train/validation fit audit. Run with the registered eval-source on PYTHONPATH."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts import single_band_fldnet_paper_metrics as paper
from scripts.single_band_four_arms import build, load_npz
from src.model.single_band_dense_hann import DENSE_HANN


def checkpoint(directory, step, expected):
    path = directory / f"step-{step}.pt"
    sha = paper.sha(path)
    if sha != path.with_suffix(".pt.sha256").read_text().strip() or (expected and sha != expected):
        raise ValueError(path)
    state = torch.load(path, map_location="cpu")
    assert state["update"] == len(state["losses"]) == step and state["arm"] == DENSE_HANN
    model = build(DENSE_HANN).eval()
    model.load_state_dict(state["weights"])
    return model, np.asarray(state["losses"]), sha, state["identity"], state["stream"]


def image_ap(p, truth, known):
    """Exact stepwise PR area on one nonempty image, grouping equal scores."""
    positives = p[truth]
    if not positives.size:
        return None
    values, counts = np.unique(p[known], return_counts=True)
    tp = np.bincount(np.searchsorted(values, positives), minlength=len(values))[::-1]
    precision = np.cumsum(tp) / np.cumsum(counts[::-1])
    return float(np.dot(precision, tp) / positives.size)


def measure(p, truth, known, weak):
    counts = paper.pixel_counts(p, truth, known, weak)
    counts["ap"] = image_ap(p, truth, known)
    trace = []
    for t, f in weak:
        neighbors = [i for i in (f-1, f+1) if 0 <= i < p.shape[1] and known[t, i] and not truth[t, i]]
        maximum = max((float(p[t, i]) for i in neighbors), default=None)
        trace.append(dict(time=int(t), cell=int(f), p=float(p[t, f]), neg=maximum))
    return counts, trace


def aggregate(rows, arm):
    values = [r[arm] for r in rows]
    tp, fp, fn = (sum(v[k] for v in values) for k in ("tp", "fp", "fn"))
    ap = [v["ap"] for v in values if v["ap"] is not None]
    return dict(mothers=len(rows), tp=tp, fp=fp, fn=fn, pd=tp/(tp+fn), far=fp/(tp+fp),
                ap_images=len(ap), mean_image_ap=float(np.mean(ap)))


def audit(args):
    job, base, formal, out = args.job, args.base, args.formal, args.out
    registered = paper.read(job / "validation/result.json")
    previous = paper.read(job / "validation/mother-counts.json")
    protocol = paper.read(job / "protocol.json")
    paths = {k: formal / "data" / k / "manifest.json" for k in ("train", "validation")}
    for role, path in paths.items():
        assert paper.sha(path) == protocol["roles"][role]
    manifests = {role: paper.read(path) for role, path in paths.items()}
    train = [r for r in manifests["train"] if r["background"] != "real"]
    ranked = sorted(train, key=lambda r: hashlib.sha256(r["key"].encode()).digest())
    random_keys = {r["key"] for r in ranked[:512]}

    def is_pair(row):
        return row["request"]["line_count"] == 2 and row["request"]["group"] == "natural"

    selection = dict(train=[r for r in train if r["key"] in random_keys or is_pair(r)],
                     validation=[manifests["validation"][p["index"]] for p in previous])
    assert all(r["key"] == prev["key"] for r, prev in zip(selection["validation"], previous))
    assert not set(r["key"] for r in selection["train"]) & set(r["key"] for r in selection["validation"])
    models, curves, hashes, streams = {}, {}, {}, {}
    for name, root, step, expected in [("original", base, 2400, paper.WEIGHTS[DENSE_HANN]),
                                       ("mid", job, 1200, None),
                                       ("final", job, 2400, registered["weights_sha256"])]:
        model, losses, sha, identity, stream = checkpoint(root / "arms" / DENSE_HANN, step, expected)
        assert all(identity[role] == protocol["roles"][role] for role in paths)
        models[name], hashes[name], streams[name] = model, sha, stream
        curves[name] = [float(np.mean(block)) for block in np.split(losses, step//300)]
        if name == "mid":
            mid_history = losses
        if name == "final":
            assert np.array_equal(mid_history, losses[:1200]) and stream == streams["original"]
    results, traces, metrics = {}, [], {}
    for role, selected in selection.items():
        rows = []
        for first in range(0, len(selected), 8):
            records = selected[first:first + 8]
            samples = []
            for r in records:
                view = r["views"][0]
                path = paths[role].parent / view["file"]
                assert paper.sha(path) == view["sha256"] and (role != "train" or view["kind"] == "reference")
                sample = load_npz(path)
                assert not bool(sample["native_background_unknown"])
                samples.append(sample)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                batch = torch.from_numpy(np.stack([s["mixture"] for s in samples])).cuda()
                probs = {n: model(batch)["center_logits"].float().sigmoid().cpu().numpy()
                         for n, model in models.items()}
            for i, (r, s) in enumerate(zip(records, samples)):
                # Train records have no offline weak-event annotation. Pixel truth is independent of it.
                label_row = dict(r, event={"visible": []}) if role == "train" else r
                truth, known, weak = paper.targets(label_row, s)
                row = dict(key=r["key"], natural_two=is_pair(r), hash_sample=r["key"] in random_keys)
                trace = {}
                for n in models:
                    row[n], trace[n] = measure(probs[n][i], truth, known, weak)
                    if role == "validation" and n in ("original", "final"):
                        old = previous[first+i]["original" if n == "original" else "revised"]
                        assert all(row[n][k] == old[k] for k in ("tp", "fp", "fn", "weak_hit")), (r["key"], n)
                for a, b, c in zip(trace["original"], trace["mid"], trace["final"]):
                    traces.append(dict(key=r["key"], original=a, mid=b, final=c))
                rows.append(row)
        results[role] = rows
        cohorts = {"natural_two": [r for r in rows if r["natural_two"]]}
        if role == "train":
            cohorts["hash_sample"] = [r for r in rows if r["hash_sample"]]
        else:
            cohorts["all"] = rows
        metrics[role] = {g:{n:aggregate(subset,n) for n in models} for g,subset in cohorts.items()}
        print(role, {g:{n:round(q["pd"], 4) for n,q in arms.items()} for g,arms in metrics[role].items()}, flush=True)
    assert len(traces) == 84
    diag = {}
    for group, rows in {"all":traces, "lost":[r for r in traces if r["original"]["p"] > .9 and r["final"]["p"] <= .9],
                        "final_misses":[r for r in traces if r["final"]["p"] <= .9]}.items():
        diag[group] = {"frames":len(rows), "mothers":len({r["key"] for r in rows})}
        for n in models:
            values = [r[n] for r in rows]
            comparable = [v for v in values if v["neg"] is not None]
            diag[group][n] = dict(hits=sum(v["p"] > .9 for v in values), neighbors=len(comparable),
                                  outrank=sum(v["p"] > v["neg"] for v in comparable),
                                  ties=sum(v["p"] == v["neg"] for v in comparable),
                                  median_score=float(np.median([v["p"] for v in values])) if values else None)
    for name,payload in (("counts.json",results),("weak-trace.json",traces),("result.json",
                         dict(metrics=metrics, weak=diag, block300_mean_loss=curves, weights=hashes,
                              manifests={r:protocol["roles"][r] for r in paths}, streams=streams))):
        paper.publish_json(out/name, payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("job", "base", "formal", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    torch.set_num_threads(1)
    audit(parser.parse_args())
