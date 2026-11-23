"""One frozen-score validation comparison for adjacent dense f+H candidates."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts import single_band_fldnet_paper_metrics as paper
from scripts import single_band_frame_detection as frame
from scripts.audit_dense_dedup_protection import checked_cache
from scripts.compare_dense_hann_dedup import RADIUS
from scripts.single_band_four_arms import build, load_npz
from scripts.single_band_scale_train import publish_json
from src.model.single_band_dense_hann import DENSE_HANN, HANN_BINS


def inputs(base):
    formal = base / "weak-line-data-scale-formal-20261120a/data/validation"
    ref = base / "dense-paper-centers-20261122a/validation"
    records = paper.read(formal / "manifest.json")
    rows = paper.read(ref / "mother-counts.json")
    manifest = paper.sha(formal / "manifest.json")
    assert len(rows) == 2160 and len(records) == 4640
    assert manifest == paper.read(ref / "result.json")["manifest_sha256"]
    cache = base / "single-band-dense-hann-20261122a/candidates/validation" / DENSE_HANN
    pred, digest = checked_cache(cache, [r["key"] for r in records],
                                 dict(manifest_sha256=manifest, checkpoint_sha256=paper.WEIGHTS[DENSE_HANN]))
    return formal, records, rows, pred, digest


def conflicts(hz, p):
    active = p > paper.THRESHOLD
    pairs = active[:, :-1] & active[:, 1:] & (abs(hz[:, 1:] - hz[:, :-1]) <= RADIUS)
    chained = np.zeros_like(pairs)
    overlap = pairs[:, :-1] & pairs[:, 1:]
    chained[:, :-1] |= overlap
    chained[:, 1:] |= overlap
    return np.argwhere(pairs & ~chained), int(chained.sum())


def prepare(base, out):
    directory, records, rows, table, digest = inputs(base)
    items, pairs, baseline = [], [], Counter()
    chained = 0
    buf = np.lib.format.open_memmap(out/"mixture.npy", "w+", dtype=np.float32, shape=(len(rows), 1, 256, 256))
    for m, e in enumerate(rows):
        i = e["index"]
        r = records[i]
        path = directory / e["file"]
        assert r["key"] == e["key"] and paper.sha(path) == r["views"][0]["sha256"]
        sample = load_npz(path)
        assert not bool(sample["native_background_unknown"])
        hz, p = table[i].transpose(0, 2, 1)
        c = paper.pixel_counts(p, *paper.targets(r, sample))
        assert all(e["original"][k] == c[k] for k in ("tp", "fp", "fn", "weak_hit"))
        baseline.update(c)
        positions, chains = conflicts(hz, p)
        pairs.extend((m, int(t), int(f)) for t,f in positions)
        chained += chains
        buf[m] = sample["mixture"]
        items.append(dict(index=i, key=e["key"]))
    buf.flush()
    del buf
    assert baseline["weak_hit"] == 83 and sum(e["weak"] for e in rows) == 84
    np.save(out/"pairs.npy", np.asarray(pairs, dtype=np.int32).reshape(-1, 3))
    publish_json(out/"cohort.json", dict(items=items, pairs=len(pairs), chained=chained, baseline=baseline,
                                         cache=digest, mixtures=paper.sha(out/"mixture.npy"),
                                         indices=paper.sha(out/"pairs.npy")))


def predict(weights, out):
    cohort = paper.read(out/"cohort.json")
    assert paper.sha(weights) == paper.WEIGHTS[DENSE_HANN]
    assert paper.sha(out/"mixture.npy") == cohort["mixtures"] and paper.sha(out/"pairs.npy") == cohort["indices"]
    pairs = np.load(out/"pairs.npy")
    image = np.load(out/"mixture.npy", mmap_mode="r")
    model = build(DENSE_HANN).eval()
    model.load_state_dict(torch.load(weights, map_location="cpu")["weights"])
    shapes = np.empty((len(pairs), 2, HANN_BINS), dtype=np.float32)
    for start in range(0, len(image), 8):
        left, right = pairs[:, 0].searchsorted([start,start+8])
        if left == right:
            continue
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            batch = torch.from_numpy(image[start:start+8].copy()).cuda()
            output = model(batch)["shape_logits"].permute(0, 2, 3, 1)
            m,t,f = torch.as_tensor(pairs[left:right], dtype=torch.long, device="cuda").T
            selected = torch.stack([output[m-start,t,f], output[m-start,t,f+1]], dim=1)
            shapes[left:right] = selected.float().softmax(-1).cpu().numpy()
    assert np.isfinite(shapes).all() and np.allclose(shapes.sum(axis=-1), 1, atol=1e-5)
    np.save(out/"shapes.npy", shapes)
    publish_json(out/"shape-receipt.json", dict(weights=paper.sha(weights), cohort=paper.sha(out/"cohort.json"),
                                              sha256=paper.sha(out/"shapes.npy"), pairs=len(pairs)))


def decide(amplitude, cell, hz, h, scores):
    """Return the index to drop (0/1), or -1 to keep both hypotheses."""
    half = HANN_BINS // 2
    axes = np.arange(-half, half+1)
    bins = np.arange(max(0, cell+1-half), min(len(amplitude), cell+half+1))
    power = amplitude[bins].astype(np.float64) ** 2
    y = np.maximum(power - np.median(power), 0)
    energy = np.dot(y, y)
    if energy == 0:
        return -1
    shapes = []
    for i, profile in enumerate(h):
        # H already includes its sub-bin displacement. Shift by the difference
        # between its predicted centroid and f, so the offset is applied once.
        center = hz[i] - float(paper.BAND_START_HZ)
        centroid = np.dot(axes, profile) / profile.sum()
        shapes.append(np.interp(bins-center+centroid, axes, profile, left=0, right=0))
    a, b = shapes
    aa, bb, ab = np.dot(a,a), np.dot(b,b), np.dot(a,b)
    if min(aa, bb) == 0:
        return -1
    ay, by = np.dot(a,y), np.dot(b,y)
    gain_a, gain_b = ay**2/aa, by**2/bb
    if gain_a == gain_b:
        best = int(scores[1] > scores[0])
    else:
        best = int(gain_b > gain_a)
    sse_one = energy - max(gain_a, gain_b)
    det = aa*bb - ab**2
    if det > np.finfo(float).eps * aa * bb:
        wa, wb = (bb*ay-ab*by)/det, (aa*by-ab*ay)/det
        if wa > 0 and wb > 0:
            sse_two = energy - (wa*ay + wb*by)
            floor = np.finfo(float).eps * energy
            # Same samples, one extra free amplitude. Compare BIC differences.
            if len(y)*np.log(max(sse_two,floor)/max(sse_one,floor)) + np.log(len(y)) < 0:
                return -1
    return 1-best


def adjudicate(mixture, cells, profiles, hz, p):
    kept = p.copy()
    for (t, f), profiles_i in zip(cells, profiles):
        drop = decide(mixture[0,t], f, hz[t,f:f+2], profiles_i, p[t,f:f+2])
        if drop >= 0:
            kept[t, f+drop] = 0  # mask only; retained probabilities are bitwise unchanged
    return kept


def diagnostics(sample, row, cells, hz, p, kept, truth, weak):
    target = sample["activity"] & sample["position_valid"]
    f = sample["f_hz"]
    changes = (p > paper.THRESHOLD) & (kept <= paper.THRESHOLD)
    stats = Counter(pairs=len(cells), removed=int(changes.sum()))
    for t,c in cells:
        merged = bool(changes[t,c:c+2].any())
        if truth[t,c:c+2].all():
            stats["two_true_cells"] += 1
            stats["two_true_cells_merged"] += merged
        # Only certify a duplicate when both candidates support the same unique
        # visible source and there is no other active but unlocalizable source.
        support = abs(f[target[:,t],t,None] - hz[t,None,c:c+2]) <= frame.TOLERANCE_HZ
        if not (sample["activity"][:,t] & ~target[:,t]).any() and (support.sum(axis=0) == 1).all():
            key = "same_source" if (support[:,0] == support[:,1]).all() else "distinct_sources"
            stats[key] += 1
            stats[key+"_merged"] += merged
    if row["request"]["group"] == "natural" and len(f) == 2:
        gap = abs(f[0] - f[1])
        ts = np.flatnonzero(target.all(axis=0) & (gap >= 1.5) & (gap < 3))
        owners = np.rint(f[:,ts] - paper.BAND_START_HZ).astype(int)
        before = (p[ts,owners] > paper.THRESHOLD).all(axis=0)
        after = (kept[ts,owners] > paper.THRESHOLD).all(axis=0)
        stats["dual_before"] = int(before.sum())
        stats["dual_lost"] = int((before & ~after).sum())
    involved = {(int(t), int(c)+i) for t,c in cells for i in (0,1)}
    stats["weak_hit_exposed"] = sum(tuple(point) in involved and bool(p[tuple(point)] > paper.THRESHOLD)
                                    for point in weak)
    return stats


def score(base, out):
    formal, records, ref, table, digest = inputs(base)
    cohort = paper.read(out/"cohort.json")
    hs = paper.read(out/"shape-receipt.json")
    assert cohort["cache"] == digest and hs["cohort"] == paper.sha(out/"cohort.json")
    assert hs["sha256"] == paper.sha(out/"shapes.npy") and cohort["indices"] == paper.sha(out/"pairs.npy")
    pairs = np.load(out/"pairs.npy")
    h = np.load(out/"shapes.npy", mmap_mode="r")
    assert h.shape == (len(pairs), 2, HANN_BINS) and hs["weights"] == paper.WEIGHTS[DENSE_HANN]
    rows, lost = [], []
    for m, e in enumerate(ref):
        i = e["index"]
        assert cohort["items"][m] == dict(index=i,key=e["key"])
        row = records[i]
        sample = load_npz(formal/e["file"])
        truth, known, weak = paper.targets(row, sample)
        hz, p = table[i].transpose(0, 2, 1)
        left, right = pairs[:,0].searchsorted([m,m+1])
        cells = pairs[left:right,1:]
        kept = adjudicate(sample["mixture"], cells, h[left:right], hz, p)
        stats = diagnostics(sample,row,cells,hz,p,kept,truth,weak)
        record = dict(key=row["key"], stats=dict(stats))
        for name, mask in (("raw", p), ("owner", kept)):
            counts = paper.pixel_counts(mask, truth, known, weak)
            scene = frame.prepare(row, sample, hz.T, mask.T, floor=paper.THRESHOLD)
            physical = frame.score_scene(scene, paper.THRESHOLD)
            counts.update(duplicates=physical["duplicates"], physical_hits=physical["hit"])
            record[name] = counts
        assert all(record["raw"][k] == e["original"][k] for k in ("tp","fp","fn","weak_hit"))
        for t,f in weak:
            if p[t,f] > paper.THRESHOLD and kept[t,f] <= paper.THRESHOLD:
                lost.append(dict(key=row["key"],frame=int(t),cell=int(f)))
        rows.append(record)
    totals = {}
    for name in ("raw","owner","stats"):
        sums = Counter()
        for r in rows:
            sums.update(r[name])
        totals[name] = dict(sums)
    assert totals["raw"]["weak_hit"] == 83 and len(lost) == 83 - totals["owner"]["weak_hit"]
    publish_json(out/"mother-counts.json", rows)
    publish_json(out/"result.json", dict(mothers=len(rows), weak_frames=84, lost=lost, totals=totals,
                 chained=cohort["chained"], cache=digest, shape_receipt=hs, source=paper.sha(Path(__file__))))
    print(totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "predict", "score"))
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    {"prepare":prepare, "predict":predict, "score":score}[args.stage](args.input, args.out)
