"""One offline neighboring-frame veto for the frozen single-frame merge."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import dense_shape_owner as owner
from scripts.audit_single_band_scale_development import sha


def side_support(hz, score, pairs, direction):
    """Test existence of two resolved, order-preserving continuations on one side."""
    t, c = pairs.T
    adjacent_t = t + direction
    available = (adjacent_t >= 0) & (adjacent_t < len(hz))
    adjacent_t = adjacent_t.clip(0, len(hz)-1)
    # Each sub-bin prediction is within half a grid cell of its owner.
    # With the frozen 0.75 Hz tolerance, only the same or adjacent cells can link.
    def extrema(cell, low):
        indices = cell[:, None] + np.arange(-1, 2)
        valid = (indices >= 0) & (indices < hz.shape[1])
        indices = indices.clip(0, hz.shape[1]-1)
        linked = hz[adjacent_t[:, None], indices]
        valid &= score[adjacent_t[:, None], indices] > owner.paper.THRESHOLD
        valid &= abs(linked - hz[t, cell, None]) <= owner.RADIUS
        if low:
            return np.min(np.where(valid, linked, np.inf), axis=1)
        return np.max(np.where(valid, linked, -np.inf), axis=1)
    low, high = extrema(c, True), extrema(c+1, False)
    return available & (high-low > owner.RADIUS)


def protect(hz, score, single, pairs):
    before = side_support(hz, score, pairs, -1)
    after = side_support(hz, score, pairs, 1)
    t, c = pairs.T
    merged = (single[t,c] <= owner.paper.THRESHOLD) | (single[t,c+1] <= owner.paper.THRESHOLD)
    restored = merged & before & after
    temporal = single.copy()
    time, left = t[restored], c[restored]
    temporal[time,left] = score[time,left]
    temporal[time,left+1] = score[time,left+1]
    return temporal, before, after, restored


def score_readout(r, s, hz, p, targets):
    counts = owner.paper.pixel_counts(p, *targets)
    scene = owner.frame.prepare(r, s, hz.T, p.T, floor=owner.paper.THRESHOLD)
    matched = owner.frame.score_scene(scene, owner.paper.THRESHOLD)
    return dict(counts, duplicates=matched["duplicates"], physical_hits=matched["hit"])


def distinct_pairs(sample, pairs, hz):
    """Offline labels, following dense_shape_owner.diagnostics exactly."""
    t, c = pairs.T
    valid = sample["activity"] & sample["position_valid"]
    f = sample["f_hz"][:,t]
    low = valid[:,t] & (abs(f - hz[t,c]) <= owner.frame.TOLERANCE_HZ)
    high = valid[:,t] & (abs(f - hz[t,c+1]) <= owner.frame.TOLERANCE_HZ)
    complete = ~(sample["activity"][:,t] & ~valid[:,t]).any(axis=0)
    return complete & (low.sum(axis=0)==1) & (high.sum(axis=0)==1) & ~(low & high).any(axis=0)


def evaluate(base, out):
    prev = base/"dense-shape-owner-20261122a"
    old = owner.paper.read(prev/"result.json")
    old_rows = owner.paper.read(prev/"mother-counts.json")
    cohort = owner.paper.read(prev/"cohort.json")
    formal, records, refs, cache, digest = owner.inputs(base)
    assert digest == old["cache"] == cohort["cache"]
    assert sha(prev/"shapes.npy") == old["shape_receipt"]["sha256"]
    assert sha(prev/"cohort.json") == old["shape_receipt"]["cohort"]
    assert sha(prev/"pairs.npy") == cohort["indices"]
    assert sha(Path(owner.__file__)) == old["source"]
    pairs = np.load(prev/"pairs.npy")
    profiles = np.load(prev/"shapes.npy", mmap_mode="r")
    rows, pair_trace, weak_trace = [], [], []
    for m, e in enumerate(refs):
        i, key = e["index"], e["key"]
        r = records[i]
        assert key == r["key"] == old_rows[m]["key"] and cohort["items"][m] == dict(index=i,key=key)
        path = formal / e["file"]
        assert sha(path) == r["views"][0]["sha256"]
        s = owner.load_npz(path)
        hz, p = cache[i].transpose(0, 2, 1)
        start, stop = pairs[:,0].searchsorted([m,m+1])
        cells = pairs[start:stop,1:]
        single = owner.adjudicate(s["mixture"], cells, profiles[start:stop], hz, p)
        temporal, before, after, restored = protect(hz, p, single, cells)
        targets = owner.paper.targets(r, s)
        reference = score_readout(r, s, hz, single, targets)
        assert reference == old_rows[m]["owner"]
        counts = score_readout(r, s, hz, temporal, targets)
        distinct = np.flatnonzero(distinct_pairs(s, cells, hz))
        assert len(distinct) == old_rows[m]["stats"].get("distinct_sources_merged", 0)
        for k in distinct:
            t, c = cells[k]
            assert np.count_nonzero(single[t,c:c+2] > owner.paper.THRESHOLD) == 1
            pair_trace.append(dict(key=key, frame=int(t), cell=int(c), before=bool(before[k]),
                                   after=bool(after[k]), protected=bool(restored[k])))
        for t,c in targets[2]:
            weak_trace.append(dict(key=key, frame=int(t), cell=int(c),
                                   raw=bool(p[t,c] > owner.paper.THRESHOLD),
                                   single=bool(single[t,c] > owner.paper.THRESHOLD),
                                   temporal=bool(temporal[t,c] > owner.paper.THRESHOLD)))
        rows.append(dict(key=key, single=reference, temporal=counts, restored_pairs=int(restored.sum())))
    assert len(pair_trace)==20 and len(weak_trace)==84
    assert sum(w["raw"] for w in weak_trace)==83 and sum(w["single"] for w in weak_trace)==75
    assert [(w["key"],w["frame"],w["cell"]) for w in weak_trace if w["raw"] and not w["single"]] == [
        (w["key"],w["frame"],w["cell"]) for w in old["lost"]]
    assert all(w["raw"] >= w["temporal"] >= w["single"] for w in weak_trace)
    totals = Counter()
    for row in rows:
        totals.update(row["temporal"])
    summary = dict(mothers=len(rows), raw=old["totals"]["raw"], single=old["totals"]["owner"], temporal=totals,
                   distinct_pairs=len(pair_trace), protected=sum(r["protected"] for r in pair_trace),
                   distinct_mothers=len({r["key"] for r in pair_trace}),
                   restored_pairs=sum(r["restored_pairs"] for r in rows), cache=digest,
                   previous_result=sha(prev/"result.json"), source=sha(Path(__file__)))
    for name, value in (("mothers",rows),("distinct-pairs",pair_trace),("weak-frames",weak_trace),("result",summary)):
        owner.publish_json(out/(name+".json"), value)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    evaluate(args.base, args.out)
