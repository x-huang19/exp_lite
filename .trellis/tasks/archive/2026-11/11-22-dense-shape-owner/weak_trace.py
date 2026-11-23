"""Read the saved H pairs only at the 84 predeclared weak frames."""
from pathlib import Path
import sys

import numpy as np

from scripts import dense_shape_owner as owner

base, out = map(Path, sys.argv[1:])
formal, records, ref, table, digest = owner.inputs(base)
result = owner.paper.read(out/"result.json")
assert result["cache"] == digest
pairs = np.load(out/"pairs.npy")
profiles = np.load(out/"shapes.npy", mmap_mode="r")
trace = []
for m, entry in enumerate(ref):
    if not entry["weak"]:
        continue
    row = records[entry["index"]]
    sample = owner.load_npz(formal/entry["file"])
    _, _, weak = owner.paper.targets(row, sample)
    hz, p = table[entry["index"]].transpose(0,2,1)
    lo, hi = pairs[:,0].searchsorted([m, m+1])
    selected = np.isin(pairs[lo:hi,1], weak[:,0])
    kept = owner.adjudicate(sample["mixture"], pairs[lo:hi,1:][selected], profiles[lo:hi][selected], hz, p)
    for t, cell in weak:
        truth = sample["f_hz"][:,t]
        assert (sample["activity"][:,t] & sample["position_valid"][:,t]).all()
        item = dict(key=row["key"], frame=int(t), truth=float(truth[0]), cell=int(cell))
        for name, pr in (("raw",p), ("owner",kept)):
            cells = np.flatnonzero(pr[t] > owner.paper.THRESHOLD)
            matched = owner.frame.match_frame(abs(truth[:,None]-hz[t,cells])) if len(cells) else [-1]*len(truth)
            weak_cell = None if matched[0] < 0 else int(cells[matched[0]])
            item[name] = dict(exact=bool(pr[t,cell] > owner.paper.THRESHOLD), cell=weak_cell,
                              hz=None if weak_cell is None else float(hz[t,weak_cell]))
        trace.append(item)
lost = [r for r in trace if r["raw"]["exact"] and not r["owner"]["exact"]]
assert len(trace) == 84 and [(r["key"],r["frame"],r["cell"]) for r in lost] == [
    (r["key"],r["frame"],r["cell"]) for r in result["lost"]]
owner.publish_json(out/"weak-trace.json",trace)
print("physical matches", [sum(r[n]["hz"] is not None for r in trace) for n in ("raw","owner")],
      "physical matches in lost exact hits", [sum(r[n]["hz"] is not None for r in lost) for n in ("raw","owner")])
print(lost[0])
