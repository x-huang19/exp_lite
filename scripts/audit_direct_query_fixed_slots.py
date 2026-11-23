"""Upper bounds from a frozen readout. Each source must keep one distinct slot for 256 frames."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.audit_direct_query_misses import digest as sha, hit, read


def fixed_caps(eligible):
    """Maximize total source hits and simultaneous double hits separately, with truth in hindsight."""
    n = len(eligible)
    if n == 0:
        return 0, 0
    counts = eligible.sum(axis=2)
    if n == 1:
        return int(counts.max()), 0
    assert n == 2
    total = counts[0, :, None] + counts[1, None, :]
    simultaneous = eligible[0].astype(np.int16) @ eligible[1].astype(np.int16).T
    np.fill_diagonal(total, -1)
    np.fill_diagonal(simultaneous, -1)
    return int(total.max()), int(simultaneous.max())


def main(root, archive):
    run = root / "direct-line-query-32-20261123a"
    val = root / "weak-line-data-scale-formal-20261120a/data/validation"
    receipt = read(run / "readout.json")
    scores = read(archive / run.name / "validation/result.json")
    manifest = read(val / "manifest.json")
    rows = read(run / "direct-rows.json")
    assert sha(val / "manifest.json") == receipt["manifest"]
    assert sha(run / "readout.npz") == receipt["sha256"] == scores["readout_sha256"]
    assert receipt["keys"] == [r["key"] for r in manifest] == [r["key"] for r in rows]
    with np.load(run / "readout.npz") as arrays:
        hz, winner, joint = (arrays[k] for k in ("hz", "state", "prob"))
    assert hz.shape == (len(manifest), 32, 256)
    groups = defaultdict(lambda: defaultdict(Counter))
    mothers = 0
    for i, (r, row) in enumerate(zip(manifest, rows)):
        if r["background"] != "synthetic":
            continue
        mothers += 1
        view, = r["views"]
        file = val / view["file"]
        assert sha(file) == view["sha256"]
        with np.load(file) as labels:
            valid = labels["activity"] & labels["position_valid"]
            d = abs(labels["f_hz"][:, None, :] - hz[i][None, :, :])
        n = r["request"]["line_count"]
        assert n == len(valid) <= 2
        in_band = (hz[i] >= 30.) & (hz[i] <= 285.)
        geom = valid[:, None, :] & (d <= .75) & in_band
        loc = geom & (winner[i] == 0) & (joint[i] > 0.)
        gated = loc & (joint[i] > scores["threshold"])
        for stage, mask in (("geometry_only",geom),("locatable_no_score_cut",loc),("original_reports",gated)):
            flexible = hit(mask, d)
            any_hits = int(flexible.sum())
            if stage != "geometry_only":
                assert any_hits == row["scores"]["raw_hit" if stage == "locatable_no_score_cut" else "hit"]
            any_two = int((flexible.sum(axis=0) == 2).sum())
            fixed_hits, fixed_two = fixed_caps(mask)
            assert 0 <= fixed_hits <= any_hits <= row["scores"]["points"] == int(valid.sum())
            assert 0 <= fixed_two <= any_two
            for category in ("overall", ("empty","isolated","double")[n]):
                groups[category][stage].update(truth=int(valid.sum()), any_slot_hits=any_hits,
                    fixed_slot_hits_upper=fixed_hits, truth_double_frames=int((valid.sum(axis=0)==2).sum()),
                    any_two=any_two, fixed_pair_double_frames_upper=fixed_two)
    assert mothers == 2160
    for name in ("overall","isolated","double","empty"):
        assert groups[name]["original_reports"]["any_slot_hits"] == scores["b"]["scores"][name]["hit"]
        assert groups[name]["locatable_no_score_cut"]["any_slot_hits"] == scores["b"]["scores"][name]["raw_hit"]
    print(json.dumps(dict(mothers=mothers, readout_sha256=receipt["sha256"], manifest_sha256=receipt["manifest"],
        official_threshold=scores["threshold"], tolerance_hz=.75, groups=groups,
        interpretation="Hindsight best distinct slot per physical source per full 256-frame mother. "
            "Two bounds maximize source-frame hits and simultaneous double hits separately. "
            "No false-positive constraint in upper bounds; never use these assignments at inference."),
        indent=2, sort_keys=True))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
