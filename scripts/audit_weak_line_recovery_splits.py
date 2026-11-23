"""Verify frozen recovery manifests and summarize data coverage before training."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.audit_attribution_training_inputs import write_json
from scripts.motion_calibrated_train import sha


def verify_natural(path, role, spec, seen_background):
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = manifest["mothers"]
    counts = Counter(r["parameters"]["root"] for r in rows)
    assert counts == {root: spec["mothers_per_root"] for root in spec["roots"]}
    assert manifest["role"] == role and manifest["complete_shape_grid"]
    keys, backgrounds, paired = set(), set(), Counter()
    coverage = Counter()
    for row in rows:
        p = row["parameters"]
        key = (p["root"], p["index"])
        assert key not in keys and key[0] in counts and p["split"] == role
        keys.add(key)
        assert p["recording"] is None or role == "development", key
        bg = row["background_sha256"]
        assert bg not in backgrounds and bg not in seen_background, key
        backgrounds.add(bg)
        file = path / row["file"]
        assert row["file_sha256"] == sha(file), file
        cover = row["conditions"]["shape"]["accepted"]
        coverage[p["frequency_mode"], p["am_grade"], cover] += 1
        for condition, entry in row["conditions"].items():
            paired[condition, entry.get("reason", "accepted")] += 1
    seen_background.update(backgrounds)
    return dict(sha256=sha(manifest_path), path=str(path), mothers=len(rows), roots=sorted(counts),
                accounted_conditions=[dict(condition=c, outcome=outcome, mothers=n)
                                      for (c, outcome), n in sorted(paired.items())],
                shape_cells=[dict(frequency=f, modulation=a, success=ok, mothers=n)
                             for (f, a, ok), n in sorted(coverage.items())],
                reused_verified_archives=sum(bool(r.get("reused_verified_archive")) for r in rows))


def verify_challenge(path, spec, seen_background):
    manifest_path = path / "manifest.json"
    m = json.loads(manifest_path.read_text())
    assert m["role"] == "test" and m["passes_gate"]
    expected_keys = {(root, index, int(direction))
                     for direction, roots in spec["test"].items() for root in roots
                     for index in range(spec["attempts_per_root"])}
    actual_keys = {(p["root"], p["index"], p["direction"])
                   for p in (r["parameters"] for r in m["rows"])}
    assert actual_keys == expected_keys and len(actual_keys) == len(m["rows"])
    totals = Counter()
    for row in m["rows"]:
        direction = row["parameters"]["direction"]
        totals[direction, "all"] += 1
        bg = row["background_sha256"]
        assert bg not in seen_background
        seen_background.add(bg)
        hashes = row["source_sha256"]
        assert hashes["reference"][0] == hashes["swap"][0]
        assert hashes["reference"][1] == hashes["move"][1]
        if not row["same_bin_frames"]:
            continue
        file = path / row["file"]
        assert row["file_sha256"] == sha(file), file
        with np.load(file, allow_pickle=False) as saved:
            f = saved["matched_frames"]
            assert len(f) == row["same_bin_frames"]
            for contrast in ("move", "swap"):
                delta = saved[f"{contrast}_peak_hz"][f] - saved["reference_peak_hz"][f]
                assert np.all(delta == direction * spec["peak_shift_bins"])
            assert (saved["real_supported"][f] & saved["fake_supported"][f]).all()
        totals[direction, "accepted"] += 1
    for direction, roots in spec["test"].items():
        d = int(direction)
        assert totals[d, "all"] == len(roots)*spec["attempts_per_root"]
        assert totals[d, "accepted"] >= spec["min_mothers_per_direction"]
    return dict(sha256=sha(manifest_path), path=str(path), groups=m["groups"], attempts=len(m["rows"]),
                accepted=sum(n for (d, tag), n in totals.items() if tag == "accepted"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "development", "train", "validation", "test", "challenge", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    seen_background = set()
    natural = {role: verify_natural(getattr(args, role), role, spec, seen_background)
               for role, spec in plan["natural"].items()}
    challenge = verify_challenge(args.challenge, plan["challenge"], seen_background)
    write_json(args.output, dict(plan_sha256=sha(args.plan), natural=natural, challenge=challenge,
                                 total_background_hashes=len(seen_background),
                                 independent_recording_status="source verification pending"))


if __name__ == "__main__":
    main()
