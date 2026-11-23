"""Render the v3 recovery corpus and check same-frame one-bin peak challenges."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from scripts import trajectory_attribution_v2 as v2
from scripts.audit_attribution_training_inputs import pair_observations, write_json
from scripts.attribution_training_gate_probe import load_pair
from scripts.motion_calibrated_train import sha
from src.data.preprocess.trajectory_attribution_v2 import parameters


AM_GRADES = ("steady", "moderate", "strong_pressure")
AM_DEPTHS = ((.1, .3), (.55, 1.3), (1.6, 2.4))
FREQUENCY_MODES = ("steady", "light", "drift")


def rng(root, index, stream):
    return np.random.default_rng(np.random.SeedSequence([3, root, index, stream]))


def natural_parameters(role, root, count):
    grades = rng(root, 0, 0).permutation(np.repeat(np.arange(3), count // 3))
    if len(grades) != count:
        raise ValueError("natural count must divide equally among the three AM grades")
    for index, grade in enumerate(grades):
        p = parameters(root, index)
        p.update(version=3, split=role, fixed_input_tiles=True, am_grade=AM_GRADES[grade],
                 am_log_depth=float(rng(root, index, 1).uniform(*AM_DEPTHS[grade])))
        if role != "development" and p["recording"] is not None:
            p.update(recording=None, recipe="colored")
        yield p


def challenge_parameters(role, root, index, direction, method):
    p = parameters(root, index)
    draw = rng(root, index, 2)
    gap = float(draw.uniform(1.53, 1.70))
    center = np.rint(p["center_hz"]) + direction * draw.uniform(-.09, .04)
    p.update(version=3, split=role, method=method, fixed_input_tiles=True, layer="near",
             center_hz=float(center), side=direction, direction=direction, spacing_hz=gap,
             frequency_mode="steady", anchor_contrast_db=float(draw.uniform(-3., 0.)),
             weak_snr_1hz_db=float(draw.uniform(2., 6.)), move_onset_s=p["onset_s"]-.5,
             move_duration_s=p["duration_s"], move_delta_hz=direction*.40*gap,
             swap_onset_s=p["onset_s"], swap_db=float(draw.uniform(6., 10.)),
             recording=None, recipe=("white", "colored")[index % 2])
    if method == "same-bin-v2-neighbor-valley":
        p.update(neighbor_onset_s=p["onset_s"]-.5, neighbor_duration_s=p["duration_s"]+1,
                 neighbor_depth_db=min(12., p["depth_db"]))
    return p


def challenge_scene(p, bins):
    cases = load_pair(p)
    arrays, peaks, _ = pair_observations(p, cases)
    delta = bins * p["direction"]
    equal = (peaks["move"] - peaks["reference"] == delta) & (peaks["swap"] - peaks["reference"] == delta)
    hits = np.flatnonzero(arrays["real_supported"] & arrays["fake_supported"] & equal)
    archive = {}
    if hits.size:
        path = v2.OUTPUT / f"{p['root']}_{p['index']:02d}.npz"
        arrays["matched_frames"] = hits
        with path.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
        archive = dict(file=path.name, file_sha256=sha(path), matched_frame_indices=hits.tolist(),
                       continuous_move_hz=(arrays["moved_target_hz"][hits]
                                           - arrays["reference_target_hz"][hits]).tolist())
    return dict(parameters=p, ref_true_frames=int(arrays["real_supported"].sum()),
                ref_fake_frames=int(arrays["fake_supported"].sum()), same_bin_frames=int(hits.size),
                background_sha256=v2.signature(cases["reference"][2]),
                source_sha256={c: [v2.signature(w, f) for w, f in zip(waves, frequency)]
                               for c, (waves, frequency, _) in cases.items()}, **archive)


def natural_scene(p, resume_from):
    filename = f"{p['root']}_{p['index']:02d}.npz"
    existing = resume_from / filename if resume_from is not None else None
    if existing is None or not existing.is_file():
        return v2.one_scene(p)
    row = v2.one_scene(p, emit=False)
    with np.load(existing, allow_pickle=False) as arrays:
        assert v2.signature(*(arrays[key] for key in arrays.files)) == row["arrays_sha256"], existing
    os.link(existing, v2.OUTPUT / filename)
    return dict(row, reused_verified_archive=True)


def render_natural(config, role, data, output, workers, resume_from):
    group = config["natural"][role]
    params = [p for root in group["roots"] for p in natural_parameters(role, root, group["mothers_per_root"])]
    with ProcessPoolExecutor(workers, initializer=v2.initializer, initargs=(data, output)) as pool:
        rows = list(pool.map(natural_scene, params, [resume_from]*len(params)))
    signatures = {r["arrays_sha256"] for r in rows}
    assert len(signatures) == len(rows)
    for r in rows:
        r["file_sha256"] = sha(output / r["file"])
    coverage = Counter((r["parameters"]["root"], r["parameters"]["frequency_mode"],
                        r["parameters"]["am_grade"], r["parameters"]["side"],
                        r["conditions"]["shape"]["accepted"]) for r in rows)
    accepted_cells = {(mode, grade) for _, mode, grade, _, accepted in coverage if accepted}
    with ProcessPoolExecutor(1, initializer=v2.initializer, initargs=(data, output)) as pool:
        indices = [len(params)-1, len(params)//2, 0]
        replay = [pool.submit(v2.one_scene, params[i], False).result() for i in indices]
    for i, r in zip(indices, replay):
        assert all(r[key] == rows[i][key] for key in ("arrays_sha256", "conditions", "background_sha256"))
    write_json(output / "manifest.json", dict(
        numpy=np.__version__, role=role, mothers=rows, replay_rows=indices,
        complete_shape_grid=len(accepted_cells) == len(FREQUENCY_MODES)*len(AM_GRADES),
        shape_coverage=[dict(root=root, mode=mode, grade=grade, side=side, accepted=ok, mothers=count)
                        for (root, mode, grade, side, ok), count in sorted(
                            coverage.items(), key=lambda item: str(item[0]))],
    ))


def render_challenge(config, role, data, output, workers, method):
    if role == "test" and method != "same-bin-v2-neighbor-valley":
        raise ValueError("independent challenge requires the frozen development recipe")
    spec = config["challenge"]
    params = [challenge_parameters(role, root, i, int(direction), method)
              for direction, roots in spec[role].items()
              for root in roots for i in range(spec["attempts_per_root"])]
    with ProcessPoolExecutor(workers, initializer=v2.initializer, initargs=(data, output)) as pool:
        rows = list(pool.map(challenge_scene, params, [spec["peak_shift_bins"]] * len(params)))
    groups = []
    for direction, roots in spec[role].items():
        for root in roots:
            group = [r for r in rows if r["parameters"]["root"] == root]
            groups.append(dict(root=root, direction=int(direction), attempts=len(group),
                               real=sum(r["ref_true_frames"] > 0 for r in group),
                               fake=sum(r["ref_fake_frames"] > 0 for r in group),
                               matched=sum(r["same_bin_frames"] > 0 for r in group)))
    passes = all(sum(g["matched"] for g in groups if g["direction"] == int(direction))
                 >= spec["min_mothers_per_direction"] for direction in spec[role])
    with ProcessPoolExecutor(1, initializer=v2.initializer, initargs=(data, output)) as pool:
        # Successful files must be independently replayable without overwriting their archives.
        for direction in spec[role]:
            hit = next((r for r in rows if r["parameters"]["direction"] == int(direction) and r["same_bin_frames"]), None)
            if hit:
                p = hit["parameters"]
                replay = pool.submit(replay_challenge, p).result()
                assert replay == hit["source_sha256"]
    write_json(output / "manifest.json", dict(role=role, method=method, passes_gate=passes, groups=groups, rows=rows))


def replay_challenge(p):
    return {c: [v2.signature(w, f) for w, f in zip(waves, frequency)]
            for c, (waves, frequency, _) in load_pair(p).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("kind", choices=("natural", "challenge"))
    parser.add_argument("role")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume-from", type=Path, help="verified partial natural corpus on the same filesystem")
    parser.add_argument("--challenge-recipe", choices=("same-bin-v1", "same-bin-v2-neighbor-valley"),
                        default="same-bin-v1")
    args = parser.parse_args()
    config = json.loads(args.plan.read_text())
    roots = [root for group in config["natural"].values() for root in group["roots"]]
    roots += [root for role in ("development", "test") for values in config["challenge"][role].values() for root in values]
    assert len(roots) == len(set(roots)) and set(roots).isdisjoint(range(19111901, 19111913))
    args.output.mkdir()
    if args.kind == "natural":
        render_natural(config, args.role, args.data, args.output, args.workers, args.resume_from)
    else:
        if args.resume_from is not None:
            parser.error("--resume-from is only supported by natural rendering")
        render_challenge(config, args.role, args.data, args.output, args.workers, args.challenge_recipe)


if __name__ == "__main__":
    main()
