"""Freeze independent mother-level inputs for the four single-band arms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_single_band_recovery_recipe import audit
from scripts.single_band_recovery_recipe import scene_requests, recovery_family, render_condition


SPLITS = {"train": (26113001, 48), "validation": (26113101, 16), "test": (26113201, 16)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_one(request, directory, split, *, count_summary=False):
    p = request["p"]
    key = f'{p["root"]}_{p["index"]:02d}'
    views = []
    if split == "train":
        family = recovery_family(request)
        first = next(family)
        choices = ["move", "shape"]
        if request["line_count"] >= 2:
            choices.append("swap")
        if p["off_example"]:
            choices.append("off")
        draw = np.random.default_rng(np.random.SeedSequence([42, p["root"], p["index"]]))
        desired = str(draw.choice(choices))
        selected = [first]
        if request["line_count"]:
            for condition in family:
                if condition[0] == desired and condition[1] is not None:
                    selected.append(condition)
                    break
        for kind, waves, freq, bg in selected:
            data = render_condition(request, kind, waves, freq, bg)
            path = directory / f"{key}_{kind}.npz"
            np.savez_compressed(path, **data)
            description = dict(file=path.name, kind=kind, sha256=digest(path))
            if count_summary:
                active = data["activity"]
                description.update(source_count=len(data["physical_id"]),
                                   active_per_frame=active.sum(0).tolist(),
                                   locatable_per_frame=(active & data["position_valid"]).sum(0).tolist())
            views.append(description)
        event = None
    else:
        event = audit(request, directory, None)
        path = directory / (key + ".npz")
        views.append(dict(file=path.name, kind="reference", sha256=digest(path)))
    return dict(request=request, key=key, views=views, event=event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tracklet-training", action="store_true",
                        help="Generate a separate synthetic 0–9-source training supplement.")
    parser.add_argument("--roots", type=int, default=None,
                        help="Number of training supplement roots (1–48).")
    args = parser.parse_args()
    if args.roots is not None and (not args.tracklet_training or not 1 <= args.roots <= 48):
        parser.error("--roots requires --tracklet-training and a value from 1 to 48")
    splits = {"train": (26133001, args.roots or 48)} if args.tracklet_training else SPLITS
    for split, (start, count) in splits.items():
        directory = args.out / split
        directory.mkdir()
        plan = list(scene_requests(split, range(start, start+count), wide_counts=args.tracklet_training))
        (directory / "requests.json").write_text(json.dumps(plan))
        with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            rows = list(pool.map(partial(freeze_one, directory=directory, split=split,
                                         count_summary=args.tracklet_training), plan))
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps(rows, allow_nan=False))
        (directory / "manifest.sha256").write_text(digest(manifest))
        print(split, len(rows), digest(manifest), flush=True)


if __name__ == "__main__":
    main()
