"""Qualify split-isolated v4 master scenes before making any training windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.motion_continuity_audit import CONFIG, FS, STARTS, WINDOW, PILOT_SEED, candidate, measure, overlap_checks, render_condition
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate
from src.data.preprocess.line_scene import make_seed

CELLS = tuple(product(range(3), (12, 18), (0, 1)))
SPLITS = {"train": (28111841, 75), "validation": (28111842, 10), "test": (28111843, 30)}
CANDIDATE_LIMIT = 24
CORE = ("isolated", "near", "far")
STUDY = CONFIG.parents[2]
DS = None
OUT = None


def digest(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def requests():
    for split, (base, count) in SPLITS.items():
        for cell, (snr_band, contrast, gap_band) in enumerate(CELLS):
            for replicate in range(count):
                case = cell * count + replicate
                rng = np.random.default_rng(make_seed(base, case, 0, "render"))
                yield dict(split=split, cell=cell, case=case, screened=True, band=gap_band,
                           snr_band=snr_band, snr=float(rng.uniform(-3+3*snr_band, 3*snr_band)),
                           delta=contrast, near=float(rng.uniform(*((3.5, 4.5), (4.5, 6))[gap_band])),
                           far=float(rng.uniform(10, 14)), edge=float(rng.uniform(.8, 2)),
                           crossing=float(rng.uniform(2, 3)),
                           ramp=int(rng.integers(3, 9)), duration=int(rng.integers(24, 41)),
                           fade=float(rng.uniform(4, 8)), abrupt_stress=split == "test" and replicate == 0,
                           candidates=[make_seed(base, case*CANDIDATE_LIMIT+j, 0, "scene")
                                       for j in range(CANDIDATE_LIMIT)])


def split_seed_check(rows, development_audit):
    """Protect source and background seeds across splits and known development data."""
    config = OmegaConf.load(CONFIG).data.dataset.simulation
    past_scenes = {make_seed(config.seed, idx, epoch, "scene")
                   for epoch in range(54) for idx in range(3780)}
    past_scenes.update(make_seed(config.validation_seed, idx, 0, "scene") for idx in range(120))
    for path in (STUDY / "weak1hz_matched_a100_20261117/independent_manifest.json",
                 STUDY / "independent_20261113/manifest.json"):
        manifest = json.loads(path.read_text())
        past_scenes.update(int(row["scene_seed"]) for row in manifest["rows"])
    pilot = json.loads(development_audit.read_text())
    assert pilot["phase"] == "screened" and pilot["accepted"]
    past_scenes.update(seed for row in pilot["rows"] for seed in row["candidates"])
    past_scenes.update(make_seed(PILOT_SEED, i, 0, "scene") for i in range(24))
    names = ("scene", "noise")
    used = [past_scenes, {seed+503 for seed in past_scenes}]
    for split in SPLITS:
        candidates = [seed for row in rows if row["split"] == split for seed in row["candidates"]]
        for index, stream in enumerate((candidates, [seed+503 for seed in candidates])):
            values = set(stream)
            if len(values) != len(stream) or values & used[index]:
                raise ValueError(f"{split} {names[index]} seeds overlap within or across splits")
            used[index].update(values)
    return dict(development_scenes=len(past_scenes), disjoint=True, candidate_seeds=len(rows)*CANDIDATE_LIMIT)


def start_worker(output):
    global DS, OUT
    torch.set_num_threads(1)
    DS = DatasetOnlineGenerate(instantiate(OmegaConf.load(CONFIG).data.dataset), [], dataset_role="train")
    OUT = output


def save_master(path, rendered):
    spectrum, label, meta, _ = rendered
    tracks = meta["line_tracks"]
    freq = np.stack([t["f_emit_hz"] for t in tracks]) if tracks else np.empty((0, len(spectrum)), np.float32)
    amp = np.stack([t["amplitude"] for t in tracks]) if tracks else np.empty_like(freq)
    with path.open("xb") as stream:
        np.savez(stream, spectrum=spectrum, label=label.astype(bool), valid=meta["valid_mask"].astype(bool),
                 frequencies=freq, amplitudes=amp, roles=np.asarray([t["role"] for t in tracks]),
                 target_id=-1 if meta["target_component_id"] is None else meta["target_component_id"],
                 event=np.asarray([meta["fade_start_frame"], meta["fade_end_frame"]]), scene_id=meta["scene_id"])
    return dict(path=str(path.relative_to(OUT)), sha256=digest(path))


def qualify(row):
    attempts = []
    for seed in row["candidates"]:
        result = candidate(DS, row, seed)
        attempts.append(dict(scene_seed=seed, details={
            c: {k: v for k, v in m.items() if k in
                ("error", "clean_resolvable_fraction", "min_other_line_gap_hz", "crosses")}
            for c, m in result["renders"].items()}))
        if result["core"]:
            break
    if not result["core"]:
        return dict(row, accepted=False, attempts=attempts)
    split = row["split"]
    conditions = CORE if split == "train" else CORE + ("H0", "edge", "crossing")
    if row["abrupt_stress"]:
        conditions += ("abrupt",)
    rendered_files = {}
    reference = None
    for condition in conditions:
        rendered = render_condition(DS, row, seed, condition)
        spectrum, label, meta, raw = rendered
        noise_hash = hashlib.sha256(raw["background"].tobytes()).hexdigest()
        if condition == "isolated":
            reference = noise_hash
        if noise_hash != reference:
            raise ValueError(f"{meta['scene_id']} {condition} did not preserve matched background")
        if condition == "H0":
            if np.any(label) or not np.all(meta["valid_mask"] == 1) or meta["line_tracks"] or not np.array_equal(
                    raw["mixture"], raw["background"].astype(np.float32)):
                raise ValueError(f"{meta['scene_id']} invalid H0")
        elif condition == "abrupt":
            check = measure(rendered, True)
            if (check["max_sample_jump_db"] < 3 or not check["weak_active"] or not check["weak_positive"]
                    or abs(check["local_snr_db"] - row["snr"]) > .001 or any(overlap_checks(rendered).values())):
                raise ValueError(f"{meta['scene_id']} invalid abrupt stress event")
            result["renders"]["abrupt"] = check
        path = OUT / "masters" / split / f"{row['case']:05d}_{condition}.npz"
        rendered_files[condition] = save_master(path, rendered)
    return dict(row, accepted=True, attempts=attempts, selected_scene_seed=seed, selected_noise_seed=seed+503,
                scene_id=meta["scene_id"], measurements=result["renders"], master_files=rendered_files)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("screened_pilot", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    rows = list(requests())
    seeds = split_seed_check(rows, args.screened_pilot)
    args.output.mkdir(exist_ok=False)
    provenance = {
        str(p.relative_to(ROOT)): digest(p) for p in (
            Path(__file__).resolve(), ROOT/"scripts/motion_continuity_audit.py",
            ROOT/"src/data/preprocess/spec_augment.py", ROOT/"src/data/preprocess/line_scene.py",
            ROOT/"src/data/module/simulate_line_dataset.py", CONFIG)
    }
    input_file = args.output/"requests.json"
    write_json(input_file, dict(source_sha256=provenance, screened_pilot_sha256=digest(args.screened_pilot),
                                windows=dict(starts=STARTS, length=WINDOW, sample_rate=FS),
                                seed_audit=seeds, rows=rows))
    if args.plan_only:
        return
    for split in SPLITS:
        (args.output/"masters"/split).mkdir(parents=True)
    count = {split: [0]*len(CELLS) for split in SPLITS}
    rejected = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=start_worker, initargs=(args.output,)) as pool:
        with (args.output/"qualification.jsonl").open("x", buffering=1) as stream:
            for i, row in enumerate(pool.map(qualify, rows)):
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                if row["accepted"]:
                    count[row["split"]][row["cell"]] += 1
                else:
                    rejected.append((row["split"], row["case"]))
                if i % 24 == 0:
                    print(f"finished {i+1}/{len(rows)} rejected={len(rejected)}", flush=True)
    passed = not rejected and all(all(n == per_cell for n in count[split])
                                  for split, (_, per_cell) in SPLITS.items())
    status = dict(state="data_accepted" if passed else "data_failed", groups=count, failures=rejected,
                  n_mothers={split: sum(v) for split, v in count.items()}, elapsed_s=time.monotonic()-start,
                  requests_sha256=digest(input_file), realized_manifest_sha256=digest(args.output/"qualification.jsonl"),
                  training_windows_per_epoch=5400, validation_test_window_score_ownership="first until 192; second thereafter")
    write_json(args.output/"data_status.json", status)
    print(json.dumps(status), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
