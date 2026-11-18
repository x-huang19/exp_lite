"""Generate, qualify and publish one deterministic training epoch on local disk."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from omegaconf import OmegaConf

import scripts.motion_continuity_freeze as freeze
from scripts.motion_continuity_audit import CONFIG, FS, STARTS, WINDOW, measure, overlap_checks, render_condition, spectrum
from scripts.motion_continuity_mixture_pilot import BACKGROUNDS, BOUNDS
from src.data.preprocess.line_scene import make_seed

EPOCHS = 54
MOTHERS_PER_CELL = 60
MOTHERS = MOTHERS_PER_CELL * len(freeze.CELLS)
ATTEMPTS = 48
SEED = 28111891
STUDY = CONFIG.parents[2]
SOURCES = (
    "scripts/motion_continuity_online.py",
    "scripts/motion_continuity_audit.py",
    "scripts/motion_continuity_freeze.py",
    "scripts/motion_continuity_mixture_pilot.py",
    "src/data/module/simulate_line_dataset.py",
    "src/data/module/continuity_master_dataset.py",
    "src/data/module/continuity_online_dataset.py",
    "src/data/preprocess/spec_augment.py",
    "src/data/preprocess/line_scene.py",
)


def read_json(path):
    return json.loads(path.read_text())


def initialize(root, frozen):
    frozen = frozen.resolve()
    request = read_json(frozen/"requests.json")
    accepted = read_json(frozen/"data_status.json")
    assert accepted["state"] == "data_accepted"
    frozen_hash = {name: freeze.digest(frozen/name) for name in
                   ("requests.json", "qualification.jsonl", "data_status.json")}
    assert frozen_hash["requests.json"] == accepted["requests_sha256"]
    assert frozen_hash["qualification.jsonl"] == accepted["realized_manifest_sha256"]
    blocked = {seed for row in request["rows"] for seed in row["candidates"]}
    for archive in ("continuity_data_audit_20261118/pilot2/pilot_manifest.json",
                    "continuity_mixture_pilot_20261118/requests.json"):
        document = read_json(STUDY/archive)
        rows = document["rows"] if isinstance(document, dict) else document
        blocked.update(seed for row in rows for seed in row["candidates"])
    historical = OmegaConf.load(CONFIG).data.dataset.simulation
    blocked.update(make_seed(historical.seed, scene, epoch, "scene")
                   for epoch in range(54) for scene in range(3780))
    blocked.update(make_seed(historical.validation_seed, scene, 0, "scene") for scene in range(120))
    for archive in ("weak1hz_matched_a100_20261117/independent_manifest.json",
                    "independent_20261113/manifest.json"):
        blocked.update(int(row["scene_seed"]) for row in read_json(STUDY/archive)["rows"])
    count = EPOCHS*MOTHERS*ATTEMPTS
    # An odd multiplier permutes the 32-bit integer space. Reserve the complete
    # pool before rendering so epoch order and worker scheduling cannot change it.
    rank = np.arange(count + len(blocked), dtype=np.uint64)
    permutation = ((rank*2654435761 + SEED) & 0xffffffff).astype(np.uint32)
    seeds = permutation[~np.isin(permutation, np.asarray(sorted(blocked), dtype=np.uint32))][:count]
    assert len(seeds) == count and len(np.unique(seeds)) == count
    assert not np.isin(seeds, np.asarray(sorted(blocked), dtype=np.uint32)).any()
    root.mkdir()
    np.save(root/"candidate_seeds.npy", seeds.reshape(EPOCHS, MOTHERS, ATTEMPTS))
    freeze.write_json(root/"plan.json", dict(
        version="v4_online_master_v1", epochs=EPOCHS, mothers_per_epoch=MOTHERS, attempts=ATTEMPTS,
        frozen_root=str(frozen), frozen_hash=frozen_hash, blocked_scenes=len(blocked), reserved_scenes=count,
        candidate_pool_sha256=freeze.digest(root/"candidate_seeds.npy"), order_seed=SEED,
        source_sha256={path: freeze.digest(ROOT/path) for path in SOURCES},
        reference_config_sha256=freeze.digest(CONFIG)))


def epoch_requests(epoch, seed_rows):
    for cell, (snr_band, contrast, gap_band) in enumerate(freeze.CELLS):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, epoch, cell]))
        h0 = ((23, 11, 11), (22, 12, 11), (22, 11, 12), (23, 11, 11))[(cell+epoch) % 4]
        combinations = [(name, j < quota) for name, size, quota in zip(BACKGROUNDS, (30, 15, 15), h0)
                        for j in range(size)]
        for replicate, index in enumerate(rng.permutation(MOTHERS_PER_CELL)):
            case = cell*MOTHERS_PER_CELL + replicate
            background, include_h0 = combinations[index]
            placement = (replicate + epoch + cell) % len(BOUNDS)
            yield dict(split="train", epoch=epoch, case=case, cell=cell, snr_band=snr_band,
                       band=gap_band, screened=True, background_type=background, include_h0=include_h0,
                       event_bounds=BOUNDS[placement], placement=placement,
                       snr=float(rng.uniform(-3+3*snr_band, 3*snr_band)),
                       delta=float(rng.uniform(contrast-2, contrast+2)),
                       near=float(rng.uniform(*((3.5, 4.5), (4.5, 6))[gap_band])),
                       far=float(rng.uniform(10, 14)), duration=int(rng.integers(24, 41)),
                       ramp=int(rng.integers(3, 9)), fade=float(rng.uniform(4, 8)),
                       candidates=[int(seed) for seed in seed_rows[case]])


def signatures(rendered):
    _, _, meta, raw = rendered
    return (hashlib.sha256(raw["background"]).hexdigest(),
            tuple(hashlib.sha256(wave).hexdigest() for wave in raw["waves"][:meta["num_lines"]
                  - int(meta["variant"] == "C")]))


def noise_only_from_mother(rendered):
    spec, label, meta, raw = rendered
    # The accepted isolated condition already contains the calibrated H0 noise.
    waveform = raw["background"].astype(np.float32)
    h0 = spectrum(waveform)
    if h0.shape != spec.shape:
        raise ValueError("H0 and parent spectrum shapes differ")
    for start in STARTS:
        if not np.array_equal(spectrum(waveform[start*FS:(start+WINDOW)*FS]), h0[start:start+WINDOW]):
            raise ValueError("H0 window spectrum changed")
    return (h0, np.zeros_like(label),
            dict(meta, line_tracks=[], target_component_id=None, valid_mask=np.ones_like(label)), {})


def qualify_mother(row):
    attempts = []
    for seed in row["candidates"]:
        items, measures = {}, {}
        reference = None
        for condition in freeze.CORE:
            item = render_condition(freeze.DS, row, seed, condition)
            check = measure(item, True)
            if check["clean_resolvable_fraction"] < .9 or check.get("crosses", False):
                attempts.append(dict(seed=seed, rejected=condition, resolvable=check["clean_resolvable_fraction"]))
                break
            if not check["label_exact"] or not check["weak_positive"]:
                attempts.append(dict(seed=seed, rejected=condition, reason="source_grid_label_mismatch"))
                break
            observed = signatures(item)
            if reference is None:
                reference = observed
            if (observed != reference or not check["weak_active"]
                    or abs(check["local_snr_db"]-row["snr"]) > .001
                    or (condition != "isolated" and abs(check["weak_neighbor_delta_db"]-row["delta"]) > .001)):
                raise ValueError(f"mother {seed} failed paired signal, label or SNR integrity")
            items[condition], measures[condition] = item, check
        if len(items) == len(freeze.CORE):
            break
    else:
        return dict(row, accepted=False, attempts=attempts)
    for condition, item in items.items():
        errors = overlap_checks(item)
        if any(errors.values()) or measures[condition]["window_boundary_max_sample_jump_db"] > .001:
            raise ValueError(f"mother {seed} failed waveform or overlap checks")
        measures[condition]["overlap"] = errors
    if row["include_h0"]:
        items["H0"] = noise_only_from_mother(items["isolated"])
        measures["H0"] = dict(negative_pixels=items["H0"][1].size, overlap_exact=True)
    files = {condition: freeze.save_master(freeze.OUT/"masters"/f"{row['case']:04d}_{condition}.npz", item)
             for condition, item in items.items()}
    return dict(row, accepted=True, attempts=attempts, selected_scene_seed=seed, selected_noise_seed=seed+503,
                scene_id=items["isolated"][2]["scene_id"], measurements=measures, master_files=files)


def verified_prefix(previous, stage, rows):
    """Reuse only completed rows from an interrupted run of the same requests."""
    old_requests = read_json(previous/"requests.json")["rows"]
    if old_requests != json.loads(json.dumps(rows)):
        raise ValueError("cannot reuse a different epoch's requests")
    accepted = []
    for line in (previous/"qualification.jsonl").read_text().splitlines():
        old = json.loads(line)
        if not old["accepted"] or any(old[k] != val for k, val in old_requests[len(accepted)].items()):
            raise ValueError("invalid reusable prefix")
        for data in old["master_files"].values():
            src, dest = previous/data["path"], stage/data["path"]
            if freeze.digest(src) != data["sha256"]:
                raise ValueError(f"reusable master changed: {src}")
            shutil.copyfile(src, dest)
            if freeze.digest(dest) != data["sha256"]:
                raise ValueError(f"reusable copy differs: {dest}")
        accepted.append(old)
    return accepted


def produce(root, epoch, workers, reuse_prefix=None):
    plan = read_json(root/"plan.json")
    if not 0 <= epoch < plan["epochs"]:
        raise ValueError(f"epoch outside reserved pool: {epoch}")
    target = root/f"epoch{epoch:02d}"
    with (root/f"epoch{epoch:02d}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            assert read_json(target/"data_status.json")["state"] == "data_accepted"
            return
        started = time.monotonic()
        assert all(freeze.digest(ROOT/path) == digest for path, digest in plan["source_sha256"].items())
        assert freeze.digest(CONFIG) == plan["reference_config_sha256"]
        assert freeze.digest(root/"candidate_seeds.npy") == plan["candidate_pool_sha256"]
        assert all(freeze.digest(Path(plan["frozen_root"])/key) == digest
                   for key, digest in plan["frozen_hash"].items())
        stage = target.with_suffix(".staging")
        stage.mkdir()
        (stage/"masters").mkdir()
        pool = np.load(root/"candidate_seeds.npy", mmap_mode="r")
        rows = list(epoch_requests(epoch, pool[epoch]))
        request_path, manifest = stage/"requests.json", stage/"qualification.jsonl"
        freeze.write_json(request_path, dict(epoch=epoch, plan_sha256=freeze.digest(root/"plan.json"),
                          windows=dict(starts=STARTS, length=WINDOW, sample_rate=FS), rows=rows))
        reused = verified_prefix(reuse_prefix, stage, rows) if reuse_prefix is not None else []
        if reused:
            print(f"reused {len(reused)} previously audited mothers", flush=True)
        failed, counts, mothers = [], Counter(), set()
        with ProcessPoolExecutor(max_workers=workers, initializer=freeze.start_worker, initargs=(stage,)) as executor:
            with manifest.open("x", buffering=1) as stream:
                from itertools import chain
                for i, row in enumerate(chain(reused, executor.map(qualify_mother, rows[len(reused):]))):
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    if row["accepted"]:
                        mothers.add(row["selected_scene_seed"])
                        counts.update((row["cell"], row["background_type"], c) for c in row["master_files"])
                    else:
                        failed.append(row["case"])
                    if (i+1) % 60 == 0:
                        print(f"epoch {epoch}: {i+1}/{len(rows)} mothers, rejected slots {len(failed)}", flush=True)
        accepted = not failed and len(mothers) == MOTHERS and sum(counts.values()) == 2700
        expected = Counter((r["cell"], r["background_type"], c)
                           for r in rows for c in (*freeze.CORE, *(("H0",) if r["include_h0"] else ())))
        accepted = accepted and counts == expected
        status = dict(state="data_accepted" if accepted else "data_failed", epoch=epoch, failed=failed,
                      mothers=len(mothers), windows=2*sum(counts.values()), elapsed_seconds=time.monotonic()-started,
                      reused_mothers=len(reused),
                      requests_sha256=freeze.digest(request_path), realized_manifest_sha256=freeze.digest(manifest),
                      counts=[dict(cell=cell, background=bg, condition=c, masters=n)
                              for (cell, bg, c), n in sorted(counts.items())])
        freeze.write_json(stage/"data_status.json", status)
        if not accepted:
            raise RuntimeError(f"epoch {epoch}: qualification or quota failed; see {stage}")
        os.rename(stage, target)
        print(f"epoch {epoch} published: {status['windows']} windows in {status['elapsed_seconds']:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("root", type=Path)
    init.add_argument("frozen", type=Path)
    run = sub.add_parser("produce")
    run.add_argument("root", type=Path)
    run.add_argument("epoch", type=int)
    run.add_argument("--workers", type=int, default=12)
    run.add_argument("--reuse-prefix", type=Path)
    args = parser.parse_args()
    if os.geteuid() != 0:
        raise PermissionError("execute the data producer as root inside the container")
    if args.command == "init":
        initialize(args.root.resolve(), args.frozen)
    else:
        produce(args.root.resolve(), args.epoch, args.workers, args.reuse_prefix)


if __name__ == "__main__":
    main()
