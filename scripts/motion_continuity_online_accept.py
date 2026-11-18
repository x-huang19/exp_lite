"""Audit one complete accepted epoch through the real B/C training loaders."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from lightning_fabric.utilities.data import _set_sampler_epoch

from scripts.motion_continuity_freeze import digest, write_json
from scripts.motion_continuity_online import BACKGROUNDS, epoch_requests, read_json
from scripts.motion_continuity_train import read_arm
from src.build import build_dataset


def check_files(base, rows):
    files = [f for row in rows for f in row["master_files"].values()]
    assert len(files) == len({f["path"] for f in files}) == 2700

    def verify(info):
        path = base/info["path"]
        if digest(path) != info["sha256"]:
            raise ValueError(f"cached master changed: {path}")
        return path.stat().st_size

    with ThreadPoolExecutor(max_workers=6) as pool:
        return sum(pool.map(verify, files))


def overlap_digest(sample, label, valid, tracks, start):
    overlap = slice(128, 256) if start == 0 else slice(0, 128)
    h = hashlib.sha256()
    for value in (sample[overlap], label[overlap], valid[overlap]):
        h.update(value.contiguous().numpy().tobytes())
    for track in tracks:
        for key in ("f_emit_hz", "amplitude", "active", "weak"):
            h.update(np.ascontiguousarray(track[key][overlap]).tobytes())
    return h.hexdigest()


def consume(cfg, epoch):
    dm = build_dataset(cfg)
    loader = dm.train_dataloader()
    assert len(dm.valid_set) == 960 and len(loader) == 270 and loader.batch_size == 20
    _set_sampler_epoch(loader, epoch)
    order, contents = hashlib.sha256(), hashlib.sha256()
    pending = {}
    counts = Counter()
    seen = set()
    waits = []
    start = time.perf_counter()
    iterator = iter(loader)
    for step in range(len(loader)):
        before = time.perf_counter()
        batch = next(iterator)
        waits.append(time.perf_counter()-before)
        batch_order = []
        for i, meta in enumerate(batch.metadata):
            key, mother, condition = meta["sample_id"], meta["master_scene_id"], meta["condition"]
            assert meta["epoch"] == epoch and key not in seen
            seen.add(key)
            batch_order.append([key, meta["scene_seed"], meta["noise_seed"], meta["requested_snr_db"]])
            counts[condition] += 1
            label, valid = batch.ground_truth[i, 0], batch.valid_mask[i, 0]
            if condition == "H0":
                assert not label.any() and valid.all() and bool(batch.is_noise_only[i])
            pair = (mother, condition)
            h = overlap_digest(batch.network_input[i, 0], label, valid, meta["line_tracks"], meta["start"])
            if pair in pending:
                other_start, other_hash = pending.pop(pair)
                assert other_start != meta["start"] and other_hash == h, pair
            else:
                pending[pair] = (meta["start"], h)
        order.update(json.dumps(batch_order, separators=(",", ":")).encode() + b"\n")
        for key in ("network_input", "ground_truth", "valid_mask"):
            contents.update(getattr(batch, key).contiguous().numpy().tobytes())
    elapsed = time.perf_counter()-start
    assert not pending and len(seen) == 5400
    assert counts == dict(isolated=1440, near=1440, far=1440, H0=1080)
    try:
        next(iterator)
    except StopIteration:
        pass
    else:
        raise ValueError("training epoch has extra batches")
    return dict(windows=len(seen), batches=len(loader), conditions=dict(counts),
                windows_per_s_with_audit=len(seen)/elapsed, total_read_seconds=elapsed,
                initial_batch_wait_s=waits[0], median_batch_wait_s=float(np.median(waits[1:])),
                p95_batch_wait_s=float(np.quantile(waits[1:], .95)),
                sample_order_sha256=order.hexdigest(), input_label_valid_sha256=contents.hexdigest(),
                exact_loaded_overlap_pairs=len(seen)//2)


def check_plan(root, epoch, rows):
    reserve = np.load(root/"candidate_seeds.npy", mmap_mode="r")
    plan = read_json(root/"plan.json")
    assert digest(root/"candidate_seeds.npy") == plan["candidate_pool_sha256"]
    assert reserve.shape == (54, 720, 48)
    assert len(np.unique(reserve)) == reserve.size
    for i in range(plan["epochs"]):
        expected = list(epoch_requests(i, reserve[i]))
        counts = Counter((r["cell"], r["background_type"]) for r in expected)
        for cell in range(12):
            assert [counts[cell, name] for name in BACKGROUNDS] == [30, 15, 15]
            assert sum(r["include_h0"] for r in expected if r["cell"] == cell) == 45
    assert len(rows) == len({r["selected_scene_seed"] for r in rows}) == 720
    for r in rows:
        assert r["accepted"] and r["selected_scene_seed"] in reserve[epoch, r["case"]]
        assert r["selected_noise_seed"] == r["selected_scene_seed"] + 503
    assert all(digest(Path(plan["frozen_root"])/key) == value for key, value in plan["frozen_hash"].items())
    return dict(reserved_epochs=reserve.shape[0], next_epoch_seed_overlap=0, frozen_hash=plan["frozen_hash"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epoch", type=int, default=0)
    args = parser.parse_args()
    if os.geteuid() != 0:
        raise PermissionError("run the data-only acceptance inside the pod as root")
    torch.set_num_threads(1)
    configs = {a: read_arm(args.training, a)[0] for a in ("B", "C")}
    roots = {cfg.data.dataset.simulation.continuity_online_root for cfg in configs.values()}
    assert len(roots) == 1
    root = Path(roots.pop())
    folder = root/f"epoch{args.epoch:02d}"
    status = read_json(folder/"data_status.json")
    assert status["state"] == "data_accepted" and status["windows"] == 5400
    manifest = folder/"qualification.jsonl"
    assert digest(manifest) == status["realized_manifest_sha256"]
    rows = [json.loads(s) for s in manifest.read_text().splitlines()]
    plan = check_plan(root, args.epoch, rows)
    size = check_files(folder, rows)
    for cell in range(12):
        group = [r for r in rows if r["cell"] == cell]
        assert Counter(r["background_type"] for r in group) == dict(white=30, colored=15, nonstationary=15)
        assert Counter(c for r in group for c in r["master_files"]) == dict(isolated=60, near=60, far=60, H0=45)
    results = {}
    for arm, cfg in configs.items():
        results[arm] = consume(cfg, args.epoch)
        print(arm, json.dumps(results[arm]), flush=True)
    for key in ("sample_order_sha256", "input_label_valid_sha256"):
        assert results["B"][key] == results["C"][key]
    snr = {name: [] for name in BACKGROUNDS}
    clean = []
    max_jump = max_overlap = 0.
    for row in rows:
        for k in ("isolated", "near", "far"):
            m = row["measurements"][k]
            snr[row["background_type"]].append(abs(m["local_snr_db"]-row["snr"]))
            clean.append(m["clean_resolvable_fraction"])
            max_jump = max(max_jump, m["window_boundary_max_sample_jump_db"])
            max_overlap = max(max_overlap, max(m["overlap"].values()))
    assert max_overlap == 0. and max(s for values in snr.values() for s in values) <= .001
    report = dict(state="accepted", epoch=args.epoch, generation=status, plan=plan, arms=results,
                  realized_manifest_sha256=status["realized_manifest_sha256"], master_bytes=size,
                  max_local_snr_error_db={name: max(values) for name, values in snr.items()},
                  min_clean_resolvable_fraction=min(clean), max_boundary_jump_db=max_jump,
                  max_waveform_stft_label_overlap_error=max_overlap,
                  attempts_total=sum(len(r["attempts"])+1 for r in rows),
                  label_candidate_rejections=sum(a.get("reason") == "source_grid_label_mismatch"
                                                 for r in rows for a in r["attempts"]))
    write_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("generation", "arms")}), flush=True)


if __name__ == "__main__":
    main()
