"""Bounded generation and training-step profiles for the continuity experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from lightning_fabric.utilities.data import _set_sampler_epoch
from pytorch_lightning import seed_everything

import scripts.motion_continuity_online as online
from scripts.motion_continuity_train import read_arm
from scripts.trajectory_paired_resume import install_vectorized_ota
from src.build import build_dataset, build_optimizer
from src.model.BiEGTrajLGNet import BiEGTrajLGNet

WORKER = None


def start_profile_worker(path, prior):
    global WORKER
    online.freeze.start_worker(path)
    if prior is None:
        WORKER = online.qualify_mother
    else:
        WORKER = runpy.run_path(str(prior/"scripts/motion_continuity_online.py"))["qualify_mother"]
        WORKER.__globals__["measure"] = runpy.run_path(str(prior/"scripts/motion_continuity_audit.py"))["measure"]


def profile_mother(row):
    item = WORKER(row)
    if not item["accepted"]:
        raise ValueError(f"benchmark slot {row['case']} has no accepted candidate")
    return item


def readout_eq(old, new):
    if old["selected_scene_seed"] != new["selected_scene_seed"] or old["attempts"] != new["attempts"]:
        raise ValueError(f"changed accepted candidate in slot {old['case']}")
    for condition in old["measurements"]:
        for key, value in old["measurements"][condition].items():
            other = new["measurements"][condition][key]
            if isinstance(value, float):
                assert abs(value-other) <= 1e-10, (old["case"], condition, key, value, other)
            elif isinstance(value, list) and value and isinstance(value[0], float):
                assert np.allclose(value, other, rtol=0, atol=1e-10), (old["case"], condition, key)
            else:
                assert value == other, (old["case"], condition, key, value, other)
    assert old["master_files"] == new["master_files"], old["case"]


def generate_profile(root, archive, out, workers):
    seeds = np.load(root/"candidate_seeds.npy", mmap_mode="r")
    rows = list(online.epoch_requests(1, seeds[1]))
    sample = [next(r for r in rows if r["cell"] == cell and r["background_type"] == background)
              for cell in range(12) for background in online.BACKGROUNDS]
    runs = {}
    records = {}
    # Run in reverse order on the second, disjoint half to balance host drift.
    for half, order in enumerate((("prior", "optimized"), ("optimized", "prior"))):
        for name in order:
            path = out/f"{half}_{name}"
            (path/"masters").mkdir(parents=True)
            start = time.perf_counter()
            with ProcessPoolExecutor(max_workers=workers, initializer=start_profile_worker,
                                     initargs=(path, archive if name == "prior" else None)) as executor:
                items = list(executor.map(profile_mother, sample[half::2]))
            elapsed = time.perf_counter()-start
            runs.setdefault(name, []).append(elapsed)
            records[half, name] = items
    for half in range(2):
        for before, after in zip(records[half, "prior"], records[half, "optimized"]):
            readout_eq(before, after)
    counts = sum(len(row["master_files"]) for half in range(2) for row in records[half, "optimized"])
    return dict(state="accepted", workers=workers, mother_slots=36, master_files=counts, same_npz_sha256=counts,
                elapsed_seconds=runs, optimized_speedup=sum(runs["prior"])/sum(runs["optimized"]),
                scope="process startup, generation, clean qualification, overlap checks and local publish")


def gpu_profile(protocol, epoch, arm, pinned, before_measure=None):
    cfg = read_arm(protocol, arm)[0]
    seed_everything(int(cfg.seed), workers=True)
    loader = build_dataset(cfg).train_dataloader()
    loader.pin_memory = pinned
    # The A40 image's Intel OpenMP runtime aborts in forked loader workers
    # after the CUDA model is initialized.
    loader.multiprocessing_context = "spawn"
    _set_sampler_epoch(loader, epoch)
    model = BiEGTrajLGNet.build(cfg.model, checkpoint=cfg.checkpoint).cuda().train()
    # Reset after loading because B and C construct different candidate heads.
    seed_everything(int(cfg.seed), workers=True)
    cpu_seed, cuda_seed = torch.initial_seed(), torch.cuda.initial_seed()
    cpu_rng = hashlib.sha256(torch.get_rng_state().numpy()).hexdigest()
    cuda_rng = hashlib.sha256(torch.cuda.get_rng_state().numpy()).hexdigest()
    optimizer, _ = build_optimizer(cfg, model)
    scaler = torch.cuda.amp.GradScaler()
    initial_head = model.seg_head.weight.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    iterator = iter(loader)
    waits, losses, transfer, elapsed = [], [], [], []
    order, contents = hashlib.sha256(), hashlib.sha256()
    for step in range(28):
        if step == 8:
            if before_measure is not None:
                before_measure()
            measured_start = time.time()
        start = time.perf_counter()
        batch = next(iterator)
        waits.append(time.perf_counter()-start)
        assert batch.network_input.is_pinned() == pinned
        assert all(m["epoch"] == epoch for m in batch.metadata)
        copy_start = torch.cuda.Event(enable_timing=True)
        copy_end = torch.cuda.Event(enable_timing=True)
        copy_start.record()
        device_batch = batch.to(torch.device("cuda"))
        copy_end.record()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            _, loss = model.forward_train(device_batch.network_input, device_batch.ground_truth,
                                          valid_mask=device_batch.valid_mask, is_noise_only=device_batch.is_noise_only)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter()-start)
        losses.append(float(loss.detach()))
        transfer.append(copy_start.elapsed_time(copy_end))
        order.update(json.dumps(batch.keys, separators=(",", ":")).encode() + b"\n")
        if step == 0:
            for field in ("network_input", "ground_truth", "valid_mask", "is_noise_only"):
                contents.update(getattr(batch, field).contiguous().numpy().tobytes())
    assert np.isfinite(losses).all() and not torch.equal(initial_head, model.seg_head.weight)
    return dict(arm=arm, epoch=epoch, pinned=pinned, batch=loader.batch_size, steps=28, measured_steps=20,
                workers=loader.num_workers, loader_start_method="spawn",
                global_seed=int(cfg.seed), cpu_seed=cpu_seed, cuda_seed=cuda_seed,
                cpu_rng_sha256=cpu_rng, cuda_rng_sha256=cuda_rng,
                samples_per_s=20*loader.batch_size/sum(elapsed[8:]), median_wait_ms=float(np.median(waits[8:])*1000),
                p95_wait_ms=float(np.quantile(waits[8:], .95)*1000), transfer_median_ms=float(np.median(transfer[8:])),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), loss_first=losses[0], loss_last=losses[-1],
                measured_start_unix=measured_start, measured_end_unix=time.time(),
                order_sha256=order.hexdigest(), first_input_label_valid_sha256=contents.hexdigest())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    cpu = sub.add_parser("generate")
    for key in ("root", "previous_source", "output"):
        cpu.add_argument(key, type=Path)
    cpu.add_argument("--workers", type=int, default=6)
    gpu = sub.add_parser("warm")
    gpu.add_argument("protocol", type=Path)
    gpu.add_argument("output", type=Path)
    gpu.add_argument("--epoch", type=int, default=1)
    args = ap.parse_args()
    if os.geteuid() != 0:
        raise PermissionError("execute the profile as container root")
    torch.set_num_threads(1)
    if args.command == "generate":
        args.output.mkdir()
        report = generate_profile(args.root, args.previous_source, args.output, args.workers)
        target = args.output/"profile.json"
    else:
        install_vectorized_ota()
        profiles = []
        for arm, pinned in (("B", False), ("C", True), ("C", False), ("B", True)):
            result = gpu_profile(args.protocol, args.epoch, arm, pinned)
            print(json.dumps(result), flush=True)
            profiles.append(result)
        for key in ("epoch", "batch", "global_seed", "cpu_seed", "cuda_seed", "cpu_rng_sha256", "cuda_rng_sha256",
                    "order_sha256", "first_input_label_valid_sha256"):
            assert len({r[key] for r in profiles}) == 1, key
        report = dict(state="accepted", device=torch.cuda.get_device_name(), profiles=profiles)
        target = args.output
    online.freeze.write_json(target, report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
