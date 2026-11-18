"""Qualify generation/compute overlap, then run the two reserved arms in order."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from scripts.motion_calibrated_train import sha, write
from scripts.motion_continuity_train import read_arm
from scripts.motion_online_profile import gpu_profile
from scripts.motion_online_schedule import begin_epoch_producer, stop_owned_producer
from scripts.trajectory_paired_resume import install_vectorized_ota
from src.build import build_dataset

A40 = "GPU-b7a480e8-6033-7cdf-a551-9119ad539575"


def read(path):
    return json.loads(path.read_text())


def require_free_a40():
    for _ in range(4):
        device = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.used",
                                          "--format=csv,noheader,nounits"], text=True).strip()
        compute = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                           "--format=csv,noheader,nounits"], text=True).strip()
        if device == f"{A40}, 0" and not compute:
            return
        time.sleep(2)
    raise RuntimeError(f"expected the idle reserved A40, got {device!r}, compute PIDs {compute!r}")


def test_parallel(protocol, output, reference, next_epoch):
    require_free_a40()
    cfg, frozen, _, _ = read_arm(protocol, "B")
    root = Path(cfg.data.dataset.simulation.continuity_online_root)
    source_epoch = 1
    assert next_epoch > source_epoch
    assert (root/f"epoch{source_epoch:02d}"/"data_status.json").is_file()
    assert not (root/f"epoch{next_epoch:02d}").exists()
    before = read(reference)
    baseline = {p["arm"]: p["samples_per_s"] for p in before["profiles"] if p["pinned"]}
    output.mkdir()
    dm = build_dataset(cfg)
    val = next(iter(dm.val_dataloader()))
    assert len(dm.valid_set) == 960 and val.network_input.shape == (4,1,256,256)
    validation = dict(frozen_root=str(frozen), samples=len(dm.valid_set), first_batch=list(val.keys),
                      frozen_manifest_sha256=sha(frozen/"qualification.jsonl"))
    process = None
    stage = root/f"epoch{next_epoch:02d}.staging"

    def start_producer():
        nonlocal process
        process = begin_epoch_producer(root, next_epoch, 12, output/"producer.log")
        write(output/"producer_launch.json", dict(epoch=next_epoch, pid=process.pid, DO_NOT_RELAUNCH=True))
        deadline = time.monotonic()+40
        while time.monotonic() < deadline and process.poll() is None:
            p = stage/"qualification.jsonl"
            if p.is_file() and p.stat().st_size > 0:
                return
            time.sleep(.2)
        raise RuntimeError("prefetch producer did not enter generation")

    arms = {}
    try:
        for arm in ("B", "C"):
            arms[arm] = gpu_profile(protocol, source_epoch, arm, True,
                                    before_measure=start_producer if arm == "B" else None)
            print(json.dumps(arms[arm]), flush=True)
        if process.wait(timeout=360):
            raise RuntimeError("concurrent generation failed")
    finally:
        stop_owned_producer(process)

    ready = root/f"epoch{next_epoch:02d}"
    data = read(ready/"data_status.json")
    assert data["state"] == "data_accepted" and data["windows"] == 5400
    producer_end = (ready/"data_status.json").stat().st_mtime
    producer_start = producer_end-data["elapsed_seconds"]
    criteria = {}
    for arm, r in arms.items():
        lo, hi = r["measured_start_unix"], r["measured_end_unix"]
        overlap = max(0., min(hi, producer_end)-max(lo, producer_start))/(hi-lo)
        criteria[arm] = dict(overlap_fraction=overlap, samples_per_s_fraction=r["samples_per_s"]/baseline[arm],
                             median_wait_ms=r["median_wait_ms"], p95_wait_ms=r["p95_wait_ms"])
    for name in ("global_seed","cpu_rng_sha256","cuda_rng_sha256","order_sha256","first_input_label_valid_sha256"):
        assert arms["B"][name] == arms["C"][name], name
    assert arms["B"]["global_seed"] == 42
    projected = 5400/max(r["samples_per_s"] for r in arms.values())
    passed = (all(v["overlap_fraction"] >= .8 and v["samples_per_s_fraction"] >= .8
                  and v["median_wait_ms"] <= 20 and v["p95_wait_ms"] <= 200 for v in criteria.values())
              and data["elapsed_seconds"] <= 1.2*projected)
    report = dict(state="passed" if passed else "failed", arms=arms, baseline_samples_per_s=baseline,
                  criteria=criteria, thresholds=dict(overlap_min=.8, throughput_fraction_min=.8,
                      median_wait_ms_max=20, p95_wait_ms_max=200, generation_projected_epoch_ratio_max=1.2),
                  next_epoch=next_epoch, generation=data, projected_fastest_epoch_seconds=projected,
                  validation=validation, plan_sha256=sha(root/"plan.json"))
    write(output/"parallel_status.json", report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("arms", "generation")}), flush=True)
    if not passed:
        raise RuntimeError("short concurrency gate did not pass")


def train_pair(protocol, short_gate, records):
    accepted = read(short_gate)
    if accepted["state"] != "passed":
        raise ValueError("the concurrent preheat gate did not pass")
    arms = {}
    for arm in ("B","C"):
        cfg, frozen, folder, scratch = read_arm(protocol, arm)
        online = Path(cfg.data.dataset.simulation.continuity_online_root)
        assert sha(online/"plan.json") == accepted["plan_sha256"]
        assert int(cfg.seed) == int(cfg.callback.readout_audit.seed) == 42
        arms[arm] = cfg
    assert arms["B"].data == arms["C"].data
    assert arms["B"].trainer == arms["C"].trainer or all(
        arms["B"].trainer[k] == arms["C"].trainer[k] for k in arms["B"].trainer if k != "default_root_dir")
    identity = dict(state="launching", pid=os.getpid(), pgid=os.getpgrp(), uid=os.geteuid(), start_unix=time.time(),
                    gpu_uuid=A40, seed=42, order=["B","C"], DO_NOT_RELAUNCH=True,
                    preflight_sha256=sha(short_gate), protocol=str(protocol))
    with (protocol/"controller_launch.json").open("x") as f:
        json.dump(identity,f,indent=2)
    try:
        for arm in ("B","C"):
            require_free_a40()
            command = [sys.executable,"-m","scripts.motion_continuity_train","train",str(protocol),arm,
                       "--loader-start-method","spawn","--online-matched"]
            log = records/f"{arm}.log"
            with log.open("x") as stream:
                process = subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            identity.update(state=f"{arm}_running", arm=arm, arm_pid=process.pid, log=str(log), command=command)
            write(protocol/"controller_status.json", identity)
            if process.wait():
                raise RuntimeError(f"{arm} exited unsuccessfully, see {log}")
            done = read(protocol/arm/"status.json")
            assert done["state"] == "training_complete"
            assert sha(protocol/arm/"checkpoints/epoch53.ckpt")==done["checkpoint_sha256"]
            for epoch in range(54):
                order=read(protocol/arm/"data_order"/f"epoch{epoch:02d}.json")
                assert order["samples"]==5400 and order["epoch"]==epoch
        identity.update(state="both_complete", completed_unix=time.time())
    except BaseException as error:
        identity.update(state="failed", error=repr(error))
        raise
    finally:
        write(protocol/"controller_status.json", identity)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase",required=True)
    short = sub.add_parser("parallel")
    for name in ("protocol","output","reference"):
        short.add_argument(name,type=Path)
    short.add_argument("--next-epoch",type=int,default=2)
    formal = sub.add_parser("pair")
    for name in ("protocol","short_gate","logs"):
        formal.add_argument(name,type=Path)
    args = parser.parse_args()
    assert os.geteuid()==0
    torch.set_num_threads(1)
    if args.phase=="parallel":
        torch.multiprocessing.set_start_method("spawn", force=True)
        install_vectorized_ota()
        test_parallel(args.protocol,args.output,args.reference,args.next_epoch)
    else:
        train_pair(args.protocol,args.short_gate,args.logs)


if __name__=="__main__":
    main()
