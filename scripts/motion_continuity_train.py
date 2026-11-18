"""Run the established single-GPU training recipe on accepted master windows."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from scripts.motion_calibrated_train import sha, write
from scripts.trajectory_paired_resume import install_vectorized_ota
from src.callbacks.readout_run_audit import state_digest
from src.data.module.continuity_master_dataset import ContinuityMasterDataset
from src.data.training_batch import SpecLineDataBatch
from src.model.BiEGTrajLGNet import BiEGTrajLGNet

STUDY = ROOT / "runs/motion_correspondence_20261104"
REFERENCE = STUDY / "weak1hz_resume_a100_20261117"
INITIAL = ROOT.parent / "exp_lite/runs/trajectory_feasibility_20261023/shared_score_20261030/initial_state.pt"
EPOCHS = 54
STEPS = 14580


def prepare(data, scratch, durable, online_root=None):
    if online_root is None:
        ds = ContinuityMasterDataset(data, "train")
    else:
        from src.data.module.continuity_online_dataset import ContinuityOnlineDataset
        ds = ContinuityOnlineDataset(online_root, data, 12)
    assert len(ds) == 5400
    accepted = json.loads((data/"data_status.json").read_text())
    scratch.mkdir(exist_ok=False)
    durable.mkdir(exist_ok=False)
    source = torch.load(INITIAL, map_location="cpu")["state_dict"]
    for arm in ("B", "C"):
        run, output = scratch/arm, durable/arm
        for path in (run, output, output/"checkpoints", run/"tmp"):
            path.mkdir()
        cfg = OmegaConf.load(REFERENCE/arm/"resolved_config.yaml")
        model = BiEGTrajLGNet(cfg.model)
        state = model.state_dict()
        changed = [key for key, tensor in state.items() if tensor.shape != source[key].shape]
        assert changed == (["trajectory_correlation.structure_encoder.0.weight"] if arm == "B" else [])
        for key in state:
            state[key] = source[key][:, [3, 10, 17, 24], :, :].clone() if key in changed else source[key]
        model.load_state_dict(state, strict=True)
        initial = run/"initial.pt"
        torch.save({"state_dict": state}, initial)
        cfg.checkpoint = str(initial)
        cfg.resume_checkpoint = None
        cfg.ckpt_path = None
        cfg.resume = False
        cfg.load_optim = False
        cfg.data.dataset.simulation.continuity_master_root = str(data)
        if online_root is not None:
            cfg.data.dataset.simulation.continuity_online_root = str(online_root)
            cfg.data.dataset.h0_ratio = 0.20
            cfg.trainer.use_distributed_sampler = False
        cfg.trainer.default_root_dir = str(run)
        cfg.trainer.max_epochs = EPOCHS
        cfg.callback.checkpoint.save_last = True
        cfg.callback.readout_audit = dict(
            _target_="src.callbacks.readout_run_audit.ReadoutRunAudit",
            run_dir=str(run), initial_state_sha256=state_digest(state), seed=42)
        cfg.callback.archive = dict(_target_="scripts.motion_calibrated_train.ArchiveCheckpoints",
                                    destination=str(output/"checkpoints"))
        cfg.experiment_name = f"motion_continuity_{arm}"
        io_path = output/"resolved_config.yaml"
        OmegaConf.save(cfg, io_path)
        write(output/"protocol.json", dict(data_status_sha256=sha(data/"data_status.json"),
              realized_manifest_sha256=accepted["realized_manifest_sha256"], epochs=EPOCHS, steps=STEPS,
              arm=arm, parameters=sum(p.numel() for p in model.parameters()), run_dir=str(run),
              config_sha256=sha(io_path), initial_sha256=sha(initial), source_initial_sha256=sha(INITIAL),
              online_plan_sha256=sha(online_root/"plan.json") if online_root is not None else None))


def read_arm(durable, arm):
    output = durable/arm
    p = json.loads((output/"protocol.json").read_text())
    path = output/"resolved_config.yaml"
    cfg = OmegaConf.load(path)
    data = Path(cfg.data.dataset.simulation.continuity_master_root)
    assert sha(path) == p["config_sha256"]
    assert sha(Path(cfg.checkpoint)) == p["initial_sha256"]
    assert sha(data/"data_status.json") == p["data_status_sha256"]
    if p.get("online_plan_sha256"):
        assert sha(Path(cfg.data.dataset.simulation.continuity_online_root)/"plan.json") == p["online_plan_sha256"]
    return cfg, data, output, Path(p["run_dir"])


def smoke(durable, arm):
    cfg, data, out, _ = read_arm(durable, arm)
    if cfg.data.dataset.simulation.get("continuity_online_root"):
        from src.build import build_dataset
        loader = build_dataset(cfg).train_dataloader()
    else:
        ds = ContinuityMasterDataset(data, "train")
        loader = DataLoader(ds, batch_size=20, num_workers=8, pin_memory=True, shuffle=True,
                            generator=torch.Generator().manual_seed(42), collate_fn=SpecLineDataBatch.default_collate_fn)
    model = BiEGTrajLGNet.build(cfg.model, checkpoint=cfg.checkpoint).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    scaler = torch.cuda.amp.GradScaler()
    torch.cuda.reset_peak_memory_stats()
    data_wait = []
    iterator = iter(loader)
    for step in range(12):
        started = time.perf_counter()
        batch = next(iterator)
        data_wait.append(time.perf_counter()-started)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            _, loss = model.forward_train(batch.network_input.cuda(non_blocking=True),
                                          batch.ground_truth.cuda(non_blocking=True),
                                          valid_mask=batch.valid_mask.cuda(non_blocking=True),
                                          is_noise_only=batch.is_noise_only.cuda(non_blocking=True))
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite {arm} benchmark loss")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        if step == 3:
            start = time.perf_counter()
    write(out/"benchmark.json", dict(samples_per_s=160/(time.perf_counter()-start),
          data_wait_s=sum(data_wait[4:])/8, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
          gpu=torch.cuda.get_device_name(), visible=os.environ["CUDA_VISIBLE_DEVICES"], batch=20, workers=8))


def train(durable, arm, online_matched=False):
    from src.train import train as train_model

    cfg, _, out, run = read_arm(durable, arm)
    if online_matched:
        gate = json.loads((durable/"parallel_status.json").read_text())
        root = Path(cfg.data.dataset.simulation.continuity_online_root)
        assert gate["state"] == "passed" and gate["plan_sha256"] == sha(root/"plan.json")
        assert int(cfg.seed) == int(cfg.callback.readout_audit.seed) == 42
        assert not any(cfg.get(name) for name in ("resume_checkpoint", "ckpt_path", "resume", "load_optim"))
        cfg.callback.archive._target_ = "scripts.motion_online_schedule.OnlineVerifiedArchive"
        cfg.callback.online_schedule = dict(
            _target_="scripts.motion_online_schedule.OnlineMatchedSchedule",
            run_dir=str(run), durable=str(out),
            reference_order=str(durable/"B/data_order") if arm == "C" else None)
    else:
        assert (out/"benchmark.json").is_file()
    state = dict(state="training", pid=os.getpid(), pgid=os.getpgrp(),
                 visible=os.environ["CUDA_VISIBLE_DEVICES"], start=time.time(), DO_NOT_RELAUNCH=True)
    with (out/"launch.json").open("x") as stream:
        json.dump(state, stream)
    try:
        with (out/"runtime_config.yaml").open("x") as stream:
            OmegaConf.save(cfg, stream)
        train_model(cfg)
        last = out/"checkpoints/epoch53.ckpt"
        ck = torch.load(last, map_location="cpu")
        assert (ck["epoch"], ck["global_step"]) == (EPOCHS-1, STEPS)
        assert sum(1 for _ in (run/"data_order").glob("epoch*.json")) == EPOCHS
        state.update(state="training_complete", checkpoint_sha256=sha(last))
    except BaseException as exc:
        state.update(state="failed", error=repr(exc))
        raise
    finally:
        write(out/"status.json", state)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="operation", required=True)
    pre = sub.add_parser("prepare")
    for key in ("data", "scratch", "durable"):
        pre.add_argument(key, type=Path)
    pre.add_argument("--online-root", type=Path)
    for operation in ("smoke", "train"):
        command = sub.add_parser(operation)
        command.add_argument("durable", type=Path)
        command.add_argument("arm", choices=("B", "C"))
        command.add_argument("--loader-start-method", choices=("spawn", "fork", "forkserver"))
        if operation == "train":
            command.add_argument("--online-matched", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    assert os.geteuid() == 0
    if args.operation == "prepare":
        prepare(args.data, args.scratch, args.durable, args.online_root)
    else:
        if args.loader_start_method:
            torch.multiprocessing.set_start_method(args.loader_start_method, force=True)
        install_vectorized_ota()
        if args.operation == "smoke":
            smoke(args.durable, args.arm)
        else:
            train(args.durable, args.arm, args.online_matched)


if __name__ == "__main__":
    main()
