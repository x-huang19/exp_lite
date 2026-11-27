"""FLDNet baseline on the frozen 256-frame single-band training stream."""
import argparse
import fcntl
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from scripts.single_band_four_arms import optimizer, predict
from scripts.single_band_scale_train import (
    BATCH, CHECKPOINT_EVERY, SEED, UPDATES, FrozenViews, checked_data,
    checkpoint, extend_stream, gpu_batch, gpu_utilization, publish_json, resume, schedule,
)
from src.model.FLDNet import FLDNetModelConfig, extract_compensated_spectrum
from src.module.FLDNet import FLDNetModule


class SingleBandFLDNet(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = FLDNetModelConfig()
        cfg.FLDNet_input_channel = 1
        cfg.upsampletype = "carafe"
        cfg.use_ls_loss = True
        cfg.ls_loss_weight = .3
        assert type(cfg.FLDNet_input_channel) is int and cfg.FLDNet_input_channel == 1
        self.encoder = FLDNetModule(cfg)

    def forward(self, mixture):
        if mixture.ndim != 4 or mixture.shape[1:] != (1, 256, 256):
            raise ValueError("expected B,1,256,256 input")
        # FLDNet's native preprocessing expects B,F,T.
        _, norm = extract_compensated_spectrum(mixture[:, 0].float().transpose(1, 2))
        return {"pixel_logits": self.encoder(norm.transpose(1, 2).unsqueeze(1))}


def build():
    torch.manual_seed(SEED)
    return SingleBandFLDNet().cuda()


def binary_targets(batch):
    frequency = batch["f_hz"]
    active = batch["position_valid"] & batch["activity"] & batch["present"][..., None]
    bins = torch.round(frequency - 30).long()
    active &= (bins >= 0) & (bins < 256)
    target = torch.zeros_like(batch["valid"], dtype=torch.bool)
    b, source, frame = torch.where(active)
    target[b, frame, bins[b, source, frame]] = True
    # Real recordings have unknown natural lines. Only explicit injected positives are known.
    known = batch["valid"] & (~batch["native_background_unknown"][:, None, None] | target)
    return target, known


def local_structure_loss(logits, target, known):
    """FLDNet's 5x5 structure formula with invalid points excluded."""
    pred = logits.float().sigmoid()
    losses = []
    for p, t, v in zip(pred, target, known):
        pos = torch.nonzero(t & v, as_tuple=False)
        if not len(pos):
            continue
        y, x = pos.unbind(-1)
        pp = F.pad(p, (2, 2, 2, 2))
        tp = F.pad(t, (2, 2, 2, 2), value=False)
        # Original FLDNet treats outside-image padding as a known zero.
        vp = F.pad(v, (2, 2, 2, 2), value=True)
        offsets = torch.arange(5, device=p.device)
        yy = y[:, None, None] + offsets[None, :, None]
        xx = x[:, None, None] + offsets[None, None, :]
        pp, tp, vp = pp[yy, xx], tp[yy, xx], vp[yy, xx]
        delta2 = (pp - pp[:, 2, 2, None, None]).square()
        positive = tp & vp
        negative = ~tp & vp
        npos = positive.sum((1, 2))
        nneg = negative.sum((1, 2))
        continuity = (delta2 * positive).sum((1, 2)) / npos
        # The original numerator includes its constant term at all valid points.
        edge = ((vp.float() - delta2 * negative).sum((1, 2)) / nneg.clamp_min(1))
        edge = torch.where(nneg > 0, edge, torch.zeros_like(edge))
        losses.append((.5 * (continuity + edge)).mean())
    return torch.stack(losses).mean() if losses else logits.float().sum() * 0


def loss_parts(logits, batch):
    target, known = binary_targets(batch)
    raw = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    bce = (raw * known).sum() / known.sum().clamp_min(1)
    local = local_structure_loss(logits, target, known)
    return bce, local, target, known


def step(model, optim, scaler, items):
    model.train()
    optim.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(items["mixture"])["pixel_logits"][:, 0]
    bce, local, target, known = loss_parts(logits, items)
    loss = bce + .3 * local
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite FLDNet loss")
    scaler.scale(loss).backward()
    before = scaler.get_scale()
    scaler.step(optim)
    scaler.update()
    return float(loss.detach()), scaler.get_scale() >= before, float(bce.detach()), float(local.detach()), int(target.sum()), int(known.sum())


def run(formal, directory, workers, warmup):
    rows, identity = checked_data(formal)
    identity["code"] = __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest()
    ordered = schedule(rows)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model = build()
        optim, scaler = optimizer(model)
        start, stream, losses, complete = (0, bytes(32).hex(), [], None) if warmup else resume(
            directory, "fldnet", identity, rows, ordered, model, optim, scaler)
        end = 8 if warmup else UPDATES
        if start == end:
            if complete is None:
                raise ValueError("final checkpoint missing completion")
            publish_json(directory / "training.json", complete)
            return
        refs = ordered[start*BATCH:end*BATCH]
        data = FrozenViews(formal / "data/train", rows, refs)
        loader = DataLoader(data, batch_size=BATCH, num_workers=workers, pin_memory=True,
                            prefetch_factor=2 if workers else None,
                            generator=torch.Generator().manual_seed(SEED + start))
        iterator = iter(loader)
        begin = time.monotonic()
        waits, gpu = [], []
        torch.cuda.reset_peak_memory_stats()
        for update in range(start+1, end+1):
            wait_start = time.monotonic()
            items = gpu_batch(next(iterator))
            waits.append(time.monotonic()-wait_start)
            for _ in range(8):
                loss, ok, bce, local, positive, known = step(model, optim, scaler, items)
                if ok:
                    break
            else:
                raise RuntimeError("AMP repeatedly skipped an update")
            if update == start+1 and (local <= 0 or positive == 0):
                raise ValueError("local structure gate found no positive or nonzero contribution")
            losses.append(loss)
            stream = extend_stream(stream, rows, ordered[(update-1)*BATCH:update*BATCH])
            if update == start+1 or update % (2 if warmup else 50) == 0:
                print("fldnet", update, "loss", loss, "bce", bce, "local", local,
                      "positive", positive, "known", known, "seconds", round(time.monotonic()-begin, 2), flush=True)
                gpu.append(gpu_utilization())
            if not warmup and update % CHECKPOINT_EVERY == 0:
                torch.cuda.synchronize()
                elapsed = time.monotonic()-begin
                final = dict(arm="fldnet", identity=identity, seed=SEED, batch=BATCH, workers=workers,
                             prefetch=2 if workers else 0, mixed_precision="fp16", updates=end,
                             measured_from_update=start, stream=stream, elapsed_s=elapsed,
                             views_per_s=len(refs)/elapsed, data_wait_s=sum(waits),
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved(), gpu_samples=gpu) if update == end else None
                checkpoint(directory, dict(arm="fldnet", update=update, identity=identity, stream=stream,
                                           weights=model.state_dict(), optimizer=optim.state_dict(),
                                           scaler=scaler.state_dict(), losses=losses,
                                           torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                                           completion=final))
        if warmup:
            torch.cuda.synchronize()
            elapsed = time.monotonic()-begin
            publish_json(directory / "warmup.json", dict(identity=identity, stream=stream, updates=end,
                         batch=BATCH, views_per_s=len(refs)/elapsed, elapsed_s=elapsed,
                         data_wait_s=sum(waits), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                         first_loss=losses[0], last_loss=losses[-1], gpu_samples=gpu))
        else:
            publish_json(directory / "training.json", final)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("warmup", "train"))
    parser.add_argument("--formal", type=Path, required=True)
    parser.add_argument("--arm-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 0 or not torch.cuda.is_available():
        raise ValueError("a GPU and nonnegative workers are required")
    torch.set_num_threads(1)
    run(args.formal, args.arm_dir, args.workers, args.stage == "warmup")


if __name__ == "__main__":
    main()
