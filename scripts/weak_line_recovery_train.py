"""Train the two shape-supervision arms with deterministic online v3 mothers."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader, Dataset

from scripts import trajectory_attribution_v2 as renderer
from scripts.audit_attribution_training_inputs import write_json
from scripts.motion_calibrated_train import sha
from scripts.weak_line_recovery_data import natural_parameters, rng
from src.data.preprocess.spec_augment import hann_noise_power_1hz
from src.data.preprocess.trajectory_attribution_v2 import FS, FRAMES, waveform_family_v2
from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from src.model.weak_line_recovery import prepare_sample, RecoveryModel, recovery_loss


GLOBAL_SEED = 42
STEPS_PER_EPOCH = 50
EPOCHS = 24
VALIDATE_EVERY = 6
SNR_BANDS = ((-7., -3.), (-3., 1.), (1., 6.))
ARMS = ("f+h", "f+q")


@lru_cache(maxsize=64)
def requests(root):
    params = list(natural_parameters("train", root, 48))
    draw = rng(root, 0, 14)
    bands = draw.permutation(np.repeat(np.arange(3), 16))
    for p, band in zip(params, bands):
        p["weak_snr_1hz_db"] = float(draw.uniform(*SNR_BANDS[band]))
        p["online_snr_band"] = int(band)
    return params


def online_mother(p):
    """Keep the reference and one requested intervention with a shared background."""
    draw = rng(p["root"], p["index"], 15)
    possible = ["move", "shape"]
    if p["spacing_hz"] is not None:
        possible += ["swap"]
    if p["off_example"]:
        possible += ["off"]
    desired = draw.choice(possible)
    family = waveform_family_v2(p)
    _, waves, frequency, background, _, _ = next(family)
    reference, _, labels, _, _ = renderer.evaluate_view(p, waves, frequency, background, 0, None,
                                                        diagnostics=False)
    centers = reference["centers_s"]
    plateau = (centers >= p["onset_s"]) & (centers < p["onset_s"]+p["duration_s"])
    start = p["crop_sample"]
    end = start + FS*FRAMES
    signal_power = np.mean(waves[0][start:end].reshape(FRAMES, FS)[plateau]**2)
    bg_power = hann_noise_power_1hz(background[start:end].reshape(FRAMES, FS)[plateau],
                                   reference["f_hz"][0, plateau], FS).mean()
    actual_snr = float(10*np.log10(signal_power/bg_power))
    if abs(actual_snr-p["weak_snr_1hz_db"]) > 1e-6:
        raise RuntimeError("online 1 Hz SNR differs from the v3 reference request")
    selected = None
    for kind, changed, frequencies, noise, _, _ in family:
        if kind != desired:
            continue
        assert noise is background
        if changed is not None:
            cache = [label if old is new else None for label, old, new in zip(labels, waves, changed)]
            selected = renderer.evaluate_view(p, changed, frequencies, noise, 0, cache, diagnostics=False)[0]
        break
    fallback = selected is None
    if fallback:
        selected = renderer.evaluate_view(p, waves, frequency, background, FS//2, None, diagnostics=False)[0]
    samples = [prepare_sample(a, p) for a in (reference, selected)]
    signature = renderer.signature(reference["mixture"], selected["mixture"], reference["q"], selected["q"],
                                   reference["h"], selected["h"], reference["position_valid"],
                                   selected["position_valid"])
    info = dict(root=p["root"], index=p["index"], layer=p["layer"], background=p["recipe"],
                frequency_mode=p["frequency_mode"], am_grade=p["am_grade"], desired=str(desired),
                actual_condition="reference+0.5s" if fallback else str(desired),
                snr_band=p["online_snr_band"], snr_1hz_db=actual_snr, sha256=signature)
    return samples, info


class OnlineMothers(Dataset):
    def __init__(self, mothers_per_epoch, epochs, root_base):
        self.per_epoch = mothers_per_epoch
        self.epochs = epochs
        self.root_base = root_base

    def __len__(self):
        return self.per_epoch*self.epochs

    def __getitem__(self, key):
        epoch, item = divmod(key, self.per_epoch)
        block, index = divmod(item, 48)
        return online_mother(requests(self.root_base+100*epoch+block)[index])


def collate(rows):
    samples = [sample for views, _ in rows for sample in views]
    return {k: torch.stack([sample[k] for sample in samples]) for k in samples[0]}, [info for _, info in rows]


def initialize_worker(_):
    torch.set_num_threads(1)


def ordered_indices(dataset, start_epoch):
    for epoch in range(start_epoch, dataset.epochs):
        order = np.random.default_rng(np.random.SeedSequence([GLOBAL_SEED, epoch, 17]))
        yield from (int(key) for key in epoch*dataset.per_epoch + order.permutation(dataset.per_epoch))


def loader_for(batch_size, workers, prefetch, steps, epochs, root_base, start_epoch):
    if batch_size < 2 or batch_size % 2:
        raise ValueError("batch size must accommodate whole reference/intervention pairs")
    mothers = OnlineMothers(steps*(batch_size//2), epochs, root_base)
    return DataLoader(mothers, batch_size=batch_size//2, sampler=list(ordered_indices(mothers, start_epoch)),
                      num_workers=workers, prefetch_factor=prefetch, pin_memory=True, collate_fn=collate,
                      worker_init_fn=initialize_worker, multiprocessing_context="spawn",
                      generator=torch.Generator().manual_seed(GLOBAL_SEED))


def make_model(arm):
    torch.manual_seed(GLOBAL_SEED)
    torch.cuda.manual_seed_all(GLOBAL_SEED)
    cfg = OmegaConf.load("config/model/bi_eg_traj_lg.yaml")
    cfg.pglg.experiment_variant = "A2"
    model = RecoveryModel(BiEGTrajLGNet(cfg), arm).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    return model, optimizer, torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000)


def update(model, optimizer, scaler, sample, arm):
    sample = {k: v.cuda(non_blocking=True) for k, v in sample.items()}
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        output = model(sample["mixture"])
    loss = recovery_loss(output, sample, arm)
    old_scale = scaler.get_scale()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < old_scale:
        raise RuntimeError("nonfinite scaled gradients skipped an optimizer step")
    return float(loss.detach())


def short(args):
    torch.cuda.reset_peak_memory_stats()
    model, optimizer, scaler = make_model("f+h")
    loader = loader_for(args.batch, args.workers, args.prefetch, args.short_steps, 1, 19117100, 0)
    batches = iter(loader)
    stats, first_wait = [], None
    for i in range(args.short_steps):
        start = time.monotonic()
        batch, info = next(batches)
        wait = time.monotonic() - start
        loss = update(model, optimizer, scaler, batch, "f+h")
        elapsed = time.monotonic() - start
        assert np.isfinite(loss), loss
        if i == 0:
            first_wait = wait
        if i >= 4:
            stats.append((wait, elapsed))
        print(f"batch={i} loss={loss:.6f} data_s={wait:.3f} wall_s={elapsed:.3f}", flush=True)
    durations = np.asarray(stats)
    record = dict(batch=args.batch, workers=args.workers, prefetch=args.prefetch, cold_wait_s=first_wait,
                  profiled_steps=len(stats), windows_per_s=float(args.batch*len(stats)/durations[:, 1].sum()),
                  data_wait_share=float(durations[:, 0].sum()/durations[:, 1].sum()),
                  data_wait_p95_s=float(np.quantile(durations[:, 0], .95)),
                  max_allocated_bytes=torch.cuda.max_memory_allocated(),
                  max_reserved_bytes=torch.cuda.max_memory_reserved())
    write_json(args.output / "short.json", record)


def save_checkpoint(path, model, optimizer, scaler, epoch, arm, args, best):
    staged = path.with_suffix(".part")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                    epoch=epoch, arm=arm, validation_sha=args.validation_sha,
                    batch=args.batch, workers=args.workers, prefetch=args.prefetch,
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), best=best,
                    global_seed=GLOBAL_SEED, steps_per_epoch=STEPS_PER_EPOCH), staged)
    digest = sha(staged)
    staged.replace(path)
    return digest


def wait_for_reference(directory, epoch, terminal):
    path = directory / f"epoch-{epoch:02}.json"
    deadline = time.monotonic() + 600
    while not path.is_file():
        if terminal is not None and terminal.is_file():
            raise RuntimeError(f"reference arm ended before publishing {path.name}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"reference arm did not publish {path.name}")
        time.sleep(2)
    return json.loads(path.read_text())["mother_batches"]


def train(args):
    from scripts.weak_line_recovery_validation import load_validation, validate

    directory = args.output
    records = load_validation(args.validation, args.validation_sha)
    model, optimizer, scaler = make_model(args.arm)
    validation_history = []
    best = None
    last = directory / "last.pt"
    start_epoch = 0
    if last.exists():
        if not args.resume:
            raise FileExistsError(f"checkpoint already exists: {last}")
        state = torch.load(last, map_location="cpu")
        assert (state["arm"], state["batch"], state["global_seed"], state["steps_per_epoch"],
                state["validation_sha"]) == (args.arm, args.batch, GLOBAL_SEED, STEPS_PER_EPOCH,
                                             args.validation_sha)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        best = state["best"]
        start_epoch = state["epoch"]
        if (directory / "validation.json").exists():
            validation_history = [r for r in json.loads((directory / "validation.json").read_text())
                                  if r["epoch"] <= start_epoch]
    elif args.resume:
        raise FileNotFoundError(last)

    loader = iter(loader_for(args.batch, args.workers, args.prefetch, STEPS_PER_EPOCH, EPOCHS,
                             19112100, start_epoch))
    for epoch in range(start_epoch, EPOCHS):
        torch.cuda.reset_peak_memory_stats()
        model.train()
        expected = wait_for_reference(args.match, epoch, args.match_terminal) if args.arm == "f+q" else None
        start = time.monotonic()
        order, losses = [], []
        waiting = 0.
        for batch_index in range(STEPS_PER_EPOCH):
            tick = time.monotonic()
            batch, info = next(loader)
            waiting += time.monotonic()-tick
            if expected is not None and expected[batch_index] != info:
                raise RuntimeError(f"arms differ at epoch {epoch}, batch {batch_index}")
            order.append(info)
            losses.append(update(model, optimizer, scaler, batch, args.arm))
            if not np.isfinite(losses[-1]):
                raise RuntimeError(f"nonfinite loss at epoch {epoch}, batch {batch_index}")
            if batch_index == 0 or (batch_index+1)%10 == 0:
                print(f"{args.arm} epoch={epoch+1}/{EPOCHS} batch={batch_index+1} loss={losses[-1]:.6f}",
                      flush=True)
        wall = time.monotonic()-start
        seen = [r for group in order for r in group]
        assert len({(r["root"], r["index"]) for r in seen}) == len(seen)
        summary = dict(epoch=epoch+1, mother_batches=order, mean_loss=float(np.mean(losses)),
                       mother_count=len(seen), source_counts=dict(Counter(r["actual_condition"] for r in seen)),
                       snr_1hz_db=[min(r["snr_1hz_db"] for r in seen), max(r["snr_1hz_db"] for r in seen)],
                       windows_per_s=args.batch*STEPS_PER_EPOCH/wall, data_wait_share=waiting/wall,
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                       order_sha256=hashlib.sha256(json.dumps(order, sort_keys=True).encode()).hexdigest())
        if (epoch+1)%VALIDATE_EVERY == 0:
            val = validate(model, records, "cuda", args.batch)
            val["epoch"] = epoch+1
            validation_history.append(val)
            rank = [val["weak_recall"], val["event_outcomes"].get("correct", 0),
                    -val["false_tracks_per_scene"]]
            if best is None or rank > best["rank"]:
                best = {"rank": rank, "working_point": val, "file": f"best-{epoch+1:02}.pt"}
                best["sha256"] = save_checkpoint(directory / best["file"], model, optimizer,
                                                 scaler, epoch+1, args.arm, args, best)
            (directory / "validation.json.part").write_text(json.dumps(validation_history, indent=2)+"\n")
            (directory / "validation.json.part").replace(directory / "validation.json")
        path = directory / f"epoch-{epoch:02}.json"
        temp = path.with_suffix(".part")
        temp.write_text(json.dumps(summary, indent=2)+"\n")
        temp.replace(path)
        summary["last_sha256"] = save_checkpoint(last, model, optimizer, scaler, epoch+1, args.arm, args, best)
        pointer = directory / "checkpoint.json.part"
        pointer.write_text(json.dumps(dict(epoch=epoch+1, file=last.name, sha256=summary["last_sha256"]))+"\n")
        pointer.replace(directory / "checkpoint.json")
        print(f"{args.arm} epoch={epoch+1} {summary['windows_per_s']:.2f} windows/s "
              f"data_wait={summary['data_wait_share']:.1%} digest={summary['order_sha256']}", flush=True)
    assert best["sha256"] == sha(directory / best["file"])
    write_json(directory / "complete.json", dict(arm=args.arm, epochs=EPOCHS,
               updates=STEPS_PER_EPOCH*EPOCHS, best=best))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--prefetch", type=int, default=2)
    parser.add_argument("--short-steps", type=int, default=0)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--validation-sha")
    parser.add_argument("--match", type=Path)
    parser.add_argument("--match-terminal", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.short_steps and args.short_steps < 6:
        parser.error("short-steps must exceed the four warmup batches")
    if not args.short_steps and (not args.arm or not args.validation or not args.validation_sha
                                 or (args.arm == "f+q" and not args.match)):
        parser.error("formal training requires a fixed validation manifest and f+h order for f+q")
    args.output.mkdir(exist_ok=args.resume)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.short_steps:
        short(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
