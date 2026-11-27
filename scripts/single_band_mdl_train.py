"""Train the native-grid MDL adapter on the frozen baseline order."""

import argparse
import fcntl
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from scripts import single_band_mdl_baseline as mdl
from scripts.single_band_scale_train import (
    BATCH, CHECKPOINT_EVERY, SEED, UPDATES, FrozenViews, checked_data, checkpoint,
    extend_stream, gpu_utilization, prefix_stream, publish_json, schedule,
)


MICRO_BATCH = 2
STARTUP_STEP = 8
RECOVERY_WEIGHT = .2


class MDLViews(FrozenViews):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        return torch.from_numpy(mdl.image(sample)), mdl.targets(sample, 'cpu')


def collate(items):
    images, labels = zip(*items)
    return torch.stack(images), labels


def micro_batches(size, view_weights=None):
    """Keep contiguous native microbatches and one loss weight per view."""
    if view_weights is not None and (len(view_weights) != size or any(w not in (.5, 1) for w in view_weights)):
        raise ValueError("expected one weight for every image in the effective batch")
    start = 0
    while start < size:
        end = min(start + MICRO_BATCH, size)
        weight = 1 if view_weights is None else view_weights[start]
        if view_weights is not None:
            while any(w != weight for w in view_weights[start:end]):
                end -= 1
        yield start, end, weight
        start = end


def step(model, optimizer, batch, labels, *, view_weights=None):
    """Keep image and eligible-ROI denominators across 2-image microbatches."""
    optimizer.zero_grad(set_to_none=True)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    recovery_grad = [None] * len(params)
    detection_loss, recovery_sum, roi_count, roi_weight = 0., 0., 0, 0.
    total_weight = len(batch) if view_weights is None else sum(view_weights)
    for start, end, weight in micro_batches(len(batch), view_weights):
        images = batch[start:end].to(device='cuda', dtype=torch.float32, non_blocking=True)[:, None] / 255
        images.requires_grad_()
        targets = [{k: v.cuda(non_blocking=True) for k, v in t.items()} for t in labels[start:end]]
        output, terms = model(images, targets)
        maps, recovery = model.recover(images, output, create_graph=True)
        count = sum(item['bounds'][2] - item['bounds'][0] >= 3 for item in maps)
        detection = sum(terms.values()) * ((end-start) * weight / total_weight)
        if not torch.isfinite(detection + recovery).item():
            raise RuntimeError('non-finite MDL training loss')
        detection.backward(retain_graph=count > 0)
        if count:
            effective_count = count * weight
            for i, grad in enumerate(torch.autograd.grad(recovery * effective_count, params, allow_unused=True)):
                if grad is not None:
                    if recovery_grad[i] is None:
                        recovery_grad[i] = grad.detach()
                    else:
                        recovery_grad[i].add_(grad.detach())
            recovery_sum += float(recovery.detach()) * effective_count
            roi_count += count
            roi_weight += effective_count
        detection_loss += float(detection.detach())
        del images, output, terms, maps, recovery, detection
    recovery_loss = recovery_sum / (roi_weight if roi_count else 1.)
    if roi_count:
        for p, grad in zip(params, recovery_grad):
            if grad is not None:
                if p.grad is None:
                    p.grad = grad.mul_(RECOVERY_WEIGHT / roi_weight)
                else:
                    p.grad.add_(grad, alpha=RECOVERY_WEIGHT / roi_weight)
    finite = torch.stack([torch.isfinite(p.grad).all() for p in params if p.grad is not None])
    if not finite.all().item():
        raise RuntimeError('non-finite MDL gradient')
    optimizer.step()
    return dict(loss=detection_loss + RECOVERY_WEIGHT * recovery_loss, detection=detection_loss,
                recovery=recovery_loss, recovery_rois=roi_count)


def restore(directory, identity, rows, ordered, model, optimizer):
    files = list(directory.glob('step-*.pt'))
    if not files:
        return 0, bytes(32).hex(), [], None
    latest = max(files, key=lambda p: int(p.stem.split('-')[1]))
    if mdl.sha(latest) != latest.with_suffix('.pt.sha256').read_text().strip():
        raise ValueError('MDL checkpoint digest mismatch')
    state = torch.load(latest, map_location='cpu')
    update = state['update']
    if (state['arm'] != 'mdl' or state['identity'] != identity or not 0 < update <= UPDATES
            or (update != STARTUP_STEP and update % CHECKPOINT_EVERY)
            or len(state['losses']) != update
            or state['stream'] != prefix_stream(rows, ordered, update)):
        raise ValueError('MDL checkpoint does not match the frozen training order')
    model.load_state_dict(state['weights'])
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'])
    torch.cuda.set_rng_state_all(state['cuda_rng'])
    return update, state['stream'], state['losses'], state['completion']


def train(formal, directory, workers):
    rows, identity = checked_data(formal)
    ordered = schedule(rows)
    if len(ordered) != BATCH * UPDATES:
        raise ValueError('unexpected matched training budget')
    identity.update(code=mdl.sha(Path(mdl.__file__)), training_source=mdl.sha(Path(__file__)),
                    mdl_config=mdl.sha(mdl.CONFIG), micro_batch=MICRO_BATCH, optimizer='Adam', lr=1e-5,
                    mdl_source={filename: mdl.sha(mdl.QUERY_ROOT / 'src/query3d/baselines/multiple_deeplofargram' / filename)
                                for filename in ('model.py','data.py')})
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.manual_seed(SEED)
        model = mdl.build().train()
        optimizer = torch.optim.Adam(model.parameters(), lr=identity['lr'])
        start, stream, history, completion = restore(directory, identity, rows, ordered, model, optimizer)
        if start == UPDATES:
            publish_json(directory / 'training.json', completion)
            return
        dataset = MDLViews(formal/'data/train', rows, ordered[start*BATCH:])
        loader = iter(DataLoader(dataset, batch_size=BATCH, num_workers=workers, collate_fn=collate,
                                 pin_memory=True, prefetch_factor=2 if workers else None,
                                 generator=torch.Generator().manual_seed(SEED + start)))
        started = time.monotonic()
        waits = 0.
        torch.cuda.reset_peak_memory_stats()
        for update in range(start+1, UPDATES+1):
            waiting = time.monotonic()
            batch, labels = next(loader)
            waits += time.monotonic()-waiting
            stats = step(model, optimizer, batch, labels)
            history.append(stats)
            stream = extend_stream(stream, rows, ordered[(update-1)*BATCH:update*BATCH])
            elapsed = time.monotonic()-started
            if update in (1, STARTUP_STEP) or update % 25 == 0:
                telemetry = dict(update=update, **stats, stream=stream, seconds=elapsed,
                                 views_per_s=(update-start)*BATCH/elapsed, data_wait_s=waits,
                                 peak_reserved_bytes=torch.cuda.max_memory_reserved(), gpu=gpu_utilization())
                print(json.dumps(telemetry, allow_nan=False), flush=True)
                if update == STARTUP_STEP:
                    publish_json(directory / 'startup.json', telemetry)
            if update == STARTUP_STEP or update % CHECKPOINT_EVERY == 0:
                completion = None
                if update == UPDATES:
                    completion = dict(arm='mdl', identity=identity, updates=update, stream=stream,
                                      measured_from_update=start, seconds=elapsed, views_per_s=(update-start)*BATCH/elapsed,
                                      data_wait_s=waits, peak_reserved_bytes=torch.cuda.max_memory_reserved())
                checkpoint(directory, dict(arm='mdl', identity=identity, update=update, stream=stream, losses=history,
                                           weights=model.state_dict(), optimizer=optimizer.state_dict(),
                                           torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                                           completion=completion))
        publish_json(directory / 'training.json', completion)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--formal', type=Path, required=True)
    parser.add_argument('--arm-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.formal, args.arm_dir, args.workers)


if __name__ == '__main__':
    main()
