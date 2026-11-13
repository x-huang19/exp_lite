#!/usr/bin/env python
"""Short isolated complete-step warmup for prepared A and B, not training."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from scripts.motion_evidence_data import dataset
from scripts.trajectory_paired_resume import install_vectorized_ota
from src.data.training_batch import SpecLineDataBatch
from src.model.BiEGTrajLGNet import BiEGTrajLGNet


def main(root):
    torch.set_num_threads(2)
    install_vectorized_ota()
    result = {}
    for arm in ('A', 'B'):
        cfg = OmegaConf.load(root/arm/'resolved_config.yaml')
        torch.manual_seed(42)
        ds = dataset(cfg, 'train', 5400, 'white')
        ds.cfg.random_snr = False
        ds.cfg.snr = -20
        loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=4, pin_memory=True,
                            collate_fn=SpecLineDataBatch.default_collate_fn,
                            generator=torch.Generator().manual_seed(42))
        model = BiEGTrajLGNet.build(cfg.model, checkpoint=cfg.checkpoint).cuda().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
        scaler = torch.cuda.amp.GradScaler()
        torch.cuda.reset_peak_memory_stats()
        rows = []
        batches = iter(loader)
        torch.cuda.synchronize(); last = time.perf_counter()
        for i in range(28):
            batch = next(batches); received = time.perf_counter()
            x = batch.network_input.cuda(non_blocking=True)
            target = batch.ground_truth.cuda(non_blocking=True)
            valid = batch.valid_mask.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                _, loss = model.forward_train(x, target, valid_mask=valid, line_metadata=batch.metadata)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            scaler.step(optimizer); scaler.update(); torch.cuda.synchronize()
            end = time.perf_counter()
            rows.append({'data_s': received-last, 'step_s': end-last})
            last = end
        measured = rows[8:]
        result[arm] = {'samples_per_second': 80/sum(r['step_s'] for r in measured),
                       'mean_data_wait_s': float(np.mean([r['data_s'] for r in measured])),
                       'median_step_s': float(np.median([r['step_s'] for r in measured])),
                       'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                       'warmup_steps': 8, 'measured_steps': 20, 'batch_size': 4,
                       'workers': 4, 'precision': 'fp16 autocast', 'finite_loss_gradients': True}
        del loader, batches, model, optimizer, scaler
        torch.cuda.empty_cache()
    report = {'device': torch.cuda.get_device_name(), 'arms': result,
              'scope': 'synchronized isolated steps, not formal training or end-to-end epoch utilization'}
    path = root/'benchmark.json'
    with path.open('x') as f:
        json.dump(report, f, indent=2, sort_keys=True); f.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
