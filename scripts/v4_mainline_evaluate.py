#!/usr/bin/env python
"""Val-only calibration, frozen test and limited diagnostics on the v4 protocol."""
from __future__ import annotations

import argparse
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
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate
from src.data.training_batch import SpecLineDataBatch
from src.metrics.evaluation_adapters import SegmentationEvaluationAdapter, state_to_json_safe
from src.metrics.paired_scene_evaluator import PairedSceneEvaluator
from src.metrics.unified_evaluator import UnifiedSegmentationEvaluator
from src.experiments.run_artifacts import write_json_atomic
from scripts.trajlg_evaluate_checkpoint import load_model


def evaluation_dataset(cfg, split):
    from hydra.utils import instantiate
    dataset_cfg = instantiate(cfg.data.dataset)
    dataset_cfg.len_each_epoch = 600
    dataset_cfg.random_snr = True
    dataset_cfg.snr_range = [-28, -19]
    return DatasetOnlineGenerate(dataset_cfg, [], dataset_role=split)


def evaluate_split(model, dataset, threshold, device='cuda:0', baseline=False, figures=None):
    paired = PairedSceneEvaluator(threshold=threshold)
    adapter = SegmentationEvaluationAdapter(
        evaluator=UnifiedSegmentationEvaluator(threshold=threshold, compute_widths=False),
        paired_evaluator=paired)
    loader = DataLoader(dataset, batch_size=4, num_workers=4,
                        collate_fn=SpecLineDataBatch.default_collate_fn)
    samples = {}
    elapsed = 0.0
    with torch.no_grad():
        for batch in loader:
            if baseline:
                from scripts.v4_external_baseline import baseline_mask
                start = time.perf_counter()
                binary = np.stack([baseline_mask(item.squeeze().numpy()) for item in batch.network_input])
                logits = torch.from_numpy(np.where(binary > 0.5, 20., -20.).astype('float32'))
                outputs = {'seg': logits}
            else:
                inputs = batch.network_input.to(device)
                torch.cuda.synchronize()
                start = time.perf_counter()
                outputs = model(inputs)
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            adapter.update_from_batch(outputs, batch)
            for index, meta in enumerate(batch.metadata):
                variant = meta.get('variant')
                if variant in ('A', 'B', 'C', 'D') and variant not in samples:
                    diag = {}
                    if not baseline:
                        for key in ('correspondence_probs', 'non_null_mass'):
                            value = outputs.get(key)
                            if isinstance(value, torch.Tensor):
                                diag[key] = value[index].detach().float().cpu().numpy()
                    samples[variant] = (batch.network_input[index].squeeze().numpy(),
                                        batch.ground_truth[index].squeeze().numpy(),
                                        outputs['seg'][index].detach().float().cpu().squeeze().sigmoid().numpy(),
                                        meta, diag)
    result = state_to_json_safe(adapter.compute())
    result['inference_seconds'] = elapsed
    result['sample_count'] = len(dataset)
    if figures:
        save_figures(samples, threshold, figures)
    return result


def save_figures(samples, threshold, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(15, 5), sharey=True)
    for ax, variant in zip(axes, ('A', 'B', 'C', 'D')):
        if variant not in samples:
            continue
        image, truth, pred, meta, _ = samples[variant]
        ax.imshow(np.log1p(image), origin='lower', aspect='auto', cmap='gray')
        yy, xx = np.nonzero(truth)
        ax.scatter(xx, yy, s=0.5, c='lime', label='GT')
        yy, xx = np.nonzero(pred > threshold)
        ax.scatter(xx, yy, s=0.5, c='red', alpha=.5, label='prediction')
        ax.set_title(f'{variant}: {meta.get("pair_id")}')
        ax.set_xlabel('frequency bin (1 Hz)')
    axes[0].set_ylabel('frame (1 s)')
    fig.tight_layout(); fig.savefig(path / 'paired-scenes.png', dpi=140); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, variant in zip(axes, ('B', 'D')):
        image, truth, pred, meta, _ = samples[variant]
        target = next(track for track in meta['line_tracks'] if track.get('role') == 'target')
        bins = np.rint(target['f_emit_hz']).astype(int).clip(0, pred.shape[1]-1)
        ax.plot(pred[np.arange(len(bins)), bins], label='target-bin score')
        ax.plot(np.asarray(target['weak'], float), label='weak')
        ax.plot(np.asarray(target['true_off'], float), label='true off')
        ax.axhline(threshold, color='red', ls='--', label='val threshold')
        ax.set_title(variant); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path / 'weak-off.png', dpi=140); plt.close(fig)
    if 'C' in samples:
        image, truth, pred, meta, diag = samples['C']
        weak = np.asarray(meta['line_tracks'][0]['weak'], bool)
        frame = int(np.flatnonzero(weak)[len(np.flatnonzero(weak))//2]) if weak.any() else len(image)//2
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(image[frame] / max(float(image[frame].max()), 1e-8), label='normalized input')
        ax.plot(pred[frame], label='prediction')
        for track in meta['line_tracks']:
            ax.axvline(track['f_emit_hz'][frame], ls='--', label=track.get('role', 'line'))
        ax.legend(); ax.set_xlabel('frequency Hz'); fig.tight_layout()
        fig.savefig(path / 'neighbor-profile.png', dpi=140); plt.close(fig)
        if diag:
            np.savez_compressed(path / 'correspondence-cache.npz', **diag)
            value = diag.get('correspondence_probs')
            if value is not None:
                t3 = min(frame // 4, value.shape[-2]-1)
                f3 = min(int(round(next(track for track in meta['line_tracks'] if track.get('role') == 'target')['f_emit_hz'][frame] / 2)), value.shape[-1]-1)
                distribution = value[:, :, t3, f3]
                fig, ax = plt.subplots(figsize=(8, 3))
                ax.imshow(distribution, aspect='auto', origin='lower', vmin=0, vmax=1)
                target = next(track for track in meta['line_tracks'] if track.get('role') == 'target')
                for li, lag in enumerate((-8,-4,-2,-1,1,2,4,8)):
                    source = frame + 4 * lag
                    candidate = 7
                    if 0 <= source < len(image) and target['active'][source]:
                        offset = (target['f_emit_hz'][source] - target['f_emit_hz'][frame])/2
                        if abs(offset) <= 3:
                            candidate = offset + 3
                    ax.scatter(candidate, li, facecolors='none', edgecolors='red', s=70)
                ax.set_xticks(list(range(8)))
                ax.set_xticklabels(['-3','-2','-1','0','1','2','3','null'])
                ax.set_yticks(list(range(8)))
                ax.set_yticklabels([-8,-4,-2,-1,1,2,4,8])
                ax.set_xlabel('L3 offset; red = actual same-line source'); ax.set_ylabel('signed lag')
                fig.tight_layout(); fig.savefig(path / 'correspondence.png', dpi=140); plt.close(fig)


def calibrate(model, dataset, device):
    # A fixed histogram estimates the background score quantile on val only.
    # Returning the upper bin edge conservatively bounds val pixel FAR.
    histogram = torch.zeros(10000, dtype=torch.float64)
    negatives = 0
    loader = DataLoader(dataset, batch_size=4, num_workers=4,
                        collate_fn=SpecLineDataBatch.default_collate_fn)
    with torch.no_grad():
        for batch in loader:
            probability = model(batch.network_input.to(device))['seg'].detach().float().cpu().squeeze(1).sigmoid()
            label = batch.ground_truth.squeeze(1)
            valid = batch.valid_mask.squeeze(1) > .5
            values = probability[(label <= .5) & valid]
            histogram += torch.histc(values, bins=10000, min=0., max=1.).double()
            negatives += values.numel()
    allowed = negatives * 0.001
    tails = histogram.flip(0).cumsum(0).flip(0)
    valid = torch.nonzero(tails <= allowed).flatten()
    threshold = float(valid[0]) / 10000 if len(valid) else 1.
    return threshold, {'target_background_pixel_far': .001, 'negative_pixels': negatives,
                       'histogram_bins': 10000, 'split': 'val', 'rule': 'smallest conservative quantile edge'}


def measure_training_cost(model, dataset, device):
    batch = SpecLineDataBatch.default_collate_fn([dataset[i] for i in range(4)])
    model.train(); model.zero_grad(set_to_none=True)
    x = batch.network_input.to(device)
    label, valid = batch.ground_truth.to(device), batch.valid_mask.to(device)
    kwargs = {'valid_mask': valid, 'is_noise_only': batch.is_noise_only.to(device)}
    if getattr(model, 'corr_supervision_enabled', False):
        kwargs['line_metadata'] = batch.metadata
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.cuda.amp.autocast():
        _, loss = model.forward_train(x, label, **kwargs)
    torch.cuda.synchronize()
    forward_ms = (time.perf_counter()-start)*1000
    forward_peak = torch.cuda.max_memory_allocated()
    loss.backward(); torch.cuda.synchronize()
    return {'parameters': sum(p.numel() for p in model.parameters()), 'batch_size': 4,
            'forward_ms': forward_ms, 'forward_backward_ms': (time.perf_counter()-start)*1000,
            'forward_peak_bytes': forward_peak, 'forward_backward_peak_bytes': torch.cuda.max_memory_allocated(),
            'device': torch.cuda.get_device_name(), 'precision': 'autocast-fp16', 'repeats': 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--config', type=Path, help='explicit config for the existing untrained HMM')
    args = parser.parse_args()
    configs = sorted(args.run_dir.glob('**/config_final.yaml'))
    if args.config is not None:
        configs = [args.config]
    if not configs:
        raise FileNotFoundError(f'no completed run config in {args.run_dir}')
    cfg = OmegaConf.load(configs[-1])
    checkpoint = configs[-1].parent / 'checkpoints/last.ckpt'
    model = None if args.baseline else load_model(cfg, str(checkpoint), 'cuda:0')
    threshold, calibration = (.5, {'split': None, 'rule': 'existing binary HMM defaults'}) if args.baseline else calibrate(model, evaluation_dataset(cfg, 'validation'), 'cuda:0')
    out = args.run_dir / ('eval/hmm' if args.baseline else 'eval/last')
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(str(out / 'threshold.json'), {'threshold': threshold, **calibration})
    val = evaluate_split(model, evaluation_dataset(cfg, 'validation'), threshold, baseline=args.baseline)
    test = evaluate_split(model, evaluation_dataset(cfg, 'test'), threshold, baseline=args.baseline, figures=out / 'figures')
    test['threshold'] = threshold
    test['checkpoint'] = str(checkpoint) if not args.baseline else 'not applicable'
    write_json_atomic(str(out / 'validation.json'), val)
    write_json_atomic(str(out / 'metrics.json'), test)
    if not args.baseline:
        write_json_atomic(str(out / 'cost.json'), measure_training_cost(model, evaluation_dataset(cfg, 'test'), 'cuda:0'))
    print(json.dumps(test, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
