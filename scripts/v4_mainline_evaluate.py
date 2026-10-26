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
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate, V4ExternalDataset
from src.data.training_batch import SpecLineDataBatch
from src.metrics.evaluation_adapters import SegmentationEvaluationAdapter, state_to_json_safe
from src.metrics.paired_scene_evaluator import PairedSceneEvaluator
from src.metrics.unified_evaluator import UnifiedSegmentationEvaluator
from src.experiments.run_artifacts import write_json_atomic
from scripts.trajlg_evaluate_checkpoint import load_model
from src.loss.trajectory_correlation_loss import TrajectoryCorrelationLoss, TARGET_VERSION, target_track

EVALUATION_VERSION = 'v4-20261023-shared-correspondence-v4'


def neighbor_offset_classes(meta, builder, query_frame, source_frame, query_cell, frequency_cells):
    """Diagnostic support only; overlap with same-line support is ambiguous."""
    target_frequency = target_track(meta)['f_emit_hz'][query_frame]
    classes = set()
    for track in meta['line_tracks']:
        if track.get('role') != 'background_neighbor' or not track['active'][source_frame]:
            continue
        delta = (track['f_emit_hz'][source_frame] - target_frequency) / builder.stride_f
        for oi, offset in enumerate(builder.frequency_offsets):
            if abs(delta-offset) < 1 and 0 <= query_cell+offset < frequency_cells:
                classes.add(oi)
    return classes


def correspondence_mass_partition(probabilities, same_weights, neighbor_classes):
    """Disjoint masses; never count shared support as identified same-line mass."""
    same = set(np.flatnonzero(np.asarray(same_weights)[:-1] > 0))
    p = np.asarray(probabilities)
    return {
        'same_only_mass': float(sum(p[oi] for oi in same - neighbor_classes)),
        'neighbor_only_mass': float(sum(p[oi] for oi in neighbor_classes - same)),
        'shared_support_mass': float(sum(p[oi] for oi in same & neighbor_classes)),
        'other_offset_mass': float(sum(p[oi] for oi in set(range(len(p)-1)) - same - neighbor_classes)),
    }


def correspondence_diagnostic(value, meta, truth, builder=None):
    """Small direct query audit using exactly the supervision target builder."""
    builder = builder or TrajectoryCorrelationLoss((-8, -4, -2, -1, 1, 2, 4, 8), range(-3, 4))
    lags = builder.temporal_lags
    probs = torch.as_tensor(value[None], dtype=torch.float32)
    valid = torch.as_tensor(np.asarray(meta['valid_mask'])[None, None], dtype=torch.float32)
    loss, logs, supervision = builder(
        probs, [meta], torch.as_tensor(truth[None, None]), valid, return_targets=True)
    target = target_track(meta)
    origin = float(meta.get('frequency_origin_hz',0.0))
    tc, fc = value.shape[-2:]
    centers = np.minimum(builder.frame_centers(tc), len(truth)-1)
    cells = builder.frequency_cells(np.asarray(target['f_emit_hz'])[centers], meta)
    weak_frames = np.asarray(target.get('weak', np.zeros(len(truth), bool)))
    off_frames = np.asarray(target.get('true_off', np.zeros(len(truth), bool)))
    weak, off = weak_frames[centers], off_frames[centers]
    event_cells = np.unique(np.flatnonzero(weak_frames | off_frames)//builder.stride_t)
    selected = event_cells
    if len(selected) > 3:
        selected = selected[np.linspace(0, len(selected)-1, 3).astype(int)]
    rows = []
    targets = supervision['targets'][0].numpy()
    # Include two deterministic supervised null queries, labeled separately
    # from physical-off queries (a mixed off cell must stay ignored).
    background_null = np.argwhere(supervision['null'][0].numpy())[:2]
    for ti in selected:
        fi = int(cells[ti])
        if not 0 <= fi < fc:
            continue
        for li, lag in enumerate(lags):
            p = value[li, :, ti, fi]
            weights = targets[li, ti, fi]
            ignored = bool(supervision['ignored'][0, li, ti, fi])
            row = {'query_kind': 'target_event', 'lag': lag, 'coarse_time': int(ti), 'frame_center': int(centers[ti]),
                   'frequency_cell': fi, 'weak': bool(weak[ti]), 'true_off': bool(off[ti]),
                   'event_intersects_cell': True,
                   'supervised': bool(weights.sum() > 0), 'ignored': ignored,
                   'target_weights': weights.tolist(), 'probabilities': p.tolist(),
                   'null_mass': float(p[-1]), 'entropy_nats': float(-(p * np.log(np.maximum(p, 1e-8))).sum()),
                   'same_line_support_mass': float(p[:-1][weights[:-1] > 0].sum()) if weights[:-1].any() else None}
            source = ti + lag
            neighbor_classes = set()
            if 0 <= source < tc:
                delta_hz = float(target['f_emit_hz'][centers[source]] - target['f_emit_hz'][centers[ti]])
                row.update(displacement_hz=delta_hz, displacement_cells=delta_hz / builder.stride_f,
                           source_frequency_cell=int(cells[source]))
                neighbor_classes = neighbor_offset_classes(meta, builder, centers[ti], centers[source], fi, fc)
            row['neighbor_candidate_mass'] = float(sum(p[oi] for oi in neighbor_classes))
            row['same_neighbor_support_overlap'] = bool(any(weights[oi] > 0 for oi in neighbor_classes))
            row.update(correspondence_mass_partition(p, weights, neighbor_classes))
            rows.append(row)
    for li,ti,fi in background_null:
        p=value[li,:,ti,fi]
        rows.append({'query_kind':'supervised_null', 'lag':lags[li], 'coarse_time':int(ti),
                     'frame_center':int(centers[ti]), 'frequency_cell':int(fi),
                     'weak':False,'true_off':False,'event_intersects_cell':False,
                     'supervised':True,'ignored':False,'target_weights':targets[li,ti,fi].tolist(),
                     'probabilities':p.tolist(),'null_mass':float(p[-1]),
                     'entropy_nats':float(-(p*np.log(np.maximum(p,1e-8))).sum()),
                     'same_line_support_mass':None,'neighbor_candidate_mass':None,
                     'same_neighbor_support_overlap':False})
    return {'target_version': TARGET_VERSION, 'stride': [builder.stride_t, builder.stride_f],
            'component_id': meta['target_component_id'], 'pair_id': meta.get('pair_id'),
            'variant': meta.get('variant'), 'loss_corr': float(loss),
            'supervision': {k: float(v) for k, v in logs.items()}, 'queries': rows,
            'interpretation': 'Limited query evidence; overlapping offset support cannot establish line identity.'}


def evaluation_dataset(cfg, split):
    from hydra.utils import instantiate
    dataset_cfg = instantiate(cfg.data.dataset)
    dataset_cfg.len_each_epoch = 600
    dataset_cfg.random_snr = True
    dataset_cfg.snr_range = [-28, -19]
    return DatasetOnlineGenerate(dataset_cfg, [], dataset_role=split)


def cached_segmentation(model, batch, device, cache_file=None):
    """Optional immutable prediction cache; GT is stored offline, never forwarded."""
    if cache_file is not None and cache_file.exists():
        saved = torch.load(cache_file, map_location='cpu')
        if ([m['sample_id'] for m in saved['metadata']] !=
                [m['sample_id'] for m in batch.metadata] or
                not torch.equal(saved['network_input'], batch.network_input)):
            raise ValueError('prediction cache input identity mismatch')
        return {'seg': saved['seg']}
    outputs = model(batch.network_input.to(device))
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        saved = {key: getattr(batch, key) for key in
                 ('network_input', 'ground_truth', 'valid_mask', 'metadata')}
        saved['seg'] = outputs['seg'].detach().float().cpu()
        temporary = cache_file.with_suffix('.tmp')
        torch.save(saved, temporary)
        temporary.replace(cache_file)
    return outputs


def evaluate_split(model, dataset, threshold, device='cuda:0', baseline=False, figures=None,
                   prediction_cache=None):
    paired = PairedSceneEvaluator(threshold=threshold)
    adapter = SegmentationEvaluationAdapter(
        evaluator=UnifiedSegmentationEvaluator(threshold=threshold, compute_widths=False),
        paired_evaluator=paired)
    loader = DataLoader(dataset, batch_size=4, num_workers=4,
                        collate_fn=SpecLineDataBatch.default_collate_fn)
    samples = {}
    elapsed = 0.0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if baseline:
                from scripts.v4_external_baseline import baseline_mask
                start = time.perf_counter()
                binary = np.stack([baseline_mask(item.squeeze().numpy()) for item in batch.network_input])
                logits = torch.from_numpy(np.where(binary > 0.5, 20., -20.).astype('float32'))
                outputs = {'seg': logits}
            else:
                inputs = batch.network_input.to(device)
                if str(device).startswith('cuda'): torch.cuda.synchronize()
                start = time.perf_counter()
                cache_file = prediction_cache / f'{batch_index:04d}.pt' if prediction_cache is not None else None
                outputs = cached_segmentation(model, batch, device, cache_file)
                if str(device).startswith('cuda'): torch.cuda.synchronize()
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
    result['evaluation_version'] = EVALUATION_VERSION
    if figures:
        builder = None
        if model is not None and getattr(model, 'null_correspondence_enabled', False):
            pglg = model.cfg.get('pglg', {}) if isinstance(model.cfg, dict) else model.cfg.pglg
            builder = model.corr_supervision or TrajectoryCorrelationLoss(
                model.trajectory_mixer.temporal_lags, model.trajectory_mixer.frequency_offsets,
                pglg.get('corr_supervision', {}).get('stride', [4, 2]))
        save_figures(samples, threshold, figures, builder)
    return result


def save_figures(samples, threshold, path, builder=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    builder = builder or TrajectoryCorrelationLoss((-8,-4,-2,-1,1,2,4,8), range(-3,4))
    path.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(15, 5), sharey=True)
    for ax, variant in zip(axes, ('A', 'B', 'C', 'D')):
        if variant not in samples:
            continue
        image, truth, pred, meta, _ = samples[variant]
        origin = float(meta.get('frequency_origin_hz',0.0))
        ax.imshow(np.log1p(image), origin='lower', aspect='auto', cmap='gray',extent=[origin-.5,origin+image.shape[1]-.5,-.5,image.shape[0]-.5])
        yy, xx = np.nonzero(truth)
        ax.scatter(xx+origin, yy, s=0.5, c='lime', label='GT')
        yy, xx = np.nonzero(pred > threshold)
        ax.scatter(xx+origin, yy, s=0.5, c='red', alpha=.5, label='prediction')
        ax.set_title(f'{variant}: {meta.get("pair_id")}')
        ax.set_xlabel('frequency bin (1 Hz)')
    axes[0].set_ylabel('frame (1 s)')
    fig.tight_layout(); fig.savefig(path / 'paired-scenes.png', dpi=140); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, variant in zip(axes, ('B', 'D')):
        image, truth, pred, meta, _ = samples[variant]
        target = target_track(meta)
        bins = np.floor(np.asarray(target['f_emit_hz'])-float(meta.get('frequency_origin_hz',0.0))).astype(int).clip(0, pred.shape[1]-1)
        ax.plot(pred[np.arange(len(bins)), bins], label='target-bin score')
        ax.plot(np.asarray(target['weak'], float), label='weak')
        ax.plot(np.asarray(target['true_off'], float), label='true off')
        ax.axhline(threshold, color='red', ls='--', label='val threshold')
        ax.set_title(variant); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path / 'weak-off.png', dpi=140); plt.close(fig)
    if 'C' in samples:
        image, truth, pred, meta, diag = samples['C']
        weak = np.asarray(target_track(meta)['weak'], bool)
        frame = int(np.flatnonzero(weak)[len(np.flatnonzero(weak))//2]) if weak.any() else len(image)//2
        fig, ax = plt.subplots(figsize=(8, 3))
        origin = float(meta.get('frequency_origin_hz',0.0))
        axis = origin+np.arange(image.shape[1])
        ax.plot(axis,image[frame] / max(float(image[frame].max()), 1e-8), label='normalized input')
        ax.plot(axis,pred[frame], label='prediction')
        for track in meta['line_tracks']:
            ax.axvline(track['f_emit_hz'][frame], ls='--', label=track.get('role', 'line'))
        ax.legend(); ax.set_xlabel('frequency Hz'); fig.tight_layout()
        fig.savefig(path / 'neighbor-profile.png', dpi=140); plt.close(fig)
        if diag:
            np.savez_compressed(path / 'correspondence-cache.npz', **diag)
            value = diag.get('correspondence_probs')
            if value is not None:
                t3 = min(frame // builder.stride_t, value.shape[-2]-1)
                frame = min(int(builder.frame_centers(value.shape[-2])[t3]), len(image)-1)
                f3 = int(builder.frequency_cells(target_track(meta)['f_emit_hz'][frame], meta))
                if not 0 <= f3 < value.shape[-1]:
                    return
                distribution = value[:, :, t3, f3]
                fig, ax = plt.subplots(figsize=(8, 3))
                ax.imshow(distribution, aspect='auto', origin='lower', vmin=0, vmax=1)
                # Only display builder-supervised support, never guessed GT identity.
                supervision = builder.build_targets(
                    [meta], torch.as_tensor(truth[None,None]),
                    torch.as_tensor(np.asarray(meta['valid_mask'])[None,None]), value.shape[-2:])
                for li in range(len(builder.temporal_lags)):
                    support = np.flatnonzero(supervision['targets'][0,li,t3,f3] > 0)
                    ax.scatter(support, np.full(len(support), li), facecolors='none', edgecolors='red', s=70)
                ax.set_xticks(range(len(builder.frequency_offsets)+1)); ax.set_xticklabels([*builder.frequency_offsets,'null'])
                ax.set_yticks(range(len(builder.temporal_lags))); ax.set_yticklabels(builder.temporal_lags)
                ax.set_xlabel('L3 offset/null; red = legal supervision support'); ax.set_ylabel('signed lag')
                fig.tight_layout(); fig.savefig(path / 'correspondence.png', dpi=140); plt.close(fig)
    diagnostics = []
    for variant in ('B', 'C', 'D'):
        if variant in samples:
            _, truth, _, meta, diag = samples[variant]
            if 'correspondence_probs' in diag:
                diagnostics.append(correspondence_diagnostic(diag['correspondence_probs'], meta, truth, builder))
    if diagnostics:
        write_json_atomic(str(path / 'correspondence.json'), {'evaluation_version': EVALUATION_VERSION, 'scenes': diagnostics})


def calibrate(model, dataset, device, prediction_cache=None):
    # A fixed histogram estimates the background score quantile on val only.
    # Returning the upper bin edge conservatively bounds val pixel FAR.
    histogram = torch.zeros(10000, dtype=torch.float64)
    negatives = 0
    loader = DataLoader(dataset, batch_size=4, num_workers=4,
                        collate_fn=SpecLineDataBatch.default_collate_fn)
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            cache_file = prediction_cache / f'{batch_index:04d}.pt' if prediction_cache is not None else None
            probability = cached_segmentation(model, batch, device, cache_file)['seg'].detach().float().cpu().squeeze(1).sigmoid()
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
    parser.add_argument('--output-dir', type=Path, help='new version destination; preserve historical evaluation')
    parser.add_argument('--checkpoint',type=Path,help='explicit frozen checkpoint with --config')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--external-manifest',type=Path)
    parser.add_argument('--threshold-file',type=Path,help='required simulation-val frozen threshold for external validation')
    parser.add_argument('--skip-cost',action='store_true',help='reuse recorded cost for evaluation-only continuation')
    args = parser.parse_args()
    out = args.output_dir or args.run_dir / ('eval/hmm' if args.baseline else 'eval/last')
    if (out/'metrics.json').exists():
        raise FileExistsError(f'completed evaluation exists at {out}; preserve and reuse it')
    if not args.baseline and not args.skip_cost and not args.device.startswith('cuda'):
        parser.error('CPU evaluation must use --skip-cost; training cost is measured on the allocated GPU')
    configs = sorted(args.run_dir.glob('**/config_final.yaml'))
    if args.config is not None:
        configs = [args.config]
    if not configs:
        raise FileNotFoundError(f'no completed run config in {args.run_dir}')
    cfg = OmegaConf.load(configs[-1])
    checkpoint = args.checkpoint or configs[-1].parent / 'checkpoints/last.ckpt'
    model = None if args.baseline else load_model(cfg, str(checkpoint), args.device)
    if args.external_manifest:
        if not args.threshold_file:
            parser.error('external evaluation requires a pre-frozen simulation-val threshold')
        calibration = json.loads(args.threshold_file.read_text())
        threshold = calibration['threshold']
        dataset_for = lambda split: V4ExternalDataset(args.external_manifest,split)
    else:
        threshold, calibration = (.5, {'split': None, 'rule': 'existing binary HMM defaults'}) if args.baseline else calibrate(model, evaluation_dataset(cfg, 'validation'), args.device)
        dataset_for = lambda split: evaluation_dataset(cfg,split)
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(str(out / 'threshold.json'), {'threshold': threshold, **calibration})
    val = evaluate_split(model, dataset_for('validation'), threshold, device=args.device, baseline=args.baseline)
    test = evaluate_split(model, dataset_for('test'), threshold, device=args.device, baseline=args.baseline, figures=out / 'figures')
    test['threshold'] = threshold
    test['checkpoint'] = str(checkpoint) if not args.baseline else 'not applicable'
    test['config'] = str(configs[-1])
    test['external_manifest'] = str(args.external_manifest) if args.external_manifest else None
    test['frequency_origin_hz'] = json.loads(args.external_manifest.read_text()).get('frequency_origin_hz',0) if args.external_manifest else 0
    test['frequency_hz'] = [test['frequency_origin_hz'],test['frequency_origin_hz']+255]
    write_json_atomic(str(out / 'validation.json'), val)
    write_json_atomic(str(out / 'metrics.json'), test)
    if not args.baseline and not args.skip_cost:
        write_json_atomic(str(out / 'cost.json'), measure_training_cost(model, evaluation_dataset(cfg, 'test'), args.device))
    print(json.dumps(test, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
