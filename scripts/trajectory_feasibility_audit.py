#!/usr/bin/env python
"""Bounded frozen-checkpoint audit; no optimizer, calibration or training."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.v4_mainline_evaluate import evaluation_dataset, correspondence_diagnostic
from src.data.training_batch import SpecLineDataBatch
from src.loss.trajectory_correlation_loss import TrajectoryCorrelationLoss, target_track, TARGET_VERSION
from src.metrics.paired_scene_evaluator import PairedSceneEvaluator


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def pair_summary(rows):
    """Equal pair weight; never treat repeated frames as replicates."""
    groups = {}
    for row in rows:
        groups.setdefault(row['pair_id'], []).append(row)
    fields = {
        'weak_recall': ('weak_hits', 'weak_frames'),
        'off_fill': ('off_false_fill_frames', 'off_frames'),
        'localization_hz': ('frequency_error_sum_hz', 'frequency_matched_line_frames'),
        'unmatched': ('unmatched_line_frames', 'line_frames'),
        'neighbor_interference_proxy': ('weak_neighbor_conflicts', 'weak_neighbor_frames'),
        'strong_neighbor_recall': ('strong_neighbor_hits', 'strong_neighbor_frames'),
        'weak_width_bins': ('weak_matched_width_sum', 'weak_matched_width_count'),
    }
    pairs = {}
    for pair, members in groups.items():
        pairs[pair] = {}
        for name, (num, den) in fields.items():
            denominator = sum(row.get(den, 0) for row in members)
            pairs[pair][name] = sum(row.get(num, 0) for row in members) / denominator if denominator else None
    means = {}
    for name in fields:
        values = [row[name] for row in pairs.values() if row[name] is not None]
        means[name] = {'mean': float(np.mean(values)) if values else None, 'pairs': len(values)}
    return {'by_pair': pairs, 'mean': means}


def forward_probe(model, samples, device, threshold, capture_lag_weights=False):
    """Re-decode cached skips with only the final mixer residual removed."""
    captured = {}
    handles = [
        model.trajectory_mixer.drift.register_forward_hook(lambda m, a, o: captured.update(drift=o)),
        model.trajectory_correlation.register_forward_hook(lambda m, a, o: captured.update(corr=o)),
        model.decoder.register_forward_pre_hook(lambda m, a: captured.update(decoder=a)),
    ]
    if capture_lag_weights:
        handles.append(model.trajectory_mixer.lag_weight_proj.register_forward_hook(
            lambda m, a, o: captured.update(lag_weights=o.softmax(1))))
    mixer = model.trajectory_mixer
    pglg = model.cfg.get('pglg', {}) if isinstance(model.cfg, dict) else model.cfg.pglg
    builder = TrajectoryCorrelationLoss(mixer.temporal_lags, mixer.frequency_offsets,
        pglg.get('corr_supervision', {}).get('stride', [4, 2]))
    predictions, diagnostics, probes = [], [], []
    try:
        with torch.no_grad():
            for sample in samples:
                outputs = model(sample.network_input[None].to(device))
                bottleneck, skips = captured['decoder']
                skips = list(skips)
                skips[1] = captured['drift']
                without = model.seg_head(model.decoder(bottleneck, skips))
                predictions.append(outputs['seg'][0, 0].cpu())
                probes.append(without[0, 0].cpu())
                if sample.metadata['variant'] not in ('B', 'C', 'D'):
                    continue
                corr = captured['corr']
                probs = corr.get('correspondence_probs')
                if probs is None:
                    # A2 already has correlation and soft offset alignment.
                    # Its absent null is displayed as zero, never fabricated.
                    shape = (1, len(mixer.temporal_lags), len(mixer.frequency_offsets), *outputs['trajectory_correlation'].shape[-2:])
                    valid = corr['correlation_valid_mask'].view(shape)
                    p = corr['offset_logits'].view(shape).masked_fill(~valid, -1e4).softmax(2) * valid
                    p = p / p.sum(2, keepdim=True).clamp_min(1e-8)
                    probs = torch.cat((p, torch.zeros_like(p[:, :, :1])), 2)
                diagnostic = correspondence_diagnostic(probs[0].cpu().numpy(), sample.metadata,
                    sample.ground_truth[0].numpy(), builder)
                diagnostic['null_class_present'] = bool(model.null_correspondence_enabled)
                if capture_lag_weights:
                    lag_weights = captured['lag_weights'][0].cpu().numpy()
                    for query in diagnostic['queries']:
                        li = mixer.temporal_lags.index(query['lag'])
                        weight = float(lag_weights[li, query['coarse_time'], query['frequency_cell']])
                        query['lag_weight'] = weight
                        query['lag_weighted_probabilities'] = [weight*p for p in query['probabilities']]
                diagnostics.append(diagnostic)
    finally:
        for handle in handles:
            handle.remove()
    results = {}
    for mode, values in (('full', predictions), ('residual_removed', probes)):
        evaluator = PairedSceneEvaluator(threshold)
        evaluator.update(torch.stack(values), [s.metadata for s in samples])
        result = evaluator.compute()
        result['pair_summary'] = pair_summary(result['scenes'])
        h0 = [p for p, s in zip(values, samples) if s.metadata['variant'] == 'H0']
        result['h0_false_pixels'] = sum(int((p.sigmoid() > threshold).sum()) for p in h0)
        result['h0_pixels'] = sum(p.numel() for p in h0)
        result['h0_far'] = result['h0_false_pixels'] / result['h0_pixels'] if result['h0_pixels'] else None
        results[mode] = result
    return {'predictions': predictions, 'residual_removed': probes, 'metrics': results, 'correspondence': diagnostics}


def timing(model, batch, device):
    """One warmup and one measured FP16 batch, eval mode, no optimizer step."""
    x, y, valid = (v.to(device) for v in (batch.network_input, batch.ground_truth, batch.valid_mask))
    model.zero_grad(set_to_none=True)
    with torch.no_grad(), torch.cuda.amp.autocast():
        model(x)
    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.cuda.amp.autocast():
        start = clock()
        outputs = model(x)
        forward_end = clock()
        loss, _ = model.loss(outputs, y, valid)
        seg_end = clock()
        if model.corr_supervision is not None:
            corr, _ = model.corr_supervision(outputs['correspondence_probs'], batch.metadata, y, valid)
            loss = loss + model.corr_loss_weight * corr
        aux_end = clock()
    loss.backward()
    backward_end = clock()
    result = dict(pure_forward_ms=1000*(forward_end-start), segmentation_loss_ms=1000*(seg_end-forward_end),
                  auxiliary_target_and_loss_ms=1000*(aux_end-seg_end), backward_ms=1000*(backward_end-aux_end),
                  peak_gib=torch.cuda.max_memory_allocated()/2**30, finite_loss=bool(torch.isfinite(loss)),
                  finite_gradients=all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None))
    model.zero_grad(set_to_none=True)
    return result


def target_parity(samples, previous):
    spec = importlib.util.spec_from_file_location('previous_corr', previous)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    builders = [cls((-8,-4,-2,-1,1,2,4,8), range(-3,4))
                for cls in (module.TrajectoryCorrelationLoss, TrajectoryCorrelationLoss)]
    torch.manual_seed(42)
    for sample in samples:
        p = torch.randn(1, 8, 8, 64, 128).softmax(2)
        before, after = [builder(p, [sample.metadata], sample.ground_truth[None],
                         sample.valid_mask[None], return_targets=True) for builder in builders]
        assert torch.equal(before[0], after[0])
        assert all(torch.equal(before[2][k], after[2][k]) for k in before[2])
    return {'samples': len(samples), 'loss_and_targets_bitwise_equal_to_pre_edit': True,
            'previous_source_sha256': digest(previous), 'target_version': TARGET_VERSION}


def figures(samples, data, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for pair, pair_id in enumerate(dict.fromkeys(s.metadata['pair_id'] for s in samples)):
        fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True)
        for row, variant in enumerate(('B', 'C', 'D')):
            index = next(i for i,s in enumerate(samples) if s.metadata['pair_id'] == pair_id and s.metadata['variant'] == variant)
            sample = samples[index]
            meta = sample.metadata
            track = target_track(meta)
            event = np.flatnonzero(np.asarray(track['weak']) | np.asarray(track['true_off']))
            middle = int(event[len(event)//2])
            t0, t1 = max(0, middle-8), min(256, middle+9)
            center = float(track['f_emit_hz'][middle])
            f0, f1 = max(0, int(center)-7), min(256, int(center)+8)
            images = [np.log1p(sample.network_input[0].numpy())]
            images += [data[name]['predictions'][index].sigmoid().numpy() for name in ('A2', 'A2-S')]
            for col, (title, img) in enumerate(zip(('input', 'A2', 'A2-S'), images)):
                ax = axes[row, col]
                ax.imshow(img[t0:t1, f0:f1], origin='lower', aspect='auto',
                          extent=[f0-.5,f1-.5,t0-.5,t1-.5], cmap='magma',
                          vmin=0 if col else None, vmax=1 if col else None)
                for tr in meta['line_tracks']:
                    freq = np.asarray(tr['f_emit_hz'])[t0:t1]
                    if np.any((freq >= f0) & (freq < f1)):
                        ax.plot(freq, np.arange(t0,t1), 'c--', lw=.8)
                if col:
                    threshold = data[title]['threshold']
                    yy, xx = np.nonzero(img[t0:t1,f0:f1] > threshold)
                    ax.scatter(xx+f0, yy+t0, facecolors='none', edgecolors='white', s=12)
                ax.axhspan(event[0]-.5,event[-1]+.5, color='lime', alpha=.12)
                ax.set_title(f'{variant} {title}'); ax.set_xlabel('Hz')
                if col == 0: ax.set_ylabel('frame (1 s)')
        fig.suptitle(pair_id + ' | frozen val thresholds')
        fig.tight_layout(); fig.savefig(path/f'pair-{pair}.png',dpi=130); plt.close(fig)


def supplement(args):
    """First compact-bump validation pair selected by geometry, before scores."""
    destination = args.output/'motion_probe'
    destination.mkdir(exist_ok=True)
    if (destination/'audit.json').exists():
        raise FileExistsError('reuse completed supplement audit')
    cache = destination/'samples.pt'
    if cache.exists():
        samples = torch.load(cache, map_location='cpu')
    else:
        cfg = OmegaConf.load(args.output/'motion/data/config.yaml')
        dataset = evaluation_dataset(cfg, 'validation')
        samples = None
        for pair in range(len(dataset)//5):
            sample = dataset[pair*5+1]
            meta = sample.metadata
            index = next(i for i,t in enumerate(meta['line_tracks']) if t is target_track(meta))
            if meta['track_types'][index] == 'local_bump' and meta['motion_fade_selected']:
                samples = [dataset[pair*5+i] if i != 1 else sample for i in range(5)]
                break
        if samples is None:
            raise RuntimeError('no qualifying validation pair; do not modify the frozen distribution')
        torch.save(samples, cache)
    models = {}
    for name in ('A2','A2-S'):
        saved = destination/f'{name}.pt'
        if saved.exists():
            models[name] = torch.load(saved,map_location='cpu')
            continue
        frozen = torch.load(args.output/f'{name}.pt', map_location='cpu')
        identity = frozen['identity']
        assert digest(identity['checkpoint']) == identity['checkpoint_sha256']
        model = load_model(OmegaConf.load(identity['config']), identity['checkpoint'], args.device)
        data = forward_probe(model, samples, args.device, frozen['threshold'])
        data.update(identity=identity, threshold=frozen['threshold'])
        torch.save(data,saved); models[name] = data
        del model
        torch.cuda.empty_cache()
    figures(samples,models,destination)
    write_json(destination/'audit.json', {
        'selection': 'first validation target local_bump with motion_fade_selected; no model score selection',
        'pair_id': samples[0].metadata['pair_id'], 'no_training': True,
        'models': {k: {f:v for f,v in d.items() if f not in ('predictions','residual_removed')} for k,d in models.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--supplement', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.supplement:
        supplement(args)
        return
    if (args.output/'audit.json').exists():
        raise FileExistsError('reuse completed audit.json; no repeated model execution')
    runs = {name: args.original/f'V4_MAINLINE_{name}_seed42' for name in ('A2', 'A2-S')}
    configs = {name: next(run.glob('**/config_final.yaml')) for name, run in runs.items()}
    sample_cache = args.output/'samples.pt'
    if sample_cache.exists():
        cached = torch.load(sample_cache, map_location='cpu')
    else:
        dataset = evaluation_dataset(OmegaConf.load(configs['A2']), 'validation')
        loader = DataLoader(Subset(dataset, [1,2,3,4]), batch_size=4, num_workers=0,
                            collate_fn=SpecLineDataBatch.default_collate_fn)
        start = time.perf_counter()
        batch = next(iter(loader))
        wait_ms = 1000*(time.perf_counter()-start)
        samples = [dataset[i] for i in range(15)]
        cached = {'samples': samples, 'batch': batch, 'data_wait_ms': wait_ms}
        torch.save(cached, sample_cache)
    samples, batch = cached['samples'], cached['batch']
    parity = target_parity(samples, args.output/'pre_edit/trajectory_correlation_loss.py')
    models = {}
    for name, run in runs.items():
        cache = args.output/f'{name}.pt'
        if cache.exists():
            models[name] = torch.load(cache, map_location='cpu')
            continue
        checkpoint = configs[name].parent/'checkpoints/last.ckpt'
        state = torch.load(checkpoint, map_location='cpu')
        identity = {'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint),
                    'epoch': state['epoch'], 'step': state['global_step'], 'config': str(configs[name]),
                    'config_sha256': digest(configs[name])}
        del state
        threshold = json.loads((run/'eval/last/threshold.json').read_text())['threshold']
        model = load_model(OmegaConf.load(configs[name]), str(checkpoint), args.device)
        data = forward_probe(model, samples, args.device, threshold)
        data.update(identity=identity, threshold=threshold, timing=timing(model,batch,args.device))
        torch.save(data, cache)
        models[name] = data
        del model
        torch.cuda.empty_cache()
        print(name, data['timing'], flush=True)
    figures(samples, models, args.output)
    result = {'population': 'first three validation pair_ids, 15 samples; not test',
              'no_training': True, 'device': torch.cuda.get_device_name(), 'target_parity': parity,
              'data_wait_ms': cached['data_wait_ms'],
              'data_wait_scope': 'one cold batch, num_workers=0, generation + collation; not production overlap',
              'models': {k: {f:v for f,v in d.items() if f not in ('predictions','residual_removed')} for k,d in models.items()}}
    write_json(args.output/'audit.json', result)


if __name__ == '__main__':
    main()
