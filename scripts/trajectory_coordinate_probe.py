#!/usr/bin/env python
"""Frozen A2 coordinate intervention on four already selected validation pairs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf

from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_feasibility_audit import digest, pair_summary, write_json
from src.loss.trajectory_correlation_loss import target_track
from src.metrics.paired_scene_evaluator import PairedSceneEvaluator


def fixed_frequency_logits(logits, offsets):
    """Intervene on coordinates only; no labels, metadata or model state."""
    offsets = tuple(offsets)
    if offsets.count(0) != 1 or logits.ndim != 5 or logits.shape[2] != len(offsets):
        raise ValueError('expected [B,lag,offset,T,F] and exactly one offset0')
    fixed = torch.full_like(logits, -1e4)
    fixed[:, :, offsets.index(0)] = 0
    return fixed


@torch.no_grad()
def coordinate_probe(model, network_input):
    """One encoder pass; identical replay and offset0 mixer/decoder reuse skips."""
    if model.training or model.experiment_variant != 'A2' or model.restore_stages:
        raise ValueError('probe requires frozen eval-mode A2 without restore')
    captured = {}
    handles = [
        model.trajectory_mixer.register_forward_pre_hook(lambda m, a: captured.update(feature=a[0])),
        model.trajectory_mixer.register_forward_hook(lambda m, a, o: captured.update(mixer=o['output'])),
        model.trajectory_correlation.register_forward_hook(lambda m, a, o: captured.update(corr=o)),
        model.trajectory_mixer.drift.register_forward_hook(lambda m, a, o: captured.update(drift=o)),
        model.trajectory_mixer.lag_weight_proj.register_forward_hook(lambda m, a, o: captured.update(lag=o)),
        model.decoder.register_forward_pre_hook(lambda m, a: captured.update(decoder=a)),
    ]
    try:
        learned = model(network_input)['seg']
    finally:
        for handle in handles:
            handle.remove()
    bottleneck, original_skips = captured['decoder']
    replay = model.seg_head(model.decoder(bottleneck, original_skips))
    if not torch.allclose(learned, replay, rtol=0, atol=1e-6):
        raise AssertionError('identity decoder replay differs from original output')
    if not torch.equal(original_skips[1], captured['mixer']):
        raise AssertionError('L3 skip is not the mixer output')
    repeated = {}
    handles = [
        model.trajectory_mixer.drift.register_forward_hook(lambda m, a, o: repeated.update(drift=o)),
        model.trajectory_mixer.lag_weight_proj.register_forward_hook(lambda m, a, o: repeated.update(lag=o)),
    ]
    corr = captured['corr']
    try:
        fixed_mixer = model.trajectory_mixer(
            captured['feature'],
            alignment_logits=fixed_frequency_logits(corr['offset_logits'], model.trajectory_mixer.frequency_offsets),
            valid_mask=corr['correlation_valid_mask'],
            confidence=corr['trajectory_confidence'],
        )['output']
    finally:
        for handle in handles:
            handle.remove()
    for name in ('drift', 'lag'):
        if not torch.equal(repeated[name], captured[name]):
            raise AssertionError(f'{name} changed in coordinate-only intervention')
    skips = list(original_skips)
    skips[1] = fixed_mixer
    fixed = model.seg_head(model.decoder(bottleneck, skips))
    if not torch.isfinite(learned).all() or not torch.isfinite(fixed).all():
        raise AssertionError('non-finite probe logits')
    return {
        'learned': learned[0, 0].cpu(), 'fixed': fixed[0, 0].cpu(),
        'decoder_replay_max_abs': float((replay-learned).abs().max()),
        'lag_logits_identical': True, 'drift_identical': True,
        'mixer_change_mean_abs': float((fixed_mixer-captured['mixer']).abs().mean()),
        'output_change_mean_abs': float((fixed-learned).abs().mean()),
    }


def state_digest(model):
    signature = hashlib.sha256()
    for name, value in model.state_dict().items():
        signature.update(name.encode())
        signature.update(value.detach().cpu().contiguous().numpy().tobytes())
    return signature.hexdigest()


def summarize(samples, results, threshold):
    metrics = {}
    for mode in ('learned', 'fixed'):
        values = [r[mode] for r in results]
        evaluator = PairedSceneEvaluator(threshold)
        evaluator.update(torch.stack(values), [s.metadata for s in samples])
        data = evaluator.compute()
        data['pair_summary'] = pair_summary(data['scenes'])
        fp = background = h0_fp = h0_pixels = 0
        for sample, logits in zip(samples, values):
            predicted = logits.sigmoid() > threshold
            negatives = (sample.ground_truth[0] == 0) & (sample.valid_mask[0] > 0)
            fp += int((predicted & negatives).sum())
            background += int(negatives.sum())
            if sample.metadata['variant'] == 'H0':
                h0_fp += int((predicted & negatives).sum())
                h0_pixels += int(negatives.sum())
        data.update(background_false_pixels=fp, background_pixels=background,
                    background_far=fp/background if background else None,
                    h0_false_pixels=h0_fp, h0_pixels=h0_pixels,
                    h0_far=h0_fp/h0_pixels if h0_pixels else None)
        metrics[mode] = data
    return metrics


def figures(groups, threshold, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for group, suffix in (('legacy', 'p1'), ('compact_motion', 'p20')):
        samples, results = groups[group]
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for row, variant in enumerate(('B', 'C')):
            index = next(i for i, s in enumerate(samples)
                         if s.metadata['pair_id'].endswith(':'+suffix) and s.metadata['variant'] == variant)
            sample, result = samples[index], results[index]
            track = target_track(sample.metadata)
            weak = np.flatnonzero(track['weak'])
            midpoint = int(weak[len(weak)//2])
            lo, hi = max(0, midpoint-10), min(sample.network_input.shape[-2], midpoint+11)
            origin = float(sample.metadata.get('frequency_origin_hz', 0))
            frequency = np.asarray(track['f_emit_hz'])-origin
            left, right = max(0, int(frequency[midpoint])-5), min(sample.network_input.shape[-1], int(frequency[midpoint])+6)
            extent = [origin+left-.5, origin+right-.5, lo-.5, hi-.5]
            axes[row, 0].imshow(np.log1p(sample.network_input[0, lo:hi, left:right]), origin='lower', aspect='auto', extent=extent, cmap='magma')
            for line in sample.metadata['line_tracks']:
                color = 'deepskyblue' if line is track else ('lime' if line.get('role') == 'background_neighbor' else 'white')
                axes[row, 0].plot(np.asarray(line['f_emit_hz'])[lo:hi], np.arange(lo, hi), color=color, lw=1)
            axes[row, 0].set(xlim=extent[:2], ylim=extent[2:], title=f'{variant}: input; target blue / neighbor green', xlabel='Hz', ylabel='raw frame')
            times = np.arange(lo, hi)
            bins = np.floor(frequency[lo:hi]).astype(int)
            for mode, label, style in (('learned', 'learned offsets', '-'), ('fixed', 'offset0 intervention', '--')):
                axes[row, 1].plot(times, result[mode].sigmoid()[times, bins], style, label=label)
            axes[row, 1].axhline(threshold, color='grey', ls=':')
            axes[row, 1].axvspan(weak[0]-.5, weak[-1]+.5, alpha=.15, color='green')
            axes[row, 1].set(ylim=(0, 1), title='Probability at floor(GT Hz), not matching recall', xlabel='raw frame')
            axes[row, 1].legend(fontsize=8)
            delta = (result['learned'].sigmoid()-result['fixed'].sigmoid())[lo:hi, left:right]
            bound = max(float(delta.abs().max()), 1e-6)
            im = axes[row, 2].imshow(delta, origin='lower', aspect='auto', extent=extent, cmap='RdBu_r', vmin=-bound, vmax=bound)
            axes[row, 2].plot(frequency[lo:hi]+origin, times, color='black', ls='--', lw=1)
            axes[row, 2].set(title='Learned minus offset0 probability', xlabel='Hz', ylabel='raw frame')
            fig.colorbar(im, ax=axes[row, 2])
        fig.suptitle(f'{group} {suffix}: frozen A2; same lags/confidence/decoder; threshold={threshold}')
        fig.tight_layout()
        fig.savefig(output/f'{group}-{suffix}.png', dpi=135)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-root', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--summarize-only', action='store_true', help='reuse completed logits; no model load or forward')
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.audit_root
    output = root/'coordinate_probe'
    output.mkdir(exist_ok=True)
    frozen = root/'frozen_models/A2'
    identity = json.loads((frozen/'checkpoint.json').read_text())
    threshold = json.loads((frozen/'threshold.json').read_text())['threshold']
    sources = {'legacy': root, 'compact_motion': root/'motion_probe'}
    samples = {}
    for group, base in sources.items():
        cached = torch.load(base/'samples.pt', map_location='cpu')
        samples[group] = cached['samples'] if isinstance(cached, dict) else cached
    expected = {'legacy': ['val:9127321:e0:p'+str(i) for i in (0, 1, 2)],
                'compact_motion': ['val:9127321:e0:p20']}
    for group, members in samples.items():
        assert [(s.metadata['pair_id'], s.metadata['variant']) for s in members] == [
            (pair, variant) for pair in expected[group] for variant in ('A', 'B', 'C', 'D', 'H0')]
    if args.summarize_only:
        results = torch.load(output/'result.pt', map_location='cpu')
    else:
        if (output/'result.pt').exists():
            raise FileExistsError('completed logits exist; use --summarize-only')
        previous_source = json.loads((root/'stage1_population/source_manifest.json').read_text())
        for path, sha in previous_source['files'].items():
            assert digest(ROOT/path) == sha, f'changed stage1 source: {path}'
        assert digest(identity['checkpoint']) == identity['checkpoint_sha256']
        assert digest(frozen/'config_final.yaml') == identity['config_sha256']
        protocol = {
            'checkpoint': identity, 'threshold': threshold, 'pair_ids': expected,
            'script_sha256': digest(__file__), 'stage1_source_sha256': digest(root/'stage1_population/source_manifest.json'),
            'inputs': {g: digest(p/'samples.pt') for g, p in sources.items()},
            'reference_logits': {g: digest(p/'A2.pt') for g, p in sources.items()},
            'intervention': 'offset0 only; retain original lag logits, confidence, value space, boundaries and decoder',
            'max_full_forwards': 20, 'training': False, 'metadata_in_forward': False,
            'interpretation': 'conditional coordinate intervention, not an independently trained fixed-frequency baseline',
        }
        if (output/'protocol.json').exists():
            assert json.loads((output/'protocol.json').read_text()) == protocol
        else:
            write_json(output/'protocol.json', protocol)
        started = time.time()
        launch = {'pid': os.getpid(), 'pgid': os.getpgid(0), 'start_unix': started,
                  'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'DO_NOT_RELAUNCH': 'YES'}
        print(json.dumps(launch), flush=True)
        write_json(output/f'launch-{os.getpid()}.json', launch)
        model = load_model(OmegaConf.load(frozen/'config_final.yaml'), identity['checkpoint'], args.device)
        model.requires_grad_(False)
        before = state_digest(model)
        results = {}
        (output/'scenes').mkdir(exist_ok=True)
        new_forwards = 0
        for group, members in samples.items():
            old = torch.load(sources[group]/'A2.pt', map_location='cpu')['predictions']
            results[group] = []
            for index, sample in enumerate(members):
                cache = output/'scenes'/f'{group}-{index:02d}.pt'
                if cache.exists():
                    result = torch.load(cache, map_location='cpu')
                else:
                    result = coordinate_probe(model, sample.network_input[None].to(args.device))
                    result['cache_replay_max_abs'] = float((result['learned']-old[index]).abs().max())
                    # Retain even a failed replay before stopping; do not silently replace history.
                    torch.save(result, cache)
                    new_forwards += 1
                if not torch.allclose(result['learned'], old[index], rtol=0, atol=1e-5):
                    raise AssertionError(f'old logits differ: {group}/{index}; see saved scene')
                results[group].append(result)
            print(group, 'completed', len(members), flush=True)
        assert state_digest(model) == before, 'parameters/buffers changed'
        torch.save(results, output/'result.pt')
        write_json(output/'execution.json', {**launch, 'seconds': time.time()-started,
                   'new_full_forwards': new_forwards, 'state_sha256': before,
                   'state_unchanged': True, 'device': str(next(model.parameters()).device)})
    groups = {g: (members, results[g]) for g, members in samples.items()}
    metrics = {g: summarize(*values, threshold) for g, values in groups.items()}
    checks = {g: [{k: v for k, v in row.items() if k not in ('learned', 'fixed')} for row in rows]
              for g, rows in results.items()}
    write_json(output/'result.json', {'threshold': threshold, 'metrics': metrics, 'checks': checks,
               'protocol_sha256': digest(output/'protocol.json'), 'result_sha256': digest(output/'result.pt')})
    rows = []
    for group, by_mode in metrics.items():
        for mode, data in by_mode.items():
            for pair, values in data['pair_summary']['by_pair'].items():
                rows.append({'distribution': group, 'pair_id': pair, 'mode': mode, **values})
    with (output/'core_table.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figures(groups, threshold, output)
    print('completed result.json, core_table.csv and two figures', flush=True)


if __name__ == '__main__':
    main()
