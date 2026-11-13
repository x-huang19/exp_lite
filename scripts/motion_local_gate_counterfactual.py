#!/usr/bin/env python
"""One frozen L3-residual activity-gate counterfactual on preselected validation pairs."""
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from scripts.motion_evidence_data import digest
from scripts.motion_pressure_replay import BASE, PAIR
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_coordinate_probe import state_digest
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajectory_readout_results import weak_outcomes
from src.experiments.run_artifacts import write_json_atomic
from src.loss.trajectory_correlation_loss import target_track
from src.metrics.line_temporal_diagnostics import temporal_scene


def mean(values):
    return float(np.mean(values)) if values else None


@torch.no_grad()
def main(selection_dir, out):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '3'
    assert (selection_dir/'complete.json').is_file() and not out.exists()
    selection = json.loads((selection_dir/'selection.json').read_text())
    prior = json.loads((selection_dir/'evidence.json').read_text())
    ids = [row['pair_id'] for row in prior['rows']]
    assert len(ids) == len(set(ids)) == 32
    out.mkdir()
    thresholds = selection['thresholds']
    identities = {}
    pressure_identity = json.loads((BASE/'pressure_replay_20261113/launch.json').read_text())
    for arm in ('control', 'supervised'):
        run = PAIR/arm
        ckpt = run/'lightning_logs/version_0/checkpoints/last.ckpt'
        cfg = run/'resolved_config.yaml'
        assert json.loads((run/'evaluation/threshold.json').read_text())['threshold'] == thresholds[arm]
        identities[arm] = {'checkpoint_sha256': digest(ckpt), 'config_sha256': digest(cfg),
                           'threshold': thresholds[arm]}
        assert identities[arm] == pressure_identity['models'][arm]
    write_json_atomic(str(out/'launch.json'), {'pid': os.getpid(), 'pgid': os.getpgrp(),
        'start_unix': time.time(), 'selection_sha256': digest(selection_dir/'selection.json'),
        'pair_ids': ids, 'models': identities, 'cache_split': 'validation',
        'intervention': 'g=avg_pool_4x2(sigmoid(L1 local logits)); decoder L3=drift+g*(original_L3-drift)',
        'selection_rule': 'same first 32 validation pairs, no prediction-based selection',
        'decision_rule': 'examine B-D gate separation and pair-equal off, weak, clear, neighbor and H0 changes; do not train if suppression is indiscriminate or harms weak/clear without compensating evidence',
        'DO_NOT_RELAUNCH': True})
    install_vectorized_ota()
    torch.set_num_threads(2)
    results = {pid: {'pair_id': pid, 'arms': {}} for pid in ids}
    checks = {}
    start = time.monotonic()
    for arm in ('control', 'supervised'):
        run = PAIR/arm
        model = load_model(OmegaConf.load(run/'resolved_config.yaml'),
                           str(run/'lightning_logs/version_0/checkpoints/last.ckpt'), 'cuda:0').eval()
        before = state_digest(model)
        seen = 0
        for bi in range(40):
            name = f'{bi:04d}.pt'
            batch = torch.load(run/'evaluation/cache/validation'/name, map_location='cpu')
            captured = {}
            mix = model.trajectory_mixer
            hooks = [mix.drift.register_forward_hook(lambda m, a, o: captured.update(drift=o)),
                     mix.register_forward_hook(lambda m, a, o: captured.update(mixer=o)),
                     model.decoder.register_forward_pre_hook(lambda m, a: captured.update(decoder=a))]
            try:
                output = model(batch['network_input'].to('cuda:0'))
            finally:
                for hook in hooks:
                    hook.remove()
            original = output['seg']
            err = float((original.cpu()-batch['seg']).abs().max())
            assert err == 0., (arm, name, err)
            bottleneck, skips = captured['decoder']
            assert torch.equal(skips[1], captured['mixer']['output'])
            assert torch.equal(model.seg_head(model.decoder(bottleneck, skips)), original)
            local = output['local']
            assert local.shape[1:] == (1, 256, 256) and captured['drift'].shape[-2:] == (64, 128)
            gate = F.avg_pool2d(local.float().sigmoid(), (4, 2), stride=(4, 2))
            assert torch.isfinite(gate).all() and bool(((gate >= 0) & (gate <= 1)).all())
            modified = list(skips)
            modified[1] = captured['drift'] + gate*(skips[1]-captured['drift'])
            gated = model.seg_head(model.decoder(bottleneck, modified))
            assert torch.isfinite(gated).all()
            a, b, g = original[:, 0].float().cpu(), gated[:, 0].float().cpu(), gate[:, 0].cpu()
            for j, meta in enumerate(batch['metadata']):
                pair = bi*4+j
                i, slot = divmod(pair, 5)
                variant = ('A', 'B', 'C', 'D', 'H0')[slot]
                assert meta['pair_id'] == ids[i] and meta['variant'] == variant
                normal = temporal_scene(a[j], meta, thresholds[arm]) if variant in ('A', 'D') else None
                altered = temporal_scene(b[j], meta, thresholds[arm]) if variant in ('A', 'D') else None
                ev = {'max_abs_logit_change': float((b[j]-a[j]).abs().max()),
                      'mean_abs_logit_change': float((b[j]-a[j]).abs().mean())}
                if variant == 'A':
                    ev['original'] = next(x['coverage'] for x in normal['lines'] if x['target'])
                    ev['gated'] = next(x['coverage'] for x in altered['lines'] if x['target'])
                elif variant in ('B', 'C'):
                    orig = weak_outcomes(a[j], meta, thresholds[arm])
                    alt = weak_outcomes(b[j], meta, thresholds[arm])
                    assert [x['frame'] for x in orig] == [x['frame'] for x in alt] and orig
                    ev['original'] = mean([x['hit'] for x in orig])
                    ev['gated'] = mean([x['hit'] for x in alt])
                    if variant == 'C':
                        for name in ('neighbor_hit', 'both_hit'):
                            ev['original_'+name] = mean([x[name] for x in orig if x[name] is not None])
                            ev['gated_'+name] = mean([x[name] for x in alt if x[name] is not None])
                elif variant == 'D':
                    assert normal['off_frames'] == altered['off_frames'] and normal['off_frames']
                    ev['original'] = normal['off_hits']/normal['off_frames']
                    ev['gated'] = altered['off_hits']/altered['off_frames']
                else:
                    valid = batch['valid_mask'][j, 0] > .5
                    ev['original'] = bool(((a[j].sigmoid() > thresholds[arm]) & valid).any())
                    ev['gated'] = bool(((b[j].sigmoid() > thresholds[arm]) & valid).any())
                if variant in ('B', 'D'):
                    target = target_track(meta)
                    condition = np.array(target['weak' if variant == 'B' else 'true_off'], dtype=bool, copy=True)
                    condition &= ~np.asarray(target['unknown'], bool) & ~np.asarray(target['boundary'], bool)
                    values = []
                    for t in np.flatnonzero(condition):
                        f = int(np.floor(float(target['f_emit_hz'][t])/2+.5))
                        if 0 <= f < 128:
                            values.append(float(g[j, int(t)//4, f]))
                    assert values
                    ev['event_gate'] = mean(values)
                results[ids[i]]['arms'].setdefault(arm, {})[variant] = ev
                seen += 1
            print('completed', arm, name, flush=True)
        assert seen == 160 and state_digest(model) == before and not any(p.grad is not None for p in model.parameters())
        checks[arm] = {'samples': seen, 'cached_full_logits_exact': True, 'decoder_identity_exact': True,
                       'parameters_unchanged': True}
        del model
    rng = np.random.default_rng(20261113)
    summaries = {}
    for arm in ('control', 'supervised'):
        summaries[arm] = {}
        for metric, variant, orig, gated in [
            ('clear_coverage', 'A', 'original', 'gated'), ('weak_B', 'B', 'original', 'gated'),
            ('weak_C', 'C', 'original', 'gated'), ('neighbor_C', 'C', 'original_neighbor_hit', 'gated_neighbor_hit'),
            ('both_C', 'C', 'original_both_hit', 'gated_both_hit'), ('off_D', 'D', 'original', 'gated'),
            ('h0_alarm', 'H0', 'original', 'gated')]:
            values = np.array([(results[p]['arms'][arm][variant][orig], results[p]['arms'][arm][variant][gated])
                               for p in ids], dtype=float)
            assert np.isfinite(values).all(), (arm, metric)
            diff = values[:,1]-values[:,0]
            boot = diff[rng.integers(0,len(ids),(10000,len(ids)))].mean(1)
            summaries[arm][metric] = {'original': float(values[:,0].mean()), 'gated': float(values[:,1].mean()),
                'delta': float(diff.mean()), 'delta_ci95': np.quantile(boot,[.025,.975]).tolist(),
                'pairs_changed': int((diff != 0).sum()), 'pairs': len(ids)}
        bg = np.array([results[p]['arms'][arm]['B']['event_gate'] for p in ids])
        dg = np.array([results[p]['arms'][arm]['D']['event_gate'] for p in ids])
        diff = bg-dg
        boot = diff[rng.integers(0,len(ids),(10000,len(ids)))].mean(1)
        summaries[arm]['event_gate'] = {'B': float(bg.mean()), 'D': float(dg.mean()),
            'B_minus_D': float(diff.mean()), 'delta_ci95': np.quantile(boot,[.025,.975]).tolist(),
            'B_greater_pairs': int((diff > 0).sum()), 'B_lower_pairs': int((diff < 0).sum())}
    write_json_atomic(str(out/'evidence.json'), {'results': list(results.values()), 'summary': summaries,
        'checks': checks, 'seconds': time.monotonic()-start,
        'limits': 'validation development set; local L1 includes temporal convolutions and global GroupNorm and is not instantaneous; this inference-only fixed gate is not a trained model; lower off alone is not success'})
    write_json_atomic(str(out/'complete.json'), {'state': 'complete', 'pairs': len(ids), 'models': identities})
    print(json.dumps({'summary': summaries, 'checks': checks, 'seconds': time.monotonic()-start},indent=2), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
