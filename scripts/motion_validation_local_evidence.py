#!/usr/bin/env python
"""Paired weak/off input and saved-logit audit; preprocessing only, no model forward."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from scripts.motion_evidence_data import digest
from scripts.motion_offline_off_audit import PAIR, candidate
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajectory_readout_results import weak_outcomes
from src.experiments.run_artifacts import write_json_atomic
from src.loss.trajectory_correlation_loss import target_track
from src.module.PGLGNet import PhysicsInputAdapter


@torch.no_grad()
def main(out):
    assert not out.exists()
    out.mkdir()
    refs = [(f'{(5*i+j)//4:04d}.pt', (5*i+j)%4, i, v)
            for i in range(32) for j, v in ((1, 'B'), (3, 'D'))]
    thresholds = {a: json.loads((PAIR/a/'evaluation/threshold.json').read_text())['threshold']
                  for a in ('control', 'supervised')}
    write_json_atomic(str(out/'selection.json'), {
        'rule': 'first 32 validation pairs in frozen cache order; B and D only; selected before logits',
        'refs': refs, 'thresholds': thresholds, 'new_model_forward': False,
        'statistics': 'per-event fixed target-bin and +/-1-Hz peak, then pair means; no threshold fitting',
        'DO_NOT_RELAUNCH': True})
    torch.set_num_threads(1)
    install_vectorized_ota()
    adapter = PhysicsInputAdapter(True, 'raw_plus_equalized', True, True).eval()
    names = sorted({x[0] for x in refs})
    stored = {}
    start = time.monotonic()
    for name in names:
        batch = {a: torch.load(PAIR/a/'evaluation/cache/validation'/name, map_location='cpu')
                 for a in thresholds}
        for key in ('network_input', 'ground_truth', 'valid_mask'):
            assert torch.equal(batch['control'][key], batch['supervised'][key]), (name, key)
        inputs = batch['control']['network_input'].float()
        adapted = adapter(inputs)
        assert torch.isfinite(adapted).all() and float(adapted[:, 0].min()) >= 0 and float(adapted[:, 0].max()) <= 1
        for fname, j, i, variant in refs:
            if fname != name:
                continue
            meta = batch['control']['metadata'][j]
            assert meta['variant'] == variant and meta['sample_id'] == batch['supervised']['metadata'][j]['sample_id']
            stored[i, variant] = {
                'meta': meta, 'input': inputs[j, 0], 'channels': adapted[j],
                'valid': batch['control']['valid_mask'][j, 0],
                'label': batch['control']['ground_truth'][j, 0],
                'logits': {a: batch[a]['seg'][j, 0] for a in thresholds}}
    assert len(stored) == 64
    rows = []
    for i in range(32):
        b, d = stored[i, 'B'], stored[i, 'D']
        mb, md = b['meta'], d['meta']
        tb, td = target_track(mb), target_track(md)
        assert mb['pair_id'] == md['pair_id'] and mb['noise_seed'] == md['noise_seed']
        assert mb['fade_start_frame'] == md['fade_start_frame'] and np.array_equal(tb['f_emit_hz'], td['f_emit_hz'])
        assert np.array_equal(np.asarray(tb['weak'], bool), np.asarray(td['true_off'], bool))
        valid = (np.asarray(tb['weak'], bool) & np.asarray(td['true_off'], bool)
                 & ~np.asarray(tb['unknown'], bool) & ~np.asarray(td['unknown'], bool)
                 & ~np.asarray(tb['boundary'], bool) & ~np.asarray(td['boundary'], bool))
        frames = np.flatnonzero(valid)
        assert len(frames)
        matches = {a: {x['frame']: x for x in weak_outcomes(b['logits'][a], mb, thresholds[a])} for a in thresholds}
        observations = []
        for t in frames:
            t = int(t)
            f = int(np.floor(float(td['f_emit_hz'][t])-float(md.get('frequency_origin_hz', 0))))
            assert 1 <= f < 255
            if not (b['valid'][t, f] > .5 and d['valid'][t, f] > .5):
                continue
            item = {'frame': t, 'bin': f, 'off_label_positive': bool(d['label'][t, f] > .5),
                    'weak_label_positive': bool(b['label'][t, f] > .5), 'channels': {}, 'arms': {}}
            for name, xb, xd in [('linear', b['input'], d['input']),
                                 ('raw_minmax', b['channels'][0], d['channels'][0]),
                                 ('equalized', b['channels'][1], d['channels'][1])]:
                item['channels'][name] = {
                    'B_bin': float(xb[t, f]), 'D_bin': float(xd[t, f]),
                    'B_peak': float(xb[t, f-1:f+2].max()), 'D_peak': float(xd[t, f-1:f+2].max())}
            for arm in thresholds:
                item['arms'][arm] = {'B_hit': bool(matches[arm][t]['hit']),
                    'D_hit': candidate(d['logits'][arm][t], md, t, thresholds[arm])['off_hit'],
                    'B_prob_peak': float(b['logits'][arm][t, f-2:f+3].sigmoid().max()),
                    'D_prob_peak': float(d['logits'][arm][t, f-2:f+3].sigmoid().max())}
            observations.append(item)
        assert observations
        rows.append({'pair_id': mb['pair_id'], 'fade_frames': int(md['fade_frames']),
                     'fade_start': int(md['fade_start_frame']), 'observations': observations})
    rng = np.random.default_rng(20261113)
    summary = {}
    for channel in ('linear', 'raw_minmax', 'equalized'):
        for measure in ('bin', 'peak'):
            b = np.array([np.mean([x['channels'][channel]['B_'+measure] for x in r['observations']]) for r in rows])
            d = np.array([np.mean([x['channels'][channel]['D_'+measure] for x in r['observations']]) for r in rows])
            delta = b-d
            boot = delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(1)
            summary[channel+'_'+measure] = {'B': float(b.mean()), 'D': float(d.mean()),
                'difference': float(delta.mean()), 'difference_ci95': np.quantile(boot, [.025,.975]).tolist(),
                'B_greater_pairs': int((delta > 0).sum()), 'B_lower_pairs': int((delta < 0).sum())}
    for arm in thresholds:
        summary[arm] = {key: float(np.mean([np.mean([x['arms'][arm][key] for x in r['observations']]) for r in rows]))
                        for key in ('B_hit', 'D_hit', 'B_prob_peak', 'D_prob_peak')}
    output = {'pairs': len(rows), 'frames': sum(len(r['observations']) for r in rows), 'summary': summary,
              'off_positive_labels': sum(x['off_label_positive'] for r in rows for x in r['observations']),
              'weak_positive_labels': sum(x['weak_label_positive'] for r in rows for x in r['observations']),
              'rows': rows, 'seconds': time.monotonic()-start,
              'limits': 'validation development subset; target coordinates from GT only for offline summaries; local peak contains background and other lines; not a source-power estimate or proof of separability of the whole input'}
    write_json_atomic(str(out/'evidence.json'), output)
    write_json_atomic(str(out/'complete.json'), {'state': 'complete', 'pairs': len(rows),
        'selection_sha256': digest(out/'selection.json'), 'new_model_forward': False})
    print(json.dumps({k:v for k,v in output.items() if k != 'rows'}, indent=2), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
