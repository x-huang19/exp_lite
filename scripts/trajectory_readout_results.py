#!/usr/bin/env python
"""Pair-level readout comparison from cached predictions only; no network forward."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scripts.trajectory_population_audit import describe_sample
from src.loss.trajectory_correlation_loss import TrajectoryCorrelationLoss, is_target_track, target_track
from src.metrics.paired_scene_evaluator import _runs, _match
from src.experiments.run_artifacts import write_json_atomic


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def ratio(n, d):
    return n / d if d else None


def paired_metrics(value):
    if isinstance(value, dict):
        if 'scenes' in value and 'by_variant' in value:
            return value
        for child in value.values():
            found = paired_metrics(child)
            if found is not None:
                return found
    return None


def weak_outcomes(scores, meta, threshold):
    target = target_track(meta)
    result = []
    for frame in np.flatnonzero(np.asarray(target['weak'], bool)):
        tracks = [t for t in meta['line_tracks'] if t['active'][frame]
                  and not t['unknown'][frame] and not t['boundary'][frame]]
        ti = next((i for i, t in enumerate(tracks) if is_target_track(t, meta)), None)
        if ti is None:
            continue
        candidates = _runs(scores[frame].sigmoid(), threshold)
        origin = float(meta.get('frequency_origin_hz', 0))
        for p in candidates:
            for key in ['center', 'lo', 'hi']:
                p[key] += origin
        assignment = _match([t['f_emit_hz'][frame] for t in tracks], candidates, 2.)
        hit = ti in assignment
        candidate = candidates[assignment[ti]] if hit else None
        neighbors = [i for i, t in enumerate(tracks) if t['role'] == 'background_neighbor']
        result.append({'frame': int(frame), 'hit': hit,
                       'error': abs(candidate['center']-target['f_emit_hz'][frame]) if hit else None,
                       'width': candidate['hi']-candidate['lo']+1 if hit else None,
                       'neighbor_hit': all(i in assignment for i in neighbors) if neighbors else None,
                       'both_hit': hit and all(i in assignment for i in neighbors) if neighbors else None})
    return result


def stratum(delta):
    return '0' if delta <= 1e-9 else '(0,1)' if delta < 1 else '[1,2)' if delta < 2 else '>=2'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--plots-only', action='store_true', help='refine figures from completed results without rescoring')
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = args.cohort / 'evaluation_20261024'
    thresholds = {a: json.loads((out/a/'threshold.json').read_text())['threshold'] for a in ['along', 'fixed']}
    if args.plots_only:
        result = json.loads((out/'core_results.json').read_text())
        plot_pairs(out, {p['pair_id']: p for p in result['pairs']}, thresholds, refined=True)
        return
    metrics = {a: json.loads((out/a/'metrics.json').read_text()) for a in thresholds}
    scenes = {a: {(s['pair_id'], s['variant']): s for s in paired_metrics(v)['scenes']} for a, v in metrics.items()}
    pairs, frames, totals = {}, {}, {a: {'fp': 0, 'negative_pixels': 0, 'h0_fp': 0, 'h0_pixels': 0,
                                       'h0_any': 0, 'h0_scenes': 0} for a in thresholds}
    manifest = [json.loads(line) for line in (args.cohort.parent/'motion/data/test.jsonl').read_text().splitlines()]
    ids = []
    builder = TrajectoryCorrelationLoss([1, 2, 4, 8], range(-3, 4))
    for path in sorted((out/'along/cache/test').glob('*.pt')):
        batches = {a: torch.load(out/a/'cache/test'/path.name, map_location='cpu') for a in thresholds}
        for key in ['network_input', 'ground_truth', 'valid_mask']:
            assert torch.equal(batches['along'][key], batches['fixed'][key]), (path, key)
        for i, meta in enumerate(batches['along']['metadata']):
            assert meta['sample_id'] == batches['fixed']['metadata'][i]['sample_id']
            ids.append(meta['sample_id'])
            pid, variant = meta['pair_id'], meta['variant']
            pair = pairs.setdefault(pid, {'pair_id': pid})
            if variant == 'C':
                sample = {'metadata': meta, 'ground_truth': batches['along']['ground_truth'][i],
                          'valid_mask': batches['along']['valid_mask'][i]}
                desc = describe_sample(sample, builder)
                deltas = [x for row in desc['by_raw_lag'].values() for x in row['raw_abs_hz']]
                counts = [row['counts'] for row in desc['by_raw_lag'].values()]
                pair.update(max_displacement_hz=max(deltas, default=0.),
                            stratum=stratum(max(deltas, default=0.)),
                            event_center_weak=bool(np.asarray(target_track(meta)['weak'])[builder.frame_centers(64)[np.unique(np.flatnonzero(target_track(meta)['weak'])//4)]].any()),
                            coarse_candidate_coverage=ratio(sum(x['source_cell_in_reader'] for x in counts),sum(x['candidate_cells'] for x in counts)),
                            same_neighbor_support_overlap=ratio(sum(x['support_overlap'] for x in counts),sum(x['positive_with_neighbor'] for x in counts)))
            for arm, batch in batches.items():
                score = batch['seg'][i, 0]
                pred = score.sigmoid() > thresholds[arm]
                valid = batch['valid_mask'][i, 0] > .5
                negative = (batch['ground_truth'][i, 0] <= .5) & valid
                t = totals[arm]
                t['fp'] += int((pred & negative).sum()); t['negative_pixels'] += int(negative.sum())
                if variant == 'H0':
                    t['h0_fp'] += int((pred & negative).sum()); t['h0_pixels'] += int(negative.sum())
                    t['h0_any'] += int((pred & valid).any()); t['h0_scenes'] += 1
                if variant in ['B', 'C']:
                    frames[(pid, variant, arm)] = weak_outcomes(score, meta, thresholds[arm])
                    checked = frames[(pid, variant, arm)]
                    reference = scenes[arm][(pid, variant)]
                    assert len(checked) == reference['weak_frames']
                    assert sum(r['hit'] for r in checked) == reference['weak_hits']
    assert ids == [r['sample_id'] for r in manifest]
    assert len(pairs) == 120 and len(ids) == 600
    for pid, pair in pairs.items():
        for arm in thresholds:
            rows = sum([frames[(pid, v, arm)] for v in ['B', 'C']], [])
            common = []
            for v in ['B', 'C']:
                a, f = frames[(pid, v, 'along')], frames[(pid, v, 'fixed')]
                assert [r['frame'] for r in a] == [r['frame'] for r in f]
                common += [r['error'] for r, other in zip(frames[(pid,v,arm)], frames[(pid,v,'fixed' if arm=='along' else 'along')]) if r['hit'] and other['hit']]
            c = scenes[arm][(pid, 'C')]; d = scenes[arm][(pid, 'D')]
            pair[arm] = {'weak_recall': mean([r['hit'] for r in rows]),
                         'B_weak_recall': mean([r['hit'] for r in frames[(pid,'B',arm)]]),
                         'C_weak_recall': mean([r['hit'] for r in frames[(pid,'C',arm)]]),
                         'weak_error_hz': mean([r['error'] for r in rows]),
                         'common_weak_error_hz': mean(common), 'common_weak_frames': len(common),
                         'weak_unmatched': 1-mean([r['hit'] for r in rows]),
                         'weak_width_bins': mean([r['width'] for r in rows]),
                         'C_neighbor_retention': ratio(c['strong_neighbor_hits'],c['strong_neighbor_frames']),
                         'C_weak_neighbor_retention': mean([r['neighbor_hit'] for r in frames[(pid,'C',arm)]]),
                         'C_both_hit': mean([r['both_hit'] for r in frames[(pid,'C',arm)]]),
                         'C_interference_proxy': c['weak_strong_neighbor_mismatch_ratio'],
                         'D_false_fill': d['off_false_fill_ratio'], 'weak_frames': len(rows),
                         'weak_hits': sum(r['hit'] for r in rows), 'D_off_frames': d['off_frames'],
                         'D_false_fill_frames': d['off_false_fill_frames']}
        pair['weak_recall_delta'] = pair['along']['weak_recall']-pair['fixed']['weak_recall']
    rows = []
    for name in ['all', '0', '(0,1)', '[1,2)', '>=2']:
        group = list(pairs.values()) if name == 'all' else [p for p in pairs.values() if p['stratum'] == name]
        for arm in thresholds:
            row = {'stratum': name, 'arm': arm, 'pairs': len(group)}
            for key in next(iter(pairs.values()))[arm]:
                vals = [p[arm][key] for p in group]
                row[key] = mean(vals)
                row[key+'_pairs'] = sum(v is not None for v in vals)
            row['delta_positive_pairs'] = sum(p['weak_recall_delta'] > 1e-9 for p in group)
            row['delta_negative_pairs'] = sum(p['weak_recall_delta'] < -1e-9 for p in group)
            rows.append(row)
    for arm, t in totals.items():
        t['test_background_pixel_far'] = ratio(t['fp'], t['negative_pixels'])
        t['H0_pixel_far'] = ratio(t['h0_fp'],t['h0_pixels'])
        t['H0_scene_far'] = ratio(t['h0_any'],t['h0_scenes'])
    write_json_atomic(str(out/'core_results.json'), {'aggregation': 'equal pair_id weight, B/C combined within pair; conditional errors exclude unmatched; common errors use intersection',
        'thresholds': thresholds, 'totals': totals, 'table': rows, 'pairs': list(pairs.values()),
        'manifest_samples_verified': len(ids), 'new_forwards': 0})
    with (out/'core_table.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    plot_pairs(out, pairs, thresholds)
    for name in ['all','0','(0,1)','[1,2)','>=2']:
        print(json.dumps([r for r in rows if r['stratum']==name]), flush=True)
    print(json.dumps(totals), flush=True)


def plot_pairs(out, pairs, thresholds, refined=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    moving = [p for p in pairs.values() if p['max_displacement_hz'] > 1e-9]
    selected = [min(moving, key=lambda p:p['weak_recall_delta']),
                max(moving, key=lambda p:p['weak_recall_delta']),
                next(p for p in moving if p['max_displacement_hz'] >= 1) if refined else moving[0]]
    selected = list({p['pair_id']:p for p in selected}.values())
    chosen = {p['pair_id'] for p in selected}
    samples = {}
    for arm in thresholds:
        for path in sorted((out/arm/'cache/test').glob('*.pt')):
            batch = torch.load(path, map_location='cpu')
            for i, meta in enumerate(batch['metadata']):
                if meta['pair_id'] in chosen and meta['variant'] in ['B','C','D']:
                    samples[(arm,meta['pair_id'],meta['variant'])] = (batch['network_input'][i,0].numpy(), batch['seg'][i,0].sigmoid().numpy(), meta)
    destination = out/('figures_final' if refined else 'figures'); destination.mkdir(exist_ok=True)
    for index, pair in enumerate(selected):
        fig, axes = plt.subplots(3,3,figsize=(12,8))
        for row, variant in enumerate(['B','C','D']):
            x, _, meta = samples[('along',pair['pair_id'],variant)]
            tr = target_track(meta); event = np.asarray(tr['true_off' if variant=='D' else 'weak'],bool)
            frames = np.flatnonzero(event); lo=max(0,int(frames[0])-8); hi=min(256,int(frames[-1])+9)
            freq = np.asarray(tr['f_emit_hz']); origin=float(meta.get('frequency_origin_hz',0))
            left=max(0,int(freq[lo:hi].min()-origin)-12); right=min(256,int(freq[lo:hi].max()-origin)+13)
            for col, arm in enumerate(['input','along','fixed']):
                ax=axes[row,col]
                image=x if arm=='input' else samples[(arm,pair['pair_id'],variant)][1]
                ax.imshow(image[lo:hi,left:right], origin='lower', aspect='auto', extent=[left+origin-.5,right+origin-.5,lo-.5,hi-.5], cmap='viridis', **({} if arm=='input' else {'vmin':0,'vmax':1}))
                if arm!='input':
                    binary=image[lo:hi,left:right]>thresholds[arm]
                    if binary.any() and not binary.all():
                        ax.contour(np.arange(left,right)+origin,np.arange(lo,hi),binary,levels=[.5],colors='red',linewidths=.7)
                for track in meta['line_tracks']:
                    f=np.asarray(track['f_emit_hz'])[lo:hi]; t=np.arange(lo,hi)
                    active=np.asarray(track['active'])[lo:hi]
                    color = 'cyan' if is_target_track(track,meta) else 'orange' if track.get('role')=='background_neighbor' else 'gray'
                    ax.plot(np.where(active,f,np.nan),t,color=color,lw=.8)
                    if is_target_track(track,meta):
                        ax.plot(np.where(~active,f,np.nan),t,color='magenta',ls='--',lw=1)
                ax.axhspan(frames[0]-.5,frames[-1]+.5,color='white',alpha=.1)
                ax.set(xlim=(left+origin-.5,right+origin-.5),ylim=(lo-.5,hi-.5),title=f'{variant} / {arm}',xlabel='Hz',ylabel='original frame')
        fig.suptitle(f"{pair['pair_id']} | max lag displacement={pair['max_displacement_hz']:.3f} Hz | weak recall delta={pair['weak_recall_delta']:+.3f}\ncyan=target; orange=strong neighbor; gray=other GT; magenta dashed=true off; red=threshold")
        fig.tight_layout(); fig.savefig(destination/f'pair_{index+1}.png',dpi=150); plt.close(fig)
    write_json_atomic(str(destination/'selection.json'),{'rule':'illustrative only: moving pair with minimum delta, maximum delta, then first >=1Hz pair (original figures: first moving pair); no metric exclusion', 'pairs':selected})


if __name__ == '__main__':
    main()
