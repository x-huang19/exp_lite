#!/usr/bin/env python
"""One pass over existing matched-fixed validation caches; never run a model."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from src.loss.trajectory_correlation_loss import is_target_track
from src.metrics.paired_scene_evaluator import _match, _runs


def peaks(values):
    """Leftmost point of each strictly locally maximal constant plateau."""
    result = []
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[stop] == values[start]:
            stop += 1
        if (start == 0 or values[start] > values[start-1]) and (stop == len(values) or values[start] > values[stop]):
            result.append(start)
        start = stop
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', required=True, type=Path)
    parser.add_argument('--plot-only', action='store_true', help='Render completed diagnostic without rescoring.')
    parser.add_argument('--correct-local-topology', action='store_true', help='One explicit correction of global-matching/shape conflation; retain attempt01.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    base = args.cohort / 'evaluation_20261024/fixed'
    out = args.cohort / 'line_balance_20261026'
    out.mkdir(exist_ok=True)
    if args.plot_only:
        plot(out, json.loads((out / 'result.json').read_text()))
        return
    if (out / 'result.json').exists() and not args.correct_local_topology:
        raise FileExistsError('Reuse completed diagnostic.')
    if args.correct_local_topology:
        assert (out / 'attempt01_global_matching/result.json').is_file()
        assert 'observations' not in json.loads((out / 'result.json').read_text()), 'correction already completed'
    threshold = json.loads((base / 'threshold.json').read_text())['threshold']
    protocol = {'split': 'validation only, matched-fixed, all cached C weak frames',
                'threshold': threshold, 'output_matching_tolerance_hz': 2.,
                'input_observation_tolerance_hz': 1., 'local_output_topology_tolerance_hz': 1.,
                'clean_components': 'not present in cache; no regeneration',
                'examples': 'first cache-order frame in each category, max one per category',
                'categories': ['input_two_output_shape_missing', 'input_two_output_subthreshold',
                               'postprocess_peak_loss', 'input_not_two_observed'],
                'input_peaks_limit': 'no height/prominence criterion; observed maxima can be noise',
                'new_model_forwards': 0}
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    rows, examples, observations, seen_pairs = [], {}, [], set()
    for file in sorted((base / 'cache/validation').glob('*.pt')):
        batch = torch.load(file, map_location='cpu')
        assert not any('clean' in key.lower() for key in batch)
        for index, meta in enumerate(batch['metadata']):
            if meta['variant'] != 'C':
                continue
            seen_pairs.add(meta['pair_id'])
            tracks = meta['line_tracks']
            target = next(i for i, tr in enumerate(tracks) if is_target_track(tr, meta))
            neighbor = next(i for i, tr in enumerate(tracks) if tr.get('role') == 'background_neighbor')
            origin = float(meta.get('frequency_origin_hz', 0.))
            assert origin == 0., 'this bounded audit uses the frozen simulation grid'
            assert float(meta.get('frequency_resolution_hz', 1.)) == 1.
            logits = batch['seg'][index, 0]
            assert logits.shape == batch['network_input'][index, 0].shape == (256, 256)
            probabilities = logits.sigmoid()
            for t in np.flatnonzero(tracks[target]['weak']):
                valid_tracks = [i for i, tr in enumerate(tracks) if tr['active'][t] and not tr['unknown'][t] and not tr['boundary'][t]]
                if target not in valid_tracks or neighbor not in valid_tracks:
                    continue
                truth = [float(tracks[i]['f_emit_hz'][t]) for i in valid_tracks]
                ti, ni = valid_tracks.index(target), valid_tracks.index(neighbor)
                raw = batch['network_input'][index, 0, t].numpy()
                prob = probabilities[t].numpy()
                def assigned(indices, tolerance, truth_positions=truth):
                    return _match(truth_positions, [{'center': float(i)+origin} for i in indices], tolerance)
                local_truth = [truth[ti], truth[ni]]
                observed = assigned(peaks(raw), 1., local_truth)
                shape = assigned(peaks(prob), 1., local_truth)
                above_indices = [i for i in peaks(prob) if prob[i] > threshold]
                above = assigned(above_indices, 1., local_truth)
                global_above = assigned(above_indices, 2.)
                detections = _runs(probabilities[t], threshold)
                physical = [dict(d, center=d['center']+origin) for d in detections]
                final = _match(truth, physical, 2.)
                local_final = _match(local_truth, physical, 1.)
                both = lambda mapping: 0 in mapping and 1 in mapping
                input_two, shape_two, above_two = map(both, [observed, shape, above])
                final_two = ti in final and ni in final
                same_component = False
                if above_two:
                    components = [next(j for j, d in enumerate(detections) if d['lo'] <= above_indices[above[i]] <= d['hi']) for i in [0, 1]]
                    same_component = components[0] == components[1]
                row = {'pair_id': meta['pair_id'], 'frame': int(t), 'input_two_observed': input_two,
                       'output_two_shape': shape_two, 'output_two_above_threshold': above_two,
                       'final_two': final_two, 'final_weak': ti in final, 'final_neighbor': ni in final,
                       'final_local_two': both(local_final),
                       'global_two_above_threshold': ti in global_above and ni in global_above,
                       'postprocess_loss': above_two and not both(local_final),
                       'same_component_above_peaks': same_component,
                       'separation_hz': abs(truth[ti]-truth[ni])}
                row['category'] = ('postprocess_peak_loss' if row['postprocess_loss'] else
                    'input_two_output_shape_missing' if input_two and not shape_two else
                    'input_two_output_subthreshold' if input_two and shape_two and not above_two else
                    'input_not_two_observed' if not input_two else
                    'local_two_but_global_assignment_missing' if not final_two else 'two_retained')
                rows.append(row)
                observations.append(dict(row, raw=raw.tolist(), probability=prob.tolist(), truth=truth,
                    target_hz=truth[ti], neighbor_hz=truth[ni], detections=detections))
                category = row['category']
                if category in protocol['categories'] and category not in examples:
                    examples[category] = dict(row, raw=raw.tolist(), probability=prob.tolist(),
                        truth=truth, target_hz=truth[ti], neighbor_hz=truth[ni], threshold=threshold,
                        output_peaks=peaks(prob), detections=detections, cache=file.name, index=index)
    counts = Counter(r['category'] for r in rows)
    by_pair = defaultdict(list)
    for row in rows:
        by_pair[row['pair_id']].append(row)
    fields = ['input_two_observed', 'output_two_shape', 'output_two_above_threshold',
              'final_two', 'final_local_two', 'global_two_above_threshold',
              'final_weak', 'final_neighbor', 'postprocess_loss']
    summary = {field: {'frame_count': sum(r[field] for r in rows),
                      'pair_mean': float(np.mean([np.mean([r[field] for r in group]) for group in by_pair.values()]))}
               for field in fields}
    result = {'protocol': protocol, 'C_pairs_seen': len(seen_pairs), 'eligible_pairs': len(by_pair),
              'eligible_weak_frames': len(rows), 'category_counts': dict(counts), 'summary': summary,
              'frames': rows, 'examples': examples, 'observations': observations,
              'interpretation': 'input observation only; no clean components, no physical inseparability claim; no NMS in actual evaluator'}
    (out / 'result.json').write_text(json.dumps(result, indent=2)+'\n')
    plot(out, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ['frames', 'examples', 'observations']}), flush=True)


def plot(out, result):
    examples = result['examples']
    threshold = result['protocol']['threshold']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for category, example in examples.items():
        lo = max(0, int(min(example['target_hz'], example['neighbor_hz']))-7)
        hi = min(256, int(max(example['target_hz'], example['neighbor_hz']))+8)
        fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
        axes[0].plot(np.arange(lo, hi), example['raw'][lo:hi]);axes[0].set_ylabel('input magnitude (no clean)')
        axes[1].plot(np.arange(lo, hi), example['probability'][lo:hi], marker='.')
        for det in example['detections']:
            if lo <= det['center'] < hi:
                center = int(det['center'])
                axes[1].scatter([center], [example['probability'][center]], color='black', marker='x', s=55)
                axes[1].axvspan(det['lo']-.5, det['hi']+.5, color='gray', alpha=.15)
        axes[1].axhline(threshold, color='red', ls='--');axes[1].set(xlabel='Hz; black x = final detection', ylabel='pre-extraction probability')
        for axis in axes:
            axis.axvline(example['target_hz'], color='cyan', label='weak target')
            axis.axvline(example['neighbor_hz'], color='orange', label='strong neighbor')
        axes[0].legend();fig.suptitle(f"{category}: {example['pair_id']}, raw frame {example['frame']}")
        fig.tight_layout();fig.savefig(out / (category+'.png'), dpi=130);plt.close(fig)


if __name__ == '__main__':
    main()
