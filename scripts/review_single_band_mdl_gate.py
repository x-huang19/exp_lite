"""Review an existing MDL gate without repeating model inference or fitting."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.metrics.single_band_stages import decode
from src.metrics.weak_line_recovery import recovery_outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--gate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (args.gate / 'terminal.txt').read_text().strip() != '0':
        raise ValueError('the model gate has not completed successfully')
    manifest = json.loads((args.data / 'manifest.json').read_text())
    rows = {row['key']: row for row in manifest}
    result = json.loads((args.gate / 'results.json').read_text())
    report = {'training_only': True, 'diagnostic_threshold': .05,
              'description': 'The threshold exposes low-scoring cached candidates and is not a selected operating point.',
              'samples': []}
    for item in result['samples']:
        key = item['key']
        row = rows[key]
        with np.load(args.data / row['views'][0]['file'], allow_pickle=False) as sample:
            with np.load(args.gate / (key + '.npz'), allow_pickle=False) as cached:
                hz, prob = cached['hz'], cached['prob']
                tracks = decode((hz, prob, True), .05)
            output = {'key': key, 'boxes': len(item['boxes']), 'tracks': len(tracks),
                      'finite_points': int(np.isfinite(tracks).sum()),
                      'maximum_box_score': max((box['score'] for box in item['boxes']), default=None)}
            truth = sample['f_hz']
            if len(truth) == 2:
                distance = np.abs(hz[:, None, :] - truth[None, :, :])
                qualifies = ((distance <= .75) & (distance + 1e-9 < distance[:, ::-1, :])
                             & (prob[:, None, :] > .05))
                support = qualifies.any(axis=0)
                output['support_frames'] = support.sum(axis=1).tolist()
                output['both_supported_frames'] = int(support.all(axis=0).sum())
                p = row['request']['p']
                times = sample['centers_s']
                common = sample['attribution_valid'].all(axis=0)
                output['eligible_both_supported_frames'] = int((support.all(axis=0) & common).sum())
                start = p['onset_s'] - p['fall_s']
                end = p['onset_s'] + p['duration_s'] + p['rise_s']
                before = np.flatnonzero(common & (times < start))[-2:]
                after = np.flatnonzero(common & (times >= end))[:2]
                output['anchors'] = []
                for frame in np.r_[before, after]:
                    covering = [int(sum(box['box'][0] <= frame + .5 < box['box'][2] and
                                        box['box'][1] <= f - 29.5 < box['box'][3]
                                        for box in item['boxes'])) for f in truth[:, frame]]
                    output['anchors'].append({'frame': int(frame), 'box_coverage': covering,
                                              'candidate_support': support[:, frame].tolist()})
                if row['request']['group'] == 'merged':
                    recovery = recovery_outcome(truth, sample['attribution_valid'], times, start, end, tracks)
                    output['recovery_outcome'] = recovery['outcome']
            report['samples'].append(output)
    _, clear, merged = report['samples']
    report['gate_checks'] = {
        'clear_dual_on_common_valid_frame': clear['eligible_both_supported_frames'] > 0,
        'merged_four_weak_anchor_candidates': len(merged['anchors']) == 4 and all(
            anchor['candidate_support'][0] for anchor in merged['anchors']),
    }
    report['formal_training_allowed'] = all(report['gate_checks'].values())
    args.output.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + '\n')


if __name__ == '__main__':
    main()
