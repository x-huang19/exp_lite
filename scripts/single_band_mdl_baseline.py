"""MDL single-spectrogram adaptation and training-side acceptance gate."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import find_peaks
import torch
import yaml

QUERY_ROOT = Path('/huangxian/cds/3d_query')
sys.path.insert(0, str(QUERY_ROOT / 'src'))
from query3d.baselines.multiple_deeplofargram.model import MultipleDeepLofargram
from query3d.baselines.multiple_deeplofargram.data import xyxy_boxes
from src.metrics.single_band_stages import decode
from src.metrics.weak_line_recovery import recovery_outcome

CONFIG = QUERY_ROOT / 'config/baselines/multiple_deeplofargram/reproduction.yaml'
GRID_START = 30.0


def build(legacy_grid=False):
    config = yaml.safe_load(CONFIG.read_text())
    if not legacy_grid:
        # The source adapter stretched 23 frames to 256 columns. Here each
        # column is one measured frame, and many valid runs are under 8 frames.
        config['model']['anchor_widths'] = [2, 4, 8, 16, 32, 64, 128, 256]
    return MultipleDeepLofargram(config['model'], 256).cuda()


def image(sample):
    amplitude = np.asarray(sample['mixture'][0], dtype=np.float32)
    if amplitude.shape != (256, 256) or not np.isfinite(amplitude).all() or (amplitude < 0).any():
        raise ValueError('expected finite nonnegative amplitude with [time, frequency] shape')
    power = amplitude.T.astype(np.float64) ** 2
    db = 10 * np.log10(np.maximum(power, 1e-30))
    lo, hi = np.percentile(db, [5, 99.5])
    return np.rint(np.clip((db - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def targets(sample, device, legacy_grid=False):
    frequencies = np.asarray(sample['f_hz']) - GRID_START
    valid = np.asarray(sample['position_valid']) & np.asarray(sample['activity'])
    activity = np.asarray(sample['activity'])
    known = [(f, v) for f, v in zip(frequencies, valid)]
    uncertain = [(f, a & ~v) for f, a, v in zip(frequencies, activity, valid)]
    minimum = 3 if legacy_grid else 1
    positive = xyxy_boxes(known, 256, 256, 256, minimum=minimum)
    ignored = xyxy_boxes(uncertain, 256, 256, 256, minimum=minimum)
    if bool(sample['native_background_unknown']):
        ignored = np.concatenate((ignored, np.array([[0, 0, 256, 256]], dtype=np.float32)))
    return {'boxes': torch.as_tensor(positive, device=device),
            'ignore_boxes': torch.as_tensor(ignored, device=device)}


def response_candidates(rows):
    """Map per-box frequency-by-time response cells into the original grid."""
    scores = np.zeros((256, 256), dtype=np.float32)
    boxes = []
    for item in rows:
        x0, y0, x1, y1 = item['bounds']
        probability = np.asarray(item['probability'])
        if probability.shape != (y1 - y0, x1 - x0):
            raise ValueError('recovery response does not match box bounds')
        # Each ROI is scored separately. A response is supported only where
        # the method's fixed per-frequency softmax passes 0.5.
        patch = np.where(probability >= .5, float(item['score']), 0.)
        scores[y0:y1, x0:x1] = np.maximum(scores[y0:y1, x0:x1], patch)
        boxes.append({'box': item['box'], 'score': float(item['score']),
                      'bounds': list(item['bounds'])})
    hz = np.full((256, 256), np.nan, np.float32)
    prob = np.zeros_like(hz)
    for t in range(256):
        col = scores[:, t]
        peaks, props = find_peaks(np.r_[-1., col, -1.], plateau_size=1)
        for peak, left, right in zip(peaks - 1, props['left_edges'] - 1, props['right_edges'] - 1):
            if 0 <= peak < 256 and col[peak] > 0:
                hz[peak, t] = GRID_START + (left + right) / 2
                prob[peak, t] = col[peak]
    return (hz, prob, True), boxes


def detect(model, sample, confidence=.001):
    model.eval()
    with torch.enable_grad():
        x = torch.as_tensor(image(sample), device='cuda', dtype=torch.float32)[None, None] / 255
        x.requires_grad_()
        outputs, _ = model(x, confidence=confidence, nms_iou=.8, maximum_detections=100)
        maps, _ = model.recover(x, outputs, create_graph=False)
        rows = []
        for item in maps:
            rows.append({'box': item['box'].detach().cpu().tolist(),
                         'score': float(next(o['scores'][i] for o in outputs for i, b in enumerate(o['boxes'])
                                             if b.data_ptr() == item['box'].data_ptr()).detach()),
                         'bounds': item['bounds'], 'probability': item['probability'].detach().cpu().numpy()})
    return response_candidates(rows)


def predict(model, samples):
    return [detect(model, sample)[0] for sample in samples]


def load(path):
    with np.load(path, allow_pickle=False) as sample:
        return {k: sample[k] for k in sample.files}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--legacy-grid', action='store_true', help='Reproduce the original stretched-grid adapter.')
    args = parser.parse_args()
    if not 0 <= args.steps <= 100:
        parser.error('training-side fit is limited to 100 updates')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rows = json.loads((args.data / 'manifest.json').read_text())
    by_key = {r['key']: r for r in rows}
    keys = ['26120000_44', '26120169_02', '26120000_40']
    chosen = [by_key[k] for k in keys]
    samples = []
    for row in chosen:
        view = row['views'][0]
        path = args.data / view['file']
        if sha(path) != view['sha256']:
            raise ValueError('training view checksum mismatch')
        samples.append(load(path))
    images = [image(sample) for sample in samples]
    labels = [targets(sample, 'cuda', args.legacy_grid) for sample in samples]
    model = build(args.legacy_grid)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    curve = []
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        x = torch.as_tensor(np.stack(images), device='cuda', dtype=torch.float32)[:, None] / 255
        x.requires_grad_()
        outputs, losses = model(x, labels)
        maps, recovery = model.recover(x, outputs, create_graph=True)
        total = sum(losses.values()) + .2 * recovery
        if not torch.isfinite(total):
            raise ValueError('non-finite training-side gate loss')
        total.backward()
        optimizer.step()
        curve.append({'step': step, 'total': float(total.detach()), 'recovery': float(recovery.detach()),
                      'positive_rois': len(maps), 'seconds': time.monotonic() - started})
        if step == 1 or step % 10 == 0:
            print(json.dumps(curve[-1]), flush=True)
    torch.save({'model': model.state_dict(), 'steps': args.steps}, args.out / 'gate.pt')
    print('fitting complete, begin actual detector response', flush=True)
    results = []
    for row, sample in zip(chosen, samples):
        cand, boxes = detect(model, sample)
        tracks = decode(cand, .5)
        repeated = decode(cand, .5)
        assert np.array_equal(tracks, repeated, equal_nan=True)
        record = {'key': row['key'], 'boxes': boxes, 'tracks': len(tracks),
                  'finite': int(np.isfinite(tracks).sum())}
        p = row['request']['p']
        if row['request']['group'] == 'merged':
            rec = recovery_outcome(sample['f_hz'], sample['attribution_valid'], sample['centers_s'],
                                   p['onset_s'] - p['fall_s'], p['onset_s'] + p['duration_s'] + p['rise_s'], tracks)
            record['recovery'] = rec
        np.savez_compressed(args.out / (row['key'] + '.npz'), hz=cand[0], prob=cand[1], tracks=tracks)
        results.append(record)
    (args.out / 'results.json').write_text(json.dumps({
        'samples': results, 'losses': curve, 'anchor_widths': model.cfg['anchor_widths'],
        'minimum_label_frames': 3 if args.legacy_grid else 1,
    }, default=str) + '\n')
    print(json.dumps(results, default=str), flush=True)


if __name__ == '__main__':
    main()
