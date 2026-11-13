#!/usr/bin/env python3
"""Audit frozen target tracks without predictions; rules fixed before execution.

At nominal L3 anchors q=4t, select active weak target queries. For q+lag,
require the complete four-frame source block to be active, non-weak and known.
No pixel-validity or other-component collision test is available here. Offset
support is the existing triangular-grid hypothesis relative to nearest 2 Hz
query anchor; it is not physical source separation or model selection.
"""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import sys


def quantiles(values):
    if not values:
        return None
    values = sorted(values)
    def at(p):
        i = (len(values) - 1) * p
        lo, hi = math.floor(i), math.ceil(i)
        return values[lo] + (values[hi] - values[lo]) * (i - lo)
    return {'p50': at(.5), 'p90': at(.9), 'p99': at(.99), 'max': values[-1]}


def audit(pool):
    selected = {r['pair_id'] for r in json.loads((pool / 'selected.json').read_text())}
    assert len(selected) == 360
    result = defaultdict(lambda: {'abs_delta_hz': [], 'query_grid_offset_hz': [],
                                  'zero_supported': 0, 'pairs': set(), 'zero_pairs': set()})
    seen = set()
    with gzip.open(pool / 'geometry.jsonl.gz', 'rt') as stream:
        for line in stream:
            scene = json.loads(line)
            pid = scene['pair_id']
            if pid not in selected:
                continue
            assert pid not in seen
            seen.add(pid)
            targets = [t for t in scene['tracks'] if t['role'] == 'target']
            assert len(targets) == 1
            t = targets[0]
            f = t['f_emit_hz']
            assert all(len(t[k]) == len(f) == 256 for k in ('active', 'weak', 'unknown', 'boundary'))
            for q in range(0, len(f), 4):
                if not (t['active'][q] and t['weak'][q] and not t['unknown'][q] and not t['boundary'][q]):
                    continue
                anchor = 2 * math.floor(f[q] / 2 + .5)
                for lag in (4, 8, 16, 32):
                    source = range(q + lag, q + lag + 4)
                    if q + lag + 4 > len(f) or not all(t['active'][j] and not t['weak'][j] and
                            not t['unknown'][j] and not t['boundary'][j] for j in source):
                        continue
                    row = result[lag]
                    row['abs_delta_hz'].append(abs(f[q + lag] - f[q]))
                    row['query_grid_offset_hz'].append(f[q] - anchor)
                    row['pairs'].add(pid)
                    if any(abs((f[j] - anchor) / 2) < 1 for j in source):
                        row['zero_supported'] += 1
                        row['zero_pairs'].add(pid)
    assert seen == selected
    out = {}
    for lag, row in sorted(result.items()):
        n = len(row['abs_delta_hz'])
        out[lag] = {'query_lags': n, 'pairs': len(row['pairs']),
                    'zero_supported_query_lags': row['zero_supported'],
                    'zero_supported_pairs': len(row['zero_pairs']),
                    'abs_delta_hz': quantiles(row['abs_delta_hz']),
                    'query_grid_offset_hz': quantiles(row['query_grid_offset_hz'])}
    return {'selected_pairs': len(seen), 'lags': out,
            'limitations': 'weak anchor and full nonweak source block; no pixel mask, source separation, or natural prevalence'}


if __name__ == '__main__':
    assert quantiles([0., 1., 2.])['p50'] == 1.
    result = audit(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write('\n')
