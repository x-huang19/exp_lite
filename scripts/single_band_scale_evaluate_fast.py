"""Execute the frozen single-band evaluation with bounded CPU parallelism."""

import argparse
from bisect import bisect_left, bisect_right
from itertools import islice
from math import inf, nextafter
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from scripts import single_band_scale_evaluate as evaluation
from src.metrics import single_band_stages


_SERIAL_SCORE = evaluation.score_rows
_INPUTS = None


def bounded_link(peaks, *, return_indices=False):
    """Keep the original greedy distance ordering and enumerate only local edges."""
    tracks, last = [], {}
    for t, frame in enumerate(peaks):
        order = sorted(range(len(frame)), key=frame.__getitem__)
        frequencies = [float(frame[j]) for j in order]
        edges = []
        for i, (time, old) in last.items():
            if t-time > 4:
                continue
            # Widen the search itself by a representable step, then use the
            # original scalar distance comparison and tie breaking.
            lower = nextafter(float(old)-2., -inf)
            upper = nextafter(float(old)+2., inf)
            lo = bisect_left(frequencies, lower)
            hi = bisect_right(frequencies, upper)
            for idx in range(lo, hi):
                j = order[idx]
                distance = abs(frame[j]-old)
                if distance <= 2.:
                    edges.append((distance, i, j))
        assignment, used = {}, set()
        for _, i, j in sorted(edges):
            if i not in used and j not in assignment:
                used.add(i)
                assignment[j] = i
        for j, freq in enumerate(frame):
            if j not in assignment:
                assignment[j] = len(tracks)
                tracks.append(np.full(len(peaks), -1 if return_indices else np.nan))
            i = assignment[j]
            tracks[i][t] = j if return_indices else freq
            last[i] = (t, freq)
        last = {i: value for i, value in last.items() if t-value[0] <= 3}
    return np.asarray(tracks, dtype=np.int64 if return_indices else float).reshape(-1, len(peaks))


def _score_task(args):
    indices, threshold, diagnostics = args
    predictions, samples, records = _INPUTS
    rows = _SERIAL_SCORE([predictions[i] for i in indices], threshold,
                         [samples[i] for i in indices], [records[i] for i in indices],
                         diagnostics=diagnostics)
    return list(zip(indices, rows))


class ParallelRows:
    def __init__(self, workers):
        self.workers = workers
        self.pool = None
        self.inputs = None

    def close(self):
        global _INPUTS
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
        self.pool = None
        self.inputs = None
        _INPUTS = None

    def __call__(self, predictions, threshold, samples, records, false_limit=None, *, diagnostics=False):
        global _INPUTS
        if not len(predictions) == len(samples) == len(records):
            raise ValueError("prediction, sample and frozen manifest counts differ")
        if self.inputs is None or self.inputs[0] is not predictions:
            self.close()
            self.inputs = _INPUTS = (predictions, samples, records)
            # Workers only use NumPy and SciPy on inherited CPU arrays.
            self.pool = mp.get_context("fork").Pool(self.workers)
            print("candidate cache ready", len(predictions), "CPU workers", self.workers, flush=True)
        else:
            assert self.inputs[1] is samples and self.inputs[2] is records
        known, unknown = [], []
        for i, sample in enumerate(samples):
            (unknown if sample["native_background_unknown"] else known).append(i)
        results, false = {}, 0
        for cohort in (known, unknown):
            tasks = iter((cohort[i:i+24], threshold, diagnostics) for i in range(0, len(cohort), 24))
            while True:
                wave = list(islice(tasks, self.workers))
                if not wave:
                    break
                for rows in self.pool.map(_score_task, wave, chunksize=1):
                    for i, row in rows:
                        results[i] = row
                        if row["false_tracks"] is not None:
                            false += row["false_tracks"]
                if false_limit is not None and false > false_limit:
                    print("threshold", threshold, "exceeded false-line budget", flush=True)
                    return None
        print("threshold", threshold, "scored", len(results), "false tracks", false, flush=True)
        return [results[i] for i in range(len(records))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "test"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    torch.set_num_threads(1)
    pool = ParallelRows(args.workers)
    old_link = single_band_stages.link_candidates
    try:
        single_band_stages.link_candidates = bounded_link
        evaluation.score_rows = pool
        (evaluation.select if args.stage == "select" else evaluation.test_arm)(args.run, "pixel")
    finally:
        evaluation.score_rows = _SERIAL_SCORE
        single_band_stages.link_candidates = old_link
        pool.close()


if __name__ == "__main__":
    main()
