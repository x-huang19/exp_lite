"""Measure persistent, visible peak pairs in the five Dalian development recordings."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks, resample_poly


FILES = ("boat1", "boat2", "ship1", "ship2", "ship3")


def peak_pairs(wave, seconds):
    size = 2000 * seconds
    frames = wave[:len(wave) // size * size].reshape(-1, size)
    windowed = (frames - frames.mean(axis=1, keepdims=True)) * np.hanning(size)
    power = abs(np.fft.rfft(windowed)) ** 2
    db = 10 * np.log10(np.maximum(power, np.finfo(float).tiny))
    side = np.arange(4 * seconds, 8 * seconds + 1)
    offsets = np.r_[-side, side]
    observations = []
    for spectrum, decibels in zip(power, db):
        peaks = find_peaks(spectrum)[0]
        peaks = peaks[(peaks >= 30 * seconds) & (peaks <= 499 * seconds)]
        floor = np.median(spectrum[peaks[:, None] + offsets], axis=1)
        peaks = peaks[spectrum[peaks] >= 10 * floor]
        pairs = []
        for left, right in zip(peaks[:-1], peaks[1:]):
            if right - left > 12 * seconds:
                continue
            difference = decibels[right] - decibels[left]
            valley = min(decibels[left], decibels[right]) - decibels[left:right+1].min()
            if valley >= 3 and abs(difference) <= 20:
                pairs.append((left / seconds, right / seconds, difference))
        observations.append(pairs)
    return observations


def persistent_events(frames):
    # Link both endpoints in frequency order. A missing block ends the event.
    events = []
    previous = {}
    for t, pairs in enumerate(frames):
        edges = []
        for i, (a, b) in previous.items():
            for j, (c, d, _) in enumerate(pairs):
                if max(abs(a-c), abs(b-d)) <= .75:
                    edges.append((abs(a-c) + abs(b-d), i, j))
        matched, used = {}, set()
        for _, i, j in sorted(edges):
            if i not in used and j not in matched:
                matched[j] = i
                used.add(i)
        previous = {}
        for j, (a, b, diff) in enumerate(pairs):
            if j not in matched:
                matched[j] = len(events)
                events.append([])
            i = matched[j]
            events[i].append((t, a, b, diff))
            previous[i] = (a, b)
    return [event for event in events if len(event) >= 3]


def event_rows(wave, recording):
    four = peak_pairs(wave, 4)
    one = peak_pairs(wave, 1)
    events = persistent_events(four)
    rows = []
    for event in events:
        difference = np.array([d for _, _, _, d in event])
        if np.median(abs(difference)) < 3:
            continue
        hits = 0
        for t, a, b, _ in event:
            for pairs in one[4*t:4*t+4]:
                hits += any(max(abs(a-c), abs(b-d)) <= .75 for c, d, _ in pairs)
        gaps = [b-a for _, a, b, _ in event]
        rows.append(dict(recording=recording, start_s=event[0][0]*4,
                         end_s=(event[-1][0]+1)*4, blocks=len(event),
                         low_hz=np.median([a for _,a,_,_ in event]),
                         high_hz=np.median([b for _,_,b,_ in event]),
                         gap_hz=np.median(gaps), gap_min_hz=min(gaps), gap_max_hz=max(gaps),
                         contrast_db=np.median(abs(difference)),
                         one_s_double_frames=hits, one_s_frames=4*len(event)))
    return rows, len(four)


def audit(path):
    rate, raw = wavfile.read(str(path), mmap=True)
    if rate != 31250 or raw.ndim != 1:
        raise ValueError(f"unexpected audio format: {path}")
    wave = resample_poly(raw.astype(np.float32), 8, 125)
    return event_rows(wave, path.stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for name in FILES:
        current, blocks = audit(args.recordings / (name + ".wav"))
        print(name, blocks, len(current), flush=True)
        rows.extend(current)
    fields = ("recording start_s end_s blocks low_hz high_hz gap_hz gap_min_hz "
              "gap_max_hz contrast_db one_s_double_frames one_s_frames").split()
    with args.output.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
