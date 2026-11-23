"""Bounded, matched visibility check on the existing 16 near-scene seeds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts import trajectory_attribution_v2 as runner
from scripts.audit_measured_tonal_attribution import quantiles
from src.data.preprocess.trajectory_attribution_v2 import FS, FRAMES, event_weight, stream, waveform_family_v2


def received_gain(p, time, component, *, pulse_bounds=(12, 22)):
    name = "target_amplitude" if component == 0 else "neighbor_amplitude"
    rng = stream(p["root"], p["index"], name, background_id=1001)
    bright = np.zeros_like(time)
    first = float(rng.uniform(8, 30))
    while first < time[-1]:
        bright = np.maximum(bright, event_weight(time, first, rng.uniform(*pulse_bounds), 2., 3.))
        first += float(rng.uniform(29, 53))
    if component == 0:
        # Keep the original weak plateau and its full transition uninterrupted.
        support = event_weight(time, p["onset_s"]-p["fall_s"],
                               p["duration_s"]+p["fall_s"]+p["rise_s"], 1., 1.)
        bright = np.maximum(bright, support)
    return 10**(-rng.uniform(9, 14)*(1-bright)/20)


def probe(p):
    name, waves, freq, noise, _, _ = next(waveform_family_v2(p, runner.WAVES.get(p["recording"])))
    assert name == "reference" and len(waves) == 2
    t = (np.arange(len(noise))+.5)/FS
    target_gate, neighbor_gate = (received_gain(p,t,i) for i in (0,1))
    assert np.all(target_gate[(t >= p["onset_s"]) & (t < p["onset_s"]+p["duration_s"])] == 1)
    new = [waves[0]*target_gate, waves[1]*neighbor_gate]
    start = p["crop_sample"]
    cut = slice(start,start+FRAMES*FS)
    centers = (start+np.arange(FRAMES)*FS+FS/2)/FS
    same_truth = np.stack([np.interp(centers,t,f) for f in freq])
    return runner.observed_source_events(sum(w[cut] for w in new)+noise[cut],same_truth)


def stats(group):
    events = [e for events in group for e in events]
    return dict(events=len(events), mothers_with_events=sum(bool(e) for e in group),
                duration_s=quantiles([e["duration_s"] for e in events]),
                peak_difference_db=quantiles([e["contrast_db"] for e in events]),
                short_support_fraction=quantiles([e["short_support_frames"]/e["duration_s"] for e in events]))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data",type=Path)
    ap.add_argument("manifest",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    torch.set_num_threads(1)
    runner.initializer(args.data,args.output.parent)
    rows=[m for m in json.loads(args.manifest.read_text())["mothers"] if m["parameters"]["layer"]=="near"]
    assert len(rows)==16
    observed=[]
    for row in rows:
        p=row["parameters"]
        measured=probe(p)
        observed.append(dict(scene=f'{p["root"]}_{p["index"]:02d}', measured=measured, before=
                             row["conditions"]["reference"]["views"]["0"]["events_4s_same_reader"]))
    with args.output.open("x") as stream:
        json.dump(dict(before=stats([r["before"] for r in observed]), intermittent=stats([r["measured"] for r in observed]),
                       same_source_f_and_noise=True, plateau_gain_unchanged=True, rows=observed),stream,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
