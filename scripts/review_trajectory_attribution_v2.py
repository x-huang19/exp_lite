"""Verify and summarize the v2 development corpus and render review panels."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from scripts.audit_measured_tonal_attribution import GRID, db, power_frames, quantiles, side_floor


def coverage(rows):
    table = {}
    for root in sorted({m["parameters"]["root"] for m in rows}):
        figures = {}
        for layer in ("isolated", "extreme", "boundary", "near", "middle", "far"):
            group = [m for m in rows if m["parameters"]["root"] == root and m["parameters"]["layer"] == layer]
            assert len(group) == 8
            ref = [x["conditions"]["reference"]["views"]["0"] for x in group]
            events = [e for x in ref for e in x.get("events_4s_same_reader", [])]
            sides = Counter(m["parameters"]["side"] for m in group)
            if layer != "isolated":
                assert sides[-1] == sides[1] == 4
            shape = [x for m in group if (x := m["conditions"]["shape"])["accepted"]]
            swap = [m["conditions"]["swap"]["views"]["0"] for m in group if "swap" in m["conditions"]]
            figures[layer] = dict(mothers=len(group), sides=dict(sides), bands=dict(Counter(
                m["parameters"]["band"] for m in group)), backgrounds=dict(Counter(m["parameters"]["recipe"] for m in group)),
                actual_anchor_gap_hz=quantiles([x.get("realized_anchor_gap_hz") for x in ref]),
                actual_reference_snr_1hz_db=quantiles([x["snr_1hz_db"] for x in ref]),
                actual_isolated_contrast_db=quantiles([x.get("isolated_anchor_power_contrast_db") for x in ref]),
                observed_anchor_double_frames=sum(x.get("anchor_double_frames",0) for x in ref),
                observed_4s_events=len(events), observable_gap_hz=quantiles([x["gap_hz"] for x in events]),
                observable_peak_delta_db=quantiles([x["contrast_db"] for x in events]),
                observable_duration_s=quantiles([x["duration_s"] for x in events]),
                observable_short_double_support=quantiles([x["short_support_frames"]/x["duration_s"] for x in events]),
                shape_accepted=len(shape), swaps_with_fake_peak_motion=sum(x["false_shift_toward_neighbor_frames"]>0 for x in swap))
        table[str(root)] = figures
    return table


def examples(corpus, rows):
    cases = {}
    for row in rows:
        for condition, metadata in row["conditions"].items():
            if not metadata["accepted"]:
                continue
            v = metadata["views"]["0"]
            masks = {"active_unlocalizable": ("activity", "hard_position_unknown", v["unknown_active_frames"]),
                     "localizable_width_invalid": ("position_valid", "width_valid", v["localizable_invalid_width_frames"]),
                     "true_off": ("activity", None, v["inactive_frames"] if condition == "off" else 0)}
            for label,(key, other, count) in masks.items():
                if label in cases or not count:
                    continue
                prefix = f"{condition}_0_"
                with np.load(corpus/row["file"]) as data:
                    flag = data[prefix+key][0]
                    if label == "true_off":
                        flag = ~flag
                    elif label == "active_unlocalizable":
                        flag &= data[prefix+other][0]
                    else:
                        flag &= ~data[prefix+other][0]
                    t = int(np.flatnonzero(flag)[0])
                    width = float(data[prefix+"width_hz"][0,t])
                    cases[label] = dict(file=row["file"], condition=condition, frame=t,
                                        f_hz=float(data[prefix+"f_hz"][0,t]),
                                        width_hz=width if np.isfinite(width) else None,
                                        **{k:bool(data[prefix+k][0,t]) for k in ("activity","center_known",
                                           "position_valid","attribution_valid","shape_valid","width_valid")})
    return cases


def panel(ax, frequency, time, contrast, title):
    img = ax.pcolormesh(frequency,time,contrast,shading="nearest",cmap="turbo",vmin=-5,vmax=30)
    ax.set(title=title, xlabel="Frequency (Hz)",ylabel="Time (s)")
    return img


def plots(data, measurement, corpus, rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(5, 3, figsize=(13, 14), constrained_layout=True)
    for row, (name, summary) in zip(axes, measurement["recordings"].items()):
        rate, raw = wavfile.read(data/(name+".wav"), mmap=True)
        power = power_frames(resample_poly(raw.astype(np.float32), 8, 125))
        for ax, (label, lo, hi) in zip(row, (("Boundary", .75,1.5),("Near",1.5,3),("Far",6,13))):
            eligible = [r for r in summary["events"] if lo <= r["gap_hz"] < hi]
            if not eligible:
                ax.set_axis_off()
                continue
            example = max(eligible, key=lambda r:(r["frames"],-r["begin"]))
            center = (example["anchor_low_hz"]+example["anchor_high_hz"])/2
            start, end = max(0,example["begin"]-4), min(len(power),example["end"]+4)
            block = power[start:end]
            region = (abs(GRID-center)<=8) & (np.arange(len(GRID))%16==0)
            img = panel(ax,GRID[region],np.arange(start,end)+.5,db(block[:,region]/side_floor(block,center)[:,None]),
                        f"{name} · {label} · 1 s Hann")
            for f in (example["anchor_low_hz"],example["anchor_high_hz"]):
                ax.axvline(f,ls=":",color="white",lw=.7)
    fig.colorbar(img, ax=axes.ravel().tolist(), label="Power above local side-band median (dB)", shrink=.6)
    fig.savefig(output/"dalian_review.png",dpi=140)
    plt.close(fig)

    chosen = next(r for r in rows if r["parameters"]["layer"]=="near" and
                  r["parameters"]["recipe"]!="dalian" and r["conditions"]["shape"]["accepted"])
    p = chosen["parameters"]
    fig, axes = plt.subplots(1,4,figsize=(13,4),constrained_layout=True)
    with np.load(corpus/chosen["file"]) as entry:
        freq = p["origin"]+np.arange(256)
        c = p["center_hz"]
        side = (abs(freq-c)>=4) & (abs(freq-c)<=8)
        region = abs(freq-c)<=8
        for ax,name in zip(axes,("reference","move","swap","shape")):
            prefix = f"{name}_0_"
            centers = entry[prefix+"centers_s"]
            select = abs(centers-(p["onset_s"]+p["duration_s"]/2))<=20
            power = entry[prefix+"mixture"][select]**2
            img = panel(ax,freq[region],centers[select],
                        db(power[:,region]/np.maximum(np.median(power[:,side],axis=1),1e-20)[:,None]),
                        name.capitalize()+" · 1 s Hann")
            for f in entry[prefix+"f_hz"]:
                ax.plot(f[select],centers[select],color="white",lw=.6,ls="--")
    fig.colorbar(img,ax=axes.ravel().tolist(),label="Power above local side-band median (dB)")
    fig.savefig(output/"v2_paired_review.png",dpi=140)
    plt.close(fig)
    return chosen["file"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("measurement",type=Path)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    manifest=args.corpus/"manifest.json"
    rows=json.loads(manifest.read_text())["mothers"]
    assert len(rows)==96
    for row in rows:
        assert sha256((args.corpus/row["file"]).read_bytes()).hexdigest()==row["file_sha256"]
    observed=json.loads(args.measurement.read_text())
    result=dict(coverage=coverage(rows),examples=examples(args.corpus,rows),
                figures_review_mother=plots(args.data,observed,args.corpus,rows,args.output),
                manifest_sha256=sha256(manifest.read_bytes()).hexdigest())
    with (args.output/"coverage.json").open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
