"""Audit visibility and paired apparent motion without modifying the frozen v2 corpus."""
import argparse
from pathlib import Path
import json

import numpy as np
import torch

from scripts import trajectory_attribution_v2 as runner
from scripts.audit_measured_tonal_attribution import quantiles
from scripts.calibrate_attribution_visibility import received_gain, stats
from scripts.motion_calibrated_train import sha
from src.data.preprocess.attribution_grid import SAMPLE_RATE_HZ as FS, TIME_FRAMES, fixed_tiles
from src.data.preprocess.trajectory_attribution_v2 import event_weight, parameters, waveform_family_v2


NEW_ROOTS = (19111903, 19111904)
RECIPES = ("short", "short_anchor_minus_3db")


def target_interval(p, times):
    return (times >= p["onset_s"]) & (times < p["onset_s"]+p["duration_s"])


def time_axis(wave):
    return (np.arange(len(wave))+.5)/FS


def view_geometry(p, wave):
    start = p["crop_sample"]
    cut = slice(start, start+TIME_FRAMES*FS)
    frames = (start+np.arange(TIME_FRAMES)*FS+FS/2)/FS
    return cut, frames, time_axis(wave)


def gains(p, times, recipe):
    factors = [received_gain(p,times,i,pulse_bounds=(10,16)) for i in (0,1)]
    if recipe == "short_anchor_minus_3db":
        keep = event_weight(times, p["onset_s"]-p["fall_s"],
                            p["duration_s"]+p["fall_s"]+p["rise_s"], 1.,1.)
        anchor_gain = 10**(-3*(1-keep)/20)
        factors = [gain*anchor_gain for gain in factors]
    elif recipe != "short":
        raise ValueError(f"unknown visibility recipe {recipe}")
    assert np.all(factors[0][target_interval(p,times)] == 1.)
    return factors


def reference_observations(p, case, recipe):
    waves, frequencies, noise = case
    cut, frames, times = view_geometry(p, noise)
    f = np.stack([np.interp(frames,times,source) for source in frequencies])
    out = sum(w[cut]*g[cut] for w,g in zip(waves,gains(p,times,recipe)))+noise[cut]
    return runner.observed_source_events(out,f)


def measure_variants(rows, label):
    events = [row[label] for row in rows]
    outcome = stats(events)
    roots = sorted({row["root"] for row in rows if row[label]})
    duration, support = outcome["duration_s"], outcome["short_support_fraction"]
    passed = len(roots)==2 and outcome["mothers_with_events"]>=8 and outcome["events"]>=12
    passed = passed and duration[2]<=20. and support[2]<=.17
    return dict(outcome, roots_with_events=roots, passes=bool(passed))


def load_pair(p):
    family = waveform_family_v2(p,runner.WAVES.get(p["recording"]))
    result = {}
    for name, waves, frequencies, noise, _, _ in family:
        if name not in ("reference","move","swap"):
            continue
        result[name] = (waves,frequencies,noise)
    assert len(result)==3
    ref, move, swap = (result[c] for c in ("reference","move","swap"))
    assert ref[2] is move[2] is swap[2]
    assert ref[0][0] is swap[0][0] and ref[1][0] is swap[1][0]
    assert ref[0][1] is move[0][1] and ref[1][1] is move[1][1] is swap[1][1]
    return result


def read_peaks(spectrum, frequency_grid, reference_target):
    same_aperture = abs(np.asarray(frequency_grid)[None,:]-reference_target[:,None])<=8.
    assert same_aperture.any(axis=1).all()
    return np.asarray(frequency_grid)[np.where(same_aperture,spectrum,-1).argmax(axis=1)]


def direction_counts(p, peaks, truth, frames):
    ref, move, swap = (peaks[c] for c in ("reference","move","swap"))
    target, moved, neighbor = truth
    sign = p["direction"]
    own = target_interval(p,frames)
    move_displacement = sign*(move-ref)
    apparent_swap = sign*(swap-ref)
    reference_visible = abs(ref-target)<=.75
    compatible_move = (own & reference_visible & (sign*(moved-target)>0) & (move_displacement>=.5)
                       & (abs(move-moved)<=.75))
    compatible_swap = own & reference_visible & (apparent_swap>=.5) & (abs(swap-neighbor)<=.75)
    return dict(plateau_frames=int(own.sum()), raw_true_signed_peak_delta_hz=quantiles(move_displacement[own]),
                raw_fake_toward_frames=int((own & (apparent_swap>=.5)).sum()),
                true_supported=int(compatible_move.sum()), fake_supported=int(compatible_swap.sum()),
                simultaneous_supported=int((compatible_move&compatible_swap).sum()),
                raw_joint=bool(np.quantile(move_displacement[own],.9)>=.5 and (own & (apparent_swap>=.5)).any()),
                validated_joint=bool(compatible_move.any() and compatible_swap.any()))


def archived_directions(p, path):
    with np.load(path,allow_pickle=False) as d:
        frames=d["reference_0_centers_s"]
        f=d["reference_0_f_hz"]
        moved=d["move_0_f_hz"][0]
        grid=d["reference_0_frequency_origin_hz"].item()+np.arange(256)
        peaks={c:read_peaks(d[c+"_0_mixture"],grid,f[0]) for c in ("reference","move","swap")}
    return direction_counts(p,peaks,(f[0],moved,f[1]),frames)


def independent_directions(p, family, recipe, output):
    base, mov, fake = (family[c] for c in ("reference","move","swap"))
    wave, frequency, noise = base
    cut, frames, times = view_geometry(p,noise)
    target, neighbor = (np.interp(frames,times,f) for f in frequency)
    moved = np.interp(frames,times,mov[1][0])
    factors = gains(p,times,recipe) if recipe else (1.,1.)
    same_target, true_target = (w*factors[0] for w in (wave[0],mov[0][0]))
    same_neighbor, natural_swap = (w*factors[1] for w in (wave[1],fake[0][1]))
    variants = [{"reference":(same_target,same_neighbor), "move":(true_target,same_neighbor),
                 "swap":(same_target,natural_swap)}]
    plateau = target_interval(p,times)
    wanted = np.sqrt(np.mean(same_target[plateau]**2)/np.mean(same_neighbor[plateau]**2))
    suppress = min(1.,wanted*10**(-6/20))
    amplify = max(suppress,wanted*10**(6/20))
    steady = event_weight(times,p["onset_s"]-1.,p["duration_s"]+2,2.,2.)
    quiet_neighbor = same_neighbor*(1-steady+steady*suppress)
    active_neighbor = same_neighbor*(1-steady+steady*amplify)
    variants.append(dict(reference=(same_target,quiet_neighbor), move=(true_target,quiet_neighbor),
                         swap=(same_target,active_neighbor)))
    archive = {}
    results = {}
    for mode, cases in zip(("natural","controlled"),variants):
        peaks={}
        for kind,(target_wave,neighbor_wave) in cases.items():
            tiles=list(fixed_tiles(target_wave+neighbor_wave+noise,p["crop_sample"]))
            grid=np.concatenate([origin+np.arange(mag.shape[1])[own] for origin,mag,_,own in tiles])
            spectrum=np.concatenate([mag[:,own] for _,mag,_,own in tiles],axis=1)
            peaks[kind]=read_peaks(spectrum,grid,target)
            for origin, mag, _, _ in tiles:
                archive[f"{mode}_{kind}_{origin}_mixture"]=mag
        results[mode]=direction_counts(p,peaks,(target,moved,neighbor),frames)
    archive.update(centers_s=frames, reference_target_hz=target, moved_target_hz=moved, neighbor_hz=neighbor)
    with output.open("xb") as handle:
        np.savez_compressed(handle,**archive)
    return results


def summarize_support(rows, field):
    results: dict = {}
    for name in ("raw_joint","validated_joint"):
        items=[r for r in rows if r[field][name]]
        results[name]=dict(mothers=len(items), positive_direction=sum(x["direction"]>0 for x in items),
                           negative_direction=sum(x["direction"]<0 for x in items),
                           roots=sorted({x["root"] for x in items}))
    results["simultaneous_supported_frames"]=sum(r[field]["simultaneous_supported"] for r in rows)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir()
    runner.initializer(args.data,args.output)
    manifest=args.corpus/"manifest.json"
    assert sha(manifest)=="7406b37b3cadce0eeff4700088b440af4bd20c889c9cb4bf74ef994dd2487a9a"
    mothers=[r for r in json.loads(manifest.read_text())["mothers"] if r["parameters"]["layer"]=="near"]
    assert len(mothers)==16
    development=[]
    for old in mothers:
        p=old["parameters"]
        path=args.corpus/old["file"]
        assert sha(path)==old["file_sha256"]
        name,waves,frequencies,noise,_,_=next(waveform_family_v2(p,runner.WAVES.get(p["recording"])))
        assert name=="reference" and runner.signature(noise)==old["background_sha256"]
        assert [runner.signature(w,f) for w,f in zip(waves,frequencies)]==old["conditions"][name]["source_hashes"]
        case=(waves,frequencies,noise)
        row=dict(root=p["root"],index=p["index"],direction=p["direction"], archived=archived_directions(p,path))
        row.update({r:reference_observations(p,case,r) for r in RECIPES})
        development.append(row)
    eligibility={r:measure_variants(development,r) for r in RECIPES}
    selected=next((r for r in RECIPES if eligibility[r]["passes"]),None)
    print(f"development observations checked; frozen selection={selected}",flush=True)
    independent=[]
    for root in NEW_ROOTS:
        for index in range(48):
            p=parameters(root,index)
            if p["layer"]!="near":
                continue
            family=load_pair(p)
            filename=f"{root}_{index:02d}.npz"
            path=args.output/filename
            summary=independent_directions(p,family,selected,path)
            row=dict(root=root,index=index,direction=p["direction"],parameters=p,file=filename,sha256=sha(path),**summary)
            if selected:
                row[selected]=reference_observations(p,family["reference"],selected)
            independent.append(row)
    assert len(independent)==16
    result=dict(development_recipes=eligibility,selected_recipe=selected,
                development_directions=summarize_support(development,"archived"),
                independent_visibility=measure_variants(independent,selected) if selected else None,
                independent_directions={k:summarize_support(independent,k) for k in ("natural","controlled")},
                development=development, independent=independent)
    with (args.output/"gate_probe.json").open("x") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
