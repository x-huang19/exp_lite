"""Frozen node09 counterfactual: real versus color-calibrated background on the same lines."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import lfilter, welch
from scipy.signal.windows import tukey
import torch
from torch import nn

from scripts import single_band_frame_detection as frame
from scripts.audit_dense_hann_quality_failure import risk_pairs, wrong
from scripts.audit_single_band_scale_development import family, sha
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_evaluate import paired_interval
from scripts.single_band_scale_train import BATCH, publish_json
from scripts.train_dense_hann_quality import load_detector
from scripts.trajectory_attribution_v2 import signature
from scripts.weak_line_single_band import render_single_band
from src.data.preprocess.spec_augment import generate_background_noise, hann_noise_power_1hz
from src.data.preprocess.trajectory_attribution import FRAMES, FS
from src.model.single_band_dense_hann import DENSE_HANN, dense_hann_candidates


MOTHERS=24
TOL_DB=.5
COMMON_PAIRS=24
COMMON_MOTHERS=8


def freeze(base,job,quality,out):
    parent=base/"weak-line-data-scale-20261120a"
    plan_path=parent/"development/plan.json"
    recording_path=parent/"recordings.json"
    plan,recordings=read(plan_path),read(recording_path)
    if not recordings["passed"] or plan["manifest_sha256"]!=sha(recording_path):
        raise ValueError("development receipt does not match verified recording splits")
    train={r["encounter"]:r for r in recordings["recordings"]["train"]}
    rows=[]
    seen=set()
    for row in plan["requests"]:
        rec=row["recording"]
        if row["group"]!="natural" or row["background"]!="real" or not rec or not rec["path"].startswith("train/"):
            continue
        encounter=rec["encounter"]
        if encounter in seen:
            continue
        verified=train[encounter]
        if rec["path"]!=verified["path"] or not any(
                all(block[k]==rec[k] for k in ("start_sample","stop_sample","audio_sha256"))
                for block in verified["blocks"]):
            raise ValueError("the recording block is outside its verified training-side inventory")
        p=row["request"]["p"]
        seed=np.random.SeedSequence([20261122,p["root"],p["index"],91]).generate_state(1,dtype=np.uint64)
        rows.append(dict(row,colored_seed=int(seed[0])))
        seen.add(encounter)
        if len(rows)==MOTHERS:
            break
    if len(rows)!=MOTHERS or len({r["colored_seed"] for r in rows})!=MOTHERS:
        raise ValueError("expected distinct frozen mothers, recording encounters and seed streams")
    lock=read(job/"validation.json")
    quality_receipt=read(quality/"training.json")
    base_weights=job/"arms"/DENSE_HANN/"step-2400.pt"
    quality_weights=quality/"step-2400.pt"
    detector_sha=sha(base_weights)
    quality_sha=sha(quality_weights)
    if (detector_sha!=lock["arms"][DENSE_HANN]["checkpoint_sha256"]
            or quality_sha!=quality_weights.with_suffix(".pt.sha256").read_text().strip()
            or quality_receipt["identity"]["base_checkpoint_sha256"]!=detector_sha
            or quality_receipt["identity"]["validation_sha256"]!=sha(job/"validation.json")):
        raise ValueError("weights and validation lock do not agree")
    publish_json(out/"plan.json",dict(rows=rows,development_plan_sha256=sha(plan_path),recording_sha256=sha(recording_path),
                    selection="first 24 distinct encounters in frozen natural-real development order, DeepShip train only",
                    surrogate="seeded AR(1) rho=.85 with two tapered frequency-band power corrections",
                    tolerance_db=TOL_DB,threshold=lock["arms"][DENSE_HANN]["threshold"],
                    conflict_hz=frame.TOLERANCE_HZ,source_sha256=sha(Path(__file__)),
                    detector_sha256=detector_sha,quality_sha256=quality_sha,lock_sha256=sha(job/"validation.json")))


def local_power(frames,tracks):
    return np.stack([hann_noise_power_1hz(frames,f,FS) for f in tracks])


def colored_surrogate(real,cut,tracks,power,seed):
    """Keep the measured broad color while drawing new Gaussian phases."""
    rng=np.random.default_rng(seed)
    base=lfilter([1.],[1.,-.85],generate_background_noise(len(real),rng=rng))
    grid,real_psd=welch(real[cut],fs=FS,nperseg=FS)
    _,base_psd=welch(base[cut],fs=FS,nperseg=FS)
    log_ratio=gaussian_filter1d(np.log(np.maximum(real_psd,1e-300))
                               -np.log(np.maximum(base_psd,1e-300)),4.)
    freq=np.fft.rfftfreq(len(base),1/FS)
    colored=np.fft.irfft(np.fft.rfft(base)*np.exp(.5*np.interp(freq,grid,log_ratio)),n=len(base))
    frames=colored[cut].reshape(FRAMES,FS)
    # Leave room for the two narrow-band corrections without amplifying the
    # rest of each frame. Tapers keep the endpoints on the original base.
    initial=np.sqrt((power/local_power(frames,tracks)).min(axis=0))*.8
    frames=frames*(1.+(initial[:,None]-1.)*tukey(FS,alpha=.2))
    colored[cut]=fit_background(frames,tracks,power).ravel()
    return colored


def fit_background(frames,tracks,desired):
    """Calibrate smooth passes around the two lines before measuring power again."""
    nfreq=np.fft.rfftfreq(FS,1/FS)
    dense_freq=np.fft.rfftfreq(16*FS,1/FS)
    step=1/16
    taper=np.hanning(FS)
    result=np.empty_like(frames)
    for t,(x,centers) in enumerate(zip(frames,tracks.T)):
        channel=np.fft.rfft(x)
        response=np.exp(-.5*((nfreq[None,:]-centers[:,None])/.8)**2)
        bands=np.fft.irfft(channel[None,:]*response,n=FS)*tukey(FS,alpha=.2)
        parts=np.vstack([x-bands.sum(axis=0),bands])
        begin,end=np.searchsorted(dense_freq,[min(centers)-.5-step,max(centers)+.5+step])
        bins=dense_freq[begin:end]
        spectra=np.fft.rfft(parts*taper,n=16*FS)[:,begin:end]
        edges=np.maximum(0.,np.minimum(bins+step/2,centers[:,None]+.5)
                            -np.maximum(bins-step/2,centers[:,None]-.5))
        edges*=2/(FS*(taper**2).sum())
        gram=np.einsum("if,jf,kf->kij",spectra,spectra.conj(),edges).real
        target=desired[:,t]
        # The continuous AR base is unchanged at crop-frame boundaries.
        def residual(log_gains):
            gains=np.r_[1.,np.exp(log_gains)]
            power=np.einsum("i,kij,j->k",gains,gram,gains)
            return np.log(np.maximum(power,1e-300)/target)
        def jacobian(log_gains):
            gains=np.r_[1.,np.exp(log_gains)]
            derivative=gram@gains
            power=derivative@gains
            return 2*derivative[:,1:]*gains[None,1:]/np.maximum(power[:,None],1e-300)
        fit=least_squares(residual,np.zeros(2),jac=jacobian,bounds=(-12.,12.),max_nfev=28)
        result[t]=np.r_[1.,np.exp(fit.x)]@parts
    return result


def render_one(row,out):
    cases,gains=family(row)
    waves,tracks,real=cases["reference"]
    p=dict(row["request"]["p"],recording=row["recording"]["encounter"])
    p_control=dict(p,recording=None)
    start=p["crop_sample"]
    cut=slice(start,start+FRAMES*FS)
    t=(np.arange(len(real))+.5)/FS
    f=np.stack([np.interp((start+np.arange(FRAMES)*FS+FS/2)/FS,t,track) for track in tracks])
    real_frames=real[cut].reshape(FRAMES,FS)
    power=local_power(real_frames,f)
    if (power<=0).any() or not np.isfinite(power).all():
        raise ValueError(f"invalid measured background power: {row['key']}")
    colored=colored_surrogate(real,cut,f,power,row["colored_seed"])
    colored_power=local_power(colored[cut].reshape(FRAMES,FS),f)
    error=10*np.log10(colored_power/power)
    if not np.isfinite(error).all():
        raise ValueError(f"nonfinite rendered power: {row['key']}")
    identity=signature(*waves,*tracks)
    a=render_single_band(p,waves,tracks,real,check_clean=True)
    b=render_single_band(p_control,waves,tracks,colored,check_clean=True)
    if signature(*waves,*tracks)!=identity:
        raise ValueError("injected waveforms or tracks changed between backgrounds")
    for field in ("activity","f_hz","centers_s","h","q","shape_valid","clean_position_valid","physical_id"):
        np.testing.assert_array_equal(a[field],b[field])
    np.testing.assert_array_equal(a["f_hz"],f)
    gap=abs(f[0]-f[1])
    expected=a["activity"].all(axis=0)&(gap>=1.5)&(gap<3.)
    clean=expected & a["clean_position_valid"].all(axis=0)
    visible=[clean & view["position_valid"].all(axis=0) for view in (a,b)]
    power_ok=(abs(error)<=TOL_DB).all(axis=0)
    common=visible[0]&visible[1]&power_ok
    paths={}
    labels=("mixture","f_hz","activity","position_valid","position_interval_hz","native_background_unknown")
    for name,view in (("real",a),("colored",b)):
        path=out/"views"/f'{row["key"]}-{name}.npz'
        with path.open("xb") as handle:
            np.savez_compressed(handle,**{k:view[k] for k in labels})
        paths[name]=dict(file=str(path.relative_to(out)),sha256=sha(path))
    return dict(key=row["key"],recording=p["recording"],source_sha256=identity,
                background_sha256=dict(real=signature(real),colored=signature(colored)),paths=paths,
                source_gains=gains,power_error_db=error.tolist(),
                real_1hz_power=power.tolist(),colored_1hz_power=colored_power.tolist(),
                active_near=int(expected.sum()),clean_near=int(clean.sum()),
                visible_real=int(visible[0].sum()),visible_colored=int(visible[1].sum()),
                visible_both=int((visible[0]&visible[1]).sum()),
                power_matched_frames=int(power_ok.sum()),
                included=np.flatnonzero(common).tolist())


def render(out):
    plan=read(out/"plan.json")
    protocol=read(out/"render-protocol.json")
    if (protocol["source_sha256"]!=sha(Path(__file__)) or protocol["plan_sha256"]!=sha(out/"plan.json")
            or plan["tolerance_db"]!=TOL_DB):
        raise ValueError("frozen plan differs from the renderer")
    (out/"views").mkdir()
    with ProcessPoolExecutor(4,initializer=torch.set_num_threads,initargs=(1,)) as pool:
        rows=list(pool.map(partial(render_one,out=out),plan["rows"]))
    counts={k:sum(r[k] for r in rows) for k in
            ("active_near","clean_near","visible_real","visible_colored","visible_both","power_matched_frames")}
    counts.update(included=sum(len(r["included"]) for r in rows),
                  contributing_mothers=sum(bool(r["included"]) for r in rows))
    included_errors=np.concatenate([np.asarray(r["power_error_db"])[:,r["included"]] for r in rows],axis=1)
    maxima=abs(included_errors).max(axis=1).tolist() if counts["included"] else None
    accepted=bool(maxima) and max(maxima)<=TOL_DB
    publish_json(out/"data-audit.json",dict(plan_sha256=sha(out/"plan.json"),render_protocol_sha256=sha(out/"render-protocol.json"),
               accepted=accepted,counts=counts,max_included_error_db=maxima,rows=rows))
    if not accepted:
        raise ValueError("neither background produced common eligible, power-matched frames")


def compare(job,quality,out):
    plan=read(out/"plan.json")
    audit=read(out/"data-audit.json")
    if (not audit["accepted"] or audit["plan_sha256"]!=sha(out/"plan.json") or len(audit["rows"])!=MOTHERS
            or max(audit["max_included_error_db"])>TOL_DB or plan["lock_sha256"]!=sha(job/"validation.json")):
        raise ValueError("scoring requires the frozen accepted power audit")
    detector,_,_,det_sha=load_detector(job)
    quality_path=quality/"step-2400.pt"
    if det_sha!=plan["detector_sha256"] or sha(quality_path)!=plan["quality_sha256"]:
        raise ValueError("scoring weights differ from the frozen plan")
    head=nn.Conv2d(detector.backbone.decoder.out_channels,1,1).cuda().eval()
    head.load_state_dict(torch.load(quality_path,map_location="cpu")["weights"])
    rows=audit["rows"]
    totals=[]
    with torch.inference_mode():
        for start in range(0,len(rows),BATCH//2):
            batch=rows[start:start+BATCH//2]
            views=[]
            for r in batch:
                for name in ("real","colored"):
                    file=r["paths"][name]
                    path=out/file["file"]
                    if sha(path)!=file["sha256"]:
                        raise ValueError("scoring view differs from its audit")
                    with np.load(path) as sample:
                        views.append({k:sample[k] for k in sample.files})
            x=torch.from_numpy(np.stack([v["mixture"] for v in views])).cuda()
            with torch.autocast("cuda",dtype=torch.float16):
                y=detector(x,return_features=True)
                q=head(y["decoder_features"])[:,0].float().sigmoid().transpose(1,2)
            hz,p=(a.cpu().numpy() for a in dense_hann_candidates(y))
            q=q.cpu().numpy()
            for i,r in enumerate(batch):
                t=set(r["included"])
                eligible=[]
                for j in (0,1):
                    idx=2*i+j
                    pairs=risk_pairs(idx,views[idx],hz[idx],p[idx],q[idx],plan["threshold"])
                    eligible.append({(a["frame"],a["source"],*a["cells"]):a for a in pairs if a["frame"] in t})
                a,b=eligible
                overlap=a.keys()&b.keys()
                totals.append(dict(key=r["key"],exposure=len(t),risk_real=len({k[0] for k in a}),
                                   risk_colored=len({k[0] for k in b}),risk_pairs_real=len(a),
                                   risk_pairs_colored=len(b),cooccurring=len(overlap),
                                   common_pairs=[dict(key=list(k),real=a[k],colored=b[k]) for k in sorted(overlap)]))
    shared=sum(r["cooccurring"] for r in totals)
    share_mothers=sum(r["cooccurring"]>0 for r in totals)
    enough=shared>=COMMON_PAIRS and share_mothers>=COMMON_MOTHERS
    order=None
    if enough:
        counts=Counter()
        for r in totals:
            for a in r["common_pairs"]:
                for name in ("real","colored"):
                    counts[name]+=wrong(a[name],"product")
            r["wrong_real"]=sum(wrong(a["real"],"product") for a in r["common_pairs"])
            r["wrong_colored"]=sum(wrong(a["colored"],"product") for a in r["common_pairs"])
        order=dict(wrong=dict(counts),paired=paired_interval([
            (r["key"],r["wrong_real"]-r["wrong_colored"],r["cooccurring"]) for r in totals]))
    # Below the coverage gate, do not report conditional ordering values.
    else:
        for r in totals:
            del r["common_pairs"]
    exposure=sum(r["exposure"] for r in totals)
    report=dict(plan_sha256=sha(out/"plan.json"),data_audit_sha256=sha(out/"data-audit.json"),
               risk_frames={k:sum(r[k] for r in totals) for k in ("risk_real","risk_colored")},
               exposure=exposure,cooccurring_pairs=shared,cooccurring_mothers=share_mothers,
               ranking_gate_passed=enough,ranking=order,rows=totals,
               paired=paired_interval([(r["key"],r["risk_real"]-r["risk_colored"],r["exposure"]) for r in totals]))
    publish_json(out/"result.json",report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","render","compare"))
    for name in ("base","job","quality","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    torch.set_num_threads(1)
    if a.stage=="freeze":
        freeze(a.base,a.job,a.quality,a.out)
    elif a.stage=="render":
        render(a.out)
    else:
        compare(a.job,a.quality,a.out)


if __name__=="__main__":
    main()
