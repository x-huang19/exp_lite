#!/usr/bin/env python
"""Audit per-line 1 Hz SNR in fixed online-training samples, without a model."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from src.callbacks.new_simulation_curriculum import NewSimulationCurriculumCallback
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate
from src.data.preprocess.spec_augment import generate_background_noise
from src.loss.trajectory_correlation_loss import target_track


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def recreate_noise(meta):
    fs=int(meta['sample_rate']);nframes=256
    assert fs==2000 and meta['motion_evidence']['background_type']=='white'
    noise=generate_background_noise(nframes*fs,float(meta['noise_power']),np.random.default_rng(meta['seed']+503)).astype(np.float64)
    start,end=int(meta['fade_start_frame'])*fs,int(meta['fade_end_frame'])*fs
    gain=10**(float(meta['background_boost_db'])/20)
    noise[start:end]*=gain
    ramp=min(int(.1*fs),fs//2)
    if ramp:
        noise[start-ramp:start]*=np.linspace(1.,gain,ramp,endpoint=False)
        noise[end:end+ramp]*=np.linspace(gain,1.,ramp,endpoint=False)
    assert np.isclose(np.mean(noise**2),meta['background_power'],rtol=1e-12)
    return noise


def ratio_db(signal,noise,ratio_fn):
    """Ratio of sums preserves linear powers, unlike averaging framewise dB."""
    signal=np.asarray(signal,dtype=float);noise=np.asarray(noise,dtype=float)
    assert signal.size==noise.size and signal.size and (signal>0).all() and (noise>0).all()
    return ratio_fn(float(signal.sum()),float(noise.sum()))


def hann_noise_1hz(magnitude,fs,window):
    return 2*np.asarray(magnitude,dtype=float)**2/(float(fs)*float(np.sum(window**2)))


def main(config, query3d_root, output):
    sys.path.insert(0,str(query3d_root/'src'))
    from query3d.simulation.snr import target_snr_db_from_power
    torch.set_num_threads(1)
    cfg=OmegaConf.load(config);dc=instantiate(cfg.data.dataset)
    ds=DatasetOnlineGenerate(dc,[],dataset_role='train');ds.set_epoch(26)
    _,snr,mixed=NewSimulationCurriculumCallback._stage(cfg,26)
    dc.random_snr=bool(mixed);dc.snr=-int(snr);dc.snr_range=[-28,-19]
    window=np.hanning(2000);enbw=2000*float((window**2).sum())/float(window.sum()**2)
    assert np.isclose(enbw,1.5007503751875938)
    rows=[]
    for index in range(100):
        descriptor=ds.v4_sample_descriptor(index)
        if descriptor['variant'] not in ('B','C'): continue
        sample=ds[index];meta=sample.metadata;target=target_track(meta)
        weak=np.asarray(target['weak'],bool)&np.asarray(target['active'],bool)&~np.asarray(target['unknown'],bool)&~np.asarray(target['boundary'],bool)
        assert weak.any() and np.all(np.asarray(target['amplitude'])[weak]>0)
        noise=recreate_noise(meta)
        # Reconstruct noise-only H0 for this exact mother/seed; never use the H0 from another mother.
        original=ds.v4_sample_descriptor
        def noise_descriptor(idx,epoch=None):
            d=original(idx,epoch=epoch);d['variant']='H0';d['is_noise_only']=True;d['sample_id']=d['pair_id']+':H0';return d
        ds.v4_sample_descriptor=noise_descriptor
        try: noise_only=ds[index]
        finally: ds.v4_sample_descriptor=original
        assert noise_only.metadata['pair_id']==meta['pair_id'] and noise_only.metadata['noise_seed']==meta['noise_seed']
        assert np.isclose(noise_only.metadata['background_power'],meta['background_power'],rtol=1e-12)
        wave=noise.reshape(256,2000)
        # Check the real noise-only FFT against the same generator's H0 magnitude for every weak frame.
        frames=np.flatnonzero(weak);freq=np.asarray(target['f_emit_hz'],dtype=float)[frames]
        bins=np.floor(freq+.5).astype(int)
        assert np.all((bins>0)&(bins<256))
        raw_fft=np.fft.rfft(wave[frames].astype(np.float32)*window,axis=1)
        fft_mag=np.abs(raw_fft[np.arange(len(frames)),bins])
        actual=noise_only.network_input[0].numpy()[frames,bins].astype(float)
        assert np.allclose(fft_mag,actual,rtol=2e-4,atol=1e-4),(index,float(np.max(np.abs(fft_mag-actual))))
        periodogram_1hz=hann_noise_1hz(actual,2000,window)
        noise_full=np.mean(wave[frames]**2,axis=1)
        target_power=noise_full*np.power(10.,np.asarray(target['weak_snr_db'],dtype=float)[frames]/10.)
        noise_1hz_white=noise_full/1000.
        rows.append({'index':index,'pair_id':meta['pair_id'],'variant':meta['variant'],
            'weak_frames':len(frames),'fullband_target_snr_db':ratio_db(target_power,noise_full,target_snr_db_from_power),
            'white_1hz_snr_db':ratio_db(target_power,noise_1hz_white,target_snr_db_from_power),
            'periodogram_1hz_snr_db':ratio_db(target_power,periodogram_1hz,target_snr_db_from_power),
            'estimated_noise_1hz_white_mean':float(noise_1hz_white.mean()),
            'noise_1hz_periodogram_mean':float(periodogram_1hz.mean()),
            'signal_power_mean':float(target_power.mean()),'center_freq_hz_mean':float(freq.mean()),
            'weak_snr_frame_db':np.asarray(target['weak_snr_db'],dtype=float)[frames].tolist(),
            'periodogram_1hz_frame_snr_db':(10*np.log10(target_power/periodogram_1hz)).tolist()})
    assert len(rows)==40 and sum(r['variant']=='B' for r in rows)==20
    output_data={'state':'complete','epoch_index':26,'indices':'0-99, B/C only',
        'sample_count':len(rows),'unique_mother_count':len({r['pair_id'] for r in rows}),
        'fs_hz':2000,'window':'1 s Hann symmetric, no overlap','frequency_bin_spacing_hz':1.,
        'hann_enbw_hz':enbw,'query3d_snr_utility_sha256':digest(query3d_root/'src/query3d/simulation/snr.py'),
        'methods':{'white_1hz':'target total time-domain line power / (actual white fullband noise power / 1000 Hz)',
          'periodogram_1hz':'target total time-domain line power / noise-only Hann-window periodogram PSD at nearest target bin times 1 Hz, ratio of linear sums over weak frames'},
        'limits':'white assumption for fullband/1000; one-bin periodogram high variance and Hann ENBW 1.50075Hz; 1Hz reference, not window-bin SNR; excludes all other lines; no model forward',
        'rows':rows}
    with output.open('x') as f:json.dump(output_data,f,indent=2);f.write('\n')


if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:]))
