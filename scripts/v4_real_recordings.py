#!/usr/bin/env python
"""Read-only SWellEx audit and recording-isolated external background preparation.

Uses the existing, tested query3d reader by explicit path; never writes there.
Sampling rate comes from the original experiment's array metadata, not filenames.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.signal import resample_poly
from src.data.preprocess.spec_augment import extract_spectrogram, generate_spec_v4_mainline
from src.experiments.run_artifacts import write_json_atomic

SAMPLE_RATE = 3276.8
FREQUENCY_ORIGIN = 20
RATE_EVIDENCE = 'https://swellex96.ucsd.edu/hla_north.htm'
SOURCES = (
    ('validation', 'S5', 'J1312340.hla.north.sio', '1996-05-10T23:40:00+00:00'),
    ('test', 'S59', 'J1341145.hla.north.sio', '1996-05-13T11:45:00+00:00'),
)


def reader_module(query_root):
    path = query_root / 'src/query3d/data/swellex96.py'
    spec = importlib.util.spec_from_file_location('exp_lite_readonly_swellex', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # Compile in memory: importing this path through SourceFileLoader could
    # update the protected project's __pycache__ even without source edits.
    exec(compile(path.read_bytes(),str(path),'exec'),module.__dict__)
    return module, {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'reference_test': str(query_root / 'tests/test_swellex96.py'),
                    'matlab_reference': str(query_root / 'data/swellex96/sioread.m')}


def prepare(query_root, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    module, provenance = reader_module(query_root)
    rows = []
    # Two non-overlapping 256-second clips per independent source recording.
    # S59 South is the same event, so is deliberately not a second split.
    for split, group, filename, start_utc in SOURCES:
        source = query_root / 'data/swellex96' / filename
        reader = module.SIOReader(source)
        geometry = module.load_hla_geometry(source.parent / 'positions_hlanorth.txt', reader.header.channel_count)
        assert len(geometry.element_ids) == reader.header.channel_count
        row = {'split': split, 'recording_group': group, 'source': str(source),
               'source_size': source.stat().st_size, 'source_mtime_ns': source.stat().st_mtime_ns,
               'header': asdict(reader.header), 'sample_rate_hz': SAMPLE_RATE,
               'sample_rate_evidence': RATE_EVIDENCE, 'start_utc': start_utc,
               'start_utc_evidence': 'https://swellex96.ucsd.edu/s59.htm' if group == 'S59' else
                   'https://swellex96.ucsd.edu/s5.htm (HLA starts J131 23:40 GMT)',
               'duration_seconds': reader.header.points_per_channel / SAMPLE_RATE,
               'channel_index': 0, 'physical_element': int(geometry.element_ids[0]), 'clips': []}
        for start_s in (180, 436):
            # Rational resampling exactly maps 3276.8 -> 2000 Hz (625/1024).
            start_sample = round(start_s * SAMPLE_RATE)
            raw = reader.read_samples(start_sample, round(256 * SAMPLE_RATE), channels=[0])[0]
            waveform = resample_poly(raw.astype(np.float64), 625, 1024)[:512000].astype(np.float32)
            assert waveform.shape == (512000,) and np.isfinite(waveform).all() and waveform.std() > 0
            spectrum = extract_spectrogram(waveform, 2000, 1000, 1000, 276)[:,20:276]
            name = f'{group}_{start_s}s'
            np.savez_compressed(output / f'{name}.npz', waveform=waveform, spectrum=spectrum,
                                frame_center_seconds=start_s + np.arange(256) + .5,
                                frequency_hz=FREQUENCY_ORIGIN+np.arange(256), sample_rate_hz=2000)
            row['clips'].append({'path': str(output / f'{name}.npz'), 'start_sample': start_sample,
                                 'count': len(raw), 'start_seconds': start_s, 'duration_seconds': 256,
                                 'rms_adc': float(np.sqrt(np.mean(raw.astype(float)**2))),
                                 'peak_adc': float(np.abs(raw).max()), 'min_adc': float(raw.min()),
                                 'max_adc': float(raw.max()), 'spectrum_shape': list(spectrum.shape),
                                 'reference_state': 'unlabeled; all native bins unknown until independent annotation'})
            if start_s == 180:
                fig, axes = plt.subplots(1, 2, figsize=(12, 4))
                axes[0].plot(start_s + np.arange(4000)/2000, waveform[:4000], lw=.4)
                axes[0].set(xlabel='relative recording time (s)', ylabel='ADC (resampled)', title=f'{group}, element {geometry.element_ids[0]}')
                axes[1].imshow(20*np.log10(np.maximum(spectrum, 1e-8)), origin='lower', aspect='auto',
                               extent=[20,276,start_s,start_s+256], cmap='magma')
                axes[1].set(xlabel='frequency (Hz)', ylabel='relative recording time (s)', title='1 Hz / 1 s, log amplitude')
                fig.tight_layout(); fig.savefig(output / f'{group}-decode.png', dpi=140); plt.close(fig)
        rows.append(row)
    manifest = {'checked_at': datetime.now(timezone.utc).isoformat(), 'reader': provenance,
                'format': 'integer SIO, header magic/size checked by existing reader',
                'records': rows, 'split_unit': 'source event/recording, not channel or overlapping crop',
                'resampling': 'scipy.signal.resample_poly 625/1024, 3276.8 -> 2000 Hz',
                'frequency_origin_hz':20, 'frequency_hz':[20,275], 'frequency_bins':256,
                'spectrogram': 'identical exp_lite Kaldi Hann 1s/1s, 256 bins, no image resize',
                'native_reference': 'not annotated; qualitative use only',
                'semi_synthetic': 'backgrounds decoded; injected samples prepared separately'}
    write_json_atomic(str(output / 'manifest.json'), manifest)
    print(json.dumps(manifest, indent=2))


def prepare_semi(output):
    """Small frozen external set; all unreviewed native frequencies stay unknown."""
    output=output.resolve()
    manifest = json.loads((output/'manifest.json').read_text())
    destination = output/'semi_synthetic'
    destination.mkdir(exist_ok=True)
    rows = []
    mask_names = ('weak_mask','unknown_mask','boundary_mask','valid_mask','mask_obs','mask_latent')
    for record in manifest['records']:
        for clip in record['clips']:
            source = Path(clip['path'])
            data = np.load(source)
            for event in range(3):
                seed = 460000 + (0 if record['split']=='validation' else 1000) + clip['start_seconds'] + event*10000
                pair = f"{record['recording_group']}:{clip['start_seconds']}:{event}"
                track = 186. + 1.25*np.sin(np.linspace(0,2*np.pi,256)+event) + np.linspace(-.5,.5,256)
                for variant in ('A','B','C','D','H0'):
                    spectrum,label,metadata = generate_spec_v4_mainline(
                        variant=variant,seed=seed,split=record['split'],scene_id=pair,
                        external_background=data['waveform'],injected_tracks=[track],
                        frequency_origin_hz=FREQUENCY_ORIGIN,
                        snr=-24,fade_frames=[(1,2,4)[event]],fade_db=[(6,12,18)[event]],
                        neighbor_spacing_hz=[(1.,2.,4.)[event]])
                    # Raw-only reviewed band, fixed for both source events before
                    # any model prediction. Unlabeled native tones are not negatives.
                    unknown = np.ones((256,256),dtype=bool)
                    unknown[:,180-FREQUENCY_ORIGIN:195-FREQUENCY_ORIGIN] = False
                    metadata['unknown_mask'] = unknown
                    metadata['valid_mask'][unknown] = 0
                    metadata['background_recording_id'] = record['source']
                    metadata['source_clip'] = str(source)
                    metadata['native_reference_band_hz'] = [180,195]
                    metadata['native_reference_scope'] = 'no visible persistent native line in reviewed band; outside unknown, not expert GT'
                    metadata['source_recording_group'] = record['recording_group']
                    arrays = {name:metadata.pop(name) for name in mask_names}
                    path = destination/f"{record['recording_group']}_{clip['start_seconds']}_{event}_{variant}.npz"
                    np.savez_compressed(path,network_input=spectrum,ground_truth=label,
                                        metadata_json=json.dumps(metadata,default=lambda v: v.tolist() if isinstance(v,np.ndarray) else v.item()),**arrays)
                    rows.append({'path':str(path),'split':record['split'],'pair_id':pair,'variant':variant,
                                 'recording_group':record['recording_group'],'source_clip':str(source)})
    result = {'created_at':datetime.now(timezone.utc).isoformat(),'samples':rows,
              'source_manifest':str(output/'manifest.json'),'recording_split':{'validation':['S5'],'test':['S59']},
              'independent_recordings':2,'nonoverlapping_background_clips':4,'injection_pairs':12,
              'grid':'256x256, 1Hz/1s, no image resize','waveform_snr_db':-24,
              'frequency_origin_hz':20,'frequency_hz':[20,275],
              'known_negative_band_hz':[180,195],'outside_band':'unknown, never negative',
              'reference_limitation':'Small non-expert background-band review. Quantities apply only to injected components and reviewed band; not native accuracy.',
              'threshold_policy':'Reuse each frozen simulation-val threshold. Never calibrate on external test.',
              'snr_definition':'-24dB is full-waveform component/background power before the frequency crop, not input-band or local spectral SNR; do not claim matched difficulty from this number.',
              'training':'none; frozen existing checkpoints only'}
    write_json_atomic(str(destination/'manifest.json'),result)
    print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))


def reframe_cached_clips(previous, output):
    """Reuse decoded waveforms; change only the physical frequency crop."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((previous/'manifest.json').read_text())
    for record in manifest['records']:
        for clip in record['clips']:
            source=previous/Path(clip['path']).name
            with np.load(source,allow_pickle=False) as data:
                waveform=data['waveform'].copy()
                times=data['frame_center_seconds'].copy()
            spectrum=extract_spectrogram(waveform,2000,1000,1000,276)[:,20:276]
            destination=output/source.name
            np.savez_compressed(destination,waveform=waveform,spectrum=spectrum,
                                frame_center_seconds=times,frequency_hz=np.arange(20,276),sample_rate_hz=2000)
            clip.update(path=str(destination),frequency_origin_hz=20,frequency_hz=[20,275])
            if clip['start_seconds']==180:
                fig,axes=plt.subplots(1,2,figsize=(12,4))
                axes[0].plot(180+np.arange(4000)/2000,waveform[:4000],lw=.4)
                axes[0].set(xlabel='recording time (s)',ylabel='ADC, resampled',title=record['recording_group'])
                axes[1].imshow(20*np.log10(spectrum.clip(1e-8)),origin='lower',aspect='auto',
                               extent=[19.5,275.5,179.5,435.5],cmap='magma')
                axes[1].set(xlabel='physical frequency (Hz)',ylabel='recording time (s)',title='model input:20-275Hz, 256 bins, 1Hz/1s')
                fig.tight_layout();fig.savefig(output/(record['recording_group']+'-decode.png'),dpi=140);plt.close(fig)
    manifest.update(frequency_origin_hz=20,frequency_hz=[20,275],frequency_bins=256,
                    previous_manifest=str(previous/'manifest.json'),
                    frequency_policy='explicit user instruction: real model input starts20Hz, no resize; simulation protocol unchanged',
                    checked_at=datetime.now(timezone.utc).isoformat())
    write_json_atomic(str(output/'manifest.json'),manifest)
    print('Reused four decoded waveforms; input20-275Hz, 256 bins, no resize')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--semi-only',action='store_true',help='reuse decoded clips and prepare injection pairs')
    parser.add_argument('--reuse-clips',type=Path,help='verified earlier clip directory; no SIO reread')
    args = parser.parse_args()
    if args.reuse_clips:
        reframe_cached_clips(args.reuse_clips,args.output)
    elif args.semi_only:
        prepare_semi(args.output)
    else:
        prepare(args.query_root, args.output)
