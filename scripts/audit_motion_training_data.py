#!/usr/bin/env python
"""Bounded deterministic source/label audit of existing online training data."""
from collections import Counter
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
from src.data.preprocess.spec_augment import extract_spectrogram
from src.loss.trajectory_correlation_loss import target_track


def main(config,out):
    torch.set_num_threads(1)
    cfg=OmegaConf.load(config);dc=instantiate(cfg.data.dataset)
    ds=DatasetOnlineGenerate(dc,[],dataset_role='train');ds.set_epoch(26)
    _,snr,mixed=NewSimulationCurriculumCallback._stage(cfg,26)
    dc.random_snr=bool(mixed);dc.snr=-int(snr);dc.snr_range=[-28,-19]
    rows=[];counts=Counter()
    for idx in range(100):
        sample=ds[idx];m=sample.metadata;variant=m['variant'];counts[variant]+=1
        gt=sample.ground_truth[0].numpy();valid=sample.valid_mask[0].numpy()
        reconstructed=np.zeros_like(gt,dtype=bool);multiplicity=np.zeros_like(gt,dtype=np.int16)
        frame_points=off_nearest=0
        for tr in m['line_tracks']:
            frequencies=np.asarray(tr['f_emit_hz']);t=np.arange(len(frequencies));bins=np.floor(frequencies).astype(int)
            on=np.asarray(tr['active'],bool)&~np.asarray(tr['unknown'],bool)
            if tr['role']=='target':on &= ~np.asarray(tr['boundary'],bool)
            frame_points+=int(on.sum());off_nearest+=int(((frequencies[on]-bins[on])>.5).sum())
            reconstructed[t[on],bins[on]]=True;multiplicity[t[on],bins[on]]+=1
        assert np.array_equal(reconstructed,gt>.5),idx
        assert not np.any((gt>.5)&(valid<.5)),idx
        start,end=m['fade_start_frame'],m['fade_end_frame']
        boost=np.asarray(m['background_boost_mask'],bool)
        assert m['background_boost_db']==6.0 and boost[start:end].all(),idx
        row={'idx':idx,'pair_id':m['pair_id'],'variant':variant,'event_start':start,'event_end':end,
             'background_boost_db':m['background_boost_db'], 'positive_pixels':int(gt.sum()),
             'invalid_pixels':int((valid<.5).sum()),'multi_source_same_pixel':int((multiplicity>1).sum()),
             'active_line_frames':frame_points,'floor_differs_from_nearest':off_nearest}
        if variant=='H0':
            assert not m['line_tracks'] and not gt.any()
            power=sample.network_input[0].numpy()**2
            inside=np.mean(power[start:end]);outside=np.mean(np.concatenate([power[:start],power[end:]],axis=0))
            row['event_to_outside_spectrogram_power_db']=float(10*np.log10(inside/outside))
        else:
            target=target_track(m)
            base=[float(np.mean(t['base_amplitude'])) for t in m['line_tracks'] if t['role']!='background_neighbor']
            row['target_is_smallest_mean_amplitude']=float(np.mean(target['base_amplitude']))<=min(base)+1e-7
            if variant in ('B','C'):
                w=np.asarray(target['weak'],bool)
                assert w.sum()==end-start and np.all(target['active'][w]) and np.all(target['amplitude'][w]>0)
                row['attenuation_db']=m['fade_db']
                row['weak_target_fullband_snr_db_mean']=float(np.mean(np.asarray(target['weak_snr_db'])[w]))
                if variant=='C':
                    n=next(t for t in m['line_tracks'] if t['role']=='background_neighbor')
                    row['neighbor_minus_weak_amplitude_db_mean']=float(np.mean(20*np.log10(n['amplitude'][w]/target['amplitude'][w])))
            if variant=='D':
                off=np.asarray(target['true_off'],bool)
                assert off.sum()==end-start and not np.any(target['active'][off]) and np.all(target['amplitude'][off]==0)
        rows.append(row)
    assert counts=={'A':30,'B':20,'C':20,'D':10,'H0':20}
    time=np.arange(2000,dtype=np.float64)/2000.
    tone=np.cos(2*np.pi*118.75*time).astype(np.float32)
    tone_spec=extract_spectrogram(tone,2000,1000,1000,256)[0]
    assert int(np.argmax(tone_spec)) == 119
    result={'state':'complete','epoch_index':26,'training_indices':[0,99],
            'samples':100,'unique_mothers':len({r['pair_id'] for r in rows}),'variants':dict(counts),
            'labels_reconstructed_exactly':100,'background_boost_in_event':100,
            'target_min_mean_amplitude_samples':sum(r.get('target_is_smallest_mean_amplitude',False) for r in rows),
            'target_samples':sum(r['variant']!='H0' for r in rows),
            'active_line_frames':sum(r['active_line_frames'] for r in rows),
            'floor_differs_from_nearest':sum(r['floor_differs_from_nearest'] for r in rows),
            'isolated_118_75hz_tone':{'label_floor_bin':118,'peak_bin':int(np.argmax(tone_spec)),
                 'amplitude_118':float(tone_spec[118]),'amplitude_119':float(tone_spec[119])},'rows':rows,
            'limits':'first 100 fixed indices, repeated paired mothers, source-state reconstruction not proof of real data or general population'}
    with out.open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False);f.write('\n')


if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:]))
