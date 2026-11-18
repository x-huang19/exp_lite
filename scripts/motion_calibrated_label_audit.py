#!/usr/bin/env python
"""Check source labels and B/C 1 Hz SNR using existing test-input caches."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from src.data.preprocess.spec_augment import generate_background_noise
from src.loss.trajectory_correlation_loss import target_track
from scripts.motion_abc_evaluate import publish,sha


def main(cache,manifest,output):
    torch.set_num_threads(1)
    expected={r['pair_id']:r for r in json.loads(manifest.read_text())['rows']}
    assert len(expected)==360
    files=sorted(cache.glob('*.pt'));assert len(files)==450
    seen=set();counts={'B':0,'C':0,'D':0,'H0':0,'weak_positive_pixels':0,'off_label_collision_pixels':0}
    snr=[];pairs={};noise_weights={}
    for path in files:
        batch=torch.load(path,map_location='cpu')
        for i,m in enumerate(batch['metadata']):
            pid,v=m['pair_id'],m['variant'];assert pid in expected and (pid,v) not in seen;seen.add((pid,v))
            if v=='A':continue
            y=batch['ground_truth'][i,0].numpy();valid=batch['valid_mask'][i,0].numpy();counts[v]+=1
            if v=='H0':assert not m['line_tracks'] and not y.any();continue
            t=target_track(m);bins=np.floor(np.asarray(t['f_emit_hz'])).astype(int).clip(0,255)
            if v in ('B','C'):
                weak=np.asarray(t['weak'],bool);assert weak.sum()==32 and np.asarray(t['active'])[weak].all()
                frames=np.flatnonzero(weak);assert (y[frames,bins[frames]]==1).all() and (valid[frames,bins[frames]]==1).all()
                counts['weak_positive_pixels']+=len(frames)
                if pid not in noise_weights:
                    noise=generate_background_noise(256*2000,1.,np.random.default_rng(m['noise_seed'])).reshape(256,2000)
                    noise_weights[pid]=np.mean(noise**2,axis=1)[weak]
                w=noise_weights[pid]
                actual=10*np.log10(np.sum(w*10**(np.asarray(t['weak_snr_db'])[weak]/10))/(w.sum()/1000))
                assert abs(actual-expected[pid]['weak_line_snr_1hz_db'])<.001
                snr.append(float(actual));pairs.setdefault(pid,{})[v]=(float(actual),float(m['background_power']))
            else:
                off=np.asarray(t['true_off'],bool);assert off.sum()==32 and not np.asarray(t['active'])[off].any()
                for f in np.flatnonzero(off):
                    other=any(bool(z['active'][f]) and not bool(z['unknown'][f]) and
                              int(np.floor(z['f_emit_hz'][f]))==bins[f] for z in m['line_tracks'] if z is not t)
                    assert bool(y[f,bins[f]])==other
                    counts['off_label_collision_pixels']+=int(other)
    assert len(seen)==1800 and all(counts[v]==360 for v in ('B','C','D','H0'))
    assert len(pairs)==360 and all(set(r)=={'B','C'} and abs(r['B'][0]-r['C'][0])<1e-5 and abs(r['B'][1]-r['C'][1])<1e-7 for r in pairs.values())
    publish(output,{'state':'complete','manifest_sha256':sha(manifest),'pairs':360,'counts':counts,
       'B_C_weak_snr_1hz_minmax':[min(snr),max(snr)],
       'definition':'truth only for offline audit; 1 Hz white-noise reference, not neighbor-inclusive SINR',
       'note':'frozen C-arm input caches; no model forward'})


if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:]))
