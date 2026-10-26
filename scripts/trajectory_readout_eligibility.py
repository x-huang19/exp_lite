#!/usr/bin/env python
"""One bounded, CPU-only eligibility audit of the frozen motion train/val data."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf

from scripts.trajectory_feasibility_audit import digest, write_json
from scripts.trajectory_population_audit import describe_sample, distribution, ratio_for_pair
from scripts.v4_mainline_prepare import make_dataset
from src.experiments.trajlg_protocols import ProtocolStateMachine
from src.loss.trajectory_correlation_loss import TrajectoryCorrelationLoss, target_track


def source_observations(sample, builder):
    """Describe actual weak frames, separately from coarse cell-center targets."""
    meta = sample['metadata']
    track = target_track(meta)
    freq = np.asarray(track['f_emit_hz'])
    weak = np.asarray(track['weak'], bool)
    good = (np.asarray(track['active'], bool) & ~np.asarray(track['unknown'], bool)
            & ~np.asarray(track['boundary'], bool))
    neighbor = next((t for t in meta['line_tracks'] if t['role'] == 'background_neighbor'), None)
    spec = sample['network_input'][0].numpy()
    rows = []
    for q in np.flatnonzero(weak & good):
        for lag in builder.temporal_lags:
            s = int(q + lag * builder.stride_t)
            if s >= len(freq) or not good[s] or weak[s]:
                continue
            qbin, sbin = np.floor(freq[[q, s]]).astype(int)
            qc, sc = builder.frequency_cells(freq[[q, s]], meta)
            if not (0 <= qbin < spec.shape[1]-1 and 0 <= sbin < spec.shape[1]-1):
                continue
            # The two bracketing STFT bins are observed magnitudes, not a new
            # detection threshold or an alternative label-coordinate rule.
            noise = max(float(np.median(spec[s])), 1e-12)
            nb = int(np.floor(neighbor['f_emit_hz'][s])) if neighbor is not None else None
            rows.append({'query_frame': int(q), 'source_frame': s, 'raw_lag': int(lag*4),
                         'delta_hz': float(freq[s]-freq[q]), 'input_bin_changed': bool(qbin != sbin),
                         'read_cell_changed': bool(qc != sc), 'offset_in_reader': bool(sc-qc in builder.frequency_offsets),
                         'source_target_to_background': float(spec[s, sbin:sbin+2].max()/noise),
                         'source_fixed_to_background': float(spec[s, qbin:qbin+2].max()/noise),
                         'neighbor_bracketing_bins_disjoint': None if nb is None else bool(abs(nb-sbin) >= 2),
                         'query_center_is_weak': bool(weak[(q//4)*4+2])})
    return rows


def summarize(pairs):
    answer = {}
    for split in ('train', 'validation'):
        members = [p for p in pairs if p['split'] == split]
        maxima = [max((abs(r['delta_hz']) for r in p['observations']['B']), default=0.) for p in members]
        answer[split] = {
            'pairs': len(members), 'max_valid_weak_displacement_hz': distribution(maxima),
            'pairs_any_nonzero_motion': sum(v > 1e-6 for v in maxima),
            'pairs_any_ge_1hz': sum(v >= 1 for v in maxima),
            'pairs_any_ge_2hz': sum(v >= 2 for v in maxima),
            'pairs_changed_read_cell': sum(any(r['read_cell_changed'] for r in p['observations']['B']) for p in members),
            'pairs_changed_cell_separate_neighbor': sum(any(r['read_cell_changed'] and r['offset_in_reader']
                and r['neighbor_bracketing_bins_disjoint'] for r in p['observations']['C']) for p in members),
            'coverage': {v: {k: distribution([ratio_for_pair(p, v, k) for p in members])
                for k in ('positive', 'mixed', 'boundary', 'collision', 'support_overlap')}
                for v in ('B', 'C', 'D')},
            'durations': {str(n): sum(p['variants']['B']['event_duration'] == n for p in members) for n in (1,2,4)},
            'phases': {str(n): sum(p['variants']['B']['event_start_phase_mod4'] == n for p in members) for n in range(4)},
            'off_valid_negative_frames': sum(p['variants']['D']['event_valid_negative_frames'] for p in members),
            'off_frames': sum(p['variants']['D']['event_duration'] for p in members),
        }
    return answer


def inspect_cached(out):
    """Preselect geometry strata, then view inputs; no prediction-based choice."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    result = json.loads((out/'result.json').read_text())
    pairs = [p for p in result['pairs'] if p['split'] == 'validation']
    def qualifying(p):
        return [r for r in p['observations']['C'] if r['read_cell_changed'] and
                r['offset_in_reader'] and r['neighbor_bracketing_bins_disjoint']]
    dynamic = [p for p in pairs if any(abs(r['delta_hz']) >= 1 for r in qualifying(p))][:4]
    small = [p for p in pairs if qualifying(p) and p not in dynamic][:2]
    ambiguous = [p for p in pairs if not qualifying(p) and p['observations']['C']][:2]
    selected = dynamic+small+ambiguous
    path = out/'input_selection.json'
    if path.exists():
        raise FileExistsError('input inspection already selected; reuse its figures')
    write_json(path, {'rule':'first4 >=1Hz changed-cell/separate-neighbor, first2 remaining changed-cell/separate-neighbor, first2 other; validation order',
                     'pair_ids':[p['pair_id'] for p in selected], 'model_forwards':0,
                     'script_sha256':digest(__file__)})
    details = []
    for start in (0,4):
        group = selected[start:start+4]
        fig, axes = plt.subplots(len(group),3,figsize=(13,3*len(group)),squeeze=False)
        for i,pair in enumerate(group):
            rows = qualifying(pair) or pair['observations']['C']
            row = max(rows,key=lambda r:abs(r['delta_hz']))
            q,s = row['query_frame'],row['source_frame']
            details.append({'pair_id':pair['pair_id'],'track_type':pair['track_type'],**row})
            for j,variant in enumerate(('B','C')):
                sample = torch.load(out/'pairs'/f'{pair["cache_key"]}-{variant}.pt',map_location='cpu')
                meta = sample['metadata']; tr = target_track(meta)
                freq = np.asarray(tr['f_emit_hz']); spec = sample['network_input'][0].numpy()
                f0,f1 = max(0,int(freq[q])-7),min(256,int(freq[q])+9)
                t0,t1 = max(0,q-4),min(256,s+5)
                ax = axes[i,j]
                db = 20*np.log10(np.maximum(spec/np.maximum(np.median(spec,axis=1,keepdims=True),1e-12),1e-6))
                ax.imshow(db[t0:t1,f0:f1].T,origin='lower',aspect='auto',extent=(t0,t1,f0,f1),vmin=-6,vmax=18)
                for track in meta['line_tracks']:
                    if track['role'] in ('target','background_neighbor'):
                        ax.plot(np.arange(t0,t1),track['f_emit_hz'][t0:t1],lw=.7,color='cyan' if track['role']=='target' else 'red')
                ax.axvline(q,color='white',ls=':'); ax.axvline(s,color='white',ls=':')
                ax.set_title(f'{pair["pair_id"].split(":")[-1]} {variant}, {pair["track_type"]}, delta={row["delta_hz"]:.3f}Hz')
                axes[i,2].plot(np.arange(f0,f1),spec[s,f0:f1]/np.median(spec[s]),label=variant)
            ax = axes[i,2]
            ax.axvline(freq[q],color='gray',ls=':',label='fixed center')
            ax.axvline(freq[s],color='cyan',ls='--',label='same-line source')
            ax.set_title(f'Observed source frame {s}; weak frame {q}')
            ax.legend(fontsize=7); ax.set_xlabel('Hz'); ax.set_ylabel('magnitude / background median')
        fig.tight_layout(); fig.savefig(out/f'input_examples_{start//4+1}.png',dpi=140); plt.close(fig)
    write_json(out/'input_observations.json', {'examples':details,'new_model_forwards':0})
    print(json.dumps(details),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-root', type=Path, required=True)
    parser.add_argument('--inspect-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = args.audit_root/'motion/data'
    out = args.audit_root/'readout_training/eligibility'
    out.mkdir(parents=True, exist_ok=True)
    if args.inspect_only:
        inspect_cached(out)
        return
    if (out/'result.json').exists():
        raise FileExistsError('completed audit exists; reuse it')
    started = time.time()
    manifest = json.loads((data/'manifest.json').read_text())
    assert digest(data/'config.yaml') == manifest['config_sha256']
    cfg = OmegaConf.load(data/'config.yaml')
    assert cfg.data.simulation.simulation.dynamics_version == 'compact_motion_v1'
    datasets = {r: make_dataset(cfg, r, n) for r, n in [('train',5400), ('validation',600)]}
    machine = ProtocolStateMachine('V4_MAINLINE')
    epochs = (0,3,6,9,12,15,20,26)
    blocks = np.linspace(0,539,8,dtype=int).tolist()
    selection = [{'split':'train', 'epoch':e, 'indices':[10*b+3,10*b+5,10*b+7]} for e in epochs for b in blocks]
    selection += [{'split':'validation', 'epoch':0, 'indices':[5*p+1,5*p+2,5*p+3]} for p in range(120)]
    recipes = {}
    for split in datasets:
        path = data/f'{split}.jsonl'
        assert digest(path) == manifest['splits'][split]['sha256']
        recipes[split] = {(r['epoch'],r['index']): r for r in map(json.loads,path.read_text().splitlines())}
    identity = {'selection':selection, 'config_sha256':digest(data/'config.yaml'),
                'manifest_sha256':digest(data/'manifest.json'), 'source':{p:digest(ROOT/p) for p in
                ['scripts/trajectory_readout_eligibility.py','scripts/trajectory_population_audit.py',
                 'src/data/preprocess/spec_augment.py','src/data/preprocess/line_scene.py',
                 'src/data/module/simulate_line_dataset.py','src/loss/trajectory_correlation_loss.py']}}
    if (out/'selection.json').exists():
        previous = json.loads((out/'selection.json').read_text())
        # An interrupted analysis may be repaired without regenerating valid
        # samples; data, selection and target semantics must remain identical.
        previous['source']['scripts/trajectory_readout_eligibility.py'] = identity['source']['scripts/trajectory_readout_eligibility.py']
        assert previous == identity
    else:
        write_json(out/'selection.json', identity)
    print(f'pid={os.getpid()} pgid={os.getpgid(0)} started_unix={started} pairs=184 CPU_only=YES', flush=True)
    existing = torch.load(args.audit_root/'motion_probe/samples.pt', map_location='cpu')
    cached = {s.metadata['sample_id']: s for s in existing}
    builder = TrajectoryCorrelationLoss((1,2,4,8), range(-3,4))
    cache = out/'pairs'; cache.mkdir(exist_ok=True)
    pairs = []
    for number, item in enumerate(selection):
        split, epoch = item['split'], item['epoch']
        dataset = datasets[split]; dataset.set_epoch(epoch)
        if split == 'train':
            stage = machine.stage_for_epoch(epoch)
            dataset.cfg.random_snr = stage['kind'] == 'mixed'
            dataset.cfg.snr = stage['snrs'][0]; dataset.cfg.snr_range = [-28,-19]
        key = f'{split}-e{epoch}-i{item["indices"][0]}'
        samples = []
        for index in item['indices']:
            descriptor = dataset.v4_sample_descriptor(index)
            assert all(recipes[split][epoch,index][k] == v for k,v in descriptor.items())
            path = cache/f'{key}-{descriptor["variant"]}.pt'
            if path.exists():
                sample = torch.load(path, map_location='cpu')
            else:
                original = cached.get(descriptor['sample_id'])
                if original is None:
                    original = dataset[index]
                sample = {name:getattr(original,name) for name in ('metadata','network_input','ground_truth','valid_mask')}
                torch.save(sample, path)
            assert all(sample['metadata'][k] == v for k,v in descriptor.items())
            samples.append(sample)
        meta = samples[0]['metadata']; target = target_track(meta)
        ti = next(i for i,t in enumerate(meta['line_tracks']) if t is target)
        row = {'split':split, 'pair_id':meta['pair_id'], 'cache_key':key,
               'track_type':meta['track_types'][ti], 'motion_fade_selected':meta['motion_fade_selected'],
               'variants':{s['metadata']['variant']:describe_sample(s,builder) for s in samples},
               'observations':{s['metadata']['variant']:source_observations(s,builder) for s in samples[:2]}}
        pairs.append(row)
        write_json(cache/f'{key}.json', row)
        if (number+1)%16 == 0:
            print(f'{number+1}/184 pairs elapsed={time.time()-started:.1f}s', flush=True)
    result = {'summary':summarize(pairs), 'pairs':pairs,
              'execution':{'pid':os.getpid(),'pgid':os.getpgid(0),'seconds':time.time()-started,
                           'script_sha256':digest(__file__),
                           'new_model_forwards':0,'training_steps':0,'test_used':False}}
    write_json(out/'result.json', result)
    print(json.dumps(result['summary']), flush=True)


if __name__ == '__main__':
    main()
