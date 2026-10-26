#!/usr/bin/env python
"""Replot the three preselected validation pairs from cached logits/queries."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from scripts.trajectory_feasibility_audit import digest, write_json
from scripts.v4_mainline_evaluate import neighbor_offset_classes, correspondence_mass_partition
from src.loss.trajectory_correlation_loss import TrajectoryCorrelationLoss, target_track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-root', type=Path, required=True)
    parser.add_argument('--dynamic', action='store_true')
    parser.add_argument('--figures-only', action='store_true', help='redraw cached inputs/logits; never run a model')
    args = parser.parse_args()
    torch.set_num_threads(2)
    output = args.audit_root/'stage1_population'
    source = output/'dynamic_probe' if args.dynamic else args.audit_root
    if args.dynamic:
        output = source
    output.mkdir(exist_ok=True)
    if (output/'cached_readout.json').exists() and not args.figures_only:
        raise FileExistsError('reuse completed cached_readout.json')
    samples = torch.load(source/'samples.pt', map_location='cpu')['samples']
    models = {name: torch.load(source/f'{name}.pt', map_location='cpu') for name in ('A2','A2-S')}
    rows = []
    for name, data in models.items():
        for diagnostic in data['correspondence']:
            sample = next(s for s in samples if s.metadata['pair_id'] == diagnostic['pair_id']
                          and s.metadata['variant'] == diagnostic['variant'])
            lags = (1,2,4,8) if name == 'A2' else (-8,-4,-2,-1,1,2,4,8)
            builder = TrajectoryCorrelationLoss(lags, range(-3,4))
            queries = []
            for original in diagnostic['queries']:
                if original['query_kind'] != 'target_event':
                    continue
                q = dict(original)
                source_frame = q['frame_center'] + q['lag']*builder.stride_t
                q['source_in_time'] = 0 <= source_frame < sample.ground_truth.shape[-2]
                classes = neighbor_offset_classes(sample.metadata, builder, q['frame_center'], source_frame,
                            q['frequency_cell'], sample.ground_truth.shape[-1]//builder.stride_f) if q['source_in_time'] else set()
                q.update(correspondence_mass_partition(q['probabilities'], q['target_weights'], classes))
                q['positive_target'] = bool(np.sum(q['target_weights'][:-1]) > 0)
                expected_mass = 1 if name == 'A2-S' or q['source_in_time'] else 0
                assert abs(sum(q[k] for k in ('same_only_mass','neighbor_only_mass','shared_support_mass','other_offset_mass','null_mass'))-expected_mass) < 1e-5
                queries.append(q)
            modes = {}
            for mode in ('full','residual_removed'):
                scene = next(r for r in data['metrics'][mode]['scenes'] if r['pair_id'] == diagnostic['pair_id']
                             and r['variant'] == diagnostic['variant'])
                modes[mode] = scene
            rows.append({'pair_id': diagnostic['pair_id'], 'variant': diagnostic['variant'], 'model': name,
                         'null_class_present': diagnostic['null_class_present'], 'queries': queries, 'metrics': modes})

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys = ('same_only_mass','shared_support_mass','neighbor_only_mass','other_offset_mass','null_mass')
    colors = ('#39a96b','#dda92d','#cd668c','#9ca6af','#303d4d')
    labels = ('same only','shared (ambiguous)','neighbor only','other / unlabeled','null')
    for pair_index, pair_id in enumerate(dict.fromkeys(s.metadata['pair_id'] for s in samples)):
        fig, axes = plt.subplots(3,3, figsize=(15,10), gridspec_kw={'width_ratios':[1,1.2,1.5]})
        for ri, variant in enumerate(('B','C','D')):
            index = next(i for i,s in enumerate(samples) if s.metadata['pair_id'] == pair_id and s.metadata['variant'] == variant)
            sample = samples[index]
            tr = target_track(sample.metadata)
            event = np.flatnonzero(np.asarray(tr['weak']) | np.asarray(tr['true_off']))
            mid = int(event[len(event)//2]); lo, hi = max(0,mid-8), min(256,mid+9)
            origin = float(sample.metadata.get('frequency_origin_hz',0.))
            freq = np.asarray(tr['f_emit_hz'])
            f0, f1 = max(0,int(freq[mid]-origin)-5), min(256,int(freq[mid]-origin)+6)
            ax = axes[ri,0]
            ax.imshow(np.log1p(sample.network_input[0,lo:hi,f0:f1].numpy()), origin='lower', aspect='auto',
                      extent=[origin+f0-.5,origin+f1-.5,lo-.5,hi-.5], cmap='magma')
            for track in sample.metadata['line_tracks']:
                trace = np.asarray(track['f_emit_hz'])[lo:hi]
                if np.any((trace >= origin+f0) & (trace < origin+f1)):
                    role = 'target' if track is tr else track.get('role')
                    color, label = ('deepskyblue','target') if role == 'target' else (
                        ('lime','neighbor') if role == 'background_neighbor' else ('white',None))
                    ax.plot(trace,np.arange(lo,hi),color=color,ls='--',lw=1.6 if label else .6,label=label)
            ax.axhspan(event[0]-.5,event[-1]+.5,color='lime',alpha=.18)
            ax.set(xlabel='Hz',ylabel='raw frame',title=f'{variant}: input; target ID {tr["component_id"]}')
            ax.legend(fontsize=7,loc='lower right')
            ax = axes[ri,1]
            bins = np.floor(freq-origin).astype(int)
            times = np.arange(lo,hi)
            for name, color in (('A2','#2070b4'),('A2-S','#d66b18')):
                for mode, style in (('predictions','-'),('residual_removed','--')):
                    scores = models[name][mode][index].sigmoid().numpy()[times,bins[times]]
                    ax.plot(times,scores,style,color=color,label=f'{name} '+('full' if style == '-' else 'residual removed'))
                ax.axhline(models[name]['threshold'],color=color,lw=.8,ls=':')
            ax.axvspan(event[0]-.5,event[-1]+.5,color='lime',alpha=.12)
            ax.set(xlabel='raw frame',ylabel='probability at floor(GT Hz)',ylim=(0,1),title='Decoder output at target bin')
            if ri == 0: ax.legend(fontsize=7,loc='lower right')
            ax = axes[ri,2]
            bars, ticks = [], []
            for name in ('A2','A2-S'):
                row = next(r for r in rows if r['pair_id'] == pair_id and r['variant'] == variant and r['model'] == name)
                for lag in sorted({q['lag'] for q in row['queries']}):
                    qs = [q for q in row['queries'] if q['lag'] == lag and q['source_in_time']]
                    if qs:
                        bars.append([float(np.mean([q[k]*q.get('lag_weight',1.) for q in qs])) for k in keys])
                        labeled = all(q['positive_target'] for q in qs)
                        ticks.append(f'{name}\n{lag*4:+d}'+('' if labeled else '*'))
            bottom = np.zeros(len(bars))
            for ki, (key,color,label) in enumerate(zip(keys,colors,labels)):
                values = np.asarray(bars)[:,ki]
                ax.bar(np.arange(len(bars)),values,bottom=bottom,color=color,label=label,width=.85)
                bottom += values
            ax.set(xticks=np.arange(len(bars)),xticklabels=ticks,ylim=(0,1),
                   ylabel='lag x offset probability' if args.dynamic else 'conditional offset probability',
                   title='Per-lag support (* no positive target)')
            ax.tick_params(axis='x',labelsize=6)
            if ri == 0: ax.legend(fontsize=7,loc='lower left',ncol=2)
        weighting = 'lag-weighted masses' if args.dynamic else 'lag mixture weights unavailable'
        fig.suptitle(f'{pair_id} | cached inference; A2 has no null class; {weighting}',fontsize=12)
        fig.tight_layout(rect=[0,0,1,.97])
        fig.savefig(output/f'probe-p{pair_index}.png',dpi=140)
        plt.close(fig)
    write_json(output/'figures_manifest.json', {'source_sha256':digest(__file__),'new_model_forwards':0,
               'pair_ids':list(dict.fromkeys(s.metadata['pair_id'] for s in samples))})
    if args.figures_only:
        return
    write_json(output/'cached_readout.json', {
        'selection': 'all original test pairs with >=2 Hz weak displacement, geometry only' if args.dynamic else
                     'first three legacy validation pairs, fixed before inspection',
        'new_forwards': 0, 'source_sha256': digest(__file__),
        'cache_sha256': {f'{name}.pt': digest(source/f'{name}.pt') for name in ('A2','A2-S')},
        'interpretation': ('Per-lag probabilities multiplied by actual lag weights, before non-null normalization. ' if args.dynamic else
                           'Per-lag conditional probabilities, not lag-mixture contribution. ')+
                          'Shared support cannot identify a line. '
                          'Residual removal is an offline intervention, not a fixed-frequency control.',
        'rows': rows})


if __name__ == '__main__':
    main()
