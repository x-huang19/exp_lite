#!/usr/bin/env python
"""Compact, pair-weighted export of frozen results and one validation counterfactual."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype'] = 'none'
import matplotlib.pyplot as plt
import numpy as np
from src.data.preprocess.line_scene import make_seed
from src.experiments.run_artifacts import write_json_atomic

BASE = ROOT/'runs/motion_correspondence_20261104'
PAIR = BASE/'paired_supervision_20261105/recovery_20261105/recovery_epoch10_20261105/supervised_resume11_20261112'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pressure_results():
    rows = read(BASE/'pressure_replay_20261113/evidence.json')['results']
    assert len(rows) == 32
    rng = np.random.default_rng(20261113)
    metrics = {}
    for key in ('weak_BC', 'weak_C', 'neighbor_C', 'both_C', 'clear_coverage', 'off_D', 'h0_alarm'):
        pairs = []
        for r in rows:
            values = []
            for arm in ('control', 'supervised'):
                ev = r['arms'][arm]['events']
                if key.startswith('weak') or key in ('neighbor_C', 'both_C'):
                    variants = ('B', 'C') if key == 'weak_BC' else ('C',)
                    field = {'neighbor_C': 'neighbor_hit', 'both_C': 'both_hit'}.get(key, 'hit')
                    entries = [x[field] for v in variants for x in ev[v]['weak']['original'] if x[field] is not None]
                    values.append(np.mean(entries))
                elif key == 'clear_coverage':
                    values.append(next(x['coverage'] for x in ev['A']['original']['lines'] if x['target']))
                elif key == 'off_D':
                    off = ev['D']['original']; values.append(off['off_hits']/off['off_frames'])
                else:
                    values.append(float(ev['H0']['alarm']['original']))
            pairs.append(values)
        x = np.array(pairs); diff = x[:, 1]-x[:, 0]
        boot = diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(1)
        metrics[key] = {'control': float(x[:,0].mean()), 'supervised': float(x[:,1].mean()),
                        'delta': float(diff.mean()), 'delta_ci95': np.quantile(boot,[.025,.975]).tolist(), 'pairs': len(diff)}
    by_lag = {}
    for lag in (4,8,16,32):
        group = [r for r in rows if r['pair']['lag_seconds'] == lag]
        assert len(group) == 8
        by_lag[str(lag)] = {arm: {key: float(np.mean([r['arms'][arm][key] for r in group]))
                            for key in ('same_mass', 'neighbor_mass', 'lag_weight')}
                            for arm in ('control','supervised')}
    return {'metrics': metrics, 'by_lag': by_lag,
            'limits': 'synthetic 3Hz stress, 8 pairs per lag; source support is not V purity'}


def seed_check():
    selected = read(BASE/'diagnostic_pool_v1/selected.json')
    pressure = read(BASE/'pressure_replay_20261113/selection.json')['rows']
    validation_rows = [json.loads(x) for x in (BASE/'diagnostic_v1/validation.jsonl').read_text().splitlines()]
    val = {x['scene_seed'] for x in validation_rows}
    new = {x['scene_seed'] for x in selected}
    legacy_rows = read(PAIR/'pair_results/legacy_test.json')['pairs']
    legacy = set()
    for row in legacy_rows:
        split, base, epoch, pair = row['pair_id'].split(':')
        assert split == 'test' and epoch == 'e0'
        legacy.add(make_seed(int(base),int(pair[1:]),0,'scene'))
    train = {make_seed(4725101,i,epoch,'scene') for i in range(3780) for epoch in range(27)}
    stress = {r['seed'] for r in pressure}
    assert len(val)==120 and len(new)==360 and len(legacy)==120 and len(stress)==32
    assert selected[0]['scene_seed']==make_seed(4725103,selected[0]['pool_index'],0,'scene')
    groups = {'train_27_epochs':train,'validation':val,'diagnostic_360':new,'legacy_120':legacy,'stress_32':stress}
    overlaps = {f'{a}__{b}':len(groups[a]&groups[b]) for i,a in enumerate(groups) for b in list(groups)[i+1:]}
    noise = {k:{x+503 for x in v} for k,v in groups.items() if k != 'stress_32'}
    noise['stress_32'] = {r['background_seed'] for r in pressure}
    noise_overlap = {f'{a}__{b}':len(noise[a]&noise[b]) for i,a in enumerate(noise) for b in list(noise)[i+1:]}
    return {'unique_scene_seeds':{k:len(v) for k,v in groups.items()}, 'scene_seed_overlaps':overlaps,
            'noise_seed_overlaps':noise_overlap, 'limits':'seed separation, not evidence about unobserved real-world recording overlap; all backgrounds synthetic'}


def plot(gate, out):
    colors = {'control':'#2463a4', 'supervised':'#cc6b25'}
    fig, axes = plt.subplots(1, 2, figsize=(10.4,4.0), constrained_layout=True)
    rows = gate['results']; xs = np.arange(1,len(rows)+1)
    for arm in ('control','supervised'):
        delta = [(r['arms'][arm]['B']['event_gate']-r['arms'][arm]['D']['event_gate'])*1000 for r in rows]
        axes[0].plot(xs,delta,'.',ms=5,color=colors[arm],label=arm,alpha=.8)
    axes[0].axhline(0,color='black',lw=.8); axes[0].set_xlabel('Preselected validation pair (cache order)')
    axes[0].set_ylabel('B weak − D off gate (× 0.001)')
    axes[0].set_title('Local-head gate difference'); axes[0].legend(frameon=False)
    metrics = [('clear_coverage','Clear coverage'),('weak_B','Weak B'),('weak_C','Weak C'),
               ('neighbor_C','Neighbor C'),('off_D','True off')]
    y=np.arange(len(metrics))
    for shift,arm in ((-.12,'control'),(.12,'supervised')):
        vals=[gate['summary'][arm][k]['delta']*100 for k,_ in metrics]
        cis=[gate['summary'][arm][k]['delta_ci95'] for k,_ in metrics]
        err=np.array([[v-100*c[0] for v,c in zip(vals,cis)],[100*c[1]-v for v,c in zip(vals,cis)]])
        axes[1].errorbar(vals,y+shift,xerr=err,fmt='o',ms=4,capsize=2,color=colors[arm],label=arm)
    axes[1].axvline(0,color='black',lw=.8);axes[1].set_yticks(y)
    axes[1].set_yticklabels([name for _,name in metrics])
    axes[1].invert_yaxis();axes[1].set_xlabel('Gate − original (percentage points; pair 95% CI)')
    axes[1].set_title('Frozen thresholds, not retrained');fig.savefig(out,dpi=155);plt.close(fig)
    if out.suffix == '.svg':
        out.write_text('\n'.join(line.rstrip() for line in out.read_text().splitlines())+'\n')


def main(out):
    assert not out.exists(); out.mkdir()
    inputs = {
        'formal_360': PAIR/'pair_results/test.json', 'legacy_120': PAIR/'pair_results/legacy_test.json',
        'temporal': PAIR/'pair_results/temporal_paired.json', 'pressure': BASE/'pressure_replay_20261113/evidence.json',
        'coverage': BASE/'training_supervision_coverage_corrected_20261113/complete.json',
        'coverage_plan': BASE/'training_supervision_coverage_corrected_20261113/plan.json',
        'local': BASE/'validation_local_evidence_20261113/evidence.json',
        'gate': BASE/'validation_local_gate_20261113/result/evidence.json',
        'gate_launch': BASE/'validation_local_gate_20261113/result/launch.json'}
    formal={}
    for name in ('formal_360','legacy_120'):
        d=read(inputs[name]);formal[name]={k:d[k] for k in ('pair_count','table','thresholds','uncertainty','limits')}
    local=read(inputs['local']);gate=read(inputs['gate'])
    summary={'input_sha256':{name:sha(path) for name,path in inputs.items()}, 'seed_check':seed_check(),
             'formal':formal, 'temporal':{k:read(inputs['temporal'])[k] for k in ('test','legacy_test')},
             'pressure':pressure_results(), 'coverage':read(inputs['coverage']),
             'local':{k:local[k] for k in ('pairs','frames','summary','off_positive_labels','weak_positive_labels','limits')},
             'gate':{k:gate[k] for k in ('summary','checks','seconds','limits')},
             'gate_launch':read(inputs['gate_launch'])}
    write_json_atomic(str(out/'summary.json'),summary)
    write_json_atomic(str(out/'gate_pairs.json'),{'results':gate['results']})
    plot(gate,out/'local_gate.svg')
    print(json.dumps({'seed_check':summary['seed_check'],'pressure':summary['pressure'],'gate':summary['gate']['summary']},indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
