#!/usr/bin/env python
"""One bounded forward on every original test pair reaching one L3 cell motion."""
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

from scripts.trajectory_feasibility_audit import digest, write_json, forward_probe, figures
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.v4_mainline_evaluate import evaluation_dataset
from src.loss.trajectory_correlation_loss import target_track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-root', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    torch.set_num_threads(2)
    parent = args.audit_root/'stage1_population'
    output = parent/'dynamic_probe'; output.mkdir(exist_ok=True)
    if (output/'audit.json').exists():
        raise FileExistsError('reuse completed dynamic probe')
    started = time.time()
    print(f'pid={os.getpid()} started_unix={started} CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")}',flush=True)
    population = json.loads((parent/'population.json').read_text())
    selected = [p for p in population['pairs'] if any(any(x >= 2. for x in lag['raw_abs_hz'])
                 for lag in p['variants']['B']['by_raw_lag'].values())]
    assert [p['pair_id'].split(':')[-1] for p in selected] == ['p10','p71','p109']
    selection = {'pair_ids': [p['pair_id'] for p in selected],
                 'rule': 'all 3/120 original test pairs with any valid weak-frame displacement >= 2 Hz at configured lags',
                 'uses_model_scores': False, 'variants': ['B','C','D'], 'max_model_forwards': 18,
                 'thresholds_recalibrated': False, 'training': False}
    if (output/'selection.json').exists():
        assert json.loads((output/'selection.json').read_text()) == selection
    else:
        write_json(output/'selection.json',selection)
    cfg = OmegaConf.load(args.audit_root/'frozen_models/A2/config_final.yaml')
    if (output/'samples.pt').exists():
        samples = torch.load(output/'samples.pt',map_location='cpu')['samples']
    else:
        dataset = evaluation_dataset(cfg,'test')
        samples = []
        for pair in selected:
            index = int(pair['pair_id'].split(':p')[-1])
            cached = torch.load(parent/'pairs'/f'p{index:03d}.pt',map_location='cpu')
            for slot, previous in zip((1,2,3),cached):
                sample = dataset[index*5+slot]
                assert sample.metadata['pair_id'] == pair['pair_id']
                assert torch.equal(sample.ground_truth, previous['ground_truth'])
                assert torch.equal(sample.valid_mask, previous['valid_mask'])
                assert np.array_equal(target_track(sample.metadata)['f_emit_hz'],
                                      target_track(previous['metadata'])['f_emit_hz'])
                samples.append(sample)
        torch.save({'samples':samples},output/'samples.pt')
    models = {}
    for name in ('A2','A2-S'):
        path = output/f'{name}.pt'
        if path.exists():
            models[name] = torch.load(path,map_location='cpu')
            continue
        frozen = args.audit_root/'frozen_models'/name
        identity = json.loads((frozen/'checkpoint.json').read_text())
        assert digest(identity['checkpoint']) == identity['checkpoint_sha256']
        assert digest(frozen/'config_final.yaml') == identity['config_sha256']
        threshold = json.loads((frozen/'threshold.json').read_text())['threshold']
        model = load_model(OmegaConf.load(frozen/'config_final.yaml'),identity['checkpoint'],args.device)
        data = forward_probe(model,samples,args.device,threshold,capture_lag_weights=True)
        data.update(identity=identity,threshold=threshold)
        # Existing test counts must match, even though the old full-test report
        # did not save these new attention/width/strong-neighbor diagnostics.
        previous = json.loads((frozen/'metrics.json').read_text())['paired_scene']['scenes']
        data['historical_count_comparison'] = []
        for row in data['metrics']['full']['scenes']:
            old = next(r for r in previous if r['pair_id'] == row['pair_id'] and r['variant'] == row['variant'])
            changed = {key:[old[key],row[key]] for key in ('weak_hits','weak_frames','off_false_fill_frames',
                       'off_frames','unmatched_line_frames','frequency_matched_line_frames') if old[key] != row[key]}
            data['historical_count_comparison'].append({'pair_id':row['pair_id'],'variant':row['variant'],'changed':changed})
        torch.save(data,path); models[name] = data
        print(name,'completed 9 forwards',flush=True)
        del model
        torch.cuda.empty_cache()
    figures(samples,models,output)
    write_json(output/'audit.json',{'selection':selection,'seconds':time.time()-started,
               'device':torch.cuda.get_device_name(), 'source_sha256':digest(__file__),
               'models':{k:{f:v for f,v in d.items() if f not in ('predictions','residual_removed')} for k,d in models.items()}})
    print('completed audit.json',flush=True)


if __name__ == '__main__':
    main()
